use super::*;
use std::ops::{Range, RangeInclusive};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime};
use tidb_kv::cluster_storage::{ClusterSnapshot, SnapshotPairs};
use tidb_kv::storage::StorageError;
use tidb_store_driver_txn::cluster_storage::{ClusterTableStorage, MutationBuffer};
use tidb_txnkv::{
    CancelHandle, Client, Key, QueryResponseError, QueryResultSubset, Response, TransportBinding,
    TransportRequest,
};

use tiforth_functions::scalar::{BOOLEAN_VALIDITY_SITE, BOOLEAN_VALUES_SITE};
use tiforth_memory::SiteId;
use tiforth_operator::RecordBatchRows;

const SOURCE_VALUES_SITE: SiteId = SiteId::host(0x4904);
const SOURCE_VALIDITY_SITE: SiteId = SiteId::host(0x4905);

const TIMEOUT: Duration = Duration::from_secs(5);
/// How long a test waits for a state its run must reach (`wait_on`, a
/// helper's event). It bounds a hang, not a latency: on a loaded machine
/// (swap) a thread can stall for seconds before it gets there.
const STATE_WAIT: Duration = Duration::from_secs(25);
/// How long a helper keeps a state the test arranged (an input held in its
/// Projection, a read waiting for its command) before giving up: longer
/// than [`STATE_WAIT`], so the arranged state cannot end before the test's
/// wait for it does.
const HOLD: Duration = Duration::from_secs(60);
const SNAPSHOT_TS: u64 = 7345;

#[derive(Debug)]
pub(super) struct CopSnapshot;

impl ClusterSnapshot for CopSnapshot {
    fn start_ts(&self) -> u64 {
        SNAPSHOT_TS
    }
    fn get(&mut self, _: &Key) -> Result<Option<Vec<u8>>, StorageError> {
        panic!("expected a coprocessor read")
    }
    fn scan(&mut self, _: &Key, _: &Key, _: Option<usize>) -> Result<SnapshotPairs, StorageError> {
        panic!("expected a coprocessor read")
    }
}

enum ReadEnd {
    Page(QueryResultSubset),
    Eof,
    /// Waits for the request's cancellation, and then for `release`.
    Cancel {
        release: mpsc::Receiver<()>,
    },
}

struct ReadStarted {
    range: tidb_txnkv::KeyRange,
    start_ts: u64,
    schema_version: i64,
    request: Arc<CancelHandle>,
    thread: u64,
    labels: Option<labels::LabelSet>,
    end: mpsc::Sender<ReadEnd>,
}

#[derive(Debug, Clone)]
struct BlockingCop {
    started: mpsc::Sender<ReadStarted>,
    stopped: mpsc::Sender<bool>,
}

impl Client for BlockingCop {
    fn send(&self, request: &TransportRequest) -> Box<dyn Response + Send> {
        // Bind the TableReader's actual transport request as a native client
        // does. An unrelated test-owned cancellation token would hide bad wiring.
        let bound = request.bind(TransportBinding::new()).unwrap();
        let metadata = request.metadata();
        let ranges = metadata
            .key_ranges
            .as_ref()
            .unwrap()
            .first_partition_ranges();
        assert_eq!(ranges.len(), 1);
        Box::new(BlockingResponse {
            range: ranges[0].clone(),
            start_ts: metadata.start_ts,
            schema_version: metadata.schema_version,
            cop: self.clone(),
            // Match NativeCopResponse: do not retain the execution ancestor
            // or bound request here. Keeping either would conceal an orphan.
            request: Arc::clone(bound.request_cancellation().unwrap()),
        })
    }

    fn is_request_type_supported(&self, _: i64, _: i64) -> bool {
        true
    }
}

struct BlockingResponse {
    range: tidb_txnkv::KeyRange,
    start_ts: u64,
    schema_version: i64,
    cop: BlockingCop,
    request: Arc<CancelHandle>,
}

impl Response for BlockingResponse {
    fn next(&mut self) -> Result<Option<QueryResultSubset>, QueryResponseError> {
        let (end, command) = mpsc::channel();
        self.cop
            .started
            .send(ReadStarted {
                range: self.range.clone(),
                start_ts: self.start_ts,
                schema_version: self.schema_version,
                request: self.request.clone(),
                thread: labels::current_thread_id(),
                labels: labels::goroutine_labels(),
                end,
            })
            .unwrap();
        let release = match command.recv_timeout(HOLD).expect("native read command") {
            ReadEnd::Page(rows) => return Ok(Some(rows)),
            ReadEnd::Eof => return Ok(None),
            ReadEnd::Cancel { release } => release,
        };
        // A broken join-before-cancel must fail the test, not hang Cargo.
        let cancelled = self.request.unary_cancellation().wait_timeout(STATE_WAIT);
        self.cop.stopped.send(cancelled).unwrap();
        release.recv_timeout(HOLD).expect("release cancelled read");
        if cancelled {
            Err(QueryResponseError::Cancelled)
        } else {
            Err(QueryResponseError::Source("test cop read timed out".into()))
        }
    }

    fn close(&mut self) -> Result<(), QueryResponseError> {
        Ok(())
    }
}

/// The ordinary window route over a native reader of `(a, b)`, at one task:
/// [`row_number_window`] by partitions of `a`. The tests' rows hold each `a`
/// once, so each output row `(a, b, rn)` has `rn` 1.
fn window_with_native_reader(ctx: &crate::StmtContext) -> Box<SqlWindow> {
    let input = two_columns();
    let (reader, _) = native_reader_of(ctx, input.clone());
    let (binding, meta) = row_number_window(&input, true, ctx);
    make_window_executor(
        SqlWindowBinding::Window(binding),
        reader,
        meta,
        ctx,
        1,
        4,
        NonZeroUsize::MIN,
        None,
        &Arc::default(),
    )
}

/// Two BIGINT columns, `a` and `b`.
fn two_columns() -> Schema {
    Schema::new(
        (1..=2)
            .map(|id| {
                let mut column = Column::new(id, FieldType::new(FieldTypeCode::LongLong));
                column.id = id;
                column.index = id - 1;
                column
            })
            .collect(),
    )
}

/// The Selection → Projection binding over a native reader of a two-column
/// table.
pub(super) fn native_projection(
    ctx: &crate::StmtContext,
) -> (Binding, Box<dyn Executor>, ExecutorMeta) {
    let (reader, meta) = native_reader_of(ctx, two_columns());
    let fields = input_fields(reader.as_ref()).unwrap();
    let input = LogicalSchema::new(&fields).unwrap();
    let [a, b] = [0, 1].map(|slot| BoundExpression::column(slot, input).unwrap());
    let less = BoundExpression::call(
        tiforth_functions::scalar::ScalarFunction::LtI64,
        [a, b.clone()],
    )
    .unwrap();
    let outputs = vec![("kept_b".into(), b), ("comparison".into(), less.clone())];
    let binding = Binding {
        computed_outputs: vec![false, true],
        time_outputs: vec![],
        output_schema: Arc::new(Projection::<TiForthTypes>::bound_output_schema(&outputs).unwrap()),
        stages: vec![selection_stage(2, vec![less]), projection_stage(3, outputs)],
        statement_policy: (statement_context(ctx).unwrap(), ctx.clone()),
        signatures: vec![],
        input_layouts: Vec::new(),
        correlated: None,
        place: Place::Whole,
    };
    (binding, reader, meta)
}

/// The batched Selection `id` of `predicate`, as a fragment's member.
fn selection_stage(id: i32, predicate: Vec<BoundExpression>) -> FragmentStage {
    FragmentStage::new(id, StageOperator::Selection(BoundSelection::new(predicate)))
}

/// The Projection `id` of `outputs`, as a fragment's member.
fn projection_stage(id: i32, outputs: Vec<(String, BoundExpression)>) -> FragmentStage {
    let projection = BoundProjection::new(outputs, Default::default());
    FragmentStage::new(id, StageOperator::Projection(projection))
}

fn native_reader_of(ctx: &crate::StmtContext, schema: Schema) -> (Box<dyn Executor>, ExecutorMeta) {
    use tidb_model::{GoShared, GoSharedPointerSlice, TableInfo};
    use tidb_planner_core_operator_physicalop::PhysicalTableScan;
    let columns: Vec<_> = schema
        .columns
        .iter()
        .map(|col| GoShared::new(col.to_info()))
        .collect();
    let scan = PhysicalPlan::TableScan(PhysicalTableScan {
        physical_table_id: 7,
        table: Some(GoShared::new(TableInfo {
            id: 7,
            columns: GoSharedPointerSlice::from_handles(
                columns.iter().cloned().map(Some).collect(),
            ),
            ..Default::default()
        })),
        columns,
        ranges: tidb_ranger::points::full_int_range(false),
        ..Default::default()
    });
    let meta = ExecutorMeta::new(schema, 1, 32, 32);
    let catalog = tidb_infoschema_perfschema::mock_catalog();
    let reader = crate::table_reader::TableReaderExecutor::over_plan(
        meta.clone(),
        ctx,
        &catalog,
        &scan,
        tidb_kv::store_type::StoreType::TiKv,
        false,
    )
    .unwrap();
    (Box::new(reader), meta)
}

// The ordinary SQL planner may split a reporting projection from its
// selection. Drive the fused fragment itself to check that its page writer
// gives the native parent exactly the native DECIMAL.
#[test]
fn fused_decimal_product_matches_native_chunk() {
    use tidb_datatype::{Datum, Decimal};
    use tiforth_functions::scalar::{CallOptions, ScalarFunction};
    use tiforth_types::DecimalProductStorage;

    let (steps, reads) = mpsc::channel();
    let store = ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
        .with_client(Arc::new(ScriptedCop(Arc::new(Mutex::new(reads)))));
    let parent = crate::StatementMemory::default()
        .with_tmp_storage_on_oom(false)
        .with_coprocessor_worker_scope();
    parent.renew_coprocessor_worker_scope();
    let ctx = crate::StmtContext::for_query_with_memory(parent).with_txn_store(Box::new(store));
    let schema = |types: Vec<FieldType>| {
        Schema::new(
            types
                .into_iter()
                .enumerate()
                .map(|(index, ty)| {
                    let id = index as i64 + 1;
                    let mut column = Column::new(id, ty);
                    column.id = id;
                    column.index = id - 1;
                    column
                })
                .collect(),
        )
    };
    let mut decimal = FieldType::new(FieldTypeCode::NewDecimal);
    decimal.set_flen(40);
    decimal.set_decimal(30);
    let mut columns = vec![FieldType::new(FieldTypeCode::LongLong); 2];
    columns.extend([decimal.clone(), decimal.clone(), decimal.clone()]);
    let (reader, _) = native_reader_of(&ctx, schema(columns));
    let fields = input_fields(reader.as_ref()).unwrap();
    let input = LogicalSchema::new(&fields).unwrap();
    let input_layouts = page_layouts(input);
    let input = input.with_layouts(&input_layouts).unwrap();
    let [x, y, a, b, p] = [0, 1, 2, 3, 4].map(|slot| BoundExpression::column(slot, input).unwrap());
    let less = BoundExpression::call(ScalarFunction::LtI64, [x, y]).unwrap();
    let mut product_type = decimal.clone();
    product_type.set_flen(65);
    let multiply = |args| {
        BoundExpression::call_with_options(
            ScalarFunction::MultiplyDecimal,
            args,
            CallOptions {
                decimal_product: DecimalProductStorage::MulMysql,
                ..CallOptions::result(field_type(&product_type).unwrap())
            },
        )
        .unwrap()
    };
    let outputs = vec![
        ("a".into(), a.clone()),
        ("a*b".into(), multiply([a, b])),
        ("p*p".into(), multiply([p.clone(), p])),
    ];
    let binding = Binding {
        computed_outputs: vec![false, true, true],
        time_outputs: vec![],
        input_layouts,
        output_schema: Arc::new(Projection::<TiForthTypes>::bound_output_schema(&outputs).unwrap()),
        stages: vec![selection_stage(2, vec![less]), projection_stage(3, outputs)],
        statement_policy: (statement_context(&ctx).unwrap(), ctx.clone()),
        signatures: vec![],
        correlated: None,
        place: Place::Whole,
    };
    let meta = ExecutorMeta::new(
        schema(vec![decimal, product_type.clone(), product_type]),
        3,
        32,
        32,
    );
    let mut fragment = binding.executor(
        reader,
        meta,
        ctx.statement_memory(),
        1,
        3,
        1,
        &Arc::default(),
    );
    let half = Decimal::from_literal("0.500000000000000000000000000000");
    let b = Decimal::from_literal("0.750000000000000000000000000000");
    let row = |x| {
        vec![
            Datum::Int(x),
            Datum::Int(2),
            Datum::Decimal(half.clone()),
            Datum::Decimal(b.clone()),
            Datum::Decimal(half.clone()),
        ]
    };
    steps
        .send(Ok(crate::test_region::canned_rows(&[row(2), row(1)])))
        .unwrap();
    drop(steps);
    let (native, warning) = half.mul_mysql(&b);
    assert_eq!(warning, None);
    let product = native.to_chunk_my_decimal_lossy().to_raw_bytes();
    let (native, warning) = half.mul_mysql(&half);
    assert_eq!(warning, None);
    let bytes = native.to_chunk_my_decimal_lossy().to_raw_bytes();
    assert_eq!(&bytes[1..3], &[60, 30]);
    fragment.open().unwrap();
    let mut chunk = fragment.new_chunk();
    fragment.next(&mut chunk).unwrap();
    assert_eq!(chunk.num_rows(), 1);
    let row = chunk.get_row(0);
    assert_eq!(
        row.get_my_decimal(0).to_raw_bytes(),
        half.to_chunk_my_decimal_lossy().to_raw_bytes()
    );
    assert_eq!(row.get_my_decimal(1).to_raw_bytes(), product);
    assert_eq!(row.get_my_decimal(2).to_raw_bytes(), bytes);
    fragment.next(&mut chunk).unwrap();
    assert_eq!(chunk.num_rows(), 0);
    fragment.close().unwrap();
}

/// The fragment route over the same reader and binding, on `tasks` tasks: a
/// `SqlFragment`.
fn fragment_with_native_reader(ctx: &crate::StmtContext, tasks: usize) -> Box<dyn Executor> {
    let (binding, reader, meta) = native_projection(ctx);
    binding.executor(
        reader,
        meta,
        ctx.statement_memory(),
        1,
        3,
        tasks,
        &Arc::default(),
    )
}

struct BlockedReader {
    executor: Box<SqlWindow>,
    parent: crate::StatementMemory,
    reads: mpsc::Receiver<ReadStarted>,
    stopped: mpsc::Receiver<bool>,
}

fn reader_for(client: Arc<dyn Client>) -> (Box<SqlWindow>, crate::StatementMemory) {
    reader_for_statement(client, crate::StatementMemory::default())
}

fn reader_for_statement(
    client: Arc<dyn Client>,
    statement: crate::StatementMemory,
) -> (Box<SqlWindow>, crate::StatementMemory) {
    let store = ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
        .with_client(client);
    let parent = statement
        .with_tmp_storage_on_oom(false)
        .with_coprocessor_worker_scope();
    parent.renew_coprocessor_worker_scope();
    let ctx =
        crate::StmtContext::for_query_with_memory(parent.clone()).with_txn_store(Box::new(store));
    (window_with_native_reader(&ctx), parent)
}

fn blocking_reader() -> BlockedReader {
    let (started, reads) = mpsc::channel();
    let (stopped, results) = mpsc::channel();
    let (executor, parent) = reader_for(Arc::new(BlockingCop { started, stopped }));
    BlockedReader {
        executor,
        parent,
        reads,
        stopped: results,
    }
}

// The native read inside Response::next, over the whole table.
fn native_read(reads: &mpsc::Receiver<ReadStarted>) -> ReadStarted {
    let read = reads.recv_timeout(STATE_WAIT).expect("native table read");
    use tidb_distsql::{signed_handle_ranges_to_kv_ranges, SignedHandleRange};
    let expected = signed_handle_ranges_to_kv_ranges(
        7,
        &[SignedHandleRange::inclusive(i64::MIN, i64::MAX).unwrap()],
    );
    assert_eq!(read.range, expected[0]);
    assert_eq!(read.start_ts, SNAPSHOT_TS);
    read
}

/// Runs the writer's `next` on a thread of its own while the test answers
/// the reads it waits for (`answer`).
fn while_answering<T: Send>(next: impl FnOnce() -> T + Send, answer: impl FnOnce()) -> T {
    std::thread::scope(|threads| {
        let next = threads.spawn(next);
        answer();
        next.join().unwrap()
    })
}

/// The MySQL code of the error the writer's Next fails with, and the rows
/// it left.
fn failed_next(executor: &mut SqlWindow) -> (u16, usize) {
    let mut req = executor.new_chunk();
    let error =
        crate::driver::DriverError::from(executor.next(&mut req).unwrap_err()).to_mysql_error();
    (error.code, req.num_rows())
}

fn send_kill(statement: &crate::StatementMemory) {
    statement
        .sql_killer()
        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
}

// A KILL while the writer's Next waits for the window's second read cancels
// that read; the run ends only once the read has returned, and the Next
// fails with 1317 and no row. The read carries the SQL and plan labels of
// the statement that opened the window, and no worker keeps them after
// Close. An unrelated request of the session goes on.
#[test]
fn window_kill_cancels_the_read_its_next_waits_for() {
    let BlockedReader {
        mut executor,
        parent,
        reads,
        stopped,
    } = blocking_reader();
    let sibling = parent.coprocessor_request_cancellation();
    let digests = labels::with_labels(
        None,
        &[
            ("sql_digest", "window-kill".to_owned()),
            ("plan_digest", "window-plan".to_owned()),
        ],
    );
    with_worker_labels(Some(&digests), || executor.open()).unwrap();
    let outlet = executor.test_outlet().clone();
    let mut thread = 0;
    let failed = while_answering(
        || failed_next(&mut executor),
        || {
            native_read(&reads)
                .end
                .send(ReadEnd::Page(rows_from(0, true)))
                .unwrap();
            let read = native_read(&reads);
            thread = read.thread;
            assert!(!read.request.is_cancelled());
            assert_eq!(
                read.labels.as_ref(),
                Some(&digests),
                "the read lost its SQL and plan labels"
            );
            let (release, held) = mpsc::channel();
            read.end.send(ReadEnd::Cancel { release: held }).unwrap();
            send_kill(&parent);
            assert!(stopped
                .recv_timeout(TIMEOUT)
                .expect("the read saw the KILL"));
            assert!(read.request.is_cancelled());
            // The read has seen its cancellation and has not returned.
            std::thread::sleep(Duration::from_millis(100));
            assert!(
                !lock(&outlet.state).finished,
                "the run ended during a native read"
            );
            release.send(()).unwrap();
        },
    );
    assert_eq!(failed, (1317, 0));
    assert!(matches!(reads.try_recv(), Err(mpsc::TryRecvError::Empty)));
    executor.close().unwrap();
    assert!(
        !sibling.is_cancelled(),
        "the KILL's cancellation reached an unrelated request"
    );
    let workers = labels::threads_labelled("sql_digest", "window-kill");
    assert!(workers.contains(&thread));
    let caller = labels::current_thread_id();
    for id in workers.into_iter().filter(|id| *id != caller) {
        assert_ne!(
            labels::labels_at(id, SystemTime::now()).as_ref(),
            Some(&digests),
            "statement labels remained on a worker after Close"
        );
    }
}

// The recorder is process-wide and keyed by the session tracker's address.
// Remove its entry before the statement can drop, including on a test panic.
#[must_use]
pub(super) struct GrantRecording<'a> {
    statement: &'a crate::StatementMemory,
    active: bool,
}

impl<'a> GrantRecording<'a> {
    pub(super) fn start(statement: &'a crate::StatementMemory) -> Self {
        tidb_tiforth_statement::host_parity_record_grants(statement);
        Self {
            statement,
            active: true,
        }
    }

    pub(super) fn finish(mut self) -> Vec<(SiteId, i64, i64)> {
        self.active = false;
        tidb_tiforth_statement::host_parity_take_grants(self.statement)
    }
}

impl Drop for GrantRecording<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = tidb_tiforth_statement::host_parity_take_grants(self.statement);
        }
    }
}

// A read that returns its page only after the KILL cancelled its request, as
// a late storage reply can: the page is not frozen into Arrow, no row of it
// reaches the writer, and Close returns the statement to its charge before
// Open. The reopened window reads and delivers its own rows.
#[test]
fn window_drops_a_late_page_before_reopen() {
    let BlockedReader {
        mut executor,
        parent,
        reads,
        ..
    } = blocking_reader();
    let charges = || {
        (
            parent.stmt_tracker().bytes_consumed(),
            parent.bytes_consumed(),
        )
    };
    let baseline = charges();
    executor.open().unwrap();
    let old_outlet = executor.test_outlet().clone();
    let recording = GrantRecording::start(&parent);
    let failed = while_answering(
        || failed_next(&mut executor),
        || {
            let old = native_read(&reads);
            assert!(charges().0 > baseline.0);
            send_kill(&parent);
            assert!(old.request.unary_cancellation().wait_timeout(TIMEOUT));
            old.end.send(ReadEnd::Page(rows_from(0, true))).unwrap();
        },
    );
    assert_eq!(failed, (1317, 0));
    executor.close().unwrap();
    assert_eq!(charges(), baseline, "old read charges after Close");
    let old_grants = recording.finish();
    assert!(
        !old_grants.iter().any(is_adapter),
        "retired storage rows were frozen into an Arrow page: {old_grants:?}"
    );
    {
        let state = lock(&old_outlet.state);
        assert_eq!(state.accepted, 0);
        assert!(state.page.is_none() && state.remainder.is_none() && state.queue.is_empty());
    }

    parent.sql_killer().reset();
    executor.open().unwrap();
    let recording = GrantRecording::start(&parent);
    while_answering(
        || assert_writer_rows(&mut executor, 65..=96, 32),
        || {
            let read = native_read(&reads);
            assert!(!read.request.is_cancelled());
            read.end.send(ReadEnd::Page(rows_from(64, true))).unwrap();
            native_read(&reads).end.send(ReadEnd::Eof).unwrap();
        },
    );
    let mut output = executor.new_chunk();
    executor.next(&mut output).unwrap();
    assert_eq!(output.num_rows(), 0);
    let new_grants = recording.finish();
    assert!(
        new_grants.iter().any(is_adapter),
        "live pages must charge the adapter"
    );
    executor.close().unwrap();
    assert_eq!(charges(), baseline);
}

#[derive(Debug)]
struct OpenProbe {
    attempts: std::sync::atomic::AtomicUsize,
    opened: mpsc::Sender<Arc<CancelHandle>>,
    closed: mpsc::Sender<()>,
}

impl Client for OpenProbe {
    fn send(&self, request: &TransportRequest) -> Box<dyn Response + Send> {
        if self
            .attempts
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            == 0
        {
            panic!("injected open failure");
        }
        let bound = request.bind(TransportBinding::new()).unwrap();
        let request = bound.request_cancellation().unwrap().clone();
        self.opened.send(request.clone()).unwrap();
        Box::new(OpenResponse {
            request,
            closed: self.closed.clone(),
        })
    }

    fn is_request_type_supported(&self, _: i64, _: i64) -> bool {
        true
    }
}

struct OpenResponse {
    request: Arc<CancelHandle>,
    closed: mpsc::Sender<()>,
}

impl Response for OpenResponse {
    fn next(&mut self) -> Result<Option<QueryResultSubset>, QueryResponseError> {
        assert!(self.request.unary_cancellation().wait_timeout(TIMEOUT));
        Err(QueryResponseError::Cancelled)
    }

    fn close(&mut self) -> Result<(), QueryResponseError> {
        self.closed.send(()).unwrap();
        Err(QueryResponseError::Source(
            "injected response close failure".into(),
        ))
    }
}

#[test]
fn window_failed_open_cleans_up_and_drop_retires_the_reopened_reader() {
    let (opened, requests) = mpsc::channel();
    let (closed, closes) = mpsc::channel();
    let (mut executor, parent) = reader_for(Arc::new(OpenProbe {
        attempts: Default::default(),
        opened,
        closed,
    }));
    let sibling = parent.coprocessor_request_cancellation();
    let error = crate::driver::DriverError::from(executor.open().unwrap_err()).to_mysql_error();
    assert!(error.message.contains("injected open failure"), "{error:?}");
    assert!(lock(&executor.source).input.is_none());
    executor.open().unwrap();
    let reopened = requests.recv_timeout(TIMEOUT).unwrap();
    assert!(!reopened.is_cancelled());
    drop(executor);
    assert!(reopened.is_cancelled());
    closes
        .recv_timeout(TIMEOUT)
        .expect("Drop left a native response open");
    assert!(!sibling.is_cancelled());
}

struct PollWake(mpsc::Sender<()>);

impl ArcWake for PollWake {
    fn wake_by_ref(this: &Arc<Self>) {
        let _ = this.0.send(());
    }
}

#[test]
fn ready_task_coalesces_wakes_during_its_poll() {
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let (entered, first) = mpsc::channel();
    let (release, hold) = mpsc::channel();
    let (complete, done) = mpsc::channel();
    let future = poll_fn(move |cx| {
        if observed.fetch_add(1, Ordering::SeqCst) == 0 {
            entered.send(cx.waker().clone()).unwrap();
            hold.recv_timeout(TIMEOUT).expect("release first poll");
            Poll::Pending
        } else {
            complete.send(()).unwrap();
            Poll::Ready(())
        }
    });
    let task = Arc::new(HostTask {
        state: Mutex::new(PollState {
            future: Some(future.boxed()),
            notified: false,
            scheduled: false,
        }),
        outlet: Arc::new(Outlet::new()),
    });
    HostTask::wake_by_ref(&task);
    let running = first.recv_timeout(TIMEOUT).unwrap();
    for _ in 0..8 {
        running.wake_by_ref();
    }
    release.send(()).unwrap();
    done.recv_timeout(TIMEOUT).expect("missed wake during poll");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[test]
fn two_publishers_recheck_capacity_and_both_wake_on_close() {
    let outlet = Outlet::new();
    let page = |value| {
        Arc::new(
            RecordBatch::try_from_iter([(
                "b",
                Arc::new(Int64Array::from(vec![value])) as ArrayRef,
            )])
            .unwrap(),
        )
    };
    futures::executor::block_on(outlet.publish(page(0i64))).unwrap();
    let (wake_a, wakes_a) = mpsc::channel();
    let (wake_b, wakes_b) = mpsc::channel();
    let waker_a = futures::task::waker(Arc::new(PollWake(wake_a)));
    let waker_b = futures::task::waker(Arc::new(PollWake(wake_b)));
    let mut cx_a = Context::from_waker(&waker_a);
    let mut cx_b = Context::from_waker(&waker_b);
    let mut a = Box::pin(outlet.publish(page(1)));
    let mut b = Box::pin(outlet.publish(page(2)));
    assert!(a.as_mut().poll(&mut cx_a).is_pending());
    assert!(a.as_mut().poll(&mut cx_a).is_pending());
    assert!(b.as_mut().poll(&mut cx_b).is_pending());
    assert_eq!(lock(&outlet.state).blocked.len(), 2);

    outlet.take(1).unwrap().unwrap();
    wakes_a.try_recv().expect("first publisher missed capacity");
    wakes_b
        .try_recv()
        .expect("second publisher missed capacity");
    assert!(matches!(b.as_mut().poll(&mut cx_b), Poll::Ready(Ok(()))));
    assert!(a.as_mut().poll(&mut cx_a).is_pending());
    let mut next_b = Box::pin(outlet.publish(page(3)));
    assert!(next_b.as_mut().poll(&mut cx_b).is_pending());
    assert_eq!(lock(&outlet.state).accepted, 2);

    drop(outlet.close(None));
    wakes_a.try_recv().expect("first publisher missed close");
    wakes_b.try_recv().expect("second publisher missed close");
    assert!(matches!(a.as_mut().poll(&mut cx_a), Poll::Ready(Err(_))));
    assert!(matches!(
        next_b.as_mut().poll(&mut cx_b),
        Poll::Ready(Err(_))
    ));
    assert!(wakes_a.try_recv().is_err() && wakes_b.try_recv().is_err());
    assert!(lock(&outlet.state).page.is_none());
}

// A filled outlet's page of `rows` consecutive values from `start`.
fn filled_page(start: i64, rows: i64) -> Page {
    Arc::new(
        RecordBatch::try_from_iter([(
            "b",
            Arc::new(Int64Array::from((start..start + rows).collect::<Vec<_>>())) as ArrayRef,
        )])
        .unwrap(),
    )
}

// The values the writer received, in order.
fn filled_rows(pages: &[(Page, std::ops::Range<usize>)]) -> Vec<i64> {
    pages
        .iter()
        .flat_map(|(page, rows)| {
            let values = page
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            rows.clone().map(move |row| values.value(row))
        })
        .collect()
}

// Publishes a page that must be accepted at once: a page that would wait
// fails the test instead of hanging it.
fn publish_now(outlet: &Outlet, page: Page) {
    let waker = futures::task::noop_waker();
    let mut cx = Context::from_waker(&waker);
    let mut publish = Box::pin(outlet.publish(page));
    match publish.as_mut().poll(&mut cx) {
        Poll::Ready(result) => result.unwrap(),
        Poll::Pending => panic!("the page was not accepted at once"),
    }
}

// A writer on its own thread waiting in `take_rows` for `rows` rows; the
// receiver gets the values it received.
fn filled_writer(
    outlet: &Arc<Outlet>,
    rows: usize,
) -> (
    std::thread::JoinHandle<()>,
    mpsc::Receiver<Result<Option<Vec<i64>>, ExecError>>,
) {
    let (sender, taken) = mpsc::channel();
    let outlet = outlet.clone();
    let writer = std::thread::spawn(move || {
        let _ = sender.send(
            outlet
                .take_rows(rows)
                .map(|pages| pages.map(|pages| filled_rows(&pages))),
        );
    });
    (writer, taken)
}

// Waits, under the outlet's lock, until a writer waits for `rows` rows: it
// holds that lock from setting `wanted` until its wait.
fn until_writer_waits(outlet: &Outlet, rows: usize) {
    let deadline = std::time::Instant::now() + TIMEOUT;
    while lock(&outlet.state).wanted != rows {
        assert!(
            std::time::Instant::now() < deadline,
            "the writer never waited"
        );
        std::thread::yield_now();
    }
}

// A filled outlet hands the waiting writer the rows it asks for across
// pages, in order, as a native operator fills its chunk across its input;
// a short chunk only at the end.
#[test]
fn a_filled_outlet_fills_the_writers_chunk_across_pages() {
    let outlet = Arc::new(Outlet::new().filled(8));
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 8);
    for start in [0, 3, 6] {
        publish_now(&outlet, filled_page(start, 3));
    }
    let rows = taken
        .recv_timeout(TIMEOUT)
        .expect("the writer was not woken")
        .unwrap()
        .unwrap();
    assert_eq!(rows, (0..8).collect::<Vec<_>>());
    writer.join().unwrap();
    let pages = {
        let state = lock(&outlet.state);
        (state.queue.len(), state.queued_rows)
    };
    assert_eq!(pages, (1, 1), "the rest of the third page waits");
    // A writer asking for more than the rest waits for the next page.
    let (writer, taken) = filled_writer(&outlet, 3);
    until_writer_waits(&outlet, 3);
    publish_now(&outlet, filled_page(9, 3));
    let rows = taken
        .recv_timeout(TIMEOUT)
        .expect("the writer was not woken")
        .unwrap()
        .unwrap();
    assert_eq!(
        rows,
        [8, 9, 10],
        "a chunk short of the writer's rows before the end"
    );
    writer.join().unwrap();
    outlet.finish();
    let last = outlet.take_rows(8).unwrap().unwrap();
    assert_eq!(filled_rows(&last), [11], "the end delivers a short chunk");
    assert!(outlet.take_rows(8).unwrap().is_none());
    assert_eq!(lock(&outlet.state).accepted, 4);
}

// A window route's outlet (`Outlet::per_read`) hands each take exactly the
// oldest native window result chunk's rows, across pages, whatever the
// writer asks for (a LIMIT's two rows here), as the native window returns
// one result chunk per Next. Before a chunk's read the writer waits for the
// fill; a chunk added while it waits becomes its bound. A chunk short of
// its rows at the end is not delivered.
#[test]
fn a_per_read_outlet_delivers_one_result_chunk_per_take() {
    let outlet = Arc::new(Outlet::new().filled(8));
    outlet.per_read();
    let (writer, taken) = filled_writer(&outlet, 2);
    until_writer_waits(&outlet, 8);
    outlet.result_rows(5);
    until_writer_waits(&outlet, 5);
    outlet.result_rows(3);
    publish_now(&outlet, filled_page(0, 3));
    publish_now(&outlet, filled_page(3, 3));
    let rows = taken
        .recv_timeout(TIMEOUT)
        .expect("the writer was not woken")
        .unwrap()
        .unwrap();
    assert_eq!(rows, [0, 1, 2, 3, 4], "the first chunk's rows, not two");
    writer.join().unwrap();
    // The next chunk's three rows: one queued, the rest to come; the read
    // after it took its chunk (two rows).
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 3);
    outlet.result_rows(2);
    publish_now(&outlet, filled_page(6, 3));
    let rows = taken
        .recv_timeout(TIMEOUT)
        .expect("the writer was not woken")
        .unwrap()
        .unwrap();
    assert_eq!(rows, [5, 6, 7], "the second chunk's rows, not eight");
    writer.join().unwrap();
    // That chunk of two rows, of which one came: at the end, none is
    // delivered.
    outlet.finish();
    assert!(outlet.take_rows(8).unwrap().is_none());
    assert_eq!(lock(&outlet.state).queued_rows, 1);
}

// A window route's Next returns its result chunk only once the read after
// it ran (`Outlet::result_rows`) or the reads ended (`Outlet::reads_ended`),
// as the native window fetches the next child chunk before it returns the
// one before it: that read's pool chunks then come before the chunk its
// parent takes after the Next (an outer Sort's), as native's. Meanwhile the
// sink accepts no page, so no read runs further ahead.
#[test]
fn a_per_read_outlet_returns_a_result_chunk_once_the_read_after_it_ran() {
    let outlet = Arc::new(Outlet::new().filled(8));
    outlet.per_read();
    outlet.result_rows(3);
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 3);
    publish_now(&outlet, filled_page(0, 3));
    // Every row of the chunk is queued; the read after it has not run.
    assert!(
        taken.recv_timeout(Duration::from_millis(300)).is_err(),
        "the chunk went out before the read after it"
    );
    let waker = futures::task::noop_waker();
    let mut cx = Context::from_waker(&waker);
    let mut ahead = Box::pin(outlet.publish(filled_page(3, 2)));
    assert!(
        ahead.as_mut().poll(&mut cx).is_pending(),
        "a page was accepted past the queued chunk"
    );
    // The read after it: its chunk of two rows.
    outlet.result_rows(2);
    let rows = taken
        .recv_timeout(TIMEOUT)
        .expect("the writer was not woken by the read after its chunk")
        .unwrap()
        .unwrap();
    assert_eq!(rows, [0, 1, 2]);
    writer.join().unwrap();
    // The last chunk: its rows are let in and queued; it goes out once the
    // read that ends the input ran.
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 2);
    assert!(matches!(ahead.as_mut().poll(&mut cx), Poll::Ready(Ok(()))));
    assert!(
        taken.recv_timeout(Duration::from_millis(300)).is_err(),
        "the last chunk went out before the reads ended"
    );
    outlet.reads_ended();
    let rows = taken
        .recv_timeout(TIMEOUT)
        .expect("the writer was not woken by the end of the reads")
        .unwrap()
        .unwrap();
    assert_eq!(rows, [3, 4]);
    writer.join().unwrap();
}

// A window route's Next fails, its result chunk's rows undelivered, when
// the read after that chunk failed (#229 design A, ruling 4): the native
// window's Next fails when a fetch past the chunk it would return fails
// (`window.rs` `next`: `consume_one_group`'s error; `pipelined_window.rs`
// `next`: `get_rows_in_partition`'s), its prepared chunks unreturned. A
// chunk whose read after it ran goes first. Before design A the failure
// let the chunk go as if the read after it had run.
#[test]
fn a_per_read_outlet_fails_the_take_whose_read_after_failed() {
    let outlet = Arc::new(Outlet::new().filled(8));
    outlet.per_read();
    let statement = crate::StatementMemory::default();
    outlet.result_rows(3);
    outlet.result_rows(2);
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 3);
    publish_now(&outlet, filled_page(0, 3));
    let rows = taken
        .recv_timeout(TIMEOUT)
        .expect("the writer was not woken by its chunk's rows")
        .unwrap()
        .unwrap();
    assert_eq!(rows, [0, 1, 2], "the chunk whose read after it ran");
    writer.join().unwrap();
    // The last chunk's rows are queued; the read after it fails.
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 2);
    publish_now(&outlet, filled_page(3, 2));
    outlet.fail_producer(&statement, ExecError::internal("injected read failure"));
    let error = taken
        .recv_timeout(TIMEOUT)
        .expect("the writer was not woken by the failure")
        .expect_err("the chunk went out though the read after it failed");
    writer.join().unwrap();
    let error = crate::driver::DriverError::from(error).to_mysql_error();
    assert!(
        error.message.contains("injected read failure"),
        "{}",
        error.message
    );
}

/// The last fetch `NativeFetches` answers for each of `keys`' pages (one
/// BIGINT partition key per row), the window over `frame`, `pipelined` or
/// not, partitioned by that key: each page is seen once fetched, and the
/// fetch after the last ends the input, as the window route's reads.
fn native_fetch_targets(
    keys: &[&[i64]],
    frame: Option<tidb_planner_core_operator_logicalop::window::WindowFrame>,
    pipelined: bool,
) -> Vec<usize> {
    use tidb_expr::expression::Expression;
    let ctx = crate::StmtContext::for_query();
    let mut key = Column::new(1, FieldType::new(FieldTypeCode::LongLong));
    key.index = 0;
    let plan = NativeFetchPlan::of(
        vec![Expression::Column(key.clone())],
        vec![(key, false)],
        frame.as_ref(),
        pipelined,
        &ctx,
    )
    .unwrap();
    let mut fetches = NativeFetches::new(&plan).unwrap();
    let page = |keys: &[i64]| {
        let mut page = Chunk::new(&[FieldType::new(FieldTypeCode::LongLong)], keys.len(), 32);
        for &key in keys {
            page.append_int64(0, key);
        }
        page
    };
    let mut fetched = 1;
    fetches.see(&mut page(keys[0])).unwrap();
    (1..=keys.len())
        .map(|delivered| loop {
            match fetches.step(delivered, fetched).unwrap() {
                FetchStep::Done => break fetched,
                FetchStep::Fetch => {
                    fetched += 1;
                    match keys.get(fetched - 1) {
                        Some(keys) => fetches.see(&mut page(*keys)).unwrap(),
                        None => fetches.end(keys.len()),
                    }
                }
                FetchStep::See => panic!("page {delivered}: a fetched page not seen"),
            }
        })
        .collect()
}

// #229 design A: the native window's fetches, by its own condition, over
// pages of 4, 4, 4 and 2 rows whose partitions are rows 0..6, 6..12 and
// 12..14 (native's group checker, `VecGroupChecker`). The WindowExec (and
// the PipelinedWindowExec over an unbounded frame) fetches to the end of
// the partition of each page's last row (`window.rs` `consume_one_group`):
// page 2's partition ends in page 4. The PipelinedWindowExec over a ROWS
// frame fetches to the row its last row's frame needs, or the partition's
// end: `1 FOLLOWING .. 5 FOLLOWING` for row 7 needs row 12, past page 3;
// `CURRENT ROW` and `2 PRECEDING .. CURRENT ROW` the page after only. A
// partition that ends with the input ends at the fetch that ends it (5).
// A RANGE frame of bounded edges is not here: its fetches turn on the
// ORDER BY values (`native_fetches_follow_the_native_pipelined_window_over_a_range_frame`).
#[test]
fn native_fetches_follow_the_native_windows_condition() {
    use tidb_planner_core_operator_logicalop::window::{
        BoundType, FrameBound, FrameType, WindowFrame,
    };
    let keys: [&[i64]; 4] = [&[1, 1, 1, 1], &[1, 1, 2, 2], &[2, 2, 2, 2], &[3, 3]];
    let bound = |bound_type, num, unbounded| FrameBound {
        bound_type,
        num,
        unbounded,
        ..FrameBound::default()
    };
    let rows = |start, end| {
        Some(WindowFrame {
            frame_type: FrameType::Rows,
            start: Some(start),
            end: Some(end),
        })
    };
    let current = || bound(BoundType::CurrentRow, 0, false);
    let cases = [
        ("WindowExec", None, false, vec![2, 4, 4, 5]),
        (
            "WindowExec over a bounded frame",
            rows(current(), current()),
            false,
            vec![2, 4, 4, 5],
        ),
        ("pipelined, no frame", None, true, vec![2, 4, 4, 5]),
        (
            "pipelined, UNBOUNDED PRECEDING .. CURRENT ROW",
            rows(bound(BoundType::Preceding, 0, true), current()),
            true,
            vec![2, 4, 4, 5],
        ),
        (
            "pipelined, CURRENT ROW",
            rows(current(), current()),
            true,
            vec![2, 3, 4, 5],
        ),
        (
            "pipelined, 1 FOLLOWING .. 5 FOLLOWING",
            rows(
                bound(BoundType::Following, 1, false),
                bound(BoundType::Following, 5, false),
            ),
            true,
            vec![2, 4, 4, 5],
        ),
        (
            "pipelined, 2 PRECEDING .. CURRENT ROW",
            rows(bound(BoundType::Preceding, 2, false), current()),
            true,
            vec![2, 3, 4, 5],
        ),
    ];
    for (name, frame, pipelined, expected) in cases {
        assert_eq!(
            native_fetch_targets(&keys, frame, pipelined),
            expected,
            "{name}"
        );
    }
}

// The partition window knows the row counts of its sorted pages before it
// sees their rows (`NativeFetches::unseen`): a target that turns on no key
// of the next page is known without looking at it, so its Next takes no
// page ahead.
#[test]
fn native_fetches_need_not_see_a_page_whose_keys_do_not_matter() {
    let ctx = crate::StmtContext::for_query();
    let following = |num| tidb_planner_core_operator_logicalop::window::FrameBound {
        bound_type: tidb_planner_core_operator_logicalop::window::BoundType::Following,
        num,
        ..Default::default()
    };
    let frame = tidb_planner_core_operator_logicalop::window::WindowFrame {
        frame_type: tidb_planner_core_operator_logicalop::window::FrameType::Rows,
        start: Some(following(1)),
        end: Some(following(2)),
    };
    let mut key = Column::new(1, FieldType::new(FieldTypeCode::LongLong));
    key.index = 0;
    let plan =
        NativeFetchPlan::of(Vec::new(), vec![(key, false)], Some(&frame), true, &ctx).unwrap();
    let mut page = Chunk::new(&[FieldType::new(FieldTypeCode::LongLong)], 4, 32);
    for row in 0..4 {
        page.append_int64(0, row);
    }
    for known in [false, true] {
        let mut fetches = NativeFetches::new(&plan).unwrap();
        fetches.see(&mut page).unwrap();
        if known {
            fetches.unseen([4, 4]);
        }
        assert_eq!(
            fetches.step(1, 1).unwrap(),
            FetchStep::Fetch,
            "known {known}"
        );
        // Row 3's frame ends at row 5: on page 2 whatever its keys, or past
        // a partition that ends there.
        let next = if known {
            FetchStep::Done
        } else {
            FetchStep::See
        };
        assert_eq!(fetches.step(1, 2).unwrap(), next, "known {known}");
    }
}

/// A RANGE frame edge over the BIGINT ORDER BY key `key`, `descending` or
/// not, as the planner builds it: the current row's key plus or minus
/// `num` (`plan_builder/window.rs`: a PRECEDING edge subtracts over an
/// ascending key, a FOLLOWING edge adds; a descending key flips them).
pub(super) fn range_edge(
    key: &Column,
    bound_type: tidb_planner_core_operator_logicalop::window::BoundType,
    num: i64,
    descending: bool,
) -> tidb_planner_core_operator_logicalop::window::FrameBound {
    use tidb_expr::expression::Expression;
    use tidb_planner_core_operator_logicalop::window::{BoundType, FrameBound};
    let adds = (bound_type == BoundType::Following) != descending;
    let calc = tidb_expr::new_function_base(
        &tidb_exprctx::NoColumns,
        if adds { "plus" } else { "minus" },
        FieldType::new(FieldTypeCode::LongLong),
        vec![
            Expression::Column(key.clone()),
            Expression::Constant(tidb_expr::constant::Constant::new(
                tidb_datatype::Datum::Int(num),
                FieldType::new(FieldTypeCode::LongLong),
            )),
        ],
    )
    .unwrap();
    FrameBound {
        bound_type,
        num: num as u64,
        calc_funcs: vec![calc],
        is_explicit_range: true,
        ..FrameBound::default()
    }
}

/// `RANGE BETWEEN preceding PRECEDING AND following FOLLOWING` over `key`.
pub(super) fn range_frame(
    key: &Column,
    preceding: i64,
    following: i64,
    descending: bool,
) -> tidb_planner_core_operator_logicalop::window::WindowFrame {
    use tidb_planner_core_operator_logicalop::window::{BoundType, FrameType, WindowFrame};
    WindowFrame {
        frame_type: FrameType::Ranges,
        start: Some(range_edge(key, BoundType::Preceding, preceding, descending)),
        end: Some(range_edge(key, BoundType::Following, following, descending)),
    }
}

/// The RANGE tests' input columns: BIGINT `p` (the PARTITION BY key) and
/// `v` (the ORDER BY key).
fn range_input() -> (Column, Column) {
    let column = |slot: i64| {
        let mut column = Column::new(slot + 1, FieldType::new(FieldTypeCode::LongLong));
        column.index = slot;
        column
    };
    (column(0), column(1))
}

/// A page of `(p, v)` rows.
fn range_page(rows: &[(i64, i64)]) -> Chunk {
    let types = [
        FieldType::new(FieldTypeCode::LongLong),
        FieldType::new(FieldTypeCode::LongLong),
    ];
    let mut page = Chunk::new(&types, rows.len(), 32);
    for &(p, v) in rows {
        page.append_int64(0, p);
        page.append_int64(1, v);
    }
    page
}

/// A child returning `pages` of `(p, v)` rows in turn, then none, counting
/// its Nexts (the window's fetches).
struct RangePages {
    meta: ExecutorMeta,
    pages: VecDeque<Vec<(i64, i64)>>,
    fetches: Arc<AtomicUsize>,
}

impl Executor for RangePages {
    fn open(&mut self) -> Result<(), ExecError> {
        Ok(())
    }
    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        self.fetches.fetch_add(1, Ordering::SeqCst);
        req.reset();
        for (p, v) in self.pages.pop_front().unwrap_or_default() {
            req.append_int64(0, p);
            req.append_int64(1, v);
        }
        Ok(())
    }
    fn close(&mut self) -> Result<(), ExecError> {
        Ok(())
    }
    fn schema(&self) -> &Schema {
        self.meta.schema()
    }
    fn ret_field_types(&self) -> &[FieldType] {
        self.meta.ret_field_types()
    }
    fn init_cap(&self) -> usize {
        self.meta.init_cap()
    }
    fn max_chunk_size(&self) -> usize {
        self.meta.max_chunk_size()
    }
    fn new_chunk(&self) -> Chunk {
        self.meta.new_chunk()
    }
}

/// The MySQL code of a Next's failure.
fn range_failure(error: ExecError) -> u16 {
    crate::driver::DriverError::from(error)
        .to_mysql_error()
        .code
}

/// The fetches the native PipelinedWindowExec over `frame` (a ROW_NUMBER,
/// PARTITION BY `p` ORDER BY `v`, `descending` or not) has made when each
/// of its Nexts over `pages` returns a page, or the code of the Next that
/// failed (the last).
fn native_range_nexts(
    pages: &[&[(i64, i64)]],
    frame: &tidb_planner_core_operator_logicalop::window::WindowFrame,
    descending: bool,
) -> Vec<Result<usize, u16>> {
    use tidb_expr::expression::Expression;
    let ctx = crate::StmtContext::for_query();
    let (p, v) = range_input();
    let child_meta = ExecutorMeta::new(Schema::new(vec![p.clone(), v.clone()]), 1, 32, 32);
    let fetches = Arc::new(AtomicUsize::new(0));
    let child = RangePages {
        meta: child_meta,
        pages: pages.iter().map(|page| page.to_vec()).collect(),
        fetches: fetches.clone(),
    };
    let mut result = Column::new(3, FieldType::new(FieldTypeCode::LongLong));
    result.index = 2;
    let meta = ExecutorMeta::new(Schema::new(vec![p.clone(), v.clone(), result]), 2, 32, 32);
    let row_number =
        tidb_expression_aggregation::WindowFuncDesc::new(&ctx, "row_number", Vec::new(), false)
            .unwrap()
            .unwrap();
    let plan = tidb_executor_windows::WindowPlan {
        partition_by: vec![Expression::Column(p)],
        order_by: vec![(v, descending)],
        window_func_descs: vec![row_number],
        frame: Some(frame.clone()),
    };
    let mut window =
        tidb_executor_windows::build(meta, ctx, plan, Box::new(child), false, true).unwrap();
    window.open().unwrap();
    let mut req = window.new_chunk();
    let mut nexts = Vec::new();
    loop {
        match window.next(&mut req) {
            Ok(()) if req.num_rows() == 0 => break,
            Ok(()) => nexts.push(Ok(fetches.load(Ordering::SeqCst))),
            Err(error) => {
                nexts.push(Err(range_failure(error)));
                break;
            }
        }
    }
    window.close().unwrap();
    nexts
}

/// The window route's mirror of [`native_range_nexts`] (`NativeFetches`,
/// `FetchRule::Range`), its fetches made as `Run::look_ahead` makes them:
/// each page seen once fetched (`upfront`: every page seen, and the input's
/// end known, before the first Next asks).
fn mirrored_range_nexts(
    pages: &[&[(i64, i64)]],
    frame: &tidb_planner_core_operator_logicalop::window::WindowFrame,
    descending: bool,
    upfront: bool,
) -> Vec<Result<usize, u16>> {
    use tidb_expr::expression::Expression;
    let ctx = crate::StmtContext::for_query();
    let (p, v) = range_input();
    let plan = NativeFetchPlan::of(
        vec![Expression::Column(p)],
        vec![(v, descending)],
        Some(frame),
        true,
        &ctx,
    )
    .unwrap();
    let mut fetches = NativeFetches::new(&plan).unwrap();
    let statement = crate::StatementMemory::default();
    let seen = if upfront { pages.len() } else { 1 };
    for page in &pages[..seen] {
        fetches.see(&mut range_page(page)).unwrap();
    }
    if upfront {
        fetches.end(pages.len());
    }
    let mut fetched = 1;
    let mut nexts = Vec::new();
    for delivered in 1..=pages.len() {
        let next = loop {
            let step = fetches.step(delivered, fetched);
            fetches.charge(&statement).unwrap();
            match step {
                Ok(FetchStep::Done) => break Ok(fetched),
                Ok(FetchStep::Fetch) => {
                    fetched += 1;
                    if fetches.seen() < fetched {
                        match pages.get(fetched - 1) {
                            Some(page) => fetches.see(&mut range_page(page)).unwrap(),
                            None => fetches.end(pages.len()),
                        }
                    }
                }
                Ok(FetchStep::See) => panic!("page {delivered}: a fetched page not seen"),
                Err(error) => break Err(range_failure(error)),
            }
        };
        let failed = next.is_err();
        nexts.push(next);
        if failed {
            break;
        }
    }
    nexts
}

// #229: the native PipelinedWindowExec over a RANGE frame of bounded edges
// fetches, before each Next returns, as far as its own RANGE edges over
// the ORDER BY values need (`pipelined_window.rs` `get_start` / `get_end`
// in `enough_to_produce`), and its Nexts produce on past the row that frees
// the page (`produce`'s batch runs to the page end while rows are enough):
// the route replays those Nexts with native's RANGE code
// (`RangeFrameWindowProcessor::get_start_offset` / `get_end_offset`), so it
// fetches exactly as native, whether it sees each page as it fetches it or
// every page before. `RANGE 1 PRECEDING .. 2 FOLLOWING` over 4-row pages
// whose run of equal keys spans pages 2 and 3: page 1 is ready once a row
// whose frame starts past it is produced (`produce`'s `extend`), and row 4
// (key 4) needs the row past the run, on page 4, so Next 1 fetches all
// four pages and the fetch that ends the input (one fetch ahead, as before
// this, was 2), ascending and descending alike, and with partitions.
#[test]
fn native_fetches_follow_the_native_pipelined_window_over_a_range_frame() {
    let (_, v) = range_input();
    let ascending: [&[(i64, i64)]; 4] = [
        &[(0, 0), (0, 1), (0, 2), (0, 3)],
        &[(0, 4), (0, 4), (0, 4), (0, 4)],
        &[(0, 4), (0, 4), (0, 4), (0, 4)],
        &[(0, 5), (0, 9)],
    ];
    let negated: Vec<Vec<(i64, i64)>> = ascending
        .iter()
        .map(|page| page.iter().map(|&(p, v)| (p, -v)).collect())
        .collect();
    let negated: Vec<&[(i64, i64)]> = negated.iter().map(Vec::as_slice).collect();
    let partitions: [&[(i64, i64)]; 4] = [
        &[(1, 0), (1, 1), (1, 2), (1, 3)],
        &[(1, 4), (1, 4), (2, 0), (2, 0)],
        &[(2, 1), (2, 5), (2, 6), (2, 7)],
        &[(3, 0), (3, 1)],
    ];
    let cases: [(&str, &[&[(i64, i64)]], bool, bool); 3] = [
        ("ascending", &ascending, false, true),
        ("descending", &negated, true, true),
        ("partitions", &partitions, false, false),
    ];
    for (name, pages, descending, crosses) in cases {
        let frame = range_frame(&v, 1, 2, descending);
        let native = native_range_nexts(pages, &frame, descending);
        assert_eq!(native.len(), pages.len(), "{name}: {native:?}");
        if crosses {
            // Past the one fetch ahead the route made before.
            assert!(native[0] > Ok(2), "{name}: {native:?}");
        }
        for upfront in [false, true] {
            assert_eq!(
                mirrored_range_nexts(pages, &frame, descending, upfront),
                native,
                "{name}, upfront {upfront}"
            );
        }
    }
}

// The route's RANGE replay fails the Next whose native Next fails: native's
// own edge (`plus`, BIGINT 1690) overflows at the same row, in the same
// Next. Under `RANGE 1 PRECEDING .. 2 FOLLOWING` page 2 (rows 4..7) is
// ready once row 9 is produced (its frame starts at row 8), and Next 2's
// batch produces on to row 10 (its page's rows are enough), whose frame end
// `X + 2` overflows: native fails Next 2 there, not Next 1, and not at the
// row that freed the page. The replay asks native's code for the same
// edges, so its Next 2 fails with native's error.
#[test]
fn native_fetches_fail_at_the_next_the_native_range_frame_fails() {
    let (_, v) = range_input();
    let x = i64::MAX - 1;
    let pages: [&[(i64, i64)]; 4] = [
        &[(0, 0), (0, 1), (0, 2), (0, 3)],
        &[(0, 4), (0, 5), (0, 6), (0, 7)],
        &[(0, 8), (0, 9), (0, x), (0, x)],
        &[(0, x), (0, x)],
    ];
    let frame = range_frame(&v, 1, 2, false);
    let native = native_range_nexts(&pages, &frame, false);
    assert_eq!(native, [Ok(3), Err(1690)]);
    for upfront in [false, true] {
        assert_eq!(
            mirrored_range_nexts(&pages, &frame, false, upfront),
            native,
            "upfront {upfront}"
        );
    }
}

// The run reads ahead of the writer by at most the one page a sink task
// holds: no page is accepted while no writer waits, whether the writer left
// the rest of a page queued or took its last page whole.
#[test]
fn a_filled_outlet_accepts_no_page_while_no_writer_waits() {
    let outlet = Arc::new(Outlet::new().filled(8));
    let (wake, wakes) = mpsc::channel();
    let waker = futures::task::waker(Arc::new(PollWake(wake)));
    let mut cx = Context::from_waker(&waker);
    // Before any writer: the first page waits.
    let mut first = Box::pin(outlet.publish(filled_page(0, 3)));
    assert!(
        first.as_mut().poll(&mut cx).is_pending(),
        "a page was accepted before the writer"
    );
    // A writer asks for two rows: the page goes in, the writer takes two.
    let (writer, taken) = filled_writer(&outlet, 2);
    wakes
        .recv_timeout(TIMEOUT)
        .expect("the waiting publisher missed the writer");
    assert!(matches!(first.as_mut().poll(&mut cx), Poll::Ready(Ok(()))));
    assert_eq!(
        taken.recv_timeout(TIMEOUT).unwrap().unwrap().unwrap(),
        [0, 1]
    );
    writer.join().unwrap();
    // The writer left the rest of the page and its demand: the next page waits.
    assert_eq!(lock(&outlet.state).wanted, 0);
    let mut second = Box::pin(outlet.publish(filled_page(3, 3)));
    assert!(
        second.as_mut().poll(&mut cx).is_pending(),
        "a page was accepted past the rest of a page"
    );
    // The writer takes the rest, the page's last row, and leaves the queue empty.
    let rest = outlet.take_rows(1).unwrap().unwrap();
    assert_eq!(filled_rows(&rest), [2]);
    assert_eq!(lock(&outlet.state).queued_rows, 0);
    let _ = wakes.try_recv();
    assert!(
        second.as_mut().poll(&mut cx).is_pending(),
        "a page was accepted after a whole page was taken"
    );
    // The next writer lets it in.
    let (writer, taken) = filled_writer(&outlet, 3);
    wakes
        .recv_timeout(TIMEOUT)
        .expect("the waiting publisher missed the writer");
    assert!(matches!(second.as_mut().poll(&mut cx), Poll::Ready(Ok(()))));
    assert_eq!(
        taken.recv_timeout(TIMEOUT).unwrap().unwrap().unwrap(),
        [3, 4, 5]
    );
    writer.join().unwrap();
}

// While the writer waits, pages are accepted only until its rows are queued
// (the last may run past them); then none, even before the woken writer
// takes them. The writer's wait is set here directly: the window between its
// wake and its take.
#[test]
fn a_filled_outlet_stops_at_the_waiting_writers_rows() {
    let outlet = Outlet::new().filled(8);
    lock(&outlet.state).wanted = 4;
    for start in [0, 3] {
        publish_now(&outlet, filled_page(start, 3));
    }
    assert_eq!(lock(&outlet.state).queued_rows, 6);
    let (wake, _wakes) = mpsc::channel();
    let waker = futures::task::waker(Arc::new(PollWake(wake)));
    let mut cx = Context::from_waker(&waker);
    let mut third = Box::pin(outlet.publish(filled_page(6, 3)));
    assert!(
        third.as_mut().poll(&mut cx).is_pending(),
        "a page was accepted past the writer's rows"
    );
    let taken = outlet.take_rows(4).unwrap().unwrap();
    assert_eq!(filled_rows(&taken), [0, 1, 2, 3]);
    assert_eq!(lock(&outlet.state).wanted, 0);
    assert!(third.as_mut().poll(&mut cx).is_pending());
}

// The waiting writer returns once its rows are there: a publication short
// of them leaves it waiting, the one that reaches them wakes it.
#[test]
fn a_filled_outlet_wakes_its_writer_when_its_rows_are_there() {
    let outlet = Arc::new(Outlet::new().filled(8));
    let (writer, taken) = filled_writer(&outlet, 4);
    until_writer_waits(&outlet, 4);
    for value in 0..3 {
        publish_now(&outlet, filled_page(value, 1));
        assert!(
            taken.recv_timeout(Duration::from_millis(50)).is_err(),
            "the writer returned with {} rows",
            value + 1
        );
    }
    assert_eq!(lock(&outlet.state).wanted, 4);
    publish_now(&outlet, filled_page(3, 1));
    let rows = taken
        .recv_timeout(TIMEOUT)
        .expect("the writer was not woken")
        .unwrap();
    assert_eq!(rows.unwrap(), [0, 1, 2, 3]);
    writer.join().unwrap();
}

// After a failure the writer receives the accepted rows first, short of
// its chunk and before the run ends, then the failure.
#[test]
fn a_filled_outlet_delivers_accepted_rows_before_a_failure() {
    let outlet = Arc::new(Outlet::new().filled(8));
    let statement = crate::StatementMemory::default();
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 8);
    publish_now(&outlet, filled_page(0, 3));
    outlet.fail_producer(&statement, ExecError::internal("injected filled failure"));
    let rows = taken
        .recv_timeout(TIMEOUT)
        .expect("the accepted rows waited for the end");
    assert_eq!(rows.unwrap().unwrap(), [0, 1, 2]);
    writer.join().unwrap();
    outlet.finish();
    let Err(error) = outlet.take_rows(8) else {
        panic!("the writer received rows");
    };
    let error = crate::driver::DriverError::from(error).to_mysql_error();
    assert!(
        error.message.contains("injected filled failure"),
        "{}",
        error.message
    );
}

// A KILL (or a stop) does not deliver the queued rows: the close takes
// them, the writer receives the KILL, and the pages are released.
#[test]
fn a_filled_outlet_kill_does_not_deliver_its_queued_rows() {
    let outlet = Arc::new(Outlet::new().filled(8));
    lock(&outlet.state).wanted = 8;
    let queued = [0, 3].map(|start| {
        let page = filled_page(start, 3);
        let alive = Arc::downgrade(&page);
        publish_now(&outlet, page);
        alive
    });
    lock(&outlet.state).wanted = 0;
    let pages = outlet.close(Some(ExecError::internal("injected filled kill")));
    assert_eq!(pages.len(), 2);
    assert_eq!(lock(&outlet.state).queued_rows, 0);
    let Err(error) = outlet.take_rows(8) else {
        panic!("the writer received rows");
    };
    let error = crate::driver::DriverError::from(error).to_mysql_error();
    assert!(
        error.message.contains("injected filled kill"),
        "{}",
        error.message
    );
    drop(pages);
    assert!(
        queued.iter().all(|page| page.strong_count() == 0),
        "the queued pages were not released"
    );
}

// A KILL wakes the filled outlet's writer blocked in `take` with fewer rows
// queued than it asks for: the writer receives the KILL (1317), no row is
// delivered, and the queued pages are released through `killed_pages`.
#[test]
fn a_kill_wakes_a_filled_writer_waiting_for_its_rows() {
    let outlet = Arc::new(Outlet::new().filled(8));
    let statement = crate::StatementMemory::default();
    let subscribed = Arc::downgrade(&outlet);
    let _subscription = statement.sql_killer().subscribe_kill(move |error| {
        if let Some(outlet) = subscribed.upgrade() {
            outlet.interrupt(error.into());
        }
    });
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 8);
    let queued = [0, 3].map(|start| {
        let page = filled_page(start, 3);
        let alive = Arc::downgrade(&page);
        publish_now(&outlet, page);
        alive
    });
    assert_eq!(lock(&outlet.state).queued_rows, 6);
    assert_eq!(lock(&outlet.state).wanted, 8, "the writer returned");

    statement
        .sql_killer()
        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
    let result = taken
        .recv_timeout(TIMEOUT)
        .expect("the KILL did not wake the writer");
    writer.join().unwrap();
    let Err(error) = result else {
        panic!("the writer received rows: {result:?}");
    };
    assert_eq!(
        crate::driver::DriverError::from(error)
            .to_mysql_error()
            .code,
        1317
    );
    outlet.join_killed_page_release();
    let state = lock(&outlet.state);
    assert!(state.killed_pages.is_none() && state.queue.is_empty() && state.queued_rows == 0);
    drop(state);
    assert!(
        queued.iter().all(|page| page.strong_count() == 0),
        "the queued pages were not released"
    );
}

#[test]
fn output_page_is_released_after_its_last_partial_delivery() {
    let outlet = Outlet::new();
    let page = Arc::new(
        RecordBatch::try_from_iter([("b", Arc::new(Int64Array::from(vec![1_i64, 2])) as ArrayRef)])
            .unwrap(),
    );
    let alive = Arc::downgrade(&page);
    futures::executor::block_on(outlet.publish(page)).unwrap();

    let (first, first_rows) = outlet.take(1).unwrap().unwrap();
    let (last, last_rows) = outlet.take(1).unwrap().unwrap();
    assert!(Arc::ptr_eq(&first, &last));
    assert_eq!((first_rows, last_rows), (0..1, 1..2));
    drop(first);
    assert!(alive.upgrade().is_some());
    drop(last);
    assert!(alive.upgrade().is_none());
}

// Count native Executor::next itself. A call served entirely by a buffered
// SelectResponse never reaches the transport probe in BlockingCop.
struct CountNativeNext {
    reader: Box<dyn Executor>,
    calls: Arc<AtomicUsize>,
}

impl Executor for CountNativeNext {
    fn open(&mut self) -> Result<(), ExecError> {
        self.reader.open()
    }
    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.reader.next(req)
    }
    fn close(&mut self) -> Result<(), ExecError> {
        self.reader.close()
    }
    fn schema(&self) -> &Schema {
        self.reader.schema()
    }
    fn ret_field_types(&self) -> &[FieldType] {
        self.reader.ret_field_types()
    }
    fn init_cap(&self) -> usize {
        self.reader.init_cap()
    }
    fn max_chunk_size(&self) -> usize {
        self.reader.max_chunk_size()
    }
    fn new_chunk(&self) -> Chunk {
        self.reader.new_chunk()
    }
}

// A read that is queued, or waits for the source, when a KILL stops the
// statement makes no native Next, although the native reader still has its
// rows buffered.
#[test]
fn window_queued_read_checks_retirement_at_native_next() {
    let BlockedReader {
        mut executor,
        parent,
        reads,
        ..
    } = blocking_reader();
    let calls = Arc::new(AtomicUsize::new(0));
    {
        let mut source = lock(&executor.source);
        let empty = RangePages {
            meta: executor.meta.clone(),
            pages: VecDeque::new(),
            fetches: Arc::default(),
        };
        let reader = std::mem::replace(&mut source.reader, Box::new(empty));
        source.reader = Box::new(CountNativeNext {
            reader,
            calls: calls.clone(),
        });
    }
    // Every read is a queued step, also while the writer waits.
    host_run::run_steps_off_writer(true);
    executor.open().unwrap();
    host_run::run_steps_off_writer(false);
    let generation = executor.statement.coprocessor_request_cancellation();
    let outlet = executor.test_outlet().clone();
    let source = executor.source.clone();
    // The native chunk holds 32 rows. The next 64 are already buffered by
    // the TableReader, independent of transport cancellation.
    while_answering(
        || assert_writer_rows(&mut executor, 1..=32, 32),
        || {
            native_read(&reads)
                .end
                .send(ReadEnd::Page(rows_in(0..96, true)))
                .unwrap();
        },
    );
    // The first Next read the second page too. It waits to be published, and
    // no read follows it before the writer takes it.
    wait_for_state(&outlet, |state| holding(state, 1, 1));
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    std::thread::scope(|threads| {
        let (locked, acquired) = mpsc::channel();
        let observed = &outlet;
        let hold = threads.spawn(move || {
            let _held = lock(&source);
            locked.send(()).unwrap();
            // Release the queued read only after the production retirement
            // path has cancelled this exact Open generation.
            assert!(generation.unary_cancellation().wait_timeout(STATE_WAIT));
            assert!(
                !lock(&observed.state).finished,
                "producer abandoned a queued read"
            );
        });
        acquired.recv_timeout(TIMEOUT).unwrap();
        let next = threads.spawn(|| failed_next(&mut executor));
        // The writer took the second page, so the run reads again: that read
        // is queued, or waits for the source.
        wait_for_state(&outlet, |state| {
            state.accepted == 2
                && state
                    .help
                    .as_ref()
                    .is_some_and(|help| !help.io.is_empty() || help.running > 0)
        });
        send_kill(&parent);
        hold.join().unwrap();
        assert_eq!(next.join().unwrap(), (1317, 0));
    });
    executor.close().unwrap();
    let state = lock(&outlet.state);
    assert!(state.finished && state.closed);
    assert!(state.page.is_none() && state.remainder.is_none() && state.queue.is_empty());
    assert_eq!(
        calls.load(Ordering::Relaxed),
        2,
        "a native Next after the KILL"
    );
    assert!(matches!(reads.try_recv(), Err(mpsc::TryRecvError::Empty)));
}

// Each Next of the window reads one page past the rows it returns, as the
// native window's fetch, and the run reads no further while the writer is
// away.
#[test]
fn window_reads_one_page_past_its_writers_rows() {
    let BlockedReader {
        mut executor,
        reads,
        ..
    } = blocking_reader();
    executor.open().unwrap();
    let page = |start| ReadEnd::Page(rows_from(start, true));
    while_answering(
        || assert_writer_rows(&mut executor, 1..=32, 32),
        || {
            for start in [0, 32] {
                native_read(&reads).end.send(page(start)).unwrap();
            }
        },
    );
    // The second page is read and waits to be published: no read follows it
    // until a writer asks for its rows.
    wait_for_outlet(&executor, |state| holding(state, 1, 1));
    assert!(matches!(reads.try_recv(), Err(mpsc::TryRecvError::Empty)));
    while_answering(
        || assert_writer_rows(&mut executor, 33..=64, 32),
        || native_read(&reads).end.send(page(64)).unwrap(),
    );
    wait_for_outlet(&executor, |state| holding(state, 2, 1));
    assert!(matches!(reads.try_recv(), Err(mpsc::TryRecvError::Empty)));
    while_answering(
        || assert_writer_rows(&mut executor, 65..=96, 32),
        || native_read(&reads).end.send(ReadEnd::Eof).unwrap(),
    );
    let mut req = executor.new_chunk();
    executor.next(&mut req).unwrap();
    assert_eq!(req.num_rows(), 0);
    assert!(matches!(reads.try_recv(), Err(mpsc::TryRecvError::Empty)));
    executor.close().unwrap();
}

// Feed the next real coprocessor result (or its terminal storage error)
// only when the test releases it. Dropping the sender supplies native EOF.
type CopStep = Result<QueryResultSubset, QueryResponseError>;

#[derive(Debug, Clone)]
pub(super) struct ScriptedCop(pub(super) Arc<Mutex<mpsc::Receiver<CopStep>>>);

impl Client for ScriptedCop {
    fn send(&self, _: &TransportRequest) -> Box<dyn Response + Send> {
        Box::new(self.clone())
    }

    fn is_request_type_supported(&self, _: i64, _: i64) -> bool {
        true
    }
}

impl Response for ScriptedCop {
    fn next(&mut self) -> Result<Option<QueryResultSubset>, QueryResponseError> {
        match lock(&self.0).recv_timeout(TIMEOUT) {
            Ok(step) => step.map(Some),
            Err(mpsc::RecvTimeoutError::Disconnected) => Ok(None),
            Err(mpsc::RecvTimeoutError::Timeout) => Err(QueryResponseError::Source(
                "test cop response timed out".into(),
            )),
        }
    }

    fn close(&mut self) -> Result<(), QueryResponseError> {
        Ok(())
    }
}

fn scripted_reader() -> (
    Box<SqlWindow>,
    crate::StatementMemory,
    mpsc::Sender<CopStep>,
) {
    let (steps, reads) = mpsc::channel();
    let (executor, parent) = reader_for(Arc::new(ScriptedCop(Arc::new(Mutex::new(reads)))));
    (executor, parent, steps)
}

fn rows_from(start: i64, passes_selection: bool) -> QueryResultSubset {
    rows_in(start..start + 32, passes_selection)
}

fn rows_in(range: Range<i64>, passes_selection: bool) -> QueryResultSubset {
    use tidb_datatype::Datum;
    let rows = range
        .map(|a| {
            vec![
                Datum::Int(a),
                Datum::Int(if passes_selection { a + 1 } else { a }),
            ]
        })
        .collect::<Vec<_>>();
    crate::test_region::canned_rows(&rows)
}

fn storage_failure() -> QueryResponseError {
    QueryResponseError::Sql {
        code: 1205,
        message: "injected storage lock wait timeout".into(),
    }
}

fn wait_for_outlet(executor: &SqlWindow, predicate: impl Fn(&OutletState) -> bool) {
    wait_for_state(executor.test_outlet(), predicate);
}

fn wait_for_state(outlet: &Outlet, predicate: impl Fn(&OutletState) -> bool) {
    let (state, _) = outlet
        .changed
        .wait_timeout_while(lock(&outlet.state), STATE_WAIT, |state| !predicate(state))
        .unwrap();
    assert!(
        predicate(&state),
        "producer did not reach the expected outlet state"
    );
}

fn writer_rows(output: &Chunk) -> impl Iterator<Item = (i64, i64)> + '_ {
    (0..output.num_rows()).map(|index| {
        let row = output.get_row(index);
        (row.get_int64(0), row.get_int64(1))
    })
}

/// The next chunk holds the row `(b - 1, b, 1)` for every `b` of `wanted`:
/// [`window_with_native_reader`]'s `(a, b, rn)` over [`rows_from`]'s rows.
fn assert_writer_rows(executor: &mut SqlWindow, wanted: RangeInclusive<i64>, required: isize) {
    let mut req = executor.new_chunk();
    req.set_required_rows(required, executor.max_chunk_size());
    executor.next(&mut req).unwrap();
    let observed: Vec<_> = (0..req.num_rows())
        .map(|index| {
            let row = req.get_row(index);
            [0, 1, 2].map(|column| row.get_int64(column))
        })
        .collect();
    assert_eq!(observed, wanted.map(|b| [b - 1, b, 1]).collect::<Vec<_>>());
}

// A window's filled outlet accepts a page only while its writer waits for more
// rows than are queued. Before a writer comes, each sink task holds its first
// page in a waiting publish and the producer gave its poll up.
fn holding(state: &OutletState, accepted: usize, publishers: usize) -> bool {
    state.parked && state.accepted == accepted && state.blocked.len() == publishers
}

fn assert_writer_storage_error(executor: &mut SqlWindow) {
    let mut req = executor.new_chunk();
    let error =
        crate::driver::DriverError::from(executor.next(&mut req).unwrap_err()).to_mysql_error();
    assert_eq!(error.code, 1205);
    assert_eq!(error.message, "injected storage lock wait timeout");
    assert_eq!(req.num_rows(), 0);
}

// Two tasks wait with a page each while the writer is away: one page fills
// the outlet, the other waits for its turn. No pool worker waits with them:
// another statement's fragment, on the same pool, runs to its end meanwhile.
// The writer then receives every row once, in read order.
#[test]
fn pull_tasks_waiting_for_the_writer_let_another_statement_run() {
    in_time(Duration::from_secs(60), || {
        let mut long = ordered_pull(2);
        for start in [0, 32, 64, 96] {
            long.steps.send(Ok(rows_from(start, true))).unwrap();
        }
        long.end_input();
        long.open();
        long.start_reads();
        let parked = |state: &OutletState| {
            state.accepted == 1
                && state.page.is_some()
                && ordered_waiters(state) == 1
                && state.retired_producers == 0
        };
        assert!(wait_on(&long.outlet, STATE_WAIT, parked));

        let mut short = ordered_pull(2);
        short.steps.send(Ok(rows_in(900..901, true))).unwrap();
        short.end_input();
        short.open();
        assert_eq!(short.chunks(32), [vec![901]]);
        short.fragment.close().unwrap();
        let outlet = long.outlet.get().unwrap().clone();
        assert!(parked(&lock(&outlet.state)));

        assert_eq!(long.chunks(32), pages_from([1, 33, 65, 97]));
        {
            let state = lock(&outlet.state);
            assert!(state.finished && state.error.is_none());
            assert_eq!((state.retired_producers, state.accepted), (1, 4));
            assert!(state.blocked.is_empty() && state.page.is_none());
        }
        long.fragment.close().unwrap();
    });
}

/// The Selection `a < b` over the pages `executor`'s reader returns, for two
/// tasks, and the schema of those pages.
fn selection_over_reader(
    executor: &SqlWindow,
    memory: &HostMemory,
) -> (SharedPipeOp<TiForthTypes>, SchemaRef) {
    let source = lock(&executor.source);
    let fields = input_fields(source.reader.as_ref()).unwrap();
    let input = LogicalSchema::new(&fields).unwrap();
    let [a, b] = [0, 1].map(|slot| BoundExpression::column(slot, input).unwrap());
    let less =
        BoundExpression::call(tiforth_functions::scalar::ScalarFunction::LtI64, [a, b]).unwrap();
    let plan = selection_pipe::SelectionPlan::compile(&[less], input).unwrap();
    let selection = selection_pipe::SelectionPipe::from_bound(plan, memory.clone(), 2)
        .with_compacted_survivors();
    (Arc::new(selection), page_schema(input))
}

/// A native child whose every page lacks the Selection's input column.
struct InvalidPages;

impl host_run::NativeRead for InvalidPages {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        Ok(Some(Arc::new(RecordBatch::new_empty(Arc::new(
            ArrowSchema::empty(),
        )))))
    }
}

#[test]
fn two_tasks_peer_cancellation_cannot_replace_original_bp_error() {
    let (executor, _, _) = scripted_reader();
    let statement = executor.statement.clone();
    let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
    // The Selection's own error for an input without its column.
    let (selection, _) = selection_over_reader(&executor, &memory);
    let invalid = Arc::new(RecordBatch::new_empty(Arc::new(ArrowSchema::empty())));
    let error = selection
        .pipe(
            &host_run::context::<TiForthTypes>(),
            0,
            Some(tiforth_operator::Batch::all(invalid)),
        )
        .err()
        .expect("the Selection must reject a missing input column");
    let expected = crate::driver::DriverError::from(window::diagnostic_error(&statement, error))
        .to_mysql_error();
    // Either task may fail first; its peer is cancelled inside BP.
    for _ in 0..20 {
        let (selection, _) = selection_over_reader(&executor, &memory);
        let mut run = host_run::StatementRound::open(
            &statement,
            host_run::RunOptions {
                on_demand: false,
                step_events: false,
                fill: 0,
            },
        );
        let host = run.host("tidb-tiforth-reader", 1);
        let reader: Arc<Mutex<dyn host_run::NativeRead>> = Arc::new(Mutex::new(InvalidPages));
        let input = host.input::<TiForthTypes>("host reader", reader);
        let sink = host.statement_outlet::<TiForthTypes>(2);
        let scope = statement.clone();
        run.spawn(async move {
            let pipeline = broken_pipeline::Pipeline::new(
                "Selection",
                vec![broken_pipeline::PipelineChannel::new(
                    input,
                    vec![selection],
                )],
                sink,
            );
            let result = host
                .run(&pipeline, 2, &host_run::context::<TiForthTypes>())
                .await;
            drop(pipeline);
            host.join().await;
            result
                .map(drop)
                .map_err(|error| window::diagnostic_error(&scope, error))
        });
        let actual = crate::driver::DriverError::from(run.take(1).err().expect("the BP error"))
            .to_mysql_error();
        assert_eq!(actual, expected);
    }
}

/// A dop-2 native child: the first read returns a page; the second waits
/// for `fail` and then fails.
struct FailSecondRead {
    page: Page,
    reads: Arc<AtomicUsize>,
    started: mpsc::Sender<()>,
    fail: Option<mpsc::Receiver<()>>,
}

fn native_failure() -> ExecError {
    ExecError::internal("injected native read failure")
}

impl host_run::NativeRead for FailSecondRead {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        match self.reads.fetch_add(1, Ordering::SeqCst) {
            0 => Ok(Some(self.page.clone())),
            1 => {
                self.started.send(()).unwrap();
                let fail = self.fail.take().unwrap();
                fail.recv_timeout(TIMEOUT).expect("fail the second read");
                Err(native_failure())
            }
            _ => Ok(None),
        }
    }
}

/// Holds the first page any task brings it until released: that task is
/// running inside the pipeline, in a BP callback.
struct HoldFirstPage {
    entered: Mutex<Option<mpsc::Sender<()>>>,
    release: Mutex<Option<mpsc::Receiver<()>>>,
}

impl broken_pipeline::PipeOperator<TiForthTypes> for HoldFirstPage {
    fn name(&self) -> &str {
        "hold the first page"
    }

    fn pipe(
        &self,
        _: &broken_pipeline::TaskContext<TiForthTypes>,
        _: broken_pipeline::TaskId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        let release = lock(&self.release).take();
        if let Some(release) = release {
            lock(&self.entered).take().unwrap().send(()).unwrap();
            release
                .recv_timeout(TIMEOUT)
                .expect("release the running task");
        }
        Ok(match input {
            Some(page) => OpOutput::PipeEven(page),
            None => OpOutput::PipeSinkNeedsMore,
        })
    }
}

#[test]
fn two_tasks_native_read_error_wins_over_running_peer_cancellation() {
    // Two BP tasks: one is inside a pipe when the other's native read fails.
    // The run stops while that callback still runs; once it returns, BP
    // cancels it. The statement must report the native error, not the
    // cancellation and not BP's "TiDB native input failed".
    let (executor, _, _) = scripted_reader();
    let statement = executor.statement.clone();
    let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
    let expected = crate::driver::DriverError::from(native_failure()).to_mysql_error();
    for _ in 0..10 {
        let (selection, schema) = selection_over_reader(&executor, &memory);
        let (entered, running) = mpsc::channel();
        let (release, held) = mpsc::channel();
        let pipes: Vec<SharedPipeOp<TiForthTypes>> = vec![
            Arc::new(HoldFirstPage {
                entered: Mutex::new(Some(entered)),
                release: Mutex::new(Some(held)),
            }),
            selection,
        ];
        let mut run = host_run::StatementRound::open(
            &statement,
            host_run::RunOptions {
                on_demand: false,
                step_events: false,
                fill: 0,
            },
        );
        let host = run.host("tidb-tiforth-reader", 1);
        let reads = Arc::new(AtomicUsize::new(0));
        let (started, reading) = mpsc::channel();
        let (fail, failing) = mpsc::channel();
        let reader: Arc<Mutex<dyn host_run::NativeRead>> = Arc::new(Mutex::new(FailSecondRead {
            page: Arc::new(RecordBatch::new_empty(schema)),
            reads: reads.clone(),
            started,
            fail: Some(failing),
        }));
        let input = host.input::<TiForthTypes>("host reader", reader);
        let sink = host.statement_outlet::<TiForthTypes>(2);
        let scope = statement.clone();
        run.spawn(async move {
            let pipeline = broken_pipeline::Pipeline::new(
                "Selection",
                vec![broken_pipeline::PipelineChannel::new(input, pipes)],
                sink,
            );
            let result = host
                .run(&pipeline, 2, &host_run::context::<TiForthTypes>())
                .await;
            drop(pipeline);
            host.join().await;
            result
                .map(drop)
                .map_err(|error| window::diagnostic_error(&scope, error))
        });
        running
            .recv_timeout(TIMEOUT)
            .expect("a task runs the first page");
        reading.recv_timeout(TIMEOUT).expect("the other task reads");
        fail.send(()).unwrap();
        let outlet = run.outlet().clone();
        {
            let (state, _) = outlet
                .changed
                .wait_timeout_while(lock(&outlet.state), TIMEOUT, |state| state.error.is_none())
                .unwrap();
            assert!(state.error.is_some(), "the native error was not recorded");
            assert!(
                !state.finished,
                "the run ended while a task was still running"
            );
        }
        release.send(()).unwrap();
        let actual = crate::driver::DriverError::from(run.take(1).err().expect("the native error"))
            .to_mysql_error();
        assert_eq!(actual, expected);
        assert_eq!(
            reads.load(Ordering::SeqCst),
            2,
            "the native child was called after its failure"
        );
    }
}

/// Native pages of four rows: 0..4, 4..8, 8..12.
#[derive(Default)]
struct FourRowPages {
    next: i64,
}

impl host_run::NativeRead for FourRowPages {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        if self.next == 12 {
            return Ok(None);
        }
        let values = (self.next..self.next + 4).collect::<Vec<_>>();
        self.next += 4;
        Ok(Some(Arc::new(
            RecordBatch::try_from_iter([("a", Arc::new(Int64Array::from(values)) as ArrayRef)])
                .unwrap(),
        )))
    }
}

// An on-demand writer that, after a close, waits for a running step to
// return takes no work in that wait, so it is not counted as an idle
// waiting thread: a step queued meanwhile gets a lane pull at once instead
// of waiting for the writer to return.
#[test]
fn an_on_demand_writer_waiting_for_a_running_step_leaves_queued_steps_to_the_lanes() {
    for _ in 0..10 {
        let outlet = Arc::new(Outlet::new().on_demand());
        let lane = Arc::new(LanePool::new("tidb-tiforth-help-test", 2));
        let pulls = Arc::downgrade(&outlet);
        let pull_lane = Arc::downgrade(&lane);
        outlet.set_repost(Arc::new(move |io, _queue| {
            let (Some(outlet), Some(lane)) = (pulls.upgrade(), pull_lane.upgrade()) else {
                return;
            };
            lane.submit(move || {
                if let Some(step) = outlet.pop_step(io) {
                    step();
                    outlet.step_done();
                }
            })
            .unwrap();
        }));
        let (release_first, held) = mpsc::channel::<()>();
        let (first_started, first) = mpsc::channel();
        // Queued while no writer waits: the gate is closed.
        let missing = outlet.queue_step(
            false,
            false,
            Box::new(move || {
                let _ = first_started.send(());
                let _ = held.recv();
            }),
        );
        assert_eq!(missing, [0, 0]);
        // The close opens the gate and the first step runs on a lane.
        let _ = outlet.close(None);
        first
            .recv_timeout(TIMEOUT)
            .expect("the first step did not start");
        let writer_outlet = outlet.clone();
        let writer = std::thread::spawn(move || matches!(writer_outlet.take(1), Ok(None)));
        while lock(&outlet.state).help.as_ref().unwrap().waiting == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        let (second_started, second) = mpsc::channel();
        let missing = outlet.queue_step(
            false,
            false,
            Box::new(move || {
                let _ = second_started.send(());
            }),
        );
        let repost = lock(&outlet.state)
            .help
            .as_ref()
            .unwrap()
            .repost
            .clone()
            .unwrap();
        for _ in 0..missing[0] {
            repost(false, false);
        }
        second
            .recv_timeout(TIMEOUT)
            .expect("a step queued while the writer waited for a running step got no lane");
        release_first.send(()).unwrap();
        assert!(writer.join().unwrap(), "take did not end at the close");
        assert_eq!(lock(&outlet.state).help.as_ref().unwrap().idle, 0);
    }
}

/// Emits the second input as an empty page, then that input's rows.
#[derive(Default)]
struct EmptyPageFirst {
    inputs: AtomicUsize,
    held: Mutex<Option<Batch>>,
}

impl broken_pipeline::PipeOperator<TiForthTypes> for EmptyPageFirst {
    fn name(&self) -> &str {
        "empty page first"
    }

    fn pipe(
        &self,
        _: &broken_pipeline::TaskContext<TiForthTypes>,
        _: broken_pipeline::TaskId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        Ok(match input {
            Some(page) if self.inputs.fetch_add(1, Ordering::SeqCst) == 1 => {
                let empty = page.narrow(0, 0).expect("no row of the input");
                *lock(&self.held) = Some(page);
                OpOutput::SourcePipeHasMore(empty)
            }
            Some(page) => OpOutput::PipeEven(page),
            None => OpOutput::PipeEven(lock(&self.held).take().expect("the held input")),
        })
    }
}

/// One run whose operator emits an empty page in the middle of the stream;
/// the rows of every page the writer takes, as the native writer reads
/// them: an empty delivery would be its end of input.
fn rows_around_an_empty_page(on_demand: bool) -> Vec<i64> {
    let (executor, _, _) = scripted_reader();
    let statement = executor.statement.clone();
    let mut run = host_run::StatementRound::open(
        &statement,
        host_run::RunOptions {
            on_demand,
            step_events: false,
            fill: 0,
        },
    );
    let host = run.host("tidb-tiforth-reader", 1);
    let reader: Arc<Mutex<dyn host_run::NativeRead>> =
        Arc::new(Mutex::new(FourRowPages::default()));
    let input = host.input::<TiForthTypes>("host reader", reader);
    let pipes: Vec<broken_pipeline::SharedPipeOp<TiForthTypes>> =
        vec![Arc::new(EmptyPageFirst::default())];
    let sink = host.statement_outlet::<TiForthTypes>(1);
    let scope = statement.clone();
    run.spawn(async move {
        let pipeline = broken_pipeline::Pipeline::new(
            "empty page in the middle",
            vec![broken_pipeline::PipelineChannel::new(input, pipes)],
            sink,
        );
        let result = host
            .run(&pipeline, 1, &host_run::context::<TiForthTypes>())
            .await;
        drop(pipeline);
        host.join().await;
        result
            .map(drop)
            .map_err(|error| window::diagnostic_error(&scope, error))
    });
    let mut rows = Vec::new();
    while let Some((page, range)) = run.take(1024).unwrap() {
        if range.is_empty() {
            break;
        }
        let column = page
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        rows.extend(range.map(|row| column.value(row)));
    }
    // The run ended as done before the writer closed it: finished, not
    // failed, with one accepted delivery per non-empty page.
    {
        let state = lock(&run.outlet().state);
        assert!(
            state.finished && state.error.is_none() && !state.closed,
            "the run did not end as done"
        );
        assert_eq!(state.accepted, 3);
    }
    rows
}

#[test]
fn an_on_demand_run_does_not_deliver_an_empty_page() {
    assert_eq!(rows_around_an_empty_page(true), (0..12).collect::<Vec<_>>());
}

#[test]
fn a_read_ahead_run_does_not_deliver_an_empty_page() {
    assert_eq!(
        rows_around_an_empty_page(false),
        (0..12).collect::<Vec<_>>()
    );
}

#[test]
fn window_storage_error_before_first_page_is_not_eof() {
    let (mut executor, _, steps) = scripted_reader();
    steps.send(Err(storage_failure())).unwrap();
    executor.open().unwrap();
    assert_writer_storage_error(&mut executor);
    wait_for_outlet(&executor, |state| state.finished && state.accepted == 0);
    executor.close().unwrap();
}

// The writer fails on the first page it converts: the partition window's
// JSON result, declared a string here. The run ends, no page waits for the
// writer any more, and the next Next returns the same error.
#[test]
fn window_writer_error_discards_the_pages_that_wait() {
    let (mut executor, _, steps) = scripted_reader();
    for start in [0, 32, 64] {
        steps.send(Ok(rows_from(start, true))).unwrap();
    }
    drop(steps);
    let ctx = crate::StmtContext::for_query();
    let (binding, meta) = partition_json_window(&two_columns(), &ctx);
    let mut columns = meta.schema().columns.clone();
    columns[2].ret_type = Some(FieldType::new(FieldTypeCode::VarString));
    let meta = ExecutorMeta::new(Schema::new(columns), 4, 32, 32);
    into_partition_window_route(&mut executor, binding, meta);
    executor.open().unwrap();
    let mut next = || {
        let mut req = executor.new_chunk();
        let error =
            crate::driver::DriverError::from(executor.next(&mut req).unwrap_err()).to_mysql_error();
        assert_eq!(req.num_rows(), 0);
        error
    };
    let error = next();
    assert!(
        error.message.contains("JSON encoding mismatch"),
        "{error:?}"
    );
    assert_eq!(next(), error);
    wait_for_outlet(&executor, |state| {
        state.finished && state.closed && state.queue.is_empty() && state.queued_rows == 0
    });
    executor.close().unwrap();
}

// A KILL while the writer is away releases the page that waits in the outlet
// and those that wait for their turn, before any further Next, even when it
// is sent under the statement's accounting lock (a quota action's). The
// interrupted run keeps its own error after the killer moved on to the
// session's next statement, and the reopened fragment reads its own rows.
#[test]
fn pull_kill_releases_the_waiting_pages_before_the_next() {
    in_time(Duration::from_secs(60), || {
        let mut pull = ordered_pull(3);
        for start in [0, 32, 64, 96] {
            pull.steps.send(Ok(rows_from(start, true))).unwrap();
        }
        pull.open();
        assert_eq!(pull.chunk(32), Some((1..=32).collect()));
        assert!(wait_on(&pull.outlet, STATE_WAIT, |state| {
            state.accepted == 2 && state.page.is_some() && ordered_waiters(state) == 2
        }));
        let parent = pull.parent.clone();
        let outlet = pull.outlet.get().unwrap().clone();
        let retained = Arc::downgrade(lock(&outlet.state).page.as_ref().unwrap());
        let killed = parent.clone();
        std::thread::scope(|threads| {
            let (sent, returned) = mpsc::channel();
            // A quota action signals while this accounting lock is still
            // held. Holding it on a second thread makes a reentrant release
            // a bounded failure: it can complete after the assertion's
            // deadline.
            let result = parent.tiforth_account().with_tracker(|_| {
                threads.spawn(move || {
                    send_kill(&killed);
                    let _ = sent.send(());
                });
                returned.recv_timeout(TIMEOUT)
            });
            result.expect("KILL waited for the TiForth accounting lock");
        });
        // Only the scoped notification can wake the waiting tasks here.
        wait_for_state(&outlet, |state| {
            state.finished && state.closed && !state.releasing_killed_pages
        });
        assert!(retained.upgrade().is_none());
        parent.sql_killer().reset();
        assert_eq!(pull.writer_error().code, 1317);
        pull.steps.send(Ok(rows_from(100, true))).unwrap();
        pull.end_input();
        pull.fragment.open().unwrap();
        assert_eq!(pull.chunks(32), pages_from([101]));
        pull.fragment.close().unwrap();
        drop(pull.fragment);
        assert_eq!(parent.bytes_consumed(), 0);
    });
}

#[test]
fn worker_restores_even_initially_matching_labels() {
    // Native code can install a different digest while the read is running.
    let original = labels::goroutine_labels();
    let nested = labels::with_labels(original.as_ref(), &[("plan_digest", "nested".into())]);
    with_worker_labels(original.as_ref(), || {
        labels::set_goroutine_labels(Some(nested));
    });
    assert_eq!(labels::goroutine_labels(), original);
}

// A helped run: the thread waiting on the outlet also runs the run's queued
// steps and polls its producer (#refine:#49 A0).

fn helped_outlet() -> Arc<Outlet> {
    Arc::new(Outlet::new())
}

// Queues a step of the run and, unless `starved`, hands one pull to the host
// pool (CPU) or to `lane` (I/O), as the partition route's dispatch does.
fn dispatch_helped(outlet: &Arc<Outlet>, lane: &LanePool, io: bool, starved: bool, step: Step) {
    outlet.queue_step(io, false, step);
    if starved {
        return;
    }
    let pull_outlet = outlet.clone();
    let pull = move || {
        if let Some(step) = pull_outlet.pop_step(io) {
            step();
        }
    };
    if io {
        lane.submit(pull).unwrap();
    } else {
        worker_pool::enqueue_public(Box::new(pull));
    }
}

fn helped_counts(outlet: &Outlet) -> (usize, usize) {
    let state = lock(&outlet.state);
    let help = state.help.as_ref().unwrap();
    (help.helped_steps, help.helped_polls)
}

// Each queued step runs once, whether the waiting thread or a pool/lane pull
// removes it first (counterexample 8).
#[test]
fn helped_steps_run_exactly_once_on_the_waiter_or_the_pool() {
    const STEPS: usize = 4000;
    let outlet = helped_outlet();
    let lane = LanePool::new("tidb-tiforth-help-test", 2);
    let runs: Arc<Vec<AtomicUsize>> = Arc::new((0..STEPS).map(|_| AtomicUsize::new(0)).collect());
    let total = Arc::new(AtomicUsize::new(0));
    let feeder = {
        let outlet = outlet.clone();
        let runs = runs.clone();
        std::thread::spawn(move || {
            for index in 0..STEPS {
                let runs = runs.clone();
                let total = total.clone();
                let done = outlet.clone();
                dispatch_helped(
                    &outlet,
                    &lane,
                    index % 3 == 0,
                    false,
                    Box::new(move || {
                        runs[index].fetch_add(1, Ordering::SeqCst);
                        if total.fetch_add(1, Ordering::SeqCst) + 1 == STEPS {
                            done.finish();
                        }
                    }),
                );
            }
            lane
        })
    };
    assert!(outlet.take(1).unwrap().is_none());
    drop(feeder.join().unwrap());
    let twice: Vec<_> = (0..STEPS)
        .filter(|&i| runs[i].load(Ordering::SeqCst) != 1)
        .collect();
    assert!(twice.is_empty(), "steps not run exactly once: {twice:?}");
    let (steps, _) = helped_counts(&outlet);
    eprintln!("helped steps={steps} of {STEPS}");
}

// A producer whose steps get no pool or lane pull at all still finishes:
// the waiting thread polls it and runs every step (the starved-pool shape
// of counterexample 7, in miniature).
#[test]
fn helped_run_finishes_on_the_waiter_alone() {
    let outlet = helped_outlet();
    let lane = LanePool::new("tidb-tiforth-help-test", 1);
    let (complete, done) = mpsc::channel();
    let group = Arc::new(ProducerGroup {
        outlet: outlet.clone(),
        statement: crate::StatementMemory::default(),
        join: Mutex::new(GroupJoin { remaining: 1 }),
        complete,
    });
    let ran_on = Arc::new(Mutex::new(Vec::new()));
    let (seen, producer_outlet) = (ran_on.clone(), outlet.clone());
    group.spawn(async move {
        for _ in 0..64 {
            let (reply, result) = oneshot::channel();
            let seen = seen.clone();
            dispatch_helped(
                &producer_outlet,
                &lane,
                false,
                true,
                Box::new(move || {
                    lock(&seen).push(std::thread::current().id());
                    let _ = reply.send(());
                }),
            );
            result.await.unwrap();
        }
        Ok(())
    });
    let (sender, taken) = mpsc::channel();
    let waiter_outlet = outlet.clone();
    let waiter = std::thread::spawn(move || {
        let _ = sender.send(waiter_outlet.take(1).map(|page| page.is_none()));
    });
    let waiter = waiter.thread().id();
    let taken = taken
        .recv_timeout(TIMEOUT)
        .expect("waiter did not finish the run alone");
    assert!(taken.unwrap());
    outlet.join_producers(&done);
    let ran_on = lock(&ran_on);
    assert_eq!(ran_on.len(), 64);
    assert!(
        ran_on.iter().all(|id| *id == waiter),
        "a step ran off the waiting thread"
    );
    let (steps, _) = helped_counts(&outlet);
    assert_eq!(steps, 64);
}

// Many short runs, steps on both the pool and the waiter: no lost wake-up
// (the waiting thread would sleep forever) and the producer future is never
// polled by two threads at once (constraint 4).
#[test]
fn helped_runs_stress_no_lost_wake_and_no_concurrent_poll() {
    let lane = LanePool::new("tidb-tiforth-help-test", 2);
    let lane = Arc::new(lane);
    for round in 0..400 {
        let outlet = helped_outlet();
        let (complete, done) = mpsc::channel();
        let group = Arc::new(ProducerGroup {
            outlet: outlet.clone(),
            statement: crate::StatementMemory::default(),
            join: Mutex::new(GroupJoin { remaining: 1 }),
            complete,
        });
        let polling = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (producer_outlet, lane, check) = (outlet.clone(), lane.clone(), polling.clone());
        let steps = 1 + round % 7;
        let starved = round % 4 == 0;
        let mut pending: Vec<oneshot::Receiver<()>> = Vec::new();
        let mut started = false;
        let producer = poll_fn(move |cx| {
            assert!(
                !check.swap(true, Ordering::SeqCst),
                "producer polled concurrently"
            );
            if !started {
                started = true;
                for index in 0..steps {
                    let (reply, result) = oneshot::channel();
                    dispatch_helped(
                        &producer_outlet,
                        &lane,
                        index % 2 == 1,
                        starved,
                        Box::new(move || {
                            let _ = reply.send(());
                        }),
                    );
                    pending.push(result);
                }
            }
            pending.retain_mut(|result| result.poll_unpin(cx).is_pending());
            check.store(false, Ordering::SeqCst);
            if pending.is_empty() {
                Poll::Ready(Ok(()))
            } else {
                Poll::Pending
            }
        });
        group.spawn(producer);
        let (sender, taken) = mpsc::channel();
        let waiter_outlet = outlet.clone();
        std::thread::spawn(move || {
            let _ = sender.send(waiter_outlet.take(1).map(|page| page.is_none()));
        });
        let taken = taken
            .recv_timeout(TIMEOUT)
            .unwrap_or_else(|_| panic!("round {round}: the waiting thread missed a wake-up"));
        assert!(taken.unwrap());
        outlet.join_producers(&done);
    }
}

/// Serves the same pages to every coprocessor request, so a reopened reader
/// reads them again.
#[derive(Debug, Clone)]
struct CannedCop(usize);

impl Client for CannedCop {
    fn send(&self, _: &TransportRequest) -> Box<dyn Response + Send> {
        Box::new(CannedResponse(0..self.0))
    }

    fn is_request_type_supported(&self, _: i64, _: i64) -> bool {
        true
    }
}

#[derive(Debug)]
struct CannedResponse(Range<usize>);

impl Response for CannedResponse {
    fn next(&mut self) -> Result<Option<QueryResultSubset>, QueryResponseError> {
        Ok(self.0.next().map(|page| rows_from(32 * page as i64, true)))
    }

    fn close(&mut self) -> Result<(), QueryResponseError> {
        Ok(())
    }
}

// A parent (NestedLoopApply) may open the fragment route again without closing
// it. The reopen joins the first run, whose tasks take the reader lock, before
// it takes that lock itself; both opens deliver every row.
#[test]
fn pull_reopen_without_close_joins_the_previous_run() {
    for tasks in [1, 3] {
        reopen_without_close(tasks);
    }
}

fn reopen_without_close(tasks: usize) {
    const PAGES: usize = 4;
    let store = ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
        .with_client(Arc::new(CannedCop(PAGES)));
    let parent = crate::StatementMemory::default().with_tmp_storage_on_oom(false);
    let ctx = crate::StmtContext::for_query_with_memory(parent).with_txn_store(Box::new(store));
    let mut executor = fragment_with_native_reader(&ctx, tasks);
    let (sender, done) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let drain = |executor: &mut Box<dyn Executor>, pages: Option<usize>| {
            let mut rows = vec![];
            let mut req = executor.new_chunk();
            while pages.is_none_or(|pages| rows.len() < 32 * pages) {
                req.set_required_rows(32, executor.max_chunk_size());
                executor.next(&mut req).unwrap();
                if req.num_rows() == 0 {
                    break;
                }
                rows.extend(writer_rows(&req));
            }
            rows
        };
        executor.open().unwrap();
        // Part of the input.
        let first = drain(&mut executor, Some(1));
        executor.open().unwrap();
        let second = drain(&mut executor, None);
        executor.close().unwrap();
        let _ = sender.send((first, second));
    });
    let (first, second) = done
        .recv_timeout(Duration::from_secs(20))
        .expect("a reopen without a close hung");
    worker.join().unwrap();
    let all: Vec<_> = (1..=32 * PAGES as i64).map(|b| (b, 1)).collect();
    assert_eq!(first, all[..32], "tasks {tasks}");
    assert_eq!(second, all, "tasks {tasks}");
}

// #refine:#49 B2 PR3: ordered release across several projection tasks.

/// The first `a` of a Selection or Projection input batch.
fn first_a(page: &Batch) -> Option<i64> {
    (!page.is_empty()).then(|| {
        let row = match page.rows() {
            RecordBatchRows::All => 0,
            RecordBatchRows::Slice { offset, .. } => *offset,
            RecordBatchRows::Gather(rows) => rows.value(0) as usize,
        };
        page.page()
            .dense_part()
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("an int64 column")
            .value(row)
    })
}

fn ordered_waiters(state: &OutletState) -> usize {
    state.order.as_ref().map_or(0, |order| {
        order.waiting.iter().filter(|w| w.is_some()).count()
    })
}

/// Waits, at most `limit`, for `ready` on the outlet once it is open.
fn wait_on(
    outlet: &std::sync::OnceLock<Arc<Outlet>>,
    limit: Duration,
    ready: impl Fn(&OutletState) -> bool,
) -> bool {
    let deadline = std::time::Instant::now() + limit;
    while std::time::Instant::now() < deadline {
        if let Some(outlet) = outlet.get() {
            if ready(&lock(&outlet.state)) {
                return true;
            }
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    // Where the run stood: which state it did not reach.
    match outlet.get() {
        Some(outlet) => {
            let state = lock(&outlet.state);
            std::eprintln!(
                "wait_on: not ready after {limit:?}: ordered waiters {}, accepted {}, \
                 blocked {}, queued rows {}, wanted {}, error {}, finished {}, closed {}",
                ordered_waiters(&state),
                state.accepted,
                state.blocked.len(),
                state.queued_rows,
                state.wanted,
                state.error.is_some(),
                state.finished,
                state.closed,
            );
        }
        None => std::eprintln!("wait_on: not ready after {limit:?}: the outlet never opened"),
    }
    false
}

/// Runs `test` on a thread of its own: a run that never ends (a lost
/// release) fails the test after `limit` instead of hanging it, its join
/// in a panicking drop included.
fn in_time(limit: Duration, test: impl FnOnce() + Send + 'static) {
    let (done, finished) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        test();
        let _ = done.send(());
    });
    match finished.recv_timeout(limit) {
        Ok(()) => thread.join().unwrap(),
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            std::panic::resume_unwind(thread.join().unwrap_err())
        }
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("the ordered run did not finish in time"),
    }
}

/// What the run looked like while its first input's task was held.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct HeldView {
    waiters: usize,
    reads: usize,
    accepted: usize,
    queued_rows: usize,
    queued_pages: usize,
}

// #refine:#49 B2 PR3 step C: the fragment route at several tasks.

struct OrderedPull {
    fragment: SqlFragment,
    parent: crate::StatementMemory,
    steps: mpsc::Sender<CopStep>,
    // The outlet once the run is open, for the tests' hooks.
    outlet: Arc<std::sync::OnceLock<Arc<Outlet>>>,
}

/// The fragment route's Selection → Projection fragment at `tasks` tasks, as
/// the physical builder builds it for a native ProjectionExec of `tasks`
/// workers.
fn ordered_pull(tasks: usize) -> OrderedPull {
    ordered_pull_with(tasks, |_, _| {})
}

/// As [`ordered_pull`], with `rebind` changing the binding over the
/// reader's input.
fn ordered_pull_with(
    tasks: usize,
    rebind: impl FnOnce(&mut Binding, LogicalSchema<'_>),
) -> OrderedPull {
    let (steps, script) = mpsc::channel();
    let cop = ScriptedCop(Arc::new(Mutex::new(script)));
    let store = ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
        .with_client(Arc::new(cop));
    let parent = crate::StatementMemory::default()
        .with_tmp_storage_on_oom(false)
        .with_coprocessor_worker_scope();
    parent.renew_coprocessor_worker_scope();
    let ctx =
        crate::StmtContext::for_query_with_memory(parent.clone()).with_txn_store(Box::new(store));
    let (mut binding, reader, meta) = native_projection(&ctx);
    let fields = input_fields(reader.as_ref()).unwrap();
    rebind(&mut binding, LogicalSchema::new(&fields).unwrap());
    OrderedPull {
        fragment: binding.fragment(reader, meta, ctx.statement_memory(), 1, 3, tasks),
        parent,
        steps,
        outlet: Arc::default(),
    }
}

impl OrderedPull {
    /// The native input's end after the pages sent.
    fn end_input(&mut self) {
        self.steps = mpsc::channel().0;
    }

    fn open(&mut self) {
        self.fragment.open().unwrap();
        let run = self.fragment.run.as_ref().expect("an open fragment");
        // One task has no outlet: it runs in the writer's Next.
        assert_eq!(run.round.is_some(), self.fragment.tasks > 1);
        if let Some((round, _)) = &run.round {
            let _ = self.outlet.set(round.outlet().clone());
        }
    }

    /// Lets the tasks read as the first Next does, without a Next: for
    /// tests that observe the pages waiting while the writer is away.
    fn start_reads(&mut self) {
        let run = self.fragment.run.as_mut().expect("an open fragment");
        run.reads_held_until_next = false;
        let (_, input) = run.round.as_ref().expect("a run of several tasks");
        input.unlimit_reads();
    }

    /// The fragment's child reads so far.
    fn reads(&self) -> impl Fn() -> usize + Send + Sync + 'static {
        let reader = self.fragment.reader.clone();
        move || {
            lock_read(&reader)
                .input
                .as_ref()
                .map_or(0, |input| input.reads)
        }
    }

    /// The writer's chunks of `b` until the end, `required` rows each.
    fn chunks(&mut self, required: isize) -> Vec<Vec<i64>> {
        let mut chunks = Vec::new();
        while let Some(chunk) = self.chunk(required) {
            chunks.push(chunk);
        }
        chunks
    }

    fn chunk(&mut self, required: isize) -> Option<Vec<i64>> {
        let mut req = self.fragment.new_chunk();
        req.set_required_rows(required, self.fragment.max_chunk_size());
        self.fragment.next(&mut req).unwrap();
        (req.num_rows() != 0).then(|| {
            writer_rows(&req)
                .map(|(b, kept)| {
                    assert_eq!(kept, 1);
                    b
                })
                .collect()
        })
    }

    fn writer_error(&mut self) -> tidb_terror::MysqlError {
        let mut req = self.fragment.new_chunk();
        let error = self.fragment.next(&mut req).unwrap_err();
        assert_eq!(req.num_rows(), 0);
        crate::driver::DriverError::from(error).to_mysql_error()
    }

    /// The writer's rows of `b` until its error, across as many Nexts as
    /// it takes.
    fn rows_until_error(&mut self) -> (Vec<i64>, tidb_terror::MysqlError) {
        let mut rows = Vec::new();
        loop {
            let mut req = self.fragment.new_chunk();
            match self.fragment.next(&mut req) {
                Ok(()) => {
                    assert_ne!(
                        req.num_rows(),
                        0,
                        "the run ended without its error after {rows:?}"
                    );
                    rows.extend(writer_rows(&req).map(|(b, kept)| {
                        assert_eq!(kept, 1);
                        b
                    }));
                }
                Err(error) => {
                    assert_eq!(req.num_rows(), 0);
                    return (
                        rows,
                        crate::driver::DriverError::from(error).to_mysql_error(),
                    );
                }
            }
        }
    }
}

fn pages_from(firsts: impl IntoIterator<Item = i64>) -> Vec<Vec<i64>> {
    firsts
        .into_iter()
        .map(|first| (first..first + 32).collect())
        .collect()
}

// Three tasks. The input read first is slow in its Projection, the second
// keeps no row in the Selection, and the later ones finish first: their
// pages wait for their turn, their tasks read no further, and the writer
// receives the rows in the native read order, one native chunk per Next.
#[test]
fn pull_ordered_tasks_deliver_in_read_order_past_a_slow_first_input() {
    in_time(Duration::from_secs(30), || {
        let mut pull = ordered_pull(3);
        let view = Arc::new(Mutex::new(None));
        let (outlet, reads, held) = (pull.outlet.clone(), pull.reads(), view.clone());
        pull.fragment.hooks.projection = Some(Arc::new(move |page: &Batch| {
            if first_a(page) != Some(0) {
                return;
            }
            wait_on(&outlet, Duration::from_secs(3), |state| {
                ordered_waiters(state) >= 2 || state.accepted > 0
            });
            std::thread::sleep(Duration::from_millis(50));
            let state = lock(&outlet.get().unwrap().state);
            *lock(&held) = Some(HeldView {
                waiters: ordered_waiters(&state),
                reads: reads(),
                accepted: state.accepted,
                queued_rows: state.queued_rows,
                queued_pages: state.queue.len(),
            });
        }));
        pull.steps.send(Ok(rows_from(0, true))).unwrap();
        pull.steps.send(Ok(rows_from(32, false))).unwrap();
        for start in [64, 96, 128] {
            pull.steps.send(Ok(rows_from(start, true))).unwrap();
        }
        pull.end_input();
        pull.open();
        assert_eq!(
            pull.chunks(32),
            pages_from([1, 65, 97, 129]),
            "not in the native read order"
        );
        // The held input's task, the emptied input's task now on its next
        // input, and the third task each hold one input.
        assert_eq!(
            *lock(&view),
            Some(HeldView {
                waiters: 2,
                reads: 4,
                accepted: 0,
                queued_rows: 0,
                queued_pages: 0
            }),
        );
        pull.fragment.close().unwrap();
    });
}

// Each task holds at most one page the writer has not taken, the one in
// the outlet included: as the native workers, the run reads nothing before
// the first Next; then it reads one page per task, and each page the
// writer takes lets one more read start.
#[test]
fn pull_tasks_read_ahead_one_page_per_task() {
    in_time(Duration::from_secs(30), || {
        let mut pull = ordered_pull(3);
        for page in 0..8 {
            pull.steps.send(Ok(rows_from(32 * page, true))).unwrap();
        }
        pull.end_input();
        let reads = pull.reads();
        let settled = |expected: usize| {
            let deadline = std::time::Instant::now() + TIMEOUT;
            while reads() < expected && std::time::Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            // No read beyond them starts meanwhile.
            std::thread::sleep(Duration::from_millis(200));
            reads()
        };
        pull.open();
        assert_eq!(settled(0), 0, "reads before the first Next");
        assert_eq!(pull.chunk(32), Some((1..=32).collect()));
        assert_eq!(settled(4), 4, "reads ahead after the first Next");
        assert_eq!(pull.chunk(32), Some((33..=64).collect()));
        assert_eq!(settled(5), 5, "reads ahead after the second Next");
        assert_eq!(
            pull.chunks(32),
            pages_from((2..8).map(|page| 32 * page + 1))
        );
        pull.fragment.close().unwrap();
    });
}

// An executor opened and closed without a Next reads nothing, as the
// native ProjectionExec, and its close returns with the reads still held.
#[test]
fn pull_tasks_opened_and_closed_without_a_next_read_nothing() {
    in_time(Duration::from_secs(30), || {
        let mut pull = ordered_pull(3);
        for page in 0..4 {
            pull.steps.send(Ok(rows_from(32 * page, true))).unwrap();
        }
        pull.end_input();
        let reads = pull.reads();
        pull.open();
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(reads(), 0, "reads before any Next");
        pull.fragment.close().unwrap();
        assert_eq!(reads(), 0, "reads by the close");
    });
}

// The deadlock rule on the fragment route: every step on the waiting writer
// (one thread), the writer asking for one row at a time, and the task
// holding the first input the slowest. The run completes, in read order.
#[test]
fn pull_ordered_tasks_complete_on_one_thread_with_the_first_input_slowest() {
    in_time(Duration::from_secs(60), || {
        host_run::run_steps_on_writer(true);
        let mut pull = ordered_pull(2);
        pull.fragment.hooks.projection = Some(Arc::new(|page: &Batch| {
            if first_a(page) == Some(0) {
                std::thread::sleep(Duration::from_millis(200));
            }
        }));
        pull.steps.send(Ok(rows_from(0, true))).unwrap();
        pull.steps.send(Ok(rows_from(32, false))).unwrap();
        for start in [64, 96] {
            pull.steps.send(Ok(rows_from(start, true))).unwrap();
        }
        pull.end_input();
        pull.open();
        host_run::run_steps_on_writer(false);
        let rows: Vec<i64> = pull.chunks(1).into_iter().flatten().collect();
        let expected: Vec<i64> = (1..=32).chain(65..=128).collect();
        assert_eq!(rows, expected);
        pull.fragment.close().unwrap();
    });
}

// Three tasks, all inside the Projection of their first page at once: the
// writer receives every row in read order.
#[test]
fn pull_tasks_projecting_at_once_keep_the_read_order() {
    in_time(Duration::from_secs(60), || {
        const TASKS: usize = 3;
        let mut pull = ordered_pull(TASKS);
        // The first inputs of all tasks enter the Projection together.
        let arrived = Arc::new((Mutex::new(0), std::sync::Condvar::new()));
        pull.fragment.hooks.projection = Some(Arc::new(move |page: &Batch| {
            if first_a(page).is_none_or(|a| a >= 32 * TASKS as i64) {
                return;
            }
            let (count, all) = &*arrived;
            let mut count = lock(count);
            *count += 1;
            all.notify_all();
            let _ = all
                .wait_timeout_while(count, TIMEOUT, |count| *count < TASKS)
                .unwrap();
        }));
        for page in 0..6 {
            pull.steps.send(Ok(rows_from(32 * page, true))).unwrap();
        }
        pull.end_input();
        pull.open();
        assert_eq!(
            pull.chunks(32),
            pages_from((0..6).map(|page| 32 * page + 1))
        );
        pull.fragment.close().unwrap();
    });
}

/// Three tasks: the first input's task is held in its Projection until
/// `release`, and the next inputs' pages wait for their turn.
fn held_ordered_pull() -> (OrderedPull, mpsc::Sender<()>) {
    held_ordered_pull_at(3)
}

/// As [`held_ordered_pull`], at `tasks` tasks.
fn held_ordered_pull_at(tasks: usize) -> (OrderedPull, mpsc::Sender<()>) {
    let mut pull = ordered_pull(tasks);
    let (release, held) = mpsc::channel::<()>();
    let held = Mutex::new(held);
    pull.fragment.hooks.projection = Some(Arc::new(move |page: &Batch| {
        if first_a(page) == Some(0) {
            let _ = lock(&held).recv_timeout(HOLD);
        }
    }));
    pull.open();
    pull.start_reads();
    (pull, release)
}

// A KILL while two pages wait for the held first input: the waiting
// publishers are woken, the writer receives the KILL and no page is
// delivered after it; once closed, the statement holds no memory.
#[test]
fn pull_ordered_kill_releases_the_pages_waiting_for_their_turn() {
    in_time(Duration::from_secs(30), || {
        let (mut pull, release) = held_ordered_pull();
        for start in [0, 32, 64] {
            pull.steps.send(Ok(rows_from(start, true))).unwrap();
        }
        assert!(
            wait_on(&pull.outlet, STATE_WAIT, |state| ordered_waiters(state)
                == 2),
            "the later pages did not wait for their turn"
        );
        pull.parent
            .sql_killer()
            .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
        assert!(wait_on(&pull.outlet, STATE_WAIT, |state| state.closed
            && ordered_waiters(state) == 0));
        release.send(()).unwrap();
        assert!(wait_on(&pull.outlet, STATE_WAIT, |state| state.finished));
        assert_eq!(pull.writer_error().code, 1317);
        assert_eq!(
            lock(&pull.outlet.get().unwrap().state).accepted,
            0,
            "a page after the KILL"
        );
        pull.fragment.close().unwrap();
        drop(pull.fragment);
        assert_eq!(pull.parent.bytes_consumed(), 0);
    });
}

// A native read error while a page waits for the held first input: the
// error's task waits for its turn too, and once the held input goes on the
// writer receives the rows of both inputs read before the error, then the
// error. The expectation changed with #216: the read error used to fail the
// run at once, overtaking the earlier inputs (the writer received the error
// and no row).
#[test]
fn pull_ordered_read_error_releases_the_pages_waiting_for_their_turn() {
    in_time(Duration::from_secs(30), || {
        let (mut pull, release) = held_ordered_pull();
        for start in [0, 32] {
            pull.steps.send(Ok(rows_from(start, true))).unwrap();
        }
        assert!(
            wait_on(&pull.outlet, STATE_WAIT, |state| ordered_waiters(state)
                == 1),
            "the second page did not wait for its turn"
        );
        pull.steps.send(Err(storage_failure())).unwrap();
        assert!(
            wait_on(&pull.outlet, STATE_WAIT, |state| ordered_waiters(state)
                == 2),
            "the read error did not wait for its turn"
        );
        assert!(
            lock(&pull.outlet.get().unwrap().state).error.is_none(),
            "the read error overtook the earlier inputs"
        );
        release.send(()).unwrap();
        let (rows, error) = pull.rows_until_error();
        assert_eq!(
            rows,
            (1..=64).collect::<Vec<_>>(),
            "the rows read before the error"
        );
        assert_eq!(
            (error.code, error.message.as_str()),
            (1205, "injected storage lock wait timeout")
        );
        pull.fragment.close().unwrap();
        drop(pull.fragment);
        assert_eq!(pull.parent.bytes_consumed(), 0);
    });
}

// #216 at the fragment level: the child executor fails on its second Next,
// on another task than the one holding the first input (rows 1..=32) in
// its Projection. The error's task waits for its turn, the other tasks take
// the input's end; once the first input goes on, the writer receives its
// rows, then the child's error. Before the fix the error failed the run at
// once (the wait below timed out) and the writer received no row.
#[test]
fn pull_ordered_child_error_on_its_second_next_goes_after_the_first_input() {
    in_time(Duration::from_secs(60), || {
        for tasks in [2, 5] {
            let (mut pull, release) = held_ordered_pull_at(tasks);
            pull.steps.send(Ok(rows_from(0, true))).unwrap();
            pull.steps.send(Err(storage_failure())).unwrap();
            assert!(
                wait_on(&pull.outlet, STATE_WAIT, |state| ordered_waiters(state)
                    == 1),
                "{tasks} tasks: the read error did not wait for its turn"
            );
            let state = lock(&pull.outlet.get().unwrap().state);
            assert!(
                state.error.is_none(),
                "{tasks} tasks: the read error overtook the first input"
            );
            assert_eq!(state.accepted, 0, "{tasks} tasks");
            drop(state);
            release.send(()).unwrap();
            let (rows, error) = pull.rows_until_error();
            assert_eq!(
                rows,
                (1..=32).collect::<Vec<_>>(),
                "{tasks} tasks: the first input's rows"
            );
            assert_eq!(
                (error.code, error.message.as_str()),
                (1205, "injected storage lock wait timeout"),
                "{tasks} tasks"
            );
            // `reads` counts the child's Nexts that returned a chunk, not
            // its error: the first only.
            assert_eq!(pull.reads()(), 1, "{tasks} tasks: reads");
            pull.fragment.close().unwrap();
            drop(pull.fragment);
            assert_eq!(pull.parent.bytes_consumed(), 0, "{tasks} tasks");
        }
    });
}

// #refine:#49 B2 PR3 (Colvin bbcc0a72, 3 and 4).

/// The fragment route's Projection of `a + a` and `b * b` (BIGINT: out of
/// range in '+' from 2^62, in '*' from 2^32) over the reader, at `tasks`
/// tasks.
fn overflowing_pull(tasks: usize) -> OrderedPull {
    use tiforth_functions::scalar::ScalarFunction::{MultiplyInt, PlusInt};
    ordered_pull_with(tasks, |binding, input| {
        let [a, b] = [0, 1].map(|slot| BoundExpression::column(slot, input).unwrap());
        let twice = |function, x: &BoundExpression| {
            BoundExpression::call(function, [x.clone(), x.clone()]).unwrap()
        };
        let outputs = vec![
            ("a2".into(), twice(PlusInt, &a)),
            ("b2".into(), twice(MultiplyInt, &b)),
        ];
        binding.output_schema =
            Arc::new(Projection::<TiForthTypes>::bound_output_schema(&outputs).unwrap());
        binding.stages = vec![projection_stage(3, outputs)];
    })
}

/// 32 rows of (a, b): `a` from `a`, `b` from `b`, each indexed by row.
fn pairs(a: impl Fn(i64) -> i64, b: impl Fn(i64) -> i64) -> QueryResultSubset {
    use tidb_datatype::Datum;
    let rows: Vec<_> = (0..32)
        .map(|row| vec![Datum::Int(a(row)), Datum::Int(b(row))])
        .collect();
    crate::test_region::canned_rows(&rows)
}

const OUT_OF_RANGE: i64 = 1 << 62;

// Two tasks, and both inputs fail. The input read later fails first: its
// task waits for its turn, the earlier input's task evaluates on to its own
// failure, and the writer receives the earlier input's error, as the native
// ProjectionExec, which takes its workers' outputs in input order.
// Last-writer-wins returns the later input's.
// The earlier input's rows before its failing row go first (#refine:#187).
#[test]
fn pull_ordered_tasks_return_the_earliest_inputs_error() {
    in_time(Duration::from_secs(30), || {
        let mut pull = overflowing_pull(2);
        let (outlet, sql_error) = (pull.outlet.clone(), pull.fragment.sql_error.clone());
        pull.fragment.hooks.projection = Some(Arc::new(move |page: &Batch| {
            if first_a(page) != Some(1) {
                return;
            }
            // The later input failed (it waits for its turn; a run that
            // does not order its failures has its error already).
            let failed = wait_on(&outlet, STATE_WAIT, |state| {
                ordered_waiters(state) == 1 || state.error.is_some() || lock(&sql_error).is_some()
            });
            assert!(failed, "the later input did not fail");
        }));
        // The earlier input: `a + a` is out of range at its last row only.
        pull.steps
            .send(Ok(pairs(
                |row| if row == 31 { OUT_OF_RANGE } else { row + 1 },
                |_| 0,
            )))
            .unwrap();
        // The later input: `b * b` is out of range at its first row.
        pull.steps.send(Ok(pairs(|_| 0, |_| OUT_OF_RANGE))).unwrap();
        pull.end_input();
        pull.open();
        let mut rows = Vec::new();
        let error = loop {
            let mut req = pull.fragment.new_chunk();
            match pull.fragment.next(&mut req) {
                Ok(()) => {
                    assert_ne!(req.num_rows(), 0, "the run ended without the error");
                    rows.extend(writer_rows(&req));
                }
                Err(error) => {
                    assert_eq!(req.num_rows(), 0);
                    break crate::driver::DriverError::from(error).to_mysql_error();
                }
            }
        };
        assert_eq!(rows, (1..=31).map(|a| (a + a, 0)).collect::<Vec<_>>());
        assert_eq!(
            (error.code, error.message.as_str()),
            (1690, "BIGINT value is out of range in '+'"),
            "not the earlier input's error"
        );
        pull.fragment.close().unwrap();
        drop(pull.fragment);
        assert_eq!(pull.parent.bytes_consumed(), 0);
    });
}

// LIMIT satisfied: the writer takes one page and takes no more. One task's
// page waits in the outlet for the writer, the others' pages wait for their
// turn. The statement's close releases them all, joins the run without a
// hang, and the statement's memory returns to its value before the reads.
#[test]
fn pull_held_pages_are_released_when_the_writer_stops_taking() {
    in_time(Duration::from_secs(30), || {
        let mut pull = ordered_pull(3);
        for page in 0..8 {
            pull.steps.send(Ok(rows_from(32 * page, true))).unwrap();
        }
        pull.end_input();
        let before = pull.parent.bytes_consumed();
        pull.open();
        assert_eq!(pull.chunk(32), Some((1..=32).collect()));
        // The second page accepted and held for the writer, the third and
        // fourth waiting for their turn: four reads, no more.
        assert!(
            wait_on(&pull.outlet, STATE_WAIT, |state| {
                state.accepted == 2 && !state.blocked.is_empty() && ordered_waiters(state) == 2
            }),
            "the publishers do not wait for the writer"
        );
        assert_eq!(pull.reads()(), 4);
        assert!(
            pull.parent.bytes_consumed() > before,
            "the held pages hold no memory"
        );
        let outlet = pull.outlet.get().unwrap().clone();
        pull.fragment.close().unwrap();
        {
            let state = lock(&outlet.state);
            assert!(state.closed, "the close did not close the outlet");
            assert!(
                state.blocked.is_empty() && ordered_waiters(&state) == 0,
                "a publisher still waits"
            );
            assert!(state.finished, "the close did not join the run");
        }
        drop(pull.fragment);
        assert_eq!(pull.parent.bytes_consumed(), before);
    });
}

/// The fragment at one task whose Selection keeps `a < a + b` (BIGINT: out of
/// range in '+' where `a + b` passes 2^63), with `limit`, its Projection over
/// that LIMIT.
fn overflowing_selection(limit: Option<u64>) -> OrderedPull {
    use tiforth_functions::scalar::ScalarFunction::{LtI64, PlusInt};
    ordered_pull_with(1, |binding, input| {
        let [a, b] = [0, 1].map(|slot| BoundExpression::column(slot, input).unwrap());
        let sum = BoundExpression::call(PlusInt, [a.clone(), b]).unwrap();
        let kept = BoundExpression::call(LtI64, [a, sum]).unwrap();
        binding.stages[0] = selection_stage(2, vec![kept]);
        if let Some(count) = limit {
            let operator = StageOperator::Limit {
                offset: 0,
                count,
                columns: None,
            };
            binding.stages.insert(1, FragmentStage::new(9, operator));
        }
    })
}

// #refine:#187: a row's error fails the Selection's page, which hands on
// the rows before that row carrying the error and raises it when it is
// called again. Rows 0 to 9 keep `a < a + b`; row 10's sum is out of
// range. Without a LIMIT the writer receives the ten rows, then the error,
// as Go evaluates row by row; so it does under a LIMIT they do not fill. A
// LIMIT those ten rows fill settles the error: the statement returns them
// and no error.
#[test]
fn limit_filled_before_a_selections_row_error_returns_the_rows_without_it() {
    in_time(Duration::from_secs(30), || {
        let at_ten =
            |value: i64| move |row: i64| if row == 10 { OUT_OF_RANGE } else { row + value };
        for limit in [None, Some(20)] {
            let mut pull = overflowing_selection(limit);
            pull.steps.send(Ok(pairs(at_ten(0), at_ten(1)))).unwrap();
            pull.end_input();
            pull.open();
            let (rows, error) = pull.rows_until_error();
            assert_eq!(rows, (1..=10).collect::<Vec<_>>(), "LIMIT {limit:?}");
            assert_eq!(
                (error.code, error.message.as_str()),
                (1690, "BIGINT value is out of range in '+'"),
                "LIMIT {limit:?}"
            );
            pull.fragment.close().unwrap();
            drop(pull.fragment);
            assert_eq!(pull.parent.bytes_consumed(), 0, "LIMIT {limit:?}");
        }

        let mut limited = overflowing_selection(Some(10));
        limited.steps.send(Ok(pairs(at_ten(0), at_ten(1)))).unwrap();
        limited.end_input();
        limited.open();
        let rows: Vec<i64> = limited.chunks(32).into_iter().flatten().collect();
        assert_eq!(rows, (1..=10).collect::<Vec<_>>());
        limited.fragment.close().unwrap();
        drop(limited.fragment);
        assert_eq!(limited.parent.bytes_consumed(), 0);
    });
}

// #refine:#49 B2 PR4: a Projection route charges as the native
// ProjectionExec it stands for (`NativeCharge`): one charge, adjusted to
// `max(floor, live)`.

/// The fragment route's bare Projection (no Selection in the fragment) at
/// `tasks` tasks.
fn bare_pull(tasks: usize) -> OrderedPull {
    ordered_pull_with(tasks, |binding, _| {
        binding.stages.remove(0);
    })
}

/// The native parallel path's chunks at `workers` workers over `child`
/// (`ProjectionExec::parallel_next`).
fn native_parallel_charge(workers: i64, child: &dyn Executor, meta: &ExecutorMeta) -> i64 {
    workers
        * (tidb_executor_internal_exec::new_first_chunk(child).memory_usage()
            + meta.new_first_chunk().memory_usage())
}

/// Polls `observe` until it stays the same for 200ms.
fn settled<T: PartialEq + Copy>(observe: impl Fn() -> T) -> T {
    let deadline = std::time::Instant::now() + TIMEOUT;
    let mut last = observe();
    loop {
        std::thread::sleep(Duration::from_millis(200));
        let now = observe();
        if now == last || std::time::Instant::now() > deadline {
            return now;
        }
        last = now;
    }
}

impl OrderedPull {
    fn floor(&self) -> Arc<ChargeFloor> {
        self.fragment
            .run
            .as_ref()
            .expect("an open fragment")
            .floors
            .first()
            .cloned()
            .expect("a Projection's charge")
    }

    fn native_parallel_charge(&self, workers: i64) -> i64 {
        native_parallel_charge(
            workers,
            lock_read(&self.fragment.reader).child(),
            &self.fragment.meta,
        )
    }

    /// The child's chunk as the native serial path opens it.
    fn native_serial_charge(&self) -> i64 {
        lock_read(&self.fragment.reader)
            .child()
            .new_chunk()
            .memory_usage()
    }
}

// Three tasks (a native ProjectionExec of three workers). Open charges
// nothing; the first Next charges the native workers' chunks; from then on
// the statement holds max(that, live), never their sum; the close refunds
// it all.
#[test]
fn pull_projection_charges_as_the_native_parallel_path() {
    in_time(Duration::from_secs(30), || {
        let mut pull = bare_pull(3);
        for page in 0..8 {
            pull.steps.send(Ok(rows_from(32 * page, true))).unwrap();
        }
        pull.end_input();
        assert_eq!(pull.parent.bytes_consumed(), 0);
        pull.open();
        let floor = pull.floor();
        let pre = pull.native_parallel_charge(3);
        assert!(pre > 0);
        assert_eq!(floor.charges(), (0, 0, 0), "charged at Open");
        assert_eq!(pull.parent.bytes_consumed(), 0, "charged at Open");
        assert_eq!(pull.chunk(32), Some((1..=32).collect()));
        // The native reader charges its own memory: the route's is its
        // tracker's.
        let observe = || (floor.charges(), floor.tracker().bytes_consumed());
        let ((at, live, charged), tracked) = settled(observe);
        assert_eq!(at, pre, "the first Next's charge");
        assert!(live > 0, "nothing live while the tasks read ahead");
        assert_eq!(charged, pre.max(live));
        assert_eq!(
            tracked, charged,
            "the tracker holds more than the one charge"
        );
        assert_eq!(pull.chunks(32).len(), 7);
        let ((at, live, charged), tracked) = settled(observe);
        assert_eq!((at, charged, tracked), (pre, pre.max(live), pre.max(live)));
        pull.fragment.close().unwrap();
        drop(pull.fragment);
        assert_eq!(pull.parent.bytes_consumed(), 0);
        assert_eq!(floor.charges(), (0, 0, 0));
    });
}

// The charge is the maximum of the native chunks and what the route holds:
// with the native chunks below it, a page under them charges nothing more,
// and pages above them charge only what exceeds them.
#[test]
fn pull_projection_charges_the_maximum_not_the_sum() {
    in_time(Duration::from_secs(30), || {
        let mut pull = bare_pull(2);
        for page in 0..4 {
            pull.steps.send(Ok(rows_from(32 * page, true))).unwrap();
        }
        pull.end_input();
        pull.open();
        let floor = pull.floor();
        let pre = pull.native_parallel_charge(2);
        assert_eq!(pull.chunk(32), Some((1..=32).collect()));
        let tracker = floor.tracker().clone();
        let ((_, live, _), tracked) = settled(|| (floor.charges(), tracker.bytes_consumed()));
        assert!(live > 0);
        assert_eq!(tracked, pre.max(live), "not max(native chunks, live)");
        assert!(
            tracked < pre + live,
            "the native chunks and the live bytes are summed"
        );
        // A floor above everything live absorbs it; one below it charges
        // what is live.
        let statement = pull.parent.bytes_consumed();
        floor.set_floor(live + 1000);
        assert_eq!(tracker.bytes_consumed(), live + 1000);
        assert_eq!(
            pull.parent.bytes_consumed(),
            statement - tracked + live + 1000
        );
        floor.set_floor(1);
        assert_eq!(tracker.bytes_consumed(), live);
        pull.fragment.close().unwrap();
        drop(pull.fragment);
        assert_eq!(pull.parent.bytes_consumed(), 0);
    });
}

// A KILL after the first Next: the writer receives it, and the close
// refunds the native chunks' charge and every page.
#[test]
fn pull_projection_refunds_its_charge_on_kill() {
    in_time(Duration::from_secs(30), || {
        let mut pull = bare_pull(3);
        for page in 0..3 {
            pull.steps.send(Ok(rows_from(32 * page, true))).unwrap();
        }
        pull.open();
        let floor = pull.floor();
        assert_eq!(pull.chunk(32), Some((1..=32).collect()));
        assert!(pull.parent.bytes_consumed() >= pull.native_parallel_charge(3));
        pull.parent
            .sql_killer()
            .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
        assert_eq!(pull.writer_error().code, 1317);
        pull.end_input();
        pull.fragment.close().unwrap();
        drop(pull.fragment);
        assert_eq!(pull.parent.bytes_consumed(), 0);
        assert_eq!(floor.charges(), (0, 0, 0));
    });
}

// One task on the native serial path: Open charges the child chunk, as the
// native Open; each Next charges what that chunk grew (or shrank), and the
// pages are live bytes of their own.
#[test]
fn pull_projection_charges_as_the_native_serial_path() {
    in_time(Duration::from_secs(30), || {
        let mut pull = bare_pull(1);
        for page in 0..3 {
            pull.steps.send(Ok(rows_from(32 * page, true))).unwrap();
        }
        pull.end_input();
        pull.open();
        let floor = pull.floor();
        let opened = pull.native_serial_charge();
        assert!(opened > 0);
        assert_eq!(
            floor.charges(),
            (0, opened, opened),
            "not the native Open's charge"
        );
        assert_eq!(pull.parent.bytes_consumed(), opened);
        let reader = pull.fragment.reader.clone();
        while pull.chunk(32).is_some() {
            let ((at, live, charged), statement) =
                settled(|| (floor.charges(), floor.tracker().bytes_consumed()));
            let chunk = lock_read(&reader)
                .input
                .as_ref()
                .unwrap()
                .chunk
                .as_ref()
                .unwrap()
                .memory_usage();
            assert_eq!(at, 0);
            assert!(live >= chunk && chunk > 0, "the child chunk is not live");
            assert_eq!((charged, statement), (live, live));
        }
        pull.fragment.close().unwrap();
        drop(pull.fragment);
        assert_eq!(pull.parent.bytes_consumed(), 0);
    });
}

// A Selection in the fragment keeps the native SelectionExec's charge of its
// child chunk at Open; the Projection's own charge starts at the first Next.
#[test]
fn pull_filter_projection_charges_the_selection_at_open_and_the_projection_at_next() {
    in_time(Duration::from_secs(30), || {
        let mut pull = ordered_pull(3);
        for page in 0..4 {
            pull.steps.send(Ok(rows_from(32 * page, true))).unwrap();
        }
        pull.end_input();
        pull.open();
        let floor = pull.floor();
        let selection = pull.native_serial_charge();
        // The fused input belongs to Selection 2. Projection 3 charges
        // its native parallel floor only when the writer asks for rows.
        let mut covered: Vec<_> = pull
            .parent
            .stmt_tracker()
            .get_children_for_test()
            .iter()
            .map(|t| (t.label(), t.bytes_consumed()))
            .collect();
        covered.sort_unstable();
        assert!(selection > 0);
        assert_eq!(covered, [(1, 0), (2, selection), (3, 0)]);
        assert_eq!(floor.charges(), (0, 0, 0));
        assert_eq!(pull.parent.bytes_consumed(), selection);
        let pre = pull.native_parallel_charge(3);
        assert!(pull.chunk(32).is_some());
        let ((at, live, charged), tracked) =
            settled(|| (floor.charges(), floor.tracker().bytes_consumed()));
        assert_eq!((at, charged, tracked), (pre, pre.max(live), pre.max(live)));
        assert!(pull.parent.bytes_consumed() >= selection + charged);
        pull.fragment.close().unwrap();
        drop(pull.fragment);
        assert_eq!(pull.parent.bytes_consumed(), 0);
    });
}

// A refused charge fails the statement with 8175 and delivers no further
// row, at several tasks (the native parallel path), whether the refused
// charge is the native chunks' charge at the first Next (the pages under
// it charge nothing: `ChargeFloor::charge_floor`) or a page grant above
// it at a later Next; the close returns the statement to 0. The armed
// host-parity limit stands for a quota the next charge exceeds.

/// Arms the limit and runs `armed`, then expects two Nexts of 1024 rows
/// (`next` returns its result and the rows it delivered) to fail with 8175
/// and no row; returns the refusal.
fn refused_next(
    parent: &crate::StatementMemory,
    armed: impl FnOnce(),
    next: impl FnMut() -> (Result<(), ExecError>, usize),
) -> (SiteId, i64) {
    tidb_tiforth_statement::host_parity_limit_next_grant(parent);
    armed();
    refused_nexts(parent, next)
}

/// As [`refused_next`], with the limit already armed.
fn refused_nexts(
    parent: &crate::StatementMemory,
    mut next: impl FnMut() -> (Result<(), ExecError>, usize),
) -> (SiteId, i64) {
    for _ in 0..2 {
        let (result, rows) = next();
        let error = result.expect_err("the refused charge did not fail the Next");
        let error = crate::driver::DriverError::from(error).to_mysql_error();
        assert_eq!(error.code, 8175, "{error:?}");
        assert_eq!(rows, 0, "rows delivered after a refused charge");
    }
    tidb_tiforth_statement::host_parity_take_refusal(parent).expect("no refusal recorded")
}

/// Arms the limit, then runs Nexts of 1024 rows (`next` returns its result
/// and the rows in its chunk) until one fails: it fails with 8175, a Next
/// begun once the statement was stopped fails with no row, as does the Next
/// after the failure; returns the rows delivered (by the Nexts that
/// succeeded) and the refusal.
fn refused_later(
    parent: &crate::StatementMemory,
    mut next: impl FnMut() -> (Result<(), ExecError>, usize),
) -> (usize, (SiteId, i64)) {
    tidb_tiforth_statement::host_parity_limit_next_grant(parent);
    let mut delivered = 0;
    let error = loop {
        let stopped = parent.check().is_err();
        let (result, rows) = next();
        if stopped {
            assert!(result.is_err(), "a Next succeeded after a refused charge");
            assert_eq!(rows, 0, "rows delivered after a refused charge");
        }
        match result {
            Ok(()) => {
                assert!(rows > 0, "the input ended without a refusal");
                delivered += rows;
            }
            Err(error) => break error,
        }
    };
    let error = crate::driver::DriverError::from(error).to_mysql_error();
    assert_eq!(error.code, 8175, "{error:?}");
    let (result, rows) = next();
    let error = crate::driver::DriverError::from(result.expect_err("a Next after the failure"))
        .to_mysql_error();
    assert_eq!(error.code, 8175, "{error:?}");
    assert_eq!(rows, 0, "rows delivered after a refused charge");
    let refused =
        tidb_tiforth_statement::host_parity_take_refusal(parent).expect("no refusal recorded");
    (delivered, refused)
}

/// The input of the runs that refuse a page grant.
const ROWS: i64 = 4096;

/// Runs `next` (the first Next), then lowers the native chunks' charge
/// below the pages the route holds: its pages here (32 rows of two
/// integers) never exceed the charge of three native workers' chunks, so
/// with it as charged every later grant is absorbed. The next grant then
/// grows the charge.
fn below_the_pages(floor: &ChargeFloor, next: impl FnOnce()) {
    next();
    let (at, live, _) = settled(|| floor.charges());
    assert!(
        at > 0 && live > 1,
        "no native chunks' charge or no page: {at} {live}"
    );
    floor.set_floor(1);
}

impl OrderedPull {
    fn next_of(&mut self, required: isize) -> (Result<(), ExecError>, usize) {
        let mut req = self.fragment.new_chunk();
        req.set_required_rows(required, self.fragment.max_chunk_size());
        let result = self.fragment.next(&mut req);
        (result, req.num_rows())
    }
}

#[test]
fn pull_projection_fails_on_a_refused_charge_at_several_tasks() {
    in_time(Duration::from_secs(30), || {
        // At the first Next: the native chunks' charge, the pages under it.
        let mut pull = bare_pull(3);
        pull.steps.send(Ok(rows_from(0, true))).unwrap();
        pull.end_input();
        pull.open();
        let pre = pull.native_parallel_charge(3);
        let parent = pull.parent.clone();
        let refused = refused_next(&parent, || {}, || pull.next_of(1024));
        assert_eq!(refused, (tidb_tiforth_statement::NATIVE_CHARGE_SITE, pre));
        pull.fragment.close().unwrap();
        drop(pull.fragment);
        assert_eq!(parent.bytes_consumed(), 0);

        // After the first Next: a page grant above the native chunks'
        // charge. The Nexts before the refusal deliver their rows, none
        // after it.
        let mut pull = bare_pull(3);
        pull.steps.send(Ok(rows_in(0..ROWS, true))).unwrap();
        pull.end_input();
        pull.open();
        let floor = pull.floor();
        let mut taken = 0;
        below_the_pages(&floor, || {
            let (result, rows) = pull.next_of(1024);
            result.unwrap();
            taken += rows;
        });
        let parent = pull.parent.clone();
        let (delivered, refused) = refused_later(&parent, || pull.next_of(1024));
        assert!(taken + delivered < ROWS as usize, "every row delivered");
        // A grant under the native chunks' charge charges nothing: the
        // refused one grew the charge above it.
        assert!(
            refused.0 != tidb_tiforth_statement::NATIVE_CHARGE_SITE && refused.1 > 0,
            "not a page grant: {refused:?}"
        );
        pull.fragment.close().unwrap();
        drop(pull.fragment);
        assert_eq!(parent.bytes_consumed(), 0);
        assert_eq!(floor.charges(), (0, 0, 0));
    });
}

// #refine:#49 B2 PR4 (ruling c1a10256 item 3): a window's Next that fails
// the statement check after it wrote its result chunk delivers no row; no
// later Next delivers a row.
#[test]
fn window_next_failing_after_its_write_delivers_no_row() {
    in_time(Duration::from_secs(30), || {
        let (mut executor, parent, steps) = scripted_reader();
        for start in [0, 32, 64] {
            steps.send(Ok(rows_from(start, true))).unwrap();
        }
        drop(steps);
        executor.open().unwrap();
        assert_writer_rows(&mut executor, 1..=32, 32);
        let fired = Arc::new(AtomicUsize::new(0));
        let hook = {
            let (parent, fired) = (parent.clone(), fired.clone());
            Box::new(move || {
                fired.fetch_add(1, Ordering::SeqCst);
                parent
                    .sql_killer()
                    .send_kill_signal(tidb_sqlkiller::KillSignal::QueryMemoryExceeded);
            })
        };
        super::after_write::HOOK.set(Some(hook));
        assert_eq!(failed_next(&mut executor), (8175, 0));
        assert_eq!(fired.load(Ordering::SeqCst), 1, "the Next wrote no chunk");
        for _ in 0..2 {
            let mut req = executor.new_chunk();
            let _ = executor.next(&mut req);
            assert_eq!(req.num_rows(), 0, "rows delivered after a failed Next");
        }
        executor.close().unwrap();
        drop(executor);
        assert_eq!(parent.bytes_consumed(), 0);
    });
}

/// `ROW_NUMBER() OVER (ORDER BY a)`, or `partitioned`, `ROW_NUMBER() OVER
/// (PARTITION BY a ORDER BY b)`, over the test reader's `(a, b)`: the plain
/// window binding and its executor's meta.
fn row_number_window(
    input: &Schema,
    partitioned: bool,
    ctx: &crate::StmtContext,
) -> (window::WindowBinding, ExecutorMeta) {
    use tidb_expr::expression::Expression;
    let descriptor =
        tidb_expression_aggregation::WindowFuncDesc::new(ctx, "row_number", vec![], false)
            .expect("ROW_NUMBER type inference")
            .expect("ROW_NUMBER descriptor");
    let mut result = Column::new(3, descriptor.base.ret_type.clone());
    result.index = 2;
    result.orig_name = "rn".into();
    let [a, b] = [0, 1].map(|slot| input.columns[slot].clone());
    let (partition_by, order_by) = if partitioned {
        (vec![Expression::Column(a)], b)
    } else {
        (vec![], a)
    };
    let plan = tidb_executor_windows::WindowPlan {
        partition_by,
        order_by: vec![(order_by, false)],
        window_func_descs: vec![descriptor],
        frame: None,
    };
    let mut columns = input.columns.clone();
    columns.push(result);
    let meta = ExecutorMeta::new(Schema::new(columns), 4, 32, 32);
    let native: Vec<_> = input
        .columns
        .iter()
        .map(|c| c.ret_type.clone().unwrap())
        .collect();
    // The reader's chunks: the meta's 32 rows.
    let page_rows = NonZeroUsize::new(meta.max_chunk_size()).unwrap();
    let binding = window::WindowBinding::bind_input(&plan, input, &native, &meta, ctx, page_rows)
        .expect("ROW_NUMBER binds");
    (binding, meta)
}

/// The scripted reader's window made the plain window route of `binding`
/// over `meta`, its source as `make_window_executor` builds a window's: a
/// chunk for every read and the native window's result chunk after each
/// (`window_chunks`), kept for the route's writer (`WindowResults`), which
/// returns them one per Next as the native window does.
fn into_window_route(executor: &mut SqlWindow, binding: window::WindowBinding, meta: ExecutorMeta) {
    {
        let mut source = lock(&executor.source);
        source.chunks = window_chunks(false, &meta, false);
        source.results = Some(Arc::default());
    }
    executor.binding = SqlWindowBinding::Window(binding);
    executor.meta = meta;
}

/// `JSON_ARRAYAGG(b) OVER (PARTITION BY a ORDER BY b ROWS BETWEEN 1
/// FOLLOWING AND 2 FOLLOWING)` over the scripted reader's `(a, b)` (`input`),
/// under the Sort by `(a, b)` it replaces: the partition window route's
/// binding, as `partition_window_route` binds it (one bucket), and the
/// window's meta, its result `j` last.
fn partition_json_window(
    input: &Schema,
    ctx: &crate::StmtContext,
) -> (partition_window::PartitionWindowBinding, ExecutorMeta) {
    use tidb_expr::expression::Expression;
    use tidb_planner_core_operator_logicalop::window::{
        BoundType, FrameBound, FrameType, WindowFrame,
    };
    let [a, b] = [0, 1].map(|slot| input.columns[slot].clone());
    let descriptor = tidb_expression_aggregation::WindowFuncDesc::new(
        ctx,
        "json_arrayagg",
        vec![Expression::Column(b.clone())],
        false,
    )
    .expect("JSON_ARRAYAGG type inference")
    .expect("JSON_ARRAYAGG descriptor");
    let mut result = Column::new(3, descriptor.base.ret_type.clone());
    result.index = 2;
    result.orig_name = "j".into();
    let following = |num| FrameBound {
        bound_type: BoundType::Following,
        num,
        ..FrameBound::default()
    };
    let plan = tidb_executor_windows::WindowPlan {
        partition_by: vec![Expression::Column(a.clone())],
        order_by: vec![(b.clone(), false)],
        window_func_descs: vec![descriptor],
        frame: Some(WindowFrame {
            frame_type: FrameType::Rows,
            start: Some(following(1)),
            end: Some(following(2)),
        }),
    };
    let sort = PhysicalPlan::Sort(tidb_planner_core_operator_physicalop::PhysicalSort {
        by_items: [a, b]
            .into_iter()
            .map(|column| tidb_expression_aggregation::ByItems {
                expr: Expression::Column(column),
                desc: false,
            })
            .collect(),
        ..Default::default()
    });
    let mut columns = input.columns.clone();
    columns.push(result);
    let meta = ExecutorMeta::new(Schema::new(columns), 4, 32, 32);
    let reader = ExecutorMeta::new(input.clone(), 1, 32, 32);
    let binding = partition_window::PartitionWindowBinding::bind(
        &plan,
        &sort,
        &reader,
        &meta,
        ctx,
        NonZeroUsize::MIN,
    )
    .expect("the partition window binds");
    (binding, meta)
}

/// The scripted reader's window made the partition window route of `binding`
/// over `meta`, its source as `make_window_executor` builds a partition
/// window's: a chunk for every read, the native window's fetches of the
/// sorted rows and their result chunks (`window_chunks`, over the Sort),
/// kept for the route's writer (`WindowResults`).
fn into_partition_window_route(
    executor: &mut SqlWindow,
    binding: partition_window::PartitionWindowBinding,
    meta: ExecutorMeta,
) {
    {
        let mut source = lock(&executor.source);
        source.chunks = window_chunks(false, &meta, true);
        source.results = Some(Arc::default());
    }
    executor.binding = SqlWindowBinding::PartitionWindow(binding);
    executor.meta = meta;
}

// #229 design A, ruling 4: an error on a page the route reads ahead fails
// the Next that reads it. `ROW_NUMBER() OVER (ORDER BY a)`, one partition
// of 64 rows (reads of 32 and 32, then a storage failure where the read
// that ends the input would run): the native WindowExec's first Next
// consumes the whole partition (`window.rs` `consume_one_group`,
// `meet_last_group`), so it fetches through that third read and fails,
// returning no row. The route's first Next takes the second read's rows
// ahead (`Run::look_ahead`), which wait for the read after them, and fails
// with it, its chunk empty; no later Next returns a row. Fetching one read
// ahead (#229 r4), the first Next returned the first read's 32 rows.
#[test]
fn window_route_fails_the_next_whose_read_ahead_fails() {
    in_time(Duration::from_secs(30), || {
        let (mut executor, parent, steps) = scripted_reader();
        let ctx = crate::StmtContext::for_query();
        let (binding, meta) = row_number_window(&two_columns(), false, &ctx);
        into_window_route(&mut executor, binding, meta);
        steps.send(Ok(rows_in(0..64, true))).unwrap();
        steps.send(Err(storage_failure())).unwrap();
        drop(steps);
        executor.open().unwrap();
        let mut req = executor.new_chunk();
        req.set_required_rows(32, executor.max_chunk_size());
        let failed = executor
            .next(&mut req)
            .expect_err("the first Next returned a chunk though a read it makes failed");
        let error = crate::driver::DriverError::from(failed).to_mysql_error();
        assert_eq!(error.code, 1205, "{error:?}");
        assert_eq!(req.num_rows(), 0, "rows left in the chunk of a failed Next");
        executor.close().unwrap();
        drop(executor);
        assert_eq!(parent.bytes_consumed(), 0);
    });
}

/// I4: a window's input page may store a NULL in a column declared NOT
/// NULL (docs/requirements.md#declared-not-null-at-host-receipt). The
/// window's bound input declares every field nullable
/// (`WindowBinding::input`, `input_fields_from`), so TiForth's window
/// admits the page; its declared output keeps the plan's NOT NULL
/// (`WindowBinding::output`). `ROW_NUMBER() OVER (ORDER BY a)` over the
/// scripted reader's `(a, b)`, both declared NOT NULL, whose row 2 stores a
/// NULL `b`: as the native window, the Next returns the whole read, though
/// its parent asks for 2 rows, and `b` is the read's own cells (the result
/// chunk aliases them, `WindowResult`), so row 2 comes back with its NULL
/// `b` as Go returns it. Only the window column is TiForth's delivery, and
/// only its declaration is checked at receipt (`write_page_column`).
///
/// Before #229 the route converted `b` out of TiForth and the Next that
/// received row 2 failed with NullabilityViolation, where Go returns it.
///
/// Before the fix the window bound the plan's NOT NULL input, and the read
/// page, whose `b` the input conversion relaxed, failed the run at the
/// window's input ("ROW_NUMBER: input schema differs from bound schema"):
/// the first Next failed although its rows store no NULL.
#[test]
fn window_input_admits_a_stored_null_in_a_not_null_column() {
    use tidb_datatype::{Datum, FieldTypeFlags};
    in_time(Duration::from_secs(30), || {
        let (mut executor, parent, steps) = scripted_reader();
        let ctx = crate::StmtContext::for_query();
        let declared = Schema::new(
            two_columns()
                .columns
                .into_iter()
                .map(|mut column| {
                    column
                        .ret_type
                        .as_mut()
                        .unwrap()
                        .add_flags(FieldTypeFlags::NOT_NULL);
                    column
                })
                .collect(),
        );
        let (binding, meta) = row_number_window(&declared, false, &ctx);
        assert!(binding
            .input
            .fields()
            .iter()
            .all(|field| field.is_nullable()));
        // The declared output keeps the plan's NOT NULL on `a` and `b`.
        assert!(binding.output.fields()[..2]
            .iter()
            .all(|field| !field.is_nullable()));
        into_window_route(&mut executor, binding, meta);
        let rows: Vec<_> = (0..4)
            .map(|a| {
                vec![
                    Datum::Int(a),
                    if a == 2 {
                        Datum::Null
                    } else {
                        Datum::Int(a + 1)
                    },
                ]
            })
            .collect();
        steps
            .send(Ok(crate::test_region::canned_rows(&rows)))
            .unwrap();
        drop(steps);
        executor.open().unwrap();
        // The read's four rows, `(a, b, rn)`, row 2 with its NULL `b`.
        let mut req = executor.new_chunk();
        req.set_required_rows(2, executor.max_chunk_size());
        executor
            .next(&mut req)
            .expect("the read, its stored NULL as Go returns it");
        let received: Vec<_> = (0..req.num_rows())
            .map(|index| {
                let row = req.get_row(index);
                let b = (!row.is_null(1)).then(|| row.get_int64(1));
                (row.get_int64(0), b, row.get_int64(2))
            })
            .collect();
        assert_eq!(
            received,
            [
                (0, Some(1), 1),
                (1, Some(2), 2),
                (2, None, 3),
                (3, Some(4), 4)
            ]
        );
        // The end.
        let mut req = executor.new_chunk();
        executor.next(&mut req).expect("the window's end");
        assert_eq!(req.num_rows(), 0);
        executor.close().unwrap();
        drop(executor);
        assert_eq!(parent.bytes_consumed(), 0);
    });
}

// #refine:#49 B2 PR4 (ruling c1a10256 item 2): at one task the fused
// Selection's source adapter grants are live under the Projection's Open
// charge (the native serial path's child chunk) and charge nothing, so no
// SQL quota refuses them (`host_parity::meters::selection_handoffs`). With
// that charge lowered, the adapter's first grant grows the statement; an
// armed limit refuses it: 8175 and no row, and the statement returns to 0
// after close.
#[test]
fn the_source_adapter_refuses_a_grant_above_a_lowered_floor() {
    in_time(Duration::from_secs(30), || {
        let mut pull = ordered_pull(1);
        pull.steps.send(Ok(rows_from(0, true))).unwrap();
        pull.end_input();
        pull.open();
        let floor = pull.floor();
        let (at, _, charged) = floor.charges();
        assert_eq!(
            at,
            pull.native_serial_charge(),
            "not the native serial path's Open charge"
        );
        assert_eq!(charged, at);
        floor.set_floor(0);
        let parent = pull.parent.clone();
        let refused = refused_next(&parent, || {}, || pull.next_of(1024));
        assert!(
            matches!(refused.0, SOURCE_VALUES_SITE | SOURCE_VALIDITY_SITE) && refused.1 > 0,
            "not a source adapter grant: {refused:?}"
        );
        pull.fragment.close().unwrap();
        drop(pull.fragment);
        assert_eq!(parent.bytes_consumed(), 0);
        assert_eq!(floor.charges(), (0, 0, 0));
    });
}

// #refine:#49 B2 PR4 (ruling 2ad4f413): the fused Selection's grants of the
// first Next are live under the Projection's Open charge too, so no SQL
// quota refuses them either (`selection_handoffs`: failed_selection,
// failed_selection_after_reject). With that charge lowered, a Selection
// grant grows the statement; a limit armed at its site stands for a quota
// between the statement before that grant and after it, and refuses it:
// 8175 and no row, and the statement returns to 0 after close.

/// Runs the fragment route at one task over `pages` with its Open charge
/// lowered to 0 and a limit armed at `site`: the first Next and the one
/// after it fail with 8175 and no row; the statement returns to 0 after
/// close. Returns the refusal, the grants recorded up to it (the refused
/// one last) and the pages read.
fn refused_under_a_lowered_floor(
    pages: Vec<QueryResultSubset>,
    site: SiteId,
) -> ((SiteId, i64), Vec<(SiteId, i64, i64)>, usize) {
    let mut pull = ordered_pull(1);
    for page in pages {
        pull.steps.send(Ok(page)).unwrap();
    }
    pull.end_input();
    pull.open();
    let floor = pull.floor();
    let (at, _, charged) = floor.charges();
    assert_eq!(
        at,
        pull.native_serial_charge(),
        "not the native serial path's Open charge"
    );
    assert_eq!(charged, at);
    floor.set_floor(0);
    let parent = pull.parent.clone();
    tidb_tiforth_statement::host_parity_record_grants(&parent);
    tidb_tiforth_statement::host_parity_limit_next_grant_at(&parent, site);
    let refused = refused_nexts(&parent, || pull.next_of(1024));
    let grants = tidb_tiforth_statement::host_parity_take_grants(&parent);
    let reads = pull.reads()();
    pull.fragment.close().unwrap();
    drop(pull.fragment);
    assert_eq!(parent.bytes_consumed(), 0);
    assert_eq!(floor.charges(), (0, 0, 0));
    assert!(refused.1 > 0);
    assert_eq!(
        grants.last().map(|grant| (grant.0, grant.1)),
        Some(refused),
        "not the last grant: {grants:?}"
    );
    (refused, grants, reads)
}

pub(super) fn is_adapter(grant: &(SiteId, i64, i64)) -> bool {
    matches!(grant.0, SOURCE_VALUES_SITE | SOURCE_VALIDITY_SITE)
}

// The Selection's first chunk: its values (0x4201) after the source
// adapter's grants of the first page.
#[test]
fn the_selection_refuses_its_first_chunk_above_a_lowered_floor() {
    in_time(Duration::from_secs(30), || {
        let (refused, grants, reads) =
            refused_under_a_lowered_floor(vec![rows_from(0, true)], BOOLEAN_VALUES_SITE);
        assert_eq!(refused.0, BOOLEAN_VALUES_SITE);
        let (_, before) = grants.split_last().unwrap();
        assert!(
            !before.is_empty() && before.iter().all(is_adapter),
            "{grants:?}"
        );
        assert_eq!(reads, 1);
    });
}

/// 32 rows of `(a, b)` from `start`, `a < b`, but `a` NULL in every third
/// and `b` in the next: the comparison's validity is neither input's.
fn rows_with_nulls(start: i64) -> QueryResultSubset {
    use tidb_datatype::Datum;
    let rows: Vec<_> = (start..start + 32)
        .map(|a| match a % 3 {
            1 => vec![Datum::Null, Datum::Int(a + 1)],
            2 => vec![Datum::Int(a), Datum::Null],
            _ => vec![Datum::Int(a), Datum::Int(a + 1)],
        })
        .collect();
    crate::test_region::canned_rows(&rows)
}

// After a reject: the Selection rejects every row of the first page, then
// the validity buffer (0x4202) of the second page's chunk is refused.
#[test]
fn the_selection_refuses_a_chunk_after_a_reject_above_a_lowered_floor() {
    in_time(Duration::from_secs(30), || {
        let pages = vec![rows_from(0, false), rows_with_nulls(32)];
        let (refused, grants, reads) = refused_under_a_lowered_floor(pages, BOOLEAN_VALIDITY_SITE);
        assert_eq!(refused.0, BOOLEAN_VALIDITY_SITE);
        assert_eq!(reads, 2);
        // The first page's adapter grants and Selection (the reject: values
        // only), the second page's adapter grants and the values of its
        // chunk; no validity buffer before the refused one.
        let (_, before) = grants.split_last().unwrap();
        let runs: Vec<bool> = before
            .chunk_by(|a, b| is_adapter(a) == is_adapter(b))
            .map(|run| is_adapter(&run[0]))
            .collect();
        assert!(
            matches!(
                runs.as_slice(),
                [true, false, true] | [true, false, true, false]
            ),
            "{grants:?}"
        );
        assert!(
            before
                .iter()
                .all(|grant| is_adapter(grant) || grant.0 == BOOLEAN_VALUES_SITE),
            "{grants:?}"
        );
    });
}

pub(in crate::driver::physical_builder) mod executor_thread_rules {
    use super::*;
    use std::process::{Command, Stdio};
    use std::thread::{self, ThreadId};
    use std::time::Instant;
    use tidb_datatype::Datum;
    use tidb_executor_join::executor::{HashJoinV2Executor, HashJoinV2Plan};
    use tidb_executor_join::joiner::JoinType;
    use tidb_goruntime::worker_pool;

    // The process pool is global and cannot be resized after initialization.
    // Isolate these tests from other tests and bound a potential deadlock.
    fn with_one_public_worker(test: &str, run: impl FnOnce()) {
        with_public_workers(module_path!(), test, 1, run);
    }

    /// Runs `module::test` alone in a child test process whose shared CPU
    /// pool has `workers` workers, failing it if it stalls for 30 s.
    pub(in crate::driver::physical_builder) fn with_public_workers(
        module: &str,
        test: &str,
        workers: usize,
        run: impl FnOnce(),
    ) {
        const CHILD: &str = "TIDB_EXECUTOR_THREAD_RULES_TEST";
        let (_, module) = module.split_once("::").unwrap();
        let name = format!("{module}::{test}");
        if std::env::var(CHILD).as_deref() == Ok(name.as_str()) {
            worker_pool::start_public_workers_for_test(workers);
            run();
            return;
        }

        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &name, "--nocapture"])
            .env(CHILD, &name)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        while child.try_wait().unwrap().is_none() {
            if Instant::now() >= deadline {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("{name} stalled with {workers} public worker(s)");
            }
            thread::sleep(Duration::from_millis(20));
        }
        let output = child.wait_with_output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("test result: ok. 1 passed"),
            "{name}: {stdout}"
        );
    }

    struct Probe {
        fragment: SqlFragment,
        pool_rows: Arc<AtomicUsize>,
    }

    impl Executor for Probe {
        fn open(&mut self) -> Result<(), ExecError> {
            self.fragment.open()
        }

        fn next(&mut self, chunk: &mut Chunk) -> Result<(), ExecError> {
            self.fragment.next(chunk)?;
            if thread::current().name() == Some("tidb-exec-pool") {
                self.pool_rows
                    .fetch_add(chunk.num_rows(), Ordering::Relaxed);
            }
            Ok(())
        }

        fn close(&mut self) -> Result<(), ExecError> {
            self.fragment.close()
        }

        fn schema(&self) -> &Schema {
            self.fragment.schema()
        }

        fn ret_field_types(&self) -> &[FieldType] {
            self.fragment.ret_field_types()
        }

        fn init_cap(&self) -> usize {
            self.fragment.init_cap()
        }

        fn max_chunk_size(&self) -> usize {
            self.fragment.max_chunk_size()
        }

        fn new_chunk(&self) -> Chunk {
            self.fragment.new_chunk()
        }
    }

    #[test]
    fn native_hash_join_probe_can_pull_tiforth_on_the_only_public_worker() {
        with_one_public_worker(
            "native_hash_join_probe_can_pull_tiforth_on_the_only_public_worker",
            || {
                let mut pull = ordered_pull(2);
                for start in [0, 32, 64] {
                    pull.steps.send(Ok(rows_from(start, true))).unwrap();
                }
                pull.end_input();
                let pool_rows = Arc::new(AtomicUsize::new(0));
                let probe = Probe {
                    fragment: pull.fragment,
                    pool_rows: Arc::clone(&pool_rows),
                };
                let ty = probe.ret_field_types()[0].clone();
                let build_schema = Schema::new(vec![Column::new(101, ty.clone())]);
                let output_schema = Schema::new(vec![
                    Column::new(102, ty.clone()),
                    Column::new(101, ty.clone()),
                ]);
                let keys = [1, 35, 69];
                let build = crate::mem_table::MemTableSourceExec::new(
                    ExecutorMeta::new(build_schema, 102, 32, 32),
                    keys.iter().map(|&key| vec![Datum::Int(key)]).collect(),
                );
                let ctx = crate::StmtContext::for_query_with_memory(pull.parent.clone());
                let mut join = HashJoinV2Executor::new(
                    ExecutorMeta::new(output_schema, 103, 32, 32),
                    HashJoinV2Plan {
                        concurrency: 1,
                        join_type: JoinType::Inner,
                        right_as_build_side: true,
                        build_key_indices: vec![0],
                        probe_key_indices: vec![0],
                        build_key_types: vec![ty.clone()],
                        probe_key_types: vec![ty],
                        l_used: vec![0],
                        r_used: vec![0],
                        l_used_in_other_condition: vec![],
                        r_used_in_other_condition: vec![],
                        build_filter: vec![],
                        probe_filter: vec![],
                        other_condition: vec![],
                        vectorized: true,
                    },
                    Box::new(probe),
                    Box::new(build),
                    ctx,
                    pull.parent,
                );
                join.open().unwrap();
                let mut chunk = join.new_chunk();
                let mut rows = Vec::new();
                loop {
                    join.next(&mut chunk).unwrap();
                    if chunk.num_rows() == 0 {
                        break;
                    }
                    rows.extend(writer_rows(&chunk));
                }
                join.close().unwrap();
                rows.sort_unstable();
                assert_eq!(rows, keys.map(|key| (key, key)));
                assert!(
                    pool_rows.load(Ordering::Relaxed) > 0,
                    "the native probe fetcher read no rows on the public pool"
                );
            },
        );
    }

    #[test]
    fn next_caller_advances_tiforth_with_no_public_worker_available() {
        with_one_public_worker(
            "next_caller_advances_tiforth_with_no_public_worker_available",
            || {
                let (entered, worker_running) = mpsc::channel();
                let (release_worker, release) = mpsc::channel::<()>();
                worker_pool::enqueue_public(Box::new(move || {
                    entered.send(()).unwrap();
                    let _ = release.recv();
                }));
                worker_running.recv_timeout(TIMEOUT).unwrap();

                let mut pull = ordered_pull(2);
                let projection_threads = Arc::new(Mutex::new(Vec::<ThreadId>::new()));
                let observed = Arc::clone(&projection_threads);
                pull.fragment.hooks.projection = Some(Arc::new(move |_page: &Batch| {
                    lock(&observed).push(thread::current().id());
                }));
                for start in [0, 32, 64] {
                    pull.steps.send(Ok(rows_from(start, true))).unwrap();
                }
                pull.end_input();
                pull.open();
                let rows: Vec<_> = pull.chunks(1).into_iter().flatten().collect();
                pull.fragment.close().unwrap();
                drop(release_worker);

                assert_eq!(rows, (1..=96).collect::<Vec<_>>());
                let threads = lock(&projection_threads);
                assert!(!threads.is_empty());
                assert!(threads.iter().all(|id| *id == thread::current().id()));
            },
        );
    }

    // V2 HashJoin probe: the TiForth fragment under the probe fetcher is
    // pulled from the shared CPU pool (`probe_stage.rs` `run_batch`). A
    // fragment of one task reads its child on that thread, as a native
    // serial probe child does, and has no lane. With several tasks the pool
    // thread may wait on the run's outlet, but never runs a native read
    // itself and never waits for a lane slot (#tiforth-general:#34 item 3,
    // PR 1).

    /// The thread of every coprocessor response the fragment's native
    /// reader takes, and the pages the test releases. `killed`: the
    /// response fails once the statement is killed, as a real transport's
    /// cancellation does.
    #[derive(Clone)]
    struct ThreadCop {
        cop: ScriptedCop,
        threads: Arc<Mutex<Vec<String>>>,
        killed: Option<crate::StatementMemory>,
    }

    impl std::fmt::Debug for ThreadCop {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("ThreadCop")
                .field("killable", &self.killed.is_some())
                .finish()
        }
    }

    impl Client for ThreadCop {
        fn send(&self, _: &TransportRequest) -> Box<dyn Response + Send> {
            Box::new(self.clone())
        }

        fn is_request_type_supported(&self, _: i64, _: i64) -> bool {
            true
        }
    }

    impl Response for ThreadCop {
        fn next(&mut self) -> Result<Option<QueryResultSubset>, QueryResponseError> {
            let name = thread::current().name().unwrap_or("unnamed").to_owned();
            lock(&self.threads).push(name);
            let Some(statement) = &self.killed else {
                return self.cop.next();
            };
            let deadline = Instant::now() + TIMEOUT;
            loop {
                match lock(&self.cop.0).recv_timeout(Duration::from_millis(5)) {
                    Ok(step) => return step.map(Some),
                    Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(None),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
                if statement.sql_killer().get_kill_signal()
                    != tidb_sqlkiller::KillSignal::UnspecifiedKillSignal
                {
                    return Err(QueryResponseError::Source("cancelled by KILL".into()));
                }
                if Instant::now() > deadline {
                    return Err(QueryResponseError::Source(
                        "test cop response timed out".into(),
                    ));
                }
            }
        }

        fn close(&mut self) -> Result<(), QueryResponseError> {
            Ok(())
        }
    }

    /// [`ordered_pull`] over a [`ThreadCop`].
    fn recorded_pull(tasks: usize, killable: bool) -> (OrderedPull, Arc<Mutex<Vec<String>>>) {
        let (steps, script) = mpsc::channel();
        let parent = crate::StatementMemory::default()
            .with_tmp_storage_on_oom(false)
            .with_coprocessor_worker_scope();
        parent.renew_coprocessor_worker_scope();
        let threads = Arc::new(Mutex::new(Vec::new()));
        let cop = ThreadCop {
            cop: ScriptedCop(Arc::new(Mutex::new(script))),
            threads: Arc::clone(&threads),
            killed: killable.then(|| parent.clone()),
        };
        let store =
            ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
                .with_client(Arc::new(cop));
        let ctx = crate::StmtContext::for_query_with_memory(parent.clone())
            .with_txn_store(Box::new(store));
        let (binding, reader, meta) = native_projection(&ctx);
        let pull = OrderedPull {
            fragment: binding.fragment(reader, meta, ctx.statement_memory(), 1, 3, tasks),
            parent,
            steps,
            outlet: Arc::default(),
        };
        (pull, threads)
    }

    /// Sends one page of rows from each of `starts`, `gap` apart, then the
    /// input's end: reads wait for pages that are not there yet.
    fn feed_late(
        pull: &mut OrderedPull,
        starts: Vec<i64>,
        gap: Duration,
    ) -> thread::JoinHandle<()> {
        let steps = std::mem::replace(&mut pull.steps, mpsc::channel().0);
        thread::spawn(move || {
            for start in starts {
                thread::sleep(gap);
                if steps.send(Ok(rows_from(start, true))).is_err() {
                    return;
                }
            }
        })
    }

    /// A V2 HashJoin probing `probe`, built over `keys`, as in
    /// `native_hash_join_probe_can_pull_tiforth_on_the_only_public_worker`.
    fn v2_join(
        probe: impl Executor + 'static,
        keys: &[i64],
        parent: crate::StatementMemory,
    ) -> HashJoinV2Executor<crate::StmtContext> {
        let ty = probe.ret_field_types()[0].clone();
        let build_schema = Schema::new(vec![Column::new(101, ty.clone())]);
        let output_schema = Schema::new(vec![
            Column::new(102, ty.clone()),
            Column::new(101, ty.clone()),
        ]);
        let build = crate::mem_table::MemTableSourceExec::new(
            ExecutorMeta::new(build_schema, 102, 32, 32),
            keys.iter().map(|&key| vec![Datum::Int(key)]).collect(),
        );
        let ctx = crate::StmtContext::for_query_with_memory(parent.clone());
        HashJoinV2Executor::new(
            ExecutorMeta::new(output_schema, 103, 32, 32),
            HashJoinV2Plan {
                concurrency: 1,
                join_type: JoinType::Inner,
                right_as_build_side: true,
                build_key_indices: vec![0],
                probe_key_indices: vec![0],
                build_key_types: vec![ty.clone()],
                probe_key_types: vec![ty],
                l_used: vec![0],
                r_used: vec![0],
                l_used_in_other_condition: vec![],
                r_used_in_other_condition: vec![],
                build_filter: vec![],
                probe_filter: vec![],
                other_condition: vec![],
                vectorized: true,
            },
            Box::new(probe),
            Box::new(build),
            ctx,
            parent,
        )
    }

    /// The join's rows to the end, sorted, or its first error.
    fn join_rows(
        join: &mut HashJoinV2Executor<crate::StmtContext>,
    ) -> Result<Vec<(i64, i64)>, ExecError> {
        join.open()?;
        let mut chunk = join.new_chunk();
        let mut rows = Vec::new();
        loop {
            join.next(&mut chunk)?;
            if chunk.num_rows() == 0 {
                break;
            }
            rows.extend(writer_rows(&chunk));
        }
        rows.sort_unstable();
        Ok(rows)
    }

    /// Whether a fragment of `tasks` tasks under a V2 probe may read its
    /// child on a thread of this name: one task on the threads that call its
    /// Next, the pool's and the join's caller's; several on the run's I/O
    /// lane or on that caller, never on the pool.
    fn may_read(tasks: usize, thread: &str) -> bool {
        let forbidden = match tasks {
            1 => "tidb-tiforth-reader",
            _ => "tidb-exec-pool",
        };
        thread != forbidden
    }

    #[test]
    fn probe_pool_thread_leaves_several_tasks_reads_to_the_lane() {
        let name = "probe_pool_thread_leaves_several_tasks_reads_to_the_lane";
        with_one_public_worker(name, || {
            for tasks in [1, 2] {
                let (mut pull, threads) = recorded_pull(tasks, false);
                let feeder = feed_late(&mut pull, vec![0, 32, 64], Duration::from_millis(20));
                let pool_rows = Arc::new(AtomicUsize::new(0));
                let parent = pull.parent.clone();
                let probe = Probe {
                    fragment: pull.fragment,
                    pool_rows: Arc::clone(&pool_rows),
                };
                let mut join = v2_join(probe, &[1, 35, 69], parent.clone());
                let rows = join_rows(&mut join).unwrap();
                join.close().unwrap();
                feeder.join().unwrap();
                assert_eq!(rows, vec![(1, 1), (35, 35), (69, 69)], "tasks {tasks}");
                assert!(
                    pool_rows.load(Ordering::Relaxed) > 0,
                    "tasks {tasks}: the probe fetcher pulled no rows on the pool"
                );
                let threads = lock(&threads);
                assert!(!threads.is_empty(), "tasks {tasks}: no native read");
                assert!(
                    threads.iter().all(|name| may_read(tasks, name)),
                    "tasks {tasks}: a native read ran on another thread: {threads:?}"
                );
                assert_eq!(parent.bytes_consumed(), 0, "tasks {tasks}");
            }
        });
    }

    /// Rule 2 with a one-wide reader lane and two tasks whose pages come
    /// late: no native read runs on the pool thread, and the statement
    /// returns every row. Whether the pool thread meets the lane full here
    /// depends on timing; `host_run`'s
    /// `a_shared_pool_thread_queues_io_on_a_full_lane` forces it.
    #[test]
    fn probe_pool_thread_with_a_one_wide_reader_lane_returns_every_row() {
        with_one_public_worker(
            "probe_pool_thread_with_a_one_wide_reader_lane_returns_every_row",
            || {
                let (mut pull, threads) = recorded_pull(2, false);
                let starts = (0..8).map(|page| page * 32).collect::<Vec<_>>();
                let feeder = feed_late(&mut pull, starts.clone(), Duration::from_millis(15));
                let parent = pull.parent.clone();
                let probe = Probe {
                    fragment: pull.fragment,
                    pool_rows: Arc::default(),
                };
                let keys = starts.iter().map(|start| start + 1).collect::<Vec<_>>();
                let mut join = v2_join(probe, &keys, parent.clone());
                let rows = join_rows(&mut join).unwrap();
                join.close().unwrap();
                feeder.join().unwrap();
                assert_eq!(rows, keys.iter().map(|&key| (key, key)).collect::<Vec<_>>());
                let threads = lock(&threads);
                assert!(
                    threads.iter().all(|name| name != "tidb-exec-pool"),
                    "{threads:?}"
                );
                assert_eq!(parent.bytes_consumed(), 0);
            },
        );
    }

    /// A step that panics on the pool thread is caught where it runs
    /// (`tiforth_pipeline_run.rs` `caught`; with one task, the core's
    /// `PushRun::turn`): the statement fails and the same pool thread then
    /// runs the next statement as if alone, its help marks clear.
    #[test]
    fn probe_pool_thread_survives_a_panicking_step_with_clear_marks() {
        with_one_public_worker(
            "probe_pool_thread_survives_a_panicking_step_with_clear_marks",
            || [1, 2].into_iter().for_each(survives_a_panicking_step),
        );
    }

    fn survives_a_panicking_step(tasks: usize) {
        let (mut first, _) = recorded_pull(tasks, false);
        let panicked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let once = Arc::clone(&panicked);
        first.fragment.hooks.projection = Some(Arc::new(move |_page: &Batch| {
            let on_pool = thread::current().name() == Some("tidb-exec-pool");
            if on_pool && !once.swap(true, Ordering::SeqCst) {
                panic!("injected step panic on the pool thread");
            }
        }));
        let feeder = feed_late(&mut first, vec![0, 32, 64], Duration::from_millis(10));
        let parent = first.parent.clone();
        let probe = Probe {
            fragment: first.fragment,
            pool_rows: Arc::default(),
        };
        let mut join = v2_join(probe, &[1, 35, 69], parent.clone());
        let error = join_rows(&mut join).expect_err("the panicking step fails the statement");
        let _ = join.close();
        feeder.join().unwrap();
        assert!(
            panicked.load(Ordering::SeqCst),
            "no step ran on the pool thread"
        );
        assert!(format!("{error:?}").contains("panicked"), "{error:?}");

        assert_eq!(worker_pool::submit(super::help_marks), (0, 0));
        let (mut second, threads) = recorded_pull(tasks, false);
        let feeder = feed_late(&mut second, vec![0, 32, 64], Duration::from_millis(10));
        let parent = second.parent.clone();
        let pool_rows = Arc::new(AtomicUsize::new(0));
        let probe = Probe {
            fragment: second.fragment,
            pool_rows: Arc::clone(&pool_rows),
        };
        let mut join = v2_join(probe, &[1, 35, 69], parent.clone());
        assert_eq!(
            join_rows(&mut join).unwrap(),
            vec![(1, 1), (35, 35), (69, 69)]
        );
        join.close().unwrap();
        feeder.join().unwrap();
        assert!(pool_rows.load(Ordering::Relaxed) > 0);
        assert!(lock(&threads).iter().all(|name| may_read(tasks, name)));
        assert_eq!(worker_pool::submit(super::help_marks), (0, 0));
        assert_eq!(parent.bytes_consumed(), 0);
    }

    /// KILL while the pool thread waits on the outlet for a lane read: the
    /// statement returns the kill error at once, and its memory returns to 0.
    #[test]
    fn kill_wakes_the_probe_pool_thread_waiting_for_the_lane() {
        with_one_public_worker(
            "kill_wakes_the_probe_pool_thread_waiting_for_the_lane",
            || {
                let (mut pull, threads) = recorded_pull(2, true);
                // The first page answers the probe's first chunk on the caller;
                // the rest never comes, so the pool thread waits for the lane.
                pull.steps.send(Ok(rows_from(0, true))).unwrap();
                let parent = pull.parent.clone();
                let pool_waiting = Arc::new(AtomicUsize::new(0));
                let probe = Probe {
                    fragment: pull.fragment,
                    pool_rows: Arc::clone(&pool_waiting),
                };
                let mut join = v2_join(probe, &[1, 35], parent.clone());
                let killer = {
                    let parent = parent.clone();
                    let threads = Arc::clone(&threads);
                    thread::spawn(move || {
                        // Kill once the lane is inside its second read.
                        let deadline = Instant::now() + TIMEOUT;
                        while lock(&threads).len() < 2 && Instant::now() < deadline {
                            thread::sleep(Duration::from_millis(1));
                        }
                        thread::sleep(Duration::from_millis(20));
                        let killed = Instant::now();
                        parent
                            .sql_killer()
                            .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
                        killed
                    })
                };
                let error = join_rows(&mut join).expect_err("KILL fails the statement");
                let returned = Instant::now();
                let killed = killer.join().unwrap();
                assert!(
                    returned.duration_since(killed) < Duration::from_secs(2),
                    "the statement returned {:?} after KILL",
                    returned.duration_since(killed)
                );
                assert_eq!(
                    crate::driver::DriverError::from(error.clone())
                        .to_mysql_error()
                        .code,
                    1317,
                    "{error:?}"
                );
                let _ = join.close();
                drop(pull.steps);
                assert!(lock(&threads).iter().all(|name| name != "tidb-exec-pool"));
                let deadline = Instant::now() + TIMEOUT;
                while parent.bytes_consumed() != 0 && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(1));
                }
                assert_eq!(parent.bytes_consumed(), 0, "memory after KILL and close");
            },
        );
    }

    /// A probe child that records the thread and the help marks left after
    /// each `next` on a pool thread, and after its first pool call that
    /// returns rows moves the following calls to the other of two pool
    /// workers ([`move_next_call`]).
    struct MovingProbe {
        fragment: SqlFragment,
        calls: Arc<Mutex<Vec<(ThreadId, (usize, usize))>>>,
        /// The pool thread of the first pool call.
        first: Option<ThreadId>,
        triggered: bool,
        /// A pool call has started on a thread other than `first`.
        moved: Arc<std::sync::atomic::AtomicBool>,
    }

    impl Executor for MovingProbe {
        fn open(&mut self) -> Result<(), ExecError> {
            self.fragment.open()
        }

        fn next(&mut self, chunk: &mut Chunk) -> Result<(), ExecError> {
            let on_pool = thread::current().name() == Some("tidb-exec-pool");
            let here = thread::current().id();
            if on_pool && *self.first.get_or_insert(here) != here {
                self.moved.store(true, Ordering::SeqCst);
            }
            self.fragment.next(chunk)?;
            if on_pool {
                lock(&self.calls).push((here, super::help_marks()));
                if !self.triggered && chunk.num_rows() > 0 {
                    self.triggered = true;
                    move_next_call(&self.moved);
                }
            }
            Ok(())
        }

        fn close(&mut self) -> Result<(), ExecError> {
            self.fragment.close()
        }

        fn schema(&self) -> &Schema {
            self.fragment.schema()
        }

        fn ret_field_types(&self) -> &[FieldType] {
            self.fragment.ret_field_types()
        }

        fn init_cap(&self) -> usize {
            self.fragment.init_cap()
        }

        fn max_chunk_size(&self) -> usize {
            self.fragment.max_chunk_size()
        }

        fn new_chunk(&self) -> Chunk {
            self.fragment.new_chunk()
        }
    }

    /// Called on pool worker X inside a probe call, with two workers: parks
    /// the other worker Y in a blocker job (X is busy, so only Y can take
    /// it), then queues a holder job. X takes the holder when its fetch
    /// batch ends, ahead of the probe's next batch, which the fetcher queues
    /// behind it. The holder releases Y and waits until a probe call has
    /// started on another thread, so only Y can run the next batch.
    fn move_next_call(moved: &Arc<std::sync::atomic::AtomicBool>) {
        let (parked_tx, parked) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        worker_pool::enqueue_public(Box::new(move || {
            parked_tx.send(()).unwrap();
            let _ = released.recv_timeout(TIMEOUT);
        }));
        parked
            .recv_timeout(TIMEOUT)
            .expect("the other pool worker parks");
        let moved = Arc::clone(moved);
        worker_pool::enqueue_public(Box::new(move || {
            drop(release);
            let deadline = Instant::now() + TIMEOUT;
            while !moved.load(Ordering::SeqCst) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(1));
            }
        }));
    }

    /// R1-threads (#34 item 3, PR 2): run state lives on the run, not on the
    /// thread. The probe's calls of one fragment run on both pool workers
    /// (later calls are moved to the other worker), every page arrives once,
    /// and the thread's help marks are clear after each call. One and two
    /// tasks, pages arriving late.
    #[test]
    fn probe_calls_on_two_pool_threads_keep_the_run() {
        with_public_workers(
            module_path!(),
            "probe_calls_on_two_pool_threads_keep_the_run",
            2,
            || {
                for tasks in [1, 2] {
                    let (mut pull, threads) = recorded_pull(tasks, false);
                    let starts = (0..8).map(|page| page * 32).collect::<Vec<_>>();
                    let feeder = feed_late(&mut pull, starts.clone(), Duration::from_millis(5));
                    let parent = pull.parent.clone();
                    let calls = Arc::new(Mutex::new(Vec::new()));
                    let probe = MovingProbe {
                        fragment: pull.fragment,
                        calls: Arc::clone(&calls),
                        first: None,
                        triggered: false,
                        moved: Arc::default(),
                    };
                    let keys = starts.iter().map(|start| start + 1).collect::<Vec<_>>();
                    let mut join = v2_join(probe, &keys, parent.clone());
                    let rows = join_rows(&mut join).unwrap();
                    join.close().unwrap();
                    feeder.join().unwrap();
                    assert_eq!(
                        rows,
                        keys.iter().map(|&key| (key, key)).collect::<Vec<_>>(),
                        "tasks {tasks}"
                    );
                    let calls = lock(&calls);
                    let pool_threads: std::collections::HashSet<_> =
                        calls.iter().map(|(thread, _)| *thread).collect();
                    assert!(
                        pool_threads.len() >= 2,
                        "tasks {tasks}: the probe ran on {} pool thread(s)",
                        pool_threads.len()
                    );
                    assert!(
                        calls.iter().all(|(_, marks)| *marks == (0, 0)),
                        "tasks {tasks}: marks left after a call: {calls:?}"
                    );
                    assert!(
                        lock(&threads).iter().all(|name| may_read(tasks, name)),
                        "tasks {tasks}"
                    );
                    assert_eq!(parent.bytes_consumed(), 0, "tasks {tasks}");
                }
            },
        );
    }
}

/// A pool job carrying run X runs a step of run Y meanwhile (helping Y from
/// a waiting loop inside the job, as nested runs under a V2 probe can):
/// only X's own returned step opens X's carry, so X's producer wakes are not
/// held on this thread behind Y's work (#tiforth-general:#34 item 3, PR 1).
#[test]
fn a_step_of_another_run_does_not_open_the_carried_runs_wakes() {
    let x = Outlet::new();
    let y = Outlet::new();
    let open =
        || super::CARRIED.with(|carried| carried.borrow().as_ref().map(|(_, _, open)| *open));
    super::carrying(&x, false, || {
        assert_eq!(open(), Some(false));
        super::carry_from_here(&y);
        assert_eq!(open(), Some(false), "another run's step opened the carry");
        super::carry_from_here(&x);
        assert_eq!(open(), Some(true));
    });
    assert_eq!(open(), None);
}

#[path = "tiforth_sql_inner_tests.rs"]
mod inner_tests;
