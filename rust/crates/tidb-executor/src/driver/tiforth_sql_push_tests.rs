use super::*;
use std::ops::Range;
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
}

struct ReadStarted {
    range: tidb_txnkv::KeyRange,
    start_ts: u64,
    request: Arc<CancelHandle>,
    labels: Option<labels::LabelSet>,
    end: mpsc::Sender<ReadEnd>,
}

#[derive(Debug, Clone)]
struct BlockingCop {
    started: mpsc::Sender<ReadStarted>,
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
                request: self.request.clone(),
                labels: labels::goroutine_labels(),
                end,
            })
            .unwrap();
        match command.recv_timeout(HOLD).expect("native read command") {
            ReadEnd::Page(rows) => Ok(Some(rows)),
            ReadEnd::Eof => Ok(None),
        }
    }

    fn close(&mut self) -> Result<(), QueryResponseError> {
        Ok(())
    }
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
    let bound = BoundSelection::new(predicate, FunctionRequirements::default(), false);
    FragmentStage::new(id, StageOperator::Selection(bound))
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
    let mut fragment = binding.fragment(reader, meta, ctx.statement_memory(), 1, 3, 1);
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
    Box::new(binding.fragment(reader, meta, ctx.statement_memory(), 1, 3, tasks))
}

/// The fragment of [`ordered_pull`] at two tasks, whose native reads the test
/// answers one at a time.
struct BlockedReader {
    fragment: SqlFragment,
    parent: crate::StatementMemory,
    reads: mpsc::Receiver<ReadStarted>,
}

fn reader_for(client: Arc<dyn Client>) -> (SqlFragment, crate::StatementMemory) {
    let store = ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
        .with_client(client);
    let parent = crate::StatementMemory::default()
        .with_tmp_storage_on_oom(false)
        .with_coprocessor_worker_scope();
    parent.renew_coprocessor_worker_scope();
    let ctx =
        crate::StmtContext::for_query_with_memory(parent.clone()).with_txn_store(Box::new(store));
    let (binding, reader, meta) = native_projection(&ctx);
    let fragment = binding.fragment(reader, meta, ctx.statement_memory(), 1, 3, 2);
    (fragment, parent)
}

/// The outlet of `fragment`'s run, once a Next starts one of several tasks.
fn outlet_when_started(fragment: &mut SqlFragment) -> Arc<std::sync::OnceLock<Arc<Outlet>>> {
    let outlet = Arc::<std::sync::OnceLock<Arc<Outlet>>>::default();
    let started = outlet.clone();
    fragment.hooks.started = Some(Arc::new(move |round: &StatementRound| {
        let _ = started.set(round.outlet().clone());
    }));
    outlet
}

fn blocking_reader() -> BlockedReader {
    let (started, reads) = mpsc::channel();
    let (fragment, parent) = reader_for(Arc::new(BlockingCop { started }));
    BlockedReader {
        fragment,
        parent,
        reads,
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

/// The next chunk's `b`s.
fn next_rows(fragment: &mut SqlFragment) -> Vec<i64> {
    let mut req = fragment.new_chunk();
    fragment.next(&mut req).unwrap();
    writer_rows(&req).map(|(b, _)| b).collect()
}

/// The MySQL code of the error the writer's Next fails with, and the rows
/// it left.
fn failed_next(fragment: &mut SqlFragment) -> (u16, usize) {
    let mut req = fragment.new_chunk();
    let error =
        crate::driver::DriverError::from(fragment.next(&mut req).unwrap_err()).to_mysql_error();
    (error.code, req.num_rows())
}

fn send_kill(statement: &crate::StatementMemory) {
    statement
        .sql_killer()
        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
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

// A read that returns its page only after the KILL, as a late storage reply
// can: the run ends only then, the page is not frozen into Arrow, no row of it
// reaches the writer, and Close returns the statement to its charge before
// Open. The first Next reads the first page itself; the read after it, on a
// lane, carries the SQL and plan labels of the statement, and no worker keeps
// them after Close. The reopened fragment reads and delivers its own rows.
#[test]
fn a_late_page_is_dropped_before_the_reopen() {
    let BlockedReader {
        mut fragment,
        parent,
        reads,
    } = blocking_reader();
    let charges = || {
        (
            parent.stmt_tracker().bytes_consumed(),
            parent.bytes_consumed(),
        )
    };
    let digests = labels::with_labels(
        None,
        &[
            ("sql_digest", "read-kill".to_owned()),
            ("plan_digest", "read-plan".to_owned()),
        ],
    );
    let outlet = outlet_when_started(&mut fragment);
    let baseline = charges();
    let mut recording = None;
    let first = while_answering(
        || {
            // The writer, which could take the second read, leaves it to a lane.
            host_run::writer_takes_no_steps(true);
            with_worker_labels(Some(&digests), || {
                fragment.open().unwrap();
                next_rows(&mut fragment)
            })
        },
        || {
            let first = native_read(&reads);
            assert_eq!(first.labels.as_ref(), Some(&digests));
            first.end.send(ReadEnd::Page(rows_from(0, true))).unwrap();
            let old = native_read(&reads);
            assert!(charges().0 > baseline.0);
            assert_eq!(
                old.labels.as_ref(),
                Some(&digests),
                "the read lost its SQL and plan labels"
            );
            let taken = |state: &OutletState| state.accepted == 1 && state.page.is_none();
            assert!(wait_on(&outlet, STATE_WAIT, taken));
            recording = Some(GrantRecording::start(&parent));
            send_kill(&parent);
            std::thread::sleep(Duration::from_millis(100));
            assert!(
                !lock(&outlet.get().unwrap().state).finished,
                "the run ended during a native read"
            );
            old.end.send(ReadEnd::Page(rows_from(32, true))).unwrap();
        },
    );
    assert_eq!(first, (1..=32).collect::<Vec<_>>());
    let old_outlet = outlet.get().unwrap().clone();
    let recording = recording.expect("the KILL during the second read");
    let failed = failed_next(&mut fragment);
    assert_eq!(failed, (1317, 0));
    fragment.close().unwrap();
    assert_eq!(charges(), baseline, "old read charges after Close");
    let caller = labels::current_thread_id();
    for id in labels::threads_labelled("sql_digest", "read-kill") {
        assert!(
            id == caller || labels::labels_at(id, SystemTime::now()).as_ref() != Some(&digests),
            "statement labels remained on a worker after Close"
        );
    }
    let old_grants = recording.finish();
    assert!(
        !old_grants.iter().any(is_adapter),
        "retired storage rows were frozen into an Arrow page: {old_grants:?}"
    );
    {
        let state = lock(&old_outlet.state);
        assert_eq!(state.accepted, 1, "a page after the first");
        assert!(state.page.is_none() && state.remainder.is_none() && state.queue.is_empty());
    }

    parent.sql_killer().reset();
    fragment.open().unwrap();
    let recording = GrantRecording::start(&parent);
    while_answering(
        || {
            assert_eq!(next_rows(&mut fragment), (65..=96).collect::<Vec<_>>());
            assert!(next_rows(&mut fragment).is_empty());
        },
        || {
            let read = native_read(&reads);
            assert!(!read.request.is_cancelled());
            read.end.send(ReadEnd::Page(rows_from(64, true))).unwrap();
            native_read(&reads).end.send(ReadEnd::Eof).unwrap();
        },
    );
    let new_grants = recording.finish();
    assert!(
        new_grants.iter().any(is_adapter),
        "live pages must charge the adapter"
    );
    fragment.close().unwrap();
    assert_eq!(charges(), baseline);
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

/// What a task of an ordered run did to the statement shows once every
/// earlier input is done and the writer waits for rows, and never after the
/// run was stopped.
#[test]
fn a_task_of_an_ordered_run_waits_for_the_turn_of_its_input() {
    let outlet = Arc::new(Outlet::new().filled(8));
    outlet.release_in_order(2);
    outlet.order_take(0, 0);
    outlet.order_take(1, 1);
    let mut cx = Context::from_waker(futures::task::noop_waker_ref());
    let mut first = Box::pin(outlet.input_turn((0, 0), true));
    let mut second = Box::pin(outlet.input_turn((1, 0), true));
    // Its input is the next one, but no writer waits.
    assert!(first.as_mut().poll(&mut cx).is_pending());
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 8);
    assert_eq!(first.as_mut().poll(&mut cx), Poll::Ready(true));
    assert!(second.as_mut().poll(&mut cx).is_pending());
    outlet.order_next(0);
    assert_eq!(second.as_mut().poll(&mut cx), Poll::Ready(true));

    outlet.order_take(0, 2);
    let mut stopped = Box::pin(outlet.input_turn((0, 0), true));
    assert!(stopped.as_mut().poll(&mut cx).is_pending());
    let _ = outlet.close(None);
    assert_eq!(stopped.as_mut().poll(&mut cx), Poll::Ready(false));
    let _ = taken
        .recv_timeout(TIMEOUT)
        .expect("the writer was not woken");
    writer.join().unwrap();
}

/// The outlet of an ordered run whose inputs have one output at most; each of
/// its `tasks` tasks took the input of its own number.
fn slotted_outlet(tasks: usize) -> Outlet {
    let outlet = Outlet::new();
    outlet.release_in_order(tasks);
    outlet.hold_until_taken();
    outlet.one_output_each();
    for task in 0..tasks {
        outlet.order_take(task, task as u64);
    }
    outlet
}

fn takes(outlet: &Outlet) -> Vec<i64> {
    let (page, rows) = outlet.take(32).unwrap().expect("a page");
    let column = page.column(0).as_any().downcast_ref::<Int64Array>();
    let column = column.unwrap();
    rows.map(|row| column.value(row)).collect()
}

/// The tasks leave their outputs in any order. The writer takes them in that
/// of the inputs, one after another without a task's help, and wakes the task
/// of the page it took and no other.
#[test]
fn the_writer_takes_the_only_outputs_of_the_inputs_in_their_order() {
    let outlet = slotted_outlet(3);
    let mut offers: Vec<_> = (0..3)
        .map(|task| LaneOffer::new(&outlet, task, filled_page(10 * task as i64, 2), None))
        .collect();
    for task in [2, 1, 0] {
        assert!(!lock(&outlet.state).holds_rows(), "a later output is next");
        assert!(!offers[task].goes_on(), "its page is not taken");
    }
    for task in 0..3 {
        assert_eq!(takes(&outlet), [10 * task as i64, 10 * task as i64 + 1]);
        let woken: Vec<_> = offers.iter().map(LaneOffer::woken).collect();
        assert_eq!(woken, [task == 0, task == 1, task == 2]);
        assert!(offers[task].goes_on());
    }
}

/// The writer waits for the next input's output while a later one is there:
/// that input ends without one, and the writer comes to the later.
#[test]
fn an_input_without_an_output_makes_way_for_the_next() {
    in_time(TIMEOUT, || {
        let outlet = slotted_outlet(2);
        let mut offer = LaneOffer::new(&outlet, 1, filled_page(10, 2), None);
        assert!(!offer.goes_on());
        std::thread::scope(|threads| {
            let writer = threads.spawn(|| takes(&outlet));
            // Whether it waits already or not.
            std::thread::sleep(Duration::from_millis(20));
            assert!(!writer.is_finished(), "the first input is not done");
            outlet.order_next(0);
            assert_eq!(writer.join().unwrap(), [10, 11]);
        });
        assert!(offer.woken() && offer.goes_on());
    });
}

/// A second output of an input whose number has passed has no place in the
/// order: it fails, and is not lost or handed up later.
#[test]
fn a_second_output_of_an_input_fails() {
    let outlet = slotted_outlet(1);
    let mut offer = LaneOffer::new(&outlet, 0, filled_page(0, 2), None);
    assert!(!offer.goes_on());
    assert_eq!(takes(&outlet), [0, 1]);
    assert!(offer.goes_on());
    let mut second = Box::pin(outlet.publish_from(filled_page(2, 2), Some(0), None));
    let mut cx = Context::from_waker(futures::task::noop_waker_ref());
    let Poll::Ready(Err(error)) = second.as_mut().poll(&mut cx) else {
        panic!("the second page was accepted");
    };
    assert!(format!("{error:?}").contains("two pages for one"));
    assert!(!lock(&outlet.state).holds_rows());
}

/// The output of an input that fails after it goes to the writer, then the
/// failure, and not the later input's output that is there already.
#[test]
fn the_failure_after_an_output_goes_before_the_next_output() {
    let outlet = slotted_outlet(2);
    let statement = crate::StatementMemory::default();
    let mut later = LaneOffer::new(&outlet, 1, filled_page(10, 2), None);
    assert!(!later.goes_on());
    outlet.order_fails(0);
    let mut first = LaneOffer::new(&outlet, 0, filled_page(0, 2), None);
    assert!(!first.goes_on());
    assert_eq!(takes(&outlet), [0, 1]);
    assert!(first.woken() && first.goes_on() && !later.woken());
    assert!(
        !lock(&outlet.state).holds_rows(),
        "a page after the failure"
    );
    let failure = ExecError::internal("the first input's");
    let mut fails = Box::pin(outlet.fail_in_order(&statement, (0, 0), failure));
    let mut cx = Context::from_waker(futures::task::noop_waker_ref());
    assert!(fails.as_mut().poll(&mut cx).is_ready(), "its turn has come");
    outlet.finish();
    let error = outlet.take(32).unwrap_err();
    assert!(format!("{error:?}").contains("the first input's"));
}

/// A task that fails after its output without having said so
/// ([`Outlet::order_fails`]) fails the run at once and does not wait for a turn
/// that has passed.
#[test]
fn a_failure_after_the_turn_of_its_input_fails_the_run() {
    let outlet = slotted_outlet(1);
    let statement = crate::StatementMemory::default();
    let mut offer = LaneOffer::new(&outlet, 0, filled_page(0, 2), None);
    assert!(!offer.goes_on());
    assert_eq!(takes(&outlet), [0, 1]);
    let mut cx = Context::from_waker(futures::task::noop_waker_ref());
    let mut turn = Box::pin(outlet.input_turn((0, 0), false));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(true));
    let failure = ExecError::internal("too late");
    let mut fails = Box::pin(outlet.fail_in_order(&statement, (0, 0), failure));
    assert!(fails.as_mut().poll(&mut cx).is_ready());
    outlet.finish();
    assert!(outlet.take(32).is_err());
}

/// A writer that stops releases the outputs it has not taken, the next one and
/// the later ones, and the tasks end.
#[test]
fn a_close_releases_the_outputs_that_wait_for_the_writer() {
    let outlet = slotted_outlet(2);
    let pages = [0, 1].map(|task| filled_page(10 * task, 2));
    let held = [0, 1].map(|task: usize| Arc::downgrade(&pages[task]));
    let mut cx = Context::from_waker(futures::task::noop_waker_ref());
    let mut task = 0;
    let mut offers = pages.map(|page| {
        let mut offer = Box::pin(outlet.publish_from(page, Some(task), None));
        assert!(offer.as_mut().poll(&mut cx).is_pending());
        task += 1;
        offer
    });
    drop(outlet.close(None));
    assert!(held.iter().all(|page| page.strong_count() == 0));
    assert_eq!(ordered_waiters(&lock(&outlet.state)), 0);
    for offer in &mut offers {
        assert!(matches!(offer.as_mut().poll(&mut cx), Poll::Ready(Err(_))));
    }
    assert!(outlet.take(32).unwrap().is_none());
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

// The publication of a sink task with room of its own, and its wakes.
struct LaneOffer<'a> {
    publish: BoxFuture<'a, Result<(), ExecError>>,
    waker: Waker,
    wakes: mpsc::Receiver<()>,
}

impl<'a> LaneOffer<'a> {
    fn new(
        outlet: &'a Outlet,
        task: usize,
        page: impl Into<Delivery> + Send + 'a,
        statement: Option<&'a crate::StatementMemory>,
    ) -> Self {
        let (wake, wakes) = mpsc::channel();
        Self {
            publish: Box::pin(outlet.publish_from(page, Some(task), statement)),
            waker: futures::task::waker(Arc::new(PollWake(wake))),
            wakes,
        }
    }

    // Whether the task goes on now.
    fn goes_on(&mut self) -> bool {
        let mut cx = Context::from_waker(&self.waker);
        match self.publish.as_mut().poll(&mut cx) {
            Poll::Ready(result) => {
                result.unwrap();
                true
            }
            Poll::Pending => false,
        }
    }

    fn woken(&self) -> bool {
        self.wakes.try_iter().count() > 0
    }
}

// Whether `task` goes on at once after `page`.
fn goes_on(outlet: &Outlet, task: usize, page: Page) -> bool {
    LaneOffer::new(outlet, task, page, None).goes_on()
}

// Hands over `task`'s pages of 8 rows, one after another, from `start` until
// it waits. Returns that wait and how many pages the outlet took.
fn fill_lane<'a>(
    outlet: &'a Outlet,
    task: usize,
    start: i64,
    statement: Option<&'a crate::StatementMemory>,
) -> (LaneOffer<'a>, usize) {
    for page in 0.. {
        let next = filled_page(start + 8 * page, 8);
        let mut offer = LaneOffer::new(outlet, task, next, statement);
        if !offer.goes_on() {
            return (offer, page as usize + 1);
        }
    }
    unreachable!()
}

// What each task of a filled outlet has there: rows and bytes.
fn lanes(outlet: &Outlet) -> Vec<(usize, usize)> {
    let state = lock(&outlet.state);
    let lanes = state.lanes.iter();
    lanes.map(|lane| (lane.rows, lane.bytes)).collect()
}

// Each of several sink tasks goes on, with no writer waiting, until it has
// its own chunks in the outlet, whatever the others have there. The writer
// wakes a task as it takes rows of its own, and no other (#refine:#370).
#[test]
fn a_filled_outlet_gives_each_of_several_tasks_room_of_its_own() {
    let outlet = Outlet::new().filled(8);
    outlet.lanes(2);
    let (mut first, pages) = fill_lane(&outlet, 0, 0, None);
    assert_eq!(pages, LANE_CHUNKS);
    let (mut second, pages) = fill_lane(&outlet, 1, 1000, None);
    assert_eq!(pages, LANE_CHUNKS, "the first task took the second's room");
    assert!(!first.goes_on() && !second.goes_on());
    // The first task's pages came first. Part of one makes room.
    let rows = outlet.take_rows(3).unwrap().unwrap();
    assert_eq!(filled_rows(&rows), [0, 1, 2]);
    assert!(first.woken() && !second.woken());
    assert!(first.goes_on());
    let (mut first, pages) = fill_lane(&outlet, 0, 500, None);
    assert_eq!(pages, 1, "past its room");
    // The rest of the first task's first pages wakes nobody else.
    for _ in 0..LANE_CHUNKS - 1 {
        assert_eq!(outlet.take_rows(8).unwrap().unwrap().len(), 2);
    }
    assert!(first.woken() && !second.woken());
    assert_eq!(outlet.take_rows(8).unwrap().unwrap().len(), 2);
    assert!(second.woken() && !first.woken());
    assert!(second.goes_on() && first.goes_on());
    // All its pages taken, a task has nothing here.
    outlet.finish();
    while outlet.take_rows(8).unwrap().is_some() {}
    assert_eq!(lanes(&outlet), [(0, 0), (0, 0)]);
}

// A task waits at the bytes its pages hold: whole blocks, also where a page
// is a small slice of one. Short of a chunk, such pages must not keep the
// writer waiting: it wakes the tasks as it finds too few rows.
#[test]
fn a_task_waits_at_the_bytes_its_pages_hold() {
    let outlet = Arc::new(Outlet::new().filled(8));
    outlet.lanes(2);
    let block = filled_page(0, LANE_BYTES as i64 / 8);
    let slice = |at, rows| Arc::new(block.slice(at, rows));
    let mut waits = LaneOffer::new(&outlet, 0, slice(0, 5), None);
    assert!(!waits.goes_on());
    // The other task's small pages go on.
    assert!(goes_on(&outlet, 1, filled_page(100, 1)));
    // Six rows are there.
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 8);
    waits
        .wakes
        .recv_timeout(TIMEOUT)
        .expect("the writer left its only rows waiting");
    assert!(waits.goes_on());
    let mut last = LaneOffer::new(&outlet, 0, slice(5, 3), None);
    assert!(!last.goes_on(), "the writer has its rows");
    let rows = taken.recv_timeout(TIMEOUT).unwrap().unwrap().unwrap();
    assert_eq!(rows, [0, 1, 2, 3, 4, 100, 5, 6]);
    writer.join().unwrap();
    // The bytes of a page go with its last row.
    let (rows, bytes) = lanes(&outlet)[0];
    assert!(rows == 1 && (LANE_BYTES..2 * LANE_BYTES).contains(&bytes));
    let _ = outlet.take_rows(1).unwrap().unwrap();
    assert_eq!(lanes(&outlet), [(0, 0), (0, 0)]);
    assert!(last.woken() && last.goes_on());
}

// Past half of its quota a statement queues one chunk per task: the others
// only save thread switches. A task that waits goes on by the quota as it is
// when the writer takes its rows.
#[test]
fn a_statement_short_of_memory_queues_one_chunk_per_task() {
    let statement = crate::StatementMemory::new(1000, crate::OomAction::Cancel, 1);
    let outlet = Outlet::new().filled(8);
    outlet.lanes(3);
    statement.stmt_tracker().consume(500);
    let (_first, pages) = fill_lane(&outlet, 0, 0, Some(&statement));
    assert_eq!(pages, LANE_CHUNKS);
    statement.stmt_tracker().consume(1);
    let (mut second, pages) = fill_lane(&outlet, 1, 100, Some(&statement));
    assert_eq!(pages, 1);
    let (mut third, pages) = fill_lane(&outlet, 2, 200, Some(&statement));
    assert_eq!(pages, 1);
    for _ in 0..LANE_CHUNKS + 1 {
        outlet.take_rows(8).unwrap().unwrap();
    }
    assert!(second.woken() && !third.woken());
    assert!(second.goes_on() && !third.goes_on());
    statement.stmt_tracker().consume(-501);
    assert!(third.goes_on());
    // No quota: all of its room.
    let statement = crate::StatementMemory::new(0, crate::OomAction::Cancel, 1);
    statement.stmt_tracker().consume(1 << 40);
    let (_second, pages) = fill_lane(&outlet, 1, 100, Some(&statement));
    assert_eq!(pages, LANE_CHUNKS);
    statement.stmt_tracker().consume(-(1 << 40));
}

// One task, a run that delivers in input order and one whose steps run only
// for the waiting writer hand over pages for the waiting writer alone.
#[test]
fn other_runs_have_no_room_past_the_writer() {
    let one = Outlet::new().filled(8);
    one.lanes(1);
    let ordered = Outlet::new().filled(8);
    ordered.lanes(2);
    ordered.release_in_order(2);
    ordered.order_take(0, 0);
    let on_demand = Outlet::new().filled(8).on_demand();
    on_demand.lanes(2);
    for (outlet, what) in [
        (&one, "one"),
        (&ordered, "ordered"),
        (&on_demand, "on demand"),
    ] {
        assert!(!goes_on(outlet, 0, filled_page(0, 8)), "{what}");
        assert_eq!(lock(&outlet.state).accepted, 0, "{what}");
    }
    // Once the run goes on ahead of the writer its tasks have room.
    on_demand.run_ahead();
    assert!(goes_on(&on_demand, 0, filled_page(0, 8)));
}

// A writer that found nothing and waits is woken by the pages of any task,
// once its rows are there. A task that waits for something else, memory for
// one, holds neither the writer nor the others back.
#[test]
fn a_waiting_writer_is_woken_by_any_tasks_pages() {
    let outlet = Arc::new(Outlet::new().filled(8));
    outlet.lanes(3);
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 8);
    assert!(goes_on(&outlet, 1, filled_page(0, 5)));
    assert!(taken.recv_timeout(Duration::from_millis(50)).is_err());
    assert!(goes_on(&outlet, 2, filled_page(5, 5)));
    let rows = taken
        .recv_timeout(TIMEOUT)
        .expect("the writer was not woken")
        .unwrap()
        .unwrap();
    assert_eq!(rows, (0..8).collect::<Vec<_>>());
    writer.join().unwrap();
}

// Tasks on threads of their own and a writer as fast as they are: it finds
// the outlet empty, and they find it full, at every point of each other's
// steps, with memory to spare and without, and with pages that fill their
// room before they fill a chunk. No wake is lost, and every row arrives once.
#[test]
fn no_wake_is_lost_between_the_writer_and_the_tasks() {
    const TASKS: i64 = 4;
    const PAGES: i64 = 10_000;
    let short = crate::StatementMemory::new(1000, crate::OomAction::Cancel, 1);
    short.stmt_tracker().consume(600);
    let spacious = crate::StatementMemory::new(0, crate::OomAction::Cancel, 1);
    for (statement, large) in [(&spacious, false), (&short, false), (&spacious, true)] {
        let statement = statement.clone();
        in_time(Duration::from_secs(60), move || {
            let outlet = Arc::new(Outlet::new().filled(8));
            outlet.lanes(TASKS as usize);
            let tasks: Vec<_> = (0..TASKS)
                .map(|task| {
                    let (outlet, statement) = (outlet.clone(), statement.clone());
                    std::thread::spawn(move || {
                        for page in 0..PAGES {
                            // Pages of 1 to 9 rows of one value each.
                            let rows = (1 + page % 9) as usize;
                            let mut values = vec![page * TASKS + task; rows];
                            if large {
                                values.reserve_exact(LANE_BYTES / 8);
                            }
                            let column = Arc::new(Int64Array::from(values)) as ArrayRef;
                            let page = RecordBatch::try_from_iter([("b", column)]).unwrap();
                            let publish = outlet.publish_from(
                                Arc::new(page),
                                Some(task as usize),
                                Some(&statement),
                            );
                            futures::executor::block_on(publish).unwrap();
                        }
                    })
                })
                .collect();
            let ended = {
                let outlet = outlet.clone();
                std::thread::spawn(move || {
                    tasks.into_iter().for_each(|task| task.join().unwrap());
                    outlet.finish();
                })
            };
            let mut next = vec![(0, 0); TASKS as usize];
            while let Some(pages) = outlet.take_rows(8).unwrap() {
                for value in filled_rows(&pages) {
                    // Each task's rows arrive in its order.
                    let (page, row) = &mut next[(value % TASKS) as usize];
                    assert_eq!(value / TASKS, *page);
                    *row += 1;
                    if *row == 1 + *page % 9 {
                        (*page, *row) = (*page + 1, 0);
                    }
                }
            }
            ended.join().unwrap();
            assert!(next.iter().all(|next| *next == (PAGES, 0)), "{next:?}");
            assert_eq!(lanes(&outlet), vec![(0, 0); TASKS as usize]);
        });
    }
    short.stmt_tracker().consume(-600);
}

// A failure and a close wake the tasks that wait for room. After a failure
// the accepted rows go first: a writer they are enough for does not see it.
// A close releases the pages.
#[test]
fn a_failure_or_a_close_wakes_the_tasks_with_room_of_their_own() {
    for failed in [true, false] {
        let outlet = Outlet::new().filled(8);
        outlet.lanes(2);
        let page = filled_page(0, 8);
        let alive = Arc::downgrade(&page);
        assert!(goes_on(&outlet, 0, page));
        let (mut waits, pages) = fill_lane(&outlet, 0, 8, None);
        assert_eq!(pages, LANE_CHUNKS - 1);
        if failed {
            let statement = crate::StatementMemory::default();
            outlet.fail_producer(&statement, ExecError::internal("injected lane failure"));
        } else {
            drop(outlet.close(None));
        }
        assert!(waits.woken());
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(matches!(
            waits.publish.as_mut().poll(&mut cx),
            Poll::Ready(Err(_))
        ));
        if failed {
            for at in 0..LANE_CHUNKS as i64 {
                let rows = outlet.take_rows(8).unwrap().unwrap();
                assert_eq!(filled_rows(&rows), (8 * at..8 * at + 8).collect::<Vec<_>>());
            }
            // The error comes at the end of the run.
            outlet.finish();
            let error = outlet.take_rows(8).unwrap_err();
            let error = crate::driver::DriverError::from(error).to_mysql_error();
            assert!(error.message.contains("injected lane"), "{}", error.message);
        }
        assert!(alive.upgrade().is_none(), "a page was not released");
    }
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

// A HashJoin's read that waited for its reader when the run retired makes no
// native Next.
#[test]
fn a_source_read_after_retirement_makes_no_native_next() {
    let mut pull = ordered_pull(2);
    pull.steps.send(Ok(rows_from(0, true))).unwrap();
    pull.end_input();
    let statement = pull.fragment.statement.clone();
    let read = pull.fragment.reader.clone();
    drop(pull.fragment);
    let read = Arc::into_inner(read).unwrap().into_inner().unwrap();
    let reader = read.reader;
    let schema = page_schema(LogicalSchema::new(&input_fields(reader.as_ref()).unwrap()).unwrap());
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = CountNativeNext {
        reader,
        calls: calls.clone(),
    };
    let chunks = ChildChunks::at_open(ChildChunk::Pooled);
    let mut source = Source::new(Box::new(counted), chunks, &Arc::default(), 0);
    source.open_accounted(&statement, 1, &mut None).unwrap();
    let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
    let outlet = Arc::new(Outlet::new());
    let page = source
        .read(&schema, &memory, &statement, &outlet, None)
        .unwrap();
    assert_eq!(page.map(|page| page.0.num_rows()), Some(32));
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    outlet.interrupt(ExecError::internal("retired"));
    assert!(source
        .read(&schema, &memory, &statement, &outlet, None)
        .is_err());
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    source.reader.close().unwrap();
}

#[test]
fn a_storage_error_before_the_first_page_is_not_the_end() {
    let mut pull = ordered_pull(2);
    pull.steps.send(Err(storage_failure())).unwrap();
    pull.open();
    let error = pull.writer_error();
    assert_eq!(error.code, 1205);
    assert_eq!(error.message, "injected storage lock wait timeout");
    pull.fragment.close().unwrap();
}

// A Next of a run's writer that fails the statement check after it wrote its
// chunk delivers no row, and no later Next delivers one.
#[test]
fn a_next_failing_after_its_write_delivers_no_row() {
    in_time(Duration::from_secs(30), || {
        let statement = crate::StatementMemory::default();
        let options = host_run::RunOptions {
            on_demand: false,
            step_events: true,
            fill: 0,
        };
        let mut round = host_run::StatementRound::open(&statement, options);
        let outlet = round.outlet().clone();
        let published = outlet.clone();
        round.spawn(async move {
            for start in [1, 33, 65] {
                // The writer stops taking after the second.
                let _ = published.publish(filled_page(start, 32)).await;
            }
            Ok(())
        });
        let schema = filled_page(0, 1).schema();
        let types = [FieldType::new(FieldTypeCode::LongLong)];
        let mut next = || {
            let mut req = Chunk::new(&types, 32, 32);
            let output = PageOutput::passed(&schema, &[false]);
            let result = round.write_next(output, &types, &mut req, &Boundary::default());
            let code = result.err().map(|error| {
                crate::driver::DriverError::from(error)
                    .to_mysql_error()
                    .code
            });
            (code, req.num_rows())
        };
        assert_eq!(next(), (None, 32));
        let fired = Arc::new(AtomicUsize::new(0));
        let hook = {
            let (statement, fired) = (statement.clone(), fired.clone());
            Box::new(move || {
                fired.fetch_add(1, Ordering::SeqCst);
                statement
                    .sql_killer()
                    .send_kill_signal(tidb_sqlkiller::KillSignal::QueryMemoryExceeded);
            })
        };
        super::after_write::HOOK.set(Some(hook));
        assert_eq!(next(), (Some(8175), 0));
        assert_eq!(fired.load(Ordering::SeqCst), 1, "the Next wrote no chunk");
        for _ in 0..2 {
            assert_eq!(next(), (Some(8175), 0));
        }
        round.stop(None);
        let state = lock(&outlet.state);
        assert!(state.closed && state.page.is_none() && state.queue.is_empty());
    });
}

// Runs one producer that hands `pages` over as sink task 0 of 2, to Nexts that
// ask for `asks` rows: each as it is, or `written` by the task in chunks of 8.
// Returns what each Next gave, or the error it failed with.
fn handed_rows(
    statement: &crate::StatementMemory,
    pages: Vec<(Page, bool)>,
    asks: &[isize],
) -> Vec<Result<Vec<i64>, u16>> {
    let options = host_run::RunOptions {
        on_demand: false,
        step_events: true,
        fill: 8,
    };
    let mut round = host_run::StatementRound::open(statement, options);
    let outlet = round.outlet().clone();
    outlet.lanes(2);
    let schema = filled_page(0, 1).schema();
    let types = [FieldType::new(FieldTypeCode::LongLong)];
    let boundary = Arc::new(Boundary::default());
    let writer = LaneWriter::new((&schema, &[false]), &types, 8, &boundary, statement);
    let _ = outlet.lane_writer.set(Arc::new(writer));
    let (published, charged) = (outlet.clone(), statement.clone());
    round.spawn(async move {
        // A page that fails to be written fails the statement in its Next.
        let writer = published.lane_writer.get().unwrap();
        for (page, written) in pages {
            let handed = match written {
                true => {
                    let page = (page, HostPage::default());
                    host_run::publish_written(&published, writer, page, 0, &charged).await
                }
                false => published.publish_from(page, Some(0), Some(&charged)).await,
            };
            if handed.is_err() {
                break;
            }
        }
        Ok(())
    });
    let nexts = asks.iter().map(|rows| {
        let mut req = Chunk::new(&types, 8, 8);
        req.set_required_rows(*rows, 8);
        let output = PageOutput::passed(&schema, &[false]);
        match round.write_next(output, &types, &mut req, &boundary) {
            Ok(()) => Ok((0..req.num_rows())
                .map(|row| req.get_row(row).get_int64(0))
                .collect()),
            Err(error) => {
                assert_eq!(req.num_rows(), 0, "a failed Next delivers no row");
                Err(crate::driver::DriverError::from(error)
                    .to_mysql_error()
                    .code)
            }
        }
    });
    let nexts = nexts.collect();
    round.stop(None);
    nexts
}

// [`handed_rows`] of one page, written.
fn written_rows(
    statement: &crate::StatementMemory,
    page: Page,
    asks: &[isize],
) -> Vec<Result<Vec<i64>, u16>> {
    handed_rows(statement, vec![(page, true)], asks)
}

// The tasks of a run start to write between two pages, and hand over a page
// again where the statement has no memory to spare. Each row still reaches the
// parent once and in order, however many it asks for.
#[test]
fn pages_and_written_chunks_of_one_run_reach_the_parent_in_order() {
    in_time(Duration::from_secs(30), || {
        let statement = crate::StatementMemory::default();
        let before = statement.bytes_consumed();
        for ask in 1..=8 {
            let page = |first, rows, written| (filled_page(first, rows), written);
            let pages = vec![
                page(0, 20, false),
                page(20, 20, true),
                page(40, 3, false),
                page(43, 5, true),
                page(48, 12, false),
            ];
            let nexts = handed_rows(&statement, pages, &[ask; 61]);
            let nexts: Vec<_> = nexts.into_iter().map(Result::unwrap).collect();
            let ended = nexts.iter().position(Vec::is_empty).expect("an end");
            assert!(nexts[ended..].iter().all(Vec::is_empty), "{ask}: {nexts:?}");
            assert!(nexts.iter().all(|rows| rows.len() <= ask as usize));
            assert_eq!(nexts.concat(), (0..60).collect::<Vec<_>>(), "{ask}");
            assert_eq!(statement.bytes_consumed(), before, "{ask}");
        }
    });
}

// The rows a task wrote reach the parent once and in order: whole chunks, and
// parts of one where the parent asks for less. What they held goes back to the
// statement.
#[test]
fn the_rows_a_task_wrote_reach_the_parent_in_order() {
    in_time(Duration::from_secs(30), || {
        let statement = crate::StatementMemory::default();
        let before = statement.bytes_consumed();
        let rows = |rows: Range<i64>| Ok(rows.collect::<Vec<_>>());
        let taken = written_rows(&statement, filled_page(0, 20), &[8; 4]);
        assert_eq!(taken, [rows(0..8), rows(8..16), rows(16..20), rows(0..0)]);
        // The next whole chunk does not fit behind the rest of the first.
        let taken = written_rows(&statement, filled_page(0, 20), &[3, 8, 8, 2, 8, 8]);
        let parts = [0..3, 3..8, 8..16, 16..18, 18..20, 0..0];
        assert_eq!(taken, parts.map(rows));
        assert_eq!(statement.bytes_consumed(), before);
    });
}

// A row that cannot be written fails the Next that takes it, and none before.
#[test]
fn a_row_a_task_cannot_write_fails_only_the_next_that_takes_it() {
    in_time(Duration::from_secs(30), || {
        let statement = crate::StatementMemory::default();
        // Row 17 of a column declared NOT NULL.
        let values = (0..20).map(|value| (value != 17).then_some(value));
        let values = Arc::new(Int64Array::from_iter(values)) as ArrayRef;
        let page = RecordBatch::try_from_iter_with_nullable([("b", values, true)]).unwrap();
        let taken = written_rows(&statement, Arc::new(page), &[8, 8, 8]);
        assert_eq!(taken[..2], [Ok((0..8).collect()), Ok((8..16).collect())]);
        assert!(taken[2].is_err(), "{taken:?}");
    });
}

// The column that the pages have, that of `filled_page`, is declared NOT NULL.
fn keeping_schema() -> SchemaRef {
    let column = |name, nullable| Field::new(name, DataType::Int64, nullable);
    Arc::new(ArrowSchema::new(vec![
        column("kept", true),
        column("b", false),
    ]))
}

// A writer for pages of one column behind one that the input of a join keeps, and
// the kept column of the rows `rows`: ten times their number.
fn keeping_writer(statement: &crate::StatementMemory) -> Arc<LaneWriter> {
    let schema = keeping_schema();
    let types = vec![FieldType::new(FieldTypeCode::LongLong); 2];
    let kept = lane_writer::KeptOutput {
        sources: vec![vec![(0, 0)]],
        read: vec![1],
    };
    let boundary = Arc::default();
    let writer = LaneWriter::new((&schema, &[false; 2]), &types, 8, &boundary, statement);
    Arc::new(writer.keeping(&kept))
}

fn kept_rows(statement: &crate::StatementMemory, rows: Range<i64>) -> HostPage {
    let types = vec![FieldType::new(FieldTypeCode::LongLong)];
    let mut chunk = Chunk::new_chunk_with_capacity(&types, 8);
    rows.for_each(|row| chunk.append_int64(0, row * 10));
    let columns = ChunkColumns::new(types, statement, statement.operator_tracker(7));
    HostPage::new(vec![columns.page(chunk).unwrap()])
}

// What the inputs of a join keep comes only with the rows that its page names. A
// page without them, or with those of other rows, fails: it is not read as if it
// had every column.
#[test]
fn a_page_without_the_rows_of_its_kept_columns_fails() {
    let statement = crate::StatementMemory::default();
    let before = statement.bytes_consumed();
    {
        let writer = keeping_writer(&statement);
        let page = filled_page(0, 5);
        let handed = |host: &HostPage| {
            let Delivery::Written(written) = writer.write(&page, 0..5, host) else {
                panic!("a page without its kept columns");
            };
            let types = [const { FieldTypeCode::LongLong }; 2].map(FieldType::new);
            let mut req = Chunk::new(&types, 8, 8);
            written.hand_up(0..5, &mut req).map(|()| {
                let row = |row| [0, 1].map(|column| req.get_row(row).get_int64(column));
                (0..req.num_rows()).map(row).collect::<Vec<_>>()
            })
        };
        let whole = kept_rows(&statement, 0..5);
        let rows: Vec<_> = (0..5).map(|row| [row * 10, row]).collect();
        assert_eq!(handed(&whole).unwrap(), rows);
        assert!(handed(&HostPage::default()).is_err());
        assert!(handed(&kept_rows(&statement, 0..4)).is_err());
        // The chunk of a failed write is used again.
        assert_eq!(handed(&whole).unwrap(), rows);
    }
    assert_eq!(statement.bytes_consumed(), before);
}

// The filter of a join's side leaves few rows of a chunk: they are copied, and the
// chunk goes back. With half of its rows or more it stays.
#[test]
fn few_rows_of_a_kept_chunk_are_copied_out_of_it() {
    use crate::driver::physical_builder::tiforth_host_rows::append_column;
    use arrow_array::{cast::AsArray, types::Int64Type};
    use tiforth_operator::batch_rows::materialized;
    use tiforth_types::Batch;
    const CHUNK: i64 = 64;
    let statement = crate::StatementMemory::default();
    let empty = statement.bytes_consumed();
    let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
    let side = members::KeptSide::new(Arc::new([1]), CHUNK as usize, memory);
    let shapes = [
        (1, false),
        (2, false),
        (3, true),
        (CHUNK, true),
        (CHUNK + 1, true),
    ];
    // A Selection hands on the page that it read, or one that it gathered.
    for ((every, copied), gathered) in shapes
        .into_iter()
        .flat_map(|shape| [(shape, false), (shape, true)])
    {
        let host = kept_rows(&statement, 0..CHUNK);
        let whole = statement.bytes_consumed();
        let columns = [0, 100].map(|more| Int64Array::from_iter_values(more..more + CHUNK));
        let columns = columns.map(|column| Arc::new(column) as ArrayRef);
        let page = RecordBatch::try_from_iter(["a", "b"].into_iter().zip(columns)).unwrap();
        let left: Vec<u32> = (1..=CHUNK / every)
            .map(|at| (at * every - 1) as u32)
            .collect();
        let page = Batch::all(Arc::new(page)).with_host(host).unwrap();
        let few = page
            .with_rows(RecordBatchRows::Gather(left.clone().into()))
            .unwrap();
        drop(page);
        let few = match gathered {
            true => materialized(few, &tidb_tiforth_statement::bind_page(&statement).unwrap()),
            false => Ok(few),
        };
        let read = side.page(few.unwrap()).unwrap();
        assert_eq!(read.len(), left.len());
        assert_eq!(read.page().num_columns(), 1);
        assert_eq!(read.is_dense(), copied || gathered || every == 1, "{every}");
        if !gathered {
            assert_eq!(statement.bytes_consumed() < whole, copied, "{every}");
        } else if every > 1 {
            let own: Vec<_> = read
                .host()
                .sources()
                .iter()
                .map(|rows| rows.is_whole())
                .collect();
            // A page without rows names none.
            assert_eq!(own, vec![copied; left.len().min(1)], "{every}");
        }
        // The rows of the host's column are still those of the page.
        let kept = materialized(
            read,
            &tidb_tiforth_statement::bind_page(&statement).unwrap(),
        );
        let kept = kept.unwrap();
        let page = kept.page().whole().unwrap();
        let values = page.column(0).as_primitive::<Int64Type>().values().to_vec();
        let wanted: Vec<_> = left.iter().map(|&at| 100 + i64::from(at)).collect();
        assert_eq!(values, wanted, "{every}");
        let mut output =
            Chunk::new_chunk_with_capacity(&[FieldType::new(FieldTypeCode::LongLong)], 8);
        if let [rows] = kept.host().sources() {
            append_column(rows, 0, &mut output, 0);
        }
        let cells = (0..output.num_rows()).map(|row| output.get_row(row).get_int64(0));
        let wanted: Vec<_> = left.iter().map(|&at| 10 * i64::from(at)).collect();
        assert_eq!(cells.collect::<Vec<_>>(), wanted, "{every}");
    }
    drop(side);
    assert_eq!(statement.bytes_consumed(), empty);
}

// A statement without memory to spare gets the spare chunks back. A page of a
// join that keeps columns then goes to the writer with its rows of the inputs, and
// takes no chunk of its own; one of few rows is written all the same.
#[test]
fn short_of_memory_a_join_that_keeps_columns_hands_over_its_page() {
    let statement = crate::StatementMemory::new(1 << 20, crate::OomAction::Log, 1);
    let writer = keeping_writer(&statement);
    let types = [const { FieldTypeCode::LongLong }; 2].map(FieldType::new);
    for (count, handed_over) in [(5, true), (4, true), (3, false)] {
        let rows = count as usize;
        let empty = statement.bytes_consumed();
        let (page, host) = (filled_page(0, count), kept_rows(&statement, 0..count));
        let before = statement.bytes_consumed();
        assert!(before > empty);
        drop([(); 3].map(|()| writer.write(&page, 0..rows, &host)));
        assert!(statement.bytes_consumed() > before, "spare");
        statement.stmt_tracker().consume(1 << 19);
        let outlet = Outlet::new();
        let published = (page, host);
        let published = host_run::publish_written(&outlet, &writer, published, 0, &statement);
        futures::executor::block_on(published).unwrap();
        statement.stmt_tracker().consume(-(1 << 19));
        let page = lock(&outlet.state).page.take().unwrap();
        // Behind rows that the parent has, a part at a time.
        let mut req = Chunk::new(&types, 8, 8);
        (0..2).for_each(|column| req.append_int64(column, 7));
        for part in [0..2, 2..rows] {
            match &page {
                Delivery::Kept(kept) if handed_over => kept.hand_up(part, &mut req),
                Delivery::Written(written) if !handed_over => written.hand_up(part, &mut req),
                _ => panic!("{rows} rows"),
            }
            .unwrap();
        }
        // The page holds the inputs' rows until it is gone.
        assert_eq!(statement.bytes_consumed() == before, handed_over);
        let row = |row| [0, 1].map(|column| req.get_row(row).get_int64(column));
        let handed: Vec<_> = (1..req.num_rows()).map(row).collect();
        let wanted: Vec<_> = (0..count).map(|row| [row * 10, row]).collect();
        assert_eq!((row(0), handed), ([7, 7], wanted));
        drop(page);
        writer.release_spare();
        assert_eq!(statement.bytes_consumed(), empty);
    }
}

// A run whose one producer hands over `pages` of a join that keeps a column, each
// from its first row number on and while memory is short or not, as sink task 0 of 2.
fn keeping_round(
    statement: &crate::StatementMemory,
    pages: Vec<(Page, i64, bool)>,
) -> host_run::StatementRound {
    let options = host_run::RunOptions {
        on_demand: false,
        step_events: true,
        fill: 8,
    };
    let round = host_run::StatementRound::open(statement, options);
    let outlet = round.outlet().clone();
    outlet.lanes(2);
    let _ = outlet.lane_writer.set(keeping_writer(statement));
    let charged = statement.clone();
    let pages: Vec<_> = (pages.into_iter())
        .map(|(page, first, short)| {
            let rows = first..first + page.num_rows() as i64;
            ((page, kept_rows(statement, rows)), short)
        })
        .collect();
    round.spawn(async move {
        let writer = outlet.lane_writer.get().unwrap();
        for (page, short) in pages {
            let short = i64::from(short) << 19;
            charged.stmt_tracker().consume(short);
            let handed = host_run::publish_written(&outlet, writer, page, 0, &charged).await;
            charged.stmt_tracker().consume(-short);
            if handed.is_err() {
                break;
            }
        }
        Ok(())
    });
    round
}

// The rows that a Next of it gives for `ask`, or the code of its error.
fn keeping_next(round: &mut host_run::StatementRound, ask: isize) -> Result<Vec<[i64; 2]>, u16> {
    let types = [const { FieldTypeCode::LongLong }; 2].map(FieldType::new);
    let schema = keeping_schema();
    let mut req = Chunk::new(&types, 8, 8);
    req.set_required_rows(ask, 8);
    let output = PageOutput::passed(&schema, &[false; 2]);
    match round.write_next(output, &types, &mut req, &Boundary::default()) {
        Ok(()) => Ok((0..req.num_rows())
            .map(|row| [0, 1].map(|column| req.get_row(row).get_int64(column)))
            .collect()),
        Err(error) => {
            assert_eq!(req.num_rows(), 0, "a failed Next delivers no row");
            Err(crate::driver::DriverError::from(error)
                .to_mysql_error()
                .code)
        }
    }
}

fn keeping_statement() -> crate::StatementMemory {
    crate::StatementMemory::new(1 << 20, crate::OomAction::Log, 1)
}

// Memory runs short and is there again between the pages of a join that keeps a
// column. Its rows still reach the parent once and in order.
#[test]
fn rows_of_a_join_that_keeps_columns_stay_in_order_as_memory_runs_short() {
    in_time(Duration::from_secs(30), || {
        for ask in 1..=8 {
            let statement = keeping_statement();
            let before = statement.bytes_consumed();
            let page = |first, rows, short| (filled_page(first, rows), first, short);
            let pages = vec![
                page(0, 20, true),
                page(20, 20, false),
                page(40, 3, true),
                page(43, 5, true),
                page(48, 9, false),
                page(57, 3, true),
            ];
            lane_writer::HANDED_UP.set([0; 2]);
            let mut round = keeping_round(&statement, pages);
            let mut rows = vec![];
            loop {
                let next = keeping_next(&mut round, ask).unwrap();
                assert!(next.len() <= ask as usize);
                if next.is_empty() {
                    break;
                }
                rows.extend(next);
            }
            let wanted: Vec<_> = (0..60).map(|row| [row * 10, row]).collect();
            assert_eq!(rows, wanted, "{ask}");
            let [written, pages] = lane_writer::HANDED_UP.get();
            assert!(written > 0 && pages > 0, "{ask}: {written}, {pages}");
            round.stop(None);
            drop(round);
            assert_eq!(statement.bytes_consumed(), before, "{ask}");
        }
    });
}

// A row that cannot be written fails the Next that takes it, and none before,
// whoever writes it.
#[test]
fn a_bad_row_of_a_join_that_keeps_columns_fails_the_same_next_either_way() {
    in_time(Duration::from_secs(30), || {
        for short in [false, true] {
            let statement = keeping_statement();
            let before = statement.bytes_consumed();
            // Row 25 of a column declared NOT NULL.
            let values = (8..28).map(|value| (value != 25).then_some(value));
            let values = Arc::new(Int64Array::from_iter(values)) as ArrayRef;
            let bad = RecordBatch::try_from_iter_with_nullable([("b", values, true)]).unwrap();
            let pages = vec![(filled_page(0, 8), 0, !short), (Arc::new(bad), 8, short)];
            let mut round = keeping_round(&statement, pages);
            for first in [0, 8, 16] {
                let wanted: Vec<_> = (first..first + 8).map(|row| [row * 10, row]).collect();
                assert_eq!(keeping_next(&mut round, 8), Ok(wanted), "{short}");
            }
            assert!(keeping_next(&mut round, 8).is_err(), "{short}");
            round.stop(None);
            drop(round);
            assert_eq!(statement.bytes_consumed(), before, "{short}");
        }
    });
}

// A run that ends while pages wait gives back what they hold of the inputs: its
// parent has enough rows in the middle of one, it fails, or it is killed.
#[test]
fn an_ended_run_gives_back_the_input_rows_that_its_pages_hold() {
    in_time(Duration::from_secs(30), || {
        for end in ["closed", "failed", "killed"] {
            for short in [false, true] {
                let statement = keeping_statement();
                let before = statement.bytes_consumed();
                let page = |first| (filled_page(first, 8), first, short);
                let mut round = keeping_round(&statement, [0, 8, 16].map(page).into());
                assert_eq!(keeping_next(&mut round, 5).unwrap().len(), 5);
                assert!(statement.bytes_consumed() > before);
                match end {
                    "closed" => round.stop(None),
                    "failed" => round.stop(Some(ExecError::internal("failed"))),
                    _ => {
                        let signal = tidb_sqlkiller::KillSignal::QueryMemoryExceeded;
                        statement.sql_killer().send_kill_signal(signal);
                        assert_eq!(keeping_next(&mut round, 5), Err(8175));
                    }
                }
                drop(round);
                assert_eq!(statement.bytes_consumed(), before, "{end}, {short}");
            }
        }
    });
}

// Pages of few rows share a chunk, which the parent gets by its columns: one for
// each Next. However many rows it asks for, it gets each once and in order.
#[test]
fn the_rows_of_several_pages_share_a_chunk() {
    in_time(Duration::from_secs(30), || {
        for ask in 1..=8 {
            let statement = keeping_statement();
            let before = statement.bytes_consumed();
            let page = |at: i64| (filled_page(3 * at, 3), 3 * at, false);
            lane_writer::HANDED_UP.set([0; 2]);
            let mut round = keeping_round(&statement, (0..10).map(page).collect());
            let mut nexts = vec![];
            loop {
                let next = keeping_next(&mut round, ask).unwrap();
                if next.is_empty() {
                    break;
                }
                nexts.push(next);
            }
            if ask == 8 {
                let rows: Vec<_> = nexts.iter().map(Vec::len).collect();
                assert_eq!(rows, [8, 8, 8, 6]);
                assert_eq!(lane_writer::HANDED_UP.get(), [4, 0]);
            }
            let wanted: Vec<_> = (0..30).map(|row| [row * 10, row]).collect();
            assert_eq!(nexts.concat(), wanted, "{ask}");
            round.stop(None);
            drop(round);
            assert_eq!(statement.bytes_consumed(), before, "{ask}");
        }
    });
}

// The rows of the pages before one that fails come first, also where they wait in a
// chunk that is not full; then the error. A parent that has enough with them, as a
// LIMIT, sees none.
#[test]
fn the_rows_before_a_page_that_fails_come_before_its_error() {
    in_time(Duration::from_secs(30), || {
        let values = [Some(6), None, Some(8)].into_iter();
        let values = Arc::new(Int64Array::from_iter(values)) as ArrayRef;
        // Its column is declared NOT NULL.
        let bad = RecordBatch::try_from_iter_with_nullable([("b", values, true)]).unwrap();
        let bad = Arc::new(bad);
        let rows = |rows: Range<i64>| Ok(rows.map(|row| [row * 10, row]).collect::<Vec<_>>());
        for (ask, first) in [(8, 6), (6, 6), (5, 5)] {
            let statement = keeping_statement();
            let before = statement.bytes_consumed();
            let pages = vec![
                (filled_page(0, 3), 0, false),
                (filled_page(3, 3), 3, false),
                (bad.clone(), 6, false),
            ];
            let mut round = keeping_round(&statement, pages);
            assert_eq!(keeping_next(&mut round, ask), rows(0..first), "{ask}");
            if first < 6 {
                assert_eq!(keeping_next(&mut round, ask), rows(first..6), "{ask}");
            }
            if ask != 6 {
                assert!(keeping_next(&mut round, ask).is_err(), "{ask}");
            }
            round.stop(None);
            drop(round);
            assert_eq!(statement.bytes_consumed(), before, "{ask}");
        }
    });
}

// Hands over a page of `rows` rows from `first` on, as `task` writes it. Returns
// whether the task goes on.
fn write_page_of(
    (outlet, writer): (&Outlet, &Arc<LaneWriter>),
    task: usize,
    (first, rows): (i64, i64),
    statement: &crate::StatementMemory,
) -> bool {
    let page = filled_page(first, rows);
    let host = kept_rows(statement, first..first + rows);
    let published = host_run::publish_written(outlet, writer, (page, host), task, statement);
    let published = std::pin::pin!(published);
    let mut cx = Context::from_waker(Waker::noop());
    match published.poll(&mut cx) {
        Poll::Ready(result) => result.map(|()| true).unwrap(),
        Poll::Pending => false,
    }
}

// The task and the rows of each chunk in the queue.
fn queued_chunks(outlet: &Outlet) -> Vec<(usize, usize)> {
    let state = lock(&outlet.state);
    let chunk = |queued: &QueuedPage| (queued.task.unwrap(), queued.page.num_rows());
    state.queue.iter().map(chunk).collect()
}

// Each task has one chunk that is not full, and the statement pays for what it
// holds. One that the writer has begun is no longer written to, and a full one not
// either.
#[test]
fn each_task_has_one_chunk_that_is_not_full() {
    let statement = keeping_statement();
    let empty = statement.bytes_consumed();
    {
        let outlet = Outlet::new().filled(8);
        outlet.lanes(2);
        let writer = keeping_writer(&statement);
        let run = (&outlet, &writer);
        let held = |outlet: &Outlet| {
            let state = lock(&outlet.state);
            let lanes = [0, 1].map(|task| state.lanes[task].bytes);
            let queue = state.queue.iter().map(|queued| queued.page.bytes());
            assert_eq!(lanes.iter().sum::<usize>(), queue.sum::<usize>());
            i64::try_from(lanes.iter().sum::<usize>()).unwrap()
        };
        for at in 0..5 {
            assert!(write_page_of(run, 0, (3 * at, 3), &statement));
            assert!(write_page_of(run, 1, (100 + 2 * at, 2), &statement));
            let chunks = queued_chunks(&outlet);
            for task in 0..2 {
                let open = (chunks.iter()).filter(|(of, rows)| *of == task && *rows < 8);
                assert!(open.count() <= 1, "{chunks:?}");
            }
            assert_eq!(statement.bytes_consumed(), empty + held(&outlet));
        }
        let mut chunks = queued_chunks(&outlet);
        chunks.sort_unstable();
        assert_eq!(chunks, [(0, 7), (0, 8), (1, 2), (1, 8)]);
        // The writer takes part of every chunk in turn; a task then begins another.
        loop {
            let front = queued_chunks(&outlet)[0];
            drop(outlet.take_deliveries(1).unwrap());
            if front.1 < 8 {
                let before = queued_chunks(&outlet).len();
                assert!(write_page_of(run, front.0, (50, 1), &statement));
                assert_eq!(queued_chunks(&outlet).len(), before + 1);
                break;
            }
            drop(outlet.take_deliveries(front.1 - 1).unwrap());
        }
        drop(outlet.close(None));
        writer.release_spare();
    }
    assert_eq!(statement.bytes_consumed(), empty);
}

// Without memory to spare the rows that a task writes still go behind those that
// wait, at once: it holds none back.
#[test]
fn short_of_memory_few_rows_go_behind_those_that_wait() {
    let statement = keeping_statement();
    let empty = statement.bytes_consumed();
    statement.stmt_tracker().consume(1 << 19);
    {
        let outlet = Outlet::new().filled(8);
        outlet.lanes(2);
        let writer = keeping_writer(&statement);
        let run = (&outlet, &writer);
        assert!(write_page_of(run, 0, (0, 3), &statement));
        assert!(write_page_of(run, 0, (3, 3), &statement));
        assert_eq!(queued_chunks(&outlet), [(0, 6)]);
        // One chunk of rows is the room that is left.
        assert!(!write_page_of(run, 0, (6, 3), &statement));
        drop(outlet.close(None));
        writer.release_spare();
    }
    statement.stmt_tracker().consume(-(1 << 19));
    assert_eq!(statement.bytes_consumed(), empty);
}

// The run fails or ends while a task writes to a chunk that the writer had
// accepted: its rows still come before the error. A closed run drops them, and the
// statement gets back what they held.
#[test]
fn a_chunk_its_task_writes_to_is_still_the_writers() {
    for end in ["failed", "ended", "closed"] {
        let statement = keeping_statement();
        let empty = statement.bytes_consumed();
        let outlet = Outlet::new().filled(8);
        outlet.lanes(2);
        let writer = keeping_writer(&statement);
        assert!(write_page_of((&outlet, &writer), 0, (0, 3), &statement));
        let chunk = outlet.reopen(0).expect("a chunk with room");
        assert!(outlet.reopen(0).is_none());
        assert!(lock(&outlet.state).holds_rows());
        match end {
            "failed" => outlet.fail_producer(&statement, ExecError::internal("failed")),
            "ended" => {}
            _ => drop(outlet.close(None)),
        }
        outlet.give_back(chunk, 3, 0);
        outlet.finish();
        if end != "closed" {
            let (taken, _) = outlet.take_deliveries(8).unwrap().expect("rows");
            assert_eq!(taken.iter().map(|(_, rows)| rows.len()).sum::<usize>(), 3);
        }
        assert_eq!(outlet.take_deliveries(8).is_err(), end == "failed", "{end}");
        assert!(!lock(&outlet.state).holds_rows());
        writer.release_spare();
        assert_eq!(statement.bytes_consumed(), empty, "{end}");
    }
}

// Behind a chunk of a run that delivers in input order there may be rows of later
// inputs: each page then has its own.
#[test]
fn a_run_in_input_order_writes_each_page_to_its_own_chunk() {
    let statement = keeping_statement();
    let outlet = Outlet::new().filled(8);
    outlet.lanes(2);
    outlet.release_in_order(2);
    let writer = keeping_writer(&statement);
    lock(&outlet.state).wanted = 8;
    for (task, first) in [(0, 0), (1, 2), (0, 4)] {
        outlet.order_take(task, first as u64 / 2);
        assert!(write_page_of(
            (&outlet, &writer),
            task,
            (first, 2),
            &statement
        ));
        outlet.order_next(task);
    }
    assert_eq!(queued_chunks(&outlet), [(0, 2), (1, 2), (0, 2)]);
}

// The tasks write once two chunks in a row cost the writer too much while the
// next rows waited.
#[test]
fn the_tasks_write_once_the_writer_falls_behind() {
    let took = |micros| Some(Duration::from_micros(micros));
    let (dear, cheap, none_waited) = (took(20), took(19), None);
    let on = |chunks: &[Option<Duration>]| {
        let writer = LaneWriter::new(
            (&filled_page(0, 1).schema(), &[false]),
            &[FieldType::new(FieldTypeCode::LongLong)],
            8,
            &Arc::default(),
            &crate::StatementMemory::default(),
        );
        let writer = writer.once_it_pays();
        for took in chunks {
            writer.wrote(*took);
        }
        writer.is_on()
    };
    assert!(on(&[dear, dear]));
    assert!(on(&[cheap, dear, dear, cheap]));
    assert!(!on(&[dear]));
    assert!(!on(&[dear, cheap, dear]));
    assert!(!on(&[dear, none_waited, dear]));
}

// Chunks its task wrote may hold more than the room of pages: two of them,
// also if they have few rows. Not in a statement without memory to spare,
// which queues one.
#[test]
fn a_task_has_room_for_two_chunks_it_wrote() {
    let lane = |rows, bytes, written| OutletLane {
        rows,
        bytes,
        written,
        ..OutletLane::default()
    };
    assert!(lane(8, LANE_BYTES, 1).has_room(8, LANE_CHUNKS));
    assert!(!lane(16, LANE_BYTES, 2).has_room(8, LANE_CHUNKS));
    assert!(!lane(2, LANE_BYTES, 2).has_room(8, LANE_CHUNKS));
    assert!(lane(16, LANE_BYTES - 1, 2).has_room(8, LANE_CHUNKS));
    assert!(!lane(8, LANE_BYTES, 1).has_room(8, 1));
    assert!(!lane(8, LANE_BYTES, 0).has_room(8, LANE_CHUNKS));
}

// The same in an outlet: also of chunks that are half full, each of which holds as
// much as the room of all pages, two wait for the writer. It lets the task go on as
// it takes one.
#[test]
fn a_task_queues_two_chunks_it_wrote_however_few_rows_they_have() {
    const FILL: usize = 2 * LANE_BYTES / 8;
    let types = [FieldType::new(FieldTypeCode::LongLong)];
    let statement = crate::StatementMemory::default();
    let schema = filled_page(0, 1).schema();
    let boundary = Arc::default();
    let writer = LaneWriter::new((&schema, &[false]), &types, FILL, &boundary, &statement);
    let writer = Arc::new(writer);
    for rows in [FILL / 2, FILL] {
        let outlet = Outlet::new().filled(FILL);
        outlet.lanes(2);
        let page = filled_page(0, rows as i64);
        let offer = || {
            let chunk = writer.write(&page, 0..rows, &HostPage::default());
            assert!(chunk.is_written());
            LaneOffer::new(&outlet, 0, chunk, None)
        };
        assert!(offer().goes_on());
        let mut waits = offer();
        assert!(!waits.goes_on(), "chunks of {rows} rows");
        let (taken, _) = outlet.take_deliveries(rows).unwrap().unwrap();
        assert_eq!(taken.len(), 1);
        assert!(waits.woken() && waits.goes_on());
        assert!(!offer().goes_on());
    }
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
        short.steps.send(Ok(rows_from(900, true))).unwrap();
        short.end_input();
        short.open();
        assert_eq!(short.chunks(32), pages_from([901]));
        assert!(short.outlet.get().is_some(), "it ran on the pool");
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

/// The Selection `a < b` over the pages `fragment`'s reader returns, for two
/// tasks, and the schema of those pages.
fn selection_over_reader(
    fragment: &SqlFragment,
    memory: &HostMemory,
) -> (SharedPipeOp<TiForthTypes>, SchemaRef) {
    let source = lock_read(&fragment.reader);
    let fields = input_fields(source.child()).unwrap();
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
    let fragment = ordered_pull(2).fragment;
    let statement = fragment.statement.clone();
    let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
    // The Selection's own error for an input without its column.
    let (selection, _) = selection_over_reader(&fragment, &memory);
    let invalid = Arc::new(RecordBatch::new_empty(Arc::new(ArrowSchema::empty())));
    let error = selection
        .pipe(
            &host_run::context::<TiForthTypes>(),
            0,
            Some(tiforth_operator::Batch::all(invalid)),
        )
        .err()
        .expect("the Selection must reject a missing input column");
    let expected = crate::driver::DriverError::from(run_error(&statement, error)).to_mysql_error();
    // Either task may fail first; its peer is cancelled inside BP.
    for _ in 0..20 {
        let (selection, _) = selection_over_reader(&fragment, &memory);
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
            result.map(drop).map_err(|error| run_error(&scope, error))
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
    let fragment = ordered_pull(2).fragment;
    let statement = fragment.statement.clone();
    let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
    let expected = crate::driver::DriverError::from(native_failure()).to_mysql_error();
    for _ in 0..10 {
        let (selection, schema) = selection_over_reader(&fragment, &memory);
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
            result.map(drop).map_err(|error| run_error(&scope, error))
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
    let fragment = ordered_pull(2).fragment;
    let statement = fragment.statement.clone();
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
        result.map(drop).map_err(|error| run_error(&scope, error))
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
        let retained = match lock(&outlet.state).page.as_ref().unwrap() {
            Delivery::Page(page) => Arc::downgrade(page),
            Delivery::Written(_) | Delivery::Kept(_) => panic!("a run without a lane writer"),
        };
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
pub(in crate::driver::physical_builder) fn in_time(
    limit: Duration,
    test: impl FnOnce() + Send + 'static,
) {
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
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("the run did not finish in time"),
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
    // The outlet once the first Next started the run's tasks.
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
    let mut fragment = binding.fragment(reader, meta, ctx.statement_memory(), 1, 3, tasks);
    let outlet = outlet_when_started(&mut fragment);
    OrderedPull {
        fragment,
        parent,
        steps,
        outlet,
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
        // The first Next chooses between the planned tasks and one.
        assert_eq!(run.planned.is_some(), self.fragment.tasks > 1);
        assert!(run.round.is_none());
    }

    /// Reads the first page and starts the tasks as the first Next does,
    /// without a Next: for tests that observe the pages waiting while the
    /// writer is away.
    fn start_reads(&mut self) {
        let run = self.fragment.run.as_ref().expect("an open fragment");
        run.ask.next.lock().unwrap().0 = 32;
        self.fragment.start_planned().unwrap();
        assert!(self.outlet.get().is_some(), "a run of several tasks");
    }

    /// The fragment's child reads so far.
    fn reads(&self) -> impl Fn() -> usize + Send + Sync + 'static {
        let reader = self.fragment.reader.clone();
        move || {
            lock_read(&reader)
                .input
                .as_ref()
                .map_or(0, |input| input.ask.reads())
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

/// The answer to one read of a [`PagedChild`].
enum Answer {
    Rows(Range<i64>),
    End,
    Fails,
    Panics,
}

/// One read of a [`PagedChild`]: the rows it is asked for, and where its answer
/// goes.
struct Ask {
    rows: usize,
    answer: mpsc::Sender<Answer>,
}

/// A child whose every Next hands up what the test answers it with, however
/// few rows: a native TableReader goes on to its next response until the chunk
/// is full. Its rows pass the Selection.
struct PagedChild {
    reader: Box<dyn Executor>,
    asks: mpsc::Sender<Ask>,
}

impl Executor for PagedChild {
    fn open(&mut self) -> Result<(), ExecError> {
        Ok(())
    }
    fn next(&mut self, req: &mut Chunk) -> Result<(), ExecError> {
        req.reset();
        let (answer, answered) = mpsc::channel();
        let rows = req.required_rows();
        self.asks.send(Ask { rows, answer }).unwrap();
        match answered.recv_timeout(TIMEOUT).expect("no answer to a read") {
            Answer::Rows(rows) => rows.for_each(|a| {
                req.append_int64(0, a);
                req.append_int64(1, a + 1);
            }),
            Answer::End => {}
            Answer::Fails => return Err(ExecError::internal("this read fails")),
            Answer::Panics => panic!("this read panics"),
        }
        Ok(())
    }
    fn close(&mut self) -> Result<(), ExecError> {
        Ok(())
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

/// The fragment of [`ordered_pull`] with three tasks planned, over a
/// [`PagedChild`]: a Projection over a Selection, whose Next fills its chunk
/// across the child's pages, or a Projection alone, which hands up one page.
struct PagedPull {
    fragment: SqlFragment,
    parent: crate::StatementMemory,
    asked: mpsc::Receiver<Ask>,
}

fn paged_pull(selects: bool) -> PagedPull {
    // The native reader it stands for is made, but never read.
    let unread = ScriptedCop(Arc::new(Mutex::new(mpsc::channel().1)));
    let store = ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
        .with_client(Arc::new(unread));
    let parent = crate::StatementMemory::default().with_tmp_storage_on_oom(false);
    let ctx =
        crate::StmtContext::for_query_with_memory(parent.clone()).with_txn_store(Box::new(store));
    let (mut binding, reader, meta) = native_projection(&ctx);
    if !selects {
        binding.stages.remove(0);
    }
    let (asks, asked) = mpsc::channel();
    let child = Box::new(PagedChild { reader, asks });
    PagedPull {
        fragment: binding.fragment(child, meta, ctx.statement_memory(), 1, 3, 3),
        parent,
        asked,
    }
}

/// Answers the next read with `answer`.
fn answer(asked: &mpsc::Receiver<Ask>, answer: Answer) {
    let ask = asked.recv_timeout(TIMEOUT).expect("a read of the child");
    ask.answer.send(answer).unwrap();
}

impl PagedPull {
    /// Opens the fragment, takes its rows from a child of `pages` and closes
    /// it. Returns the rows and whether the planned tasks ran.
    fn rows_of(&mut self, pages: &[Range<i64>]) -> (Vec<i64>, bool) {
        let Self {
            fragment, asked, ..
        } = self;
        fragment.open().unwrap();
        while_answering(
            || {
                let mut rows = next_rows(fragment);
                let planned = fragment.run.as_ref().unwrap().round.is_some();
                let mut last = rows.len();
                while last > 0 {
                    let next = next_rows(fragment);
                    last = next.len();
                    rows.extend(next);
                }
                fragment.close().unwrap();
                (rows, planned)
            },
            || {
                for page in pages {
                    answer(asked, Answer::Rows(page.clone()));
                }
                answer(asked, Answer::End);
            },
        )
    }
}

/// The first Next chooses the tasks by at most two pages: one that is as full
/// as was asked, or two, run the planned tasks, and an input that ended before
/// that runs on this thread. Each opening chooses again.
#[test]
fn each_opening_chooses_its_tasks_by_its_first_pages() {
    in_time(Duration::from_secs(60), || {
        let mut pull = paged_pull(true);
        for (pages, planned) in [
            (vec![0..20], false),
            (vec![0..32], true),
            (vec![], false),
            (vec![0..20, 20..25], true),
            (vec![7..8], false),
            (vec![0..32, 32..64, 64..70], true),
            (vec![0..31], false),
        ] {
            let rows: Vec<i64> = pages.iter().cloned().flatten().map(|a| a + 1).collect();
            assert_eq!(pull.rows_of(&pages), (rows, planned), "{pages:?}");
            assert_eq!(pull.parent.bytes_consumed(), 0, "{pages:?}");
        }
    });
}

impl PagedPull {
    /// Opens the fragment, takes its rows with `take`, which closes it, from a
    /// child that answers `answers` as long as it is asked, and drops it.
    fn take<T: Send>(
        self,
        answers: impl IntoIterator<Item = Answer>,
        take: impl FnOnce(&mut SqlFragment) -> T + Send,
    ) -> T {
        let Self {
            mut fragment,
            parent,
            asked,
        } = self;
        fragment.open().unwrap();
        let taken = while_answering(
            move || take(&mut fragment),
            || {
                let mut answers = answers.into_iter();
                // Until the fragment is gone.
                while let Ok(ask) = asked.recv() {
                    let answer = answers.next().expect("a read too many");
                    ask.answer.send(answer).unwrap();
                }
            },
        );
        assert_eq!(parent.bytes_consumed(), 0);
        taken
    }
}

/// The read after the first page fails: the rows go first and the error comes
/// with the next Next, whether the first Next made that read (its page was
/// short) or a task. A LIMIT above that those rows fill calls no other Next,
/// and the statement has no error.
#[test]
fn a_failed_second_read_comes_after_the_first_pages_rows() {
    in_time(Duration::from_secs(60), || {
        for (selects, rows) in [(false, 20), (false, 32), (true, 32)] {
            for limited in [false, true] {
                let answers = [Answer::Rows(0..rows), Answer::Fails];
                let (first, error) = paged_pull(selects).take(answers, |fragment| {
                    let first = next_rows(fragment);
                    let error = (!limited).then(|| {
                        let mut req = fragment.new_chunk();
                        format!("{:?}", fragment.next(&mut req).unwrap_err())
                    });
                    fragment.close().unwrap();
                    (first, error)
                });
                assert_eq!(first, (1..=rows).collect::<Vec<_>>(), "{selects} {rows}");
                assert_eq!(error.is_some(), !limited);
                if let Some(error) = error {
                    assert!(error.contains("this read fails"), "{rows}: {error}");
                }
            }
        }
    });
}

/// One task of a Projection runs alone until the others pay, here after so
/// many pages. The writer's chunks are the child's, in its order, wherever the
/// others take over; a failed read, or one that panics, comes after the rows
/// before it. A writer that leaves early leaves nothing of it behind.
#[test]
fn the_planned_tasks_take_over_after_any_page() {
    use overlap::several_after;
    const PAGES: i64 = 6;
    fn page(at: i64) -> Range<i64> {
        32 * at..32 * (at + 1)
    }
    let rows = |at| page(at).map(|a| a + 1).collect::<Vec<_>>();
    in_time(Duration::from_secs(120), move || {
        for after in 0..=PAGES as usize + 1 {
            for (end, fails) in [
                (Answer::End, None),
                (Answer::Fails, Some("this read fails")),
                (Answer::Panics, Some("this read panics")),
            ] {
                let pages = (0..PAGES).map(|at| Answer::Rows(page(at)));
                paged_pull(false).take(pages.chain([end]), |fragment| {
                    several_after(after, || {
                        for at in 0..PAGES {
                            assert_eq!(next_rows(fragment), rows(at), "{after}");
                            // Asked before a read, of which one page is ahead.
                            let run = fragment.run.as_ref().unwrap();
                            assert_eq!(run.round.is_some(), after <= at as usize, "{after} {at}");
                        }
                        let mut req = fragment.new_chunk();
                        let ended = fragment.next(&mut req);
                        assert_eq!(req.num_rows(), 0);
                        match (ended, fails) {
                            (Ok(()), None) => {}
                            (Err(error), Some(fails)) => {
                                let error = format!("{error:?}");
                                assert!(error.contains(fails), "{after}: {error}");
                            }
                            (ended, _) => panic!("{after}: {ended:?}, not {fails:?}"),
                        }
                    });
                    fragment.close().unwrap();
                });
            }
            for taken in 0..PAGES {
                let pages = (0..PAGES).map(|at| Answer::Rows(page(at)));
                paged_pull(false).take(pages.chain([Answer::End]), |fragment| {
                    several_after(after, || {
                        for at in 0..taken {
                            assert_eq!(next_rows(fragment), rows(at), "{after} {taken}");
                        }
                    });
                    fragment.close().unwrap();
                });
            }
        }
    });
}

/// A Next whose page is there returns while a read goes on, which holds the
/// reader's lock. A read that starts later asks for the rows that Next wanted.
#[test]
fn a_next_with_its_page_waits_for_no_read() {
    in_time(Duration::from_secs(60), || {
        let PagedPull {
            mut fragment,
            parent,
            asked,
        } = paged_pull(false);
        fragment.open().unwrap();
        let (has_page, returned) = mpsc::channel();
        let rows = while_answering(
            move || {
                // A writer that waits for its page may otherwise do the third read.
                host_run::writer_takes_no_steps(true);
                let mut rows = next_rows(&mut fragment);
                // As the native ProjectionExec, each hands up the rows of its
                // child's chunk.
                let mut next_of_8 = || {
                    let mut req = fragment.new_chunk();
                    req.set_required_rows(8, fragment.max_chunk_size());
                    fragment.next(&mut req).unwrap();
                    writer_rows(&req).map(|(b, _)| b).collect::<Vec<_>>()
                };
                rows.extend(next_of_8());
                assert_eq!(rows.len(), 64);
                has_page.send(()).unwrap();
                loop {
                    let next = next_of_8();
                    if next.is_empty() {
                        break;
                    }
                    rows.extend(next);
                }
                fragment.close().unwrap();
                rows
            },
            || {
                answer(&asked, Answer::Rows(0..32));
                answer(&asked, Answer::Rows(32..64));
                let third = asked.recv_timeout(TIMEOUT).expect("a third read");
                returned
                    .recv_timeout(TIMEOUT)
                    .expect("the second Next waits for the third read");
                third.answer.send(Answer::Rows(64..96)).unwrap();
                let fourth = asked.recv_timeout(TIMEOUT).expect("a fourth read");
                assert_eq!(fourth.rows, 8);
                fourth.answer.send(Answer::End).unwrap();
            },
        );
        assert_eq!(rows, (1..=96).collect::<Vec<_>>());
        assert_eq!(parent.bytes_consumed(), 0);
    });
}

/// The task that runs alone reads a page when the writer waits for one, and
/// not before.
#[test]
fn a_task_alone_reads_nothing_ahead() {
    in_time(Duration::from_secs(60), || {
        let pages = (0..4).map(|at| Answer::Rows(32 * at..32 * (at + 1)));
        paged_pull(false).take(pages.chain([Answer::End]), |fragment| {
            overlap::several_after(usize::MAX, || {
                for at in 1..=4 {
                    assert_eq!(next_rows(fragment).len(), 32);
                    assert_eq!(fragment.run.as_ref().unwrap().ask.reads(), at);
                }
            });
            fragment.close().unwrap();
        });
    });
}

/// A Selection whose first page is short of the rows this Next asks for needs
/// the second: its error is this Next's, as the native SelectionExec's.
#[test]
fn a_selection_short_of_rows_fails_with_the_second_read() {
    in_time(Duration::from_secs(60), || {
        let answers = [Answer::Rows(0..20), Answer::Fails];
        let error = paged_pull(true).take(answers, |fragment| {
            let mut req = fragment.new_chunk();
            let error = format!("{:?}", fragment.next(&mut req).unwrap_err());
            fragment.close().unwrap();
            error
        });
        assert!(error.contains("this read fails"), "{error}");
    });
}

/// The writer takes the first of two short pages, or of two full ones, and
/// closes: the other page and the memory of both go with the run.
#[test]
fn a_close_after_the_first_page_frees_the_second() {
    in_time(Duration::from_secs(60), || {
        for rows in [20, 32] {
            let pages = [0..rows, rows..2 * rows].map(Answer::Rows);
            let answers = pages.into_iter().chain([Answer::End]);
            let first = paged_pull(false).take(answers, |fragment| {
                let first = next_rows(fragment);
                fragment.close().unwrap();
                first
            });
            assert_eq!(first, (1..=rows).collect::<Vec<_>>());
        }
    });
}

/// A KILL while the first Next reads the second page ends the statement when
/// that read returns: neither page's rows go to the writer.
#[test]
fn a_kill_during_the_second_read_ends_the_first_next() {
    in_time(Duration::from_secs(60), || {
        let mut pull = paged_pull(true);
        for late in [Answer::Rows(20..52), Answer::End, Answer::Fails] {
            let PagedPull {
                fragment,
                parent,
                asked,
            } = &mut pull;
            fragment.open().unwrap();
            let failed = while_answering(
                || failed_next(fragment),
                || {
                    answer(asked, Answer::Rows(0..20));
                    let second = asked.recv_timeout(TIMEOUT).expect("a second read");
                    send_kill(parent);
                    second.answer.send(late).unwrap();
                },
            );
            assert_eq!(failed, (1317, 0));
            fragment.close().unwrap();
            assert_eq!(parent.bytes_consumed(), 0);
            parent.sql_killer().reset();
        }
        // The next opening reads its own rows.
        assert_eq!(pull.rows_of(&[0..20]), ((1..=20).collect(), false));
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
        // The first Next starts the run.
        let mut rows = pull.chunk(1).unwrap();
        host_run::run_steps_on_writer(false);
        rows.extend(pull.chunks(1).into_iter().flatten());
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

/// Three tasks: the task of the first input, `rows_from(0)`, is held in its
/// Projection until `release`, and the next inputs' pages wait for their turn.
fn held_ordered_pull() -> (OrderedPull, mpsc::Sender<()>) {
    held_ordered_pull_at(3)
}

/// As [`held_ordered_pull`], at `tasks` tasks.
fn held_ordered_pull_at(tasks: usize) -> (OrderedPull, mpsc::Sender<()>) {
    held_first_input(ordered_pull(tasks))
}

/// `pull` as [`held_ordered_pull`] holds it.
fn held_first_input(mut pull: OrderedPull) -> (OrderedPull, mpsc::Sender<()>) {
    let (release, held) = mpsc::channel::<()>();
    let held = Mutex::new(held);
    pull.fragment.hooks.projection = Some(Arc::new(move |page: &Batch| {
        if first_a(page) == Some(0) {
            let _ = lock(&held).recv_timeout(HOLD);
        }
    }));
    pull.steps.send(Ok(rows_from(0, true))).unwrap();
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
        for pull in [ordered_pull(3), bare_pull(3)] {
            let (mut pull, release) = held_first_input(pull);
            for start in [32, 64] {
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
        }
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
        pull.steps.send(Ok(rows_from(32, true))).unwrap();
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
    arithmetic_pull(tasks, false)
}

/// As [`overflowing_pull`], over the rows of the reader that pass the
/// Selection of [`ordered_pull`] where `selected`.
fn arithmetic_pull(tasks: usize, selected: bool) -> OrderedPull {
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
        binding.stages.truncate(usize::from(selected));
        binding.stages.push(projection_stage(3, outputs));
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

// An input in the middle fails on its last row while the pages of later ones
// wait for the writer: it receives the rows and the error of one task.
#[test]
fn pull_ordered_tasks_end_at_the_row_that_ends_one_task() {
    in_time(Duration::from_secs(60), || {
        let run = |tasks| {
            let mut pull = overflowing_pull(tasks);
            if tasks > 1 {
                let outlet = pull.outlet.clone();
                pull.fragment.hooks.projection = Some(Arc::new(move |page: &Batch| {
                    if first_a(page) == Some(33) {
                        // The first page and the two behind this one.
                        wait_on(&outlet, STATE_WAIT, |state| {
                            state.accepted + ordered_waiters(state) >= 3
                        });
                    }
                }));
            }
            for page in 0..5 {
                let last = |row| page == 1 && row == 31;
                let a = |row| {
                    if last(row) {
                        OUT_OF_RANGE
                    } else {
                        32 * page + row + 1
                    }
                };
                pull.steps.send(Ok(pairs(a, |_| 0))).unwrap();
            }
            pull.end_input();
            pull.open();
            let mut rows = Vec::new();
            loop {
                let mut req = pull.fragment.new_chunk();
                match pull.fragment.next(&mut req) {
                    Ok(()) => {
                        assert_ne!(req.num_rows(), 0, "the run ended without the error");
                        rows.extend(writer_rows(&req).map(|(a, _)| a));
                    }
                    Err(error) => {
                        let error = crate::driver::DriverError::from(error).to_mysql_error();
                        pull.fragment.close().unwrap();
                        break (rows, error.code, error.message);
                    }
                }
            }
        };
        let alone = run(1);
        assert_eq!(alone.0, (1..64).map(|a| a + a).collect::<Vec<_>>());
        assert_eq!(alone.1, 1690);
        assert_eq!(run(4), alone);
    });
}

// LIMIT satisfied: the writer takes one page and takes no more. One task's
// page waits in the outlet for the writer, the others' pages wait for their
// turn. The statement's close releases them all, joins the run without a
// hang, and the statement's memory returns to its value before the reads.
#[test]
fn pull_held_pages_are_released_when_the_writer_stops_taking() {
    in_time(Duration::from_secs(30), || {
        // With a Selection a page waits in the outlet and those behind it for
        // their turn; without one every page waits where its task left it.
        for (mut pull, accepted) in [(ordered_pull(3), 2), (bare_pull(3), 1)] {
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
                    state.accepted == accepted && state.blocked.len() + ordered_waiters(state) == 3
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
        }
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
// failed_selection_after_reject), nor those of the Projection in that
// statement, which computes its two distinct comparisons once each
// (failed_projection, failed_after_prefix). With that charge lowered, such
// a grant grows the statement; a limit armed at its site stands for a quota
// between the statement before that grant and after it, and refuses it:
// 8175 and no row, and the statement returns to 0 after close.

/// Runs `pull`, at one task, over `pages` of 32 rows with its Open charge
/// lowered to 0. The first `delivered` Nexts deliver a page each. Then a
/// limit is armed at `site`: the next Next and the one after it fail with
/// 8175 and no row; the statement returns to 0 after close. Returns the
/// refusal, the grants recorded from the arming up to it (the refused one
/// last) and the pages read.
fn refused_under_a_lowered_floor(
    mut pull: OrderedPull,
    pages: Vec<QueryResultSubset>,
    delivered: usize,
    site: SiteId,
) -> ((SiteId, i64), Vec<(SiteId, i64, i64)>, usize) {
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
    for page in 1..=delivered {
        let (result, rows) = pull.next_of(1024);
        result.unwrap();
        // A run of one task reads a page only once a Next asks for it.
        assert_eq!((rows, pull.reads()()), (32, page));
    }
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
        let (refused, grants, reads) = refused_under_a_lowered_floor(
            ordered_pull(1),
            vec![rows_from(0, true)],
            0,
            BOOLEAN_VALUES_SITE,
        );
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
        let (refused, grants, reads) =
            refused_under_a_lowered_floor(ordered_pull(1), pages, 0, BOOLEAN_VALIDITY_SITE);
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

// The Projection's first column (`a + a`), after the source adapter's and
// the Selection's grants of the same page: of the first page, and of the
// second one once the writer has the 32 rows of the first.
#[test]
fn the_projection_refuses_a_column_above_a_lowered_floor() {
    in_time(Duration::from_secs(30), || {
        for delivered in [0, 1] {
            let pages = vec![rows_from(0, true), rows_from(32, true)];
            let pull = arithmetic_pull(1, true);
            let (refused, grants, reads) =
                refused_under_a_lowered_floor(pull, pages, delivered, SiteId::DELIVERED_COLUMN);
            assert_eq!(refused.0, SiteId::DELIVERED_COLUMN);
            assert_eq!(reads, delivered + 1);
            let (_, before) = grants.split_last().unwrap();
            let (adapter, selection) =
                before.split_at(before.iter().take_while(|grant| is_adapter(grant)).count());
            assert!(!adapter.is_empty(), "{delivered} delivered: {grants:?}");
            assert!(
                !selection.is_empty()
                    && selection.iter().all(|grant| grant.0 == BOOLEAN_VALUES_SITE),
                "{delivered} delivered: {grants:?}"
            );
        }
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
                let (pull, threads) = recorded_pull(2, true);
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
                    returned.duration_since(killed) < Duration::from_secs(20),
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
