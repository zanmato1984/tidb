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
    StorageError,
    Cancel { release: Option<mpsc::Receiver<()>> },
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
            ReadEnd::StorageError => return Err(storage_failure()),
            ReadEnd::Cancel { release } => release,
        };
        // A broken join-before-cancel must fail the test, not hang Cargo.
        let cancelled = self.request.unary_cancellation().wait_timeout(STATE_WAIT);
        self.cop.stopped.send(cancelled).unwrap();
        if let Some(release) = release {
            release.recv_timeout(HOLD).expect("release cancelled read");
        }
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

fn push_with_native_readers(ctx: &crate::StmtContext, split: bool) -> Box<SqlPush> {
    let (binding, reader, second, meta) = native_projection(ctx, split);
    // One task, as the native ProjectionExec's serial path; a test that
    // sets more tasks sets `ordered` for the production release.
    let mut push = executor(
        binding,
        reader,
        second,
        1,
        false,
        0,
        meta,
        ctx,
        1,
        3,
        None,
        &Arc::default(),
    );
    // As many native workers as the tasks a test sets (`NativeCharge`).
    push.native_workers = None;
    push
}

/// The Selection → Projection binding over one native reader (two with
/// `split`) of a two-column table.
pub(super) fn native_projection(
    ctx: &crate::StmtContext,
    split: bool,
) -> (
    Binding,
    Box<dyn Executor>,
    Option<Box<dyn Executor>>,
    ExecutorMeta,
) {
    let schema = Schema::new(
        (1..=2)
            .map(|id| {
                let mut column = Column::new(id, FieldType::new(FieldTypeCode::LongLong));
                column.id = id;
                column.index = id - 1;
                column
            })
            .collect(),
    );
    let (reader, second, meta) = native_readers(ctx, split, schema);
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
        requirements: Default::default(),
        output_schema: Arc::new(Projection::<TiForthTypes>::bound_output_schema(&outputs).unwrap()),
        operator: BoundOperator::Projection {
            outputs,
            selection: Some(SelectedInput {
                id: 2,
                predicate: vec![less],
                batched: true,
                signature_count: 0,
                meter: None,
                stats: None,
            }),
        },
        statement_policy: (statement_context(ctx).unwrap(), ctx.clone()),
        signatures: vec![],
        output_effect_order: OutputEffectOrder::RowMajor,
        input_layouts: Vec::new(),
        input_nullable: fields.iter().map(|field| field.nullable).collect(),
        correlated: None,
    };
    (binding, reader, second, meta)
}

fn native_readers(
    ctx: &crate::StmtContext,
    split: bool,
    schema: Schema,
) -> (Box<dyn Executor>, Option<Box<dyn Executor>>, ExecutorMeta) {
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
    let make_reader = || {
        crate::table_reader::TableReaderExecutor::over_plan(
            meta.clone(),
            ctx,
            &catalog,
            &scan,
            tidb_kv::store_type::StoreType::TiKv,
            false,
        )
        .unwrap()
    };
    let reader = make_reader();
    let second = split.then(|| Box::new(make_reader()) as Box<dyn Executor>);
    (Box::new(reader), second, meta)
}

// The ordinary SQL planner may split a reporting projection from its
// selection. Drive the push executor itself to check that its fused page
// writer gives the native parent exactly the same DECIMAL as pull.
#[test]
fn push_decimal_product_matches_native_chunk() {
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
    let (reader, _, _) = native_readers(&ctx, false, schema(columns));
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
        input_nullable: input.fields().iter().map(|field| field.nullable).collect(),
        input_layouts,
        requirements: Default::default(),
        output_schema: Arc::new(Projection::<TiForthTypes>::bound_output_schema(&outputs).unwrap()),
        operator: BoundOperator::Projection {
            outputs,
            selection: Some(SelectedInput {
                id: 2,
                predicate: vec![less],
                batched: true,
                signature_count: 0,
                meter: None,
                stats: None,
            }),
        },
        statement_policy: (statement_context(&ctx).unwrap(), ctx.clone()),
        signatures: vec![],
        output_effect_order: OutputEffectOrder::RowMajor,
        correlated: None,
    };
    let meta = ExecutorMeta::new(
        schema(vec![decimal, product_type.clone(), product_type]),
        3,
        32,
        32,
    );
    let mut push = executor(
        binding,
        reader,
        None,
        1,
        false,
        0,
        meta,
        &ctx,
        1,
        3,
        None,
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
    push.open().unwrap();
    let mut chunk = push.new_chunk();
    push.next(&mut chunk).unwrap();
    assert_eq!(chunk.num_rows(), 1);
    let row = chunk.get_row(0);
    assert_eq!(
        row.get_my_decimal(0).to_raw_bytes(),
        half.to_chunk_my_decimal_lossy().to_raw_bytes()
    );
    assert_eq!(row.get_my_decimal(1).to_raw_bytes(), product);
    assert_eq!(row.get_my_decimal(2).to_raw_bytes(), bytes);
    push.next(&mut chunk).unwrap();
    assert_eq!(chunk.num_rows(), 0);
    push.close().unwrap();
}

/// The pull route over the same reader and binding: a `SqlFragment`.
fn fragment_with_native_reader(ctx: &crate::StmtContext) -> Box<dyn Executor> {
    let (binding, reader, _, meta) = native_projection(ctx, false);
    binding.executor(
        reader,
        meta,
        ctx.statement_memory(),
        1,
        3,
        1,
        &Arc::default(),
    )
}

struct BlockedReader {
    executor: Box<SqlPush>,
    parent: crate::StatementMemory,
    reads: mpsc::Receiver<ReadStarted>,
    stopped: mpsc::Receiver<bool>,
}

fn reader_for(client: Arc<dyn Client>, split: bool) -> (Box<SqlPush>, crate::StatementMemory) {
    reader_for_statement(client, split, crate::StatementMemory::default())
}

fn reader_for_statement(
    client: Arc<dyn Client>,
    split: bool,
    statement: crate::StatementMemory,
) -> (Box<SqlPush>, crate::StatementMemory) {
    let store = ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
        .with_client(client);
    let parent = statement
        .with_tmp_storage_on_oom(false)
        .with_coprocessor_worker_scope();
    parent.renew_coprocessor_worker_scope();
    let ctx =
        crate::StmtContext::for_query_with_memory(parent.clone()).with_txn_store(Box::new(store));
    (push_with_native_readers(&ctx, split), parent)
}

fn blocking_reader() -> BlockedReader {
    blocking_reader_for(true)
}

fn blocking_reader_for(split: bool) -> BlockedReader {
    let (started, reads) = mpsc::channel();
    let (stopped, results) = mpsc::channel();
    let (executor, parent) = reader_for(Arc::new(BlockingCop { started, stopped }), split);
    BlockedReader {
        executor,
        parent,
        reads,
        stopped: results,
    }
}

// Both native reads must be inside Response::next at once, with neither
// allowed to finish first. Inspect the intervals captured at Client::send.
fn overlapping_ranges(reads: &mpsc::Receiver<ReadStarted>) -> [ReadStarted; 2] {
    let mut pair = [
        reads
            .recv_timeout(STATE_WAIT)
            .expect("first native range read"),
        reads
            .recv_timeout(STATE_WAIT)
            .expect("overlapping native range read"),
    ];
    pair.sort_by(|a, b| a.range.start_key.cmp(&b.range.start_key));
    use tidb_distsql::{signed_handle_ranges_to_kv_ranges, SignedHandleRange};
    let expected = signed_handle_ranges_to_kv_ranges(
        7,
        &[
            SignedHandleRange::new(i64::MIN, 256, false, true).unwrap(),
            SignedHandleRange::inclusive(256, i64::MAX).unwrap(),
        ],
    );
    assert_eq!(
        [&pair[0].range, &pair[1].range],
        [&expected[0], &expected[1]]
    );
    assert_eq!(pair[0].range.end_key, pair[1].range.start_key);
    assert_eq!([pair[0].start_ts, pair[1].start_ts], [SNAPSHOT_TS; 2]);
    assert_eq!(pair[0].schema_version, pair[1].schema_version);
    assert_ne!(pair[0].thread, pair[1].thread);
    assert!(!Arc::ptr_eq(&pair[0].request, &pair[1].request));
    pair
}

#[test]
fn push_close_cancels_outstanding_coprocessor_read() {
    let BlockedReader {
        mut executor,
        parent,
        reads,
        stopped,
    } = blocking_reader();
    let sibling = parent.coprocessor_request_cancellation();
    for generation in ["push-close-first", "push-close-reopen"] {
        let digests = labels::with_labels(
            None,
            &[
                ("sql_digest", generation.to_owned()),
                ("plan_digest", "push-plan".to_owned()),
            ],
        );
        with_worker_labels(Some(&digests), || executor.open()).unwrap();
        let pair = overlapping_ranges(&reads);
        for read in &pair {
            assert!(
                !read.request.is_cancelled(),
                "Open inherited a retired generation"
            );
            assert_eq!(
                read.labels.as_ref(),
                Some(&digests),
                "reader task lost SQL/plan labels"
            );
            read.end.send(ReadEnd::Cancel { release: None }).unwrap();
        }
        executor.close().unwrap();
        for read in &pair {
            assert!(
                stopped.recv_timeout(TIMEOUT).unwrap(),
                "Close did not cancel both reads"
            );
            assert!(read.request.is_cancelled());
        }
        assert!(
            !sibling.is_cancelled(),
            "closing a fragment cancelled an unrelated request"
        );
        assert!(
            parent.check().is_ok(),
            "closing a fragment fired the SQL killer"
        );

        let caller = labels::current_thread_id();
        let workers = labels::threads_labelled("sql_digest", generation);
        assert!(
            workers
                .iter()
                .any(|id| *id != caller && pair.iter().all(|read| read.thread != *id)),
            "no BP producer poll carried the statement label"
        );
        for id in workers.into_iter().filter(|id| *id != caller) {
            assert_ne!(
                labels::labels_at(id, SystemTime::now()).as_ref(),
                Some(&digests),
                "statement labels remained on a pooled worker after Close"
            );
        }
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

#[test]
fn stale_read_push_drops_both_late_range_pages_before_reopen() {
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
    let old = overlapping_ranges(&reads);
    let old_outlet = executor.test_outlet().clone();
    assert!(charges().0 > baseline.0);
    let recording = GrantRecording::start(&parent);
    // Both real TableReader requests are in Next. Each returns success only
    // after Close has cancelled that request, as a late storage reply can.
    std::thread::scope(|threads| {
        threads.spawn(move || {
            for (read, start) in old.into_iter().zip([0, 256]) {
                assert!(read.request.unary_cancellation().wait_timeout(TIMEOUT));
                read.end
                    .send(ReadEnd::Page(rows_from(start, true)))
                    .unwrap();
            }
        });
        executor.close().unwrap();
        assert_eq!(charges(), baseline, "old range charges after Close");
    });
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

    executor.open().unwrap();
    let [lower, upper] = overlapping_ranges(&reads);
    assert!(!lower.request.is_cancelled() && !upper.request.is_cancelled());
    let recording = GrantRecording::start(&parent);
    lower.end.send(ReadEnd::Page(rows_from(64, true))).unwrap();
    upper.end.send(ReadEnd::Page(rows_from(512, true))).unwrap();
    assert_writer_rows(&mut executor, 65..=96, 32);
    assert_writer_rows(&mut executor, 513..=544, 32);
    for read in overlapping_ranges(&reads) {
        read.end.send(ReadEnd::Eof).unwrap();
    }
    let mut output = executor.new_chunk();
    executor.next(&mut output).unwrap();
    assert_eq!(output.num_rows(), 0);
    let new_grants = recording.finish();
    assert!(
        new_grants.iter().any(is_adapter),
        "live range pages must charge the adapter"
    );
    executor.close().unwrap();
    assert_eq!(charges(), baseline);
}

#[test]
fn push_kill_cancels_outstanding_read_before_record_set_next() {
    let BlockedReader {
        executor,
        parent,
        reads,
        stopped,
    } = blocking_reader();
    let sibling = parent.coprocessor_request_cancellation();
    let mut record_set = crate::driver::RecordSet::open(
        checked_executor(executor, parent.clone()),
        Vec::new(),
        parent.clone(),
    )
    .unwrap();
    let pair = overlapping_ranges(&reads);
    for read in &pair {
        read.end.send(ReadEnd::Cancel { release: None }).unwrap();
    }
    parent
        .sql_killer()
        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
    for read in pair {
        assert!(stopped
            .recv_timeout(TIMEOUT)
            .expect("KILL must reach both reads before writer Next/Close"));
        assert!(read.request.is_cancelled());
    }
    assert!(!sibling.is_cancelled());
    // This real pre-check returns without calling SqlPush::next.
    let mut req = record_set.new_chunk();
    let error = record_set.next(&mut req).unwrap_err().to_mysql_error();
    assert_eq!(error.code, 1317);
    assert_eq!(req.num_rows(), 0);
    record_set.finish().unwrap();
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
            == 1
        {
            panic!("injected second range open failure");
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
fn push_range_partial_open_cleans_up_and_drop_retires_reopened_readers() {
    let (opened, requests) = mpsc::channel();
    let (closed, closes) = mpsc::channel();
    let (mut executor, parent) = reader_for(
        Arc::new(OpenProbe {
            attempts: Default::default(),
            opened,
            closed,
        }),
        true,
    );
    let sibling = parent.coprocessor_request_cancellation();
    let error = crate::driver::DriverError::from(executor.open().unwrap_err()).to_mysql_error();
    assert!(
        error.message.contains("injected second range open failure"),
        "{error:?}"
    );
    assert!(requests.recv_timeout(TIMEOUT).unwrap().is_cancelled());
    closes
        .recv_timeout(TIMEOUT)
        .expect("first native response still open");
    assert!(executor
        .sources
        .iter()
        .all(|source| lock(source).input.is_none()));
    executor.open().unwrap();
    let reopened = [
        requests.recv_timeout(TIMEOUT).unwrap(),
        requests.recv_timeout(TIMEOUT).unwrap(),
    ];
    assert!(reopened.iter().all(|request| !request.is_cancelled()));
    drop(executor);
    for request in reopened {
        assert!(request.is_cancelled());
        closes
            .recv_timeout(TIMEOUT)
            .expect("Drop left a native response open");
    }
    assert!(!sibling.is_cancelled());
}

struct PollWake(mpsc::Sender<()>);

impl ArcWake for PollWake {
    fn wake_by_ref(this: &Arc<Self>) {
        let _ = this.0.send(());
    }
}

#[test]
fn push_ready_task_coalesces_wakes_during_its_poll() {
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
        outlet: Arc::new(Outlet::new(3, Proof::Off, Arc::default())),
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
fn push_two_publishers_recheck_capacity_and_both_wake_on_close() {
    let outlet = Outlet::new(3, Proof::Off, Arc::default());
    let statement = crate::StatementMemory::default();
    let page = |value| {
        Arc::new(
            RecordBatch::try_from_iter([(
                "b",
                Arc::new(Int64Array::from(vec![value])) as ArrayRef,
            )])
            .unwrap(),
        )
    };
    futures::executor::block_on(outlet.publish(page(0i64), &statement)).unwrap();
    let (wake_a, wakes_a) = mpsc::channel();
    let (wake_b, wakes_b) = mpsc::channel();
    let waker_a = futures::task::waker(Arc::new(PollWake(wake_a)));
    let waker_b = futures::task::waker(Arc::new(PollWake(wake_b)));
    let mut cx_a = Context::from_waker(&waker_a);
    let mut cx_b = Context::from_waker(&waker_b);
    let mut a = Box::pin(outlet.publish(page(1), &statement));
    let mut b = Box::pin(outlet.publish(page(2), &statement));
    assert!(a.as_mut().poll(&mut cx_a).is_pending());
    assert!(a.as_mut().poll(&mut cx_a).is_pending());
    assert!(b.as_mut().poll(&mut cx_b).is_pending());
    assert_eq!(lock(&outlet.state).blocked.len(), 2);

    outlet.take(1, &mut Proof::Off).unwrap().unwrap();
    wakes_a.try_recv().expect("first publisher missed capacity");
    wakes_b
        .try_recv()
        .expect("second publisher missed capacity");
    assert!(matches!(b.as_mut().poll(&mut cx_b), Poll::Ready(Ok(()))));
    assert!(a.as_mut().poll(&mut cx_a).is_pending());
    let mut next_b = Box::pin(outlet.publish(page(3), &statement));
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
fn filled_rows(pages: &[(OutputPage, std::ops::Range<usize>)]) -> Vec<i64> {
    pages
        .iter()
        .flat_map(|(page, rows)| {
            let values = page
                .batch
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
fn publish_now(outlet: &Outlet, page: Page, statement: &crate::StatementMemory) {
    let waker = futures::task::noop_waker();
    let mut cx = Context::from_waker(&waker);
    let mut publish = Box::pin(outlet.publish(page, statement));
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
                .take_rows(rows, &mut Proof::Off)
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
    let outlet = Arc::new(Outlet::new(3, Proof::Off, Arc::default()).filled(8));
    let statement = crate::StatementMemory::default();
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 8);
    for start in [0, 3, 6] {
        publish_now(&outlet, filled_page(start, 3), &statement);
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
    publish_now(&outlet, filled_page(9, 3), &statement);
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
    outlet.finish(1, StageCounts::default());
    let last = outlet.take_rows(8, &mut Proof::Off).unwrap().unwrap();
    assert_eq!(filled_rows(&last), [11], "the end delivers a short chunk");
    assert!(outlet.take_rows(8, &mut Proof::Off).unwrap().is_none());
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
    let outlet = Arc::new(Outlet::new(3, Proof::Off, Arc::default()).filled(8));
    outlet.per_read();
    let statement = crate::StatementMemory::default();
    let (writer, taken) = filled_writer(&outlet, 2);
    until_writer_waits(&outlet, 8);
    outlet.result_rows(5);
    until_writer_waits(&outlet, 5);
    outlet.result_rows(3);
    publish_now(&outlet, filled_page(0, 3), &statement);
    publish_now(&outlet, filled_page(3, 3), &statement);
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
    publish_now(&outlet, filled_page(6, 3), &statement);
    let rows = taken
        .recv_timeout(TIMEOUT)
        .expect("the writer was not woken")
        .unwrap()
        .unwrap();
    assert_eq!(rows, [5, 6, 7], "the second chunk's rows, not eight");
    writer.join().unwrap();
    // That chunk of two rows, of which one came: at the end, none is
    // delivered.
    outlet.finish(1, StageCounts::default());
    assert!(outlet.take_rows(8, &mut Proof::Off).unwrap().is_none());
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
    let outlet = Arc::new(Outlet::new(3, Proof::Off, Arc::default()).filled(8));
    outlet.per_read();
    let statement = crate::StatementMemory::default();
    outlet.result_rows(3);
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 3);
    publish_now(&outlet, filled_page(0, 3), &statement);
    // Every row of the chunk is queued; the read after it has not run.
    assert!(
        taken.recv_timeout(Duration::from_millis(300)).is_err(),
        "the chunk went out before the read after it"
    );
    let waker = futures::task::noop_waker();
    let mut cx = Context::from_waker(&waker);
    let mut ahead = Box::pin(outlet.publish(filled_page(3, 2), &statement));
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
    let outlet = Arc::new(Outlet::new(3, Proof::Off, Arc::default()).filled(8));
    outlet.per_read();
    let statement = crate::StatementMemory::default();
    outlet.result_rows(3);
    outlet.result_rows(2);
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 3);
    publish_now(&outlet, filled_page(0, 3), &statement);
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
    publish_now(&outlet, filled_page(3, 2), &statement);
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
    let outlet = Arc::new(Outlet::new(3, Proof::Off, Arc::default()).filled(8));
    let statement = crate::StatementMemory::default();
    let (wake, wakes) = mpsc::channel();
    let waker = futures::task::waker(Arc::new(PollWake(wake)));
    let mut cx = Context::from_waker(&waker);
    // Before any writer: the first page waits.
    let mut first = Box::pin(outlet.publish(filled_page(0, 3), &statement));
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
    let mut second = Box::pin(outlet.publish(filled_page(3, 3), &statement));
    assert!(
        second.as_mut().poll(&mut cx).is_pending(),
        "a page was accepted past the rest of a page"
    );
    // The writer takes the rest, the page's last row, and leaves the queue empty.
    let rest = outlet.take_rows(1, &mut Proof::Off).unwrap().unwrap();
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
    let outlet = Outlet::new(3, Proof::Off, Arc::default()).filled(8);
    let statement = crate::StatementMemory::default();
    lock(&outlet.state).wanted = 4;
    for start in [0, 3] {
        publish_now(&outlet, filled_page(start, 3), &statement);
    }
    assert_eq!(lock(&outlet.state).queued_rows, 6);
    let (wake, _wakes) = mpsc::channel();
    let waker = futures::task::waker(Arc::new(PollWake(wake)));
    let mut cx = Context::from_waker(&waker);
    let mut third = Box::pin(outlet.publish(filled_page(6, 3), &statement));
    assert!(
        third.as_mut().poll(&mut cx).is_pending(),
        "a page was accepted past the writer's rows"
    );
    let taken = outlet.take_rows(4, &mut Proof::Off).unwrap().unwrap();
    assert_eq!(filled_rows(&taken), [0, 1, 2, 3]);
    assert_eq!(lock(&outlet.state).wanted, 0);
    assert!(third.as_mut().poll(&mut cx).is_pending());
}

// The waiting writer returns once its rows are there: a publication short
// of them leaves it waiting, the one that reaches them wakes it.
#[test]
fn a_filled_outlet_wakes_its_writer_when_its_rows_are_there() {
    let outlet = Arc::new(Outlet::new(3, Proof::Off, Arc::default()).filled(8));
    let statement = crate::StatementMemory::default();
    let (writer, taken) = filled_writer(&outlet, 4);
    until_writer_waits(&outlet, 4);
    for value in 0..3 {
        publish_now(&outlet, filled_page(value, 1), &statement);
        assert!(
            taken.recv_timeout(Duration::from_millis(50)).is_err(),
            "the writer returned with {} rows",
            value + 1
        );
    }
    assert_eq!(lock(&outlet.state).wanted, 4);
    publish_now(&outlet, filled_page(3, 1), &statement);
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
    let outlet = Arc::new(Outlet::new(3, Proof::Off, Arc::default()).filled(8));
    let statement = crate::StatementMemory::default();
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 8);
    publish_now(&outlet, filled_page(0, 3), &statement);
    outlet.fail_producer(&statement, ExecError::internal("injected filled failure"));
    let rows = taken
        .recv_timeout(TIMEOUT)
        .expect("the accepted rows waited for the end");
    assert_eq!(rows.unwrap().unwrap(), [0, 1, 2]);
    writer.join().unwrap();
    outlet.finish(1, StageCounts::default());
    let Err(error) = outlet.take_rows(8, &mut Proof::Off) else {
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
// them, the writer receives the KILL, and the pages are refunded.
#[test]
fn a_filled_outlet_kill_does_not_deliver_its_queued_rows() {
    let outlet = Arc::new(Outlet::new(3, Proof::Off, Arc::default()).filled(8));
    let statement = crate::StatementMemory::default();
    lock(&outlet.state).wanted = 8;
    for start in [0, 3] {
        publish_now(&outlet, filled_page(start, 3), &statement);
    }
    lock(&outlet.state).wanted = 0;
    assert!(
        statement.bytes_consumed() > 0,
        "the queued pages are charged"
    );
    let pages = outlet.close(Some(ExecError::internal("injected filled kill")));
    assert_eq!(pages.len(), 2);
    assert_eq!(lock(&outlet.state).queued_rows, 0);
    let Err(error) = outlet.take_rows(8, &mut Proof::Off) else {
        panic!("the writer received rows");
    };
    let error = crate::driver::DriverError::from(error).to_mysql_error();
    assert!(
        error.message.contains("injected filled kill"),
        "{}",
        error.message
    );
    drop(pages);
    assert_eq!(
        statement.bytes_consumed(),
        0,
        "the queued pages were refunded"
    );
}

// A KILL wakes the filled outlet's writer blocked in `take` with fewer rows
// queued than it asks for: the writer receives the KILL (1317), no row is
// delivered, and the queued pages are released through `killed_pages`,
// returning the statement's memory.
#[test]
fn a_kill_wakes_a_filled_writer_waiting_for_its_rows() {
    let outlet = Arc::new(Outlet::new(3, Proof::Off, Arc::default()).filled(8));
    let statement = crate::StatementMemory::default();
    let subscribed = Arc::downgrade(&outlet);
    let _subscription = statement.sql_killer().subscribe_kill(move |error| {
        if let Some(outlet) = subscribed.upgrade() {
            outlet.interrupt(error.into());
        }
    });
    let (writer, taken) = filled_writer(&outlet, 8);
    until_writer_waits(&outlet, 8);
    for start in [0, 3] {
        publish_now(&outlet, filled_page(start, 3), &statement);
    }
    assert_eq!(lock(&outlet.state).queued_rows, 6);
    assert_eq!(lock(&outlet.state).wanted, 8, "the writer returned");
    assert!(
        statement.bytes_consumed() > 0,
        "the queued pages are charged"
    );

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
    assert_eq!(
        statement.bytes_consumed(),
        0,
        "the queued pages were not released"
    );
}

#[test]
fn push_output_page_releases_its_objects_after_the_last_partial_delivery() {
    let outlet = Outlet::new(3, Proof::Off, Arc::default());
    let statement = crate::StatementMemory::default();
    let page = Arc::new(
        RecordBatch::try_from_iter([("b", Arc::new(Int64Array::from(vec![1_i64, 2])) as ArrayRef)])
            .unwrap(),
    );
    futures::executor::block_on(outlet.publish(page, &statement)).unwrap();
    let charged = statement.bytes_consumed();
    assert!(charged > 0);

    let (first, first_rows) = outlet.take(1, &mut Proof::Off).unwrap().unwrap();
    let (last, last_rows) = outlet.take(1, &mut Proof::Off).unwrap().unwrap();
    assert!(Arc::ptr_eq(&first, &last));
    assert_eq!((first_rows, last_rows), (0..1, 1..2));
    drop(first);
    assert_eq!(statement.bytes_consumed(), charged);
    drop(last);
    assert_eq!(statement.bytes_consumed(), 0);
}

#[test]
fn push_range_error_waits_for_peer_read_in_its_read_step() {
    for failed_range in [0, 1] {
        let BlockedReader {
            executor,
            parent,
            reads,
            stopped,
        } = blocking_reader();
        let mut executor = executor;
        let sibling = parent.coprocessor_request_cancellation();
        let statement = executor.statement.clone();
        statement.renew_coprocessor_worker_scope();
        let memory = tidb_tiforth_statement::bind(&statement).unwrap();
        let (_, _, schema, _) = executor.fragment(&memory, Arc::default()).unwrap();
        let projection = executor.projection_id;
        for source in &executor.sources {
            lock(source).open(&statement, projection).unwrap();
        }
        let outlet = Arc::new(Outlet::new(projection, Proof::Off, Arc::default()));
        let mut read = RangeRead {
            exhausted: vec![false; 2],
            readers: executor.sources.clone(),
            ready: VecDeque::new(),
            passthrough: None,
            lanes: None,
            schema,
            carrier: None,
            memory,
            statement: statement.clone(),
            outlet: outlet.clone(),
        };
        // This thread stands in for the run's I/O lane: the producer's poll
        // only waits for the read step's resumer.
        let (done, returned) = mpsc::channel();
        let step = std::thread::spawn(move || {
            let result = host_run::NativeRead::read(&mut read);
            done.send(()).unwrap();
            (result, read)
        });
        let pair = overlapping_ranges(&reads);
        let (release, hold) = mpsc::channel();
        pair[1 - failed_range]
            .end
            .send(ReadEnd::Cancel {
                release: Some(hold),
            })
            .unwrap();
        pair[failed_range].end.send(ReadEnd::StorageError).unwrap();
        assert!(stopped
            .recv_timeout(TIMEOUT)
            .expect("failed range did not cancel its peer"));
        assert!(
            outlet.check_producer().is_err(),
            "the failure retired the run"
        );
        // This thread holds the peer's cleanup. The step returns only after
        // every read it admitted has, so the run's join cannot pass a live
        // native read.
        assert!(
            returned
                .recv_timeout(std::time::Duration::from_millis(200))
                .is_err(),
            "the read step returned before its peer read"
        );
        release.send(()).unwrap();
        let (result, read) = step.join().unwrap();
        let error =
            crate::driver::DriverError::from(result.err().expect("the failed range's error"))
                .to_mysql_error();
        assert_eq!(
            (error.code, error.message.as_str()),
            (1205, "injected storage lock wait timeout")
        );
        assert!(!sibling.is_cancelled());
        assert!(read.ready.is_empty());
        drop(read);
        executor.close().unwrap();
    }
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

#[derive(Debug, Clone, Copy)]
enum RetireRead {
    Close,
    PeerFailure,
    WriterFailure,
    Kill,
}

#[test]
fn push_queued_range_read_checks_retirement_at_native_next() {
    for stop in [
        RetireRead::Close,
        RetireRead::PeerFailure,
        RetireRead::WriterFailure,
        RetireRead::Kill,
    ] {
        let BlockedReader {
            mut executor,
            parent,
            reads,
            stopped,
        } = blocking_reader();
        let calls = Arc::new(AtomicUsize::new(0));
        let mut lower = Arc::into_inner(executor.sources.remove(0))
            .unwrap()
            .into_inner()
            .unwrap();
        lower.reader = Box::new(CountNativeNext {
            reader: lower.reader,
            calls: calls.clone(),
        });
        let lower = Arc::new(Mutex::new(lower));
        executor.sources.insert(0, lower.clone());
        executor.open().unwrap();
        let generation = executor.statement.coprocessor_request_cancellation();
        let outlet = executor.test_outlet().clone();
        let [first, second] = overlapping_ranges(&reads);
        // The native chunk holds 32 rows. The next 32 are already buffered
        // by the lower TableReader, independent of transport cancellation.
        first.end.send(ReadEnd::Page(rows_in(0..64, true))).unwrap();
        second
            .end
            .send(ReadEnd::Page(rows_from(256, true)))
            .unwrap();
        // Each range's page is read; one waits to be published, the other in
        // the source: nothing is accepted before the writer asks.
        wait_for_outlet(&executor, |state| holding(state, 0, 1));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        std::thread::scope(|threads| {
            let (locked, acquired) = mpsc::channel();
            let observed = &outlet;
            let hold = threads.spawn(move || {
                let _held = lock(&lower);
                locked.send(()).unwrap();
                // Release the queued lower reader only after the production
                // retirement path has cancelled this exact Open generation.
                assert!(generation.unary_cancellation().wait_timeout(TIMEOUT));
                assert!(
                    !lock(&observed.state).finished,
                    "producer abandoned a queued read"
                );
            });
            acquired.recv_timeout(TIMEOUT).unwrap();
            assert_writer_rows(&mut executor, 1..=5, 5);
            // The writer's next chunk takes the first page's other 27 rows
            // and the second page's first 5, so the second page is accepted
            // and the sink reads again.
            assert_writer_values(&mut executor, (6..=32).chain(257..=261), 32);
            // Refill submits lower first. Entry into the upper native call
            // proves lower was already submitted while its mutex was held.
            let active = reads
                .recv_timeout(TIMEOUT)
                .expect("upper range did not refill");
            assert_eq!(active.range, second.range);
            assert_eq!(lock(&outlet.state).accepted, 2);
            match stop {
                RetireRead::PeerFailure => {
                    active.end.send(ReadEnd::StorageError).unwrap();
                    wait_for_outlet(&executor, |state| state.finished);
                    // The accepted rows go before the failure.
                    assert_writer_rows(&mut executor, 262..=288, 32);
                    assert_writer_storage_error(&mut executor);
                }
                RetireRead::Close => {
                    active.end.send(ReadEnd::Cancel { release: None }).unwrap();
                    executor.close().unwrap();
                }
                RetireRead::WriterFailure => {
                    active.end.send(ReadEnd::Cancel { release: None }).unwrap();
                    let mut req = Chunk::new(&[FieldType::new(FieldTypeCode::LongLong)], 32, 32);
                    // Rows the outlet holds, so the writer writes (and fails)
                    // without waiting for more.
                    req.set_required_rows(1, 32);
                    let error =
                        crate::driver::DriverError::from(executor.next(&mut req).unwrap_err())
                            .to_mysql_error();
                    assert!(error.message.contains("output schema mismatch"));
                }
                RetireRead::Kill => {
                    active.end.send(ReadEnd::Cancel { release: None }).unwrap();
                    parent
                        .sql_killer()
                        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
                    let mut req = executor.new_chunk();
                    let error =
                        crate::driver::DriverError::from(executor.next(&mut req).unwrap_err())
                            .to_mysql_error();
                    assert_eq!(error.code, 1317);
                }
            }
            hold.join().unwrap();
        });
        if executor.runner.is_some() {
            executor.close().unwrap();
        }
        if !matches!(stop, RetireRead::PeerFailure) {
            assert!(stopped.recv_timeout(TIMEOUT).unwrap());
        }
        let state = lock(&outlet.state);
        assert!(state.finished && state.closed);
        assert!(state.page.is_none() && state.remainder.is_none() && state.queue.is_empty());
        assert_eq!(
            calls.load(Ordering::Relaxed),
            1,
            "late native Next after {stop:?}"
        );
        assert!(matches!(reads.try_recv(), Err(mpsc::TryRecvError::Empty)));
    }
}

#[test]
fn push_range_refill_is_bounded_while_writer_is_parked() {
    let BlockedReader {
        mut executor,
        reads,
        ..
    } = blocking_reader();
    executor.open().unwrap();
    let [lower, upper] = overlapping_ranges(&reads);
    lower.end.send(ReadEnd::Page(rows_from(0, true))).unwrap();
    upper.end.send(ReadEnd::Page(rows_from(32, true))).unwrap();
    // One page from each range is read and nothing is accepted before the
    // writer asks: one publish waits. Neither reader can run ahead.
    wait_for_outlet(&executor, |state| holding(state, 0, 1));
    assert!(matches!(reads.try_recv(), Err(mpsc::TryRecvError::Empty)));
    // The writer's 32 rows are one page: the other still waits, and no range
    // reads again until a writer asks for its rows.
    assert_writer_rows(&mut executor, 1..=32, 32);
    wait_for_outlet(&executor, |state| holding(state, 1, 1));
    assert!(matches!(reads.try_recv(), Err(mpsc::TryRecvError::Empty)));
    assert_writer_rows(&mut executor, 33..=64, 32);
    let [lower, upper] = overlapping_ranges(&reads);
    lower.end.send(ReadEnd::Eof).unwrap();
    upper.end.send(ReadEnd::Page(rows_from(64, true))).unwrap();
    wait_for_outlet(&executor, |state| holding(state, 2, 1));
    assert!(matches!(reads.try_recv(), Err(mpsc::TryRecvError::Empty)));
    assert_writer_rows(&mut executor, 65..=96, 32);
    let last = reads.recv_timeout(TIMEOUT).expect("surviving range refill");
    assert_eq!(last.range, upper.range);
    last.end.send(ReadEnd::Eof).unwrap();
    let mut req = executor.new_chunk();
    executor.next(&mut req).unwrap();
    assert_eq!(req.num_rows(), 0);
    assert!(matches!(reads.try_recv(), Err(mpsc::TryRecvError::Empty)));
    executor.close().unwrap();
}

#[test]
fn push_range_failed_refill_preserves_earlier_handoffs() {
    let BlockedReader {
        mut executor,
        reads,
        ..
    } = blocking_reader();
    executor.open().unwrap();
    let [lower, upper] = overlapping_ranges(&reads);
    lower.end.send(ReadEnd::Page(rows_from(0, true))).unwrap();
    upper.end.send(ReadEnd::Page(rows_from(32, true))).unwrap();
    assert_writer_rows(&mut executor, 1..=5, 5);
    // The writer's next chunk runs into the second page, which is accepted,
    // and the sink reads again.
    assert_writer_values(&mut executor, (6..=32).chain(33..=37), 32);
    let [lower, upper] = overlapping_ranges(&reads);
    lower.end.send(ReadEnd::Page(rows_from(64, true))).unwrap();
    upper.end.send(ReadEnd::StorageError).unwrap();
    wait_for_outlet(&executor, |state| state.finished);
    // Drain the rest of the second accepted page. The next refill never
    // published even its successful range's rows.
    assert_writer_rows(&mut executor, 38..=64, 32);
    assert_writer_storage_error(&mut executor);
    executor.close().unwrap();
}

// Push the next real coprocessor result (or its terminal storage error)
// only when the test releases it. Dropping the sender supplies native EOF.
type CopStep = Result<QueryResultSubset, QueryResponseError>;

#[derive(Debug, Clone)]
struct ScriptedCop(Arc<Mutex<mpsc::Receiver<CopStep>>>);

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

// Records, for each native call, the test's phase, whether the calling thread
// was in the trace subject, and the thread.
type SubjectCalls = Arc<Mutex<Vec<(&'static str, bool, std::thread::ThreadId)>>>;

#[derive(Debug, Clone)]
struct SubjectCop {
    cop: ScriptedCop,
    phase: Arc<Mutex<&'static str>>,
    calls: Arc<Mutex<Vec<(&'static str, bool, std::thread::ThreadId)>>>,
}

impl SubjectCop {
    fn record(&self) {
        let phase = *lock(&self.phase);
        lock(&self.calls).push((
            phase,
            super::row_executor_trace::enabled(),
            std::thread::current().id(),
        ));
    }
}

impl Client for SubjectCop {
    fn send(&self, _: &TransportRequest) -> Box<dyn Response + Send> {
        self.record();
        Box::new(self.clone())
    }

    fn is_request_type_supported(&self, _: i64, _: i64) -> bool {
        true
    }
}

impl Response for SubjectCop {
    fn next(&mut self) -> Result<Option<QueryResultSubset>, QueryResponseError> {
        self.record();
        self.cop.next()
    }

    fn close(&mut self) -> Result<(), QueryResponseError> {
        self.record();
        self.cop.close()
    }
}

// A push's Open and Next run in its statement's trace subject, as
// the push decided when it opened, whatever scope its writer is in: the
// native calls they make on the writer, its inline steps' among them, are
// in the subject exactly when the statement belongs to the subject session.
#[test]
fn a_push_runs_in_its_statements_subject_on_any_writer() {
    // Every native call runs in its statement's subject, whatever the
    // subject of the thread that makes it: the writer's (set opposite here)
    // or a lane's. Round one leaves every queued step to the writer
    // (`run_steps_on_writer`), so `next`'s native calls run on it. Round two
    // lets the lanes and the pool take steps: a busy host may give them all
    // of `next`'s calls, so only the subject is checked there.
    let session = crate::SessionMemory::new(1 << 30, tidb_vardef::OomAction::Cancel, 1);
    let _observed = super::row_executor_trace::test_session_subject(&session);
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            super::host_run::run_steps_on_writer(false);
        }
    }
    let _reset = Reset;
    for (statement, subject, on_writer_only) in [
        (session.statement(), true, true),
        (crate::StatementMemory::default(), false, true),
        (session.statement(), true, false),
        (crate::StatementMemory::default(), false, false),
    ] {
        super::host_run::run_steps_on_writer(on_writer_only);
        let (steps, reads) = mpsc::channel();
        let phase = Arc::new(Mutex::new("build"));
        let calls: SubjectCalls = Arc::default();
        let cop = SubjectCop {
            cop: ScriptedCop(Arc::new(Mutex::new(reads))),
            phase: phase.clone(),
            calls: calls.clone(),
        };
        let (mut executor, _parent) = reader_for_statement(Arc::new(cop), false, statement);
        let _writer = super::row_executor_trace::test_subject(!subject);
        steps.send(Ok(rows_from(0, true))).unwrap();
        drop(steps);
        *lock(&phase) = "open";
        executor.open().unwrap();
        *lock(&phase) = "next";
        assert_writer_rows(&mut executor, 1..=32, 32);
        let mut req = executor.new_chunk();
        executor.next(&mut req).unwrap();
        assert_eq!(req.num_rows(), 0);
        *lock(&phase) = "close";
        executor.close().unwrap();
        let writer = std::thread::current().id();
        let calls = lock(&calls).clone();
        let on_writer: Vec<_> = calls.iter().filter(|call| call.2 == writer).collect();
        // Open reads on the writer. Close makes no native call once the
        // reader is at its end.
        let phases: &[&str] = if on_writer_only {
            &["open", "next"]
        } else {
            &["open"]
        };
        for phase in phases {
            assert!(
                on_writer.iter().any(|call| call.0 == *phase),
                "subject {subject}: no native call on the writer in {phase}: {calls:?}"
            );
        }
        if on_writer_only {
            assert!(
                calls.iter().all(|call| call.2 == writer),
                "subject {subject}: a native call off the writer: {calls:?}"
            );
        }
        assert!(
            calls.iter().all(|call| call.1 == subject),
            "subject {subject}: {calls:?}"
        );
    }
}

fn scripted_reader() -> (Box<SqlPush>, crate::StatementMemory, mpsc::Sender<CopStep>) {
    let (steps, reads) = mpsc::channel();
    let (executor, parent) = reader_for(Arc::new(ScriptedCop(Arc::new(Mutex::new(reads)))), false);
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

fn wait_for_outlet(executor: &SqlPush, predicate: impl Fn(&OutletState) -> bool) {
    let outlet = &executor.test_outlet();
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

fn assert_writer_rows(executor: &mut SqlPush, wanted: RangeInclusive<i64>, required: isize) {
    let mut req = executor.new_chunk();
    req.set_required_rows(required, executor.max_chunk_size());
    executor.next(&mut req).unwrap();
    let observed: Vec<_> = writer_rows(&req).collect();
    assert_eq!(observed, wanted.map(|b| (b, 1)).collect::<Vec<_>>());
}

fn assert_writer_values(
    executor: &mut SqlPush,
    wanted: impl IntoIterator<Item = i64>,
    required: isize,
) {
    let mut req = executor.new_chunk();
    req.set_required_rows(required, executor.max_chunk_size());
    executor.next(&mut req).unwrap();
    let observed: Vec<_> = writer_rows(&req).collect();
    assert_eq!(
        observed,
        wanted.into_iter().map(|b| (b, 1)).collect::<Vec<_>>()
    );
}

// A filled push outlet accepts a page only while its writer waits for more
// rows than are queued. Before a writer comes, each sink task holds its first
// page in a waiting publish and the producer gave its poll up.
fn holding(state: &OutletState, accepted: usize, publishers: usize) -> bool {
    state.parked && state.accepted == accepted && state.blocked.len() == publishers
}

fn assert_writer_storage_error(executor: &mut SqlPush) {
    let mut req = executor.new_chunk();
    let error =
        crate::driver::DriverError::from(executor.next(&mut req).unwrap_err()).to_mysql_error();
    assert_eq!(error.code, 1205);
    assert_eq!(error.message, "injected storage lock wait timeout");
    assert_eq!(req.num_rows(), 0);
}

#[test]
fn push_two_tasks_yield_one_full_outlet_and_resume_exact_rows() {
    let (mut long, _, input) = scripted_reader();
    long.dop = 2;
    for start in [0, 32, 64, 96] {
        input.send(Ok(rows_from(start, true))).unwrap();
    }
    drop(input);
    long.open().unwrap();
    // The tasks read as from the first Next, the writer away.
    long.start_reads();
    // Both BP tasks wait in the outlet sink with a page each, nothing is
    // accepted before the writer asks, and the run's one producer gave its
    // poll up: no pool worker waits for the writer.
    let both_parked = |state: &OutletState| {
        holding(state, 0, 2) && state.queue.is_empty() && state.retired_producers == 0
    };
    wait_for_outlet(&long, both_parked);
    let outlet = long.test_outlet().clone();

    // This is another native TableReader and BP group, using the same
    // worker_pool::enqueue_public through HostTask, with an independent outlet.
    let (mut short, _, input) = scripted_reader();
    short.projection_id = 4;
    input.send(Ok(rows_in(900..901, true))).unwrap();
    drop(input);
    short.open().unwrap();
    wait_for_outlet(&short, |state| holding(state, 0, 1));
    let mut output = short.new_chunk();
    short.next(&mut output).unwrap();
    let short_rows: Vec<_> = writer_rows(&output).collect();
    assert_eq!(short_rows, [(901, 1)]);
    wait_for_outlet(&short, |state| {
        state.finished && state.retired_producers == 1
    });
    short.next(&mut output).unwrap();
    assert_eq!(output.num_rows(), 0);
    short.close().unwrap();
    let held = {
        let state = lock(&outlet.state);
        assert!(both_parked(&state));
        serde_json::json!({
            "fill": state.fill,
            "accepted": state.accepted,
            "queued_rows": state.queued_rows,
            "blocked_publishers": state.blocked.len(),
            "parked": state.parked,
            "retired_producers": state.retired_producers,
            "short_result": short_rows,
            "short_eof": true,
        })
    };

    let mut rows = Vec::new();
    let mut pages = Vec::new();
    let mut output = long.new_chunk();
    loop {
        long.next(&mut output).unwrap();
        if output.num_rows() == 0 {
            break;
        }
        pages.push(output.num_rows());
        rows.extend(writer_rows(&output));
    }
    let mut ordered = rows.clone();
    // DOP2 has no ORDER BY promise. Compare every pair and its multiplicity.
    ordered.sort_unstable();
    assert_eq!(ordered, (1..=128).map(|b| (b, 1)).collect::<Vec<_>>());
    {
        let state = lock(&outlet.state);
        assert!(state.finished && state.error.is_none());
        assert_eq!(state.retired_producers, 1);
        assert_eq!(state.accepted, 4);
        assert_eq!(pages, [32; 4]);
        assert!(state.blocked.is_empty() && state.queue.is_empty());
    }
    long.close().unwrap();
    println!(
        "TiForth Slow Client {}",
        serde_json::json!({"scenario": "resume", "held": held, "pages": pages, "rows": rows, "retired_producers": 1}),
    );
}

#[test]
fn push_two_tasks_kill_full_outlet_joins_native_pending_read() {
    let BlockedReader {
        mut executor,
        parent,
        reads,
        stopped,
    } = blocking_reader_for(false);
    let sibling = parent.coprocessor_request_cancellation();
    executor.dop = 2;
    executor.open().unwrap();
    executor.start_reads();
    for start in [0, 32] {
        let read = reads.recv_timeout(TIMEOUT).expect("native input read");
        assert_eq!(read.start_ts, SNAPSHOT_TS);
        read.end
            .send(ReadEnd::Page(rows_from(start, true)))
            .unwrap();
    }
    // Each task holds a page; the writer's 32 rows accept one of them. Then
    // one task is publishing the other page and its peer is actually inside
    // the transport's next read.
    wait_for_outlet(&executor, |state| holding(state, 0, 2));
    let mut taken = executor.new_chunk();
    executor.next(&mut taken).unwrap();
    let taken: Vec<_> = writer_rows(&taken).map(|(b, _)| b).collect();
    assert!(taken == (1..=32).collect::<Vec<_>>() || taken == (33..=64).collect::<Vec<_>>());
    let pending = reads.recv_timeout(TIMEOUT).expect("third native read");
    let (release, held) = mpsc::channel();
    pending
        .end
        .send(ReadEnd::Cancel {
            release: Some(held),
        })
        .unwrap();
    wait_for_outlet(&executor, |state| {
        holding(state, 1, 1) && state.queue.is_empty() && state.retired_producers == 0
    });
    assert!(!pending.request.is_cancelled());
    let outlet = executor.test_outlet().clone();
    parent
        .sql_killer()
        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
    assert!(stopped.recv_timeout(TIMEOUT).expect("native read saw KILL"));
    assert!(pending.request.is_cancelled());
    assert!(!sibling.is_cancelled());
    // Hold the read after it has seen cancellation. The blocked sink's task
    // has stopped, and the run must still wait for its reading peer.
    wait_for_outlet(&executor, |state| state.closed && state.blocked.is_empty());
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert!(
        !lock(&outlet.state).finished,
        "the run ended during a native read"
    );
    {
        let state = lock(&outlet.state);
        assert_eq!(state.accepted, 1);
        assert!(state.blocked.is_empty() && state.queue.is_empty());
    }
    release.send(()).unwrap();
    wait_for_outlet(&executor, |state| {
        state.finished && state.retired_producers == 1
    });
    let mut output = executor.new_chunk();
    let error =
        crate::driver::DriverError::from(executor.next(&mut output).unwrap_err()).to_mysql_error();
    assert_eq!(error.code, 1317);
    assert_eq!(output.num_rows(), 0);
    assert!(matches!(reads.try_recv(), Err(mpsc::TryRecvError::Empty)));
    executor.close().unwrap();
    assert!(!sibling.is_cancelled());
    println!(
        "TiForth Slow Client {}",
        serde_json::json!({
            "scenario": "cancel",
            "fill": 32,
            "rows_before_kill": taken.len(),
            "accepted_before_kill": 1,
            "blocked_publishers_before_kill": 1,
            "pending_read_ordinal": 3,
            "pending_read_thread": pending.thread,
            "native_read_cancellation": pending.request.is_cancelled(),
            "retired_while_read_held": 0,
            "retired_after_read_release": 1,
            "rows_after_kill": output.num_rows(),
            "mysql_error": error.code,
            "unrelated_cancelled": sibling.is_cancelled(),
        }),
    );
}

#[test]
fn push_two_tasks_failed_refill_wakes_parked_peer_and_drains_accepted_page() {
    let (mut executor, _, steps) = scripted_reader();
    executor.dop = 2;
    for start in [0, 32] {
        steps.send(Ok(rows_from(start, true))).unwrap();
    }
    executor.open().unwrap();
    executor.start_reads();
    wait_for_outlet(&executor, |state| holding(state, 0, 2));
    // The writer's 5 rows accept either task's page. Keep what the writer
    // was promised: the rest of that page.
    let mut req = executor.new_chunk();
    req.set_required_rows(5, executor.max_chunk_size());
    executor.next(&mut req).unwrap();
    let first = writer_rows(&req).next().unwrap().0;
    assert!(matches!(first, 1 | 33));
    assert_eq!(
        writer_rows(&req).collect::<Vec<_>>(),
        (first..=first + 4).map(|b| (b, 1)).collect::<Vec<_>>()
    );
    steps.send(Err(storage_failure())).unwrap();
    wait_for_outlet(&executor, |state| state.finished);
    {
        let state = lock(&executor.test_outlet().state);
        assert_eq!(
            state.accepted, 1,
            "a late publish followed the storage failure"
        );
        assert!(state.blocked.is_empty() && !state.closed);
    }
    assert_writer_rows(&mut executor, first + 5..=first + 31, 32);
    assert_writer_storage_error(&mut executor);
    executor.close().unwrap();
}

#[test]
fn push_two_tasks_join_active_range_before_storage_error_or_kill() {
    for kill in [false, true] {
        let BlockedReader {
            mut executor,
            parent,
            reads,
            stopped,
        } = blocking_reader();
        executor.dop = 2;
        executor.open().unwrap();
        executor.start_reads();
        let [first, second] = overlapping_ranges(&reads);
        let (release, held) = mpsc::channel();
        second
            .end
            .send(ReadEnd::Cancel {
                release: Some(held),
            })
            .unwrap();
        if kill {
            first.end.send(ReadEnd::Cancel { release: None }).unwrap();
            parent
                .sql_killer()
                .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
            assert!(stopped.recv_timeout(STATE_WAIT).unwrap());
        } else {
            first.end.send(ReadEnd::StorageError).unwrap();
        }
        assert!(stopped.recv_timeout(STATE_WAIT).unwrap());
        // The other BP task is waiting for the source mutex. Even after
        // cancellation, the task that owns the refill must await its I/O.
        assert!(!lock(&executor.test_outlet().state).finished);
        release.send(()).unwrap();
        wait_for_outlet(&executor, |state| state.finished);
        if kill {
            let mut req = executor.new_chunk();
            let error = crate::driver::DriverError::from(executor.next(&mut req).unwrap_err())
                .to_mysql_error();
            assert_eq!(error.code, 1317);
        } else {
            assert_writer_storage_error(&mut executor);
        }
        assert!(matches!(reads.try_recv(), Err(mpsc::TryRecvError::Empty)));
        executor.close().unwrap();
    }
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
fn push_two_tasks_peer_cancellation_cannot_replace_original_bp_error() {
    let (mut executor, _, _) = scripted_reader();
    executor.dop = 2;
    let statement = executor.statement.clone();
    let memory = tidb_tiforth_statement::bind(&statement).unwrap();
    // The Selection's own error for an input without its column.
    let (selection, _, _, _) = executor.fragment(&memory, Arc::default()).unwrap();
    let invalid = Arc::new(RecordBatch::new_empty(Arc::new(ArrowSchema::empty())));
    let error = selection
        .pipe(
            &host_run::context::<TiForthTypes>(),
            0,
            Some(tiforth_operator::Batch::all(invalid)),
        )
        .err()
        .expect("the catalog pipe must reject a missing input column");
    let expected = crate::driver::DriverError::from(window::diagnostic_error(&statement, error))
        .to_mysql_error();
    // Either task may fail first; its peer is cancelled inside BP.
    for _ in 0..20 {
        let (selection, projection, _, _) = executor.fragment(&memory, Arc::default()).unwrap();
        let progress = PushProgress::default();
        let pipes = stages::pipes(selection, projection, None, &progress, 2);
        let mut run = host_run::StatementRound::open_with(
            &statement,
            3,
            host_run::RunOptions {
                on_demand: false,
                quiet: true,
                report_help: false,
                step_events: false,
                fill: 0,
            },
            host_run::RunReport {
                tasks: 2,
                progress,
                ..Default::default()
            },
        );
        let host = run.host("tidb-tiforth-reader", 1);
        let reader: Arc<Mutex<dyn host_run::NativeRead>> = Arc::new(Mutex::new(InvalidPages));
        let input = host.input::<TiForthTypes>("host reader", reader);
        let sink = host.statement_outlet::<TiForthTypes>(2);
        let scope = statement.clone();
        run.spawn(async move {
            let pipeline = broken_pipeline::Pipeline::new(
                "catalog Selection and Projection",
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
fn push_two_tasks_native_read_error_wins_over_running_peer_cancellation() {
    // Two BP tasks: one is inside a pipe when the other's native read fails.
    // The run stops while that callback still runs; once it returns, BP
    // cancels it. The statement must report the native error, not the
    // cancellation and not BP's "TiDB native input failed".
    let (executor, _, _) = scripted_reader();
    let statement = executor.statement.clone();
    let memory = tidb_tiforth_statement::bind(&statement).unwrap();
    let expected = crate::driver::DriverError::from(native_failure()).to_mysql_error();
    for _ in 0..10 {
        let (selection, projection, schema, _) =
            executor.fragment(&memory, Arc::default()).unwrap();
        let progress = PushProgress::default();
        let mut pipes = stages::pipes(selection, projection, None, &progress, 2);
        let (entered, running) = mpsc::channel();
        let (release, held) = mpsc::channel();
        pipes.insert(
            0,
            Arc::new(HoldFirstPage {
                entered: Mutex::new(Some(entered)),
                release: Mutex::new(Some(held)),
            }),
        );
        let mut run = host_run::StatementRound::open_with(
            &statement,
            3,
            host_run::RunOptions {
                on_demand: false,
                quiet: true,
                report_help: false,
                step_events: false,
                fill: 0,
            },
            host_run::RunReport {
                tasks: 2,
                progress,
                ..Default::default()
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
                "catalog Selection and Projection",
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

/// Native pages of four rows: 0..4, 4..8, 8..12, counting its reads.
struct FourRowPages {
    next: i64,
    reads: Arc<AtomicUsize>,
}

impl FourRowPages {
    fn new() -> (Self, Arc<AtomicUsize>) {
        let reads = Arc::new(AtomicUsize::new(0));
        let pages = Self {
            next: 0,
            reads: reads.clone(),
        };
        (pages, reads)
    }
}

impl host_run::NativeRead for FourRowPages {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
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

/// A Selection that emits each input as two contiguous runs, as the catalog
/// filter does for a sparse mask.
#[derive(Default)]
struct TwoRuns(Mutex<Option<Batch>>);

impl broken_pipeline::PipeOperator<TiForthTypes> for TwoRuns {
    fn name(&self) -> &str {
        "two runs"
    }

    fn pipe(
        &self,
        _: &broken_pipeline::TaskContext<TiForthTypes>,
        _: broken_pipeline::TaskId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        Ok(match input {
            Some(page) => {
                let narrow = |offset, len| page.narrow(offset, len).expect("a run of the input");
                let half = page.len() / 2;
                *lock(&self.0) = Some(narrow(half, page.len() - half));
                OpOutput::SourcePipeHasMore(narrow(0, half))
            }
            None => OpOutput::PipeEven(lock(&self.0).take().expect("a pending run")),
        })
    }
}

struct PassThrough;

impl broken_pipeline::PipeOperator<TiForthTypes> for PassThrough {
    fn name(&self) -> &str {
        "pass through"
    }

    fn pipe(
        &self,
        _: &broken_pipeline::TaskContext<TiForthTypes>,
        _: broken_pipeline::TaskId,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        Ok(OpOutput::PipeEven(input.expect("an input page")))
    }
}

#[test]
fn push_limit_filled_inside_an_input_ends_the_task_without_its_next_run() {
    // LIMIT 5 over runs of 2 rows: the third run fills it inside the second
    // input. The task ends there, as the push driver stopped after the page
    // that filled the LIMIT: no Selection run after it, no empty page for the
    // writer (an empty chunk ends the statement), and the done counts stop at
    // that run.
    let (executor, _, _) = scripted_reader();
    let statement = executor.statement.clone();
    let progress = PushProgress::default();
    let limit = NonZeroUsize::new(5);
    let pipes = stages::pipes(
        Arc::new(TwoRuns::default()),
        Arc::new(PassThrough),
        limit,
        &progress,
        1,
    );
    let mut run = host_run::StatementRound::open_with(
        &statement,
        3,
        host_run::RunOptions {
            on_demand: false,
            quiet: true,
            report_help: false,
            step_events: false,
            fill: 0,
        },
        host_run::RunReport {
            tasks: 1,
            progress: progress.clone(),
            ..Default::default()
        },
    );
    let host = run.host("tidb-tiforth-reader", 1);
    let (pages, reads) = FourRowPages::new();
    let reader: Arc<Mutex<dyn host_run::NativeRead>> = Arc::new(Mutex::new(pages));
    let input: broken_pipeline::SharedSourceOp<TiForthTypes> = Arc::new(stages::PushInput {
        input: host.input::<TiForthTypes>("host reader", reader),
        progress: progress.clone(),
        limit,
    });
    let sink = host.statement_outlet::<TiForthTypes>(1);
    let scope = statement.clone();
    run.spawn(async move {
        let pipeline = broken_pipeline::Pipeline::new(
            "catalog Selection and Projection",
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
    let mut pages = Vec::new();
    while let Some((page, rows)) = run.take(1024).unwrap() {
        let column = page
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        pages.push(rows.map(|row| column.value(row)).collect::<Vec<_>>());
    }
    assert_eq!(pages, [vec![0, 1], vec![2, 3], vec![4]]);
    // The push driver read the input that filled the LIMIT and no more.
    assert_eq!(
        reads.load(Ordering::SeqCst),
        2,
        "a native read after the LIMIT was filled"
    );
    assert_eq!(
        progress.snapshot(),
        (
            StageCounts {
                filter_batches: 2,
                input_rows: 8,
                kept_rows: 6,
                projection_batches: 3,
                projected_rows: 5,
            },
            Some(5),
        )
    );
    let state = lock(&run.outlet().state);
    assert!(state.finished && state.error.is_none() && !state.closed);
}

// A proof run (TIFORTH_EXPERIMENT_SQL_PUSH_PROOF) holds the first page until
// a pool poll has parked the producer. Its writer waits without running the
// run's steps, so the producer must be queued to the host pool: a writer
// counted as a helper left it unpolled.
fn proof_run(proof: Proof) -> Result<Vec<Vec<i64>>, ExecError> {
    let (executor, _, _) = scripted_reader();
    let statement = executor.statement.clone();
    let progress = PushProgress::default();
    let pipes = stages::pipes(
        Arc::new(PassThrough),
        Arc::new(PassThrough),
        None,
        &progress,
        1,
    );
    let mut run = host_run::StatementRound::open_with(
        &statement,
        3,
        host_run::RunOptions {
            on_demand: false,
            quiet: true,
            report_help: false,
            step_events: false,
            fill: 0,
        },
        host_run::RunReport {
            tasks: 1,
            progress,
            proof,
            ..Default::default()
        },
    );
    let host = run.host("tidb-tiforth-reader", 1);
    let reader: Arc<Mutex<dyn host_run::NativeRead>> = Arc::new(Mutex::new(FourRowPages::new().0));
    let input = host.input::<TiForthTypes>("host reader", reader);
    let sink = host.statement_outlet::<TiForthTypes>(1);
    let scope = statement.clone();
    run.spawn(async move {
        let pipeline = broken_pipeline::Pipeline::new(
            "catalog Selection and Projection",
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
    let mut pages = Vec::new();
    while let Some((page, rows)) = run.take(1024)? {
        let column = page
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        pages.push(rows.map(|row| column.value(row)).collect::<Vec<_>>());
    }
    Ok(pages)
}

fn proof_run_in_time(proof: Proof) -> Result<Vec<Vec<i64>>, ExecError> {
    let (sender, result) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(proof_run(proof));
    });
    result
        .recv_timeout(TIMEOUT)
        .expect("the proof run's writer waited for a producer nobody polls")
}

#[test]
fn a_pause_first_run_parks_its_producer_and_delivers_every_page() {
    for _ in 0..10 {
        let pages = proof_run_in_time(Proof::PauseFirst).unwrap();
        assert_eq!(
            pages,
            [vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9, 10, 11]]
        );
    }
}

#[test]
fn a_fail_first_run_parks_its_producer_and_fails_the_writer() {
    for _ in 0..10 {
        let error = proof_run_in_time(Proof::FailFirst).unwrap_err();
        assert!(
            format!("{error:?}").contains("injected TiForth push writer failure"),
            "{error:?}"
        );
    }
}

// An on-demand writer that, after a close, waits for a running step to
// return takes no work in that wait, so it is not counted as an idle
// waiting thread: a step queued meanwhile gets a lane pull at once instead
// of waiting for the writer to return.
#[test]
fn an_on_demand_writer_waiting_for_a_running_step_leaves_queued_steps_to_the_lanes() {
    for _ in 0..10 {
        let outlet = Arc::new(Outlet::new(3, Proof::Off, Arc::default()).on_demand());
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
        let writer =
            std::thread::spawn(move || matches!(writer_outlet.take(1, &mut Proof::Off), Ok(None)));
        while lock(&outlet.state).help.as_ref().unwrap().waiting == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        let (second_started, second) = mpsc::channel();
        let missing = outlet.queue_step(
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
    let mut run = host_run::StatementRound::open_with(
        &statement,
        3,
        host_run::RunOptions {
            on_demand,
            quiet: false,
            report_help: false,
            step_events: false,
            fill: 0,
        },
        host_run::RunReport {
            tasks: 1,
            ..Default::default()
        },
    );
    let host = run.host("tidb-tiforth-reader", 1);
    let (pages, _) = FourRowPages::new();
    let reader: Arc<Mutex<dyn host_run::NativeRead>> = Arc::new(Mutex::new(pages));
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

/// Six native pages that log each delivery, as `RangeRead` traces its
/// `deliver` line inside the native read.
struct LoggedPages {
    next: i64,
    log: Arc<Mutex<Vec<String>>>,
}

impl host_run::NativeRead for LoggedPages {
    fn read(&mut self) -> Result<Option<Page>, ExecError> {
        if self.next == 6 {
            return Ok(None);
        }
        self.next += 1;
        lock(&self.log).push(format!("deliver rows={}", self.next));
        let values = (0..self.next).collect::<Vec<_>>();
        Ok(Some(Arc::new(
            RecordBatch::try_from_iter([("a", Arc::new(Int64Array::from(values)) as ArrayRef)])
                .unwrap(),
        )))
    }
}

#[test]
fn push_two_tasks_report_each_input_with_its_native_delivery() {
    // The push driver read, traced the delivery and counted the input under
    // its source lock, so each `input` line follows its `deliver` line with
    // nothing between them. Two tasks request reads at once here.
    let (executor, _, _) = scripted_reader();
    let statement = executor.statement.clone();
    for _ in 0..20 {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut run = host_run::StatementRound::open_with(
            &statement,
            3,
            host_run::RunOptions {
                on_demand: false,
                quiet: true,
                report_help: false,
                step_events: false,
                fill: 0,
            },
            host_run::RunReport {
                tasks: 2,
                ..Default::default()
            },
        );
        let host = run.host("tidb-tiforth-reader", 1);
        let reader: Arc<Mutex<dyn host_run::NativeRead>> = Arc::new(Mutex::new(LoggedPages {
            next: 0,
            log: log.clone(),
        }));
        let pulls = log.clone();
        let pulled: Arc<dyn Fn(usize) + Send + Sync> =
            Arc::new(move |rows| lock(&pulls).push(format!("input rows={rows}")));
        let input = host.input_with_pulls::<TiForthTypes>("host reader", reader, Some(pulled));
        let pipes: Vec<broken_pipeline::SharedPipeOp<TiForthTypes>> = vec![Arc::new(PassThrough)];
        let sink = host.statement_outlet::<TiForthTypes>(2);
        let scope = statement.clone();
        run.spawn(async move {
            let pipeline = broken_pipeline::Pipeline::new(
                "logged inputs",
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
        let mut rows = 0;
        while let Some((_, range)) = run.take(1024).unwrap() {
            rows += range.len();
        }
        assert_eq!(rows, 21);
        drop(run);
        let log = lock(&log).clone();
        let (pages, ends) = log.split_at(12);
        for pair in pages.chunks(2) {
            let rows = pair[0].strip_prefix("deliver ").expect("a delivery first");
            assert_eq!(pair[1], format!("input {rows}"), "{log:?}");
        }
        // Each task reports the end it takes.
        assert_eq!(ends, ["input rows=0", "input rows=0"], "{log:?}");
    }
}

#[test]
fn push_storage_error_before_first_page_is_not_eof() {
    let (mut executor, _, steps) = scripted_reader();
    steps.send(Err(storage_failure())).unwrap();
    executor.open().unwrap();
    wait_for_outlet(&executor, |state| state.finished && state.accepted == 0);
    assert_writer_storage_error(&mut executor);
    executor.close().unwrap();
}

#[test]
fn push_published_page_precedes_storage_error_for_delayed_writer() {
    let (mut executor, _, steps) = scripted_reader();
    steps.send(Ok(rows_in(0..5, true))).unwrap();
    steps.send(Ok(rows_from(32, false))).unwrap();
    steps.send(Err(storage_failure())).unwrap();
    executor.open().unwrap();
    // The writer comes after the first page waits to be published. Its 5
    // rows are short of the chunk, so the run reads on and fails; the
    // accepted rows still go before the failure.
    wait_for_outlet(&executor, |state| holding(state, 0, 1));
    assert_writer_rows(&mut executor, 1..=5, 32);
    assert_writer_storage_error(&mut executor);
    executor.close().unwrap();
}

#[test]
fn push_partial_writer_drains_accepted_remainder_before_storage_error() {
    let (mut executor, _, steps) = scripted_reader();
    steps.send(Ok(rows_from(0, true))).unwrap();
    executor.open().unwrap();
    assert_writer_rows(&mut executor, 1..=5, 5);
    steps.send(Ok(rows_from(32, false))).unwrap();
    steps.send(Err(storage_failure())).unwrap();
    wait_for_outlet(&executor, |state| state.finished && state.accepted == 1);
    assert_writer_rows(&mut executor, 6..=12, 7);
    assert_writer_rows(&mut executor, 13..=32, 32);
    assert_writer_storage_error(&mut executor);
    executor.close().unwrap();
}

fn parked_partial_writer() -> (Box<SqlPush>, crate::StatementMemory, mpsc::Sender<CopStep>) {
    let (mut executor, parent, steps) = scripted_reader();
    for start in [0, 32] {
        steps.send(Ok(rows_from(start, true))).unwrap();
    }
    executor.open().unwrap();
    assert_writer_rows(&mut executor, 1..=7, 7);
    // The first page's other 25 rows stay queued; the second page waits to
    // be published.
    wait_for_outlet(&executor, |state| {
        holding(state, 1, 1) && state.queue.len() == 1 && state.queued_rows == 25
    });
    (executor, parent, steps)
}

#[test]
fn push_writer_error_discards_pending_page_and_partial_remainder() {
    let (mut executor, _, _steps) = parked_partial_writer();
    let wrong_shape = [FieldType::new(FieldTypeCode::LongLong)];
    let mut req = Chunk::new(&wrong_shape, 32, 32);
    req.set_required_rows(1, 32);
    let error =
        crate::driver::DriverError::from(executor.next(&mut req).unwrap_err()).to_mysql_error();
    assert!(error.message.contains("output schema mismatch"));
    wait_for_outlet(&executor, |state| {
        state.finished && state.closed && state.queue.is_empty() && state.queued_rows == 0
    });
    let mut req = executor.new_chunk();
    let next =
        crate::driver::DriverError::from(executor.next(&mut req).unwrap_err()).to_mysql_error();
    assert_eq!(next, error);
    executor.close().unwrap();
}

#[test]
fn push_kill_discards_parked_page_and_writer_remainder_before_next() {
    let (mut executor, parent, steps) = parked_partial_writer();
    let sibling = parent.coprocessor_request_cancellation();
    let retained = {
        let state = lock(&executor.test_outlet().state);
        [Arc::downgrade(state.queue.front().unwrap())]
    };
    let killer = parent.sql_killer().clone();
    std::thread::scope(|threads| {
        let (sent, returned) = mpsc::channel();
        // A quota action signals while this accounting lock is still held.
        // Holding it on a second thread makes a reentrant release a bounded
        // failure: it can complete after the assertion's deadline.
        let result = parent.tiforth_account().with_tracker(|_| {
            threads.spawn(move || {
                killer.send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
                let _ = sent.send(());
            });
            returned.recv_timeout(TIMEOUT)
        });
        result.expect("KILL waited for the TiForth accounting lock");
    });
    // Only the scoped notification can wake the blocked second publish here.
    wait_for_outlet(&executor, |state| {
        state.finished && state.closed && !state.releasing_killed_pages
    });
    assert!(retained.iter().all(|page| page.upgrade().is_none()));
    assert!(!sibling.is_cancelled());
    // The interrupted Open keeps its own terminal even after the killer
    // rotates to the session's next generation.
    parent.sql_killer().reset();
    let mut req = executor.new_chunk();
    let error =
        crate::driver::DriverError::from(executor.next(&mut req).unwrap_err()).to_mysql_error();
    assert_eq!(error.code, 1317);
    assert_eq!(req.num_rows(), 0);
    steps.send(Ok(rows_from(100, true))).unwrap();
    drop(steps);
    executor.open().unwrap();
    assert_writer_rows(&mut executor, 101..=132, 32);
    executor.next(&mut req).unwrap();
    assert_eq!(req.num_rows(), 0);
    executor.close().unwrap();
}

#[test]
fn push_worker_restores_even_initially_matching_labels() {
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
    Arc::new(Outlet::new(3, Proof::Off, Arc::default()))
}

// Queues a step of the run and, unless `starved`, hands one pull to the host
// pool (CPU) or to `lane` (I/O), as the partition route's dispatch does.
fn dispatch_helped(outlet: &Arc<Outlet>, lane: &LanePool, io: bool, starved: bool, step: Step) {
    outlet.queue_step(io, step);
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
fn push_helped_steps_run_exactly_once_on_the_waiter_or_the_pool() {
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
                            done.finish(1, StageCounts::default());
                        }
                    }),
                );
            }
            lane
        })
    };
    let mut proof = Proof::Off;
    assert!(outlet.take(1, &mut proof).unwrap().is_none());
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
fn push_helped_run_finishes_on_the_waiter_alone() {
    let outlet = helped_outlet();
    let lane = LanePool::new("tidb-tiforth-help-test", 1);
    let (complete, done) = mpsc::channel();
    let group = Arc::new(ProducerGroup {
        outlet: outlet.clone(),
        statement: crate::StatementMemory::default(),
        tasks: 1,
        join: Mutex::new(GroupJoin { remaining: 1 }),
        complete,
        progress: PushProgress::default(),
        meters: StageMeters::default(),
        input_cols: 0,
        output_cols: 0,
    });
    let ran_on = Arc::new(Mutex::new(Vec::new()));
    let (seen, producer_outlet) = (ran_on.clone(), outlet.clone());
    group.spawn(host_run::StepScope::capture(None, true), async move {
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
        let mut proof = Proof::Off;
        let _ = sender.send(waiter_outlet.take(1, &mut proof).map(|page| page.is_none()));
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
fn push_helped_runs_stress_no_lost_wake_and_no_concurrent_poll() {
    let lane = LanePool::new("tidb-tiforth-help-test", 2);
    let lane = Arc::new(lane);
    for round in 0..400 {
        let outlet = helped_outlet();
        let (complete, done) = mpsc::channel();
        let group = Arc::new(ProducerGroup {
            outlet: outlet.clone(),
            statement: crate::StatementMemory::default(),
            tasks: 1,
            join: Mutex::new(GroupJoin { remaining: 1 }),
            complete,
            progress: PushProgress::default(),
            meters: StageMeters::default(),
            input_cols: 0,
            output_cols: 0,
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
        group.spawn(host_run::StepScope::capture(None, true), producer);
        let mut proof = Proof::Off;
        let (sender, taken) = mpsc::channel();
        let waiter_outlet = outlet.clone();
        std::thread::spawn(move || {
            let _ = sender.send(waiter_outlet.take(1, &mut proof).map(|page| page.is_none()));
        });
        let taken = taken
            .recv_timeout(TIMEOUT)
            .unwrap_or_else(|_| panic!("round {round}: the waiting thread missed a wake-up"));
        assert!(taken.unwrap());
        outlet.join_producers(&done);
    }
}

// A task's rejected inputs count toward the done line and the Selection's
// RU at the task's end of input, as when the old push driver's task finished.
#[test]
fn push_end_of_input_counts_the_last_rejected_inputs() {
    let (mut executor, _, steps) = scripted_reader();
    steps.send(Ok(rows_from(0, true))).unwrap();
    steps.send(Ok(rows_from(32, false))).unwrap();
    steps.send(Ok(rows_from(64, false))).unwrap();
    drop(steps);
    executor.open().unwrap();
    assert_writer_rows(&mut executor, 1..=32, 32);
    let mut req = executor.new_chunk();
    executor.next(&mut req).unwrap();
    assert_eq!(req.num_rows(), 0);
    let (tasks, counts) = executor.test_runner().tasks_and_counts();
    assert_eq!(tasks, 1);
    assert_eq!(
        (counts.filter_batches, counts.input_rows, counts.kept_rows),
        (3, 96, 32)
    );
    executor.close().unwrap();
}

// A LIMIT run has one BP task at any compute DOP. Neither run prints the
// waiting thread's help line, which the push route never printed.
#[test]
fn push_limit_runs_one_task_and_no_help_line() {
    for limit in [None, NonZeroUsize::new(100)] {
        let (mut executor, _, steps) = scripted_reader();
        executor.dop = 2;
        executor.limit = limit.map(|rows| (9, rows));
        steps.send(Ok(rows_from(0, true))).unwrap();
        drop(steps);
        executor.open().unwrap();
        assert!(!executor.test_outlet().report_help);
        let tasks = executor.test_runner().tasks_and_counts().0;
        assert_eq!(tasks, if limit.is_some() { 1 } else { 2 });
        assert_writer_rows(&mut executor, 1..=32, 32);
        executor.close().unwrap();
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

// A parent (NestedLoopApply) may open the pull route again without closing
// it. The reopen joins the first run, which takes the reader lock, before it
// takes that lock itself; both opens deliver every row.
#[test]
fn pull_reopen_without_close_joins_the_previous_run() {
    const PAGES: usize = 4;
    let store = ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
        .with_client(Arc::new(CannedCop(PAGES)));
    let parent = crate::StatementMemory::default().with_tmp_storage_on_oom(false);
    let ctx = crate::StmtContext::for_query_with_memory(parent).with_txn_store(Box::new(store));
    let mut executor = fragment_with_native_reader(&ctx);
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
        // Part of the input: a primed read may still be running.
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
    assert_eq!(first, all[..32]);
    assert_eq!(second, all);
}

// The two-range reader's read step waits on the run's only I/O lane for
// both range reads. A range read that fails the producer acts for that lane:
// the pull its failure hands to the lanes (a queued peer read, queued here
// without a pull as for an idle waiting thread that has since gone to poll
// the producer) runs on the lane after the read step, instead of waiting
// for the lane the read step holds.
#[test]
fn push_range_failure_hands_its_pull_to_the_waiting_lane() {
    let BlockedReader {
        executor, reads, ..
    } = blocking_reader_for(true);
    let mut executor = executor;
    executor.open().unwrap();
    // No writer waits: the read step runs on the run's I/O lane.
    let pair = overlapping_ranges(&reads);
    let outlet = executor.test_outlet().clone();
    let peer_ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ran = peer_ran.clone();
    lock(&outlet.state)
        .help
        .as_mut()
        .unwrap()
        .io
        .push_back(Box::new(move || ran.store(true, Ordering::SeqCst)));
    pair[1].end.send(ReadEnd::Cancel { release: None }).unwrap();
    pair[0].end.send(ReadEnd::StorageError).unwrap();
    let deadline = std::time::Instant::now() + TIMEOUT;
    while !peer_ran.load(Ordering::SeqCst) {
        if std::time::Instant::now() > deadline {
            // The run cannot be joined: leave it rather than hang the test.
            std::mem::forget(executor);
            panic!("the range read's pull waited for the lane its read step holds");
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_writer_storage_error(&mut executor);
    executor.close().unwrap();
}

// #refine:#49 B2 PR3: ordered release across several projection tasks.

/// A scripted coprocessor that counts its native reads (`next` calls, the
/// end's included).
#[derive(Debug, Clone)]
struct CountedCop(ScriptedCop, Arc<AtomicUsize>);

impl Client for CountedCop {
    fn send(&self, _: &TransportRequest) -> Box<dyn Response + Send> {
        Box::new(self.clone())
    }

    fn is_request_type_supported(&self, _: i64, _: i64) -> bool {
        true
    }
}

impl Response for CountedCop {
    fn next(&mut self) -> Result<Option<QueryResultSubset>, QueryResponseError> {
        self.1.fetch_add(1, Ordering::SeqCst);
        self.0.next()
    }

    fn close(&mut self) -> Result<(), QueryResponseError> {
        Ok(())
    }
}

struct OrderedPush {
    executor: Box<SqlPush>,
    parent: crate::StatementMemory,
    steps: mpsc::Sender<CopStep>,
    reads: Arc<AtomicUsize>,
    // The outlet once the run is open, for the tests' hooks.
    outlet: Arc<std::sync::OnceLock<Arc<Outlet>>>,
}

/// The push route at `tasks` tasks releasing in input order, as the
/// physical builder builds it for a native ProjectionExec of `tasks`
/// workers; with `limit`, under that LIMIT.
fn ordered_push(tasks: usize, limit: Option<usize>) -> OrderedPush {
    let (steps, script) = mpsc::channel();
    let reads = Arc::new(AtomicUsize::new(0));
    let cop = CountedCop(ScriptedCop(Arc::new(Mutex::new(script))), reads.clone());
    let (mut executor, parent) = reader_for(Arc::new(cop), false);
    executor.dop = tasks;
    executor.ordered = true;
    executor.limit = limit.map(|rows| (9, NonZeroUsize::new(rows).unwrap()));
    OrderedPush {
        executor,
        parent,
        steps,
        reads,
        outlet: Arc::default(),
    }
}

impl OrderedPush {
    /// The native input's end after the pages sent.
    fn end_input(&mut self) {
        self.steps = mpsc::channel().0;
    }

    fn open(&mut self) {
        self.executor.open().unwrap();
        let _ = self.outlet.set(self.executor.test_outlet().clone());
    }
}

/// The first `a` of a Selection or Projection input batch.
fn first_a(page: &Batch) -> Option<i64> {
    (!page.is_empty()).then(|| {
        let row = match page.rows() {
            RecordBatchRows::All => 0,
            RecordBatchRows::Slice { offset, .. } => *offset,
            RecordBatchRows::Gather(rows) => rows.value(0) as usize,
        };
        page.page()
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

/// The writer's chunks of `b` until the end, `required` rows each.
fn writer_chunks(executor: &mut SqlPush, required: isize) -> Vec<Vec<i64>> {
    let mut chunks = Vec::new();
    loop {
        let mut req = executor.new_chunk();
        req.set_required_rows(required, executor.max_chunk_size());
        executor.next(&mut req).unwrap();
        if req.num_rows() == 0 {
            return chunks;
        }
        chunks.push(
            writer_rows(&req)
                .map(|(b, kept)| {
                    assert_eq!(kept, 1);
                    b
                })
                .collect(),
        );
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

// Three tasks. The input read first is slow in its Projection, the second
// keeps no row in the Selection, and the later ones finish first: their
// pages wait for their turn in their tasks' sinks, outside the outlet's
// queue, and their tasks read no further. The writer receives the rows in
// the native read order, in the native chunk sizes, and the input the
// Selection emptied does not hold the later ones back.
#[test]
fn push_ordered_tasks_deliver_in_read_order_past_a_slow_first_input() {
    in_time(Duration::from_secs(30), || {
        let mut push = ordered_push(3, None);
        let view = Arc::new(Mutex::new(None));
        let (outlet, reads, held) = (push.outlet.clone(), push.reads.clone(), view.clone());
        push.executor.hooks.projection = Some(Arc::new(move |page: &Batch| {
            if first_a(page) != Some(0) {
                return;
            }
            // Until both later pages wait for their turn (or one of them was
            // delivered first, out of order).
            wait_on(&outlet, Duration::from_secs(3), |state| {
                ordered_waiters(state) >= 2 || state.accepted > 0
            });
            std::thread::sleep(Duration::from_millis(50));
            let state = lock(&outlet.get().unwrap().state);
            *lock(&held) = Some(HeldView {
                waiters: ordered_waiters(&state),
                reads: reads.load(Ordering::SeqCst),
                accepted: state.accepted,
                queued_rows: state.queued_rows,
                queued_pages: state.queue.len(),
            });
        }));
        push.steps.send(Ok(rows_from(0, true))).unwrap();
        push.steps.send(Ok(rows_from(32, false))).unwrap();
        for start in [64, 96, 128] {
            push.steps.send(Ok(rows_from(start, true))).unwrap();
        }
        push.end_input();
        push.open();
        let chunks = writer_chunks(&mut push.executor, 32);
        let expected: Vec<Vec<i64>> = [1, 65, 97, 129]
            .into_iter()
            .map(|first| (first..first + 32).collect())
            .collect();
        assert_eq!(chunks, expected, "not in the native read order");
        // The held input's task, the emptied input's task now on its next
        // page, and the third task each hold one input: four reads, and
        // the two waiting pages are not in the queue.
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
        let (tasks, counts) = push.executor.test_runner().tasks_and_counts();
        assert_eq!(tasks, 3);
        assert_eq!((counts.filter_batches, counts.kept_rows), (5, 128));
        push.executor.close().unwrap();
    });
}

// The deadlock rule: every step of the run on the waiting writer (one
// thread), the writer asking for one row at a time (the smallest budget),
// and the task holding the first input the slowest. The run completes, in
// read order.
#[test]
fn push_ordered_tasks_complete_on_one_thread_with_the_first_input_slowest() {
    in_time(Duration::from_secs(60), || {
        host_run::run_steps_on_writer(true);
        let mut push = ordered_push(2, None);
        push.executor.hooks.projection = Some(Arc::new(|page: &Batch| {
            if first_a(page) == Some(0) {
                std::thread::sleep(Duration::from_millis(200));
            }
        }));
        push.steps.send(Ok(rows_from(0, true))).unwrap();
        push.steps.send(Ok(rows_from(32, false))).unwrap();
        for start in [64, 96] {
            push.steps.send(Ok(rows_from(start, true))).unwrap();
        }
        push.end_input();
        push.open();
        host_run::run_steps_on_writer(false);
        let rows: Vec<i64> = writer_chunks(&mut push.executor, 1)
            .into_iter()
            .flatten()
            .collect();
        let expected: Vec<i64> = (1..=32).chain(65..=128).collect();
        assert_eq!(rows, expected);
        push.executor.close().unwrap();
    });
}

/// Three tasks: the first input's task is held in its Projection until
/// `release`, and the next two inputs' pages wait for their turn.
fn held_ordered_push() -> (OrderedPush, mpsc::Sender<()>) {
    let mut push = ordered_push(3, None);
    let (release, held) = mpsc::channel::<()>();
    let held = Mutex::new(held);
    push.executor.hooks.projection = Some(Arc::new(move |page: &Batch| {
        if first_a(page) == Some(0) {
            let _ = lock(&held).recv_timeout(HOLD);
        }
    }));
    push.open();
    push.executor.start_reads();
    (push, release)
}

// A KILL while two pages wait for the held first input: the waiting
// publishers are woken, the writer receives the KILL and no page is
// delivered after it. (The run-level twin checks the pages' memory: here the
// native reader keeps its own charges until Close.)
#[test]
fn push_ordered_kill_releases_the_pages_waiting_for_their_turn() {
    in_time(Duration::from_secs(30), || {
        let (mut push, release) = held_ordered_push();
        for start in [0, 32, 64] {
            push.steps.send(Ok(rows_from(start, true))).unwrap();
        }
        assert!(
            wait_on(&push.outlet, STATE_WAIT, |state| ordered_waiters(state)
                == 2),
            "the later pages did not wait for their turn"
        );
        push.parent
            .sql_killer()
            .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
        assert!(wait_on(&push.outlet, STATE_WAIT, |state| state.closed
            && ordered_waiters(state) == 0));
        release.send(()).unwrap();
        wait_for_outlet(&push.executor, |state| state.finished);
        let mut req = push.executor.new_chunk();
        let error = crate::driver::DriverError::from(push.executor.next(&mut req).unwrap_err())
            .to_mysql_error();
        assert_eq!(error.code, 1317);
        assert_eq!(req.num_rows(), 0);
        assert_eq!(
            lock(&push.executor.test_outlet().state).accepted,
            0,
            "a page after the KILL"
        );
        assert_eq!(push.reads.load(Ordering::SeqCst), 3);
        push.executor.close().unwrap();
    });
}

// A native read error while a page waits for the held first input: the
// waiting publisher is woken, the writer receives the error and no row,
// and no page is delivered after it.
#[test]
fn push_ordered_read_error_releases_the_pages_waiting_for_their_turn() {
    in_time(Duration::from_secs(30), || {
        let (mut push, release) = held_ordered_push();
        for start in [0, 32] {
            push.steps.send(Ok(rows_from(start, true))).unwrap();
        }
        assert!(
            wait_on(&push.outlet, STATE_WAIT, |state| ordered_waiters(state)
                == 1),
            "the second page did not wait for its turn"
        );
        push.steps.send(Err(storage_failure())).unwrap();
        assert!(wait_on(&push.outlet, STATE_WAIT, |state| {
            state.error.is_some() && ordered_waiters(state) == 0
        }));
        // The held first input still runs: the run has not ended, and the
        // writer's Next waits for its end (as the native ordered
        // ProjectionExec waits for its first worker), so release it first.
        assert!(!lock(&push.executor.test_outlet().state).finished);
        release.send(()).unwrap();
        wait_for_outlet(&push.executor, |state| state.finished);
        assert_eq!(
            lock(&push.executor.test_outlet().state).accepted,
            0,
            "a page after the error"
        );
        assert_writer_storage_error(&mut push.executor);
        assert_writer_storage_error(&mut push.executor);
        push.executor.close().unwrap();
    });
}

/// A LIMIT 70 push over 32-row pages at `tasks` tasks: the writer's chunks
/// and the native reads. The first input is slow in the Selection (its
/// LIMIT stage) and in the Projection.
fn limited_push(tasks: usize) -> (Vec<Vec<i64>>, usize, usize) {
    let mut push = ordered_push(tasks, Some(70));
    let slow = Arc::new(|page: &Batch| {
        if first_a(page) == Some(0) {
            std::thread::sleep(Duration::from_millis(150));
        }
    });
    push.executor.hooks.selection = Some(slow.clone());
    push.executor.hooks.projection = Some(slow);
    for start in (0..8).map(|page| page * 32) {
        push.steps.send(Ok(rows_from(start, true))).unwrap();
    }
    push.end_input();
    push.open();
    let chunks = writer_chunks(&mut push.executor, 32);
    let (run_tasks, _) = push.executor.test_runner().tasks_and_counts();
    let reads = push.reads.load(Ordering::SeqCst);
    push.executor.close().unwrap();
    (chunks, reads, run_tasks)
}

// A LIMIT at several tasks: one task reads, filters and limits, as the
// serial LIMIT does, and the projection tasks release in its order. It
// reads no more than the serial LIMIT, and hands the writer the same
// chunks.
#[test]
fn push_limit_at_several_tasks_reads_as_the_serial_limit() {
    in_time(Duration::from_secs(60), || {
        let (serial, serial_reads, serial_tasks) = limited_push(1);
        let expected: Vec<Vec<i64>> =
            vec![(1..=32).collect(), (33..=64).collect(), (65..=70).collect()];
        assert_eq!(serial, expected);
        assert_eq!(serial_tasks, 1);
        for tasks in [2, 3] {
            let (chunks, reads, run_tasks) = limited_push(tasks);
            assert_eq!(chunks, expected, "{tasks} tasks");
            assert!(
                reads <= serial_reads,
                "{tasks} tasks read {reads}, the serial LIMIT {serial_reads}"
            );
            assert_eq!(run_tasks, tasks);
        }
    });
}

/// The push route at `tasks` tasks (with `limit`, under that LIMIT) over
/// eight 32-row pages: its native reads before the first Next, settled.
fn push_reads_before_the_first_next(tasks: usize, limit: Option<usize>) -> (OrderedPush, usize) {
    let mut push = ordered_push(tasks, limit);
    for page in 0..8 {
        push.steps.send(Ok(rows_from(32 * page, true))).unwrap();
    }
    push.end_input();
    push.open();
    let reads = push.reads.clone();
    let before = settled(|| reads.load(Ordering::SeqCst));
    (push, before)
}

// #refine:#49 B2 PR4: at several tasks the push route reads nothing before
// the first Next, as the native ProjectionExec's parallel path and the
// pull route (`pull_tasks_read_ahead_one_page_per_task`): a read in flight
// when the first Next's charge crosses the quota would complete outside
// it. From the first Next it reads ahead. With a LIMIT too (its reading
// stage runs one task, its projection stage the several).
#[test]
fn push_tasks_read_nothing_before_the_first_next() {
    in_time(Duration::from_secs(60), || {
        for (tasks, limit) in [(2, None), (3, None), (3, Some(70))] {
            let at = format!("{tasks} tasks, limit {limit:?}");
            let (mut push, before) = push_reads_before_the_first_next(tasks, limit);
            assert_eq!(before, 0, "{at}: reads before the first Next");
            let mut req = push.executor.new_chunk();
            req.set_required_rows(32, push.executor.max_chunk_size());
            push.executor.next(&mut req).unwrap();
            let first: Vec<i64> = writer_rows(&req).map(|(b, _)| b).collect();
            assert_eq!(first, (1..=32).collect::<Vec<_>>(), "{at}");
            let reads = push.reads.clone();
            assert!(
                settled(|| reads.load(Ordering::SeqCst)) > 1,
                "{at}: no read ahead after the first Next"
            );
            let rest: usize = writer_chunks(&mut push.executor, 32)
                .iter()
                .map(Vec::len)
                .sum();
            assert_eq!(rest, limit.map_or(256, |rows| rows) - 32, "{at}");
            push.executor.close().unwrap();
        }
        // Opened and closed without a Next: nothing read, and the close
        // returns with the reads still held.
        let (mut push, before) = push_reads_before_the_first_next(3, None);
        assert_eq!(before, 0);
        push.executor.close().unwrap();
        assert_eq!(push.reads.load(Ordering::SeqCst), 0, "reads by the close");
    });
}

// At one task the push route still reads ahead from Open, before any Next
// (its serial timing, unchanged by the hold of several tasks).
#[test]
fn push_one_task_reads_ahead_from_open() {
    in_time(Duration::from_secs(60), || {
        for limit in [None, Some(70)] {
            let (mut push, before) = push_reads_before_the_first_next(1, limit);
            assert!(before > 0, "limit {limit:?}: no read before the first Next");
            println!("one task, limit {limit:?}: {before} reads before the first Next");
            let rows: usize = writer_chunks(&mut push.executor, 32)
                .iter()
                .map(Vec::len)
                .sum();
            assert_eq!(rows, limit.map_or(256, |rows| rows));
            push.executor.close().unwrap();
        }
    });
}

// #refine:#49 B2 PR3 step C: the pull route at several tasks.

struct OrderedPull {
    fragment: SqlFragment,
    parent: crate::StatementMemory,
    steps: mpsc::Sender<CopStep>,
    // The outlet once the run is open, for the tests' hooks.
    outlet: Arc<std::sync::OnceLock<Arc<Outlet>>>,
}

/// The pull route's Selection → Projection fragment at `tasks` tasks, as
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
    let cop = CountedCop(ScriptedCop(Arc::new(Mutex::new(script))), Arc::default());
    let store = ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
        .with_client(Arc::new(cop));
    let parent = crate::StatementMemory::default()
        .with_tmp_storage_on_oom(false)
        .with_coprocessor_worker_scope();
    parent.renew_coprocessor_worker_scope();
    let ctx =
        crate::StmtContext::for_query_with_memory(parent.clone()).with_txn_store(Box::new(store));
    let (mut binding, reader, _, meta) = native_projection(&ctx, false);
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
        let _ = self
            .outlet
            .set(run.run.as_ref().expect("an open run").outlet().clone());
    }

    /// Lets the tasks read as the first Next does, without a Next: for
    /// tests that observe the pages waiting while the writer is away.
    fn start_reads(&mut self) {
        let run = self.fragment.run.as_mut().expect("an open fragment");
        if std::mem::take(&mut run.reads_held_until_next) {
            run.input.unlimit_reads();
        }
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

// The deadlock rule on the pull route: every step on the waiting writer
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

// Three tasks whose Projections return to BP after each row, all inside
// their first page at once: each resumes its own input, and the writer
// receives every row in read order.
#[test]
fn pull_tasks_resume_their_own_projection_input() {
    in_time(Duration::from_secs(60), || {
        const TASKS: usize = 3;
        let mut pull = ordered_pull(TASKS);
        pull.fragment.hooks.projection_rows = NonZeroUsize::new(1);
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

/// The pull route's Projection of `a + a` and `b * b` (BIGINT: out of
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
        binding.operator = BoundOperator::Projection {
            outputs,
            selection: None,
        };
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
// task waits for its turn, the earlier input's task evaluates on (one row
// per call) to its own failure, and the writer receives the earlier
// input's error, as the native ProjectionExec, which takes its workers'
// outputs in input order. Last-writer-wins returns the later input's.
// The earlier input's rows before its failing row go first (#refine:#187).
#[test]
fn pull_ordered_tasks_return_the_earliest_inputs_error() {
    in_time(Duration::from_secs(30), || {
        let mut pull = overflowing_pull(2);
        pull.fragment.hooks.projection_rows = NonZeroUsize::new(1);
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

// Two push tasks, both inputs fail, and the input read later fails first:
// its task waits for its turn, the earlier input's task fails after it,
// and the writer receives the earlier input's error, as the native
// ProjectionExec, which takes its workers' outputs in input order. With a
// LIMIT the projection stage's tasks take their inputs from the LIMIT
// queue, which numbers them.
fn push_returns_the_earliest_inputs_error(limit: Option<usize>) {
    in_time(Duration::from_secs(30), move || {
        let mut push = ordered_push(2, limit);
        let outlet = push.outlet.clone();
        push.executor.hooks.projection_failure = Some(Arc::new(move |page: &Batch| {
            if first_a(page) != Some(0) {
                return Err(ArrowError::ComputeError(
                    "injected failure of the later input".into(),
                ));
            }
            // The later input failed (it waits for its turn; a run that
            // does not order its failures has failed already).
            let failed = wait_on(&outlet, STATE_WAIT, |state| {
                ordered_waiters(state) == 1 || state.error.is_some()
            });
            assert!(failed, "the later input did not fail");
            Err(ArrowError::ComputeError(
                "injected failure of the earlier input".into(),
            ))
        }));
        push.steps.send(Ok(rows_from(0, true))).unwrap();
        push.steps.send(Ok(rows_from(32, true))).unwrap();
        push.end_input();
        push.open();
        let mut req = push.executor.new_chunk();
        let error = crate::driver::DriverError::from(push.executor.next(&mut req).unwrap_err())
            .to_mysql_error();
        assert_eq!(req.num_rows(), 0);
        assert!(
            error
                .message
                .contains("injected failure of the earlier input"),
            "{error:?}"
        );
        push.executor.close().unwrap();
        drop(push.executor);
        assert_eq!(push.parent.bytes_consumed(), 0);
    });
}

#[test]
fn push_ordered_tasks_return_the_earliest_inputs_error() {
    push_returns_the_earliest_inputs_error(None);
}

#[test]
fn push_ordered_limit_tasks_return_the_earliest_inputs_error() {
    push_returns_the_earliest_inputs_error(Some(100));
}

/// The push route at `tasks` tasks, with `limit`, whose Selection keeps
/// `a < a + b` (BIGINT: out of range in '+' where `a + b` passes 2^63).
fn overflowing_push(limit: Option<usize>, tasks: usize) -> OrderedPush {
    use tiforth_functions::scalar::ScalarFunction::{LtI64, PlusInt};
    let (steps, script) = mpsc::channel();
    let reads = Arc::new(AtomicUsize::new(0));
    let cop = CountedCop(ScriptedCop(Arc::new(Mutex::new(script))), reads.clone());
    let store = ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
        .with_client(Arc::new(cop));
    let parent = crate::StatementMemory::default()
        .with_tmp_storage_on_oom(false)
        .with_coprocessor_worker_scope();
    parent.renew_coprocessor_worker_scope();
    let ctx =
        crate::StmtContext::for_query_with_memory(parent.clone()).with_txn_store(Box::new(store));
    let (mut binding, reader, second, meta) = native_projection(&ctx, false);
    let fields = input_fields(reader.as_ref()).unwrap();
    let input = LogicalSchema::new(&fields).unwrap();
    let [a, b] = [0, 1].map(|slot| BoundExpression::column(slot, input).unwrap());
    let sum = BoundExpression::call(PlusInt, [a.clone(), b]).unwrap();
    let kept = BoundExpression::call(LtI64, [a, sum]).unwrap();
    let BoundOperator::Projection {
        selection: Some(selection),
        ..
    } = &mut binding.operator
    else {
        unreachable!("a Selection → Projection binding");
    };
    selection.predicate = vec![kept];
    let mut executor = executor(
        binding,
        reader,
        second,
        1,
        false,
        0,
        meta,
        &ctx,
        1,
        3,
        None,
        &Arc::default(),
    );
    executor.native_workers = None;
    executor.dop = tasks;
    executor.ordered = tasks > 1;
    executor.limit = limit.map(|rows| (9, NonZeroUsize::new(rows).unwrap()));
    OrderedPush {
        executor,
        parent,
        steps,
        reads,
        outlet: Arc::default(),
    }
}

/// The writer's rows of `b` until the end or an error, and the error.
fn writer_rows_until_error(executor: &mut SqlPush) -> (Vec<i64>, Option<tidb_terror::MysqlError>) {
    let mut rows = Vec::new();
    loop {
        let mut req = executor.new_chunk();
        match executor.next(&mut req) {
            Ok(()) if req.num_rows() == 0 => return (rows, None),
            Ok(()) => rows.extend(writer_rows(&req).map(|(b, kept)| {
                assert_eq!(kept, 1);
                b
            })),
            Err(error) => {
                assert_eq!(req.num_rows(), 0);
                return (
                    rows,
                    Some(crate::driver::DriverError::from(error).to_mysql_error()),
                );
            }
        }
    }
}

// #refine:#187: a row's error fails the Selection's page, which hands on
// the rows before that row carrying the error and raises it when it is
// called again. Rows 0 to 9 keep `a < a + b`; row 10's sum is out of
// range. The push binder admits no call that reports a condition, so the
// overflow forced into this binding fails through the push route's guard
// (`unexpected_condition`) rather than as Go's 1690 text; what counts here
// is where the error goes. Without a LIMIT the writer receives the ten
// rows, then the error, as Go evaluates row by row; so does a LIMIT they
// do not fill, whose projection stage at two tasks takes them from the
// LIMIT queue before the LIMIT stage's failure (`LimitQueue::fail`). A
// LIMIT those ten rows fill settles the error: the statement returns them
// and no error.
#[test]
fn push_limit_filled_before_a_selections_row_error_returns_the_rows_without_it() {
    in_time(Duration::from_secs(30), || {
        let at_ten =
            |value: i64| move |row: i64| if row == 10 { OUT_OF_RANGE } else { row + value };
        for (limit, tasks) in [(None, 1), (Some(20), 2)] {
            let mut push = overflowing_push(limit, tasks);
            push.steps.send(Ok(pairs(at_ten(0), at_ten(1)))).unwrap();
            push.end_input();
            push.open();
            let (rows, error) = writer_rows_until_error(&mut push.executor);
            assert_eq!(
                rows,
                (1..=10).collect::<Vec<_>>(),
                "LIMIT {limit:?} at {tasks} tasks"
            );
            let error = error.expect("the row's error after the rows before it");
            assert_eq!(
                (error.code, error.message.as_str()),
                (
                    1105,
                    "TiForth SQL fragment: Execution(Kernel(TypeMismatch))"
                ),
                "LIMIT {limit:?} at {tasks} tasks"
            );
            push.executor.close().unwrap();
        }

        let mut limited = overflowing_push(Some(10), 1);
        limited.steps.send(Ok(pairs(at_ten(0), at_ten(1)))).unwrap();
        limited.end_input();
        // The statement's memory before the run.
        let before = limited.parent.bytes_consumed();
        limited.open();
        let (rows, error) = writer_rows_until_error(&mut limited.executor);
        assert_eq!(rows, (1..=10).collect::<Vec<_>>());
        assert!(
            error.is_none(),
            "the LIMIT did not settle the error: {error:?}"
        );
        limited.executor.close().unwrap();
        drop(limited.executor);
        assert_eq!(limited.parent.bytes_consumed(), before);
    });
}

// #refine:#187: the LIMIT stage fails when BP re-enters its Selection,
// right after it queued the rows before a row's error. The failure waits
// in the queue: a projection task asking for a page while another holds
// the queued one waits; the holder, asking again once it delivered the
// page, gets the error, and the waiting task then ends.
#[test]
fn limit_queue_failure_follows_the_page_taken_before_it() {
    use broken_pipeline::{SinkOperator, SourceOperator};
    let context = host_run::context::<TiForthTypes>();
    let outlet = Arc::new(Outlet::new(3, Proof::Off, Arc::default()));
    outlet.release_in_order(2);
    let queue = stages::LimitQueue::new(outlet);
    let (sink, source) = (queue.sink(), queue.source());
    let page =
        RecordBatch::try_from_iter([("a", Arc::new(Int64Array::from(vec![1_i64, 2])) as ArrayRef)])
            .unwrap();
    let queued = sink.sink(
        &context,
        0,
        Some(tiforth_operator::Batch::all(Arc::new(page))),
    );
    assert!(matches!(queued, Ok(OpOutput::PipeSinkNeedsMore)));
    let taken = source.source(&context, 0);
    assert!(matches!(&taken, Ok(OpOutput::SourcePipeHasMore(page)) if page.len() == 2));
    queue.fail(ArrowError::ComputeError(
        "BIGINT value is out of range in '+'".into(),
    ));
    let waiting = source.source(&context, 1);
    assert!(
        matches!(waiting, Ok(OpOutput::Blocked(_))),
        "a task got the LIMIT stage's error while task 0 still held its page: {waiting:?}"
    );
    match source.source(&context, 0) {
        Err(ArrowError::ComputeError(message)) => {
            assert_eq!(message, "BIGINT value is out of range in '+'")
        }
        other => panic!("task 0 did not get the error after its page: {other:?}"),
    }
    assert!(matches!(
        source.source(&context, 1),
        Ok(OpOutput::Finished(None))
    ));
}

// #refine:#49 B2 PR4: a Projection route charges as the native
// ProjectionExec it stands for (`NativeCharge`): one charge, adjusted to
// `max(floor, live)`.

/// The pull route's bare Projection (no Selection in the fragment) at
/// `tasks` tasks.
fn bare_pull(tasks: usize) -> OrderedPull {
    ordered_pull_with(tasks, |binding, _| {
        let BoundOperator::Projection { selection, .. } = &mut binding.operator else {
            unreachable!("a Projection binding");
        };
        *selection = None;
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
            .floor
            .clone()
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

/// A bare Projection at `tasks` tasks over a TiForth Selection fragment,
/// linked as the builder links them (`SelectionCharge`). Also returns the
/// Projection's charge once it opens, the Projection's live bytes at the
/// Selection's first input, and the bytes of the Projection's own child
/// chunk.
fn linked_pull(
    tasks: usize,
) -> (
    OrderedPull,
    Arc<std::sync::OnceLock<Arc<ChargeFloor>>>,
    Arc<Mutex<Option<i64>>>,
    i64,
) {
    let (steps, script) = mpsc::channel();
    let cop = CountedCop(ScriptedCop(Arc::new(Mutex::new(script))), Arc::default());
    let store = ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
        .with_client(Arc::new(cop));
    let parent = crate::StatementMemory::default()
        .with_tmp_storage_on_oom(false)
        .with_coprocessor_worker_scope();
    parent.renew_coprocessor_worker_scope();
    let ctx =
        crate::StmtContext::for_query_with_memory(parent.clone()).with_txn_store(Box::new(store));
    let (binding, reader, _, meta) = native_projection(&ctx, false);
    let fields = input_fields(reader.as_ref()).unwrap();
    let BoundOperator::Projection {
        outputs,
        selection: Some(selected),
    } = binding.operator
    else {
        unreachable!("a Selection and Projection binding");
    };
    let selection = Binding {
        computed_outputs: Vec::new(),
        requirements: Default::default(),
        operator: BoundOperator::Selection {
            predicate: selected.predicate,
            batched: true,
        },
        output_schema: Arc::new(input_schema(&fields)),
        statement_policy: binding.statement_policy.clone(),
        signatures: vec![],
        output_effect_order: OutputEffectOrder::RowMajor,
        input_layouts: Vec::new(),
        input_nullable: fields.iter().map(|field| field.nullable).collect(),
        correlated: None,
    };
    let projection = Binding {
        operator: BoundOperator::Projection {
            outputs,
            selection: None,
        },
        ..binding
    };
    let link = Arc::new(SelectionCharge::default());
    let mut selected = selection.fragment(reader, meta.clone(), ctx.statement_memory(), 1, 2, 1);
    selected.link = Some(link.clone());
    let floor = Arc::new(std::sync::OnceLock::<Arc<ChargeFloor>>::new());
    let first = Arc::new(Mutex::new(None));
    let (charge, seen) = (floor.clone(), first.clone());
    selected.hooks.selection = Some(Arc::new(move |_: &Batch| {
        let live = charge.get().expect("the Projection's charge").charges().1;
        lock(&seen).get_or_insert(live);
    }));
    let chunk = selected.new_chunk().memory_usage();
    let mut fragment = projection.fragment(
        Box::new(selected),
        meta,
        ctx.statement_memory(),
        2,
        3,
        tasks,
    );
    fragment.link = Some(link);
    let pull = OrderedPull {
        fragment,
        parent,
        steps,
        outlet: Arc::default(),
    };
    (pull, floor, first, chunk)
}

// A TiForth Selection below a TiForth Projection charges its pages to the
// Projection's one charge, as the native SelectionExec fills the native
// ProjectionExec's input chunks: at the Selection's first input page the
// Projection's live bytes hold that page beyond its own child chunk, and
// under the native chunks' charge the statement holds no more.
#[test]
fn pull_projection_charges_the_pages_of_the_selection_below_it() {
    in_time(Duration::from_secs(30), || {
        let (mut pull, floor, first, chunk) = linked_pull(3);
        for page in 0..4 {
            pull.steps.send(Ok(rows_from(32 * page, true))).unwrap();
        }
        pull.end_input();
        pull.open();
        let charge = pull.floor();
        floor.set(charge.clone()).ok().unwrap();
        assert_eq!(charge.charges(), (0, 0, 0));
        assert_eq!(pull.chunk(32), Some((1..=32).collect()));
        let live = lock(&first).expect("the Selection's first input");
        assert!(
            live > chunk,
            "the Selection's page is not the Projection's: {live} <= {chunk}"
        );
        pull.fragment.close().unwrap();
        drop(pull.fragment);
        assert_eq!(pull.parent.bytes_consumed(), 0);
        assert_eq!(charge.charges(), (0, 0, 0));
    });
}

impl OrderedPush {
    fn floor(&self) -> Arc<ChargeFloor> {
        self.executor.floor.clone().expect("a projection's charge")
    }

    fn source_chunk(&self) -> i64 {
        lock(&self.executor.sources[0])
            .input
            .as_ref()
            .unwrap()
            .chunk
            .memory_usage()
    }

    fn native_parallel_charge(&self, workers: i64) -> i64 {
        native_parallel_charge(
            workers,
            lock(&self.executor.sources[0]).reader.as_ref(),
            &self.executor.meta,
        )
    }
}

// The push route at three tasks: its projection's charge has no floor
// before the first Next, the native chunks from it; the native Selection's
// chunk stays charged from Open; the close refunds it all.
#[test]
fn push_projection_charges_as_the_native_parallel_path() {
    in_time(Duration::from_secs(30), || {
        let mut push = ordered_push(3, None);
        for page in 0..6 {
            push.steps.send(Ok(rows_from(32 * page, true))).unwrap();
        }
        push.end_input();
        push.open();
        let floor = push.floor();
        let selection = push.source_chunk();
        let pre = push.native_parallel_charge(3);
        let observe = || (floor.charges(), floor.tracker().bytes_consumed());
        let ((at, live, charged), tracked) = settled(observe);
        assert_eq!(at, 0, "the native chunks charged at Open");
        assert_eq!((charged, tracked), (live, live));
        assert!(push.parent.bytes_consumed() >= selection + live);
        let chunks = writer_chunks(&mut push.executor, 32);
        assert!(!chunks.is_empty());
        let ((at, live, charged), tracked) = settled(observe);
        assert_eq!((at, charged, tracked), (pre, pre.max(live), pre.max(live)));
        push.executor.close().unwrap();
        drop(push.executor);
        assert_eq!(push.parent.bytes_consumed(), 0);
        assert_eq!(floor.charges(), (0, 0, 0));
    });
}

// The push route at one task, on the native serial path: the projection's
// child chunk (the native Selection's, as opened) is its floor from Open.
#[test]
fn push_projection_charges_as_the_native_serial_path() {
    in_time(Duration::from_secs(30), || {
        let mut push = ordered_push(1, None);
        for page in 0..3 {
            push.steps.send(Ok(rows_from(32 * page, true))).unwrap();
        }
        push.end_input();
        push.open();
        let floor = push.floor();
        let opened = push.source_chunk();
        let observe = || (floor.charges(), floor.tracker().bytes_consumed());
        let ((at, live, charged), tracked) = settled(observe);
        assert_eq!(
            (at, charged, tracked),
            (opened, opened.max(live), opened.max(live))
        );
        writer_chunks(&mut push.executor, 32);
        let ((at, live, charged), tracked) = settled(observe);
        assert_eq!(
            (at, charged, tracked),
            (opened, opened.max(live), opened.max(live))
        );
        push.executor.close().unwrap();
        drop(push.executor);
        assert_eq!(push.parent.bytes_consumed(), 0);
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

impl OrderedPush {
    fn next_of(&mut self, required: isize) -> (Result<(), ExecError>, usize) {
        let mut req = self.executor.new_chunk();
        req.set_required_rows(required, self.executor.max_chunk_size());
        let result = self.executor.next(&mut req);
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

#[test]
fn push_projection_fails_on_a_refused_charge_at_several_tasks() {
    in_time(Duration::from_secs(30), || {
        // At the first Next: the native chunks' charge, the pages under it.
        let mut push = ordered_push(3, None);
        push.steps.send(Ok(rows_from(0, true))).unwrap();
        push.end_input();
        push.open();
        let pre = push.native_parallel_charge(3);
        let parent = push.parent.clone();
        let refused = refused_next(&parent, || {}, || push.next_of(1024));
        assert_eq!(refused, (tidb_tiforth_statement::NATIVE_CHARGE_SITE, pre));
        push.executor.close().unwrap();
        drop(push.executor);
        assert_eq!(parent.bytes_consumed(), 0);

        // After the first Next: a page grant above the native chunks'
        // charge, as for the pull route.
        let mut push = ordered_push(3, None);
        push.steps.send(Ok(rows_in(0..ROWS, true))).unwrap();
        push.end_input();
        push.open();
        let floor = push.floor();
        let mut taken = 0;
        below_the_pages(&floor, || {
            let (result, rows) = push.next_of(1024);
            result.unwrap();
            taken += rows;
        });
        let parent = push.parent.clone();
        let (delivered, refused) = refused_later(&parent, || push.next_of(1024));
        assert!(taken + delivered < ROWS as usize, "every row delivered");
        // A grant under the native chunks' charge charges nothing: the
        // refused one grew the charge above it.
        assert!(
            refused.0 != tidb_tiforth_statement::NATIVE_CHARGE_SITE && refused.1 > 0,
            "not a page grant: {refused:?}"
        );
        push.executor.close().unwrap();
        drop(push.executor);
        assert_eq!(parent.bytes_consumed(), 0);
        assert_eq!(floor.charges(), (0, 0, 0));
    });
}

// #refine:#49 B2 PR4 (ruling c1a10256 item 3): a push Next that fails the
// statement check after writing its pages delivers no row, as a pull
// Next, which fails before it writes; no later Next delivers a row.
#[test]
fn push_next_failing_after_its_pages_delivers_no_row() {
    in_time(Duration::from_secs(30), || {
        let mut push = ordered_push(3, None);
        push.steps.send(Ok(rows_in(0..ROWS, true))).unwrap();
        push.end_input();
        push.open();
        let (first, rows) = push.next_of(32);
        first.unwrap();
        assert!(rows > 0, "the first Next delivered no row");
        let parent = push.parent.clone();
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
        let (failed, rows) = push.next_of(32);
        assert_eq!(fired.load(Ordering::SeqCst), 1, "the Next wrote no page");
        let error = crate::driver::DriverError::from(
            failed.expect_err("the failed check did not fail the Next"),
        )
        .to_mysql_error();
        assert_eq!(error.code, 8175, "{error:?}");
        assert_eq!(rows, 0, "rows left in the chunk of a failed Next");
        for _ in 0..2 {
            let (_, rows) = push.next_of(32);
            assert_eq!(rows, 0, "rows delivered after a failed Next");
        }
        push.executor.close().unwrap();
        drop(push.executor);
        assert_eq!(parent.bytes_consumed(), 0);
    });
}

/// `ROW_NUMBER() OVER (ORDER BY a)` over the scripted reader's `(a, b)`:
/// the plain window binding and its executor's meta.
fn row_number_window(
    input: &Schema,
    ctx: &crate::StmtContext,
) -> (window::WindowBinding, ExecutorMeta) {
    let descriptor =
        tidb_expression_aggregation::WindowFuncDesc::new(ctx, "row_number", vec![], false)
            .expect("ROW_NUMBER type inference")
            .expect("ROW_NUMBER descriptor");
    let mut result = Column::new(3, descriptor.base.ret_type.clone());
    result.index = 2;
    result.orig_name = "rn".into();
    let plan = tidb_executor_windows::WindowPlan {
        partition_by: vec![],
        order_by: vec![(input.columns[0].clone(), false)],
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
    // The scripted reader's chunks: the meta's 32 rows.
    let page_rows = NonZeroUsize::new(meta.max_chunk_size()).unwrap();
    let binding = window::WindowBinding::bind_input(&plan, input, &native, &meta, ctx, page_rows)
        .expect("ROW_NUMBER binds");
    (binding, meta)
}

/// The scripted reader's push made the plain window route of `binding`
/// over `meta`, its source as `make_window_executor` builds a window's: a
/// chunk for every read and the native window's result chunk after each
/// (`window_chunks`), kept for the route's writer (`WindowResults`), which
/// returns them one per Next as the native window does.
fn into_window_route(executor: &mut SqlPush, binding: window::WindowBinding, meta: ExecutorMeta) {
    {
        let mut source = lock(&executor.sources[0]);
        source.chunks = window_chunks(false, &meta, false);
        source.results = Some(Arc::default());
    }
    executor.binding = PushBinding::Window(binding);
    executor.meta = meta;
    executor.meters = StageMeters::default();
    executor.native_workers = None;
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

/// The scripted reader's push made the partition window route of `binding`
/// over `meta`, its source as `make_window_executor` builds a partition
/// window's: a chunk for every read, the native window's fetches of the
/// sorted rows and their result chunks (`window_chunks`, over the Sort),
/// kept for the route's writer (`WindowResults`).
fn into_partition_window_route(
    executor: &mut SqlPush,
    binding: partition_window::PartitionWindowBinding,
    meta: ExecutorMeta,
) {
    {
        let mut source = lock(&executor.sources[0]);
        source.chunks = window_chunks(false, &meta, true);
        source.results = Some(Arc::default());
    }
    executor.binding = PushBinding::PartitionWindow(binding);
    executor.meta = meta;
    executor.meters = StageMeters::default();
    executor.native_workers = None;
}

// #refine:#49 B2 PR5 (reviewer note a): the Window TCP fixture's hold runs
// between the writer's take and its write. A hold that fails (the KILL it
// waits for) fails the Next with no row in its chunk, as any failed Next.
#[test]
fn window_tcp_hold_failing_delivers_no_row() {
    in_time(Duration::from_secs(30), || {
        let (mut executor, parent, steps) = scripted_reader();
        let ctx = crate::StmtContext::for_query();
        let (binding, meta) = row_number_window(executor.meta.schema(), &ctx);
        into_window_route(&mut executor, binding, meta);
        executor.hooks.window_tcp_cancel = true;
        // 40 rows: the first Next takes a full chunk of 32.
        steps.send(Ok(rows_in(0..40, true))).unwrap();
        drop(steps);
        executor.open().unwrap();
        let probe = executor.tcp_probe.clone().expect("the cancel arm's probe");
        let killer = {
            let (parent, probe) = (parent.clone(), probe.clone());
            std::thread::spawn(move || {
                let deadline = std::time::Instant::now() + TIMEOUT;
                while !probe.writer_holds() {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "the writer never held"
                    );
                    std::thread::sleep(Duration::from_millis(1));
                }
                parent
                    .sql_killer()
                    .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
            })
        };
        let mut req = executor.new_chunk();
        req.set_required_rows(32, executor.max_chunk_size());
        let failed = executor.next(&mut req);
        killer.join().unwrap();
        let failed = failed.expect_err("the KILL did not fail the held Next");
        let error = crate::driver::DriverError::from(failed).to_mysql_error();
        assert_eq!(error.code, 1317, "{error:?}");
        assert_eq!(req.num_rows(), 0, "rows left in the chunk of a failed Next");
        // The writer alone owned the pages it took: they (their buffers and
        // delivery charge) are released when the failed Next returns.
        let pages = probe.output_pages();
        assert_eq!(
            pages.first(),
            Some(&(32, false)),
            "a taken page outlived the Next: {pages:?}"
        );
        executor.close().unwrap();
        drop(executor);
        assert_eq!(parent.bytes_consumed(), 0);
    });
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
        let (binding, meta) = row_number_window(executor.meta.schema(), &ctx);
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
/// window binds over its carrier (`WindowBinding::carrier`), so TiForth's
/// window admits the page. `ROW_NUMBER() OVER (ORDER BY a)` over the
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
/// Before the fix the window bound the declared input, and the read page,
/// whose `b` the input conversion relaxed, failed the run at the window's
/// input ("ROW_NUMBER: input schema differs from bound schema"): the first
/// Next failed although its rows store no NULL.
#[test]
fn window_input_admits_a_stored_null_in_a_not_null_column() {
    use tidb_datatype::{Datum, FieldTypeFlags};
    in_time(Duration::from_secs(30), || {
        let (mut executor, parent, steps) = scripted_reader();
        let ctx = crate::StmtContext::for_query();
        let declared = Schema::new(
            executor
                .meta
                .schema()
                .columns
                .iter()
                .map(|column| {
                    let mut column = column.clone();
                    column
                        .ret_type
                        .as_mut()
                        .unwrap()
                        .add_flags(FieldTypeFlags::NOT_NULL);
                    column
                })
                .collect(),
        );
        let (binding, meta) = row_number_window(&declared, &ctx);
        // The window's input is not a table read: TiForth declares every
        // input field nullable, whatever the plan declares
        // (`input_fields_from`, #refine:#155).
        assert!(binding
            .input
            .fields()
            .iter()
            .all(|field| field.is_nullable()));
        assert!(binding
            .carrier
            .fields()
            .iter()
            .all(|field| field.is_nullable()));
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

/// Runs the pull route at one task over `pages` with its Open charge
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
    // pulled from the shared CPU pool (`probe_stage.rs` `run_batch`). The
    // pool thread may wait on the run's outlet, as a native probe child
    // waits on the coprocessor, but never runs a native read itself and
    // never waits for a lane slot (#tiforth-general:#34 item 3, PR 1).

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
        let (binding, reader, _, meta) = native_projection(&ctx, false);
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

    /// Rule 2 under the probe: a 1-task on-demand fragment (the COUNT
    /// resident route's shape: its read ran inline on the waiting thread)
    /// and a 2-task one. Every native read runs on the run's I/O lane or on
    /// the join's caller (the probe's first chunk), never on the pool.
    #[test]
    fn probe_pool_thread_leaves_native_reads_to_the_lane() {
        with_one_public_worker("probe_pool_thread_leaves_native_reads_to_the_lane", || {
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
                    threads.iter().all(|name| name != "tidb-exec-pool"),
                    "tasks {tasks}: a native read ran on the shared pool: {threads:?}"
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

    /// A step that panics while the pool thread helps it is caught where
    /// it runs (`tiforth_pipeline_run.rs` `caught`): the statement fails and
    /// the same pool thread then runs the next statement as if alone, its
    /// help marks clear.
    #[test]
    fn probe_pool_thread_survives_a_panicking_step_with_clear_marks() {
        with_one_public_worker(
            "probe_pool_thread_survives_a_panicking_step_with_clear_marks",
            || {
                let (mut first, _) = recorded_pull(1, false);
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
                let error =
                    join_rows(&mut join).expect_err("the panicking step fails the statement");
                let _ = join.close();
                feeder.join().unwrap();
                assert!(
                    panicked.load(Ordering::SeqCst),
                    "no step ran on the pool thread"
                );
                assert!(format!("{error:?}").contains("panicked"), "{error:?}");

                assert_eq!(worker_pool::submit(super::help_marks), (0, 0));
                let (mut second, threads) = recorded_pull(1, false);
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
                assert!(lock(&threads).iter().all(|name| name != "tidb-exec-pool"));
                assert_eq!(worker_pool::submit(super::help_marks), (0, 0));
                assert_eq!(parent.bytes_consumed(), 0);
            },
        );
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
                        lock(&threads).iter().all(|name| name != "tidb-exec-pool"),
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
    let x = Outlet::new(3, Proof::Off, Arc::default());
    let y = Outlet::new(3, Proof::Off, Arc::default());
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
