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

const TIMEOUT: Duration = Duration::from_secs(5);
const SNAPSHOT_TS: u64 = 7345;

#[derive(Debug)]
struct CopSnapshot;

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
        let release = match command.recv_timeout(TIMEOUT).expect("native read command") {
            ReadEnd::Page(rows) => return Ok(Some(rows)),
            ReadEnd::Eof => return Ok(None),
            ReadEnd::StorageError => return Err(storage_failure()),
            ReadEnd::Cancel { release } => release,
        };
        // A broken join-before-cancel must fail the test, not hang Cargo.
        let cancelled = self.request.unary_cancellation().wait_timeout(TIMEOUT);
        self.cop.stopped.send(cancelled).unwrap();
        if let Some(release) = release {
            release
                .recv_timeout(TIMEOUT)
                .expect("release cancelled read");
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
    use tidb_model::{GoShared, GoSharedPointerSlice, TableInfo};
    use tidb_planner_core_operator_physicalop::PhysicalTableScan;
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
    let fields = input_fields(&reader).unwrap();
    let input = LogicalSchema::new(&fields, [0; 32]).unwrap();
    let [a, b] = [0, 1].map(|slot| BoundExpression::column(slot, input).unwrap());
    let less =
        BoundExpression::call(tiforth_expression::ScalarFunction::LtI64, [a, b.clone()]).unwrap();
    let outputs = vec![("kept_b".into(), b), ("comparison".into(), less.clone())];
    let binding = Binding {
        bounded_read: None,
        requirements: Default::default(),
        output_schema: Projection::<ArrowTypes>::bound_output_schema(&outputs).unwrap(),
        operator: BoundOperator::Projection {
            outputs,
            selection: Some(SelectedInput {
                id: 2,
                predicate: vec![less],
                batched: true,
                signature_count: 0,
                meter: None,
            }),
        },
        statement_policy: (source_flags(ctx).unwrap(), ctx.clone()),
        signatures: vec![],
        output_effect_order: OutputEffectOrder::RowMajor,
    };
    executor(binding, Box::new(reader), second, 1, meta, ctx, 1, 3, None)
}

struct BlockedReader {
    executor: Box<SqlPush>,
    parent: crate::StatementMemory,
    reads: mpsc::Receiver<ReadStarted>,
    stopped: mpsc::Receiver<bool>,
}

fn reader_for(client: Arc<dyn Client>, split: bool) -> (Box<SqlPush>, crate::StatementMemory) {
    let store = ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
        .with_client(client);
    let parent = crate::StatementMemory::default()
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
            .recv_timeout(TIMEOUT)
            .expect("first native range read"),
        reads
            .recv_timeout(TIMEOUT)
            .expect("overlapping native range read"),
    ];
    pair.sort_by(|a, b| a.range.start_key.cmp(&b.range.start_key));
    use tidb_distsql::{SignedHandleRange, signed_handle_ranges_to_kv_ranges};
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
        assert!(
            stopped
                .recv_timeout(TIMEOUT)
                .expect("KILL must reach both reads before writer Next/Close")
        );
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
    assert!(
        executor
            .sources
            .iter()
            .all(|source| lock(source).input.is_none())
    );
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
    assert!(matches!(
        b.as_mut().poll(&mut cx_b),
        Poll::Ready(Ok(PushControl::Continue))
    ));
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
fn push_range_error_yields_until_peer_finishes() {
    for failed_range in [0, 1] {
        let BlockedReader {
            mut executor,
            parent,
            reads,
            stopped,
        } = blocking_reader();
        let sibling = parent.coprocessor_request_cancellation();
        let statement = executor.statement.clone();
        statement.renew_coprocessor_worker_scope();
        let memory = tidb_tiforth_statement::bind(&statement).unwrap();
        let projection_output = Arc::new(ProjectionOutputMemory::default());
        let (fragment, schema, _) = executor.fragment(&memory, projection_output.clone()).unwrap();
        let projection = executor.projection_id;
        for source in &executor.sources {
            lock(source).open(&statement, projection).unwrap();
        }
        let outlet = Arc::new(Outlet::new(projection, Proof::Off, projection_output));
        let source = futures::lock::Mutex::new(RangeSource::new(executor.sources.clone(), outlet));
        let mut producer = Box::pin(fragment.run(
            || check(&statement),
            || async {
                source
                    .lock()
                    .await
                    .next(&schema, &memory, &statement, projection)
                    .await
            },
            |_| async { panic!("failed refill published a page") },
        ));
        let (wake, wakes) = mpsc::channel();
        let waker = futures::task::waker(Arc::new(PollWake(wake)));
        let mut cx = Context::from_waker(&waker);
        assert!(producer.as_mut().poll(&mut cx).is_pending());
        let pair = overlapping_ranges(&reads);
        while wakes.try_recv().is_ok() {}
        let (release, hold) = mpsc::channel();
        pair[1 - failed_range]
            .end
            .send(ReadEnd::Cancel {
                release: Some(hold),
            })
            .unwrap();
        pair[failed_range].end.send(ReadEnd::StorageError).unwrap();
        assert!(
            stopped
                .recv_timeout(TIMEOUT)
                .expect("failed range did not cancel its peer")
        );
        wakes
            .recv_timeout(TIMEOUT)
            .expect("failed range did not wake the BP poll");
        // This thread holds the cleanup release. A poll that joins the peer
        // would occupy its CPU worker until the bounded test transport times out.
        assert!(
            producer.as_mut().poll(&mut cx).is_pending(),
            "BP poll joined a live native read"
        );
        release.send(()).unwrap();
        wakes
            .recv_timeout(TIMEOUT)
            .expect("peer cleanup did not wake the BP poll");
        let Poll::Ready(Err(PushError::Host(error))) = producer.as_mut().poll(&mut cx) else {
            panic!("BP did not return the failed range's storage error");
        };
        let error = crate::driver::DriverError::from(error).to_mysql_error();
        assert_eq!(
            (error.code, error.message.as_str()),
            (1205, "injected storage lock wait timeout")
        );
        assert!(!sibling.is_cancelled());
        drop(producer);
        assert!(source.into_inner().ready.is_empty());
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
        let outlet = executor.run.as_ref().unwrap().scope.outlet.clone();
        let [first, second] = overlapping_ranges(&reads);
        // The native chunk holds 32 rows. The next 32 are already buffered
        // by the lower TableReader, independent of transport cancellation.
        first.end.send(ReadEnd::Page(rows_in(0..64, true))).unwrap();
        second
            .end
            .send(ReadEnd::Page(rows_from(256, true)))
            .unwrap();
        wait_for_outlet(&executor, |state| state.parked && state.accepted == 1);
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
                    assert_writer_rows(&mut executor, 6..=32, 32);
                    assert_writer_rows(&mut executor, 257..=288, 32);
                    assert_writer_storage_error(&mut executor);
                }
                RetireRead::Close => {
                    active.end.send(ReadEnd::Cancel { release: None }).unwrap();
                    executor.close().unwrap();
                }
                RetireRead::WriterFailure => {
                    active.end.send(ReadEnd::Cancel { release: None }).unwrap();
                    let mut req = Chunk::new(&[FieldType::new(FieldTypeCode::LongLong)], 32, 32);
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
        if executor.run.is_some() {
            executor.close().unwrap();
        }
        if !matches!(stop, RetireRead::PeerFailure) {
            assert!(stopped.recv_timeout(TIMEOUT).unwrap());
        }
        let state = lock(&outlet.state);
        assert!(state.finished && state.closed);
        assert!(state.page.is_none() && state.remainder.is_none());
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
    // One frozen page from each range has filled the outlet and parked the
    // second publish. Neither reader can run ahead while the writer waits.
    wait_for_outlet(&executor, |state| state.parked && state.accepted == 1);
    assert!(matches!(reads.try_recv(), Err(mpsc::TryRecvError::Empty)));
    assert_writer_rows(&mut executor, 1..=32, 32);
    let [lower, upper] = overlapping_ranges(&reads);
    lower.end.send(ReadEnd::Eof).unwrap();
    upper.end.send(ReadEnd::Page(rows_from(64, true))).unwrap();
    wait_for_outlet(&executor, |state| state.parked && state.accepted == 2);
    assert!(matches!(reads.try_recv(), Err(mpsc::TryRecvError::Empty)));
    assert_writer_rows(&mut executor, 33..=64, 32);
    let last = reads.recv_timeout(TIMEOUT).expect("surviving range refill");
    assert_eq!(last.range, upper.range);
    last.end.send(ReadEnd::Eof).unwrap();
    assert_writer_rows(&mut executor, 65..=96, 32);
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
    let [lower, upper] = overlapping_ranges(&reads);
    lower.end.send(ReadEnd::Page(rows_from(64, true))).unwrap();
    upper.end.send(ReadEnd::StorageError).unwrap();
    wait_for_outlet(&executor, |state| state.finished);
    // Drain the writer's remainder and the second accepted page. The next
    // refill never published even its successful range's rows.
    assert_writer_rows(&mut executor, 6..=32, 32);
    assert_writer_rows(&mut executor, 33..=64, 32);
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
    let outlet = &executor.run.as_ref().unwrap().scope.outlet;
    let (state, _) = outlet
        .changed
        .wait_timeout_while(lock(&outlet.state), TIMEOUT, |state| !predicate(state))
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
    let both_parked = |state: &OutletState| {
        state.accepted == 1
            && state.page.is_some()
            && state.remainder.is_none()
            && state.blocked.len() == 2
            && state.first_page_yields.len() == 2
            && state.retired_producers == 0
    };
    wait_for_outlet(&long, both_parked);
    let outlet = long.run.as_ref().unwrap().scope.outlet.clone();

    // This is another native TableReader and BP group, using the same
    // worker_pool::enqueue_public through HostTask, with an independent outlet.
    let (mut short, _, input) = scripted_reader();
    short.projection_id = 4;
    input.send(Ok(rows_in(900..901, true))).unwrap();
    drop(input);
    short.open().unwrap();
    wait_for_outlet(&short, |state| state.page.is_some());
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
            "capacity": 1,
            "accepted": state.accepted,
            "queued_rows": state.page.as_ref().unwrap().batch.num_rows(),
            "blocked_publishers": state.blocked.len(),
            "yielded_publishers": state.first_page_yields,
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
        assert_eq!(state.retired_producers, 2);
        assert_eq!(state.accepted, pages.len());
        assert!(state.blocked.is_empty() && state.page.is_none() && state.remainder.is_none());
    }
    long.close().unwrap();
    println!(
        "TiForth Slow Client {}",
        serde_json::json!({"scenario": "resume", "held": held, "pages": pages, "rows": rows, "retired_producers": 2}),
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
    for start in [0, 32] {
        let read = reads.recv_timeout(TIMEOUT).expect("native input read");
        assert_eq!(read.start_ts, SNAPSHOT_TS);
        read.end
            .send(ReadEnd::Page(rows_from(start, true)))
            .unwrap();
    }
    // The first page slots into the held outlet. One task is publishing the
    // second page and the peer is actually inside the transport's next read.
    let pending = reads.recv_timeout(TIMEOUT).expect("third native read");
    let (release, held) = mpsc::channel();
    pending
        .end
        .send(ReadEnd::Cancel {
            release: Some(held),
        })
        .unwrap();
    wait_for_outlet(&executor, |state| {
        state.accepted == 1
            && state.page.is_some()
            && state.remainder.is_none()
            && state.blocked.len() == 1
            && state.first_page_yields.len() == 1
            && state.retired_producers == 0
    });
    assert!(!pending.request.is_cancelled());
    let outlet = executor.run.as_ref().unwrap().scope.outlet.clone();
    parent
        .sql_killer()
        .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
    assert!(stopped.recv_timeout(TIMEOUT).expect("native read saw KILL"));
    assert!(pending.request.is_cancelled());
    assert!(!sibling.is_cancelled());
    // Hold the read after it has seen cancellation. The blocked sink has
    // already retired, and the group must still wait for its reading peer.
    wait_for_outlet(&executor, |state| {
        state.closed && !state.finished && state.retired_producers == 1
    });
    {
        let state = lock(&outlet.state);
        assert_eq!(state.accepted, 1);
        assert!(state.blocked.is_empty() && state.page.is_none() && state.remainder.is_none());
    }
    release.send(()).unwrap();
    wait_for_outlet(&executor, |state| {
        state.finished && state.retired_producers == 2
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
            "capacity": 1,
            "accepted_before_kill": 1,
            "blocked_publishers_before_kill": 1,
            "pending_read_ordinal": 3,
            "pending_read_thread": pending.thread,
            "native_read_cancellation": pending.request.is_cancelled(),
            "retired_while_read_held": 1,
            "retired_after_read_release": 2,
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
    wait_for_outlet(&executor, |state| state.parked && state.accepted == 1);
    // Either task can win the one slot. Keep what the writer was promised.
    let first = {
        let state = lock(&executor.run.as_ref().unwrap().scope.outlet.state);
        state
            .page
            .as_ref()
            .unwrap()
            .batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0)
    };
    assert!(matches!(first, 1 | 33));
    steps.send(Err(storage_failure())).unwrap();
    wait_for_outlet(&executor, |state| state.finished);
    {
        let state = lock(&executor.run.as_ref().unwrap().scope.outlet.state);
        assert_eq!(
            state.accepted, 1,
            "a late publish followed the storage failure"
        );
        assert!(state.blocked.is_empty() && !state.closed);
    }
    assert_writer_rows(&mut executor, first..=first + 4, 5);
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
            assert!(stopped.recv_timeout(TIMEOUT).unwrap());
        } else {
            first.end.send(ReadEnd::StorageError).unwrap();
        }
        assert!(stopped.recv_timeout(TIMEOUT).unwrap());
        // The other BP task is waiting for the source mutex. Even after
        // cancellation, the task that owns the refill must await its I/O.
        assert!(!lock(&executor.run.as_ref().unwrap().scope.outlet.state).finished);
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

#[test]
fn push_two_tasks_peer_retirement_cannot_replace_original_bp_error() {
    for failing_task in [0, 1] {
        let (mut executor, _, _) = scripted_reader();
        executor.dop = 2;
        let memory = tidb_tiforth_statement::bind(&executor.statement).unwrap();
        let (fragment, _, _) = executor.fragment(&memory, Arc::default()).unwrap();
        let progress = fragment.progress();
        let mut tasks = fragment.tasks(2).unwrap();
        let invalid = Arc::new(RecordBatch::new_empty(Arc::new(ArrowSchema::empty())));
        let origin = futures::executor::block_on(tasks.remove(failing_task).run(
            || Ok::<_, ExecError>(()),
            || std::future::ready(Ok(Some(invalid.clone()))),
            |_| async { panic!("invalid input reached the writer") },
        ));
        let Err(PushError::Projection(error)) = origin else {
            panic!("the catalog pipe must reject a missing input column");
        };
        let error = diagnostic(&executor.statement, error);
        let expected = crate::driver::DriverError::from(error.clone()).to_mysql_error();
        let peer = futures::executor::block_on(tasks.pop().unwrap().run(
            || Ok::<_, ExecError>(()),
            || async { panic!("cancelled BP peer read more input") },
            |_| async { panic!("cancelled BP peer published") },
        ))
        .unwrap();
        assert!(matches!(peer, TaskEnd::PeerCancelled));
        let outlet = Arc::new(Outlet::new(3, Proof::Off, Arc::default()));
        let (complete, done) = mpsc::channel();
        let group = ProducerGroup {
            outlet: outlet.clone(),
            statement: executor.statement.clone(),
            dop: 2,
            join: Mutex::new(GroupJoin {
                remaining: 2,
                peer_cancelled: false,
            }),
            complete,
            progress,
            meters: executor.meters.clone(),
            input_cols: 2,
            output_cols: 2,
        };
        // BP already cancelled its shared executor. Only the originating
        // task owns the error, and the host may retire it second.
        group.retire(Ok(peer));
        assert!(!lock(&outlet.state).finished);
        assert!(done.try_recv().is_err());
        group.retire(Err(error));
        done.try_recv().expect("both tasks retired");
        let actual =
            crate::driver::DriverError::from(outlet.take(1, &mut Proof::Off).err().unwrap())
                .to_mysql_error();
        assert_eq!(actual, expected);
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
    steps.send(Ok(rows_from(0, true))).unwrap();
    steps.send(Ok(rows_from(32, false))).unwrap();
    steps.send(Err(storage_failure())).unwrap();
    executor.open().unwrap();
    // Force the third read to fail before the writer takes anything.
    wait_for_outlet(&executor, |state| state.finished && state.accepted == 1);
    assert_writer_rows(&mut executor, 1..=32, 32);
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
    for start in [0, 32, 64] {
        steps.send(Ok(rows_from(start, true))).unwrap();
    }
    executor.open().unwrap();
    assert_writer_rows(&mut executor, 1..=7, 7);
    wait_for_outlet(&executor, |state| {
        state.parked && state.accepted == 2 && state.page.is_some() && state.remainder.is_some()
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
        state.finished && state.closed && state.page.is_none() && state.remainder.is_none()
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
        let state = lock(&executor.run.as_ref().unwrap().scope.outlet.state);
        [
            Arc::downgrade(state.page.as_ref().unwrap()),
            Arc::downgrade(&state.remainder.as_ref().unwrap().0),
        ]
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
    // Only the scoped notification can wake the blocked third publish here.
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
    Arc::new(Outlet::new(3, Proof::Off, Arc::default()).with_help())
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
                            done.finish(1, false, StageCounts::default());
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
        dop: 1,
        join: Mutex::new(GroupJoin {
            remaining: 1,
            peer_cancelled: false,
        }),
        complete,
        progress: PushProgress::default(),
        meters: StageMeters::default(),
        input_cols: 0,
        output_cols: 0,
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
        Ok(TaskEnd::Finished)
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
            dop: 1,
            join: Mutex::new(GroupJoin {
                remaining: 1,
                peer_cancelled: false,
            }),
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
                Poll::Ready(Ok(TaskEnd::Finished))
            } else {
                Poll::Pending
            }
        });
        group.spawn(producer);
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
