//! Exercise both native children across Close/Open of the same SQL HashJoin.
use super::super::tests::{is_adapter, native_projection, CopSnapshot, GrantRecording};
use super::*;
use std::time::Duration;
use tidb_datatype::Datum;
use tidb_gocontext::GoContext;
use tidb_kv::{
    CancelHandle, Client, QueryResponseError, QueryResultSubset, Response, TransportBinding,
    TransportRequest,
};
use tidb_store_driver_txn::cluster_storage::{ClusterTableStorage, MutationBuffer};

const TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug)]
struct JoinReads {
    // The child whose first page blocks: both send their requests as the
    // join opens, the build's first.
    blocked: usize,
    opened: AtomicUsize,
    retired: AtomicUsize,
    entered: mpsc::Sender<()>,
    late_pages: AtomicUsize,
}

#[derive(Debug)]
struct JoinClient(Arc<JoinReads>);

impl Client for JoinClient {
    fn send(&self, request: &TransportRequest) -> Box<dyn Response + Send> {
        let bound = request.bind(TransportBinding::new()).unwrap();
        Box::new(JoinResponse {
            reads: self.0.clone(),
            ordinal: self.0.opened.fetch_add(1, Ordering::SeqCst),
            request: bound.request_cancellation().unwrap().clone(),
            delivered: false,
        })
    }

    fn is_request_type_supported(&self, _: i64, _: i64) -> bool {
        true
    }
}

struct JoinResponse {
    reads: Arc<JoinReads>,
    ordinal: usize,
    request: Arc<CancelHandle>,
    delivered: bool,
}

impl Response for JoinResponse {
    fn next(&mut self) -> Result<Option<QueryResultSubset>, QueryResponseError> {
        if std::mem::replace(&mut self.delivered, true) {
            return Ok(None);
        }
        // A reopened join must bind both reader requests to its new scope.
        if self.request.is_cancelled() {
            return Err(QueryResponseError::Cancelled);
        }
        if self.ordinal == self.reads.blocked {
            self.reads.entered.send(()).unwrap();
            // Model a successful result already in flight when Close cancels
            // the actual transport request. A missing cancel fails boundedly.
            if !GoContext::sleep(&self.request.context(), TIMEOUT) {
                return Err(QueryResponseError::Source("join read missed Close".into()));
            }
            self.reads.late_pages.fetch_add(1, Ordering::SeqCst);
        }
        let (start, side) = ((self.ordinal / 2 + 1) as i64 * 100, self.ordinal % 2);
        // Distinct handles identify each side of a match.
        let handle_offset = if side == 0 { 0 } else { 1_000 };
        let rows = (start..start + 32)
            .map(|key| vec![Datum::Int(handle_offset + key), Datum::Int(key)])
            .collect::<Vec<_>>();
        Ok(Some(crate::tiforth_test_store::canned_rows(&rows)))
    }

    fn close(&mut self) -> Result<(), QueryResponseError> {
        Ok(())
    }
}

impl Drop for JoinResponse {
    fn drop(&mut self) {
        self.reads.retired.fetch_add(1, Ordering::SeqCst);
    }
}

fn inner_join(ctx: &crate::StmtContext) -> SqlHashJoin {
    let (_, left, meta) = native_projection(ctx);
    let (_, right, _) = native_projection(ctx);
    let planned = PlannedJoin::inner_for_test(
        [(1, left.as_ref()), (2, right.as_ref())],
        1,
        [InputColumn::left(0), InputColumn::right(0)],
    );
    let lists: [&[Expression]; 2] = [&[]; 2];
    let scoped = ctx.clone().with_coprocessor_worker_scope();
    let boundary = Arc::default();
    let inputs = [left, right].map(SideInput::Native);
    let keeps = Some(Surroundings::default());
    let join = SegmentJoin::new(
        3, &planned, &lists, inputs, &meta, &scoped, &boundary, keeps,
    )
    .unwrap();
    SqlHashJoin::new(
        join.into(),
        None,
        planned.host_output(),
        meta,
        false,
        &boundary,
    )
}

#[test]
fn stale_read_hashjoin_retires_late_build_and_probe_pages_before_reopen() {
    for (blocked, stage) in [(0, "build"), (1, "probe")] {
        let (entered, reading) = mpsc::channel();
        let reads = Arc::new(JoinReads {
            blocked,
            entered,
            opened: 0.into(),
            retired: 0.into(),
            late_pages: 0.into(),
        });
        let store = ClusterTableStorage::new(MutationBuffer::new(), Arc::new(CopSnapshot))
            .with_client(Arc::new(JoinClient(reads.clone())));
        let statement = crate::StatementMemory::default().with_tmp_storage_on_oom(false);
        let ctx = crate::StmtContext::for_query_with_memory(statement.clone())
            .with_txn_store(Box::new(store));
        let mut join = inner_join(&ctx);
        let usage = || {
            (
                statement.stmt_tracker().bytes_consumed(),
                statement.bytes_consumed(),
            )
        };
        let baseline = usage();
        let recording = GrantRecording::start(&statement);

        join.open().unwrap();
        // The run starts with the first Next, which this thread would wait in.
        join.start().unwrap();
        reading.recv_timeout(TIMEOUT).expect("join reader entered");
        assert!(
            statement.stmt_tracker().bytes_consumed() > baseline.0,
            "{stage}: live reader uncharged"
        );
        join.close().unwrap();
        // The other child's page may be frozen, before or during Close.
        let old_pages = recording.finish().iter().filter(|g| is_adapter(g)).count();
        assert_eq!(
            reads.late_pages.load(Ordering::SeqCst),
            1,
            "{stage}: late reply"
        );
        assert_eq!(reads.opened.load(Ordering::SeqCst), 2, "{stage}: opened");
        assert_eq!(reads.retired.load(Ordering::SeqCst), 2, "{stage}: retired");
        assert_eq!(usage(), baseline, "{stage}: old charges after Close");

        let recording = GrantRecording::start(&statement);
        join.open().unwrap();
        let mut chunk = join.new_chunk();
        let mut observed = Vec::new();
        loop {
            join.next(&mut chunk).unwrap();
            if chunk.num_rows() == 0 {
                break;
            }
            for index in 0..chunk.num_rows() {
                let row = chunk.get_row(index);
                observed.push((row.get_int64(0), row.get_int64(1)));
            }
            assert!(observed.len() <= 32, "{stage}: extra reopened rows");
        }
        observed.sort_unstable();
        let expected: Vec<_> = (200..232).map(|key| (key, 1_000 + key)).collect();
        assert_eq!(observed, expected, "{stage}: reopened join keys");
        let both_pages = recording.finish().iter().filter(|g| is_adapter(g)).count();
        assert!(both_pages > 0, "{stage}: fresh pages must be frozen");
        assert!(
            2 * old_pages <= both_pages,
            "{stage}: late page was frozen: {old_pages} of {both_pages}"
        );
        join.close().unwrap();
        assert_eq!(reads.retired.load(Ordering::SeqCst), 4);
        assert_eq!(usage(), baseline, "{stage}: reopened charges after Close");
    }
}
