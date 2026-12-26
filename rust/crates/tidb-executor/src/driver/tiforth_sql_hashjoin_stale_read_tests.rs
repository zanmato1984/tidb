//! Exercise both native children across Close/Open of the same SQL HashJoin.
use super::super::tests::{is_adapter, native_projection, CopSnapshot, GrantRecording};
use super::*;
use std::time::Duration;
use tidb_datatype::Datum;
use tidb_store_driver_txn::cluster_storage::{ClusterTableStorage, MutationBuffer};
use tidb_txnkv::{
    CancelHandle, Client, QueryResponseError, QueryResultSubset, Response, TransportBinding,
    TransportRequest,
};

const TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug)]
struct JoinReads {
    // This inner join finishes its build before opening the probe child.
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
            if !self.request.unary_cancellation().wait_timeout(TIMEOUT) {
                return Err(QueryResponseError::Source("join read missed Close".into()));
            }
            self.reads.late_pages.fetch_add(1, Ordering::SeqCst);
        }
        let (start, side) = if self.ordinal <= self.reads.blocked {
            (100, self.ordinal)
        } else {
            (200, self.ordinal - self.reads.blocked - 1)
        };
        // Distinct handles identify each side of a match.
        let handle_offset = if side == 0 { 0 } else { 1_000 };
        let rows = (start..start + 32)
            .map(|key| vec![Datum::Int(handle_offset + key), Datum::Int(key)])
            .collect::<Vec<_>>();
        Ok(Some(crate::test_region::canned_rows(&rows)))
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

fn inner_join(ctx: &crate::StmtContext) -> Box<dyn Executor> {
    let (_, left, meta) = native_projection(ctx);
    let (_, right, _) = native_projection(ctx);
    let input = InputBinding {
        schema: Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("k", DataType::Int64, true),
        ])),
        key: 1,
    };
    let binding = JoinBinding {
        inputs: [input.clone(), input],
        input_ids: [1, 2],
        build: 0,
        output_offsets: vec![0, 2],
        output_schema: Arc::new(ArrowSchema::new(vec![
            Field::new("lid", DataType::Int64, false),
            Field::new("rid", DataType::Int64, false),
        ])),
        output: Box::new([
            OutputColumn::Input(InputColumn::left(0)),
            OutputColumn::Input(InputColumn::right(0)),
        ]),
        tasks: tiforth_tasks(NativeWorkers::HashJoin {
            concurrency: 1,
            v2: false,
        }),
        v2: false,
        join_type: LogicalJoinType::Inner,
    };
    let BuiltJoin::Delegated(join) = executor(
        binding,
        [left, right],
        meta,
        ctx,
        3,
        false,
        &Arc::default(),
    )
    .unwrap() else {
        panic!("expected delegated HashJoin over the native table readers")
    };
    join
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
        let store =
            ClusterTableStorage::new(MutationBuffer::new(), Arc::new(Mutex::new(CopSnapshot)))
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

        join.open().unwrap();
        reading.recv_timeout(TIMEOUT).expect("join reader entered");
        assert!(
            statement.stmt_tracker().bytes_consumed() > baseline.0,
            "{stage}: live reader uncharged"
        );
        // Any old build rows in the probe case have already been admitted.
        // Watch only what the blocked native call publishes after retirement.
        let recording = GrantRecording::start(&statement);
        join.close().unwrap();
        let grants = recording.finish();
        assert!(
            !grants.iter().any(is_adapter),
            "{stage}: late page was frozen"
        );
        assert_eq!(
            reads.late_pages.load(Ordering::SeqCst),
            1,
            "{stage}: late reply"
        );
        assert_eq!(
            reads.opened.load(Ordering::SeqCst),
            blocked + 1,
            "{stage}: opened"
        );
        assert_eq!(
            reads.retired.load(Ordering::SeqCst),
            blocked + 1,
            "{stage}: retired"
        );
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
        let grants = recording.finish();
        assert!(
            grants.iter().any(is_adapter),
            "{stage}: fresh pages must be frozen"
        );
        join.close().unwrap();
        assert_eq!(reads.retired.load(Ordering::SeqCst), blocked + 3);
        assert_eq!(usage(), baseline, "{stage}: reopened charges after Close");
    }
}
