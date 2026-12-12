//! A request has already reached the native client's physical dispatch. Its
//! response stays pending until the test answers or the client drops it.

use std::any::Any;
use std::collections::HashMap;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use tidb_copr::cop_paging::{CopRuntimeConfig, NativeCopTransport};
use tidb_copr::query_transport::{send_request, QueryOperation};
use tidb_txnkv::driver::tikv_store::{store_runtime, TikvStore};
use tidb_txnkv::{
    CancelHandle, KeyRange, KvRequestMetadata, PartitionedKeyRanges, QueryResponseError,
    RequestType, Response, StatementKvContext, StoreType, TransportRequest,
};
use tikv_client::proto::{coprocessor, kvrpcpb};
use tikv_client::tikv::{Client, KvConnect, KvStore, MockSafePointKv, Request};
use tokio::sync::oneshot;

const WATCHDOG: Duration = Duration::from_secs(5);

struct PendingRpc {
    entered: mpsc::Sender<()>,
    reply: oneshot::Receiver<()>,
}

#[derive(Clone, Default)]
struct LocalClient(Arc<Mutex<HashMap<u64, PendingRpc>>>);

impl LocalClient {
    fn arm(&self, start_ts: u64) -> (mpsc::Receiver<()>, oneshot::Sender<()>) {
        let (entered, received) = mpsc::channel();
        let (release, reply) = oneshot::channel();
        self.0
            .lock()
            .unwrap()
            .insert(start_ts, PendingRpc { entered, reply });
        (received, release)
    }
}

#[tonic::async_trait]
impl KvConnect for LocalClient {
    type KvClient = Self;

    async fn connect(&self, _address: &str) -> tikv_client::Result<Self> {
        Ok(self.clone())
    }
}

#[tonic::async_trait]
impl Client for LocalClient {
    async fn dispatch(&self, req: &dyn Request) -> tikv_client::Result<Box<dyn Any>> {
        if req.as_any().is::<kvrpcpb::StoreSafeTsRequest>() {
            return Ok(Box::<kvrpcpb::StoreSafeTsResponse>::default());
        }
        let req = req.as_any().downcast_ref::<coprocessor::Request>().unwrap();
        let rpc = self
            .0
            .lock()
            .unwrap()
            .remove(&req.start_ts)
            .expect("one dispatch per read");
        rpc.entered.send(()).unwrap();
        // The receiver lives only in this physical RPC future. Its sender
        // observes closure if the native caller drops the pending operation.
        rpc.reply
            .await
            .map_err(|_| tikv_client::Error::ContextCanceled)?;
        Ok(Box::new(coprocessor::Response {
            data: prost::bytes::Bytes::copy_from_slice(&req.start_ts.to_be_bytes()),
            ..Default::default()
        }))
    }
}

fn request(
    start_ts: u64,
    scope: Arc<CancelHandle>,
    details: Arc<tikv_client::util::ExecDetails>,
) -> TransportRequest {
    let mut metadata = KvRequestMetadata::default();
    metadata.request_type = RequestType::Dag;
    metadata.store_type = StoreType::TiKv;
    metadata.start_ts = start_ts;
    metadata.keep_order = true;
    metadata.paging.enabled = false;
    metadata.concurrency = 1;
    metadata.key_ranges = Some(Arc::new(PartitionedKeyRanges::new_non_partitioned(vec![
        KeyRange {
            start_key: b"a".to_vec().into(),
            end_key: b"b".to_vec().into(),
        },
    ])));
    TransportRequest::new(metadata, scope).with_kv_context(StatementKvContext {
        exec_details: Some(details),
        ..Default::default()
    })
}

#[derive(Clone, Copy)]
enum Stop {
    Cancel,
    Close,
}

fn check_inflight_rpc(stop: Stop) {
    let client = LocalClient::default();
    let first = client.arm(101);
    let sibling = client.arm(102);
    let (_rpc, pd, cluster) = tidb_unistore::mock::new(Vec::new()).unwrap();
    tidb_unistore::cluster::bootstrap_with_single_store(&cluster);
    let runtime = store_runtime().unwrap();
    let kv = runtime.block_on(async {
        let config = tikv_client::Config::default();
        let pd = tikv_client::PdRpcClient::new_with_pd_client(config.clone(), client, pd, true)
            .await
            .unwrap();
        KvStore::new_with_pd_client(Arc::new(pd), Arc::new(MockSafePointKv::new()), config)
            .await
            .unwrap()
    });
    let store = Arc::new(TikvStore::new(runtime, kv));
    // Both reads share a store and statement, and own distinct open scopes.
    let statement = Arc::new(CancelHandle::default());
    let first_scope = statement.request_child();
    let sibling_scope = statement.request_child();
    let sibling_stats = Arc::new(tikv_client::util::ExecDetails::default());
    let mut transport = NativeCopTransport::new(store, CopRuntimeConfig::default());
    let mut first_iter = send_request(
        &mut transport,
        &request(101, first_scope.clone(), Arc::default()),
        QueryOperation::Select,
        None,
        None,
    )
    .unwrap();
    let mut sibling_iter = send_request(
        &mut transport,
        &request(102, sibling_scope.clone(), sibling_stats.clone()),
        QueryOperation::Select,
        None,
        None,
    )
    .unwrap();
    // Drop the gates before the iterators on any assertion failure so a
    // broken cancellation path also has bounded cleanup.
    let ((first_entered, first_reply), (sibling_entered, sibling_reply)) = (first, sibling);
    first_entered
        .recv_timeout(WATCHDOG)
        .expect("first physical RPC entered");
    sibling_entered
        .recv_timeout(WATCHDOG)
        .expect("sibling physical RPC entered");

    let (finished, joined) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let outcome = match stop {
            Stop::Cancel => {
                first_scope.cancel();
                first_iter.next().map(|_| ())
            }
            Stop::Close => first_iter.close(),
        };
        // Closing the native concurrent iterator joins its cop workers.
        drop(first_iter);
        finished.send(outcome).unwrap();
    });
    let result = joined.recv_timeout(WATCHDOG);
    let first_dropped = first_reply.is_closed();
    let sibling_pending = !sibling_reply.is_closed();
    // Explicit release on failure is cleanup, never a successful observation.
    drop(first_reply);
    let sibling_released = sibling_reply.send(()).is_ok();
    worker.join().unwrap();

    assert_eq!(
        result.expect("iterator worker must join before the watchdog"),
        match stop {
            Stop::Cancel => Err(QueryResponseError::Cancelled),
            Stop::Close => Ok(()),
        }
    );
    assert!(first_dropped, "joined worker left its native RPC active");
    assert!(sibling_pending && sibling_released);
    assert!(!statement.is_cancelled() && !sibling_scope.is_cancelled());
    assert_eq!(
        &sibling_iter.next().unwrap().unwrap().data[..],
        &102_u64.to_be_bytes()
    );
    assert!(sibling_iter.next().unwrap().is_none());
    sibling_iter.close().unwrap();
    assert!(sibling_stats.snapshot().wait_kv_response_duration_ns > 0);
}

#[test]
fn cancellation_drops_the_active_dispatch_and_joins() {
    check_inflight_rpc(Stop::Cancel);
}

#[test]
fn close_drops_the_active_dispatch_and_joins() {
    check_inflight_rpc(Stop::Close);
}
