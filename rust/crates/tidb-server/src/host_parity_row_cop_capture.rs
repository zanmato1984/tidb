//! Capture the request the SQL planner sent and the key/value pairs visible to that request.
use prost::Message;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tidb_session::domain::mock_store::MockStoreDomain;
use tikv_client::proto::coprocessor::{Request, Response};
use tikv_client::proto::kvrpcpb::ScanRequest;

const TIKV_TEST: &str = "coprocessor::endpoint::tests::tiforth_sql_storage_requests";

fn endpoint(binary: &std::path::Path, id: &str, request: &Value, mode: &str) -> (Value, Response) {
    let temp = tempfile::tempdir().expect("native TiKV request directory");
    let input = temp.path().join("request.json");
    let output = temp.path().join("endpoint.json");
    std::fs::write(
        &input,
        serde_json::to_vec(&json!({"cases":[{"id":id,"requests":[request]}]})).unwrap(),
    )
    .unwrap();
    let run = std::process::Command::new(binary)
        .args(["--exact", "--ignored", TIKV_TEST])
        .env("TIFORTH_RUST_PUSHED_REQUESTS", &input)
        .env("TIFORTH_RUST_PUSHED_REPORT", &output)
        .output()
        .expect("launch the native TiKV Endpoint unit test");
    assert!(
        run.status.success(),
        "TiKV endpoint {id}: {} {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let report: Value = serde_json::from_slice(&std::fs::read(output).unwrap()).unwrap();
    assert_eq!(report["cases"].as_array().unwrap().len(), 1);
    let case = &report["cases"][0];
    assert_eq!(case["id"], id);
    assert_eq!(case["requests"].as_array().unwrap().len(), 1);
    let pair = &case["requests"][0];
    assert_eq!(pair["outer_request_hex"], request["outer_request_hex"]);
    assert_eq!(pair["readback"], request["records"]);
    let hex = pair[mode]["outer_response_hex"]
        .as_str()
        .expect("raw TiKV response");
    let mut raw = Vec::with_capacity(hex.len() / 2);
    for pair in hex.as_bytes().chunks_exact(2) {
        raw.push(u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap());
    }
    assert_eq!(raw.len() * 2, hex.len());
    let response = Response::decode(&raw[..]).expect("decode the actual endpoint reply");
    assert_eq!(super::hex(&response.data), pair[mode]["packet_hex"]);
    (pair.clone(), response)
}

pub(super) struct Capture {
    domain: Arc<MockStoreDomain>,
    requests: Arc<Mutex<Vec<Value>>>,
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.domain.stack().rpc.set_response_hook(None);
    }
}

impl Capture {
    pub(super) fn requested(id: &str) -> bool {
        match std::env::var("TIFORTH_ROW_COP_CASES") {
            Ok(cases) => cases.split(',').any(|case| case == id),
            Err(_) => std::env::var_os("TIFORTH_TIKV_PUSHDOWN_TEST").is_some(),
        }
    }

    pub(super) fn for_subject(
        domain: &Arc<MockStoreDomain>,
        id: &str,
        connection: u64,
        tables: Vec<i64>,
    ) -> Self {
        assert_ne!(
            connection, 0,
            "the subject must have a native SQL connection ID"
        );
        let binary = std::env::var_os("TIFORTH_TIKV_PUSHDOWN_TEST").map(std::path::PathBuf::from);
        let mode = if std::env::var("TIDB_TIFORTH_ENABLED").as_deref() == Ok("on") {
            "on"
        } else {
            "off"
        };
        let id = id.to_owned();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let collected = Arc::clone(&requests);
        let rpc = &domain.stack().rpc;
        let store = Arc::clone(rpc.handler());
        rpc.set_response_hook(Some(Arc::new(move |request, response| {
            let Some(request) = request.as_any().downcast_ref::<Request>() else {
                return;
            };
            let response = response.downcast_mut::<Response>().unwrap();
            let range_tables: Vec<_> = request
                .ranges
                .iter()
                .map(|r| tidb_tablecodec::table_key::decode_table_id(&r.start))
                .collect();
            if request.tp != 103
                || (request.connection_id != 0 && request.connection_id != connection)
                || range_tables.is_empty()
                || !range_tables.iter().all(|id| tables.contains(id))
            {
                return;
            }
            let dag = tidb_proto::tipb::DagRequest::decode(&request.data[..])
                .expect("decode the SQL-issued DAG");
            if !dag.executors.iter().any(|op| op.selection.is_some()) {
                return;
            }
            let mut records = std::collections::BTreeMap::new();
            for range in &request.ranges {
                let scan = store.kv_scan(&ScanRequest {
                    context: request.context.clone(),
                    start_key: range.start.to_vec(),
                    end_key: range.end.to_vec(),
                    version: request.start_ts,
                    limit: u32::MAX,
                    ..ScanRequest::default()
                });
                assert!(scan.region_error.is_none(), "{:?}", scan.region_error);
                for pair in scan.pairs {
                    assert!(
                        pair.error.is_none(),
                        "unexpected locked row in read-only SQL fixture"
                    );
                    if let Some(previous) = records.insert(pair.key, pair.value.clone()) {
                        assert_eq!(
                            previous, pair.value,
                            "inconsistent visibility across request ranges"
                        );
                    }
                }
            }
            let records: Vec<_> = records.into_iter().map(|(key, value)| {
                json!({"key_hex":super::hex(&key),"value_hex":super::hex(&value)})
            }).collect();
            let mut observed = json!({
                "outer_request_hex":super::hex(&request.encode_to_vec()),
                "records":records, "read_ts":request.start_ts,
                "connection_id":request.connection_id, "sql_connection_id":connection,
                "table_ids":range_tables, "prewrite_ts":1, "commit_ts":2,
            });
            if let Some(binary) = &binary {
                assert!(
                    request.tasks.is_empty(),
                    "the unit endpoint expects a regular unary request"
                );
                let (pair, answer) = endpoint(binary, &id, &observed, mode);
                observed["endpoint"] = pair;
                observed["delivered_mode"] = json!(mode);
                observed["delivered_data_hex"] = json!(super::hex(&answer.data));
                *response = answer;
            }
            collected.lock().unwrap().push(observed);
        })));
        Self {
            domain: Arc::clone(domain),
            requests,
        }
    }

    pub(super) fn finish(self) -> Vec<Value> {
        self.domain.stack().rpc.set_response_hook(None);
        std::mem::take(&mut *self.requests.lock().unwrap())
    }
}
