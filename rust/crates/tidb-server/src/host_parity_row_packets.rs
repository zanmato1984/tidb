//! Replay real serialized storage responses as the store's answers to the Rust reader.
use super::row_corpus::observe;
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::BTreeMap,
    env, fs,
    sync::{Arc, Mutex},
};
use tidb_session::domain::mock_store::MockStoreDomain;
use tikv_client::proto::coprocessor::{Request, Response};

#[derive(Deserialize)]
struct Packet {
    response_hex: String,
    columns: Vec<String>,
}

#[test]
#[ignore = "requires an independently captured storage SelectResponse archive"]
fn consume_tikv_diagnostics() {
    let input = env::var_os("TIFORTH_TIDB_PACKET_INPUT").unwrap();
    let packets: BTreeMap<String, Packet> =
        serde_json::from_slice(&fs::read(input).unwrap()).unwrap();
    let domain = MockStoreDomain::create().unwrap();
    let mut observations = BTreeMap::new();
    for (index, (id, packet)) in packets.into_iter().enumerate() {
        let mut session = domain.new_session().unwrap();
        let table = format!("diagnostic_replay_{index}");
        let columns = packet
            .columns
            .iter()
            .enumerate()
            .map(|(index, ty)| {
                assert!(matches!(
                    ty.as_str(),
                    "BIGINT" | "BIGINT UNSIGNED" | "VARBINARY(20)"
                ));
                format!("c{index} {ty}")
            })
            .collect::<Vec<_>>()
            .join(",");
        let nulls = vec!["NULL"; packet.columns.len()].join(",");
        for sql in [
            "USE test".to_owned(),
            "SET tidb_enable_collect_execution_info=OFF".to_owned(),
            format!("CREATE TABLE {table} ({columns})"),
            format!("INSERT INTO {table} VALUES ({nulls})"),
        ] {
            let setup = observe(&mut session, &sql, false, 32);
            assert!(setup["error"].is_null(), "{id}: setup {setup}");
        }
        let mut bytes = packet.response_hex.as_bytes().chunks_exact(2);
        let raw: Vec<_> = bytes
            .by_ref()
            .map(|byte| u8::from_str_radix(std::str::from_utf8(byte).unwrap(), 16).unwrap())
            .collect();
        assert!(bytes.remainder().is_empty());
        let table_id = observe(
            &mut session,
            &format!("SELECT TIDB_TABLE_ID FROM information_schema.tables WHERE table_schema='test' AND table_name='{table}'"),
            false,
            32,
        );
        let table_id = table_id["rows"][0][0].as_i64().expect("the table's id");
        let undelivered = Arc::new(Mutex::new(Some(raw)));
        let replay = Arc::clone(&undelivered);
        domain
            .stack()
            .rpc
            .set_response_hook(Some(Arc::new(move |request, response| {
                let Some(request) = request.as_any().downcast_ref::<Request>() else {
                    return;
                };
                let response = response.downcast_mut::<Response>().unwrap();
                let reads_table = request.tp == 103
                    && request.ranges.iter().any(|range| {
                        tidb_tablecodec::table_key::decode_table_id(&range.start) == table_id
                    });
                if reads_table {
                    if let Some(raw) = replay.lock().unwrap().take() {
                        response.data = raw.into();
                    }
                }
            })));
        let statement = observe(&mut session, &format!("SELECT * FROM {table}"), false, 32);
        domain.stack().rpc.set_response_hook(None);
        assert!(
            undelivered.lock().unwrap().is_none(),
            "{id}: no DistSQL reader asked for the packet"
        );
        let diagnostics = observe(&mut session, "SHOW WARNINGS", false, 32);
        assert!(
            diagnostics["error"].is_null(),
            "{id}: SHOW WARNINGS {diagnostics}"
        );
        observations.insert(
            id,
            json!({"response_hex":packet.response_hex,
            "statement":statement,"show_warnings":diagnostics}),
        );
    }
    fs::write(
        env::var_os("TIFORTH_TIDB_PACKET_OUTPUT").unwrap(),
        serde_json::to_vec(&observations).unwrap(),
    )
    .unwrap();
}
