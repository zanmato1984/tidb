//! Replay real serialized storage responses at the Rust reader's receive boundary.
use super::row_corpus::observe;
use serde::Deserialize;
use serde_json::json;
use std::{collections::BTreeMap, env, fs};
use tidb_session::domain::mock_store::MockStoreDomain;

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
        tidb_executor::cop_reader::row_parity_replay_response(raw);
        let statement = observe(&mut session, &format!("SELECT * FROM {table}"), false, 32);
        assert!(
            tidb_executor::cop_reader::row_parity_replay_consumed(),
            "{id}: no DistSQL reader consumed the packet"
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
