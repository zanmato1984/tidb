//! Exercise prepared sessions and the MySQL server's binary FETCH writer in process.
use super::*;
use serde_json::{Value, json};
use std::{env, fs};
use tidb_session::domain::{mock_store::MockStoreDomain, resultset_source::TryDetach};

#[cfg(feature = "jemalloc")]
#[global_allocator]
static SERVER_ALLOCATOR: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;
#[cfg(not(feature = "jemalloc"))]
#[global_allocator]
static SERVER_ALLOCATOR: std::alloc::System = std::alloc::System;

pub(super) fn process_allocator_type() -> &'static str {
    std::any::type_name_of_val(&SERVER_ALLOCATOR)
}


#[derive(Default)]
struct Packets(Vec<Vec<u8>>);

impl ConnectionPacketOutput for Packets {
    fn write_packet(&mut self, sequence: u8, payload: &[u8]) -> Result<u8, MysqlConnectionError> {
        assert_eq!(usize::from(sequence), self.0.len() + 1);
        self.0.push(payload.to_vec());
        Ok(sequence.wrapping_add(1))
    }
}
fn status(packet: &[u8]) -> u16 {
    assert_eq!(packet.len(), 5);
    assert_eq!(packet[0], 0xfe);
    u16::from_le_bytes([packet[3], packet[4]])
}
fn binary_row(data: &[u8], width: usize) -> Value {
    assert_eq!(data[0], 0);
    let nulls = data[1];
    let mut values = data[2..].chunks_exact(8);
    let row: Vec<_> = (0..width)
        .map(|i| {
            if nulls & (1 << (i + 2)) != 0 {
                Value::Null
            } else {
                json!(i64::from_le_bytes(
                    values.next().unwrap().try_into().unwrap()
                ))
            }
        })
        .collect();
    assert!(values.next().is_none() && values.remainder().is_empty());
    json!(row)
}

#[test]
#[ignore = "original binary cursors over a real prepared SQL session"]
fn fetch_seventeen() {
    let input: Value =
        serde_json::from_slice(&fs::read(env::var("TIFORTH_LEGACY_INPUT").unwrap()).unwrap())
            .unwrap();
    let mut subjects: Vec<_> = input["queries"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|spec| spec["prepared"] == true)
        .cloned()
        .collect();
    if let Some(path) = env::var_os("TIFORTH_UNIT_FIXTURES") {
        let catalog: Vec<Value> = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        subjects.push(
            catalog
                .into_iter()
                .find(|spec| spec["id"] == "composition/cursor")
                .expect("original composed cursor fixture"),
        );
    }
    let mut results = json!({});
    for spec in subjects {
        let id = spec["id"].as_str().unwrap();
        let requested = spec["fetch"]
            .as_u64()
            .or_else(|| spec["fetch"][0].as_u64())
            .expect("original fetch size");
        let requested = u32::try_from(requested).unwrap();
        let domain = MockStoreDomain::create().unwrap();
        let mut session = domain.new_session().unwrap();
        let mut commands = vec![
            "USE test",
            "SET NAMES utf8mb4 COLLATE utf8mb4_bin",
            "SET sql_mode='STRICT_TRANS_TABLES',tidb_enable_lazy_cursor_fetch=1,tidb_opt_projection_push_down=0,tidb_projection_concurrency=1,tidb_executor_concurrency=1,tidb_max_chunk_size=32,tidb_init_chunk_size=32,tidb_enable_collect_execution_info=OFF",
        ];
        let blacklist: Vec<_> = spec["blacklist"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| {
                let name = item.as_str().unwrap();
                assert!(name.bytes().all(|byte| byte.is_ascii_alphanumeric()));
                format!("INSERT INTO mysql.expr_pushdown_blacklist(name,store_type) VALUES ('{name}','tikv')")
            })
            .collect();
        if !blacklist.is_empty() {
            commands.extend(blacklist.iter().map(String::as_str));
            commands.push("ADMIN RELOAD EXPR_PUSHDOWN_BLACKLIST");
        }
        commands.extend(
            spec["setup"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s.as_str().unwrap()),
        );
        for sql in commands {
            let node = QuerySession::parse_statement(&mut session, sql).unwrap();
            assert!(
                QuerySession::execute_stmt(&mut session, sql, &node)
                    .unwrap()
                    .is_none(),
                "{sql}"
            );
        }
        assert!(QuerySession::enable_lazy_cursor_fetch(&session));
        let sql = spec["sql"].as_str().unwrap();
        let prep = QuerySession::prepare_general(&mut session, sql).unwrap();
        assert_eq!(prep.parameter_count(), 0);
        let width = prep.result_fields().len();
        let mut registry = PreparedStatementRegistry::default();
        let statement_id = registry.insert(prep).unwrap();
        let mut bytes = Vec::from(statement_id.to_le_bytes());
        bytes.push(crate::prepared_statement::CURSOR_TYPE_READ_ONLY);
        bytes.extend(1u32.to_le_bytes());
        let command =
            crate::prepared_statement::decode_prepared_statement_execute(&bytes, 0, None).unwrap();
        assert_eq!(
            command.cursor_flags,
            crate::prepared_statement::CURSOR_TYPE_READ_ONLY
        );
        let prep = registry
            .get(command.statement_id)
            .unwrap()
            .statement
            .clone();
        let GeneralExecuteOutcome::Rows(mut result) =
            QuerySession::execute_general(&mut session, &prep, &[]).unwrap()
        else {
            panic!("prepared SELECT returned no rows")
        };
        let framing = WireFraming {
            protocol_41: true,
            deprecate_eof: false,
        };
        let encoder = ResultEncoder::null();
        let mut out = Packets::default();
        let (cursor, delivery) = match result.try_detach() {
            TryDetach::Detached(source) => {
                let authority = result.take_cursor_materialization().unwrap();
                drop(result);
                let cursor = open_lazy_cursor(
                    source,
                    (authority.init_chunk_size, authority.max_chunk_size),
                    QuerySession::wire_status(&session),
                    QuerySession::warning_count(&session),
                    &mut out,
                    framing,
                    encoder.clone(),
                )
                .ok()
                .expect("open lazy cursor");
                (cursor, "lazy")
            }
            TryDetach::NotDetached => {
                let cursor = open_prepared_cursor(&mut result, &mut out, framing, encoder.clone())
                    .ok()
                    .expect("materialize cursor while the statement owns its account");
                drop(result);
                (cursor, "materialized")
            }
            TryDetach::Failed(error) => panic!("server cursor detach failed: {error:?}"),
        };
        assert!(registry.open_cursor(command.statement_id, cursor).is_none());
        assert_eq!(out.0.len(), width + 2);
        assert_eq!(out.0[0], [width as u8]);
        let metadata: Vec<_> = out.0[1..width + 1]
            .iter()
            .map(|field| field.iter().map(|b| format!("{b:02x}")).collect::<String>())
            .collect();
        let open_eof = out.0.last().unwrap();
        let opened = status(open_eof);
        let execute_warning_count = u16::from_le_bytes([open_eof[1], open_eof[2]]);
        assert_eq!(opened & 0xc0, 0x40);
        let mut rows = vec![];
        let mut sizes = vec![];
        let mut statuses = vec![];
        let mut fetch = Vec::from(statement_id.to_le_bytes());
        fetch.extend(requested.to_le_bytes());
        let (fetch_id, size) = decode_prepared_statement_fetch(&fetch).unwrap();
        assert_eq!(size, requested);
        let page_size = size as usize;
        let flags = QuerySession::wire_status(&session);
        loop {
            out.0.clear();
            let mut cursor = registry
                .take_cursor(fetch_id)
                .expect("FETCH must resolve the live prepared handle");
            let completed = cursor
                .write_fetch(
                    &mut out,
                    size,
                    framing.result_set(flags.with(SERVER_STATUS_CURSOR_EXISTS), 0, encoder.clone()),
                    framing.result_set(
                        flags
                            .with(SERVER_STATUS_LAST_ROW_SEND)
                            .without(SERVER_STATUS_CURSOR_EXISTS),
                        0,
                        encoder.clone(),
                    ),
                )
                .ok()
                .expect("server cursor FETCH failed");
            let eof = status(out.0.last().unwrap());
            assert_eq!(eof & 0xc0, if completed { 0x80 } else { 0x40 });
            let fetched = out.0.len() - 1;
            assert!(fetched <= page_size && (completed || fetched == page_size));
            sizes.push(fetched);
            statuses.push(eof);
            rows.extend(
                out.0[..fetched]
                    .iter()
                    .map(|packet| binary_row(packet, width)),
            );
            if completed {
                break;
            }
            assert!(registry.open_cursor(fetch_id, cursor).is_none());
        }
        assert!(registry.take_cursor(fetch_id).is_none());
        assert!(registry.remove(statement_id, &mut session).is_some());
        assert!(registry.get(statement_id).is_none());
        results[id] = json!({"sql":sql,"fetch_size":size,"execute_status":opened,"metadata_hex":metadata,
            "statuses":statuses,"rows_per_fetch":sizes,"rows":rows,"delivery":delivery,
            "execute_warning_count":execute_warning_count,"warning_count":QuerySession::warning_count(&session)});
    }
    fs::write(
        env::var("TIFORTH_LEGACY_RESULT").unwrap(),
        serde_json::to_vec(&results).unwrap(),
    )
    .unwrap();
}
