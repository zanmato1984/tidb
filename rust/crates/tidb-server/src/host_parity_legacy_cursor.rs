//! Exercise prepared sessions and the MySQL server's binary FETCH writer in process.
use super::*;
use serde_json::{json, Value};
use std::{env, fs};
use tidb_format_textrow::result_encoder::ResultEncoder;
use tidb_session::domain::mock_store::MockStoreDomain;

#[derive(Default)]
struct Packets(Vec<Vec<u8>>);

impl crate::resultset_writer::ResultSetSink for Packets {
    fn write_payload(&mut self, payload: &[u8]) -> Result<(), MysqlError> {
        self.0.push(payload.to_vec());
        Ok(())
    }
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
        let prep = registry.get(statement_id).unwrap().statement.clone();
        let GeneralExecuteOutcome::Rows(mut result) =
            QuerySession::execute_general(&mut session, &prep, &[]).unwrap()
        else {
            panic!("prepared SELECT returned no rows")
        };
        let encoder = ResultEncoder::null();
        let (cursor, delivery) = match execute_with_cursor(&mut result, true) {
            Executed::Detached(source, (capacity, max_chunk_size)) => {
                let cursor =
                    LazyCursorState::wrap_with_lazy_cursor(source, capacity, max_chunk_size);
                (
                    CursorResultSet::Lazy(cursor.expect("open lazy cursor")),
                    "lazy",
                )
            }
            Executed::Cursor(cursor) => (cursor, "materialized"),
            Executed::CursorFailed(error) => panic!("server cursor failed: {error:?}"),
            _ => unreachable!("a cursor was asked for"),
        };
        drop(result);
        let mut metadata = vec![];
        write_column_info(cursor.columns(), &encoder, &mut vec![], |field| {
            metadata.push(field.iter().map(|b| format!("{b:02x}")).collect::<String>());
            Ok::<_, MysqlError>(())
        })
        .unwrap();
        assert_eq!(metadata.remove(0), format!("{width:02x}"));
        assert_eq!(metadata.len(), width);
        assert!(registry.open_cursor(statement_id, cursor).is_none());
        let opened = QuerySession::wire_status(&session)
            .with(SERVER_STATUS_CURSOR_EXISTS)
            .bits();
        let execute_warning_count = QuerySession::warning_count(&session);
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
            let mut out = Packets::default();
            let mut cursor = registry
                .take_cursor(fetch_id)
                .expect("FETCH must resolve the live prepared handle");
            let completed = cursor
                .write_fetch(&mut out, size, encoder.clone())
                .expect("server cursor FETCH failed");
            let status = if completed {
                flags
                    .with(SERVER_STATUS_LAST_ROW_SEND)
                    .without(SERVER_STATUS_CURSOR_EXISTS)
            } else {
                flags.with(SERVER_STATUS_CURSOR_EXISTS)
            };
            let eof = status.bits();
            assert_eq!(eof & 0xc0, if completed { 0x80 } else { 0x40 });
            let fetched = out.0.len();
            assert!(fetched <= page_size && (completed || fetched == page_size));
            sizes.push(fetched);
            statuses.push(eof);
            rows.extend(out.0.iter().map(|packet| binary_row(packet, width)));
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
