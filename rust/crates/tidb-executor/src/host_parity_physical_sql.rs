// Run the archived keys through the existing SQL executor's empty native fixture.
use super::{statement_replay, Fixture};
use serde_json::{json, Value};
use std::{env, fs};
use tidb_kv::storage::TableStorage;
use tidb_txnkv::Key;

fn bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn hex(value: &[u8]) -> String {
    value.iter().map(|b| format!("{b:02x}")).collect()
}

/// Go unistore `buildPrewriteLock` stores an old-format row value as v2
/// (`encodeFromOldRow`). Upstream Rust unistore stores it as written, so the
/// archived Go records are converted before they reach the native store.
fn go_unistore_row_value(key: &[u8], value: Vec<u8>) -> Vec<u8> {
    let key = tidb_rowcodec::remove_keyspace_prefix(
        key,
        tidb_config_kerneltype::is_classic(),
        tidb_intest::IN_TEST,
        tidb_txnkv::standalone_tidb(),
    );
    if !tidb_rowcodec::is_row_key(key) {
        return value;
    }
    assert!(!value.is_empty(), "empty encoded table row");
    if tidb_rowcodec::is_new_format(&value) {
        return value;
    }
    let (mut ids, mut datums) = (Vec::new(), Vec::new());
    let mut input = value.as_slice();
    while input.len() > 1 {
        let (rest, id) = tidb_codec::decode_one(input).unwrap();
        let (rest, datum) = tidb_codec::decode_one(rest).unwrap();
        ids.push(id.get_int64());
        datums.push(datum);
        input = rest;
    }
    let mut encoded = Vec::new();
    tidb_rowcodec::encode_row(
        Some(&tidb_datatype::SessionTimeZone::utc()),
        &ids,
        &datums,
        &mut encoded,
    )
    .unwrap();
    encoded
}

// Observe the actual physical reader of this SQL statement before Selection.
static READER_PAGES: std::sync::Mutex<Vec<Value>> = std::sync::Mutex::new(Vec::new());

static RECORDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn capturing() -> bool {
    RECORDING.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn is_source_reader(owner: &str) -> bool {
    capturing() && owner.ends_with("::index_usage_reporter::CopIndexUsageExec")
}

pub(crate) fn reader_page(owner: &str, page: &Value) {
    READER_PAGES
        .lock()
        .unwrap()
        .push(json!({"owner":owner,"page":page}));
}

#[test]
#[ignore = "requires the archived physical inputs and a dedicated output path"]
fn archived_selection() {
    tiforth_functions::scalar::host_parity_binding::observe_selection_mask(
        |rows, matched, unknown, widened| {
            if capturing() {
                super::trace(format_args!(
                    "physical-wire shared Selection rows={rows} true={matched} false={} unknown={unknown} widened={widened}",
                    rows - matched - unknown,
                ));
            }
        },
    );
    let inputs: Vec<Value> =
        serde_json::from_slice(&fs::read(env::var_os("TIFORTH_WIRE_SQL_INPUT").unwrap()).unwrap())
            .unwrap();
    let mut subjects = json!({});
    let switches = json!({"TIDB_TIFORTH_ENABLED": env::var("TIDB_TIFORTH_ENABLED").unwrap()});
    for input in inputs {
        let id = input["id"].as_str().unwrap();
        let table_id = input["table_id"].as_i64().unwrap();
        let mut fixture = Fixture::new();
        assert!(
            fixture.catalog.table_by_id(table_id).is_none(),
            "original table ID already occupied"
        );
        let ddl = input["ddl"].as_str().unwrap();
        // The source row-v1 keys name column IDs 28..32. Allocate those IDs in
        // the native DDL fixture, then retire the preceding empty columns with
        // KvTable's own schema operation before writing any records.
        let source_ids: Vec<i64> = serde_json::from_value(input["column_ids"].clone()).unwrap();
        let retired: Vec<String> = (1..source_ids[0]).map(|i| format!("retired_{i}")).collect();
        let prefix: Vec<String> = retired.iter().map(|c| format!("{c} BIGINT")).collect();
        let allocated_ddl = ddl.replacen("(", &format!("({},", prefix.join(",")), 1);
        let tidb_ast::Stmt::Ddl(parsed) = tidb_parser::parse(&allocated_ddl).unwrap() else {
            panic!("CREATE expected")
        };
        let tidb_ast::DdlStmt::CreateTable(create) = &*parsed else {
            panic!("CREATE expected")
        };
        let ddl_ctx = fixture.ctx(&json!({}));
        crate::ddl::create_table_in_catalog(
            create,
            &mut fixture.catalog,
            "test",
            &ddl_ctx,
            Some(table_id),
        )
        .unwrap();
        ddl_ctx.statement_memory().finish_statement();
        let Some(crate::TableEntry::Kv(table)) = fixture.catalog.table_mut_in("test", "predicates")
        else {
            panic!("missing typed native table")
        };
        let table = std::sync::Arc::make_mut(table);
        for name in &retired {
            assert_eq!(table.columns()[0].read().name.original(), name);
            table.drop_column(0);
        }
        assert_eq!(
            table
                .columns()
                .iter()
                .map(|col| col.read().id)
                .collect::<Vec<_>>(),
            source_ids
        );

        let (db_name, table) = fixture.catalog.table_by_id(table_id).unwrap();
        let observed_db = db_name.to_owned();
        let observed_id = table.table_id();
        let observed_name = table.name().to_owned();
        let fields: Vec<_> = table.columns().iter().map(|col| {
            let c = col.read();
            json!({"id":c.id, "name":c.name.original(), "offset":c.offset, "flags":c.field_type.raw_flags(), "type":c.field_type.code().mysql_type()})
        }).collect();
        let mut readback = Vec::new();
        for rec in input["records"].as_array().unwrap() {
            let key_hex = rec["key_hex"].as_str().unwrap();
            let key = Key::from_bytes(bytes(key_hex));
            let value =
                go_unistore_row_value(key.as_bytes(), bytes(rec["value_hex"].as_str().unwrap()));
            fixture.store.set(key.clone(), value).unwrap();
            let actual = fixture.store.get(&key).unwrap();
            readback.push(json!({"key_hex":hex(key.as_bytes()), "value_hex":hex(&actual)}));
        }

        let settings = json!({"blacklist":input["blacklist"], "strict":true});
        let sql = input["sql"].as_str().unwrap();
        let trace_path = env::var_os("TIFORTH_WIRE_COP_TRACE").unwrap();
        fs::write(&trace_path, "").unwrap();
        assert!(READER_PAGES.lock().unwrap().is_empty());
        RECORDING.store(true, std::sync::atomic::Ordering::Relaxed);
        let result = statement_replay::observe(&fixture, &fixture.ctx(&settings), sql, None);
        RECORDING.store(false, std::sync::atomic::Ordering::Relaxed);
        let scan_pages = std::mem::take(&mut *READER_PAGES.lock().unwrap());
        let mut requests = Vec::new();
        let mut mutations = Vec::new();
        let mut committed = Vec::new();
        for line in fs::read_to_string(trace_path).unwrap().lines() {
            let parts: Vec<_> = line.split('\t').collect();
            match parts[0] {
                "KV" => mutations.push(json!({"key_hex":parts[1],"value_hex":parts[2]})),
                "COMMIT" => committed.push(json!({"key_hex":parts[1],"value_hex":parts[2]})),
                "DAG" => {
                    let ranges: Vec<_> = parts[2..]
                        .iter()
                        .map(|range| {
                            let (a, b) = range.split_once(':').unwrap();
                            json!([a, b])
                        })
                        .collect();
                    let mut request = json!({"dag_hex":parts[1],"ranges":ranges,"records":std::mem::take(&mut mutations)});
                    if !committed.is_empty() {
                        request["committed_records"] = json!(std::mem::take(&mut committed));
                    }
                    requests.push(request);
                }
                other => panic!("unexpected native observation {other}"),
            }
        }
        assert!(mutations.is_empty());
        subjects[id] = json!({"id":id,"sql":sql,"ddl":ddl,"catalog_create_sql":allocated_ddl,"retired_columns":retired,"registered_table_id":observed_id, "registered_database":observed_db,"registered_table":observed_name,"columns":fields,
                              "readback":readback,"selection":result,"reader_pages":scan_pages,"switch_values":switches,"cop_requests":requests,"source_range":input["range"]});
    }
    fs::write(
        env::var_os("TIFORTH_WIRE_SQL_OUTPUT").unwrap(),
        serde_json::to_vec(&subjects).unwrap(),
    )
    .unwrap();
}
