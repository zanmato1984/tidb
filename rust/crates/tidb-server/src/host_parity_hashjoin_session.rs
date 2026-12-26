//! Normal QuerySession entry, with the pinned host's embedded MVCC store.
use super::QuerySession;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{env, fs, io::Write};
use tidb_datatype::Datum;
use tidb_executor::stmt_ctx_build::StmtCtxSession;
use tidb_session::{
    domain::{mock_store::MockStoreDomain, resultset_source::ResultSetSource},
    Session,
};
use tidb_sqlkiller::KillSignal;
use tidb_terror::MysqlError;

#[derive(Deserialize)]
struct Fixture {
    setup: Vec<String>,
    queries: Vec<Query>,
}

#[derive(Deserialize)]
struct Query {
    id: String,
    sql: String,
}

fn value(datum: Datum) -> Value {
    match datum {
        Datum::Null => Value::Null,
        Datum::Int(value) => json!(value),
        other => panic!("unexpected result datum {other:?}"),
    }
}

fn run(
    session: &mut Session,
    query: &Query,
    cancel: bool,
) -> (Vec<Value>, Vec<Vec<Value>>, Vec<usize>, Option<MysqlError>) {
    let killer = session.sql_killer();
    let stmt = QuerySession::parse_statement(session, &query.sql).unwrap();
    let mut result = match QuerySession::execute_stmt(session, &query.sql, &stmt) {
        Ok(result) => result.unwrap(),
        Err(error) => return (Vec::new(), Vec::new(), Vec::new(), Some(error.into())),
    };
    let source = result.source();
    let mut batch = source.next_batch(32);
    let types = source.field_types().to_vec();
    let fields = source.fields().unwrap();
    assert_eq!(types.len(), fields.len());
    let fields = fields
        .into_iter()
        .zip(types)
        .map(|(field, ty)| {
            json!({
                "schema": field.schema, "table": field.table, "org_table": field.org_table,
                "org_name": field.org_name, "empty_org_name": field.empty_org_name,
                "name": field.name, "type": ty.code().mysql_type(), "flags": ty.raw_flags(),
                "width": ty.flen(), "decimal": ty.decimal(), "charset": ty.charset_name(),
                "collation": ty.collation_name(),
            })
        })
        .collect();
    let mut rows = Vec::new();
    let mut pages = Vec::new();
    let failure = loop {
        match batch {
            Ok(page) if page.is_empty() => break source.finish().err(),
            Ok(page) => {
                pages.push(page.len());
                rows.extend(
                    page.into_iter()
                        .map(|row| row.into_iter().map(value).collect()),
                );
                if cancel && pages.len() == 1 {
                    eprintln!("TIFORTH_HASHJOIN_SQL_KILL rows={}", rows.len());
                    killer.send_kill_signal(KillSignal::QueryInterrupted);
                }
                batch = source.next_batch(32);
            }
            Err(error) => break Some(error),
        }
    };
    let close = source.close().err();
    (fields, rows, pages, failure.or(close))
}

#[test]
#[ignore = "run by the TiForth HashJoin session replay"]
fn hashjoin_session() {
    let fixture: Fixture =
        serde_json::from_slice(&fs::read(env::var_os("TIFORTH_HASHJOIN_INPUT").unwrap()).unwrap())
            .unwrap();
    let mut out = fs::File::create(env::var_os("TIFORTH_HASHJOIN_OUTPUT").unwrap()).unwrap();
    let domain = MockStoreDomain::create().unwrap();
    let mut session = domain.new_session().unwrap();
    let spill_dir = env::var_os("TIFORTH_HASHJOIN_SPILL_PATH");
    if let Some(path) = spill_dir {
        let storage =
            tidb_spill_storage::SpillStorage::open(tidb_spill_storage::SpillStorageSpec {
                path: path.into(),
                quota_bytes: -1,
                encryption: "plaintext".parse().unwrap(),
            })
            .unwrap();
        session.set_spill_storage(std::sync::Arc::new(storage));
        session
            .run("SET GLOBAL tidb_enable_tmp_storage_on_oom = ON")
            .unwrap();
    }
    session.run("USE test").unwrap();
    for sql in &fixture.setup {
        session
            .run(sql)
            .unwrap_or_else(|err| panic!("{sql}: {err:?}"));
    }
    let allocator = if cfg!(feature = "jemalloc") {
        "jemalloc"
    } else {
        "platform"
    };
    let cancel = env::var("TIFORTH_HASHJOIN_CANCEL").as_deref() == Ok("on");
    let on = |name: &str| env::var(name).as_deref() == Ok("on");
    let fail = on("TIFORTH_HASHJOIN_FAIL_BUILD");
    let _test = tidb_executor::driver::JoinTest {
        fail_build: fail,
        force_spill: on("TIFORTH_HASHJOIN_FORCE_SPILL"),
        spill_target: env::var("TIFORTH_HASHJOIN_SPILL_TARGET")
            .ok()
            .map(|bytes| bytes.parse().expect("a positive byte count")),
    }
    .begin();
    for query in &fixture.queries {
        if (cancel || fail) && query.id != "signed_inner" {
            continue;
        }
        session
            .session_memory_ref()
            .set_route_statement(Some(format!("{}:1", query.id).into()));
        eprintln!("TIFORTH_HASHJOIN_BEGIN {}", query.id);
        let (fields, rows, pages, failure) = run(&mut session, query, cancel);
        let error = failure.map(|error| {
            json!({
                "code":error.code, "sqlstate": std::str::from_utf8(&error.state).unwrap(),
            })
        });
        let session_bytes = session
            .session_memory_ref()
            .session_tracker()
            .bytes_consumed();
        session.session_memory_ref().set_route_statement(None);
        eprintln!("TIFORTH_HASHJOIN_END {}", query.id);

        let reuse = (cancel || fail).then(|| {
            let query = Query {
                id: "reuse".into(),
                sql: "SELECT 7".into(),
            };
            let (_, rows, _, error) = run(&mut session, &query, false);
            assert!(error.is_none());
            rows
        });
        let record = json!({
            "id":query.id, "sql":query.sql, "allocator":allocator, "fields":fields, "rows":rows, "pages":pages, "error":error,
            "session_bytes":session_bytes, "reuse":reuse,
            "runtime_allocator":super::legacy_cursor::process_allocator_type(),
        });
        serde_json::to_writer(&mut out, &record).unwrap();
        writeln!(out).unwrap();
    }
}
