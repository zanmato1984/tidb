//! Normal QuerySession entry, with the pinned host's embedded MVCC store.
use super::QuerySession;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{env, fs, io::Write};
use tidb_datatype::Datum;
use tidb_executor::{stmt_ctx_build::StmtCtxSession, tiforth_window_probe};
use tidb_session::{
    domain::{mock_store::MockStoreDomain, resultset_source::ResultSetSource},
    Session,
};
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
    #[serde(default)]
    before: Vec<String>,
    #[serde(default)]
    capture_warnings: bool,
}

fn value(datum: Datum) -> Value {
    match datum {
        Datum::Null => Value::Null,
        Datum::Int(value) => json!(value),
        Datum::UInt(value) => json!(value),
        Datum::String(value) => json!(String::from_utf8_lossy(value.bytes())),
        Datum::Bytes(value) => json!(String::from_utf8_lossy(&value)),
        Datum::Enum(value, _) => json!({
            "name": String::from_utf8_lossy(value.name_bytes()), "ordinal": value.value(),
        }),
        Datum::Json(value) => {
            let mut binary = String::new();
            for byte in value.encoded() {
                use std::fmt::Write;
                write!(binary, "{byte:02x}").unwrap();
            }
            json!({"binary": binary, "text": value.to_string()})
        }
        other => panic!("unexpected result datum {other:?}"),
    }
}

fn run(
    session: &mut Session,
    query: &Query,
) -> (Vec<Value>, Vec<Vec<Value>>, Vec<usize>, Option<MysqlError>) {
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
                batch = source.next_batch(32);
            }
            Err(error) => break Some(error),
        }
    };
    let close = source.close().err();
    (fields, rows, pages, failure.or(close))
}

#[test]
#[ignore = "run by the TiForth window session replay"]
fn window_session() {
    let fixture: Fixture =
        serde_json::from_slice(&fs::read(env::var_os("TIFORTH_WINDOW_INPUT").unwrap()).unwrap())
            .unwrap();
    let mut out = fs::File::create(env::var_os("TIFORTH_WINDOW_OUTPUT").unwrap()).unwrap();
    let domain = MockStoreDomain::create().unwrap();
    let mut session = domain.new_session().unwrap();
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
    let cancel = env::var("TIFORTH_WINDOW_CANCEL").as_deref() == Ok("on");
    for query in &fixture.queries {
        if cancel && query.id != "json_arrayagg" {
            continue;
        }
        for sql in &query.before {
            session.run(sql).unwrap_or_else(|err| panic!("{sql}: {err:?}"));
        }
        let subject = tidb_executor::driver::begin_subject(session.session_memory_ref());
        let probe = tiforth_window_probe::begin(session.session_memory_ref(), cancel);
        eprintln!("TIFORTH_WINDOW_BEGIN {}", query.id);
        let (fields, rows, pages, failure) = run(&mut session, query);
        let error_text = failure.as_ref().map(|error| error.message.clone());
        let error = failure.map(|error| {
            json!({
                "code":error.code, "sqlstate": std::str::from_utf8(&error.state).unwrap(),
            })
        });
        let session_bytes = session
            .session_memory_ref()
            .session_tracker()
            .bytes_consumed();
        let observation = probe.snapshot();
        drop(probe);
        drop(subject);
        eprintln!("TIFORTH_WINDOW_END {}", query.id);

        let warnings = query.capture_warnings.then(|| {
            let query = Query {
                id: "warnings".into(),
                sql: "SHOW WARNINGS".into(),
                before: Vec::new(),
                capture_warnings: false,
            };
            let (_, rows, _, failure) = run(&mut session, &query);
            assert!(failure.is_none());
            rows
        });
        let reuse = cancel.then(|| {
            let query = Query {
                id: "reuse".into(),
                sql: "SELECT 7".into(),
                before: Vec::new(),
                capture_warnings: false,
            };
            let (_, rows, _, error) = run(&mut session, &query);
            assert!(error.is_none());
            rows
        });
        let record = json!({
            "id":query.id, "sql":query.sql, "allocator":allocator, "fields":fields, "rows":rows, "pages":pages, "error":error,
            "session_bytes":session_bytes, "probe":observation, "reuse":reuse,
            "warnings":warnings, "error_text":error_text,
        });
        serde_json::to_writer(&mut out, &record).unwrap();
        writeln!(out).unwrap();
    }
}
