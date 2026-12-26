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
        // Go's `Datum.ToString` text, as TiForth's Go window oracle records
        // these columns (tidb-window `oracle_test.go`).
        datum @ (Datum::Decimal(_)
        | Datum::Real(_)
        | Datum::Float32(_)
        | Datum::Time(_)
        | Datum::Duration(_)) => json!(datum.sql_string().unwrap()),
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
            session
                .run(sql)
                .unwrap_or_else(|err| panic!("{sql}: {err:?}"));
        }
        session
            .session_memory_ref()
            .set_route_statement(Some(format!("{}:1", query.id).into()));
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
        session.session_memory_ref().set_route_statement(None);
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

/// Keeps all but `free` threads of the public CPU pool busy until released.
struct StarvedPool(std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>);

impl StarvedPool {
    fn leave(free: usize) -> Self {
        // The pool's size, as tidb_goruntime::worker_pool sizes it.
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .max(2);
        let gate = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let (started, blocked) = std::sync::mpsc::channel();
        let busy = workers.saturating_sub(free);
        for _ in 0..busy {
            let (gate, started) = (gate.clone(), started.clone());
            tidb_goruntime::worker_pool::enqueue_public(Box::new(move || {
                started.send(()).unwrap();
                let (open, changed) = &*gate;
                let mut open = open.lock().unwrap();
                while !*open {
                    open = changed.wait(open).unwrap();
                }
            }));
        }
        for _ in 0..busy {
            blocked
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("a pool worker took a blocker");
        }
        Self(gate)
    }

    fn release(&self) {
        let (open, changed) = &*self.0;
        *open.lock().unwrap() = true;
        changed.notify_all();
    }
}

impl Drop for StarvedPool {
    fn drop(&mut self) {
        self.release();
    }
}

#[derive(Deserialize)]
struct StarvedFixture {
    free: Vec<usize>,
    deadline_secs: u64,
    queries: Vec<Query>,
}

/// #refine:#49 A0, counterexample 7: with only `free` public pool threads
/// left, each statement must finish before the deadline. A statement that
/// misses it is recorded as hung, then the pool is released so it can end.
#[test]
#[ignore = "run by the #49 starved pool replay"]
fn window_session_starved_pool() {
    let fixture: Fixture =
        serde_json::from_slice(&fs::read(env::var_os("TIFORTH_WINDOW_INPUT").unwrap()).unwrap())
            .unwrap();
    let starved: StarvedFixture =
        serde_json::from_slice(&fs::read(env::var_os("TIFORTH_STARVED_INPUT").unwrap()).unwrap())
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
    // The replay's arm without help; the test hook is the only switch.
    let _without_help = (env::var("TIFORTH_PARTITION_WINDOW_HELP").as_deref() == Ok("off"))
        .then(tiforth_window_probe::without_help);
    for free in &starved.free {
        for query in &starved.queries {
            for sql in &query.before {
                session
                    .run(sql)
                    .unwrap_or_else(|err| panic!("{sql}: {err:?}"));
            }
            let pool = std::sync::Arc::new(StarvedPool::leave(*free));
            let (finished, watched) = std::sync::mpsc::channel::<()>();
            let watchdog = {
                let pool = pool.clone();
                let deadline = std::time::Duration::from_secs(starved.deadline_secs);
                std::thread::spawn(move || {
                    let hung = watched.recv_timeout(deadline).is_err();
                    pool.release();
                    hung
                })
            };
            eprintln!("TIFORTH_WINDOW_BEGIN {} free={free}", query.id);
            let nexts = tiforth_window_probe::record_aggregate_nexts();
            let started = std::time::Instant::now();
            let (_, rows, pages, failure) = run(&mut session, query);
            let elapsed_ms = started.elapsed().as_millis();
            // Which threads called each TiForth aggregate's Next.
            let aggregate_nexts = nexts.take();
            drop(nexts);
            let _ = finished.send(());
            let hung = watchdog.join().unwrap();
            drop(pool);
            eprintln!("TIFORTH_WINDOW_END {} free={free}", query.id);
            let error = failure.map(|error| error.message);
            let explain = Query {
                id: "explain".into(),
                sql: format!("EXPLAIN {}", query.sql),
                before: Vec::new(),
                capture_warnings: false,
            };
            let (_, plan, _, _) = run(&mut session, &explain);
            let record = json!({
                "id": query.id, "sql": query.sql, "free": free, "hung": hung, "plan": plan,
                "elapsed_ms": elapsed_ms, "rows": rows, "pages": pages, "error": error,
                "aggregate_nexts": aggregate_nexts,
            });
            serde_json::to_writer(&mut out, &record).unwrap();
            writeln!(out).unwrap();
        }
    }
}
