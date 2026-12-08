//! Replay live Session selection with an externally controlled TCP peer.

use std::env;
use std::io;
use std::net::SocketAddr;
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Duration;

use serde::Deserialize;
use serde_json::json;
use tidb_session::Session;
use tidb_sqlkiller::KillSignal;

use super::tiforth_digest_native_sql::{run, SocketRestrictedSql};

const TIMEOUT: Duration = Duration::from_secs(20);

#[derive(Deserialize)]
struct Fixture {
    setup: Vec<String>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    sql: String,
}

fn configure(session: &mut Session) {
    for sql in [
        "SET tidb_executor_concurrency = 1",
        "SET tidb_projection_concurrency = 1",
        "SET tidb_enable_vectorized_expression = OFF",
        "SET tidb_enable_collect_execution_info = OFF",
        "SET collation_connection = 'utf8mb4_bin'",
    ] {
        session
            .run(sql)
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
    }
}

fn session(fixture: &Fixture, native_peer: Option<SocketAddr>) -> Session {
    let mut session = Session::new();
    configure(&mut session);
    session.set_process_privilege(true);
    if let Some(address) = native_peer {
        session.set_restricted_sql_executor(Arc::new(SocketRestrictedSql(address)));
    }
    for sql in &fixture.setup {
        session
            .run(sql)
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
    }
    session
}

fn expect_control(expected: &str) {
    let mut actual = String::new();
    io::stdin().read_line(&mut actual).unwrap();
    assert_eq!(actual.trim_end(), expected);
}

#[test]
fn digest_sql_session_switch() {
    let Some(input) = env::var_os("TIFORTH_DIGEST_SESSION_INPUT") else {
        return;
    };
    let fixture: Fixture = serde_json::from_slice(&std::fs::read(input).unwrap()).unwrap();
    let native_peer = env::var("TIFORTH_DIGEST_NATIVE_PEER")
        .ok()
        .map(|address| address.parse().unwrap());
    let ordered = fixture
        .cases
        .iter()
        .find(|case| case.id == "ordered")
        .unwrap();
    let local = fixture
        .cases
        .iter()
        .find(|case| case.id == "local-only")
        .unwrap();

    for case in &fixture.cases {
        if case.id == "ordered" {
            thread::scope(|scope| {
                let fixture = &fixture;
                let worker = scope.spawn(move || {
                    let mut session = session(fixture, native_peer);
                    println!("DIGEST_SESSION_BEGIN {}", case.id);
                    run(&mut session, &case.id, &case.sql)
                });
                expect_control("cluster-read-pending");
                assert!(!worker.is_finished());
                let mut independent = Session::new();
                configure(&mut independent);
                independent
                    .run("CREATE TABLE digest_progress (id INT PRIMARY KEY, label VARCHAR(8))")
                    .unwrap();
                independent
                    .run("INSERT INTO digest_progress VALUES (1, 'x')")
                    .unwrap();
                println!("DIGEST_SESSION_PROGRESS_BEGIN");
                let progressed = run(
                    &mut independent,
                    "independent",
                    "SELECT CRC32(label) AS advanced FROM digest_progress",
                );
                assert_eq!(progressed["output"]["rows"], json!([["2363233923"]]));
                assert!(!worker.is_finished());
                println!("DIGEST_SESSION_PROGRESS_DONE");
                worker.join().unwrap();
            });
        } else {
            let mut session = session(&fixture, native_peer);
            println!("DIGEST_SESSION_BEGIN {}", case.id);
            run(&mut session, &case.id, &case.sql);
        }
    }

    if env::var_os("TIFORTH_DIGEST_SESSION_CANCEL").is_some() {
        thread::scope(|scope| {
            let (killer_send, killer_receive) = mpsc::channel();
            let fixture = &fixture;
            let worker = scope.spawn(move || {
                let mut session = session(fixture, native_peer);
                killer_send.send(session.sql_killer()).unwrap();
                println!("DIGEST_SESSION_BEGIN cancelled");
                let outcome = run(&mut session, "cancelled", &ordered.sql);
                assert_eq!(outcome["output"]["error"], 1317);
                println!("DIGEST_SESSION_BEGIN after-cancel");
                run(&mut session, "after-cancel", &local.sql)
            });
            let killer = killer_receive.recv_timeout(TIMEOUT).unwrap();
            expect_control("cancel-cluster-read");
            killer.send_kill_signal(KillSignal::QueryInterrupted);
            println!("DIGEST_SESSION_KILL_SENT");
            worker.join().unwrap();
        });
    }
}
