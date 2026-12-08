//! Native Session SQL through the original retriever and a controlled TCP peer.

use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tidb_datatype::Datum;
use tidb_executor::StmtOutput;
use tidb_session::{Session, StmtResult};
use tidb_sqlescape::SqlArg;
use tidb_sqlexec::{ExecutionContext, OptionFuncAlias, RestrictedSqlExecutor};

#[path = "digest_wire.rs"]
mod digest_wire;

use digest_wire::{DigestQuery, DigestReply, encode_frame, frame_length};

const TIMEOUT: Duration = Duration::from_secs(10);
const LOCAL: &str = "select digest, digest_text from information_schema.statements_summary union distinct select digest, digest_text from information_schema.statements_summary_history";
const CLUSTER: &str = "select digest, digest_text from information_schema.cluster_statements_summary union distinct select digest, digest_text from information_schema.cluster_statements_summary_history";
const SQL: &str = r#"SELECT TIDB_DECODE_SQL_DIGESTS('["remote","local","remote","missing",4,null]', 12) AS decoded"#;
const RESULT: &str = r#"["select t fro...","select 12","select t fro...",null,null,null]"#;

fn read_frame<T: DeserializeOwned>(stream: &mut TcpStream) -> io::Result<(T, Vec<u8>)> {
    let mut header = [0; 4];
    stream.read_exact(&mut header)?;
    let mut payload = vec![0; frame_length(header)?];
    stream.read_exact(&mut payload)?;
    let value = serde_json::from_slice(&payload).map_err(io::Error::other)?;
    Ok((value, payload))
}

pub(super) struct SocketRestrictedSql(pub(super) SocketAddr);

impl RestrictedSqlExecutor for SocketRestrictedSql {
    fn parse_with_params(
        &self,
        _: &dyn ExecutionContext,
        sql: &str,
        _: &[SqlArg<'_>],
    ) -> tidb_sqlexec::Result<tidb_ast::Stmt> {
        Err(format!("unparsed {sql}").into())
    }

    fn exec_restricted_stmt(
        &self,
        _: &dyn ExecutionContext,
        _: &tidb_ast::Stmt,
        _: &[OptionFuncAlias],
    ) -> tidb_sqlexec::Result<(Vec<Vec<Datum>>, Vec<tidb_resolve::ResultFieldRef>)> {
        Err("this peer accepts restricted SQL and parameters".into())
    }

    fn exec_restricted_sql(
        &self,
        _: &dyn ExecutionContext,
        options: &[OptionFuncAlias],
        sql: &str,
        arguments: &[SqlArg<'_>],
    ) -> tidb_sqlexec::Result<(Vec<Vec<Datum>>, Vec<tidb_resolve::ResultFieldRef>)> {
        assert!(options.is_empty());
        let request = DigestQuery {
            sql: sql.to_owned(),
            arguments: arguments
                .iter()
                .map(|arg| match arg {
                    SqlArg::String(bytes) => String::from_utf8(bytes.to_vec()).unwrap(),
                    _ => panic!("digest argument must be a string"),
                })
                .collect(),
        };
        let mut stream = TcpStream::connect_timeout(&self.0, TIMEOUT)?;
        stream.set_read_timeout(Some(TIMEOUT))?;
        stream.set_write_timeout(Some(TIMEOUT))?;
        stream.write_all(&encode_frame(&request)?)?;
        match read_frame::<DigestReply>(&mut stream)?.0 {
            DigestReply::Rows(rows) => Ok((
                rows.into_iter()
                    .map(|row| {
                        row.iter()
                            .map(|value| Datum::new_string_datum(value.as_str()))
                            .collect()
                    })
                    .collect(),
                Vec::new(),
            )),
            DigestReply::Error(message) => Err(message.into()),
        }
    }
}

struct Peer(TcpListener);

impl Peer {
    fn new() -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        Self(listener)
    }

    fn session(&self, process_privilege: bool) -> Session {
        let mut session = Session::new();
        session.set_user("digest_reader@%".into(), "digest_reader@localhost".into());
        session.set_process_privilege(process_privilege);
        session.set_restricted_sql_executor(Arc::new(SocketRestrictedSql(
            self.0.local_addr().unwrap(),
        )));
        session
    }

    fn request(&self, original: &str, digests: &[&str]) -> TcpStream {
        let deadline = Instant::now() + TIMEOUT;
        let mut stream = loop {
            match self.0.accept() {
                Ok((stream, remote)) => {
                    assert!(remote.ip().is_loopback());
                    break stream;
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    assert!(Instant::now() < deadline, "timed out receiving {original}");
                    thread::sleep(Duration::from_millis(1));
                }
                Err(error) => panic!("{error}"),
            }
        };
        stream.set_nonblocking(false).unwrap();
        stream.set_read_timeout(Some(TIMEOUT)).unwrap();
        stream.set_write_timeout(Some(TIMEOUT)).unwrap();
        let (mut request, bytes) = read_frame::<DigestQuery>(&mut stream).unwrap();
        let sql = format!(
            "{original} where digest in ({})",
            vec!["%?"; digests.len()].join(",")
        );
        assert_eq!(request.sql, sql);
        request.arguments.sort_unstable();
        assert_eq!(request.arguments, digests);
        println!(
            "DIGEST_NATIVE_REQUEST {}",
            String::from_utf8(bytes).unwrap()
        );
        stream
    }

    fn assert_no_request(&self) {
        assert!(matches!(self.0.accept(), Err(error) if error.kind() == io::ErrorKind::WouldBlock));
    }
}

fn reply(mut stream: TcpStream, response: DigestReply) {
    stream.write_all(&encode_frame(&response).unwrap()).unwrap();
}

fn text(rows: Vec<Vec<Datum>>) -> Vec<Vec<Option<String>>> {
    rows.into_iter()
        .map(|row| {
            row.into_iter()
                .map(|datum| {
                    (!datum.is_null())
                        .then(|| String::from_utf8(datum.to_bytes().unwrap()).unwrap())
                })
                .collect()
        })
        .collect()
}

pub(super) fn run(session: &mut Session, name: &str, sql: &str) -> Value {
    let output =
        match session.run_with_columns(sql) {
            Ok(StmtOutput::Rows { columns, rows }) => {
                let fields: Vec<_> = columns.into_iter().map(|(name, ty)| {
                json!({"name": name, "type": ty.code().mysql_type(), "flags": ty.raw_flags(),
                       "width": ty.flen(), "decimal": ty.decimal(),
                       "charset": ty.charset_name(), "collation": ty.collation_name()})
            }).collect();
                json!({"rows": text(rows), "fields": fields})
            }
            Ok(_) => panic!("unexpected SQL entry point result"),
            Err(error) => {
                let error = error.to_mysql_error();
                json!({"error": error.code, "state": std::str::from_utf8(&error.state).unwrap(),
                   "message": error.message})
            }
        };
    let StmtResult::Rows(warnings) = session.run("SHOW WARNINGS").unwrap() else {
        panic!("missing SHOW WARNINGS")
    };
    let result = json!({"case": name, "sql": sql, "output": output, "warnings": text(warnings)});
    println!("DIGEST_SQL_RESULT {result}");
    result
}

#[test]
fn native_digest_restricted_queries_cross_loopback_and_keep_original_results() {
    let peer = Peer::new();
    let mut session = peer.session(true);
    let mut denied = peer.session(false);
    let denied = run(&mut denied, "no-process-privilege", SQL);
    assert_eq!(denied["output"]["error"], 1227);
    for (name, query, output) in [
        (
            "null-input",
            "SELECT TIDB_DECODE_SQL_DIGESTS(NULL) AS decoded",
            Value::Null,
        ),
        (
            "json-null",
            "SELECT TIDB_DECODE_SQL_DIGESTS('null') AS decoded",
            json!("[]"),
        ),
        (
            "empty-list",
            "SELECT TIDB_DECODE_SQL_DIGESTS('[]') AS decoded",
            json!("[]"),
        ),
        (
            "unselected-if",
            r#"SELECT IF(0, TIDB_DECODE_SQL_DIGESTS('["remote"]'), 'skipped') AS decoded"#,
            json!("skipped"),
        ),
    ] {
        assert_eq!(
            run(&mut session, name, query)["output"]["rows"],
            json!([[output]])
        );
    }
    let invalid = run(
        &mut session,
        "invalid-json",
        r#"SELECT TIDB_DECODE_SQL_DIGESTS('{"a":1}') AS decoded"#,
    );
    assert_eq!(invalid["output"]["rows"], json!([[null]]));
    assert_eq!(
        invalid["warnings"],
        json!([[
            "Warning",
            "1210",
            "The argument can't be unmarshalled as JSON array: '{\"a\":1}'"
        ]])
    );
    peer.assert_no_request();

    thread::scope(|scope| {
        let (sent, received) = mpsc::channel();
        let peer_ref = &peer;
        let worker = scope.spawn(move || {
            let mut session = peer_ref.session(true);
            sent.send(run(&mut session, "ordered-deduplicated-reads", SQL))
                .unwrap();
        });
        reply(
            peer.request(LOCAL, &["local", "missing", "remote"]),
            DigestReply::Rows(vec![["local".into(), "select 12".into()]]),
        );
        let waiting = peer.request(CLUSTER, &["missing", "remote"]);
        assert!(matches!(
            received.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        let mut other = Session::new();
        assert_eq!(
            run(&mut other, "other-sql-during-read", "SELECT 42 AS n")["output"]["rows"],
            json!([["42"]])
        );
        assert!(matches!(
            received.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        reply(
            waiting,
            DigestReply::Rows(vec![[
                "remote".into(),
                "select t from normalized_remote".into(),
            ]]),
        );
        let result = received.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(result["output"]["rows"], json!([[RESULT]]));
        assert_eq!(result["warnings"], json!([]));
        worker.join().unwrap();
    });
    peer.assert_no_request();

    thread::scope(|scope| {
        let worker = scope.spawn(|| {
            let mut session = peer.session(true);
            let result = run(
                &mut session,
                "restricted-query-error",
                r#"SELECT TIDB_DECODE_SQL_DIGESTS('["remote"]') AS decoded"#,
            );
            assert_eq!(result["output"]["rows"], json!([[null]]));
            assert_eq!(result["warnings"][0][0], "Warning");
            assert_eq!(result["warnings"][0][1], "1105");
            assert!(
                result["warnings"][0][2]
                    .as_str()
                    .unwrap()
                    .ends_with("digest peer read failure")
            );
            assert_eq!(result["warnings"].as_array().unwrap().len(), 1);
        });
        reply(peer.request(LOCAL, &["remote"]), DigestReply::Rows(vec![]));
        reply(
            peer.request(CLUSTER, &["remote"]),
            DigestReply::Error("digest peer read failure".into()),
        );
        worker.join().unwrap();
    });
    peer.assert_no_request();
}

#[test]
fn native_digest_retriever_leaves_the_restricted_read_pending_after_kill() {
    let peer = Peer::new();
    thread::scope(|scope| {
        let (killer_sent, killer_received) = mpsc::channel();
        let (sent, received) = mpsc::channel();
        let peer_ref = &peer;
        let worker = scope.spawn(move || {
            let mut session = peer_ref.session(true);
            killer_sent.send(session.sql_killer()).unwrap();
            sent.send(run(&mut session, "pending-native-kill", SQL))
                .unwrap();
        });
        reply(
            peer.request(LOCAL, &["local", "missing", "remote"]),
            DigestReply::Rows(vec![["local".into(), "select 12".into()]]),
        );
        let mut waiting = peer.request(CLUSTER, &["missing", "remote"]);
        killer_received
            .recv_timeout(TIMEOUT)
            .unwrap()
            .send_kill_signal(tidb_sqlkiller::KillSignal::QueryInterrupted);
        waiting
            .set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        let mut unexpected = [0];
        let err = waiting.read(&mut unexpected).unwrap_err();
        assert!(matches!(
            err.kind(),
            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
        ));
        assert!(matches!(
            received.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        println!(
            "DIGEST_NATIVE_PENDING_AFTER_KILL socket_read={:?}",
            err.kind()
        );
        reply(
            waiting,
            DigestReply::Rows(vec![[
                "remote".into(),
                "select t from normalized_remote".into(),
            ]]),
        );
        let result = received.recv_timeout(TIMEOUT).unwrap();
        if let Some(code) = result["output"]["error"].as_u64() {
            assert_eq!(code, 1317);
        } else {
            assert_eq!(result["output"]["rows"], json!([[RESULT]]));
        }
        worker.join().unwrap();
    });
    peer.assert_no_request();
}
