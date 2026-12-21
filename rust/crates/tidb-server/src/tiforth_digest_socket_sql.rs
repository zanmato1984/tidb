//! Exercise observable readiness, cancellation and ownership over TCP.

use std::net::Ipv4Addr;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use tidb_executor::tiforth_digest_socket::DigestSocket;
use tidb_session::{Session, StmtResult};

#[path = "digest_wire.rs"]
mod digest_wire;

use digest_wire::{encode_frame, frame_length, DigestQuery, DigestReply};

const TIMEOUT: Duration = Duration::from_secs(15);

async fn next_request(listener: &TcpListener, table: &str, digests: &[&str]) -> TcpStream {
    let (mut stream, address) = tokio::time::timeout(TIMEOUT, listener.accept())
        .await
        .unwrap()
        .unwrap();
    assert!(address.ip().is_loopback());
    let mut header = [0; 4];
    stream.read_exact(&mut header).await.unwrap();
    let mut payload = vec![0; frame_length(header).unwrap()];
    stream.read_exact(&mut payload).await.unwrap();
    let mut request: DigestQuery = serde_json::from_slice(&payload).unwrap();
    println!(
        "DIGEST_ASYNC_REQUEST {}",
        std::str::from_utf8(&payload).unwrap()
    );
    let placeholders = vec!["%?"; digests.len()].join(",");
    assert_eq!(
        request.sql,
        format!(
            "select digest, digest_text from information_schema.{table} union distinct select digest, digest_text from information_schema.{table}_history where digest in ({placeholders})"
        )
    );
    request.arguments.sort_unstable();
    assert_eq!(request.arguments, digests);
    stream
}

async fn reply(mut stream: TcpStream, response: DigestReply) {
    stream
        .write_all(&encode_frame(&response).unwrap())
        .await
        .unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn async_digest_socket_continues_on_reply_and_closes_on_cancellation() {
    let peer = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let socket = DigestSocket::new(peer.local_addr().unwrap(), TIMEOUT).unwrap();
    let requested = || {
        vec![
            "remote".into(),
            "local".into(),
            "remote".into(),
            "missing".into(),
        ]
    };

    let pending = tokio::spawn(socket.read(requested()));
    reply(
        next_request(&peer, "statements_summary", &["local", "missing", "remote"]).await,
        DigestReply::Rows(vec![["local".into(), "select 12".into()]]),
    )
    .await;
    let waiting = next_request(&peer, "cluster_statements_summary", &["missing", "remote"]).await;
    assert!(!pending.is_finished());
    let (finished, other_result) = tokio::sync::oneshot::channel();
    let host_sql = std::thread::spawn(move || {
        let StmtResult::Rows(rows) = Session::new().run("SELECT 42").unwrap() else {
            panic!("other statement did not finish");
        };
        finished.send(rows[0][0].to_bytes().unwrap()).unwrap();
    });
    assert_eq!(other_result.await.unwrap(), b"42");
    host_sql.join().unwrap();
    assert!(!pending.is_finished());
    println!("DIGEST_ASYNC_OTHER_SQL_FINISHED rows=1");
    reply(
        waiting,
        DigestReply::Rows(vec![["remote".into(), "select from a peer".into()]]),
    )
    .await;
    let values = pending.await.unwrap().unwrap();
    assert_eq!(values.len(), 3);
    assert_eq!(values["local"], "select 12");
    assert_eq!(values["remote"], "select from a peer");
    assert_eq!(values["missing"], "");
    println!("DIGEST_ASYNC_REPLY_DELIVERED keys={}", values.len());

    let pending = tokio::spawn(socket.read(requested()));
    let mut waiting =
        next_request(&peer, "statements_summary", &["local", "missing", "remote"]).await;
    assert!(!pending.is_finished());
    pending.abort();
    assert!(pending.await.unwrap_err().is_cancelled());
    let mut unexpected = [0];
    let eof = tokio::time::timeout(TIMEOUT, waiting.read(&mut unexpected))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(eof, 0);
    // TCP may allow the peer to write after observing the client's FIN.
    // The cancelled future has already released its receiving socket.
    let late = waiting
        .write_all(
            &encode_frame(&DigestReply::Rows(vec![["local".into(), "late".into()]])).unwrap(),
        )
        .await;
    println!("DIGEST_ASYNC_CANCEL_EOF late_peer_write={}", late.is_ok());

    let next = tokio::spawn(socket.read(vec!["local".into()]));
    reply(
        next_request(&peer, "statements_summary", &["local"]).await,
        DigestReply::Rows(vec![["local".into(), "separate statement".into()]]),
    )
    .await;
    assert_eq!(next.await.unwrap().unwrap()["local"], "separate statement");
    assert!(socket.read(Vec::new()).await.unwrap().is_empty());
    assert!(
        tokio::time::timeout(Duration::from_millis(100), peer.accept())
            .await
            .is_err(),
        "empty, completed and cancelled reads initiated another socket request"
    );
}
