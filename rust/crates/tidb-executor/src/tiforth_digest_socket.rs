//! Read-only digest lookups over a cancellable, test-peer TCP connection.

use std::collections::HashMap;
use std::io;
use std::net::SocketAddr;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::memtable_reader::{SqlDigestQuery, SqlDigestRead};

#[path = "digest_wire.rs"]
mod digest_wire;

use digest_wire::{DigestQuery, DigestReply, encode_frame, frame_length};

/// A connection factory for the opt-in digest test peer.
#[derive(Clone, Copy)]
pub struct DigestSocket {
    peer: SocketAddr,
    timeout: Duration,
}

impl DigestSocket {
    /// Keep scoped test-peer traffic on loopback.
    pub fn new(peer: SocketAddr, timeout: Duration) -> io::Result<Self> {
        if !peer.ip().is_loopback() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "digest test peer must use loopback",
            ));
        }
        Ok(Self { peer, timeout })
    }

    /// Read local and unresolved cluster digests. Dropping a pending read closes its TCP stream.
    pub async fn read(self, digests: Vec<String>) -> Result<HashMap<String, String>, String> {
        let mut read = SqlDigestRead::new(digests);
        if let Some(query) = read.local_query() {
            let rows = self.query(query).await?;
            read.set_local_rows(rows);
        }
        if let Some(query) = read.cluster_query() {
            let rows = self.query(query).await?;
            read.set_cluster_rows(rows);
        }
        Ok(read.into_texts())
    }

    async fn query(self, query: SqlDigestQuery) -> Result<HashMap<String, String>, String> {
        tokio::time::timeout(self.timeout, self.query_on_socket(query))
            .await
            .map_err(|error| error.to_string())?
    }

    async fn query_on_socket(
        self,
        query: SqlDigestQuery,
    ) -> Result<HashMap<String, String>, String> {
        let frame = encode_frame(&DigestQuery {
            sql: query.statement,
            arguments: query.arguments,
        })
        .map_err(|error| error.to_string())?;
        let mut stream = TcpStream::connect(self.peer)
            .await
            .map_err(|error| error.to_string())?;
        stream
            .write_all(&frame)
            .await
            .map_err(|error| error.to_string())?;
        let mut header = [0; 4];
        stream
            .read_exact(&mut header)
            .await
            .map_err(|error| error.to_string())?;
        let mut payload = vec![0; frame_length(header).map_err(|error| error.to_string())?];
        stream
            .read_exact(&mut payload)
            .await
            .map_err(|error| error.to_string())?;
        let reply = serde_json::from_slice(&payload).map_err(|error| error.to_string())?;
        match reply {
            DigestReply::Rows(rows) => Ok(rows
                .into_iter()
                .map(|[digest, text]| (digest, text))
                .collect()),
            DigestReply::Error(message) => {
                Err(crate::memtable_reader::sql_exec_driver_error(message.into()).to_string())
            }
        }
    }
}
