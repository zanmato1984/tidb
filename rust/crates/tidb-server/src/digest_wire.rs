//! Bounded request frames for the loopback restricted-SQL test peer.

use std::io;

use serde::{Deserialize, Serialize};

pub(crate) const MAX_FRAME: usize = 1024 * 1024;

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct DigestQuery {
    pub(crate) sql: String,
    pub(crate) arguments: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum DigestReply {
    Rows(Vec<[String; 2]>),
    Error(String),
}

pub(crate) fn encode_frame(value: &impl Serialize) -> io::Result<Vec<u8>> {
    let payload = serde_json::to_vec(value).map_err(io::Error::other)?;
    if payload.len() > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "digest frame exceeds 1 MiB",
        ));
    }
    let mut frame = Vec::with_capacity(4 + payload.len());
    frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

pub(crate) fn frame_length(header: [u8; 4]) -> io::Result<usize> {
    let size = u32::from_be_bytes(header) as usize;
    if size > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "digest frame exceeds 1 MiB",
        ));
    }
    Ok(size)
}
