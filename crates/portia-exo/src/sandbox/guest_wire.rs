//! `4`-byte big-endian length-prefixed guest wire framing (`<= 8 MiB`, `ADR-09`).

use crate::error::HarnessInternalError;
use serde::de::DeserializeOwned;
use serde::Serialize;
use tokio::io::{AsyncRead, AsyncWrite};

/// Encode `msg` as `[u32::to_be_bytes(len) | json_bytes]`, rejecting payloads `> MAX_GUEST_FRAME_BYTES`.
pub fn encode_guest_frame<T: Serialize>(_msg: &T) -> Result<Vec<u8>, HarnessInternalError> {
    todo!("@scaffold: Station 3")
}

/// Decode a single JSON frame body (after stripping the `4`-byte BE length header).
pub fn decode_guest_frame<T: DeserializeOwned>(_payload: &[u8]) -> Result<T, HarnessInternalError> {
    todo!("@scaffold: Station 3")
}

/// Read one `4`-byte BE length-prefixed frame asynchronously, returning `Ok(None)` on clean EOF.
pub async fn read_guest_frame_async<R, T>(
    _reader: &mut R,
) -> Result<Option<T>, HarnessInternalError>
where
    R: AsyncRead + Unpin,
    T: DeserializeOwned,
{
    todo!("@scaffold: Station 3")
}

/// Write one `4`-byte BE length-prefixed frame asynchronously and flush `writer`.
pub async fn write_guest_frame_async<W, T>(
    _writer: &mut W,
    _msg: &T,
) -> Result<(), HarnessInternalError>
where
    W: AsyncWrite + Unpin,
    T: Serialize,
{
    todo!("@scaffold: Station 3")
}
