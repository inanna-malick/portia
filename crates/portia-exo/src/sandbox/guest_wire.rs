//! `4`-byte big-endian length-prefixed guest wire framing (`<= 8 MiB`, `ADR-09`).

pub use super::guest_protocol::{
    ExecOutput, GuestEnvelope, GuestOp, GuestOpReply, GuestReplyEnvelope, PythonReplOutput,
    GUEST_PROTOCOL_VERSION, MAX_GUEST_FRAME_BYTES,
};
use crate::error::HarnessInternalError;
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::io::{Read, Write};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

struct BoundedFrameBuf {
    buf: Vec<u8>,
    overflowed: bool,
}

impl Write for BoundedFrameBuf {
    fn write(&mut self, chunk: &[u8]) -> std::io::Result<usize> {
        let payload_len = self.buf.len().saturating_sub(4);
        if payload_len.saturating_add(chunk.len()) > MAX_GUEST_FRAME_BYTES {
            self.overflowed = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "MAX_GUEST_FRAME_BYTES exceeded",
            ));
        }
        self.buf.extend_from_slice(chunk);
        Ok(chunk.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Encode `msg` as `[u32::to_be_bytes(len) | json_bytes]`, rejecting payloads `> MAX_GUEST_FRAME_BYTES`.
pub fn encode_guest_frame<T: Serialize>(msg: &T) -> Result<Vec<u8>, HarnessInternalError> {
    let mut writer = BoundedFrameBuf {
        buf: vec![0, 0, 0, 0],
        overflowed: false,
    };
    if let Err(err) = serde_json::to_writer(&mut writer, msg) {
        if writer.overflowed {
            return Err(HarnessInternalError::GuestWireFrame {
                detail: format!(
                    "guest frame payload exceeds MAX_GUEST_FRAME_BYTES ({MAX_GUEST_FRAME_BYTES})"
                ),
            });
        }
        return Err(err.into());
    }
    let json_len = writer.buf.len().saturating_sub(4);
    if json_len == 0 {
        return Err(HarnessInternalError::GuestWireFrame {
            detail: "guest frame JSON payload must not be empty".to_string(),
        });
    }
    let len_u32 =
        u32::try_from(json_len).map_err(|_| HarnessInternalError::GuestWireFrame {
            detail: format!("guest frame length {json_len} overflows u32"),
        })?;
    writer.buf[..4].copy_from_slice(&len_u32.to_be_bytes());
    Ok(writer.buf)
}

/// Decode a single JSON frame body (after stripping the `4`-byte BE length header).
pub fn decode_guest_frame<T: DeserializeOwned>(payload: &[u8]) -> Result<T, HarnessInternalError> {
    if payload.is_empty() {
        return Err(HarnessInternalError::GuestWireFrame {
            detail: "guest frame payload is empty (0 bytes)".to_string(),
        });
    }
    if payload.len() > MAX_GUEST_FRAME_BYTES {
        return Err(HarnessInternalError::GuestWireFrame {
            detail: format!(
                "guest frame payload ({} bytes) exceeds MAX_GUEST_FRAME_BYTES ({MAX_GUEST_FRAME_BYTES})",
                payload.len()
            ),
        });
    }
    serde_json::from_slice(payload).map_err(|err| HarnessInternalError::GuestWireFrame {
        detail: format!("invalid guest JSON frame ({} bytes): {err}", payload.len()),
    })
}

/// Read one `4`-byte BE length-prefixed frame synchronously, returning `Ok(None)` on clean EOF.
pub(crate) fn read_guest_frame_sync<R, T>(reader: &mut R) -> Result<Option<T>, HarnessInternalError>
where
    R: Read,
    T: DeserializeOwned,
{
    let mut hdr = [0u8; 4];
    let mut hdr_read = 0usize;
    while hdr_read < 4 {
        match reader.read(&mut hdr[hdr_read..]) {
            Ok(0) if hdr_read == 0 => return Ok(None),
            Ok(0) => {
                return Err(HarnessInternalError::GuestWireFrame {
                    detail: format!(
                        "truncated 4-byte guest frame header ({hdr_read}/4 bytes before EOF)"
                    ),
                });
            }
            Ok(n) => hdr_read += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(HarnessInternalError::GuestIo(err)),
        }
    }
    let len = u32::from_be_bytes(hdr) as usize;
    if len == 0 || len > MAX_GUEST_FRAME_BYTES {
        return Err(HarnessInternalError::GuestWireFrame {
            detail: format!(
                "guest frame header declared invalid payload length {len} (limit {MAX_GUEST_FRAME_BYTES})"
            ),
        });
    }
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body).map_err(|err| {
        if err.kind() == std::io::ErrorKind::UnexpectedEof {
            HarnessInternalError::GuestWireFrame {
                detail: format!("truncated guest frame body (expected {len} bytes): {err}"),
            }
        } else {
            HarnessInternalError::GuestIo(err)
        }
    })?;
    decode_guest_frame(&body).map(Some)
}

/// Write one `4`-byte BE length-prefixed frame synchronously and flush `writer`.
#[allow(dead_code)]
pub(crate) fn write_guest_frame_sync<W, T>(
    writer: &mut W,
    msg: &T,
) -> Result<(), HarnessInternalError>
where
    W: Write,
    T: Serialize,
{
    let frame = encode_guest_frame(msg)?;
    writer.write_all(&frame)?;
    writer.flush()?;
    Ok(())
}

/// Read one `4`-byte BE length-prefixed frame asynchronously, returning `Ok(None)` on clean EOF.
pub async fn read_guest_frame_async<R, T>(
    reader: &mut R,
) -> Result<Option<T>, HarnessInternalError>
where
    R: AsyncRead + Unpin,
    T: DeserializeOwned,
{
    let mut hdr = [0u8; 4];
    let mut hdr_read = 0usize;
    while hdr_read < 4 {
        match reader.read(&mut hdr[hdr_read..]).await {
            Ok(0) if hdr_read == 0 => return Ok(None),
            Ok(0) => {
                return Err(HarnessInternalError::GuestWireFrame {
                    detail: format!(
                        "truncated 4-byte guest frame header ({hdr_read}/4 bytes before EOF)"
                    ),
                });
            }
            Ok(n) => hdr_read += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(HarnessInternalError::GuestIo(err)),
        }
    }
    let len = u32::from_be_bytes(hdr) as usize;
    if len == 0 || len > MAX_GUEST_FRAME_BYTES {
        return Err(HarnessInternalError::GuestWireFrame {
            detail: format!(
                "guest frame header declared invalid payload length {len} (limit {MAX_GUEST_FRAME_BYTES})"
            ),
        });
    }
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body).await.map_err(|err| {
        if err.kind() == std::io::ErrorKind::UnexpectedEof {
            HarnessInternalError::GuestWireFrame {
                detail: format!("truncated guest frame body (expected {len} bytes): {err}"),
            }
        } else {
            HarnessInternalError::GuestIo(err)
        }
    })?;
    decode_guest_frame(&body).map(Some)
}

/// Write one `4`-byte BE length-prefixed frame asynchronously and flush `writer`.
pub async fn write_guest_frame_async<W, T>(
    writer: &mut W,
    msg: &T,
) -> Result<(), HarnessInternalError>
where
    W: AsyncWrite + Unpin,
    T: Serialize,
{
    let frame = encode_guest_frame(msg)?;
    writer.write_all(&frame).await?;
    writer.flush().await?;
    Ok(())
}
