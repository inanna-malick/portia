//! Plain newline-delimited `JSON-RPC 2.0` wire codec (`\n`-framed single-line JSON) for `portia-rpc`.
//!
//! Enforces strict `JSON-RPC 2.0` wire framing (`jsonrpc == "2.0"`, absent `"id"` notification vs
//! explicit `"id": null` request, scalar `id` validation, batch array framing, and structured
//! `-32600` / `-32700` error responses on oversized or invalid-UTF-8 frames) across both
//! synchronous (`stdio` / client) and `tokio` asynchronous (`UnixStream`) transports.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{BufRead, Write};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt};

pub const JSONRPC_PARSE_ERROR: i64 = -32700;
pub const JSONRPC_INVALID_REQUEST: i64 = -32600;
pub const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
pub const JSONRPC_INVALID_PARAMS: i64 = -32602;
pub const JSONRPC_DOMAIN_ERROR: i64 = -32000;

/// Maximum single JSON-RPC frame payload (`8 MiB`) accepted over `stdio` or Unix domain sockets
/// so runaway single-line inputs fail closed before OOM.
pub const MAX_RPC_FRAME_BYTES: usize = 8 * 1024 * 1024;

/// Algebraic distinction between an omitted `"id"` (notification -> zero reply) and an explicit
/// `"id"` field (`"id": null`, `"id": 7`, `"id": "req-1"` -> MUST emit a `JsonRpcResponse`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RpcRequestId {
    Notification,
    Request(Value),
}

/// Validated `JSON-RPC 2.0` request envelope parsed from a single JSON object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedRpcRequest {
    pub id: RpcRequestId,
    pub method: String,
    pub params: Option<Value>,
}

/// Wire reply payload emitted for one incoming JSONL line (`Single` object vs `Batch` array).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RpcWireReply {
    Single(JsonRpcResponse),
    Batch(Vec<JsonRpcResponse>),
}

/// Bounded JSONL frame reader outcome preserving server liveness across malformed/oversized lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RpcFrameReadOutcome {
    Eof,
    Frame(String),
    OversizedFrame { limit_bytes: usize },
    InvalidUtf8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JsonRpcOutcome {
    Result(Value),
    Error(JsonRpcErrorObj),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(flatten)]
    pub outcome: JsonRpcOutcome,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcErrorObj {
    pub code: i64,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// Domain error carrying structured JSON-RPC `error.data` (such as committed write receipts when a
/// step fails *after* `Approve` committed a SQL mutation).
#[derive(Debug, Clone)]
pub struct RpcDomainErrorWithData {
    pub message: String,
    pub data: Value,
}

impl std::fmt::Display for RpcDomainErrorWithData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RpcDomainErrorWithData {}

impl JsonRpcResponse {
    #[must_use]
    pub fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            outcome: JsonRpcOutcome::Result(result),
        }
    }

    #[must_use]
    pub fn err(id: Value, code: i64, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            outcome: JsonRpcOutcome::Error(JsonRpcErrorObj {
                code,
                message: message.into(),
                data: None,
            }),
        }
    }

    #[must_use]
    pub fn err_with_data(id: Value, code: i64, message: impl Into<String>, data: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            outcome: JsonRpcOutcome::Error(JsonRpcErrorObj {
                code,
                message: message.into(),
                data: Some(data),
            }),
        }
    }
}

/// Validate a parsed JSON value as a single `JSON-RPC 2.0` request object.
pub fn parse_jsonrpc_request_object(
    val: Value,
) -> std::result::Result<ValidatedRpcRequest, Box<JsonRpcResponse>> {
    let Value::Object(mut obj) = val else {
        return Err(Box::new(JsonRpcResponse::err(
            Value::Null,
            JSONRPC_INVALID_REQUEST,
            "JSON-RPC 2.0 request must be a JSON object",
        )));
    };

    let raw_id = match obj.remove("id") {
        None => RpcRequestId::Notification,
        Some(v @ (Value::Null | Value::Number(_) | Value::String(_))) => RpcRequestId::Request(v),
        Some(_) => {
            return Err(Box::new(JsonRpcResponse::err(
                Value::Null,
                JSONRPC_INVALID_REQUEST,
                "JSON-RPC 2.0 'id' must be a string, number, or null",
            )));
        }
    };
    let err_id = match &raw_id {
        RpcRequestId::Notification => Value::Null,
        RpcRequestId::Request(v) => v.clone(),
    };

    match obj.remove("jsonrpc") {
        Some(Value::String(ver)) if ver == "2.0" => {}
        _ => {
            return Err(Box::new(JsonRpcResponse::err(
                err_id,
                JSONRPC_INVALID_REQUEST,
                "JSON-RPC request must specify \"jsonrpc\": \"2.0\"",
            )));
        }
    }

    let method = match obj.remove("method") {
        Some(Value::String(m)) if !m.trim().is_empty() => m,
        _ => {
            return Err(Box::new(JsonRpcResponse::err(
                err_id,
                JSONRPC_INVALID_REQUEST,
                "JSON-RPC request 'method' must be a non-empty string",
            )));
        }
    };

    let params = obj.remove("params");
    Ok(ValidatedRpcRequest {
        id: raw_id,
        method,
        params,
    })
}

fn decode_frame_buffer(buf: &mut Vec<u8>) -> Option<RpcFrameReadOutcome> {
    if buf.ends_with(b"\n") {
        buf.pop();
        if buf.ends_with(b"\r") {
            buf.pop();
        }
    }
    if buf.len() > MAX_RPC_FRAME_BYTES {
        return Some(RpcFrameReadOutcome::OversizedFrame {
            limit_bytes: MAX_RPC_FRAME_BYTES,
        });
    }
    let Ok(raw_str) = std::str::from_utf8(buf) else {
        return Some(RpcFrameReadOutcome::InvalidUtf8);
    };
    let trimmed = raw_str.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(RpcFrameReadOutcome::Frame(trimmed.to_string()))
    }
}

fn drain_until_newline(reader: &mut dyn BufRead) -> std::io::Result<()> {
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok(());
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            reader.consume(pos + 1);
            return Ok(());
        }
        let len = available.len();
        reader.consume(len);
    }
}

async fn drain_until_newline_async<R: AsyncBufRead + Unpin>(reader: &mut R) -> std::io::Result<()> {
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(());
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            reader.consume(pos + 1);
            return Ok(());
        }
        let len = available.len();
        reader.consume(len);
    }
}

/// Read the next newline-delimited frame synchronously, classifying oversized (`> MAX_RPC_FRAME_BYTES`)
/// and invalid-UTF-8 lines explicitly so servers can emit `-32600` / `-32700` JSON-RPC errors cleanly.
pub fn read_next_rpc_frame(reader: &mut dyn BufRead) -> Result<RpcFrameReadOutcome> {
    let mut buf = Vec::new();
    loop {
        buf.clear();
        loop {
            let available = reader
                .fill_buf()
                .context("failed reading JSON-RPC frame stream")?;
            if available.is_empty() {
                if buf.is_empty() {
                    return Ok(RpcFrameReadOutcome::Eof);
                }
                break;
            }
            if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
                let take_len = nl_pos + 1;
                if buf.len().saturating_add(nl_pos) > MAX_RPC_FRAME_BYTES {
                    reader.consume(take_len);
                    return Ok(RpcFrameReadOutcome::OversizedFrame {
                        limit_bytes: MAX_RPC_FRAME_BYTES,
                    });
                }
                buf.extend_from_slice(&available[..take_len]);
                reader.consume(take_len);
                break;
            }
            let chunk_len = available.len();
            if buf.len().saturating_add(chunk_len) > MAX_RPC_FRAME_BYTES {
                reader.consume(chunk_len);
                drain_until_newline(reader).context("failed draining oversized JSON-RPC frame")?;
                return Ok(RpcFrameReadOutcome::OversizedFrame {
                    limit_bytes: MAX_RPC_FRAME_BYTES,
                });
            }
            buf.extend_from_slice(available);
            reader.consume(chunk_len);
        }

        if let Some(outcome) = decode_frame_buffer(&mut buf) {
            return Ok(outcome);
        }
    }
}

/// Asynchronously read the next newline-delimited frame with identical bounded-memory and UTF-8 semantics.
pub async fn read_next_rpc_frame_async<R: AsyncBufRead + Unpin>(
    reader: &mut R,
) -> Result<RpcFrameReadOutcome> {
    let mut buf = Vec::new();
    loop {
        buf.clear();
        loop {
            let available = reader
                .fill_buf()
                .await
                .context("failed reading async JSON-RPC frame stream")?;
            if available.is_empty() {
                if buf.is_empty() {
                    return Ok(RpcFrameReadOutcome::Eof);
                }
                break;
            }
            if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
                let take_len = nl_pos + 1;
                if buf.len().saturating_add(nl_pos) > MAX_RPC_FRAME_BYTES {
                    reader.consume(take_len);
                    return Ok(RpcFrameReadOutcome::OversizedFrame {
                        limit_bytes: MAX_RPC_FRAME_BYTES,
                    });
                }
                buf.extend_from_slice(&available[..take_len]);
                reader.consume(take_len);
                break;
            }
            let chunk_len = available.len();
            if buf.len().saturating_add(chunk_len) > MAX_RPC_FRAME_BYTES {
                reader.consume(chunk_len);
                drain_until_newline_async(reader)
                    .await
                    .context("failed draining oversized async JSON-RPC frame")?;
                return Ok(RpcFrameReadOutcome::OversizedFrame {
                    limit_bytes: MAX_RPC_FRAME_BYTES,
                });
            }
            buf.extend_from_slice(available);
            reader.consume(chunk_len);
        }

        if let Some(outcome) = decode_frame_buffer(&mut buf) {
            return Ok(outcome);
        }
    }
}

/// Read the next newline-delimited `JSON-RPC 2.0` message from `reader`. Returns `Ok(None)` on `EOF`.
pub fn read_jsonl_rpc_message(reader: &mut dyn BufRead) -> Result<Option<String>> {
    match read_next_rpc_frame(reader)? {
        RpcFrameReadOutcome::Eof => Ok(None),
        RpcFrameReadOutcome::Frame(line) => Ok(Some(line)),
        RpcFrameReadOutcome::OversizedFrame { limit_bytes } => {
            bail!("JSON-RPC frame line exceeded maximum size ({limit_bytes} bytes)")
        }
        RpcFrameReadOutcome::InvalidUtf8 => {
            bail!("JSON-RPC frame line contained invalid UTF-8 bytes")
        }
    }
}

fn serialize_wire_reply_line(reply: &RpcWireReply) -> Result<String> {
    let single_line = match reply {
        RpcWireReply::Single(resp) => serde_json::to_string(resp)?,
        RpcWireReply::Batch(items) => serde_json::to_string(items)?,
    };
    debug_assert!(!single_line.contains('\n') && !single_line.contains('\r'));
    Ok(single_line)
}

/// Write a single-line `JSON-RPC 2.0` response terminated by `\n` and flush immediately.
pub fn write_jsonl_rpc_response(
    writer: &mut dyn Write,
    response: &JsonRpcResponse,
) -> Result<()> {
    let single_line = serde_json::to_string(response)?;
    debug_assert!(!single_line.contains('\n') && !single_line.contains('\r'));
    writer.write_all(single_line.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

/// Write either a single `JsonRpcResponse` or a batch JSON array terminated by `\n` and flush.
pub fn write_jsonl_rpc_wire_reply(writer: &mut dyn Write, reply: &RpcWireReply) -> Result<()> {
    let single_line = serialize_wire_reply_line(reply)?;
    writer.write_all(single_line.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

/// Asynchronously write a single-line `JSON-RPC 2.0` response terminated by `\n` and flush.
pub async fn write_jsonl_rpc_response_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    response: &JsonRpcResponse,
) -> Result<()> {
    let single_line = serde_json::to_string(response)?;
    debug_assert!(!single_line.contains('\n') && !single_line.contains('\r'));
    writer.write_all(single_line.as_bytes()).await?;
    writer.write_all(b"\n").await?;
    writer.flush().await?;
    Ok(())
}

/// Asynchronously write either a single `JsonRpcResponse` or a batch JSON array terminated by `\n` and flush.
pub async fn write_jsonl_rpc_wire_reply_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    reply: &RpcWireReply,
) -> Result<()> {
    let single_line = serialize_wire_reply_line(reply)?;
    writer.write_all(single_line.as_bytes()).await?;
    writer.write_all(b"\n").await?;
    writer.flush().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_rpc_outcome_flattens_mutually_exclusive_result_and_error_keys() {
        let ok_json =
            serde_json::to_value(JsonRpcResponse::ok(json!(7), json!({"pong": true}))).unwrap();
        assert_eq!(
            ok_json,
            json!({"jsonrpc": "2.0", "id": 7, "result": {"pong": true}})
        );
        assert!(ok_json.get("error").is_none());

        let err_json = serde_json::to_value(JsonRpcResponse::err(
            json!("req-2"),
            JSONRPC_METHOD_NOT_FOUND,
            "unknown method",
        ))
        .unwrap();
        assert_eq!(
            err_json,
            json!({
                "jsonrpc": "2.0",
                "id": "req-2",
                "error": {"code": -32601, "message": "unknown method"}
            })
        );
        assert!(err_json.get("result").is_none());
    }

    #[test]
    fn read_jsonl_rpc_message_rejects_oversized_and_recovers_next_frame_sync_and_async() {
        let mut payload = vec![b'a'; MAX_RPC_FRAME_BYTES + 16];
        payload.push(b'\n');
        payload.extend_from_slice(&[0xff, 0xfe, b'\n']);
        payload.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n");

        let mut cursor = std::io::Cursor::new(payload.clone());
        assert_eq!(
            read_next_rpc_frame(&mut cursor).unwrap(),
            RpcFrameReadOutcome::OversizedFrame {
                limit_bytes: MAX_RPC_FRAME_BYTES
            }
        );
        assert_eq!(
            read_next_rpc_frame(&mut cursor).unwrap(),
            RpcFrameReadOutcome::InvalidUtf8
        );
        assert_eq!(
            read_next_rpc_frame(&mut cursor).unwrap(),
            RpcFrameReadOutcome::Frame("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}".into())
        );

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async move {
            let mut async_cursor = std::io::Cursor::new(payload);
            assert_eq!(
                read_next_rpc_frame_async(&mut async_cursor).await.unwrap(),
                RpcFrameReadOutcome::OversizedFrame {
                    limit_bytes: MAX_RPC_FRAME_BYTES
                }
            );
            assert_eq!(
                read_next_rpc_frame_async(&mut async_cursor).await.unwrap(),
                RpcFrameReadOutcome::InvalidUtf8
            );
            assert_eq!(
                read_next_rpc_frame_async(&mut async_cursor).await.unwrap(),
                RpcFrameReadOutcome::Frame(
                    "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}".into()
                )
            );
        });
    }
}
