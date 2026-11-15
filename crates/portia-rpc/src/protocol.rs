//! Plain newline-delimited `JSON-RPC 2.0` wire codec (`\n`-framed single-line JSON) for `portia-rpc`.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{BufRead, Read, Write};

pub const JSONRPC_PARSE_ERROR: i64 = -32700;
pub const JSONRPC_INVALID_REQUEST: i64 = -32600;
pub const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
pub const JSONRPC_INVALID_PARAMS: i64 = -32602;
pub const JSONRPC_DOMAIN_ERROR: i64 = -32000;

/// Maximum single JSON-RPC frame payload (`8 MiB`) accepted over `stdio` or Unix domain sockets
/// so runaway single-line inputs fail closed before OOM.
pub const MAX_RPC_FRAME_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Deserialize)]
pub struct JsonRpcIncoming {
    #[allow(dead_code)]
    pub jsonrpc: Option<String>,
    #[serde(default)]
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Option<Value>,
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
}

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
            }),
        }
    }
}

fn read_bounded_line(
    reader: &mut dyn BufRead,
    max_bytes: usize,
    context_label: &str,
) -> Result<Option<String>> {
    let mut line = String::new();
    let n = (&mut *reader)
        .take((max_bytes + 1) as u64)
        .read_line(&mut line)
        .with_context(|| format!("failed reading {context_label}"))?;
    if n == 0 {
        return Ok(None);
    }
    if line.len() > max_bytes && !line.ends_with('\n') {
        bail!("{context_label} exceeded maximum size ({max_bytes} bytes)");
    }
    let body_len = line
        .strip_suffix('\n')
        .map_or(line.len(), |s| s.strip_suffix('\r').map_or(s.len(), str::len));
    if body_len > max_bytes {
        bail!("{context_label} exceeded maximum size ({max_bytes} bytes)");
    }
    Ok(Some(line))
}

/// Read the next newline-delimited `JSON-RPC 2.0` message from `reader`. Returns `Ok(None)` on `EOF`.
pub fn read_jsonl_rpc_message(reader: &mut dyn BufRead) -> Result<Option<String>> {
    loop {
        let Some(raw_line) =
            read_bounded_line(reader, MAX_RPC_FRAME_BYTES, "JSON-RPC frame line")?
        else {
            return Ok(None);
        };
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        return Ok(Some(trimmed.to_string()));
    }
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
    fn read_jsonl_rpc_message_rejects_oversized_single_line_frame() {
        let mut oversized = vec![b'a'; MAX_RPC_FRAME_BYTES + 16];
        oversized.push(b'\n');
        let mut cursor = std::io::Cursor::new(oversized);
        let err = read_jsonl_rpc_message(&mut cursor)
            .expect_err("single-line frame above MAX_RPC_FRAME_BYTES must fail closed");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("exceeded maximum size"),
            "expected bounded-line error, got: {msg}"
        );
    }
}
