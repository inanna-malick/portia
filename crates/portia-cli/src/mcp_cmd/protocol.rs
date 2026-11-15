//! Dual-framing `JSON-RPC 2.0` wire codec (`newline-delimited` single-line JSON + legacy
//! `Content-Length:` headers) and MCP tool schema definitions for `portia-cli mcp`.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, Read, Write};

pub const JSONRPC_PARSE_ERROR: i64 = -32700;
pub const JSONRPC_INVALID_REQUEST: i64 = -32600;
pub const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
pub const JSONRPC_INVALID_PARAMS: i64 = -32602;

/// Per-message wire framing detected on `stdin` and echoed identically on `stdout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RpcWireFraming {
    /// Modern MCP (`2024-11-05` / `2025-03-26`, Codex CLI, Claude Code): single-line JSON + `\n`.
    NewlineDelimited,
    /// Legacy LSP-style `Content-Length: <bytes>\r\n\r\n<json>` header framing.
    ContentLength,
}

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

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum JsonRpcOutcome {
    Result(Value),
    Error(JsonRpcErrorObj),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: &'static str,
    pub id: Value,
    #[serde(flatten)]
    pub outcome: JsonRpcOutcome,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct JsonRpcErrorObj {
    pub code: i64,
    pub message: String,
}

impl JsonRpcResponse {
    #[must_use]
    pub fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            outcome: JsonRpcOutcome::Result(result),
        }
    }

    #[must_use]
    pub fn err(id: Value, code: i64, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            outcome: JsonRpcOutcome::Error(JsonRpcErrorObj {
                code,
                message: message.into(),
            }),
        }
    }
}

/// Format a `tools/call` payload into an MCP `CallToolResult` compatible with both `2024-11-05`
/// (`content[0].text`) and `2025-03-26` (`structuredContent`).
#[must_use]
pub fn mcp_tool_ok(payload: Value) -> Value {
    let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
    json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": payload,
        "isError": false,
    })
}

/// Format an actionable tool-level domain failure (`isError: true`) without tearing down the pipe.
#[must_use]
pub fn mcp_tool_err(message: impl Into<String>) -> Value {
    let msg = message.into();
    let payload = json!({ "error": msg });
    let text = serde_json::to_string_pretty(&payload).unwrap_or(msg);
    json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": payload,
        "isError": true,
    })
}

/// Maximum single JSON-RPC frame payload (`8 MiB`) accepted over MCP `stdio` so corrupt or
/// hostile `Content-Length` headers and runaway single-line inputs fail closed before OOM.
pub const MAX_RPC_FRAME_BYTES: usize = 8 * 1024 * 1024;
const MAX_RPC_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_RPC_HEADER_LINES: usize = 64;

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

/// Read the next `JSON-RPC 2.0` message from `reader`, auto-detecting `Content-Length:` vs
/// newline-delimited single-line JSON. Returns `Ok(None)` on clean `EOF`.
pub fn read_framed_rpc_message(
    reader: &mut dyn BufRead,
) -> Result<Option<(RpcWireFraming, String)>> {
    loop {
        let Some(first_line) =
            read_bounded_line(reader, MAX_RPC_FRAME_BYTES, "JSON-RPC frame line")?
        else {
            return Ok(None);
        };
        let trimmed = first_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(len_str) = strip_ascii_case_prefix(trimmed, "content-length:") {
            let byte_len: usize = len_str
                .trim()
                .parse()
                .with_context(|| format!("invalid Content-Length header: {trimmed:?}"))?;
            if byte_len > MAX_RPC_FRAME_BYTES {
                bail!(
                    "Content-Length ({byte_len} bytes) exceeds MAX_RPC_FRAME_BYTES ({MAX_RPC_FRAME_BYTES} bytes)"
                );
            }
            let mut header_lines = 0usize;
            loop {
                header_lines += 1;
                if header_lines > MAX_RPC_HEADER_LINES {
                    bail!("exceeded maximum Content-Length header lines ({MAX_RPC_HEADER_LINES})");
                }
                let Some(hdr) = read_bounded_line(
                    reader,
                    MAX_RPC_HEADER_LINE_BYTES,
                    "Content-Length header line",
                )?
                else {
                    bail!("unexpected EOF inside Content-Length header block");
                };
                if hdr.trim().is_empty() {
                    break;
                }
            }
            let mut body = vec![0u8; byte_len];
            reader
                .read_exact(&mut body)
                .context("unexpected EOF reading Content-Length JSON-RPC body")?;
            let text = String::from_utf8(body).context("non-UTF-8 JSON-RPC body")?;
            return Ok(Some((RpcWireFraming::ContentLength, text)));
        }
        return Ok(Some((RpcWireFraming::NewlineDelimited, trimmed.to_string())));
    }
}

fn strip_ascii_case_prefix<'a>(s: &'a str, prefix_lower: &str) -> Option<&'a str> {
    if s.len() >= prefix_lower.len()
        && s.get(..prefix_lower.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(prefix_lower))
    {
        Some(&s[prefix_lower.len()..])
    } else {
        None
    }
}

/// Write a `JSON-RPC 2.0` response using `framing`, guaranteeing strict single-line JSON on
/// `NewlineDelimited` pipes and flushing immediately.
pub fn write_framed_rpc_response(
    writer: &mut dyn Write,
    framing: RpcWireFraming,
    response: &JsonRpcResponse,
) -> Result<()> {
    let single_line = serde_json::to_string(response)?;
    debug_assert!(!single_line.contains('\n') && !single_line.contains('\r'));
    match framing {
        RpcWireFraming::NewlineDelimited => {
            writer.write_all(single_line.as_bytes())?;
            writer.write_all(b"\n")?;
        }
        RpcWireFraming::ContentLength => {
            write!(
                writer,
                "Content-Length: {}\r\n\r\n{}",
                single_line.len(),
                single_line
            )?;
        }
    }
    writer.flush()?;
    Ok(())
}

/// Complete `tools/list` schema catalog for `portia-cli mcp`.
#[must_use]
pub fn mcp_tools_catalog() -> Value {
    json!({
        "tools": [
            {
                "name": "spawn_subagent",
                "description": "Spawn a stateful Portia SQL-OODA subagent backed by a warm Qwen worker against a SQLite file, ':memory:', 'sqlite://...', 'postgres://...', or 'mysql://...' database target.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "db": { "type": "string", "description": "Database target parsed via DbTarget::parse: local .sqlite file path, ':memory:', 'sqlite://...', 'postgres://...', or 'mysql://...'." },
                        "label": { "type": "string", "description": "Optional human-readable label for this subagent." },
                        "model": { "type": "string", "description": "Model identifier or scale alias (0.8b-base, 2b-base, 4b-base, 9b-base)." },
                        "cartridge": { "type": "string", "description": "Compiled cartridge JSON path, or 'none' for unpatched Base W_0 trunk." },
                        "read_only": { "type": "boolean", "description": "Open database in strict read-only mode (default false)." },
                        "isolate_db_copy": { "type": "boolean", "description": "Clone local SQLite file to an isolated temp sandbox copy via online backup (default false; local SQLite files only)." },
                        "steward_columns": { "type": "array", "items": { "type": "string" }, "description": "Explicit Steward governance column bindings (e.g. ['policy', 'wallets.steward_policy'])." },
                        "disambiguate_candidates": { "type": "boolean", "description": "Enable multi-row candidate disambiguation checkboxes on [MODE: ASK]." },
                        "max_turns": { "type": "integer", "minimum": 1, "description": "Default maximum OODA turns per message (default 64)." },
                        "max_write_rows": { "type": "integer", "minimum": 0, "description": "Maximum rows a single WRITE may mutate before SAVEPOINT rollback (default 100)." },
                        "capture_layer": { "type": "integer", "minimum": 0, "description": "Optional transformer layer index for pre-MLP activation L2 norm capture." }
                    },
                    "required": ["db"],
                    "additionalProperties": false
                }
            },
            {
                "name": "message_subagent",
                "description": "Start a SQL task when idle (pass 'message'), or resolve a paused [MODE: ASK] gui_form via 'decision' ('ALLOW'|'DENY'), 'selected_indices', 'selected_choices', 'message', or 'cancel': true (Esc turn-cancel).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "agent_id": { "type": "string", "description": "Target subagent ID (e.g. 'agent-1')." },
                        "message": { "type": "string", "description": "Task prompt (required when idle) or free-text / escape reply (when awaiting_ask_reply)." },
                        "decision": { "type": "string", "description": "Steward permission shortcut ('ALLOW' or 'DENY') when awaiting_ask_reply." },
                        "selected_indices": { "type": "array", "items": { "type": "integer", "minimum": 0 }, "description": "0-based option indices from ask.gui_form.options." },
                        "selected_choices": { "type": "array", "items": { "type": "string" }, "description": "Selected option labels from ask.gui_form.options." },
                        "cancel": { "type": "boolean", "description": "Esc parity: when true in awaiting_ask_reply, aborts only the in-flight task while preserving prior committed writes." },
                        "max_turns": { "type": "integer", "minimum": 1, "description": "Optional per-call maximum OODA turns override." }
                    },
                    "required": ["agent_id"],
                    "additionalProperties": false
                }
            },
            {
                "name": "dump_context_window",
                "description": "Return a complete forensic dump of a subagent's live KV/DeltaNet context window, CartridgeBank epochs/spans, raw wire text, and SQLite governance state.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "agent_id": { "type": "string", "description": "Target subagent ID." },
                        "include_token_ids": { "type": "boolean", "description": "Include per-span BPE token ID arrays (default false)." },
                        "include_captured_norms": { "type": "boolean", "description": "Include per-span pre-MLP activation L2 norms if captured (default false)." }
                    },
                    "required": ["agent_id"],
                    "additionalProperties": false
                }
            },
            {
                "name": "list_subagents",
                "description": "List all active stateful SQL subagents in the MCP server fleet with their state, KV token count, and SQLite db_version.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            },
            {
                "name": "reset_subagent",
                "description": "Clear the subagent's KV/DeltaNet conversation context while keeping its worker process warm and preserving committed SQLite data.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "agent_id": { "type": "string", "description": "Target subagent ID." }
                    },
                    "required": ["agent_id"],
                    "additionalProperties": false
                }
            },
            {
                "name": "kill_subagent",
                "description": "Terminate the subagent's worker subprocess, remove any isolated sandbox DB copy, and remove it from the fleet.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "agent_id": { "type": "string", "description": "Target subagent ID." }
                    },
                    "required": ["agent_id"],
                    "additionalProperties": false
                }
            }
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_rpc_outcome_flattens_mutually_exclusive_result_and_error_keys() {
        let ok_json = serde_json::to_value(JsonRpcResponse::ok(json!(7), json!({"pong": true}))).unwrap();
        assert_eq!(ok_json, json!({"jsonrpc": "2.0", "id": 7, "result": {"pong": true}}));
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
    fn read_framed_rpc_message_rejects_oversized_content_length_before_allocating() {
        let hostile = format!(
            "Content-Length: {}\r\n\r\n{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}}",
            MAX_RPC_FRAME_BYTES + 1
        );
        let mut cursor = std::io::Cursor::new(hostile.into_bytes());
        let err = read_framed_rpc_message(&mut cursor)
            .expect_err("Content-Length above MAX_RPC_FRAME_BYTES must fail closed");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("MAX_RPC_FRAME_BYTES"),
            "expected MAX_RPC_FRAME_BYTES in error, got: {msg}"
        );
    }

    #[test]
    fn read_framed_rpc_message_rejects_oversized_single_line_frame() {
        let mut oversized = vec![b'a'; MAX_RPC_FRAME_BYTES + 16];
        oversized.push(b'\n');
        let mut cursor = std::io::Cursor::new(oversized);
        let err = read_framed_rpc_message(&mut cursor)
            .expect_err("single-line frame above MAX_RPC_FRAME_BYTES must fail closed");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("exceeded maximum size"),
            "expected bounded-line error, got: {msg}"
        );
    }
}
