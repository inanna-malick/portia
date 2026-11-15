//! Stateful multi-subagent MCP `JSON-RPC 2.0` server router over `stdio`.
//!
//! Manages a `BTreeMap<String, ManagedSqlSubagent>` fleet so external LLM harnesses (`Codex CLI`,
//! `Claude Code`, `Cursor`, `Antigravity`) can spawn concurrent Qwen + Portia SQL subagents,
//! suspend/resume/cancel `[MODE: ASK]` turns without blocking `stdin`, and extract forensic
//! KV/CartridgeBank dumps while autocommitting approved writes durably to SQLite.

use super::protocol::{
    mcp_tool_err, mcp_tool_ok, mcp_tools_catalog, read_framed_rpc_message,
    write_framed_rpc_response, JsonRpcIncoming, JsonRpcResponse, JSONRPC_INVALID_PARAMS,
    JSONRPC_INVALID_REQUEST, JSONRPC_METHOD_NOT_FOUND, JSONRPC_PARSE_ERROR,
};
use super::subagent::ManagedSqlSubagent;
use super::types::{
    AgentIdArgs, DumpContextWindowArgs, McpServerCliArgs, MessageSubagentArgs, SpawnSubagentArgs,
    SubagentId,
};
use anyhow::{bail, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, Write};

/// Maximum concurrent live `ManagedSqlSubagent` worker subprocesses per MCP server session.
pub const MAX_FLEET_SUBAGENTS: usize = 8;

const DEFAULT_PROTOCOL_VERSION: &str = "2024-11-05";
const SUPPORTED_PROTOCOL_2025: &str = "2025-03-26";

#[derive(Debug, Deserialize)]
struct CallToolParamsWire {
    name: String,
    #[serde(default)]
    arguments: Option<Value>,
}

/// Closed boundary sum type for validated `tools/call` invocations (`|Type| == |ValidStates|`).
enum McpToolInvocation {
    SpawnSubagent(SpawnSubagentArgs),
    MessageSubagent(MessageSubagentArgs),
    DumpContextWindow(DumpContextWindowArgs),
    ListSubagents,
    ResetSubagent(AgentIdArgs),
    KillSubagent(AgentIdArgs),
}

impl McpToolInvocation {
    fn parse_wire(params: Option<Value>) -> std::result::Result<Self, String> {
        let raw_params = params.ok_or_else(|| "tools/call requires params object".to_string())?;
        let call: CallToolParamsWire = serde_json::from_value(raw_params)
            .map_err(|e| format!("invalid tools/call params: {e}"))?;
        let args_val = call.arguments.unwrap_or_else(|| json!({}));
        let name = call.name.as_str();
        if name == "spawn_subagent" {
            serde_json::from_value(args_val)
                .map(Self::SpawnSubagent)
                .map_err(|e| format!("invalid spawn_subagent arguments: {e}"))
        } else if name == "message_subagent" {
            serde_json::from_value(args_val)
                .map(Self::MessageSubagent)
                .map_err(|e| format!("invalid message_subagent arguments: {e}"))
        } else if name == "dump_context_window" {
            serde_json::from_value(args_val)
                .map(Self::DumpContextWindow)
                .map_err(|e| format!("invalid dump_context_window arguments: {e}"))
        } else if name == "list_subagents" {
            Ok(Self::ListSubagents)
        } else if name == "reset_subagent" {
            serde_json::from_value(args_val)
                .map(Self::ResetSubagent)
                .map_err(|e| format!("invalid reset_subagent arguments: {e}"))
        } else if name == "kill_subagent" {
            serde_json::from_value(args_val)
                .map(Self::KillSubagent)
                .map_err(|e| format!("invalid kill_subagent arguments: {e}"))
        } else {
            Err(format!("unknown MCP tool: {:?}", call.name))
        }
    }
}

/// Fleet coordinator owning all live `ManagedSqlSubagent` instances for an MCP stdio session.
pub struct McpFleetServer {
    defaults: McpServerCliArgs,
    next_agent_seq: u64,
    fleet: BTreeMap<SubagentId, ManagedSqlSubagent>,
}

impl Drop for McpFleetServer {
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

impl McpFleetServer {
    #[must_use]
    pub fn new(defaults: McpServerCliArgs) -> Self {
        Self {
            defaults,
            next_agent_seq: 1,
            fleet: BTreeMap::new(),
        }
    }

    pub fn shutdown_all(&mut self) {
        let keys: Vec<SubagentId> = self.fleet.keys().cloned().collect();
        for key in keys {
            if let Some(mut sub) = self.fleet.remove(&key) {
                sub.shutdown();
            }
        }
    }

    /// Serve `JSON-RPC 2.0` requests from `reader` and emit responses to `writer` until `EOF`.
    pub fn serve_stdio(&mut self, reader: &mut dyn BufRead, writer: &mut dyn Write) -> Result<()> {
        while let Some((framing, raw_json)) = read_framed_rpc_message(reader)? {
            let incoming: JsonRpcIncoming = match serde_json::from_str(&raw_json) {
                Ok(msg) => msg,
                Err(parse_err) => {
                    let resp = JsonRpcResponse::err(
                        Value::Null,
                        JSONRPC_PARSE_ERROR,
                        format!("JSON-RPC parse error: {parse_err}"),
                    );
                    write_framed_rpc_response(writer, framing, &resp)?;
                    continue;
                }
            };

            let Some(req_id) = incoming.id else {
                continue;
            };
            if incoming.method.trim().is_empty() {
                let resp = JsonRpcResponse::err(
                    req_id,
                    JSONRPC_INVALID_REQUEST,
                    "JSON-RPC method must not be empty",
                );
                write_framed_rpc_response(writer, framing, &resp)?;
                continue;
            }

            let resp = self.dispatch_rpc_request(req_id, &incoming.method, incoming.params);
            write_framed_rpc_response(writer, framing, &resp)?;
        }
        self.shutdown_all();
        Ok(())
    }

    fn dispatch_rpc_request(
        &mut self,
        req_id: Value,
        method: &str,
        params: Option<Value>,
    ) -> JsonRpcResponse {
        if method == "initialize" {
            let requested_version = params
                .as_ref()
                .and_then(|p| p.get("protocolVersion"))
                .and_then(Value::as_str)
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            let negotiated = if requested_version == SUPPORTED_PROTOCOL_2025 {
                SUPPORTED_PROTOCOL_2025
            } else {
                DEFAULT_PROTOCOL_VERSION
            };
            JsonRpcResponse::ok(
                req_id,
                json!({
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "portia-cli",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                    "instructions": "Stateful multi-subagent Qwen + Portia SQLite MCP server. Call spawn_subagent to open a database (with isolate_db_copy: true for WAL-safe throwaway sandboxes), message_subagent to run OODA SQL turns (or resolve ask.gui_form via decision, selected_indices, selected_choices, message, or cancel: true when status == 'awaiting_ask_reply'), and dump_context_window for forensic KV/CartridgeBank inspection. Approved writes autocommit durably to SQLite."
                }),
            )
        } else if method == "ping" {
            JsonRpcResponse::ok(req_id, json!({}))
        } else if method == "tools/list" {
            JsonRpcResponse::ok(req_id, mcp_tools_catalog())
        } else if method == "tools/call" {
            match McpToolInvocation::parse_wire(params) {
                Ok(invocation) => match self.execute_tool_invocation(invocation) {
                    Ok(payload) => JsonRpcResponse::ok(req_id, mcp_tool_ok(payload)),
                    Err(domain_err) => {
                        JsonRpcResponse::ok(req_id, mcp_tool_err(format!("{domain_err:#}")))
                    }
                },
                Err(param_err) => JsonRpcResponse::err(req_id, JSONRPC_INVALID_PARAMS, param_err),
            }
        } else {
            JsonRpcResponse::err(
                req_id,
                JSONRPC_METHOD_NOT_FOUND,
                format!("unknown JSON-RPC method: {method:?}"),
            )
        }
    }

    fn execute_tool_invocation(&mut self, call: McpToolInvocation) -> Result<Value> {
        match call {
            McpToolInvocation::SpawnSubagent(args) => {
                if self.fleet.len() >= MAX_FLEET_SUBAGENTS {
                    bail!(
                        "maximum active subagents ({MAX_FLEET_SUBAGENTS}) reached; call kill_subagent to release a subagent slot before calling spawn_subagent"
                    );
                }
                let agent_id = SubagentId::new(format!("agent-{}", self.next_agent_seq));
                let (subagent, receipt) =
                    ManagedSqlSubagent::spawn(agent_id.clone(), args, &self.defaults)?;
                self.next_agent_seq += 1;
                self.fleet.insert(agent_id, subagent);
                Ok(serde_json::to_value(receipt)?)
            }
            McpToolInvocation::MessageSubagent(args) => {
                let subagent = self.fleet.get_mut(&args.agent_id).ok_or_else(|| {
                    anyhow::anyhow!("unknown subagent agent_id {:?}", args.agent_id.as_str())
                })?;
                subagent.send_message(args)
            }
            McpToolInvocation::DumpContextWindow(args) => {
                let subagent = self.fleet.get(&args.agent_id).ok_or_else(|| {
                    anyhow::anyhow!("unknown subagent agent_id {:?}", args.agent_id.as_str())
                })?;
                subagent.dump_context_window(
                    args.include_token_ids.unwrap_or(false),
                    args.include_captured_norms.unwrap_or(false),
                )
            }
            McpToolInvocation::ListSubagents => {
                let subagents: Vec<Value> = self
                    .fleet
                    .values()
                    .map(ManagedSqlSubagent::summary_card)
                    .collect();
                Ok(json!({
                    "count": subagents.len(),
                    "subagents": subagents,
                }))
            }
            McpToolInvocation::ResetSubagent(args) => {
                let subagent = self.fleet.get_mut(&args.agent_id).ok_or_else(|| {
                    anyhow::anyhow!("unknown subagent agent_id {:?}", args.agent_id.as_str())
                })?;
                subagent.reset_session_context()
            }
            McpToolInvocation::KillSubagent(args) => {
                let mut subagent = self.fleet.remove(&args.agent_id).ok_or_else(|| {
                    anyhow::anyhow!("unknown subagent agent_id {:?}", args.agent_id.as_str())
                })?;
                subagent.shutdown();
                let isolated_cleaned = subagent.driver.backend().is_isolated_copy();
                let label = subagent.label.clone();
                drop(subagent);
                Ok(json!({
                    "agent_id": args.agent_id,
                    "label": label,
                    "status": "killed",
                    "isolated_sandbox_removed": isolated_cleaned,
                    "remaining_subagents": self.fleet.len(),
                }))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp_cmd::protocol::JsonRpcOutcome;

    #[test]
    fn spawn_subagent_enforces_max_fleet_subagents_and_names_kill_subagent() {
        let mock_worker = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            mock_worker.path(),
            r#"import json, sys
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op in ("reset_session", "begin_task", "prefill"):
        resp = {"status": "prefilled", "token_ids": []}
    else:
        resp = {"status": "unknown_op", "op": str(op)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
        )
        .unwrap();

        let mut server = McpFleetServer::new(McpServerCliArgs {
            default_model: "0.8b-base".to_string(),
            default_cartridge: None,
            worker_cmd: Some(format!("python3 {}", mock_worker.path().display())),
            model_family: None,
            allow_cartridge_model_mismatch: false,
        });

        for idx in 1..=MAX_FLEET_SUBAGENTS {
            let resp = server.dispatch_rpc_request(
                json!(idx),
                "tools/call",
                Some(json!({
                    "name": "spawn_subagent",
                    "arguments": { "db": ":memory:", "cartridge": "none" }
                })),
            );
            match resp.outcome {
                JsonRpcOutcome::Result(val) => {
                    assert_eq!(val.get("isError"), Some(&Value::Bool(false)));
                }
                JsonRpcOutcome::Error(err) => panic!("unexpected RPC error at {idx}: {err:?}"),
            }
        }

        let over_cap = server.dispatch_rpc_request(
            json!(99),
            "tools/call",
            Some(json!({
                "name": "spawn_subagent",
                "arguments": { "db": ":memory:", "cartridge": "none" }
            })),
        );
        match over_cap.outcome {
            JsonRpcOutcome::Result(val) => {
                assert_eq!(val.get("isError"), Some(&Value::Bool(true)));
                let err_msg = val["structuredContent"]["error"]
                    .as_str()
                    .unwrap_or_default();
                assert!(
                    err_msg.contains("kill_subagent"),
                    "expected error naming kill_subagent, got: {err_msg}"
                );
            }
            JsonRpcOutcome::Error(err) => panic!("expected MCP tool error result, got {err:?}"),
        }

        let kill_resp = server.dispatch_rpc_request(
            json!(100),
            "tools/call",
            Some(json!({
                "name": "kill_subagent",
                "arguments": { "agent_id": "agent-1" }
            })),
        );
        if let JsonRpcOutcome::Result(val) = kill_resp.outcome {
            assert_eq!(val.get("isError"), Some(&Value::Bool(false)));
        } else {
            panic!("kill_subagent failed");
        }

        let respawn = server.dispatch_rpc_request(
            json!(101),
            "tools/call",
            Some(json!({
                "name": "spawn_subagent",
                "arguments": { "db": ":memory:", "cartridge": "none" }
            })),
        );
        if let JsonRpcOutcome::Result(val) = respawn.outcome {
            assert_eq!(val.get("isError"), Some(&Value::Bool(false)));
        } else {
            panic!("spawn_subagent after kill_subagent failed");
        }
    }
}
