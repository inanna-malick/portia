//! Stateful multi-session `JSON-RPC 2.0` router (`SessionFleetServer`).
//!
//! Coordinates a `BTreeMap<SessionId, ManagedSqlSession>` fleet for both `--stdio` pipes and
//! `--unix-socket` local daemons without blocking across paused `[MODE: ASK]` breakpoints.

use super::protocol::{
    read_jsonl_rpc_message, write_jsonl_rpc_response, JsonRpcIncoming, JsonRpcResponse,
    JSONRPC_DOMAIN_ERROR, JSONRPC_INVALID_PARAMS, JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND, JSONRPC_PARSE_ERROR,
};
use super::session::ManagedSqlSession;
use super::types::{
    InspectSessionArgs, OpenSessionArgs, PromptSessionArgs, ResumeSessionArgs, RpcServerCliArgs,
    SessionId, SessionIdArgs,
};
use anyhow::{bail, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, Write};

/// Maximum concurrent live `ManagedSqlSession` worker subprocesses per RPC daemon.
pub const MAX_FLEET_SESSIONS: usize = 8;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptyParamsWire {}

/// Closed boundary sum type for validated `JSON-RPC 2.0` method calls (`|Type| == |ValidStates|`).
enum RpcMethodCall {
    Ping,
    SessionOpen(OpenSessionArgs),
    SessionPrompt(PromptSessionArgs),
    SessionResume(ResumeSessionArgs),
    SessionInspect(InspectSessionArgs),
    SessionList,
    SessionReset(SessionIdArgs),
    SessionClose(SessionIdArgs),
    DaemonShutdown,
}

enum MethodParseError {
    UnknownMethod(String),
    InvalidParams(String),
}

fn parse_empty_params(method: &str, params: Option<Value>) -> std::result::Result<(), MethodParseError> {
    match params {
        None | Some(Value::Null) => Ok(()),
        Some(val) => serde_json::from_value::<EmptyParamsWire>(val)
            .map(|_| ())
            .map_err(|e| MethodParseError::InvalidParams(format!("invalid {method} params: {e}"))),
    }
}

fn parse_typed_params<T: for<'de> Deserialize<'de>>(
    method: &str,
    params: Option<Value>,
) -> std::result::Result<T, MethodParseError> {
    let raw = params.unwrap_or_else(|| json!({}));
    serde_json::from_value(raw)
        .map_err(|e| MethodParseError::InvalidParams(format!("invalid {method} params: {e}")))
}

impl RpcMethodCall {
    fn parse_wire(
        method: &str,
        params: Option<Value>,
    ) -> std::result::Result<Self, MethodParseError> {
        if method == "ping" {
            parse_empty_params(method, params)?;
            Ok(Self::Ping)
        } else if method == "session.open" {
            parse_typed_params(method, params).map(Self::SessionOpen)
        } else if method == "session.prompt" {
            parse_typed_params(method, params).map(Self::SessionPrompt)
        } else if method == "session.resume" {
            parse_typed_params(method, params).map(Self::SessionResume)
        } else if method == "session.inspect" {
            parse_typed_params(method, params).map(Self::SessionInspect)
        } else if method == "session.list" {
            parse_empty_params(method, params)?;
            Ok(Self::SessionList)
        } else if method == "session.reset" {
            parse_typed_params(method, params).map(Self::SessionReset)
        } else if method == "session.close" {
            parse_typed_params(method, params).map(Self::SessionClose)
        } else if method == "daemon.shutdown" {
            parse_empty_params(method, params)?;
            Ok(Self::DaemonShutdown)
        } else {
            Err(MethodParseError::UnknownMethod(format!(
                "unknown JSON-RPC method: {method:?}"
            )))
        }
    }
}

/// Fleet coordinator owning all live `ManagedSqlSession` instances for an RPC server process.
pub struct SessionFleetServer {
    defaults: RpcServerCliArgs,
    next_session_seq: u64,
    fleet: BTreeMap<SessionId, ManagedSqlSession>,
    shutdown_requested: bool,
}

impl Drop for SessionFleetServer {
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

impl SessionFleetServer {
    #[must_use]
    pub fn new(defaults: RpcServerCliArgs) -> Self {
        Self {
            defaults,
            next_session_seq: 1,
            fleet: BTreeMap::new(),
            shutdown_requested: false,
        }
    }

    #[must_use]
    pub const fn shutdown_requested(&self) -> bool {
        self.shutdown_requested
    }

    pub fn shutdown_all(&mut self) -> usize {
        let keys: Vec<SessionId> = self.fleet.keys().cloned().collect();
        let count = keys.len();
        for key in keys {
            if let Some(mut session) = self.fleet.remove(&key) {
                session.shutdown();
            }
        }
        count
    }

    /// Parse and execute one raw JSON-RPC 2.0 line, returning `None` for notifications (`id: None`).
    pub fn handle_raw_line(&mut self, raw_json: &str) -> Option<JsonRpcResponse> {
        let incoming: JsonRpcIncoming = match serde_json::from_str(raw_json) {
            Ok(msg) => msg,
            Err(parse_err) => {
                return Some(JsonRpcResponse::err(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    format!("JSON-RPC parse error: {parse_err}"),
                ));
            }
        };

        let req_id = incoming.id?;
        if incoming.method.trim().is_empty() {
            return Some(JsonRpcResponse::err(
                req_id,
                JSONRPC_INVALID_REQUEST,
                "JSON-RPC method must not be empty",
            ));
        }

        Some(self.dispatch_rpc_request(req_id, &incoming.method, incoming.params))
    }

    /// Serve newline-delimited `JSON-RPC 2.0` requests from `reader` to `writer` until `EOF`
    /// or `"daemon.shutdown"`.
    pub fn serve_stdio(&mut self, reader: &mut dyn BufRead, writer: &mut dyn Write) -> Result<()> {
        while let Some(raw_json) = read_jsonl_rpc_message(reader)? {
            if let Some(resp) = self.handle_raw_line(&raw_json) {
                write_jsonl_rpc_response(writer, &resp)?;
            }
            if self.shutdown_requested {
                break;
            }
        }
        self.shutdown_all();
        Ok(())
    }

    pub fn dispatch_rpc_request(
        &mut self,
        req_id: Value,
        method: &str,
        params: Option<Value>,
    ) -> JsonRpcResponse {
        match RpcMethodCall::parse_wire(method, params) {
            Ok(call) => match self.execute_method(call) {
                Ok(payload) => JsonRpcResponse::ok(req_id, payload),
                Err(domain_err) => {
                    JsonRpcResponse::err(req_id, JSONRPC_DOMAIN_ERROR, format!("{domain_err:#}"))
                }
            },
            Err(MethodParseError::UnknownMethod(msg)) => {
                JsonRpcResponse::err(req_id, JSONRPC_METHOD_NOT_FOUND, msg)
            }
            Err(MethodParseError::InvalidParams(msg)) => {
                JsonRpcResponse::err(req_id, JSONRPC_INVALID_PARAMS, msg)
            }
        }
    }

    fn execute_method(&mut self, call: RpcMethodCall) -> Result<Value> {
        match call {
            RpcMethodCall::Ping => Ok(json!({ "pong": true })),
            RpcMethodCall::SessionOpen(args) => {
                if self.fleet.len() >= MAX_FLEET_SESSIONS {
                    bail!(
                        "maximum active sessions ({MAX_FLEET_SESSIONS}) reached; call session.close to release a session slot before calling session.open"
                    );
                }
                let session_id = SessionId::new(format!("s-{}", self.next_session_seq));
                let (session, receipt) =
                    ManagedSqlSession::open(session_id.clone(), args, &self.defaults)?;
                self.next_session_seq += 1;
                self.fleet.insert(session_id, session);
                Ok(serde_json::to_value(receipt)?)
            }
            RpcMethodCall::SessionPrompt(args) => {
                let session = self.fleet.get_mut(&args.session_id).ok_or_else(|| {
                    anyhow::anyhow!("unknown session_id {:?}", args.session_id.as_str())
                })?;
                session.prompt(args)
            }
            RpcMethodCall::SessionResume(args) => {
                let session = self.fleet.get_mut(&args.session_id).ok_or_else(|| {
                    anyhow::anyhow!("unknown session_id {:?}", args.session_id.as_str())
                })?;
                session.resume(args)
            }
            RpcMethodCall::SessionInspect(args) => {
                let session = self.fleet.get(&args.session_id).ok_or_else(|| {
                    anyhow::anyhow!("unknown session_id {:?}", args.session_id.as_str())
                })?;
                session.inspect_context_window(
                    args.include_token_ids.unwrap_or(false),
                    args.include_captured_norms.unwrap_or(false),
                )
            }
            RpcMethodCall::SessionList => {
                let sessions: Vec<Value> = self
                    .fleet
                    .values()
                    .map(ManagedSqlSession::summary_card)
                    .collect();
                Ok(json!({
                    "count": sessions.len(),
                    "sessions": sessions,
                }))
            }
            RpcMethodCall::SessionReset(args) => {
                let session = self.fleet.get_mut(&args.session_id).ok_or_else(|| {
                    anyhow::anyhow!("unknown session_id {:?}", args.session_id.as_str())
                })?;
                session.reset_session_context()
            }
            RpcMethodCall::SessionClose(args) => {
                let mut session = self.fleet.remove(&args.session_id).ok_or_else(|| {
                    anyhow::anyhow!("unknown session_id {:?}", args.session_id.as_str())
                })?;
                session.shutdown();
                let isolated_cleaned = session.driver.backend().is_isolated_copy();
                let label = session.label.clone();
                drop(session);
                Ok(json!({
                    "session_id": args.session_id,
                    "label": label,
                    "status": "closed",
                    "isolated_sandbox_removed": isolated_cleaned,
                    "remaining_sessions": self.fleet.len(),
                }))
            }
            RpcMethodCall::DaemonShutdown => {
                let closed = self.shutdown_all();
                self.shutdown_requested = true;
                Ok(json!({
                    "status": "shutting_down",
                    "closed_sessions": closed,
                }))
            }
        }
    }
}

#[cfg(test)]
#[path = "server_tests.rs"]
mod tests;
