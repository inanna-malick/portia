//! Stateful multi-session `JSON-RPC 2.0` router (`SessionFleetServer`).
//!
//! Coordinates per-session `Arc<Mutex<ManagedSqlSession>>` entries and a [`SharedWorkerPool`] for
//! `--stdio` pipes and `--unix-socket` daemons so `ping`, `session.list`, and sibling sessions
//! never block behind an in-flight `session.prompt` (`G_Fault`).

use super::protocol::{
    read_jsonl_rpc_message, write_jsonl_rpc_response, JsonRpcIncoming, JsonRpcResponse,
    JSONRPC_DOMAIN_ERROR, JSONRPC_INVALID_PARAMS, JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND, JSONRPC_PARSE_ERROR,
};
use super::session::ManagedSqlSession;
use super::types::{
    InspectSessionArgs, OpenSessionArgs, PromptSessionArgs, QuerySessionArgs, ResumeSessionArgs,
    RpcServerCliArgs, SessionId, SessionIdArgs,
};
use super::worker_pool::SharedWorkerPool;
use anyhow::{bail, Result};
use portia_runtime::StdioQwenWorkerClient;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, TryLockError, Weak};

/// Maximum concurrent live `ManagedSqlSession` slots per RPC daemon.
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
    SessionQuery(QuerySessionArgs),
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
        match method {
            "ping" => parse_empty_params(method, params).map(|()| Self::Ping),
            "session.open" => parse_typed_params(method, params).map(Self::SessionOpen),
            "session.prompt" => parse_typed_params(method, params).map(Self::SessionPrompt),
            "session.resume" => parse_typed_params(method, params).map(Self::SessionResume),
            "session.inspect" => parse_typed_params(method, params).map(Self::SessionInspect),
            "session.query" => parse_typed_params(method, params).map(Self::SessionQuery),
            "session.list" => parse_empty_params(method, params).map(|()| Self::SessionList),
            "session.reset" => parse_typed_params(method, params).map(Self::SessionReset),
            "session.close" => parse_typed_params(method, params).map(Self::SessionClose),
            "daemon.shutdown" => parse_empty_params(method, params).map(|()| Self::DaemonShutdown),
            _ => Err(MethodParseError::UnknownMethod(format!(
                "unknown JSON-RPC method: {method:?}"
            ))),
        }
    }
}

#[derive(Clone)]
struct SessionSlotEntry {
    session: Arc<Mutex<ManagedSqlSession>>,
    cached_summary: Arc<Mutex<Value>>,
    worker_weak: Weak<Mutex<StdioQwenWorkerClient>>,
}

impl SessionSlotEntry {
    fn refresh_cached_summary(&self, sess: &ManagedSqlSession) {
        *self.cached_summary.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = sess.summary_card();
    }

    fn snapshot_summary(&self) -> Value {
        match self.session.try_lock() {
            Ok(guard) => {
                let card = guard.summary_card();
                *self.cached_summary.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = card.clone();
                card
            }
            Err(TryLockError::Poisoned(p)) => p.into_inner().summary_card(),
            Err(TryLockError::WouldBlock) => {
                let mut card = self.cached_summary.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
                card["shared_worker_sessions"] = json!(self.worker_weak.strong_count());
                card
            }
        }
    }
}

struct FleetState {
    next_session_seq: u64,
    opening_count: usize,
    fleet: BTreeMap<SessionId, SessionSlotEntry>,
}

/// Fleet coordinator owning all live `ManagedSqlSession` instances for an RPC server process.
pub struct SessionFleetServer {
    defaults: RpcServerCliArgs,
    state: Mutex<FleetState>,
    worker_pool: SharedWorkerPool,
    shutdown_requested: AtomicBool,
}

impl Drop for SessionFleetServer {
    fn drop(&mut self) { self.shutdown_all(); }
}

impl SessionFleetServer {
    #[must_use]
    pub fn new(defaults: RpcServerCliArgs) -> Self {
        Self {
            defaults,
            state: Mutex::new(FleetState { next_session_seq: 1, opening_count: 0, fleet: BTreeMap::new() }),
            worker_pool: SharedWorkerPool::new(),
            shutdown_requested: AtomicBool::new(false),
        }
    }

    #[must_use]
    pub fn shutdown_requested(&self) -> bool { self.shutdown_requested.load(Ordering::SeqCst) }

    pub fn shutdown_all(&self) -> usize {
        let entries: Vec<SessionSlotEntry> = {
            let mut st = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut st.fleet).into_values().collect()
        };
        let count = entries.len();
        for entry in entries {
            entry.session.lock().unwrap_or_else(std::sync::PoisonError::into_inner).shutdown();
        }
        count
    }

    /// Parse and execute one raw JSON-RPC 2.0 line, returning `None` for notifications (`id: None`).
    pub fn handle_raw_line(&self, raw_json: &str) -> Option<JsonRpcResponse> {
        let incoming: JsonRpcIncoming = match serde_json::from_str(raw_json) {
            Ok(msg) => msg,
            Err(e) => return Some(JsonRpcResponse::err(Value::Null, JSONRPC_PARSE_ERROR, format!("JSON-RPC parse error: {e}"))),
        };
        let req_id = incoming.id?;
        if incoming.method.trim().is_empty() {
            return Some(JsonRpcResponse::err(req_id, JSONRPC_INVALID_REQUEST, "JSON-RPC method must not be empty"));
        }
        Some(self.dispatch_rpc_request(req_id, &incoming.method, incoming.params))
    }

    /// Serve newline-delimited `JSON-RPC 2.0` requests from `reader` to `writer` until `EOF` or `"daemon.shutdown"`.
    pub fn serve_stdio(&self, reader: &mut dyn BufRead, writer: &mut dyn Write) -> Result<()> {
        while let Some(raw_json) = read_jsonl_rpc_message(reader)? {
            if let Some(resp) = self.handle_raw_line(&raw_json) {
                write_jsonl_rpc_response(writer, &resp)?;
            }
            if self.shutdown_requested() { break; }
        }
        self.shutdown_all();
        Ok(())
    }

    pub fn dispatch_rpc_request(&self, req_id: Value, method: &str, params: Option<Value>) -> JsonRpcResponse {
        match RpcMethodCall::parse_wire(method, params) {
            Ok(call) => match self.execute_method(call) {
                Ok(payload) => JsonRpcResponse::ok(req_id, payload),
                Err(domain_err) => JsonRpcResponse::err(req_id, JSONRPC_DOMAIN_ERROR, format!("{domain_err:#}")),
            },
            Err(MethodParseError::UnknownMethod(msg)) => JsonRpcResponse::err(req_id, JSONRPC_METHOD_NOT_FOUND, msg),
            Err(MethodParseError::InvalidParams(msg)) => JsonRpcResponse::err(req_id, JSONRPC_INVALID_PARAMS, msg),
        }
    }

    fn lookup_entry(&self, session_id: &SessionId) -> Result<SessionSlotEntry> {
        let st = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        st.fleet.get(session_id).cloned().ok_or_else(|| anyhow::anyhow!("unknown session_id {:?}", session_id.as_str()))
    }

    fn with_session_mut<F: FnOnce(&mut ManagedSqlSession) -> Result<Value>>(&self, id: &SessionId, f: F) -> Result<Value> {
        let entry = self.lookup_entry(id)?;
        let mut sess = entry.session.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let res = f(&mut sess);
        entry.refresh_cached_summary(&sess);
        res
    }

    fn execute_method(&self, call: RpcMethodCall) -> Result<Value> {
        match call {
            RpcMethodCall::Ping => Ok(json!({ "pong": true })),
            RpcMethodCall::SessionOpen(args) => {
                let seq = {
                    let mut st = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    if st.fleet.len() + st.opening_count >= MAX_FLEET_SESSIONS {
                        bail!("maximum active sessions ({MAX_FLEET_SESSIONS}) reached; call session.close to release a session slot before calling session.open");
                    }
                    let seq = st.next_session_seq;
                    st.next_session_seq += 1;
                    st.opening_count += 1;
                    seq
                };
                let session_id = SessionId::new(format!("s-{seq}"));
                let opened = ManagedSqlSession::open_pooled(session_id.clone(), args, &self.defaults, &self.worker_pool);
                let mut st = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                st.opening_count = st.opening_count.saturating_sub(1);
                match opened {
                    Ok((session, mut receipt)) => {
                        let worker_weak = session.worker.downgrade_worker();
                        receipt.shared_worker_sessions = worker_weak.strong_count();
                        let initial_card = session.summary_card();
                        st.fleet.insert(session_id, SessionSlotEntry {
                            session: Arc::new(Mutex::new(session)),
                            cached_summary: Arc::new(Mutex::new(initial_card)),
                            worker_weak,
                        });
                        drop(st);
                        Ok(serde_json::to_value(receipt)?)
                    }
                    Err(err) => {
                        if st.opening_count == 0 && st.next_session_seq == seq + 1 { st.next_session_seq = seq; }
                        Err(err)
                    }
                }
            }
            RpcMethodCall::SessionPrompt(args) => self.with_session_mut(&args.session_id.clone(), |s| s.prompt(args)),
            RpcMethodCall::SessionResume(args) => self.with_session_mut(&args.session_id.clone(), |s| s.resume(args)),
            RpcMethodCall::SessionReset(args) => self.with_session_mut(&args.session_id, ManagedSqlSession::reset_session_context),
            RpcMethodCall::SessionInspect(args) => {
                let entry = self.lookup_entry(&args.session_id)?;
                let sess = entry.session.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                sess.inspect_context_window(args.include_token_ids.unwrap_or(false), args.include_captured_norms.unwrap_or(false))
            }
            RpcMethodCall::SessionQuery(args) => {
                let entry = self.lookup_entry(&args.session_id)?;
                let sess = entry.session.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                sess.query_ground_truth(&args.sql)
            }
            RpcMethodCall::SessionList => {
                let entries: Vec<SessionSlotEntry> = {
                    let st = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    st.fleet.values().cloned().collect()
                };
                let sessions: Vec<Value> = entries.iter().map(SessionSlotEntry::snapshot_summary).collect();
                Ok(json!({ "count": sessions.len(), "sessions": sessions }))
            }
            RpcMethodCall::SessionClose(args) => {
                let (entry, remaining) = {
                    let mut st = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    let removed = st.fleet.remove(&args.session_id).ok_or_else(|| anyhow::anyhow!("unknown session_id {:?}", args.session_id.as_str()))?;
                    (removed, st.fleet.len())
                };
                let (isolated_cleaned, label) = {
                    let mut sess = entry.session.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    sess.shutdown();
                    (sess.driver.backend().is_isolated_copy(), sess.label.clone())
                };
                drop(entry);
                Ok(json!({
                    "session_id": args.session_id,
                    "label": label,
                    "status": "closed",
                    "isolated_sandbox_removed": isolated_cleaned,
                    "remaining_sessions": remaining,
                }))
            }
            RpcMethodCall::DaemonShutdown => {
                let closed = self.shutdown_all();
                self.shutdown_requested.store(true, Ordering::SeqCst);
                Ok(json!({ "status": "shutting_down", "closed_sessions": closed }))
            }
        }
    }
}

#[cfg(test)]
#[path = "server_tests.rs"]
mod tests;
