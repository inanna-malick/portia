//! Stateful multi-session `JSON-RPC 2.0` router (`SessionFleetServer`) and shared Python worker pool.
//!
//! Coordinates per-session `Arc<Mutex<ManagedSqlSession>>` entries and a [`SharedWorkerPool`] for
//! `--stdio` pipes and `--unix-socket` daemons so `ping`, `session.list`, and sibling sessions
//! never block behind an in-flight `session.prompt` (`G_Fault`).

mod dispatch;
pub mod worker_pool;

#[cfg(test)]
mod tests;

pub use worker_pool::{SharedWorkerPool, WorkerPoolKey};

use crate::protocol::{
    JsonRpcResponse, RpcDomainErrorWithData, JSONRPC_DOMAIN_ERROR, JSONRPC_INVALID_PARAMS,
    JSONRPC_METHOD_NOT_FOUND,
};
use crate::session::ManagedSqlSession;
use crate::types::{OpenSessionArgs, RpcServerCliArgs, SessionId};
use anyhow::{bail, Result};
use dispatch::{MethodParseError, RpcMethodCall, SessionSlotEntry};
use portia_core::SessionWritePolicy;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Maximum concurrent live `ManagedSqlSession` slots per RPC daemon.
pub const MAX_FLEET_SESSIONS: usize = 8;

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
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

impl SessionFleetServer {
    #[must_use]
    pub fn new(defaults: RpcServerCliArgs) -> Self {
        Self {
            defaults,
            state: Mutex::new(FleetState {
                next_session_seq: 1,
                opening_count: 0,
                fleet: BTreeMap::new(),
            }),
            worker_pool: SharedWorkerPool::new(),
            shutdown_requested: AtomicBool::new(false),
        }
    }

    #[must_use]
    pub fn shutdown_requested(&self) -> bool {
        self.shutdown_requested.load(Ordering::SeqCst)
    }

    pub fn shutdown_all(&self) -> usize {
        let entries: Vec<SessionSlotEntry> = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut st.fleet).into_values().collect()
        };
        let count = entries.len();
        for entry in entries {
            entry
                .session
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .shutdown();
        }
        count
    }

    pub fn dispatch_rpc_request(
        &self,
        req_id: Value,
        method: &str,
        params: Option<Value>,
    ) -> JsonRpcResponse {
        match RpcMethodCall::parse_wire(method, params) {
            Ok(call) => match self.execute_method(call) {
                Ok(payload) => JsonRpcResponse::ok(req_id, payload),
                Err(domain_err) => {
                    if let Some(with_data) = domain_err.downcast_ref::<RpcDomainErrorWithData>() {
                        JsonRpcResponse::err_with_data(
                            req_id,
                            JSONRPC_DOMAIN_ERROR,
                            format!("{domain_err:#}"),
                            with_data.data.clone(),
                        )
                    } else {
                        JsonRpcResponse::err(
                            req_id,
                            JSONRPC_DOMAIN_ERROR,
                            format!("{domain_err:#}"),
                        )
                    }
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

    fn lookup_entry(&self, session_id: &SessionId) -> Result<SessionSlotEntry> {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.fleet
            .get(session_id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown session_id {:?}", session_id.as_str()))
    }

    fn with_session_mut<F: FnOnce(&mut ManagedSqlSession) -> Result<Value>>(
        &self,
        id: &SessionId,
        f: F,
    ) -> Result<Value> {
        let entry = self.lookup_entry(id)?;
        let mut sess = entry
            .session
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let res = f(&mut sess);
        entry.refresh_cached_summary(&sess);
        res
    }

    fn execute_method(&self, call: RpcMethodCall) -> Result<Value> {
        match call {
            RpcMethodCall::Ping => Ok(json!({ "pong": true })),
            RpcMethodCall::SessionOpen { args, write_policy } => {
                self.open_session_slot(args, write_policy)
            }
            RpcMethodCall::SessionPrompt(args) => {
                self.with_session_mut(&args.session_id.clone(), |s| s.prompt(args))
            }
            RpcMethodCall::SessionResume {
                session_id,
                action,
                max_turns,
            } => self.with_session_mut(&session_id, |s| s.resume_with_action(action, max_turns)),
            RpcMethodCall::SessionReset(args) => {
                self.with_session_mut(&args.session_id, ManagedSqlSession::reset_session_context)
            }
            RpcMethodCall::SessionInspect(args) => {
                let entry = self.lookup_entry(&args.session_id)?;
                let sess = entry
                    .session
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                sess.inspect_context_window(
                    args.include_token_ids.unwrap_or(false),
                    args.include_captured_norms.unwrap_or(false),
                )
            }
            RpcMethodCall::SessionQuery(args) => {
                let entry = self.lookup_entry(&args.session_id)?;
                let sess = entry
                    .session
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                sess.query_ground_truth(&args.sql)
            }
            RpcMethodCall::SessionList => {
                let entries: Vec<SessionSlotEntry> = {
                    let st = self
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    st.fleet.values().cloned().collect()
                };
                let sessions: Vec<Value> = entries
                    .iter()
                    .map(SessionSlotEntry::snapshot_summary)
                    .collect();
                Ok(json!({ "count": sessions.len(), "sessions": sessions }))
            }
            RpcMethodCall::SessionClose(args) => self.close_session_slot(args.session_id),
            RpcMethodCall::DaemonShutdown => {
                let closed = self.shutdown_all();
                self.shutdown_requested.store(true, Ordering::SeqCst);
                Ok(json!({ "status": "shutting_down", "closed_sessions": closed }))
            }
        }
    }

    fn open_session_slot(
        &self,
        args: OpenSessionArgs,
        write_policy: SessionWritePolicy,
    ) -> Result<Value> {
        let seq = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if st.fleet.len() + st.opening_count >= MAX_FLEET_SESSIONS {
                bail!("maximum active sessions ({MAX_FLEET_SESSIONS}) reached; call session.close to release a session slot before calling session.open");
            }
            let seq = st.next_session_seq;
            st.next_session_seq += 1;
            st.opening_count += 1;
            seq
        };
        let session_id = SessionId::new(format!("s-{seq}"));
        let opened = ManagedSqlSession::open_pooled_with_policy(
            session_id.clone(),
            args,
            write_policy,
            &self.defaults,
            &self.worker_pool,
        );
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.opening_count = st.opening_count.saturating_sub(1);
        match opened {
            Ok((session, mut receipt)) => {
                let worker_weak = session.worker.downgrade_worker();
                receipt.shared_worker_sessions = worker_weak.strong_count();
                let initial_card = session.summary_card();
                st.fleet.insert(
                    session_id,
                    SessionSlotEntry {
                        session: Arc::new(Mutex::new(session)),
                        cached_summary: Arc::new(Mutex::new(initial_card)),
                        worker_weak,
                    },
                );
                drop(st);
                Ok(serde_json::to_value(receipt)?)
            }
            Err(err) => {
                if st.opening_count == 0 && st.next_session_seq == seq + 1 {
                    st.next_session_seq = seq;
                }
                Err(err)
            }
        }
    }

    fn close_session_slot(&self, session_id: SessionId) -> Result<Value> {
        let (entry, remaining) = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let removed = st.fleet.remove(&session_id).ok_or_else(|| {
                anyhow::anyhow!("unknown session_id {:?}", session_id.as_str())
            })?;
            (removed, st.fleet.len())
        };
        let (was_isolated, working_path, label) = {
            let mut sess = entry
                .session
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            sess.shutdown();
            (
                sess.driver.backend().is_isolated_copy(),
                PathBuf::from(sess.driver.backend().working_db_display().as_str()),
                sess.label.clone(),
            )
        };
        drop(entry);
        let isolated_cleaned = was_isolated && !working_path.exists();
        Ok(json!({
            "session_id": session_id,
            "label": label,
            "status": "closed",
            "isolated_sandbox_removed": isolated_cleaned,
            "remaining_sessions": remaining,
        }))
    }
}
