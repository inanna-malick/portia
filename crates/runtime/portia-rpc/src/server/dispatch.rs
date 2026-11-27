//! Closed `JSON-RPC 2.0` method sum type (`RpcMethodCall`), wire-line/batch/stdio framing, and
//! non-blocking `SessionSlotEntry` summary cache for [`super::SessionFleetServer`].

use super::SessionFleetServer;
use crate::protocol::{
    parse_jsonrpc_request_object, read_next_rpc_frame, write_jsonl_rpc_wire_reply, JsonRpcResponse,
    RpcFrameReadOutcome, RpcRequestId, RpcWireReply, JSONRPC_INVALID_REQUEST, JSONRPC_PARSE_ERROR,
};
use crate::session::ManagedSqlSession;
use crate::types::{
    InspectSessionArgs, OpenSessionArgs, PromptSessionArgs, QuerySessionArgs, ResumeSessionArgs,
    SessionId, SessionIdArgs,
};
use anyhow::Result;
use portia_core::{SessionResumeAction, SessionWritePolicy};
use portia_runtime::StdioQwenWorkerClient;
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::sync::{Arc, Mutex, TryLockError, Weak};

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptyParamsWire {}

/// Closed boundary sum type for validated `JSON-RPC 2.0` method calls (`|Type| == |ValidStates|`),
/// carrying boundary-parsed [`SessionWritePolicy`] and [`SessionResumeAction`] witnesses so
/// downstream handlers never re-parse raw DTO flags.
pub(super) enum RpcMethodCall {
    Ping,
    SessionOpen {
        args: OpenSessionArgs,
        write_policy: SessionWritePolicy,
    },
    SessionPrompt(PromptSessionArgs),
    SessionResume {
        session_id: SessionId,
        action: SessionResumeAction,
        max_turns: Option<usize>,
    },
    SessionInspect(InspectSessionArgs),
    SessionQuery(QuerySessionArgs),
    SessionList,
    SessionReset(SessionIdArgs),
    SessionClose(SessionIdArgs),
    DaemonShutdown,
}

pub(super) enum MethodParseError {
    UnknownMethod(String),
    InvalidParams(String),
}

fn parse_empty_params(
    method: &str,
    params: Option<Value>,
) -> std::result::Result<(), MethodParseError> {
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
    pub(super) fn parse_wire(
        method: &str,
        params: Option<Value>,
    ) -> std::result::Result<Self, MethodParseError> {
        match method {
            "ping" => parse_empty_params(method, params).map(|()| Self::Ping),
            "session.open" => {
                let mut args: OpenSessionArgs = parse_typed_params(method, params)?;
                let write_policy = args.parse_write_policy().map_err(|e| {
                    MethodParseError::InvalidParams(format!("invalid {method} params: {e}"))
                })?;
                let canonical_db =
                    crate::session::require_wire_canonical_db_target(&args.db).map_err(|e| {
                        MethodParseError::InvalidParams(format!(
                            "invalid {method} params (db): {e:#}"
                        ))
                    })?;
                let cart_spec =
                    portia_core::CartridgeRequestSpec::from_optional_str(args.cartridge.as_deref());
                cart_spec.require_wire_canonical().map_err(|e| {
                    MethodParseError::InvalidParams(format!(
                        "invalid {method} params (cartridge): {e}"
                    ))
                })?;
                if let Some(raw_model) = args
                    .model
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let parsed_model =
                        portia_core::ModelSourceSpec::parse_wire_strict(raw_model).map_err(|e| {
                            MethodParseError::InvalidParams(format!(
                                "invalid {method} params (model): {e}"
                            ))
                        })?;
                    args.model = Some(parsed_model.worker_model_id());
                }
                args.db = canonical_db;
                Ok(Self::SessionOpen { args, write_policy })
            }
            "session.prompt" => parse_typed_params(method, params).map(Self::SessionPrompt),
            "session.resume" => {
                let args: ResumeSessionArgs = parse_typed_params(method, params)?;
                let action = args.parse_action().map_err(|e| {
                    let detail = match e {
                        portia_core::SessionPolicyError::EmptyResumeAction => {
                            format!("empty resume action: {e}")
                        }
                        other => other.to_string(),
                    };
                    MethodParseError::InvalidParams(format!("invalid {method} params: {detail}"))
                })?;
                Ok(Self::SessionResume {
                    session_id: args.session_id,
                    action,
                    max_turns: args.max_turns,
                })
            }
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
pub(super) struct SessionSlotEntry {
    pub(super) session: Arc<Mutex<ManagedSqlSession>>,
    pub(super) cached_summary: Arc<Mutex<Value>>,
    pub(super) worker_weak: Weak<Mutex<StdioQwenWorkerClient>>,
}

impl SessionSlotEntry {
    pub(super) fn refresh_cached_summary(&self, sess: &ManagedSqlSession) {
        *self
            .cached_summary
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = sess.summary_card();
    }

    pub(super) fn snapshot_summary(&self) -> Value {
        match self.session.try_lock() {
            Ok(guard) => {
                let card = guard.summary_card();
                *self
                    .cached_summary
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = card.clone();
                card
            }
            Err(TryLockError::Poisoned(p)) => p.into_inner().summary_card(),
            Err(TryLockError::WouldBlock) => {
                let mut card = self
                    .cached_summary
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                card["shared_worker_sessions"] = json!(self.worker_weak.strong_count());
                card
            }
        }
    }
}

impl SessionFleetServer {
    fn dispatch_parsed_object(&self, val: Value) -> Option<JsonRpcResponse> {
        let validated = match parse_jsonrpc_request_object(val) {
            Ok(req) => req,
            Err(err_resp) => return Some(*err_resp),
        };
        let resp = self.dispatch_rpc_request(
            match &validated.id {
                RpcRequestId::Notification => Value::Null,
                RpcRequestId::Request(id_val) => id_val.clone(),
            },
            &validated.method,
            validated.params,
        );
        match validated.id {
            RpcRequestId::Notification => None,
            RpcRequestId::Request(_) => Some(resp),
        }
    }

    /// Parse and execute one raw JSON-RPC 2.0 line (`Single` object or `Batch` array).
    pub fn handle_raw_wire_line(&self, raw_json: &str) -> Option<RpcWireReply> {
        let parsed: Value = match serde_json::from_str(raw_json) {
            Ok(v) => v,
            Err(e) => {
                return Some(RpcWireReply::Single(JsonRpcResponse::err(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    format!("JSON-RPC parse error: {e}"),
                )));
            }
        };
        match parsed {
            Value::Array(batch) => {
                if batch.is_empty() {
                    return Some(RpcWireReply::Single(JsonRpcResponse::err(
                        Value::Null,
                        JSONRPC_INVALID_REQUEST,
                        "JSON-RPC 2.0 batch request array must not be empty",
                    )));
                }
                let mut replies = Vec::with_capacity(batch.len());
                for item in batch {
                    if let Some(out) = self.dispatch_parsed_object(item) {
                        replies.push(out);
                    }
                    if self.shutdown_requested() {
                        break;
                    }
                }
                (!replies.is_empty()).then_some(RpcWireReply::Batch(replies))
            }
            other => self.dispatch_parsed_object(other).map(RpcWireReply::Single),
        }
    }

    /// Parse and execute one single-object JSON-RPC 2.0 line (`None` for notifications).
    pub fn handle_raw_line(&self, raw_json: &str) -> Option<JsonRpcResponse> {
        match self.handle_raw_wire_line(raw_json)? {
            RpcWireReply::Single(resp) => Some(resp),
            RpcWireReply::Batch(mut items) => {
                if items.len() == 1 {
                    items.pop()
                } else {
                    Some(JsonRpcResponse::err(
                        Value::Null,
                        JSONRPC_INVALID_REQUEST,
                        "expected single JSON-RPC 2.0 request object; use handle_raw_wire_line for batch arrays",
                    ))
                }
            }
        }
    }

    /// Serve newline-delimited `JSON-RPC 2.0` requests from `reader` to `writer` until `EOF` or `"daemon.shutdown"`.
    pub fn serve_stdio(&self, reader: &mut dyn BufRead, writer: &mut dyn Write) -> Result<()> {
        loop {
            match read_next_rpc_frame(reader)? {
                RpcFrameReadOutcome::Eof => break,
                RpcFrameReadOutcome::OversizedFrame { limit_bytes } => {
                    let err_resp = RpcWireReply::Single(JsonRpcResponse::err(
                        Value::Null,
                        JSONRPC_INVALID_REQUEST,
                        format!("JSON-RPC frame exceeded maximum size ({limit_bytes} bytes)"),
                    ));
                    write_jsonl_rpc_wire_reply(writer, &err_resp)?;
                }
                RpcFrameReadOutcome::InvalidUtf8 => {
                    let err_resp = RpcWireReply::Single(JsonRpcResponse::err(
                        Value::Null,
                        JSONRPC_PARSE_ERROR,
                        "JSON-RPC frame contained invalid UTF-8 bytes",
                    ));
                    write_jsonl_rpc_wire_reply(writer, &err_resp)?;
                }
                RpcFrameReadOutcome::Frame(raw_json) => {
                    if let Some(reply) = self.handle_raw_wire_line(&raw_json) {
                        write_jsonl_rpc_wire_reply(writer, &reply)?;
                    }
                    if self.shutdown_requested() {
                        break;
                    }
                }
            }
        }
        self.shutdown_all();
        Ok(())
    }
}
