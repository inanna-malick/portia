//! Algebraic state types, wire DTOs, and cycle detection for `portia-rpc`.
//!
//! Models session coroutine suspension (`Idle` vs `AwaitingAskReply`) and disjoint RPC method
//! payloads (`PromptSessionArgs` vs `ResumeSessionArgs`) as closed sum types (`|Type| == |ValidStates|`).

use crate::session::breakpoint::AskBreakpointView;
pub use crate::session::workspace::redact_db_url_credentials;
use portia_core::relay::{CompletedRelayTurn, WireModeLabel};
pub use portia_core::CartridgeRequestSpec;
use portia_core::{
    LayerIndex, Mode, PenOwner, RouteTag, SessionPolicyError, SessionResumeAction,
    SessionWritePolicy,
};
pub use portia_runtime::{
    EpisodeMachine, MountedCartridgeState, SessionEvent, TurnCycleDetector,
};
use portia_runtime::{MAX_WIRE_OBSERVATION_ROWS, MAX_WIRE_PROBE_ROWS};
use portia_sql::{
    AskInteractionMode, AskUserReply, DriverObservation, RedactedDbDisplay, SqlExecutionLimitHit,
    TableSchemaInfo,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;


/// Typed session identifier key (`"s-1"`, `"s-2"`, ...) indexing [`super::server::SessionFleetServer`].
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SessionId(pub String);

impl SessionId {
    #[must_use]
    pub fn new(raw: impl Into<String>) -> Self {
        Self(raw.into())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for SessionId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// CLI-level defaults passed to `portia-cli rpc`.
#[derive(Debug, Clone)]
pub struct RpcServerCliArgs {
    pub default_model: String,
    pub default_cartridge: portia_core::CartridgeRequestSpec,
    pub worker_cmd: Option<String>,
    pub model_family: Option<String>,
    pub allow_cartridge_model_mismatch: bool,
}

impl RpcServerCliArgs {
    pub const DEFAULT_MODEL: &'static str = "Qwen/Qwen3.5-0.8B-Base";
}

/// Active multi-turn OODA task state backed by [`EpisodeMachine<DriverObservation>`].
#[derive(Debug)]
pub struct PendingOodaTask {
    pub machine: EpisodeMachine<DriverObservation>,
    pub db_version_before: u64,
    pub recorded_span_cursor: usize,
    pub settled_span_cursor: usize,
    pub task_mounted_banks: Vec<String>,
}

/// Exact warm-KV continuation frame when a session pauses at out-of-context `[MODE: Write]`
/// confirmation (`WriteSqlConfirm`) or `[MODE: Ask]` clarification (`ConversationalClarify`).
#[derive(Debug)]
pub struct SuspendedAskState {
    pub task: PendingOodaTask,
    pub pending_ask_turn: CompletedRelayTurn,
    pub tui_turn_idx: usize,
    pub interaction_mode: AskInteractionMode,
    pub breakpoint: AskBreakpointView,
}

/// Serializable wire status of a managed SQL session (`"idle"` vs `"awaiting_ask_reply"`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionRunStatus {
    #[default]
    Idle,
    AwaitingAskReply,
}

impl SessionRunStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::AwaitingAskReply => "awaiting_ask_reply",
        }
    }
}

#[derive(Debug, Default)]
pub enum SessionRunState {
    #[default]
    Idle,
    AwaitingAskReply(Box<SuspendedAskState>),
}

impl SessionRunState {
    #[must_use]
    pub const fn status(&self) -> SessionRunStatus {
        match self {
            Self::Idle => SessionRunStatus::Idle,
            Self::AwaitingAskReply(_) => SessionRunStatus::AwaitingAskReply,
        }
    }

    #[must_use]
    pub const fn slug(&self) -> &'static str {
        self.status().as_str()
    }
}

#[must_use]
pub const fn pen_owner_wire_str(pen: PenOwner) -> &'static str {
    match pen {
        PenOwner::HarnessPen => "HarnessPen",
        PenOwner::RouterPen => "RouterPen",
        PenOwner::PayloadPen => "PayloadPen",
    }
}

#[must_use]
pub const fn ask_interaction_mode_slug(mode: &AskInteractionMode) -> &'static str {
    mode.slug()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenSessionArgs {
    pub db: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caller: Option<portia_sql_types::InteractionChannel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_only: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yolo: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isolate_db_copy: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_turns: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_layer: Option<LayerIndex>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_cmd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_cartridge_model_mismatch: Option<bool>,
}

impl OpenSessionArgs {
    /// Reject conflicting read-only and pre-authorized write flags.
    pub fn parse_write_policy(&self) -> std::result::Result<SessionWritePolicy, SessionPolicyError> {
        SessionWritePolicy::try_from_dto_flags(
            self.read_only.unwrap_or(false),
            self.yolo.unwrap_or(false),
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptSessionArgs {
    pub session_id: SessionId,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_turns: Option<usize>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResumeSessionArgs {
    pub session_id: SessionId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choice: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_indices: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_choices: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revise: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_turns: Option<usize>,
}

impl ResumeSessionArgs {
    /// Parse the 9 optional resume fields once at the RPC boundary via
    /// [`SessionResumeAction::try_from_rpc_fields`], failing closed on empty or conflicting fields
    /// while tolerating empty companion DTO containers (`selected_indices: []`, `reply: ""`) when
    /// a valid primary action (`index: 0`) is present.
    pub fn parse_action(&self) -> std::result::Result<SessionResumeAction, SessionPolicyError> {
        SessionResumeAction::try_from_rpc_fields(
            self.cancel,
            self.decision.as_deref(),
            self.revise.as_deref(),
            self.index,
            self.selected_indices.clone(),
            self.choice.as_deref(),
            self.selected_choices.clone(),
            self.reply.as_deref(),
            self.message.as_deref(),
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectSessionArgs {
    pub session_id: SessionId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_token_ids: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_captured_norms: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuerySessionArgs {
    pub session_id: SessionId,
    pub sql: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionIdArgs {
    pub session_id: SessionId,
}

/// Wire label of a [`RouteTag`] serialized as its canonical open tag (`"<sql>"` vs `"<to_user>"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WireRouteOpenTag(pub RouteTag);

impl Serialize for WireRouteOpenTag {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0.open_tag())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SessionTurnTraceEntry {
    pub turn_index: usize,
    pub mode: WireModeLabel,
    pub route: WireRouteOpenTag,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub thinking: String,
    pub plan: String,
    pub payload: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<portia_sql::ResultPayload>,
    pub ok: bool,
    pub db_version: u64,
    pub rows_affected: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub write_commit_receipt: Option<Box<portia_sql::WriteCommitReceipt>>,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Value>>,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ask_reply: Option<AskUserReply>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_limit_hit: Option<SqlExecutionLimitHit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl SessionTurnTraceEntry {
    #[must_use]
    pub fn from_session_event(turn_index: usize, ev: &SessionEvent<DriverObservation>) -> Self {
        let total_rows = ev.observation.rows.len();
        let row_cap = match ev.mode {
            Mode::Read => MAX_WIRE_OBSERVATION_ROWS,
            Mode::Probe => MAX_WIRE_PROBE_ROWS,
            Mode::Ask | Mode::Write | Mode::Result | Mode::Abstain => total_rows,
        };
        let keep = total_rows.min(row_cap);
        let rows = ev.observation.rows[..keep].to_vec();
        let truncated = (total_rows > keep) || ev.observation.execution_limit_hit.is_some();
        Self {
            turn_index,
            mode: WireModeLabel(ev.mode),
            route: WireRouteOpenTag(ev.route),
            thinking: ev.thinking.clone(),
            plan: ev.plan.trim().to_string(),
            payload: ev.payload.trim().to_string(),
            result: match &ev.action {
                portia_core::relay::TypedTurnAction::SubmitResult { payload, .. } => {
                    Some(payload.clone())
                }
                portia_core::relay::TypedTurnAction::ProbeSchema { .. }
                | portia_core::relay::TypedTurnAction::ReadQuery { .. }
                | portia_core::relay::TypedTurnAction::WriteMutation { .. }
                | portia_core::relay::TypedTurnAction::AskUser { .. }
                | portia_core::relay::TypedTurnAction::AbstainTask { .. } => None,
            },
            ok: ev.observation.ok,
            db_version: ev.observation.db_version,
            rows_affected: ev.observation.rows_affected,
            write_commit_receipt: ev.observation.write_commit_receipt.clone(),
            columns: ev.observation.columns.clone(),
            rows,
            truncated,
            ask_reply: ev.observation.ask_reply.clone(),
            execution_limit_hit: ev.observation.execution_limit_hit.clone(),
            error: ev.observation.error.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SessionOpenReceipt {
    pub session_id: SessionId,
    pub label: String,
    pub dialect: String,
    pub db_path: RedactedDbDisplay,
    pub working_db_path: RedactedDbDisplay,
    pub isolated_db_copy: bool,
    pub model: String,
    pub cartridge: String,
    pub read_only: bool,
    pub yolo: bool,
    pub shared_worker_sessions: usize,
    pub tables: Vec<TableSchemaInfo>,
    pub state: SessionRunStatus,
}
