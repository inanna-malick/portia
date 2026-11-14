//! Algebraic state types, wire DTOs, and cycle detection for `portia-cli mcp`.
//!
//! Models subagent coroutine suspension (`Idle` vs `AwaitingAskReply`) and database workspace
//! isolation (`Direct` vs `IsolatedCopy`) as closed sum types so invalid combinations are
//! unrepresentable (`|Type| == |ValidStates|`).

use super::gui_form::McpAskGuiForm;
use crate::driver::{AskInteractionMode, AskPromptKind, SqlExecutionLimitHit, TableSchemaInfo};
use crate::worker::protocol::{MAX_WIRE_OBSERVATION_ROWS, MAX_WIRE_PROBE_ROWS};
use crate::worker::{SessionEvent, SessionRunError};
use portia_core::relay::CompletedRelayTurn;
use portia_core::{Mode, PenOwner, StewardAuthState};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// CLI-level defaults passed to `portia-cli mcp`.
#[derive(Debug, Clone)]
pub struct McpServerCliArgs {
    pub default_model: String,
    pub default_cartridge: Option<PathBuf>,
    pub worker_cmd: Option<String>,
    pub model_family: Option<String>,
    pub allow_cartridge_model_mismatch: bool,
}

/// Backing SQLite file ownership for a [`super::subagent::ManagedSqlSubagent`].
#[derive(Debug)]
pub enum DbWorkspace {
    /// Operates directly against the caller's live `.sqlite` path.
    Direct { db_path: PathBuf },
    /// Operates against an isolated temporary clone removed when the subagent is killed.
    IsolatedCopy {
        source_db_path: PathBuf,
        working_db_path: PathBuf,
        _sandbox_dir: tempfile::TempDir,
    },
}

impl DbWorkspace {
    #[must_use]
    pub fn source_db_path(&self) -> &Path {
        match self {
            Self::Direct { db_path } => db_path,
            Self::IsolatedCopy { source_db_path, .. } => source_db_path,
        }
    }

    #[must_use]
    pub fn working_db_path(&self) -> &Path {
        match self {
            Self::Direct { db_path } => db_path,
            Self::IsolatedCopy {
                working_db_path, ..
            } => working_db_path,
        }
    }

    #[must_use]
    pub const fn is_isolated_copy(&self) -> bool {
        match self {
            Self::Direct { .. } => false,
            Self::IsolatedCopy { .. } => true,
        }
    }
}

/// Cycle detector preserved across `[MODE: ASK]` coroutine pause/resume boundaries.
#[derive(Debug, Default)]
pub struct McpTurnCycleDetector {
    epoch: Option<(u64, StewardAuthState)>,
    seen: BTreeMap<(Mode, String), usize>,
}

impl McpTurnCycleDetector {
    pub fn new_input(&mut self) {
        self.seen.clear();
    }

    pub fn allow_post_write_verification_reads(&mut self) {
        self.seen.retain(|(mode, _), _| *mode != Mode::Read);
    }

    pub fn observe(
        &mut self,
        mode: Mode,
        payload: &str,
        version: u64,
        steward_auth: StewardAuthState,
        turn: usize,
    ) -> std::result::Result<(), SessionRunError> {
        let current_epoch = (version, steward_auth);
        if self.epoch != Some(current_epoch) {
            self.seen.clear();
            self.epoch = Some(current_epoch);
        }
        let key = (mode, payload.trim().to_string());
        if let Some(&first_turn) = self.seen.get(&key) {
            return Err(SessionRunError::RepeatedTurn {
                first_turn,
                repeated_turn: turn,
                mode,
                payload: key.1,
                state_version: version,
            });
        }
        self.seen.insert(key, turn);
        Ok(())
    }
}

/// Active multi-turn OODA task state held across turns and `[MODE: ASK]` suspensions.
#[derive(Debug)]
pub struct PendingOodaTask {
    pub user_prompt: String,
    pub max_turns: usize,
    pub base_tui_turn_idx: usize,
    pub next_turn_idx: usize,
    pub db_version_before: u64,
    pub cycles: McpTurnCycleDetector,
    pub task_events: Vec<SessionEvent>,
    pub task_mounted_banks: Vec<String>,
}

/// Exact warm-KV continuation frame when a subagent pauses at `[MODE: ASK]`.
#[derive(Debug)]
pub struct SuspendedAskState {
    pub task: PendingOodaTask,
    pub pending_ask_turn: CompletedRelayTurn,
    pub tui_turn_idx: usize,
    pub prompt_kind: AskPromptKind,
    pub interaction_mode: AskInteractionMode,
    pub question: String,
    pub choices: Vec<String>,
    pub context_hint: Option<String>,
    pub gui_form: McpAskGuiForm,
}

/// Typestate of a managed SQL subagent (`Idle` vs paused on `[MODE: ASK]`).
#[derive(Debug, Default)]
pub enum SubagentRunState {
    #[default]
    Idle,
    AwaitingAskReply(Box<SuspendedAskState>),
}

impl SubagentRunState {
    #[must_use]
    pub const fn slug(&self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::AwaitingAskReply(_) => "awaiting_ask_reply",
        }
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
pub const fn ask_prompt_kind_wire_str(kind: AskPromptKind) -> &'static str {
    match kind {
        AskPromptKind::Permission => "permission",
        AskPromptKind::Clarification => "clarification",
    }
}

#[must_use]
pub const fn ask_interaction_mode_slug(mode: &AskInteractionMode) -> &'static str {
    match mode {
        AskInteractionMode::ConversationalClarify => "conversational_clarify",
        AskInteractionMode::StewardPermissionChoice { .. } => "steward_permission_choice",
        AskInteractionMode::MultiSelect { .. } => "multi_select",
    }
}

#[derive(Debug, Deserialize)]
pub struct SpawnSubagentArgs {
    pub db: PathBuf,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub cartridge: Option<String>,
    #[serde(default)]
    pub read_only: Option<bool>,
    #[serde(default)]
    pub isolate_db_copy: Option<bool>,
    #[serde(default)]
    pub steward_columns: Option<Vec<String>>,
    #[serde(default)]
    pub disambiguate_candidates: Option<bool>,
    #[serde(default)]
    pub max_turns: Option<usize>,
    #[serde(default)]
    pub max_write_rows: Option<usize>,
    #[serde(default)]
    pub capture_layer: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct MessageSubagentArgs {
    pub agent_id: String,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub decision: Option<String>,
    #[serde(default)]
    pub selected_indices: Option<Vec<usize>>,
    #[serde(default)]
    pub selected_choices: Option<Vec<String>>,
    #[serde(default)]
    pub cancel: Option<bool>,
    #[serde(default)]
    pub max_turns: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct DumpContextWindowArgs {
    pub agent_id: String,
    #[serde(default)]
    pub include_token_ids: Option<bool>,
    #[serde(default)]
    pub include_captured_norms: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct AgentIdArgs {
    pub agent_id: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SubagentTurnTraceEntry {
    pub turn_index: usize,
    pub mode: String,
    pub route: String,
    pub plan: String,
    pub payload: String,
    pub ok: bool,
    pub db_version: u64,
    pub rows_affected: usize,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Value>>,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_limit_hit: Option<SqlExecutionLimitHit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl SubagentTurnTraceEntry {
    #[must_use]
    pub fn from_session_event(turn_index: usize, ev: &SessionEvent) -> Self {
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
            mode: ev.mode.as_str().to_string(),
            route: ev.route.open_tag().to_string(),
            plan: ev.plan.trim().to_string(),
            payload: ev.payload.trim().to_string(),
            ok: ev.observation.ok,
            db_version: ev.observation.db_version,
            rows_affected: ev.observation.rows_affected,
            columns: ev.observation.columns.clone(),
            rows,
            truncated,
            execution_limit_hit: ev.observation.execution_limit_hit.clone(),
            error: ev.observation.error.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SubagentSpawnReceipt {
    pub agent_id: String,
    pub label: String,
    pub db_path: String,
    pub working_db_path: String,
    pub isolated_db_copy: bool,
    pub model: String,
    pub cartridge: String,
    pub read_only: bool,
    pub tables: Vec<TableSchemaInfo>,
    pub state: String,
}
