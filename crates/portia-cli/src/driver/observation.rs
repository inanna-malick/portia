//! Sealed `DriverObservation` envelope and the prompt-blind `EpistemicDomainEnv` coalgebra trait.

use super::ask_protocol::{AskUserReply, CoroutineStepEffect};
pub use super::observation_ops::{
    AstOperation, ColumnSchemaInfo, ObservationOperation, ReadPurpose, SqlExecutionLimitHit,
    TableSchemaInfo,
};
pub use super::table_name::TableName;
use anyhow::Result;
use portia_core::{Mode, StewardAuthState};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Observation envelope returned by [`crate::driver::LiveSqlSessionDriver`] or `LiveRustAstDailyDriver`
/// after executing a turn's action. Sealed against raw struct literals so `ok: true` + `error: Some(_)`
/// and `ok: false` + `error: None` cannot be constructed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DriverObservation {
    pub event_id: String,
    pub mode: Mode,
    pub ok: bool,
    pub db_version: u64,
    pub table_versions: BTreeMap<TableName, u64>,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<serde_json::Value>>,
    pub rows_affected: usize,
    pub message: Option<String>,
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation: Option<ObservationOperation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ask_reply: Option<AskUserReply>,
    #[serde(default)]
    pub steward_auth: StewardAuthState,
    #[serde(default)]
    pub is_chat_continuation: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_limit_hit: Option<SqlExecutionLimitHit>,
}

impl DriverObservation {
    fn base_ok(
        event_id: impl Into<String>,
        mode: Mode,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        steward_auth: StewardAuthState,
    ) -> Self {
        Self {
            event_id: event_id.into(),
            mode,
            ok: true,
            db_version,
            table_versions,
            columns: Vec::new(),
            rows: Vec::new(),
            rows_affected: 0,
            message: None,
            error: None,
            operation: None,
            ask_reply: None,
            steward_auth,
            is_chat_continuation: false,
            execution_limit_hit: None,
        }
    }

    #[must_use]
    pub fn ok_probe(
        event_id: impl Into<String>,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        columns: Vec<String>,
        rows: Vec<Vec<serde_json::Value>>,
        steward_auth: StewardAuthState,
    ) -> Self {
        let rows_affected = rows.len();
        let mut obs = Self::base_ok(event_id, Mode::Probe, db_version, table_versions, steward_auth);
        obs.columns = columns;
        obs.rows = rows;
        obs.rows_affected = rows_affected;
        obs
    }

    #[must_use]
    pub fn ok_read(
        event_id: impl Into<String>,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        columns: Vec<String>,
        rows: Vec<Vec<serde_json::Value>>,
        operation: Option<ObservationOperation>,
        steward_auth: StewardAuthState,
    ) -> Self {
        let rows_affected = rows.len();
        let mut obs = Self::base_ok(event_id, Mode::Read, db_version, table_versions, steward_auth);
        obs.columns = columns;
        obs.rows = rows;
        obs.rows_affected = rows_affected;
        obs.operation = operation;
        obs
    }

    #[must_use]
    pub fn ok_write(
        event_id: impl Into<String>,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        rows_affected: usize,
        operation: Option<ObservationOperation>,
        steward_auth: StewardAuthState,
    ) -> Self {
        let mut obs = Self::base_ok(event_id, Mode::Write, db_version, table_versions, steward_auth);
        obs.rows_affected = rows_affected;
        obs.operation = operation;
        obs
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn ok_ask(
        event_id: impl Into<String>,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        columns: Vec<String>,
        rows: Vec<Vec<serde_json::Value>>,
        rows_affected: usize,
        message: Option<String>,
        ask_reply: Option<AskUserReply>,
        steward_auth: StewardAuthState,
    ) -> Self {
        let mut obs = Self::base_ok(event_id, Mode::Ask, db_version, table_versions, steward_auth);
        obs.columns = columns;
        obs.rows = rows;
        obs.rows_affected = rows_affected;
        obs.message = message;
        obs.ask_reply = ask_reply;
        obs
    }

    #[must_use]
    pub fn ok_terminal(
        event_id: impl Into<String>,
        mode: Mode,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        message: Option<String>,
        steward_auth: StewardAuthState,
    ) -> Self {
        debug_assert!(matches!(mode, Mode::Result | Mode::Abstain));
        let mut obs = Self::base_ok(event_id, mode, db_version, table_versions, steward_auth);
        obs.message = message;
        obs
    }

    #[must_use]
    pub fn domain_err(
        event_id: impl Into<String>,
        mode: Mode,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        error: impl Into<String>,
        operation: Option<ObservationOperation>,
        steward_auth: StewardAuthState,
    ) -> Self {
        Self {
            event_id: event_id.into(),
            mode,
            ok: false,
            db_version,
            table_versions,
            columns: Vec::new(),
            rows: Vec::new(),
            rows_affected: 0,
            message: None,
            error: Some(error.into()),
            operation,
            ask_reply: None,
            steward_auth,
            is_chat_continuation: false,
            execution_limit_hit: None,
        }
    }

    #[must_use]
    pub fn with_message(mut self, message: Option<String>) -> Self {
        self.message = message;
        self
    }

    #[must_use]
    pub fn with_operation(mut self, operation: Option<ObservationOperation>) -> Self {
        self.operation = operation;
        self
    }

    #[must_use]
    pub fn with_columns_and_rows(
        mut self,
        columns: Vec<String>,
        rows: Vec<Vec<serde_json::Value>>,
    ) -> Self {
        self.columns = columns;
        self.rows = rows;
        self
    }

    #[must_use]
    pub const fn with_rows_affected(mut self, rows_affected: usize) -> Self {
        self.rows_affected = rows_affected;
        self
    }

    #[must_use]
    pub fn with_execution_limit_hit(mut self, hit: Option<SqlExecutionLimitHit>) -> Self {
        self.execution_limit_hit = hit;
        self
    }

    #[must_use]
    pub const fn with_chat_continuation(mut self, is_chat_continuation: bool) -> Self {
        self.is_chat_continuation = is_chat_continuation;
        self
    }
}

/// Prompt-blind (`∀prompt` Free Theorem) coalgebra unifying external epistemic environments
/// (`LiveSqlSessionDriver` and `LiveRustAstDailyDriver`) so the single
/// OODA coroutine loop in [`crate::worker::run_epistemic_env_turn_sequence_streaming_into`]
/// drives SQL databases and Rust AST typed-hole modules identically without `user_prompt` access.
pub trait EpistemicDomainEnv {
    fn begin_new_task(&mut self);
    fn reset_epistemic_session(&mut self);
    fn state_version(&self) -> u64;
    fn steward_auth(&self) -> StewardAuthState {
        StewardAuthState::NotRequired
    }
    fn legal_modes(&self) -> Result<portia_core::LegalModeSet>;
    fn payload_grammar_spec(
        &self,
        mode: portia_core::Mode,
    ) -> Result<portia_core::GrammarCartridgeSpec>;
    fn classify_step_effect(&self, mode: portia_core::Mode, payload: &str) -> CoroutineStepEffect;
    fn execute_turn_action(
        &mut self,
        action: &portia_core::relay::TypedTurnAction,
        ask_callback: &mut dyn FnMut(&str) -> Result<String>,
    ) -> DriverObservation;
    fn on_tui_session_open(&self, _tui: &mut crate::tui::TwoPaneTuiState) {}
    fn on_tui_turn_completed(
        &self,
        _mode: portia_core::Mode,
        _obs: &DriverObservation,
        _tui: &mut crate::tui::TwoPaneTuiState,
    ) {
    }
}
