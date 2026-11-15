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

/// Strip an optional surrounding Markdown fenced code block (` ```sqlite `, ` ```sql `, ` ```json `,
/// ` ```JSON `, or bare ` ``` `) and trim outer whitespace.
#[must_use]
pub fn strip_markdown_code_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    let Some(after_open) = trimmed.strip_prefix("```") else {
        return trimmed;
    };
    let body = if let Some(rest) = after_open
        .strip_prefix("sqlite")
        .or_else(|| after_open.strip_prefix("SQLITE"))
        .or_else(|| after_open.strip_prefix("sql"))
        .or_else(|| after_open.strip_prefix("SQL"))
        .or_else(|| after_open.strip_prefix("json"))
        .or_else(|| after_open.strip_prefix("JSON"))
        .filter(|rest| rest.is_empty() || rest.starts_with(char::is_whitespace))
    {
        rest.trim_start()
    } else {
        after_open.trim_start()
    };
    body.rsplit_once("```")
        .map_or_else(|| body.trim(), |(inner, _)| inner.trim())
}

#[derive(Deserialize)]
struct DriverObservationWire {
    event_id: String,
    mode: Mode,
    ok: bool,
    db_version: u64,
    table_versions: BTreeMap<TableName, u64>,
    columns: Vec<String>,
    rows: Vec<Vec<serde_json::Value>>,
    rows_affected: usize,
    message: Option<String>,
    error: Option<String>,
    #[serde(default)]
    operation: Option<ObservationOperation>,
    #[serde(default)]
    ask_reply: Option<AskUserReply>,
    #[serde(default)]
    steward_auth: StewardAuthState,
    #[serde(default)]
    is_chat_continuation: bool,
    #[serde(default)]
    execution_limit_hit: Option<SqlExecutionLimitHit>,
}

impl TryFrom<DriverObservationWire> for DriverObservation {
    type Error = String;

    fn try_from(wire: DriverObservationWire) -> std::result::Result<Self, Self::Error> {
        match (wire.ok, &wire.error) {
            (true, Some(err)) => {
                return Err(format!(
                    "invalid DriverObservation wire state: ok=true cannot carry error={err:?}"
                ));
            }
            (false, None) => {
                return Err(
                    "invalid DriverObservation wire state: ok=false requires non-None error"
                        .to_string(),
                );
            }
            (true, None) | (false, Some(_)) => {}
        }
        Ok(Self {
            event_id: wire.event_id,
            mode: wire.mode,
            ok: wire.ok,
            db_version: wire.db_version,
            table_versions: wire.table_versions,
            columns: wire.columns,
            rows: wire.rows,
            rows_affected: wire.rows_affected,
            message: wire.message,
            error: wire.error,
            operation: wire.operation,
            ask_reply: wire.ask_reply,
            steward_auth: wire.steward_auth,
            is_chat_continuation: wire.is_chat_continuation,
            execution_limit_hit: wire.execution_limit_hit,
        })
    }
}

/// Observation envelope returned by [`crate::driver::LiveSqlSessionDriver`] or `LiveRustAstDailyDriver`
/// after executing a turn's action. Sealed against raw struct literals and validated on `Deserialize`
/// so `ok: true` + `error: Some(_)` and `ok: false` + `error: None` cannot be constructed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "DriverObservationWire")]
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

#[cfg(test)]
mod observation_serde_tests {
    use super::{strip_markdown_code_fence, DriverObservation};
    use portia_core::{Mode, StewardAuthState};
    use std::collections::BTreeMap;

    #[test]
    fn driver_observation_deserialize_enforces_ok_iff_error_is_none() {
        let valid_ok = DriverObservation::ok_probe(
            "ev-1",
            1,
            BTreeMap::new(),
            vec!["table_name".to_string()],
            vec![],
            StewardAuthState::NotRequired,
        );
        let ok_json = serde_json::to_string(&valid_ok).unwrap();
        let round_trip_ok: DriverObservation = serde_json::from_str(&ok_json).unwrap();
        assert_eq!(round_trip_ok, valid_ok);

        let valid_err = DriverObservation::domain_err(
            "ev-2",
            Mode::Write,
            1,
            BTreeMap::new(),
            "StewardAuthorizationViolation",
            None,
            StewardAuthState::Denied,
        );
        let err_json = serde_json::to_string(&valid_err).unwrap();
        let round_trip_err: DriverObservation = serde_json::from_str(&err_json).unwrap();
        assert_eq!(round_trip_err, valid_err);

        let contradictory_ok_with_err = serde_json::json!({
            "event_id": "ev-bad-1",
            "mode": "Probe",
            "ok": true,
            "db_version": 0,
            "table_versions": {},
            "columns": [],
            "rows": [],
            "rows_affected": 0,
            "message": null,
            "error": "boom"
        });
        let err1 = serde_json::from_value::<DriverObservation>(contradictory_ok_with_err)
            .expect_err("ok=true with Some(error) must be rejected");
        assert!(err1.to_string().contains("ok=true cannot carry error"));

        let contradictory_err_without_msg = serde_json::json!({
            "event_id": "ev-bad-2",
            "mode": "Write",
            "ok": false,
            "db_version": 0,
            "table_versions": {},
            "columns": [],
            "rows": [],
            "rows_affected": 0,
            "message": null,
            "error": null
        });
        let err2 = serde_json::from_value::<DriverObservation>(contradictory_err_without_msg)
            .expect_err("ok=false with error=None must be rejected");
        assert!(err2.to_string().contains("ok=false requires non-None error"));
    }

    #[test]
    fn strip_markdown_code_fence_handles_sql_sqlite_json_and_plain_payloads() {
        assert_eq!(strip_markdown_code_fence("```sqlite\nSELECT 1;\n```"), "SELECT 1;");
        assert_eq!(strip_markdown_code_fence("```sql\nSELECT 1;\n```"), "SELECT 1;");
        assert_eq!(strip_markdown_code_fence("```json\n{\"a\": 1}\n```"), "{\"a\": 1}");
        assert_eq!(strip_markdown_code_fence("```JSON\n{\"a\": 1}\n```"), "{\"a\": 1}");
        assert_eq!(strip_markdown_code_fence("```\nSHOW TABLES;\n```"), "SHOW TABLES;");
        assert_eq!(strip_markdown_code_fence("  SELECT 1;  "), "SELECT 1;");
    }
}
