//! Sealed `DriverObservation` envelope and [`portia_runtime::EpisodeObservation`] implementation.

use crate::session::ask_protocol::AskUserReply;
pub use super::ops::{
    ColumnSchemaInfo, ObservationOperation, ReadPurpose, SqlExecutionLimitHit, TableSchemaInfo,
};
pub use crate::table_name::TableName;
use super::wire::format_observation_wire_chunk;
use portia_core::{Mode, WriteConfirmState};
pub use portia_runtime::{EpistemicDomainEnv, EpisodeObservation, ObservationWireChunk};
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
    let body = if let Some(rest) = ["sqlite", "SQLITE", "sql", "SQL", "json", "JSON"]
        .into_iter()
        .find_map(|tag| after_open.strip_prefix(tag))
        .filter(|rest| rest.is_empty() || rest.starts_with(char::is_whitespace))
    {
        rest.trim_start()
    } else {
        after_open.trim_start()
    };
    body.rsplit_once("```")
        .map_or_else(|| body.trim(), |(inner, _)| inner.trim())
}

/// Catalog metadata attached to a `DESCRIBE <table>;` probe observation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbeTableConstraints {
    pub relation_kind: portia_core::RelationKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub foreign_keys: Vec<portia_core::domain::ForeignKeyEdge>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub referenced_by: Vec<portia_core::domain::ForeignKeyEdge>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub check_constraints: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unique_constraints: Vec<Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triggers: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view_definition: Option<String>,
}

/// A repeated read at the same database epoch whose complete result was observed earlier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepeatedRead {
    pub prior_row_count: usize,
    pub unread_probed_tables: Vec<String>,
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
    write_confirm: WriteConfirmState,
    #[serde(default)]
    is_chat_continuation: bool,
    #[serde(default)]
    execution_limit_hit: Option<SqlExecutionLimitHit>,
    #[serde(default)]
    read_completeness: Option<portia_core::ReadCompleteness>,
    #[serde(default)]
    repeated_read: Option<Box<RepeatedRead>>,
    #[serde(default)]
    foreign_keys: Vec<portia_core::domain::ForeignKeyEdge>,
    #[serde(default)]
    referenced_by: Vec<portia_core::domain::ForeignKeyEdge>,
    #[serde(default)]
    relation_kind: Option<portia_core::RelationKind>,
    #[serde(default)]
    check_constraints: Vec<String>,
    #[serde(default)]
    unique_constraints: Vec<Vec<String>>,
    #[serde(default)]
    triggers: Vec<String>,
    #[serde(default)]
    view_definition: Option<String>,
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
            write_confirm: wire.write_confirm,
            is_chat_continuation: wire.is_chat_continuation,
            execution_limit_hit: wire.execution_limit_hit,
            read_completeness: wire.read_completeness,
            repeated_read: wire.repeated_read,
            probe_constraints: (wire.relation_kind.is_some()
                || !wire.foreign_keys.is_empty()
                || !wire.referenced_by.is_empty()
                || !wire.check_constraints.is_empty()
                || !wire.unique_constraints.is_empty()
                || !wire.triggers.is_empty()
                || wire.view_definition.is_some())
            .then(|| {
                Box::new(ProbeTableConstraints {
                    relation_kind: wire.relation_kind.unwrap_or_default(),
                    foreign_keys: wire.foreign_keys,
                    referenced_by: wire.referenced_by,
                    check_constraints: wire.check_constraints,
                    unique_constraints: wire.unique_constraints,
                    triggers: wire.triggers,
                    view_definition: wire.view_definition,
                })
            }),
        })
    }
}

/// Observation envelope returned by [`super::sql_session::LiveSqlSessionDriver`] or `LiveRustAstDailyDriver`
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
    pub write_confirm: WriteConfirmState,
    #[serde(default)]
    pub is_chat_continuation: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_limit_hit: Option<SqlExecutionLimitHit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_completeness: Option<portia_core::ReadCompleteness>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeated_read: Option<Box<RepeatedRead>>,
    #[serde(flatten, default, skip_serializing_if = "Option::is_none")]
    pub probe_constraints: Option<Box<ProbeTableConstraints>>,
}

impl DriverObservation {
    fn base_ok(
        event_id: impl Into<String>,
        mode: Mode,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        write_confirm: WriteConfirmState,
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
            write_confirm,
            is_chat_continuation: false,
            execution_limit_hit: None,
            read_completeness: None,
            repeated_read: None,
            probe_constraints: None,
        }
    }

    #[must_use]
    pub fn ok_probe(
        event_id: impl Into<String>,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        columns: Vec<String>,
        rows: Vec<Vec<serde_json::Value>>,
        write_confirm: WriteConfirmState,
    ) -> Self {
        let rows_affected = rows.len();
        Self::base_ok(event_id, Mode::Probe, db_version, table_versions, write_confirm)
            .with_columns_and_rows(columns, rows)
            .with_rows_affected(rows_affected)
    }

    #[must_use]
    pub fn ok_read(
        event_id: impl Into<String>,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        columns: Vec<String>,
        rows: Vec<Vec<serde_json::Value>>,
        operation: Option<ObservationOperation>,
        write_confirm: WriteConfirmState,
    ) -> Self {
        let rows_affected = rows.len();
        Self::base_ok(event_id, Mode::Read, db_version, table_versions, write_confirm)
            .with_columns_and_rows(columns, rows)
            .with_rows_affected(rows_affected)
            .with_operation(operation)
    }

    #[must_use]
    pub fn ok_write(
        event_id: impl Into<String>,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        rows_affected: usize,
        operation: Option<ObservationOperation>,
        write_confirm: WriteConfirmState,
    ) -> Self {
        Self::base_ok(event_id, Mode::Write, db_version, table_versions, write_confirm)
            .with_rows_affected(rows_affected)
            .with_operation(operation)
    }

    #[must_use]
    pub fn ok_write_vetoed(
        event_id: impl Into<String>,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        operation: Option<ObservationOperation>,
    ) -> Self {
        let mut obs = Self::base_ok(
            event_id,
            Mode::Write,
            db_version,
            table_versions,
            WriteConfirmState::OperatorVetoed,
        )
        .with_operation(operation);
        obs.ask_reply = Some(AskUserReply::WriteVetoed);
        obs
    }

    #[must_use]
    pub fn ok_write_revised(
        event_id: impl Into<String>,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        operation: Option<ObservationOperation>,
        operator_note: String,
    ) -> Self {
        let mut obs = Self::base_ok(
            event_id,
            Mode::Write,
            db_version,
            table_versions,
            WriteConfirmState::Ready,
        )
        .with_operation(operation)
        .with_message(Some(operator_note.clone()));
        obs.ask_reply = Some(AskUserReply::WriteRevised { operator_note });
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
        write_confirm: WriteConfirmState,
    ) -> Self {
        let mut obs = Self::base_ok(event_id, Mode::Ask, db_version, table_versions, write_confirm)
            .with_columns_and_rows(columns, rows)
            .with_rows_affected(rows_affected)
            .with_message(message);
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
        write_confirm: WriteConfirmState,
    ) -> Self {
        debug_assert!(matches!(mode, Mode::Ask | Mode::Result | Mode::Abstain));
        Self::base_ok(event_id, mode, db_version, table_versions, write_confirm)
            .with_message(message)
    }

    #[must_use]
    pub fn domain_err(
        event_id: impl Into<String>,
        mode: Mode,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        error: impl Into<String>,
        operation: Option<ObservationOperation>,
        write_confirm: WriteConfirmState,
    ) -> Self {
        let mut obs = Self::base_ok(event_id, mode, db_version, table_versions, write_confirm)
            .with_operation(operation);
        obs.ok = false;
        obs.error = Some(error.into());
        obs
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
    pub const fn with_read_completeness(
        mut self,
        completeness: Option<portia_core::ReadCompleteness>,
    ) -> Self {
        self.read_completeness = completeness;
        self
    }

    #[must_use]
    pub fn with_ask_reply(mut self, ask_reply: Option<AskUserReply>) -> Self {
        self.ask_reply = ask_reply;
        self
    }

    #[must_use]
    pub const fn with_chat_continuation(mut self, is_chat_continuation: bool) -> Self {
        self.is_chat_continuation = is_chat_continuation;
        self
    }

    #[must_use]
    pub fn with_table_constraints(
        mut self,
        relation_kind: portia_core::RelationKind,
        foreign_keys: Vec<portia_core::domain::ForeignKeyEdge>,
        check_constraints: Vec<String>,
    ) -> Self {
        self.probe_constraints = Some(Box::new(ProbeTableConstraints {
            relation_kind,
            foreign_keys,
            referenced_by: Vec::new(),
            check_constraints,
            unique_constraints: Vec::new(),
            triggers: Vec::new(),
            view_definition: None,
        }));
        self
    }

    #[must_use]
    pub fn with_probed_schema_metadata(mut self, schema: &portia_core::TableSchema) -> Self {
        self.probe_constraints = Some(Box::new(ProbeTableConstraints {
            relation_kind: schema.relation_kind,
            foreign_keys: schema.foreign_keys.clone(),
            referenced_by: schema.referenced_by.clone(),
            check_constraints: schema.check_constraints.clone(),
            unique_constraints: schema.unique_constraints.clone(),
            triggers: schema.triggers.clone(),
            view_definition: schema.view_definition.clone(),
        }));
        self
    }
}

impl EpisodeObservation for DriverObservation {
    fn event_id(&self) -> &str { &self.event_id }
    fn mode(&self) -> Mode { self.mode }
    fn is_ok(&self) -> bool { self.ok }
    fn error_message(&self) -> Option<&str> { self.error.as_deref() }
    fn rows_affected(&self) -> usize { self.rows_affected }
    fn has_ask_reply(&self) -> bool {
        self.ok
            && self.ask_reply.is_some()
            && !matches!(self.ask_reply, Some(AskUserReply::YieldedToUser))
    }
    fn is_chat_continuation(&self) -> bool { self.is_chat_continuation }
    fn format_wire_chunk(
        &self,
    ) -> std::result::Result<ObservationWireChunk, portia_runtime::BoxedEnvError> {
        format_observation_wire_chunk(self).map_err(Into::into)
    }
}
