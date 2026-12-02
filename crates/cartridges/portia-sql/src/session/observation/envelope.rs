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
use std::collections::{BTreeMap, BTreeSet};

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
    pub relation_kind: crate::schema::RelationKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub foreign_keys: Vec<crate::schema::ForeignKeyEdge>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub referenced_by: Vec<crate::schema::ForeignKeyEdge>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub check_constraints: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unique_constraints: Vec<Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triggers: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view_definition: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_wire_sql: Option<Box<str>>,
}

/// A repeated read at the same database epoch whose complete result was observed earlier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepeatedRead {
    pub prior_row_count: usize,
    pub unread_probed_tables: Vec<String>,
}

/// Proof-carrying commit receipt attached to [`DriverObservation`] **if and only if** a Portia
/// `Mode::Write` transaction durably committed (`tx.commit()` succeeded with `committed == true`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteCommitReceipt {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op: Option<crate::SqlWriteOp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_table: Option<TableName>,
    pub db_version_before: u64,
    pub db_version_after: u64,
    pub rows_affected: usize,
    pub mutated_tables: BTreeSet<TableName>,
    #[serde(default)]
    pub effect_coverage: crate::backend::WriteEffectCoverage,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommittedWriteSummary {
    pub op: Option<crate::SqlWriteOp>,
    pub target_table: Option<TableName>,
    pub rows_affected: usize,
}

impl From<&WriteCommitReceipt> for CommittedWriteSummary {
    fn from(receipt: &WriteCommitReceipt) -> Self {
        Self {
            op: receipt.op,
            target_table: receipt.target_table.as_ref().or_else(|| receipt.mutated_tables.first()).cloned(),
            rows_affected: receipt.rows_affected,
        }
    }
}

#[derive(Deserialize)]
struct ProbeMetadataWire {
    #[serde(default)]
    foreign_keys: Vec<crate::schema::ForeignKeyEdge>,
    #[serde(default)]
    referenced_by: Vec<crate::schema::ForeignKeyEdge>,
    #[serde(default)]
    relation_kind: Option<crate::schema::RelationKind>,
    #[serde(default)]
    check_constraints: Vec<String>,
    #[serde(default)]
    unique_constraints: Vec<Vec<String>>,
    #[serde(default)]
    triggers: Vec<String>,
    #[serde(default)]
    view_definition: Option<String>,
    #[serde(default)]
    probe_wire_sql: Option<Box<str>>,
}

fn read_probe_metadata<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Box<ProbeTableConstraints>>, D::Error> {
    let wire = ProbeMetadataWire::deserialize(deserializer)?;
    Ok((wire.relation_kind.is_some()
        || !wire.foreign_keys.is_empty()
        || !wire.referenced_by.is_empty()
        || !wire.check_constraints.is_empty()
        || !wire.unique_constraints.is_empty()
        || !wire.triggers.is_empty()
        || wire.view_definition.is_some()
        || wire.probe_wire_sql.is_some())
    .then(|| {
        Box::new(ProbeTableConstraints {
            relation_kind: wire.relation_kind.unwrap_or_default(),
            foreign_keys: wire.foreign_keys,
            referenced_by: wire.referenced_by,
            check_constraints: wire.check_constraints,
            unique_constraints: wire.unique_constraints,
            triggers: wire.triggers,
            view_definition: wire.view_definition,
            probe_wire_sql: wire.probe_wire_sql,
        })
    }))
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "DriverObservation")]
struct DriverObservationWire {
    event_id: String,
    mode: Mode,
    ok: bool,
    db_version: u64,
    #[serde(with = "crate::table_name::versions_wire")]
    table_versions: BTreeMap<TableName, u64>,
    columns: Vec<String>,
    rows: Vec<Vec<serde_json::Value>>,
    rows_affected: usize,
    message: Option<String>,
    error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    operation: Option<ObservationOperation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ask_reply: Option<AskUserReply>,
    #[serde(default)]
    write_confirm: WriteConfirmState,
    #[serde(default)]
    is_chat_continuation: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    execution_limit_hit: Option<SqlExecutionLimitHit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    read_completeness: Option<portia_core::ReadCompleteness>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    null_elimination: Option<crate::NullElimination>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    repeated_read: Option<Box<RepeatedRead>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    write_commit_receipt: Option<Box<WriteCommitReceipt>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    task_committed_writes: Option<Box<[CommittedWriteSummary]>>,
    #[serde(default, alias = "session_read_only", deserialize_with = "portia_sql_types::SessionAccessMode::deserialize_observed", skip_serializing_if = "Option::is_none")]
    session_access: Option<portia_sql_types::SessionAccessMode>,
    #[serde(flatten, deserialize_with = "read_probe_metadata")]
    probe_constraints: Option<Box<ProbeTableConstraints>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    resolved_result: Option<Box<portia_sql_types::ResultPayload>>,
}

/// Observation envelope validated at both serde boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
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
    pub operation: Option<ObservationOperation>,
    pub ask_reply: Option<AskUserReply>,
    pub write_confirm: WriteConfirmState,
    pub is_chat_continuation: bool,
    pub execution_limit_hit: Option<SqlExecutionLimitHit>,
    pub null_elimination: Option<crate::NullElimination>,
    pub read_completeness: Option<portia_core::ReadCompleteness>,
    pub repeated_read: Option<Box<RepeatedRead>>,
    pub write_commit_receipt: Option<Box<WriteCommitReceipt>>,
    task_committed_writes: Option<Box<[CommittedWriteSummary]>>,
    pub session_access: Option<portia_sql_types::SessionAccessMode>,
    pub probe_constraints: Option<Box<ProbeTableConstraints>>,
    pub resolved_result: Option<Box<portia_sql_types::ResultPayload>>,
}

impl Serialize for DriverObservation {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate().map_err(serde::ser::Error::custom)?;
        DriverObservationWire::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for DriverObservation {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut observation = DriverObservationWire::deserialize(deserializer)?;
        // Older drivers attached the connection's read-only flag even to failed
        // queries. Only an error was delivered at that cursor.
        if !observation.ok && matches!(observation.mode, Mode::Read | Mode::Probe) {
            observation.session_access = None;
        }
        observation.into_validated().map_err(serde::de::Error::custom)
    }
}

impl DriverObservation {
    pub(super) fn validate(&self) -> Result<(), &'static str> {
        if self.ok != self.error.is_none() {
            return Err("ok must be true exactly when error is absent");
        }
        if let Some(result) = &self.resolved_result {
            if !(self.ok && self.mode == Mode::Result) {
                return Err("resolved_result requires a successful Result");
            }
            result.validate_row_keys().map_err(|_| "resolved_result rows have inconsistent column keys")?;
        }
        if self.mode == Mode::Write && !(self.columns.is_empty() && self.rows.is_empty()) {
            return Err("a Write observation cannot carry columns or rows");
        }
        if let Some(receipt) = &self.write_commit_receipt {
            if !(self.ok && self.mode == Mode::Write && self.ask_reply.is_none()) {
                return Err("write_commit_receipt requires a committed Write");
            }
            if receipt.rows_affected != self.rows_affected
                || receipt.db_version_after != self.db_version
                || receipt.db_version_before > receipt.db_version_after
            {
                return Err("write_commit_receipt contradicts the observed row count or database epoch");
            }
            if let (Some(ObservationOperation::SqlWrite(operation)), Some(receipt_op)) = (self.operation, receipt.op) {
                if operation != receipt_op {
                    return Err("write_commit_receipt contradicts the observed write operation");
                }
            }
        } else if self.ok && self.mode == Mode::Write && self.rows_affected > 0 {
            return Err("a successful Write affecting rows requires a commit receipt");
        }
        if !self.ok && self.mode == Mode::Write && self.rows_affected != 0 {
            return Err("a failed Write cannot affect rows");
        }
        if self.ok && self.mode == Mode::Write {
            let vetoed = matches!(self.ask_reply, Some(AskUserReply::WriteVetoed));
            if self.write_confirm.is_vetoed() != vetoed
                || (vetoed && (self.rows_affected != 0 || self.write_commit_receipt.is_some()))
            {
                return Err(
                    "a vetoed Write requires a veto reply, zero rows and no commit receipt",
                );
            }
        }
        if self.ok && self.mode == Mode::Ask && self.ask_reply.is_none() {
            return Err("a successful Ask requires a structured reply");
        }
        if let Some(reply) = &self.ask_reply {
            if let AskUserReply::WriteRevised { operator_note } = reply {
                if self.rows_affected != 0 || operator_note.trim().is_empty() {
                    return Err("a revised Write requires zero affected rows and a nonblank note");
                }
            }
            let mode = match reply {
                AskUserReply::WriteVetoed | AskUserReply::WriteRevised { .. } => Mode::Write,
                AskUserReply::YieldedToUser => {
                    if !self.columns.is_empty() || !self.rows.is_empty() || self.rows_affected != 0 {
                        return Err("a yielded Ask cannot carry columns, rows or an affected count");
                    }
                    Mode::Ask
                }
                AskUserReply::PrematureNudge { message: text }
                | AskUserReply::Clarification { clarification: text } => {
                    if text.trim().is_empty() {
                        return Err("a clarification or nudge requires nonblank operator input");
                    }
                    Mode::Ask
                }
            };
            if !self.ok || self.mode != mode {
                return Err("ask_reply does not match observation mode or status");
            }
        }
        if self.is_chat_continuation != matches!(self.ask_reply, Some(AskUserReply::YieldedToUser))
        {
            return Err("chat continuation requires a successful Ask yielded to the user");
        }
        if self.probe_constraints.is_some() && !(self.ok && self.mode == Mode::Probe) {
            return Err("probe metadata requires a successful Probe");
        }
        if self.task_committed_writes.is_some() && self.mode != Mode::Read {
            return Err("task_committed_writes requires Read");
        }
        if self.session_access.is_some() && !(self.ok && matches!(self.mode, Mode::Read | Mode::Probe)) {
            return Err("observed session access requires a successful Read or Probe");
        }
        if matches!(self.operation, Some(ObservationOperation::SqlRead(_))) && self.mode != Mode::Read
            || matches!(self.operation, Some(ObservationOperation::SqlWrite(_))) && self.mode != Mode::Write {
            return Err("operation does not match observation mode");
        }
        if (self.null_elimination.is_some() || self.read_completeness.is_some() || self.execution_limit_hit.is_some() || self.repeated_read.is_some())
            && !(self.ok && self.mode == Mode::Read) {
            return Err("read metadata requires a successful Read");
        }
        if !self.ok
            && self.mode == Mode::Read
            && (!self.columns.is_empty() || !self.rows.is_empty() || self.rows_affected != 0)
        {
            return Err("a failed Read cannot carry columns, rows, or a nonzero row count");
        }
        let count = self.repeated_read.as_ref().map_or(self.rows.len(), |repeat| repeat.prior_row_count);
        if self.ok && self.mode == Mode::Read {
            if self.rows.iter().any(|row| row.len() != self.columns.len()) {
                return Err("Read row width does not match the column count");
            }
            if count != self.rows_affected {
                return Err("rows_affected does not match the Read row count");
            }
            if matches!(self.execution_limit_hit, Some(SqlExecutionLimitHit::MaxRows { limit }) if limit != count)
            {
                return Err("MaxRows requires the returned row count to equal the limit");
            }
            if matches!(self.execution_limit_hit, Some(SqlExecutionLimitHit::MaxBytes { limit_bytes, materialized_bytes }) if materialized_bytes <= limit_bytes)
            {
                return Err("MaxBytes requires the attempted byte count to exceed the limit");
            }
        }
        if self.repeated_read.is_some()
            && (!(count.min(super::MAX_REPEATED_READ_INLINE_ROWS)..=count)
                .contains(&self.rows.len())
                || self.execution_limit_hit.is_some())
        {
            return Err("repeated_read requires a complete read and a valid prior row count");
        }
        if let Some(completion) = self.read_completeness {
            if completion
                != crate::ReadonlyQueryOutcome::classify_completion(
                    count,
                    self.execution_limit_hit.as_ref(),
                )
            {
                return Err(
                    "read_completeness contradicts the read row count or execution_limit_hit",
                );
            }
        }
        Ok(())
    }

    #[track_caller]
    fn checked(self) -> Self {
        self.into_validated().expect("invalid DriverObservation construction")
    }

    fn into_validated(mut self) -> Result<Self, &'static str> {
        self.validate()?;
        self.task_committed_writes = self.task_committed_writes.filter(|writes| !writes.is_empty());
        Ok(self)
    }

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
            null_elimination: None,
            repeated_read: None,
            write_commit_receipt: None,
            task_committed_writes: None,
            session_access: None,
            probe_constraints: None,
            resolved_result: None,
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
        wire_sql: String,
    ) -> Self {
        let rows_affected = rows.len();
        let mut observation = Self::base_ok(event_id, Mode::Probe, db_version, table_versions, write_confirm);
        observation.probe_constraints = Some(Box::new(ProbeTableConstraints {
            probe_wire_sql: Some(wire_sql.into_boxed_str()),
            ..Default::default()
        }));
        observation.with_columns_and_rows(columns, rows)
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
        Self::base_ok(
            event_id,
            Mode::Read,
            db_version,
            table_versions,
            write_confirm,
        )
        .with_columns_and_rows(columns, rows)
        .with_operation(operation)
    }

    #[must_use]
    pub fn ok_write(
        event_id: impl Into<String>,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        operation: Option<ObservationOperation>,
        write_confirm: WriteConfirmState,
    ) -> Self {
        Self::base_ok(event_id, Mode::Write, db_version, table_versions, write_confirm)
            .with_operation(operation)
    }

    #[must_use]
    pub fn ok_committed_write(
        event_id: impl Into<String>,
        table_versions: BTreeMap<TableName, u64>,
        operation: Option<ObservationOperation>,
        write_confirm: WriteConfirmState,
        receipt: WriteCommitReceipt,
    ) -> Self {
        let mut obs = Self::base_ok(event_id, Mode::Write, receipt.db_version_after, table_versions, write_confirm);
        obs.rows_affected = receipt.rows_affected;
        obs.operation = operation;
        obs.with_write_commit_receipt(Some(receipt))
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
        );
        obs.ask_reply = Some(AskUserReply::WriteVetoed);
        obs.with_operation(operation)
    }

    #[must_use]
    pub fn ok_write_revised(
        event_id: impl Into<String>,
        db_version: u64,
        table_versions: BTreeMap<TableName, u64>,
        operation: Option<ObservationOperation>,
        operator_note: String,
    ) -> Self {
        Self::base_ok(
            event_id,
            Mode::Write,
            db_version,
            table_versions,
            WriteConfirmState::Ready,
        )
        .with_operation(operation)
        .with_message(Some(operator_note.clone()))
        .with_ask_reply(Some(AskUserReply::WriteRevised { operator_note }))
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
        ask_reply: AskUserReply,
        write_confirm: WriteConfirmState,
    ) -> Self {
        let mut obs = Self::base_ok(event_id, Mode::Ask, db_version, table_versions, write_confirm);
        obs.columns = columns;
        obs.rows = rows;
        obs.rows_affected = rows_affected;
        obs.message = message;
        obs.with_ask_reply(Some(ask_reply))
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
        assert!(matches!(mode, Mode::Result | Mode::Abstain));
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
        let mut obs = Self::base_ok(event_id, mode, db_version, table_versions, write_confirm);
        obs.ok = false;
        obs.error = Some(error.into());
        obs.with_operation(operation)
    }

    #[must_use]
    pub fn with_message(mut self, message: Option<String>) -> Self {
        self.message = message;
        self
    }

    #[must_use]
    pub fn with_operation(mut self, operation: Option<ObservationOperation>) -> Self {
        self.operation = operation;
        self.checked()
    }

    #[must_use]
    pub fn with_columns_and_rows(
        mut self,
        columns: Vec<String>,
        rows: Vec<Vec<serde_json::Value>>,
    ) -> Self {
        self.columns = columns;
        self.rows = rows;
        if self.mode == Mode::Read && self.repeated_read.is_none() {
            self.rows_affected = self.rows.len();
            if self.read_completeness.is_some() {
                self.read_completeness = Some(crate::ReadonlyQueryOutcome::classify_completion(
                    self.rows_affected,
                    self.execution_limit_hit.as_ref(),
                ));
            }
        }
        self.checked()
    }

    #[must_use]
    pub fn with_rows_affected(mut self, rows_affected: usize) -> Self {
        self.rows_affected = rows_affected;
        self.checked()
    }

    #[must_use]
    pub(crate) fn with_null_elimination(mut self, observation: crate::NullElimination) -> Self {
        self.null_elimination = Some(observation);
        self.checked()
    }

    #[must_use]
    pub fn with_read_outcome(mut self, hit: Option<SqlExecutionLimitHit>, repeat: Option<Box<RepeatedRead>>) -> Self {
        self.repeated_read = repeat;
        self.rows_affected = self.repeated_read.as_ref().map_or(self.rows.len(), |repeat| repeat.prior_row_count);
        self.read_completeness = Some(crate::ReadonlyQueryOutcome::classify_completion(self.rows_affected, hit.as_ref()));
        self.execution_limit_hit = hit;
        self.checked()
    }

    #[must_use]
    pub fn with_ask_reply(mut self, ask_reply: Option<AskUserReply>) -> Self {
        self.is_chat_continuation = matches!(ask_reply, Some(AskUserReply::YieldedToUser));
        self.ask_reply = ask_reply;
        self.checked()
    }

    #[must_use]
    pub fn with_table_constraints(
        mut self,
        relation_kind: crate::schema::RelationKind,
        foreign_keys: Vec<crate::schema::ForeignKeyEdge>,
        check_constraints: Vec<String>,
    ) -> Self {
        let prev_wire = self
            .probe_constraints
            .as_ref()
            .and_then(|c| c.probe_wire_sql.clone());
        self.probe_constraints = Some(Box::new(ProbeTableConstraints {
            relation_kind,
            foreign_keys,
            referenced_by: Vec::new(),
            check_constraints,
            unique_constraints: Vec::new(),
            triggers: Vec::new(),
            view_definition: None,
            probe_wire_sql: prev_wire,
        }));
        self.checked()
    }

    #[must_use]
    pub fn with_write_commit_receipt(mut self, receipt: Option<WriteCommitReceipt>) -> Self {
        self.write_commit_receipt = receipt.map(Box::new);
        self.checked()
    }

    #[must_use]
    pub fn task_committed_writes(&self) -> Option<&[CommittedWriteSummary]> {
        self.task_committed_writes.as_deref()
    }

    #[must_use]
    pub fn with_task_committed_writes(mut self, writes: Vec<CommittedWriteSummary>) -> Self {
        self.task_committed_writes = Some(writes.into_boxed_slice());
        self.checked()
    }

    #[must_use]
    pub fn with_probed_schema_metadata(mut self, schema: &crate::schema::TableSchema) -> Self {
        let prev_wire = self
            .probe_constraints
            .as_ref()
            .and_then(|c| c.probe_wire_sql.clone());
        self.probe_constraints = Some(Box::new(ProbeTableConstraints {
            relation_kind: schema.relation_kind,
            foreign_keys: schema.foreign_keys.clone(),
            referenced_by: schema.referenced_by.clone(),
            check_constraints: schema.check_constraints.clone(),
            unique_constraints: schema.unique_constraints.clone(),
            triggers: schema.triggers.clone(),
            view_definition: schema.view_definition.clone(),
            probe_wire_sql: prev_wire,
        }));
        self.checked()
    }

    #[must_use]
    pub fn probe_wire_sql(&self) -> Option<&str> {
        self.probe_constraints
            .as_ref()
            .and_then(|c| c.probe_wire_sql.as_deref())
    }

    #[must_use]
    pub fn with_resolved_result(
        mut self,
        resolved_result: Option<portia_sql_types::ResultPayload>,
    ) -> Self {
        self.resolved_result = resolved_result.map(Box::new);
        self.checked()
    }
}

impl EpisodeObservation for DriverObservation {
    fn event_id(&self) -> &str { &self.event_id }
    fn mode(&self) -> Mode { self.mode }
    fn is_ok(&self) -> bool { self.ok }
    fn error_message(&self) -> Option<&str> { self.error.as_deref() }
    fn rows_affected(&self) -> usize { self.rows_affected }
    fn write_committed(&self) -> bool { self.write_commit_receipt.is_some() }
    fn write_mutated_state(&self) -> bool {
        self.write_commit_receipt
            .as_deref()
            .is_some_and(|r| r.db_version_after > r.db_version_before)
    }
    fn has_ask_reply(&self) -> bool {
        self.ok
            && self.ask_reply.is_some()
            && !matches!(self.ask_reply, Some(AskUserReply::YieldedToUser))
    }
    fn is_chat_continuation(&self) -> bool {
        self.is_chat_continuation && self.validate().is_ok()
    }
    fn format_wire_chunk(
        &self,
    ) -> std::result::Result<ObservationWireChunk, portia_runtime::BoxedEnvError> {
        format_observation_wire_chunk(self).map_err(Into::into)
    }
    fn resolved_result_payload(&self) -> Option<portia_sql_types::ResultPayload> {
        self.resolved_result.as_deref().cloned()
    }
}
