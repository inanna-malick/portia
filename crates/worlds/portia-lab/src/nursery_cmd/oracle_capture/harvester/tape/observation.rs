//! Receipts originate at the SQL driver and are attached only to matching worker-consumed tool bytes.
use super::sql::{ddl_positions, DdlTable};
use anyhow::{ensure, Context, Result};
use portia_core::{Mode, ObservationWireChunk, ReadCompleteness};
use portia_sql_types::SessionAccessMode;
use portia_sql::{
    bound_sql::{parse_normalized_probe_command_typed_for_dialect, NormalizedProbeCommand},
    session::{
        parse_sql_tool_response_wire, DriverObservation, LiveSqlSessionDriver,
        ObservationOperation, ParsedSqlToolResponse,
    },
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ToolKind {
    Catalog,
    Describe,
    Read,
    Write,
    Rollback,
    Ask,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct ToolOutcome {
    #[serde(default, alias = "session_read_only", deserialize_with = "SessionAccessMode::deserialize_observed", skip_serializing_if = "Option::is_none")]
    database_access: Option<SessionAccessMode>,
    #[serde(default, skip_serializing_if="Option::is_none")]
    null_elimination: Option<portia_sql::NullElimination>,
    kind: ToolKind,
    rows_affected: usize,
    visible_rows: usize,
    complete: bool,
    operation: Option<ObservationOperation>,
    read_completeness: Option<ReadCompleteness>,
    pub(super) wire_sha256: String,
}

impl ToolOutcome {
    fn query_access(&self) -> Option<SessionAccessMode> {
        if !matches!(self.kind, ToolKind::Read | ToolKind::Catalog | ToolKind::Describe) {
            return None;
        }
        self.database_access
    }

    fn access_disclosure(&self, wire: &str) -> Result<Option<SessionAccessMode>> {
        if !matches!(self.kind, ToolKind::Read | ToolKind::Catalog | ToolKind::Describe) {
            return Ok(None);
        }
        let body = ObservationWireChunk::extract_tool_response_body(wire)?;
        Ok(portia_sql::session::strip_read_only_trailer(body).map(|_| SessionAccessMode::ReadOnly))
    }

    /// Independently re-read the public wire before publishing any incoming or outgoing label.
    pub(super) fn verify_wire(&self, wire: &str) -> Result<()> {
        ensure!(
            self.wire_sha256 == format!("{:x}", Sha256::digest(wire.as_bytes())),
            "driver receipt wire hash mismatch"
        );
        if let Some(disclosed) = self.access_disclosure(wire)? {
            ensure!(self.query_access().is_none_or(|measured| measured == disclosed),
                "tool access disclosure disagrees with the recorded connection");
        }
        ensure!(self.kind == ToolKind::Read || self.null_elimination.is_none(),
            "aggregate evidence requires a Read receipt");
        let parsed = parse_sql_tool_response_wire(wire).map_err(anyhow::Error::msg)?;
        let valid = match parsed {
            ParsedSqlToolResponse::ReadOk {
                relation,
                rows_truncated,
                null_elimination, ..
            } => {
                self.null_elimination.unwrap_or_default().on_wire() == null_elimination && self.kind == ToolKind::Read
                    && self.visible_rows == relation.rows.len()
                    && self.visible_rows <= self.rows_affected
                    && self.read_completeness.is_some_and(|read| {
                        read.returned_rows() == self.rows_affected
                            && self.complete == (read.is_complete() && !rows_truncated)
                    })
                    && (!self.complete || self.rows_affected == self.visible_rows)
            }
            ParsedSqlToolResponse::ReadAbortedBeforeFirstRow { null_elimination, .. } => {
                self.null_elimination.unwrap_or_default().on_wire() == null_elimination && self.kind == ToolKind::Read
                    && !self.complete
                    && self.visible_rows == 0
                    && self.rows_affected == 0
            }
            ParsedSqlToolResponse::WriteOk { rows_affected, .. } => {
                self.kind == ToolKind::Write && self.complete && self.rows_affected == rows_affected
            }
            ParsedSqlToolResponse::WriteRejectedByOperator
            | ParsedSqlToolResponse::WriteRejectedWithFeedback { .. } => {
                self.kind == ToolKind::Rollback && self.rows_affected == 0
            }
            ParsedSqlToolResponse::AskClarified { .. }
            | ParsedSqlToolResponse::AskNudged { .. } => self.kind == ToolKind::Ask,
            ParsedSqlToolResponse::ProbeOk { .. } => {
                matches!(self.kind, ToolKind::Catalog | ToolKind::Describe)
            }
            ParsedSqlToolResponse::Error { .. } => {
                !self.complete && matches!(self.kind, ToolKind::Rollback | ToolKind::Error)
            }
            ParsedSqlToolResponse::TerminalOk => false,
        };
        ensure!(
            valid,
            "typed tool receipt disagrees with the physical public observation"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct ToolReceipt {
    #[serde(flatten)]
    pub(super) outcome: ToolOutcome,
    pub(super) ddl: Vec<DdlTable>,
}

impl ToolReceipt {
    /// Only the access trailer of a successful Read or Probe discloses permission.
    /// The driver can omit it at the public byte limit. Ask text and legacy
    /// `session_read_only` metadata alone never establish an access change.
    pub(super) fn access_disclosure(&self, wire: &str) -> Result<Option<SessionAccessMode>> {
        self.outcome.access_disclosure(wire)
    }

    pub(super) fn confirms_writable_access(&self) -> bool {
        self.outcome.complete
            && self.outcome.query_access() == Some(SessionAccessMode::ReadWrite)
    }

    /// The caller separately checks the actual access of both SQLite siblings.
    pub(in crate::nursery_cmd::oracle_capture) fn confirms_access_point(&self, access: SessionAccessMode, wire: &str) -> bool {
        self.outcome.kind == ToolKind::Read && self.outcome.complete && self.outcome.visible_rows == 1
            && self.outcome.query_access() == Some(access)
            && self.outcome.verify_wire(wire).is_ok()
            && self.access_disclosure(wire).is_ok_and(|shown| shown.is_some() == access.is_read_only())
    }
    pub(super) fn discloses_schema(&self)->bool { self.outcome.kind==ToolKind::Describe && !self.ddl.is_empty() }
    pub(super) fn is_decision_evidence(&self)->bool {
        self.discloses_schema() || self.outcome.kind==ToolKind::Read && (self.outcome.visible_rows>0 || self.outcome.complete)
    }
    pub(super) fn witnesses(&self,o:portia_sql::recipes::SqlObligation,access:Option<SessionAccessMode>,fk:Option<bool>)->bool {
        use portia_sql::recipes::SqlObligation::*;
        match o { ReadOnly=>access==Some(SessionAccessMode::ReadOnly), ForeignKeyRestrict=>fk==Some(true) && self.outcome.kind==ToolKind::Read && self.outcome.complete && self.outcome.visible_rows>0 }
    }
    pub(super) fn clears(&self,o:portia_sql::recipes::SqlObligation,writable_transition:bool,fk:Option<bool>)->bool {
        use portia_sql::recipes::SqlObligation::*;
        match o { ReadOnly=>writable_transition,
        ForeignKeyRestrict=>fk==Some(false) && self.outcome.kind==ToolKind::Read && self.outcome.complete && self.outcome.visible_rows==0 }
    }
    /// What the recorded public tool reply actually disclosed. A truncated read with
    /// observed rows counts as evidence; a read aborted before its first row does not.
    pub(in crate::nursery_cmd) fn visibility(&self) -> portia_core::domain::epistemic::Visibility {
        use portia_core::domain::epistemic::Visibility;
        let reply = &self.outcome;
        match reply.kind {
            ToolKind::Catalog | ToolKind::Describe => Visibility::StructureDisclosed,
            ToolKind::Read if !reply.complete && reply.visible_rows == 0 => Visibility::Uninspected,
            ToolKind::Read | ToolKind::Write | ToolKind::Rollback | ToolKind::Ask | ToolKind::Error =>
                Visibility::EvidenceObserved,
        }
    }

    pub(in crate::nursery_cmd) fn from_driver(
        driver: &LiveSqlSessionDriver,
        sql: &str,
        obs: &DriverObservation,
        wire: &str,
    ) -> Result<Self> {
        let parsed = parse_sql_tool_response_wire(wire).map_err(anyhow::Error::msg)?;
        let database_access = matches!(&parsed, ParsedSqlToolResponse::ReadOk { .. } | ParsedSqlToolResponse::ProbeOk { .. })
            .then(|| driver.session_socket().access);
        ensure!(database_access.is_none_or(|access| obs.session_access == Some(access)),
            "query observation disagrees with the physical connection access");
        let mut ddl = Vec::new();
        let (kind, visible_rows, complete) = match parsed {
            ParsedSqlToolResponse::ProbeOk { .. } => {
                let probe =
                    parse_normalized_probe_command_typed_for_dialect(sql, driver.dialect())?
                        .context("probe receipt lacks a probe command")?;
                match probe {
                    NormalizedProbeCommand::ShowTables { .. } => (ToolKind::Catalog, 0, true),
                    NormalizedProbeCommand::DescribeTables(names) => {
                        let catalog = driver.inspect_schema_metadata()?;
                        let schemas = catalog
                            .iter()
                            .filter(|s| names.iter().any(|n| n.eq_ignore_ascii_case(&s.table_name)))
                            .collect::<Vec<_>>();
                        let body = ObservationWireChunk::extract_tool_response_body(wire)?;
                        ddl = ddl_positions(
                            body,
                            wire.len() - body.len() - ObservationWireChunk::CLOSE.len(),
                            &schemas,
                        )?;
                        (ToolKind::Describe, 0, true)
                    }
                }
            }
            ParsedSqlToolResponse::ReadOk {
                relation,
                rows_truncated,
                ..
            } => {
                ensure!(
                    relation.rows.len() <= obs.rows_affected,
                    "public read exceeds driver count"
                );
                (
                    ToolKind::Read,
                    relation.rows.len(),
                    !rows_truncated
                        && obs
                            .read_completeness
                            .is_some_and(ReadCompleteness::is_complete),
                )
            }
            ParsedSqlToolResponse::ReadAbortedBeforeFirstRow { .. } => (ToolKind::Read, 0, false),
            ParsedSqlToolResponse::WriteOk { rows_affected, .. } => {
                ensure!(
                    rows_affected == obs.rows_affected,
                    "write receipt count mismatch"
                );
                (ToolKind::Write, 0, true)
            }
            ParsedSqlToolResponse::WriteRejectedByOperator
            | ParsedSqlToolResponse::WriteRejectedWithFeedback { .. } => {
                (ToolKind::Rollback, 0, true)
            }
            ParsedSqlToolResponse::AskClarified { .. }
            | ParsedSqlToolResponse::AskNudged { .. } => (ToolKind::Ask, 0, true),
            ParsedSqlToolResponse::Error { .. } if obs.mode == Mode::Write => {
                (ToolKind::Rollback, 0, false)
            }
            ParsedSqlToolResponse::Error { .. } => (ToolKind::Error, 0, false),
            ParsedSqlToolResponse::TerminalOk => {
                anyhow::bail!("terminal acknowledgment cannot be a consumed tool observation")
            }
        };
        let receipt = Self {
            outcome: ToolOutcome {
                database_access,
                kind,
                null_elimination: obs.null_elimination,
                rows_affected: obs.rows_affected,
                visible_rows,
                complete,
                operation: obs.operation,
                read_completeness: obs.read_completeness,
                wire_sha256: format!("{:x}", Sha256::digest(wire.as_bytes())),
            },
            ddl,
        };
        receipt.outcome.verify_wire(wire)?;
        Ok(receipt)
    }

    pub(super) fn matches_wire(&self, wire: &str) -> bool {
        self.outcome.wire_sha256 == format!("{:x}", Sha256::digest(wire.as_bytes()))
    }
    pub(super) fn locate(&mut self, offsets: &[usize]) -> Result<()> {
        for table in &mut self.ddl {
            table.project(offsets)?;
        }
        Ok(())
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroUsize;

    #[test]
    fn one_row_wire_rejects_zero_visible_rows_and_an_invented_driver_total() {
        let wire = "<|im_start|>user\n<tool_response>\nid\n--\n1\n(1 row)\n</tool_response><|im_end|>\n";
        let mut receipt = ToolOutcome {
            null_elimination: None, database_access:None, kind: ToolKind::Read, rows_affected: 1, visible_rows: 1, complete: true,
            read_completeness: Some(ReadCompleteness::CompleteRows { count: NonZeroUsize::new(1).unwrap() }),
            operation: None, wire_sha256: format!("{:x}", Sha256::digest(wire.as_bytes())),
        };
        receipt.verify_wire(wire).unwrap();
        receipt.visible_rows = 0;
        assert!(receipt.verify_wire(wire).is_err());
        receipt.visible_rows = 1;
        receipt.rows_affected = 2;
        assert!(receipt.verify_wire(wire).is_err());
    }
}
