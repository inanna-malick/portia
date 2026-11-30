//! Receipts originate at the SQL driver and are attached only to matching worker-consumed tool bytes.
use super::sql::{ddl_positions, DdlTable};
use anyhow::{ensure, Context, Result};
use portia_core::{Mode, ObservationWireChunk, ReadCompleteness};
use portia_sql::{
    bound_sql::{parse_normalized_probe_command_typed_for_dialect, NormalizedProbeCommand},
    session::{
        parse_sql_tool_response_wire, DriverObservation, LiveSqlSessionDriver,
        ParsedSqlToolResponse,
    },
};
use serde::Serialize;
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(in crate::nursery_cmd) struct ToolOutcome {
    kind: ToolKind,
    rows_affected: usize,
    visible_rows: usize,
    complete: bool,
    operation: Option<&'static str>,
    read_completeness: Option<ReadCompleteness>,
    pub(super) wire_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(in crate::nursery_cmd) struct ToolReceipt {
    #[serde(flatten)]
    pub(super) outcome: ToolOutcome,
    ddl: Vec<DdlTable>,
}

impl ToolReceipt {
    pub(in crate::nursery_cmd) fn from_driver(
        driver: &LiveSqlSessionDriver,
        sql: &str,
        obs: &DriverObservation,
        wire: &str,
    ) -> Result<Self> {
        let parsed = parse_sql_tool_response_wire(wire).map_err(anyhow::Error::msg)?;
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
        Ok(Self {
            outcome: ToolOutcome {
                kind,
                rows_affected: obs.rows_affected,
                visible_rows,
                complete,
                operation: obs.operation.map(|op| op.as_str()),
                read_completeness: obs.read_completeness,
                wire_sha256: format!("{:x}", Sha256::digest(wire.as_bytes())),
            },
            ddl,
        })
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
