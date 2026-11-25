//! Typed `<tool_response>` observation wire serialization (`WireToolResponsePayload`,
//! `format_observation_wire_chunk`) preserving SQL `SELECT` projection column order via
//! `serde_json::Map` (`preserve_order`).

use crate::session::ask_protocol::AskUserReply;
use super::envelope::{
    DriverObservation, ObservationOperation, ReadPurpose, SqlExecutionLimitHit,
};
use crate::session::sql_session::LiveSqlSessionDriver;
use anyhow::Result;
use portia_core::Mode;
pub use portia_runtime::{
    allocate_unique_json_column_keys, truncate_wire_cell_value, ObservationWireChunk,
    MAX_WIRE_CELL_CHARS, MAX_WIRE_OBSERVATION_ROWS, MAX_WIRE_PROBE_ROWS,
};
use serde::Serialize;
use std::borrow::Cow;
use std::collections::BTreeSet;

/// Maximum `<tool_response>` wire budget (`16 KiB`) for `Mode::Read` observations.
pub const MAX_WIRE_OBSERVATION_BYTES: usize = 16 * 1024;
/// Maximum `<tool_response>` wire budget (`32 KiB`) for `Mode::Probe` metadata observations.
pub const MAX_WIRE_PROBE_BYTES: usize = 32 * 1024;
/// Maximum inline rows preserved on a repeated unchanged `Mode::Read` (`<= 16` rows are never wiped).
pub const MAX_REPEATED_READ_INLINE_ROWS: usize = 16;
/// Headroom reserved for outer `<tool_response>` tags, status fields, and truncation metadata.
const WIRE_ENVELOPE_OVERHEAD_BYTES: usize = 512;

/// Canonical snake_case `<tool_response>` `"completeness"` wire token for [`portia_core::ReadCompleteness`].
#[must_use]
pub const fn completeness_wire_tag(completeness: portia_core::ReadCompleteness) -> &'static str {
    match completeness {
        portia_core::ReadCompleteness::CompleteEmpty => "complete_empty",
        portia_core::ReadCompleteness::CompleteRows { .. } => "complete_rows",
        portia_core::ReadCompleteness::TruncatedAfterRows { .. } => "truncated_after_rows",
        portia_core::ReadCompleteness::AbortedBeforeFirstRow { .. } => "aborted_before_first_row",
    }
}

#[derive(Debug, Serialize)]
struct WireTruncationMeta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    completeness: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rows_truncated: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    returned_rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_rows_matched: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    execution_truncated: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    execution_limit: Option<&'a SqlExecutionLimitHit>,
}

fn slice_is_empty<T>(s: &[T]) -> bool {
    s.is_empty()
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum WireToolResponsePayload<'a> {
    Error {
        error: Option<Cow<'a, str>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        event_id: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        mode: Option<&'static str>,
        status: &'static str,
    },
    ProbeOk {
        #[serde(skip_serializing_if = "Option::is_none")]
        relation_kind: Option<portia_core::RelationKind>,
        #[serde(skip_serializing_if = "Option::is_none")]
        column_names: Option<&'a [String]>,
        columns: Vec<serde_json::Map<String, serde_json::Value>>,
        #[serde(skip_serializing_if = "slice_is_empty")]
        foreign_keys: &'a [portia_core::domain::ForeignKeyEdge],
        #[serde(skip_serializing_if = "slice_is_empty")]
        referenced_by: &'a [portia_core::domain::ForeignKeyEdge],
        #[serde(skip_serializing_if = "slice_is_empty")]
        check_constraints: &'a [String],
        #[serde(skip_serializing_if = "slice_is_empty")]
        unique_constraints: &'a [Vec<String>],
        #[serde(skip_serializing_if = "slice_is_empty")]
        triggers: &'a [String],
        #[serde(skip_serializing_if = "Option::is_none")]
        view_definition: Option<&'a str>,
        purpose: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        row_cells: Option<Vec<Vec<serde_json::Value>>>,
        status: &'static str,
        #[serde(flatten)]
        truncation: WireTruncationMeta<'a>,
    },
    ReadOk {
        #[serde(skip_serializing_if = "Option::is_none")]
        column_names: Option<&'a [String]>,
        purpose: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        row_cells: Option<Vec<Vec<serde_json::Value>>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        already_observed_unchanged: Option<bool>,
        #[serde(flatten, skip_serializing_if = "Option::is_none")]
        repeat: Option<&'a super::RepeatedRead>,
        row_count: usize,
        rows: Vec<serde_json::Map<String, serde_json::Value>>,
        status: &'static str,
        #[serde(flatten)]
        truncation: WireTruncationMeta<'a>,
    },
    WriteOk {
        #[serde(skip_serializing_if = "Option::is_none")]
        operation: &'a Option<ObservationOperation>,
        rows_affected: usize,
        status: &'static str,
    },
    WriteRejectedByOperator {
        status: &'static str,
        rows_affected: usize,
    },
    WriteRejectedWithFeedback {
        status: &'static str,
        rows_affected: usize,
        operator_note: &'a str,
    },
    AskClarified {
        clarification: String,
        status: &'static str,
    },
    TerminalOk {
        status: &'static str,
    },
}

fn build_ask_wire_payload(obs: &DriverObservation) -> WireToolResponsePayload<'_> {
    match &obs.ask_reply {
        Some(AskUserReply::Clarification { clarification }) => {
            WireToolResponsePayload::AskClarified {
                clarification: clarification.clone(),
                status: "CLARIFIED",
            }
        }
        Some(AskUserReply::PrematureNudge { message }) => WireToolResponsePayload::AskClarified {
            clarification: message.clone(),
            status: "NUDGED",
        },
        Some(AskUserReply::YieldedToUser) => WireToolResponsePayload::TerminalOk { status: "OK" },
        Some(AskUserReply::WriteVetoed) => WireToolResponsePayload::WriteRejectedByOperator {
            status: "REJECTED_BY_OPERATOR",
            rows_affected: 0,
        },
        Some(AskUserReply::WriteRevised { operator_note }) => {
            WireToolResponsePayload::WriteRejectedWithFeedback {
                status: "REJECTED_WITH_FEEDBACK",
                rows_affected: 0,
                operator_note,
            }
        }
        None if obs.is_chat_continuation => WireToolResponsePayload::TerminalOk { status: "OK" },
        None => WireToolResponsePayload::Error {
            error: Some(Cow::Borrowed(
                "Missing structured AskUserReply on [MODE: ASK] observation",
            )),
            event_id: Some(&obs.event_id),
            mode: Some(obs.mode.as_str()),
            status: "ERROR",
        },
    }
}

struct WireRows {
    maps: Vec<serde_json::Map<String, serde_json::Value>>,
    duplicate_cells: Option<Vec<Vec<serde_json::Value>>>,
}

fn project_wire_rows(obs: &DriverObservation) -> WireRows {
    let mut seen_cols = BTreeSet::new();
    let has_duplicate_columns = obs.columns.iter().any(|c| !seen_cols.insert(c.as_str()));
    let total_rows = obs.rows.len();
    let (wire_row_cap, wire_byte_cap) = match obs.mode {
        Mode::Read => (
            if obs.repeated_read.is_some() {
                MAX_REPEATED_READ_INLINE_ROWS.min(MAX_WIRE_OBSERVATION_ROWS)
            } else {
                MAX_WIRE_OBSERVATION_ROWS
            },
            Some(MAX_WIRE_OBSERVATION_BYTES.saturating_sub(WIRE_ENVELOPE_OVERHEAD_BYTES)),
        ),
        Mode::Probe => (
            MAX_WIRE_PROBE_ROWS,
            Some(MAX_WIRE_PROBE_BYTES.saturating_sub(WIRE_ENVELOPE_OVERHEAD_BYTES)),
        ),
        Mode::Write | Mode::Ask | Mode::Result | Mode::Abstain => (total_rows, None),
    };
    let candidate_rows = &obs.rows[..total_rows.min(wire_row_cap)];
    let unique_keys = allocate_unique_json_column_keys(&obs.columns);
    let mut row_maps = Vec::with_capacity(candidate_rows.len());
    let mut row_cells = has_duplicate_columns.then(|| Vec::with_capacity(candidate_rows.len()));
    let mut used_bytes = if has_duplicate_columns {
        serde_json::to_string(&obs.columns).map_or(0, |s| s.len() + 20)
    } else {
        2
    };
    for r in candidate_rows {
        let mut map = serde_json::Map::with_capacity(unique_keys.len());
        let mut cells = row_cells.as_ref().map(|_| Vec::with_capacity(r.len()));
        for (key, val) in unique_keys.iter().zip(r.iter()) {
            let cell = truncate_wire_cell_value(val);
            if let Some(c) = cells.as_mut() {
                c.push(cell.clone());
            }
            map.insert(key.clone(), cell);
        }
        if let Some(budget) = wire_byte_cap {
            let row_bytes = serde_json::to_string(&map).map_or(0, |s| s.len() + 1)
                + cells
                    .as_ref()
                    .and_then(|c| serde_json::to_string(c).ok())
                    .map_or(0, |s| s.len() + 1);
            if !row_maps.is_empty() && used_bytes + row_bytes > budget {
                break;
            }
            used_bytes += row_bytes;
        }
        row_maps.push(map);
        if let (Some(all_cells), Some(c)) = (row_cells.as_mut(), cells) {
            all_cells.push(c);
        }
    }
    WireRows { maps: row_maps, duplicate_cells: row_cells }
}

/// The observable read projection, in SQL column order, with the serializer's row, cell and byte caps.
pub fn wire_visible_read_rows(obs: &DriverObservation) -> Vec<Vec<serde_json::Value>> {
    if !obs.ok || obs.mode != Mode::Read {
        return Vec::new();
    }
    let rows = project_wire_rows(obs);
    rows.duplicate_cells.unwrap_or_else(|| rows.maps.into_iter()
        .map(|row| row.into_iter().map(|(_, v)| v).collect()).collect())
}

/// Format an environment or inquirer observation into `<|im_start|>user\n<tool_response>...`,
/// canonicalized once through [`ObservationWireChunk::from_tool_response_json`] while
/// preserving exact SQL `SELECT` projection column order via `serde_json::Map`.
pub fn format_observation_wire_chunk(obs: &DriverObservation) -> Result<ObservationWireChunk> {
    let total_rows = obs
        .repeated_read
        .as_ref()
        .map_or(obs.rows.len(), |r| r.prior_row_count);
    let WireRows { maps: row_maps, duplicate_cells: row_cells } = project_wire_rows(obs);
    let has_duplicate_columns = row_cells.is_some();
    let kept_rows = row_maps.len();
    let rows_exceed_wire_cap = total_rows > kept_rows;
    let rows_truncated = rows_exceed_wire_cap || obs.execution_limit_hit.is_some();

    let payload = if !obs.ok {
        WireToolResponsePayload::Error {
            error: obs.error.as_deref().map(Cow::Borrowed),
            event_id: Some(&obs.event_id),
            mode: Some(obs.mode.as_str()),
            status: "ERROR",
        }
    } else {
        match obs.mode {
            Mode::Probe => {
                let (
                    foreign_keys,
                    referenced_by,
                    check_constraints,
                    unique_constraints,
                    triggers,
                    view_definition,
                ) = match obs.probe_constraints.as_deref() {
                    Some(pc) => (
                        pc.foreign_keys.as_slice(),
                        pc.referenced_by.as_slice(),
                        pc.check_constraints.as_slice(),
                        pc.unique_constraints.as_slice(),
                        pc.triggers.as_slice(),
                        pc.view_definition.as_deref(),
                    ),
                    None => (&[][..], &[][..], &[][..], &[][..], &[][..], None),
                };
                WireToolResponsePayload::ProbeOk {
                    relation_kind: obs.probe_constraints.as_ref().map(|s| s.relation_kind),
                    column_names: has_duplicate_columns.then_some(obs.columns.as_slice()),
                    columns: row_maps,
                    foreign_keys,
                    referenced_by,
                    check_constraints,
                    unique_constraints,
                    triggers,
                    view_definition,
                    purpose: "schema_probe",
                    row_cells,
                    status: "OK",
                    truncation: WireTruncationMeta {
                        completeness: None,
                        rows_truncated: rows_truncated.then_some(true),
                        returned_rows: rows_truncated.then_some(kept_rows),
                        total_rows_matched: rows_exceed_wire_cap.then_some(total_rows),
                        execution_truncated: obs.execution_limit_hit.as_ref().map(|_| true),
                        execution_limit: obs.execution_limit_hit.as_ref(),
                    },
                }
            }
            Mode::Read => {
                let purpose = match obs.operation {
                    Some(ObservationOperation::SqlRead(read_purpose)) => read_purpose.as_str(),
                    Some(ObservationOperation::SqlWrite(write_op)) => write_op.as_str(),
                    None if obs.db_version == 0 => ReadPurpose::Candidate.as_str(),
                    None => ReadPurpose::Verification.as_str(),
                };
                let completeness = match obs.read_completeness {
                    Some(rc) if !rc.is_complete() => Some(completeness_wire_tag(rc)),
                    Some(_) | None if obs.execution_limit_hit.is_some() => Some(
                        if kept_rows == 0 && total_rows == 0 {
                            "aborted_before_first_row"
                        } else {
                            "truncated_after_rows"
                        },
                    ),
                    Some(_) | None if rows_exceed_wire_cap => Some(if kept_rows == 0 {
                        "aborted_before_first_row"
                    } else {
                        "truncated_after_rows"
                    }),
                    Some(_) | None => None,
                };
                WireToolResponsePayload::ReadOk {
                    column_names: has_duplicate_columns.then_some(obs.columns.as_slice()),
                    purpose,
                    row_cells,
                    already_observed_unchanged: obs.repeated_read.as_ref().map(|_| true),
                    repeat: obs.repeated_read.as_deref(),
                    row_count: total_rows,
                    rows: row_maps,
                    status: "OK",
                    truncation: WireTruncationMeta {
                        completeness,
                        rows_truncated: rows_truncated.then_some(true),
                        returned_rows: rows_truncated.then_some(kept_rows),
                        total_rows_matched: rows_exceed_wire_cap.then_some(total_rows),
                        execution_truncated: obs.execution_limit_hit.as_ref().map(|_| true),
                        execution_limit: obs.execution_limit_hit.as_ref(),
                    },
                }
            }
            Mode::Write => match &obs.ask_reply {
                Some(AskUserReply::WriteVetoed) => {
                    WireToolResponsePayload::WriteRejectedByOperator {
                        status: "REJECTED_BY_OPERATOR",
                        rows_affected: 0,
                    }
                }
                Some(AskUserReply::WriteRevised { operator_note }) => {
                    WireToolResponsePayload::WriteRejectedWithFeedback {
                        status: "REJECTED_WITH_FEEDBACK",
                        rows_affected: 0,
                        operator_note,
                    }
                }
                None
                | Some(
                    AskUserReply::PrematureNudge { .. }
                    | AskUserReply::Clarification { .. }
                    | AskUserReply::YieldedToUser,
                ) => {
                    WireToolResponsePayload::WriteOk {
                        operation: &obs.operation,
                        rows_affected: obs.rows_affected,
                        status: if obs.rows_affected == 0 {
                            "ZERO_ROWS_AFFECTED"
                        } else {
                            "APPLIED"
                        },
                    }
                }
            },
            Mode::Ask => build_ask_wire_payload(obs),
            Mode::Result | Mode::Abstain => WireToolResponsePayload::TerminalOk { status: "OK" },
        }
    };

    let obs_json = serde_json::to_string(&payload)?;
    Ok(ObservationWireChunk::from_tool_response_json(
        obs.mode, &obs_json,
    ))
}

/// Format a compact, rule-free SQL schema signature of all tables and columns using the active
/// session driver's [`crate::SqlDialectKind`] identifier quoting.
pub fn format_live_schema_summary(driver: &LiveSqlSessionDriver) -> Result<String> {
    let dialect = driver.dialect();
    let tables = driver.inspect_schema_metadata()?;
    if tables.is_empty() {
        return Ok("[Tables: (none)]".to_string());
    }
    Ok(tables
        .into_iter()
        .map(|tbl| {
            let cols: Vec<String> = tbl
                .columns
                .iter()
                .map(|c| dialect.quote_ident(&c.name))
                .collect();
            format!(
                "[Table {} ({})]",
                dialect.quote_ident(&tbl.table_name),
                cols.join(", ")
            )
        })
        .collect::<Vec<_>>()
        .join("\n"))
}
