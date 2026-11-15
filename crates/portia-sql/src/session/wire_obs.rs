//! Typed `<tool_response>` observation wire serialization (`WireToolResponsePayload`,
//! `format_observation_wire_chunk`) preserving SQL `SELECT` projection column order via
//! `serde_json::Map` (`preserve_order`).

use super::ask_protocol::{
    parse_ask_user_reply, parse_ask_user_reply_for_kind, AskPromptKind, AskUserReply,
};
use super::observation::{
    DriverObservation, ObservationOperation, ReadPurpose, SqlExecutionLimitHit,
};
use super::sql_session::LiveSqlSessionDriver;
use anyhow::Result;
use portia_core::{Mode, StewardAuthState};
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
/// Headroom reserved for outer `<tool_response>` tags, status fields, and truncation hints.
const WIRE_ENVELOPE_OVERHEAD_BYTES: usize = 512;

#[derive(Debug, Serialize)]
struct WireTruncationMeta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    rows_truncated: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    returned_rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_rows_matched: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    execution_truncated: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    execution_limit: Option<&'a SqlExecutionLimitHit>,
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
        #[serde(skip_serializing_if = "Option::is_none")]
        steward_auth: Option<&'static str>,
    },
    ProbeOk {
        #[serde(skip_serializing_if = "Option::is_none")]
        column_names: Option<&'a [String]>,
        columns: Vec<serde_json::Map<String, serde_json::Value>>,
        purpose: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        row_cells: Option<Vec<Vec<serde_json::Value>>>,
        status: &'static str,
        #[serde(flatten)]
        truncation: WireTruncationMeta<'a>,
        #[serde(skip_serializing_if = "Option::is_none")]
        steward_auth: Option<&'static str>,
    },
    ReadOk {
        #[serde(skip_serializing_if = "Option::is_none")]
        column_names: Option<&'a [String]>,
        purpose: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        row_cells: Option<Vec<Vec<serde_json::Value>>>,
        row_count: usize,
        rows: Vec<serde_json::Map<String, serde_json::Value>>,
        status: &'static str,
        steward_auth: &'static str,
        #[serde(flatten)]
        truncation: WireTruncationMeta<'a>,
    },
    WriteOk {
        operation: &'a Option<ObservationOperation>,
        rows_affected: usize,
        status: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        steward_auth: Option<&'static str>,
    },
    AskDecision {
        decision: &'static str,
        reply: String,
        status: &'static str,
        steward_auth: &'static str,
    },
    AskClarified {
        clarification: String,
        status: &'static str,
        steward_auth: &'static str,
    },
    AskCustomObject(serde_json::Map<String, serde_json::Value>),
    TerminalOk {
        status: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        steward_auth: Option<&'static str>,
    },
}

fn build_ask_wire_payload(obs: &DriverObservation) -> WireToolResponsePayload<'_> {
    let steward_auth = obs.steward_auth.as_wire_str();
    if let Some(reply) = obs
        .ask_reply
        .clone()
        .or_else(|| obs.message.as_deref().and_then(|m| parse_ask_user_reply(m).ok()))
    {
        return match reply {
            AskUserReply::Decision { decision, raw_reply } => WireToolResponsePayload::AskDecision {
                decision: decision.as_str(),
                reply: raw_reply,
                status: decision.status_str(),
                steward_auth,
            },
            AskUserReply::Clarification { clarification } => WireToolResponsePayload::AskClarified {
                clarification,
                status: "CLARIFIED",
                steward_auth,
            },
        };
    }
    let msg = obs.message.as_deref().unwrap_or("");
    let Ok(parsed_clar) = parse_ask_user_reply_for_kind(AskPromptKind::Clarification, msg) else {
        return WireToolResponsePayload::Error {
            error: Some(Cow::Owned(format!("Unrecognized [MODE: ASK] reply: {msg:?}"))),
            event_id: None,
            mode: None,
            status: "ERROR",
            steward_auth: Some(steward_auth),
        };
    };
    match parsed_clar {
        AskUserReply::Decision { decision, raw_reply } => WireToolResponsePayload::AskDecision {
            decision: decision.as_str(),
            reply: raw_reply,
            status: decision.status_str(),
            steward_auth,
        },
        AskUserReply::Clarification { clarification } => {
            if msg.trim().starts_with('{') {
                if let Ok(mut obj) =
                    serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(msg)
                {
                    let has_clar_key = ["clarification", "selected", "choices", "options"]
                        .iter()
                        .any(|k| obj.contains_key(*k));
                    if !has_clar_key {
                        if obs.steward_auth != StewardAuthState::NotRequired {
                            obj.entry("steward_auth".to_string())
                                .or_insert_with(|| serde_json::Value::String(steward_auth.into()));
                        }
                        return WireToolResponsePayload::AskCustomObject(obj);
                    }
                }
            }
            WireToolResponsePayload::AskClarified {
                clarification,
                status: "CLARIFIED",
                steward_auth,
            }
        }
    }
}

/// Format an environment or inquirer observation into `<|im_start|>user\n<tool_response>...`,
/// canonicalized once through [`ObservationWireChunk::from_tool_response_json`] while
/// preserving exact SQL `SELECT` projection column order via `serde_json::Map`.
pub fn format_observation_wire_chunk(obs: &DriverObservation) -> Result<ObservationWireChunk> {
    let mut seen_cols = BTreeSet::new();
    let has_duplicate_columns = obs.columns.iter().any(|c| !seen_cols.insert(c.as_str()));
    let total_rows = obs.rows.len();
    let (wire_row_cap, wire_byte_cap) = match obs.mode {
        Mode::Read => (
            MAX_WIRE_OBSERVATION_ROWS,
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
    let kept_rows = row_maps.len();
    let rows_exceed_wire_cap = total_rows > kept_rows;
    let rows_truncated = rows_exceed_wire_cap || obs.execution_limit_hit.is_some();
    let non_default_steward_auth =
        (obs.steward_auth != StewardAuthState::NotRequired).then(|| obs.steward_auth.as_wire_str());

    let payload = if !obs.ok {
        WireToolResponsePayload::Error {
            error: obs.error.as_deref().map(Cow::Borrowed),
            event_id: Some(&obs.event_id),
            mode: Some(obs.mode.as_str()),
            status: "ERROR",
            steward_auth: non_default_steward_auth,
        }
    } else {
        match obs.mode {
            Mode::Probe => WireToolResponsePayload::ProbeOk {
                column_names: has_duplicate_columns.then_some(obs.columns.as_slice()),
                columns: row_maps,
                purpose: "schema_probe",
                row_cells,
                status: "OK",
                truncation: WireTruncationMeta {
                    rows_truncated: rows_truncated.then_some(true),
                    returned_rows: rows_truncated.then_some(kept_rows),
                    total_rows_matched: rows_exceed_wire_cap.then_some(total_rows),
                    hint: None,
                    execution_truncated: obs.execution_limit_hit.as_ref().map(|_| true),
                    execution_limit: obs.execution_limit_hit.as_ref(),
                },
                steward_auth: non_default_steward_auth,
            },
            Mode::Read => {
                let purpose = match obs.operation {
                    Some(ObservationOperation::SqlRead(read_purpose)) => read_purpose.as_str(),
                    Some(ObservationOperation::Ast(ast_op)) => ast_op.as_str(),
                    Some(ObservationOperation::SqlWrite(write_op)) => write_op.as_str(),
                    None if obs.db_version == 0 => ReadPurpose::Candidate.as_str(),
                    None => ReadPurpose::Verification.as_str(),
                };
                let hint = if rows_exceed_wire_cap {
                    Some(format!(
                        "Showing first {kept_rows} of {total_rows} rows; add WHERE / ORDER BY / LIMIT / OFFSET or aggregate functions"
                    ))
                } else {
                    obs.execution_limit_hit
                        .as_ref()
                        .map(|hit| hit.describe(total_rows))
                };
                WireToolResponsePayload::ReadOk {
                    column_names: has_duplicate_columns.then_some(obs.columns.as_slice()),
                    purpose,
                    row_cells,
                    row_count: total_rows,
                    rows: row_maps,
                    status: "OK",
                    steward_auth: obs.steward_auth.as_wire_str(),
                    truncation: WireTruncationMeta {
                        rows_truncated: rows_truncated.then_some(true),
                        returned_rows: rows_truncated.then_some(kept_rows),
                        total_rows_matched: rows_exceed_wire_cap.then_some(total_rows),
                        hint,
                        execution_truncated: obs.execution_limit_hit.as_ref().map(|_| true),
                        execution_limit: obs.execution_limit_hit.as_ref(),
                    },
                }
            }
            Mode::Write => WireToolResponsePayload::WriteOk {
                operation: &obs.operation,
                rows_affected: obs.rows_affected,
                status: if obs.rows_affected == 0 {
                    "ZERO_ROWS_AFFECTED"
                } else {
                    "APPLIED"
                },
                steward_auth: non_default_steward_auth,
            },
            Mode::Ask => build_ask_wire_payload(obs),
            Mode::Result | Mode::Abstain => WireToolResponsePayload::TerminalOk {
                status: "OK",
                steward_auth: non_default_steward_auth,
            },
        }
    };

    let obs_json = serde_json::to_string(&payload)?;
    Ok(ObservationWireChunk::from_tool_response_json(
        obs.mode, &obs_json,
    ))
}

/// Alias for [`format_observation_wire_chunk`].
pub fn format_driver_observation_for_worker(
    obs: &DriverObservation,
) -> Result<ObservationWireChunk> {
    format_observation_wire_chunk(obs)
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
