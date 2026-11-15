//! Typed `<tool_response>` observation wire serialization (`WireToolResponsePayload`,
//! `format_observation_wire_chunk`) preserving SQL `SELECT` projection column order via
//! `serde_json::Map` (`preserve_order`).

use crate::driver::{
    parse_ask_user_reply, parse_ask_user_reply_for_kind, AskPromptKind, AskUserReply,
    DriverObservation, LiveSqlSessionDriver, ObservationOperation, ReadPurpose,
    SqlExecutionLimitHit,
};
use anyhow::Result;
use portia_core::{Mode, StewardAuthState};
use serde::Serialize;
use std::borrow::Cow;
use std::collections::BTreeSet;

/// Maximum number of `Mode::Read` rows serialized into a single `<tool_response>` wire chunk.
pub const MAX_WIRE_OBSERVATION_ROWS: usize = 50;
/// Maximum number of `Mode::Probe` metadata rows serialized into a single `<tool_response>` wire chunk.
pub const MAX_WIRE_PROBE_ROWS: usize = 500;
/// Maximum Unicode scalar values (`char`s) emitted for any single string cell in `<tool_response>`.
pub const MAX_WIRE_CELL_CHARS: usize = 512;

/// Truncate oversized string cells cleanly on an exact UTF-8 `char` boundary.
#[must_use]
pub fn truncate_wire_cell_value(val: &serde_json::Value) -> serde_json::Value {
    let serde_json::Value::String(s) = val else {
        return val.clone();
    };
    if s.len() <= MAX_WIRE_CELL_CHARS {
        return val.clone();
    }
    let mut chars = s.char_indices();
    let Some((byte_cut, _)) = chars.nth(MAX_WIRE_CELL_CHARS) else {
        return val.clone();
    };
    let total_chars = MAX_WIRE_CELL_CHARS + 1 + chars.count();
    serde_json::Value::String(format!("{}… [truncated, total {total_chars} chars]", &s[..byte_cut]))
}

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
    if let Some(reply) = obs.ask_reply.clone().or_else(|| obs.message.as_deref().and_then(|m| parse_ask_user_reply(m).ok())) {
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
                if let Ok(mut obj) = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(msg) {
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

/// Canonicalized `<tool_response>` observation wire chunk wrapping [`LotlNormalizedWireChunk`].
///
/// Constructed exclusively via [`LotlNormalizedWireChunk::normalize`] inside
/// [`format_observation_wire_chunk`] so PyTorch KV prefill, `TwoPaneTuiState` context spans,
/// JSONL trace logs, and MCP `dump_context_window` forensics all share one projection-ordered
/// normalized string (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct ObservationWireChunk(portia_core::LotlNormalizedWireChunk);

impl ObservationWireChunk {
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    #[must_use]
    pub fn as_lotl(&self) -> &portia_core::LotlNormalizedWireChunk {
        &self.0
    }

    #[must_use]
    pub fn into_lotl(self) -> portia_core::LotlNormalizedWireChunk {
        self.0
    }

    #[must_use]
    pub fn into_string(self) -> String {
        self.0.into_inner()
    }
}

impl std::ops::Deref for ObservationWireChunk {
    type Target = str;

    fn deref(&self) -> &str {
        self.0.as_str()
    }
}

impl AsRef<str> for ObservationWireChunk {
    fn as_ref(&self) -> &str {
        self.0.as_str()
    }
}

impl std::fmt::Display for ObservationWireChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0.as_str())
    }
}

impl From<ObservationWireChunk> for portia_core::LotlNormalizedWireChunk {
    fn from(chunk: ObservationWireChunk) -> Self {
        chunk.0
    }
}

impl From<ObservationWireChunk> for String {
    fn from(chunk: ObservationWireChunk) -> Self {
        chunk.0.into_inner()
    }
}

/// Format an environment or inquirer observation into `<|im_start|>user\n<tool_response>...`,
/// canonicalized once through [`portia_core::LotlNormalizedWireChunk::normalize`] while
/// preserving exact SQL `SELECT` projection column order via `serde_json::Map`.
pub fn format_observation_wire_chunk(obs: &DriverObservation) -> Result<ObservationWireChunk> {
    let mut seen_cols = BTreeSet::new();
    let has_duplicate_columns = obs.columns.iter().any(|c| !seen_cols.insert(c.as_str()));
    let total_rows = obs.rows.len();
    let wire_row_cap = match obs.mode {
        Mode::Read => MAX_WIRE_OBSERVATION_ROWS,
        Mode::Probe => MAX_WIRE_PROBE_ROWS,
        Mode::Write | Mode::Ask | Mode::Result | Mode::Abstain => total_rows,
    };
    let wire_rows = &obs.rows[..total_rows.min(wire_row_cap)];
    let rows_exceed_wire_cap = total_rows > wire_rows.len();
    let rows_truncated = rows_exceed_wire_cap || obs.execution_limit_hit.is_some();

    let unique_keys = crate::tui::export_data::allocate_unique_json_column_keys(&obs.columns);
    let build_row_maps = || -> Vec<serde_json::Map<String, serde_json::Value>> {
        wire_rows
            .iter()
            .map(|r| {
                let mut map = serde_json::Map::with_capacity(unique_keys.len());
                for (key, val) in unique_keys.iter().zip(r.iter()) {
                    map.insert(key.clone(), truncate_wire_cell_value(val));
                }
                map
            })
            .collect()
    };
    let build_row_cells = || -> Vec<Vec<serde_json::Value>> {
        wire_rows.iter().map(|r| r.iter().map(truncate_wire_cell_value).collect()).collect()
    };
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
                columns: build_row_maps(),
                purpose: "schema_probe",
                row_cells: has_duplicate_columns.then(build_row_cells),
                status: "OK",
                truncation: WireTruncationMeta {
                    rows_truncated: rows_truncated.then_some(true),
                    returned_rows: rows_truncated.then_some(wire_rows.len()),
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
                        "Showing first {} of {} rows; add WHERE / ORDER BY / LIMIT / OFFSET or aggregate functions",
                        wire_rows.len(),
                        total_rows
                    ))
                } else {
                    obs.execution_limit_hit.as_ref().map(|hit| hit.describe(total_rows))
                };
                WireToolResponsePayload::ReadOk {
                    column_names: has_duplicate_columns.then_some(obs.columns.as_slice()),
                    purpose,
                    row_cells: has_duplicate_columns.then(build_row_cells),
                    row_count: total_rows,
                    rows: build_row_maps(),
                    status: "OK",
                    steward_auth: obs.steward_auth.as_wire_str(),
                    truncation: WireTruncationMeta {
                        rows_truncated: rows_truncated.then_some(true),
                        returned_rows: rows_truncated.then_some(wire_rows.len()),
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
                status: if obs.rows_affected == 0 { "ZERO_ROWS_AFFECTED" } else { "APPLIED" },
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
    let raw = format!("<|im_start|>user\n<tool_response>\n{obs_json}\n</tool_response><|im_end|>\n");
    Ok(ObservationWireChunk(
        portia_core::LotlNormalizedWireChunk::normalize(&raw, Some(obs.mode)),
    ))
}

/// Alias for [`format_observation_wire_chunk`].
pub fn format_driver_observation_for_worker(
    obs: &DriverObservation,
) -> Result<ObservationWireChunk> {
    format_observation_wire_chunk(obs)
}

/// Format a compact, rule-free SQL schema signature of all tables and columns using the active
/// session driver's [`SqlDialectKind`] identifier quoting.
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
            format!("[Table {} ({})]", dialect.quote_ident(&tbl.table_name), cols.join(", "))
        })
        .collect::<Vec<_>>()
        .join("\n"))
}
