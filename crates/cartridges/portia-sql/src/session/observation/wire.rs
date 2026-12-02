//! Plain-text `<tool_response>` observation wire serialization (`S2_ddl_sketch`,
//! `R2_psql_regress_out`, crisp SQL status/error lines, `format_observation_wire_chunk`).

use super::envelope::{DriverObservation, ObservationOperation};
use super::psql_wire::{format_psql_read_body, format_psql_row_line, psql_header, psql_footer};
use super::sketch_ddl::format_ddl_ident;
use crate::session::ask_protocol::AskUserReply;
use crate::session::sql_session::LiveSqlSessionDriver;
use anyhow::Result;
use portia_core::Mode;
pub use portia_runtime::{
    allocate_unique_json_column_keys, truncate_wire_cell_value, ObservationWireChunk,
    MAX_WIRE_CELL_CHARS, MAX_WIRE_OBSERVATION_ROWS, MAX_WIRE_PROBE_ROWS,
};

/// Maximum `<tool_response>` wire budget (`16 KiB`) for `Mode::Read` observations.
pub const MAX_WIRE_OBSERVATION_BYTES: usize = 16 * 1024;
/// Maximum `<tool_response>` wire budget (`32 KiB`) for `Mode::Probe` metadata observations.
pub const MAX_WIRE_PROBE_BYTES: usize = 32 * 1024;
/// Maximum inline rows preserved on a repeated unchanged `Mode::Read` (`<= 16` rows are never wiped).
pub const MAX_REPEATED_READ_INLINE_ROWS: usize = 16;
pub(super) const READ_ONLY_TRAILER: &str = "-- session_access: READ_ONLY (writes disabled)";

pub(super) fn probe_ends_with_reserved_line(body: &str) -> bool {
    body.rsplit('\n').next().is_some_and(|last| matches!(
        last.trim_end_matches('\\'), READ_ONLY_TRAILER | crate::NullElimination::WARNING
    ))
}

pub(super) fn append_if_fits(body: &mut String, line: &str, budget: usize) {
    if framed_size(body) + 1 + portia_core::sanitize_tool_response_text_for_wire(line).len() <= budget {
        body.push('\n');
        body.push_str(line);
    }
}

fn transaction_trailer(receipts: &[super::CommittedWriteSummary]) -> String {
    const MAX_CHARS: usize = 240;
    let mut line = String::from("-- session_tx: committed ");
    for (index, receipt) in receipts.iter().enumerate() {
        let verb = receipt.op.map_or("WRITE", crate::SqlWriteOp::as_str);
        let target = receipt.target_table.as_ref();
        let table = target.map_or_else(String::new, |name| {
            let ident = format_ddl_ident(name.as_str());
            let mut single_line = String::from(" ");
            for ch in ident.chars() {
                if ch == '\\' || ch.is_control() { single_line.extend(ch.escape_default()); }
                else { single_line.push(ch); }
            }
            single_line
        });
        let separator = if index == 0 { "" } else { "; " };
        let count = format!(" ({} row(s) affected)", receipt.rows_affected);
        let entry = format!("{separator}{verb}{table}{count}");
        let has_more = index + 1 < receipts.len();
        let wire_chars = |text: &str| portia_core::sanitize_tool_response_text_for_wire(text).chars().count();
        if wire_chars(&line) + wire_chars(&entry) + usize::from(has_more) > MAX_CHARS {
            if index == 0 {
                line.push_str(verb);
                let available = MAX_CHARS - line.chars().count() - count.len() - 1;
                let mut prefix: String = table.chars().take(available).collect();
                while wire_chars(&prefix) > available { prefix.pop(); }
                line.push_str(&prefix);
                line.push('…');
                line.push_str(&count);
            } else {
                line.push('…');
            }
            break;
        }
        line.push_str(&entry);
    }
    line
}
pub(super) fn framed_size(body: &str) -> usize {
    ObservationWireChunk::OPEN.len() + portia_core::sanitize_tool_response_text_for_wire(body).len() + ObservationWireChunk::CLOSE.len()
}

/// Canonical `Mode::Read` cell projection shared across `<tool_response>` rendering,
/// `LiveSqlSessionDriver` `last_read` cursor materialization, and `portia-nursery` `visible_page`.
pub fn project_wire_read_cells(
    columns: &[String],
    raw_rows: &[Vec<serde_json::Value>],
    row_cap: usize,
    total_rows: usize,
    truncated: bool,
    null_elimination: crate::NullElimination,
) -> Result<Vec<Vec<serde_json::Value>>, usize> {
    let candidate_rows = &raw_rows[..raw_rows.len().min(row_cap)];
    let mut kept_cells = Vec::with_capacity(candidate_rows.len());
    let mut used_bytes = framed_size(&psql_header(columns)) + 1 + null_elimination.wire_line().map_or(0, |line| 1 + line.len());
    let mut visible = 0;
    let mut required = used_bytes + psql_footer(0, total_rows, truncated).len();
    if required > MAX_WIRE_OBSERVATION_BYTES && candidate_rows.is_empty() { return Err(required); }
    for r in candidate_rows {
        let cells: Vec<serde_json::Value> = r
            .iter()
            .take(columns.len())
            .map(truncate_wire_cell_value)
            .collect();
        used_bytes += portia_core::sanitize_tool_response_text_for_wire(&format_psql_row_line(&cells)).len() + 1;
        required = used_bytes + psql_footer(kept_cells.len() + 1, total_rows, truncated).len();
        if used_bytes > MAX_WIRE_OBSERVATION_BYTES { break; }
        kept_cells.push(cells);
        if required <= MAX_WIRE_OBSERVATION_BYTES { visible = kept_cells.len(); }
    }
    if visible == 0 && !candidate_rows.is_empty() { return Err(required); }
    kept_cells.truncate(visible);
    Ok(kept_cells)
}

/// The observable read projection, in SQL column order, with the serializer's row, cell and byte caps.
#[must_use]
pub fn wire_visible_read_rows(obs: &DriverObservation) -> Vec<Vec<serde_json::Value>> {
    if !obs.ok || obs.mode != Mode::Read {
        return Vec::new();
    }
    let row_cap = if obs.repeated_read.is_some() {
        MAX_REPEATED_READ_INLINE_ROWS.min(MAX_WIRE_OBSERVATION_ROWS)
    } else {
        MAX_WIRE_OBSERVATION_ROWS
    };
    project_wire_read_cells(
        &obs.columns,
        &obs.rows,
        row_cap,
        obs.repeated_read.as_ref().map_or(obs.rows.len(), |rep| rep.prior_row_count),
        obs.execution_limit_hit.is_some(),
        obs.null_elimination.unwrap_or_default(),
    ).unwrap_or_default()
}

fn format_ask_wire_text(obs: &DriverObservation) -> String {
    match &obs.ask_reply {
        Some(AskUserReply::Clarification { clarification }) => {
            format!("CLARIFIED: {}", clarification.trim())
        }
        Some(AskUserReply::PrematureNudge { message }) => {
            format!("NUDGED: {}", message.trim())
        }
        Some(AskUserReply::YieldedToUser) => "OK".to_string(),
        None | Some(AskUserReply::WriteVetoed | AskUserReply::WriteRevised { .. }) => unreachable!("validated Ask reply"),
    }
}

/// Format an environment or inquirer observation into `<|im_start|>user\n<tool_response>\n...`
/// using plain-text `S2_ddl_sketch` (`Mode::Probe`), `R2_psql_regress_out` (`Mode::Read`),
/// and crisp status/error lines (`Mode::Write`, `Mode::Ask`, `Mode::Result`, `Mode::Abstain`).
pub fn format_observation_wire_chunk(obs: &DriverObservation) -> Result<ObservationWireChunk> {
    obs.validate().map_err(anyhow::Error::msg)?;
    let body = if !obs.ok {
        let err_msg = obs.error.as_deref().unwrap_or("unknown error").trim();
        format!("ERROR: {err_msg}")
    } else {
        match obs.mode {
            Mode::Probe => {
                let mut body = obs.probe_wire_sql().ok_or_else(|| anyhow::anyhow!("successful SQL probe lacks its delivered catalog or DDL"))?.to_owned();
                if probe_ends_with_reserved_line(&body) { body.push('\\'); }
                if obs.session_access == Some(portia_sql_types::SessionAccessMode::ReadOnly) {
                    append_if_fits(&mut body, READ_ONLY_TRAILER, MAX_WIRE_PROBE_BYTES);
                }
                body
            }
            Mode::Read => {
                let total_rows = obs
                    .repeated_read
                    .as_ref()
                    .map_or(obs.rows.len(), |r| r.prior_row_count);
                let row_cap = if obs.repeated_read.is_some() {
                    MAX_REPEATED_READ_INLINE_ROWS.min(MAX_WIRE_OBSERVATION_ROWS)
                } else {
                    MAX_WIRE_OBSERVATION_ROWS
                };
                let warning = obs.null_elimination.unwrap_or_default();
                let projected = project_wire_read_cells(
                    &obs.columns,
                    &obs.rows,
                    row_cap,
                    total_rows, obs.execution_limit_hit.is_some(), warning,
                );
                let wire_abort = projected.is_err();
                let kept_cells = projected.unwrap_or_default();
                let kept_rows = kept_cells.len();
                let rows_exceed_wire_cap = total_rows > kept_rows;
                let rows_truncated = rows_exceed_wire_cap || obs.execution_limit_hit.is_some();
                let aborted_before_first_row = wire_abort || matches!(
                    obs.read_completeness,
                    Some(portia_core::ReadCompleteness::AbortedBeforeFirstRow { .. })
                ) || (obs.read_completeness.is_none()
                    && rows_truncated
                    && kept_rows == 0
                    && total_rows == 0);
                let mut body = format_psql_read_body(
                    &obs.columns,
                    &kept_cells,
                    total_rows,
                    rows_truncated,
                    aborted_before_first_row,
                    obs.repeated_read.as_deref(),
                    obs.message.as_deref(),
                    warning,
                );
                if !aborted_before_first_row {
                    if let Some(receipts) = obs.task_committed_writes() {
                        append_if_fits(&mut body, &transaction_trailer(receipts), MAX_WIRE_OBSERVATION_BYTES);
                    }
                    if obs.session_access == Some(portia_sql_types::SessionAccessMode::ReadOnly) {
                        append_if_fits(&mut body, READ_ONLY_TRAILER, MAX_WIRE_OBSERVATION_BYTES);
                    }
                }
                body
            }
            Mode::Write => match &obs.ask_reply {
                Some(AskUserReply::WriteVetoed) => "WRITE 0 (REJECTED_BY_OPERATOR)".to_string(),
                Some(AskUserReply::WriteRevised { operator_note }) => {
                    format!("WRITE 0 (REJECTED_WITH_FEEDBACK): {}", operator_note.trim())
                }
                None
                | Some(
                    AskUserReply::PrematureNudge { .. }
                    | AskUserReply::Clarification { .. }
                    | AskUserReply::YieldedToUser,
                ) => {
                    let verb = match obs.operation {
                        Some(ObservationOperation::SqlWrite(op)) => op.as_str(),
                        Some(ObservationOperation::SqlRead(_)) | None => "WRITE",
                    };
                    let status = if obs.rows_affected == 0 {
                        "ZERO_ROWS_AFFECTED"
                    } else {
                        "APPLIED"
                    };
                    format!("{verb} {} ({status})", obs.rows_affected)
                }
            },
            Mode::Ask => format_ask_wire_text(obs),
            Mode::Result | Mode::Abstain => "OK".to_string(),
        }
    };

    Ok(ObservationWireChunk::from_tool_response_text(obs.mode, &body))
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
