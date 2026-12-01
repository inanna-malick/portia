//! Lossless `R2_psql_regress_out` `<tool_response>` formatting and algebraic wire parsing
//! (`psql_wire`).

use super::envelope::RepeatedRead;
use portia_runtime::ObservationWireChunk;
use portia_sql_types::{ResultRowObject, SqlScalar, TypedRelation};

/// Format a single `serde_json::Value` cell in lossless SQL/psql literal syntax:
/// - `Null` -> `NULL`
/// - `Bool(b)` -> `true` / `false`
/// - `Number(n)` -> bare numeric literal (`16361`, `-3`, `2.75`)
/// - `String(s)` -> `'...'` (with `'` doubled to `''`), or `E'...'` when `s` contains `\n`/`\r`/`\t`
///   so `NULL` vs `'NULL'`, `16361` vs `'16361'`, and multi-line strings stay 100% lossless on 1 line.
#[must_use]
pub fn format_psql_cell(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::Null => "NULL".to_string(),
        serde_json::Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::String(s) => format_psql_string_literal(s),
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => format_psql_string_literal(&val.to_string()),
    }
}

fn format_psql_string_literal(s: &str) -> String {
    if s.contains(['\n', '\r', '\t']) {
        let mut out = String::with_capacity(s.len() + 6);
        out.push_str("E'");
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '\'' => out.push_str("''"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                other => out.push(other),
            }
        }
        out.push('\'');
        out
    } else {
        format!("'{}'", s.replace('\'', "''"))
    }
}

fn format_psql_header_ident(col: &str) -> String {
    if col.is_empty()
        || col.contains(['|', '\'', '"']) || col.chars().any(char::is_control)
        || col.trim() != col
        || ["ERROR:", "UPDATE ", "DELETE ", "INSERT ", "WRITE ", "CLARIFIED:", "NUDGED:", "--", "{"].iter().any(|prefix| col.starts_with(prefix))
    {
        serde_json::to_string(col).expect("string serialization is infallible")
    } else {
        col.to_string()
    }
}

/// Render a single `R2_psql_regress_out` row line (` val1 | 'str' `).
#[must_use]
pub fn format_psql_row_line(cells: &[serde_json::Value]) -> String {
    let formatted: Vec<String> = cells.iter().map(format_psql_cell).collect();
    format!(" {} ", formatted.join(" | "))
}

pub(super) fn psql_header(columns: &[String]) -> String {
    let headers: Vec<_> = columns.iter().map(|col| format_psql_header_ident(col)).collect();
    let separator = headers.iter().map(|col| "-".repeat(col.len().min(32) + 2)).collect::<Vec<_>>().join("+");
    format!(" {} \n{separator}", headers.join(" | "))
}

pub(super) fn psql_footer(kept: usize, total: usize, truncated: bool) -> String {
    if kept < total {
        format!("(showing {kept} of {total} rows, truncated)")
    } else if truncated {
        let unit = if kept == 1 { "row" } else { "rows" };
        format!("(showing {kept} {unit}, truncated)")
    } else if kept == 1 {
        "(1 row)".to_owned()
    } else {
        format!("({kept} rows)")
    }
}

#[test]
fn psql_wire_preserves_long_header_and_historical_singular_footers() {
    let long = "expression".repeat(12);
    let rendered = psql_header(&[long.clone(), "x".into()]);
    assert_eq!(rendered, format!(" {long} | x \n{}+---", "-".repeat(34)));
    assert_eq!(psql_footer(1, 1, false), "(1 row)");
    assert_eq!(parse_psql_footer("(1 row)"), Some((1, false)));
    assert_eq!(parse_psql_footer("(1 rows)"), Some((1, false)));
    assert_eq!(parse_psql_footer(&psql_footer(1, 1, true)), Some((1, true)));
}

/// Format a `Mode::Read` observation body in `R2_psql_regress_out` pipe-table style.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn format_psql_read_body(
    columns: &[String],
    kept_cells: &[Vec<serde_json::Value>],
    total_rows: usize,
    rows_truncated: bool,
    aborted_before_first_row: bool,
    repeated: Option<&RepeatedRead>,
    abort_msg: Option<&str>,
) -> String {
    if aborted_before_first_row {
        return match abort_msg.map(str::trim).filter(|s| !s.is_empty()) {
            Some(msg) => format!("-- ABORTED_BEFORE_FIRST_ROW: {}", msg.chars().take(256).collect::<String>().replace(['\n', '\r'], " ")),
            None => "-- ABORTED_BEFORE_FIRST_ROW".to_string(),
        };
    }

    let mut lines: Vec<String> = Vec::with_capacity(kept_cells.len() + 4);
    if !columns.is_empty() { lines.push(psql_header(columns)); }
    for row in kept_cells {
        lines.push(format_psql_row_line(row));
    }

    let footer = psql_footer(kept_cells.len(), total_rows, rows_truncated);
    lines.push(if columns.is_empty() { format!("-- {footer}") } else { footer });
    let body = lines.join("\n");
    if let Some(rep) = repeated {
        let remaining = super::wire::MAX_WIRE_OBSERVATION_BYTES.saturating_sub(super::wire::framed_size(&body) + 1);
        let short = format!("-- repeated unchanged read ({total_rows} rows)");
        if !rep.unread_probed_tables.is_empty() {
            let names = rep.unread_probed_tables.iter().map(|name| format_psql_header_ident(name)).collect::<Vec<_>>().join(", ");
            let long = format!("-- repeated unchanged read ({total_rows} rows; unread: {names})");
            if portia_core::sanitize_tool_response_text_for_wire(&long).len() <= remaining { return format!("{long}\n{body}"); }
        }
        if short.len() <= remaining { return format!("{short}\n{body}"); }
    }
    body
}

/// Parsed semantic representation of a `<tool_response>` wire chunk across `S2_ddl_sketch`,
/// `R2_psql_regress_out`, status/error lines, and legacy JSON fixtures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedSqlToolResponse {
    Error {
        message: String,
    },
    ProbeOk {
        ddl_or_catalog: String,
    },
    ReadAbortedBeforeFirstRow {
        message: Option<String>,
    },
    ReadOk {
        relation: TypedRelation,
        rows_truncated: bool,
        repeated_unchanged: bool,
    },
    WriteOk {
        verb: String,
        rows_affected: usize,
        applied: bool,
    },
    WriteRejectedByOperator,
    WriteRejectedWithFeedback {
        operator_note: String,
    },
    AskClarified {
        clarification: String,
    },
    AskNudged {
        message: String,
    },
    TerminalOk,
}

fn split_pipe_fields_outside_quotes(line: &str) -> Result<Vec<&str>, String> {
    let bytes = line.as_bytes();
    let mut fields = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut in_single = false;
    let mut single_escaped = false;
    let mut in_double = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if single_escaped && b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
                single_escaped = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    i += 2;
                    continue;
                }
                in_double = false;
            }
            i += 1;
            continue;
        }
        if b == b'\'' {
            in_single = true;
            single_escaped = i > 0 && (bytes[i - 1] == b'E' || bytes[i - 1] == b'e');
            i += 1;
            continue;
        }
        if b == b'"' {
            in_double = true;
            i += 1;
            continue;
        }
        if b == b'|' {
            fields.push(&line[start..i]);
            start = i + 1;
        }
        i += 1;
    }
    if in_single || in_double {
        return Err("unclosed quoted literal in psql pipe row".to_string());
    }
    fields.push(&line[start..]);
    Ok(fields)
}

fn parse_psql_header_ident(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed.strip_prefix('"') {
        if let Ok(name) = serde_json::from_str::<String>(trimmed) {
            return Ok(name);
        }
        let inner = inner
            .strip_suffix('"')
            .ok_or_else(|| "unclosed double-quoted psql column header".to_string())?;
        Ok(inner.replace("\"\"", "\""))
    } else if trimmed.is_empty() {
        Err("empty psql column header".to_string())
    } else {
        Ok(trimmed.to_string())
    }
}

fn parse_psql_cell_scalar(raw: &str) -> Result<SqlScalar, String> {
    let trimmed = raw.trim();
    if trimmed == "NULL" {
        return Ok(SqlScalar::Null);
    }
    if trimmed == "true" {
        return Ok(SqlScalar::Bool(true));
    }
    if trimmed == "false" {
        return Ok(SqlScalar::Bool(false));
    }
    if let Some(inner) = trimmed
        .strip_prefix("E'")
        .or_else(|| trimmed.strip_prefix("e'"))
    {
        let inner = inner
            .strip_suffix('\'')
            .ok_or_else(|| "unclosed E'...' string literal in psql cell".to_string())?;
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\'' {
                if chars.peek() == Some(&'\'') {
                    let _ = chars.next();
                    out.push('\'');
                } else {
                    return Err("unescaped single quote inside E'...' psql cell".to_string());
                }
            } else if ch == '\\' {
                match chars.next() {
                    Some('\\') => out.push('\\'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('\'') => out.push('\''),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => return Err("trailing backslash in E'...' psql cell".to_string()),
                }
            } else {
                out.push(ch);
            }
        }
        return SqlScalar::try_from(serde_json::Value::String(out)).map_err(|e| e.to_string());
    }
    if let Some(inner) = trimmed.strip_prefix('\'') {
        let inner = inner
            .strip_suffix('\'')
            .ok_or_else(|| "unclosed '...' string literal in psql cell".to_string())?;
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\'' {
                if chars.peek() == Some(&'\'') {
                    let _ = chars.next();
                    out.push('\'');
                } else {
                    return Err("unescaped single quote inside '...' psql cell".to_string());
                }
            } else {
                out.push(ch);
            }
        }
        return SqlScalar::try_from(serde_json::Value::String(out)).map_err(|e| e.to_string());
    }
    let json_num: serde_json::Value = serde_json::from_str(trimmed)
        .map_err(|_| format!("unrecognized psql cell token {trimmed:?}"))?;
    if !json_num.is_number() {
        return Err(format!("expected numeric literal in psql cell, got {trimmed:?}"));
    }
    SqlScalar::try_from(json_num).map_err(|e| e.to_string())
}

fn is_psql_separator_line(line: &str, expected_cols: usize) -> bool {
    if line.is_empty() || !line.bytes().all(|b| b == b'-' || b == b'+') {
        return false;
    }
    let parts: Vec<&str> = line.split('+').collect();
    parts.len() == expected_cols && parts.iter().all(|seg| !seg.is_empty())
}

fn parse_psql_footer(line: &str) -> Option<(usize, bool)> {
    let trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix("(showing ") {
        let inner = rest.strip_suffix(", truncated)")?;
        let count_str = inner.split_whitespace().next()?;
        let shown = count_str.parse::<usize>().ok()?;
        return Some((shown, true));
    }
    let inner = trimmed.strip_prefix('(')?.strip_suffix(')')?;
    let (num_s, word) = inner.split_once(' ')?;
    if word == "rows" || word == "row" {
        let n = num_s.parse::<usize>().ok()?;
        return Some((n, false));
    }
    None
}

/// Parse a recorded `<tool_response>` wire envelope (supporting both plain-text SQL output
/// and legacy JSON `<tool_response>` fixtures).
pub fn parse_sql_tool_response_wire(wire: &str) -> Result<ParsedSqlToolResponse, String> {
    let raw_body = ObservationWireChunk::extract_tool_response_body(wire)
        .map_err(|e| e.to_string())?;
    let trimmed = raw_body.trim();
    if trimmed.starts_with('{') {
        return parse_legacy_json_tool_response(wire);
    }
    let body = portia_core::decode_tool_response_text(raw_body);
    let body_trimmed = body.trim();
    if body_trimmed == "OK" {
        return Ok(ParsedSqlToolResponse::TerminalOk);
    }
    if let Some(rest) = body_trimmed.strip_prefix("ERROR:") {
        return Ok(ParsedSqlToolResponse::Error {
            message: rest.trim().to_string(),
        });
    }
    if let Some(rest) = body_trimmed.strip_prefix("CLARIFIED:") {
        return Ok(ParsedSqlToolResponse::AskClarified {
            clarification: rest.strip_prefix(' ').unwrap_or(rest).to_string(),
        });
    }
    if let Some(rest) = body_trimmed.strip_prefix("NUDGED:") {
        return Ok(ParsedSqlToolResponse::AskNudged {
            message: rest.strip_prefix(' ').unwrap_or(rest).to_string(),
        });
    }
    if body_trimmed == "WRITE 0 (REJECTED_BY_OPERATOR)" {
        return Ok(ParsedSqlToolResponse::WriteRejectedByOperator);
    }
    if let Some(rest) = body_trimmed.strip_prefix("WRITE 0 (REJECTED_WITH_FEEDBACK):") {
        return Ok(ParsedSqlToolResponse::WriteRejectedWithFeedback {
            operator_note: rest.strip_prefix(' ').unwrap_or(rest).to_string(),
        });
    }
    for verb in ["INSERT", "UPDATE", "DELETE", "WRITE"] {
        if let Some(rest) = body_trimmed.strip_prefix(verb) {
            if let Some(rest) = rest.strip_prefix(' ') {
                if let Some((num_s, status_part)) = rest.split_once(' ') {
                    if let Ok(n) = num_s.parse::<usize>() {
                        if status_part == "(APPLIED)" {
                            return Ok(ParsedSqlToolResponse::WriteOk {
                                verb: verb.to_string(),
                                rows_affected: n,
                                applied: true,
                            });
                        }
                        if status_part == "(ZERO_ROWS_AFFECTED)" {
                            return Ok(ParsedSqlToolResponse::WriteOk {
                                verb: verb.to_string(),
                                rows_affected: n,
                                applied: false,
                            });
                        }
                    }
                }
            }
        }
    }

    if let Some(rest) = body_trimmed.strip_prefix("-- ABORTED_BEFORE_FIRST_ROW") {
        let msg = rest
            .strip_prefix(':')
            .map(|m| m.trim().to_string())
            .filter(|m| !m.is_empty());
        return Ok(ParsedSqlToolResponse::ReadAbortedBeforeFirstRow { message: msg });
    }

    let probe_body = body.rsplit_once('\n').filter(|(_, line)| *line == super::wire::READ_ONLY_TRAILER)
        .map_or(body.as_ref(), |(prefix, _)| prefix);
    let data_body = probe_body.rsplit_once('\n').filter(|(_, line)| line.starts_with("-- session_tx: committed "))
        .map_or(probe_body, |(prefix, _)| prefix);
    let lines: Vec<&str> = data_body.lines().collect();
    let mut idx = 0usize;
    let mut repeated_unchanged = false;
    if lines
        .first()
        .is_some_and(|l| l.starts_with("-- repeated unchanged read ("))
    {
        repeated_unchanged = true;
        idx += 1;
    }

    if idx < lines.len() {
        let cur = lines[idx].trim();
        if cur == "-- (0 rows)" && idx + 1 == lines.len() {
            return Ok(ParsedSqlToolResponse::ReadOk {
                relation: TypedRelation::default(),
                rows_truncated: false,
                repeated_unchanged,
            });
        }
        if cur.starts_with("-- (showing 0 of ")
            && cur.ends_with(" rows, truncated)")
            && idx + 1 == lines.len()
        {
            return Ok(ParsedSqlToolResponse::ReadOk {
                relation: TypedRelation::default(),
                rows_truncated: true,
                repeated_unchanged,
            });
        }
    }

    // Check for `R2_psql_regress_out` pipe table: header, `---+---`, 0+ rows, `(N rows)` footer.
    if idx + 2 < lines.len() {
        if let Ok(raw_headers) = split_pipe_fields_outside_quotes(lines[idx]) {
            if is_psql_separator_line(lines[idx + 1].trim(), raw_headers.len()) {
                let Some((expected_shown, rows_truncated)) =
                    lines.last().and_then(|last| parse_psql_footer(last))
                else {
                    return Err("missing or malformed psql row-count footer".to_string());
                };
                let columns = raw_headers
                    .into_iter()
                    .map(parse_psql_header_ident)
                    .collect::<Result<Vec<_>, _>>()?;
                let data_lines = &lines[idx + 2..lines.len() - 1];
                if data_lines.len() != expected_shown {
                    return Err(format!(
                        "psql footer reported {expected_shown} rows, found {}",
                        data_lines.len()
                    ));
                }
                let mut rows = Vec::with_capacity(data_lines.len());
                for dline in data_lines {
                    let raw_cells = split_pipe_fields_outside_quotes(dline)?;
                    if raw_cells.len() != columns.len() {
                        return Err(format!(
                            "psql row has {} cells, expected {}",
                            raw_cells.len(),
                            columns.len()
                        ));
                    }
                    let cells = raw_cells
                        .into_iter()
                        .map(parse_psql_cell_scalar)
                        .collect::<Result<Vec<_>, _>>()?;
                    rows.push(cells);
                }
                return Ok(ParsedSqlToolResponse::ReadOk {
                    relation: TypedRelation { columns, rows },
                    rows_truncated,
                    repeated_unchanged,
                });
            }
        }
    }

    let probe_body = if super::wire::probe_ends_with_reserved_line(probe_body) {
        probe_body.strip_suffix('\\').unwrap_or(probe_body)
    } else { probe_body };
    let body_trimmed = probe_body.trim_start();
    if body_trimmed.starts_with("-- ")
        || body_trimmed.starts_with("CREATE TABLE ")
        || body_trimmed.starts_with("CREATE VIEW ")
    {
        return Ok(ParsedSqlToolResponse::ProbeOk {
            ddl_or_catalog: body_trimmed.to_string(),
        });
    }

    Err(format!("unrecognized SQL tool_response payload: {body_trimmed:?}"))
}

fn parse_legacy_json_tool_response(wire: &str) -> Result<ParsedSqlToolResponse, String> {
    let val: serde_json::Value =
        ObservationWireChunk::decode_tool_response(wire).map_err(|e| e.to_string())?;
    let obj = val
        .as_object()
        .ok_or_else(|| "expected JSON object in tool_response".to_string())?;
    let status = obj
        .get("status")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing status field in JSON tool_response".to_string())?;
    if obj.get("completeness").and_then(|v| v.as_str()) == Some("aborted_before_first_row") {
        return Ok(ParsedSqlToolResponse::ReadAbortedBeforeFirstRow { message: None });
    }
    let rows_truncated = obj
        .get("rows_truncated")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
        || obj
            .get("execution_truncated")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        || obj.get("completeness").and_then(|v| v.as_str()) == Some("truncated_after_rows");
    match status {
        "ERROR" => Ok(ParsedSqlToolResponse::Error {
            message: obj
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string(),
        }),
        "CLARIFIED" => Ok(ParsedSqlToolResponse::AskClarified {
            clarification: obj
                .get("clarification")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing clarification".to_string())?
                .to_string(),
        }),
        "NUDGED" => Ok(ParsedSqlToolResponse::AskNudged {
            message: obj
                .get("clarification")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing clarification".to_string())?
                .to_string(),
        }),
        "REJECTED_BY_OPERATOR" => Ok(ParsedSqlToolResponse::WriteRejectedByOperator),
        "REJECTED_WITH_FEEDBACK" => Ok(ParsedSqlToolResponse::WriteRejectedWithFeedback {
            operator_note: obj
                .get("operator_note")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing operator_note".to_string())?
                .to_string(),
        }),
        "APPLIED" | "ZERO_ROWS_AFFECTED" => {
            if let Some(n) = obj.get("rows_affected").and_then(|v| v.as_u64()) {
                if obj.get("rows").is_none() && obj.get("columns").is_none() {
                    return Ok(ParsedSqlToolResponse::WriteOk {
                        verb: "WRITE".to_string(),
                        rows_affected: n as usize,
                        applied: status == "APPLIED",
                    });
                }
            }
            Err("malformed Write tool_response payload".to_string())
        }
        "OK" => {
            match (
                obj.get("rows"),
                obj.get("columns"),
                obj.get("rows_affected"),
            ) {
                (Some(raw_rows), None, None) => {
                    let repeated_unchanged = obj
                        .get("already_observed_unchanged")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    if let (Some(names_val), Some(cells_val)) =
                        (obj.get("column_names"), obj.get("row_cells"))
                    {
                        let names: Vec<String> = serde_json::from_value(names_val.clone())
                            .map_err(|e| e.to_string())?;
                        let cells: Vec<Vec<serde_json::Value>> =
                            serde_json::from_value(cells_val.clone())
                                .map_err(|e| e.to_string())?;
                        let columns = portia_runtime::allocate_unique_json_column_keys(&names);
                        let rows = cells
                            .into_iter()
                            .map(|r| {
                                r.into_iter()
                                    .map(|v| SqlScalar::try_from(v).map_err(|e| e.to_string()))
                                    .collect()
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        return Ok(ParsedSqlToolResponse::ReadOk {
                            relation: TypedRelation { columns, rows },
                            rows_truncated,
                            repeated_unchanged,
                        });
                    }
                    let rows: Vec<ResultRowObject> = serde_json::from_value(raw_rows.clone())
                        .map_err(|e| format!("malformed Read tool_response rows: {e}"))?;
                    let relation = if rows.is_empty() {
                        TypedRelation::default()
                    } else {
                        TypedRelation::try_from(rows.as_slice()).map_err(|e| e.to_string())?
                    };
                    Ok(ParsedSqlToolResponse::ReadOk {
                        relation,
                        rows_truncated,
                        repeated_unchanged,
                    })
                }
                (None, Some(_), None) => Ok(ParsedSqlToolResponse::ProbeOk {
                    ddl_or_catalog: String::new(),
                }),
                (None, None, Some(n_val)) => {
                    let n = n_val
                        .as_u64()
                        .ok_or_else(|| "invalid rows_affected".to_string())?
                        as usize;
                    Ok(ParsedSqlToolResponse::WriteOk {
                        verb: "WRITE".to_string(),
                        rows_affected: n,
                        applied: n > 0,
                    })
                }
                _ => Err("malformed OK tool_response payload".to_string()),
            }
        }
        other => Err(format!("unknown tool_response status {other:?}")),
    }
}
