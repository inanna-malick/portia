//! Cell formatting, display-width truncation, and `psql`-style `/x`
//! expanded vertical record cards (`─[ RECORD k ]─`) for SQL observations.

use iocraft::prelude::{Color, MixedTextContent, Weight};
use portia_core::ReadCompleteness;
use portia_rpc::{
    format_read_truncation_reason, observation_read_completeness, sanitize_terminal_single_line,
    sanitize_terminal_text,
};
use portia_sql::DriverObservation;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CellKind {
    Null,
    Numeric,
    Boolean,
    Text,
}

#[derive(Debug, Clone)]
pub(super) struct FormattedCell {
    pub(super) text: String,
    pub(super) kind: CellKind,
}

pub(super) fn format_sql_value(val: &serde_json::Value, single_line: bool) -> FormattedCell {
    match val {
        serde_json::Value::Null => FormattedCell {
            text: "NULL".to_string(),
            kind: CellKind::Null,
        },
        serde_json::Value::Number(n) => FormattedCell {
            text: n.to_string(),
            kind: CellKind::Numeric,
        },
        serde_json::Value::Bool(b) => FormattedCell {
            text: b.to_string(),
            kind: CellKind::Boolean,
        },
        serde_json::Value::String(s) => FormattedCell {
            text: if single_line {
                sanitize_terminal_single_line(s)
            } else {
                sanitize_terminal_text(s)
            },
            kind: CellKind::Text,
        },
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => {
            let raw = val.to_string();
            FormattedCell {
                text: if single_line {
                    sanitize_terminal_single_line(&raw)
                } else {
                    sanitize_terminal_text(&raw)
                },
                kind: CellKind::Text,
            }
        }
    }
}

/// Truncate `text` to at most `max_width` terminal columns, appending `…` when clipped.
#[must_use]
pub fn truncate_display_width(text: &str, max_width: usize) -> (String, usize) {
    let full_w = UnicodeWidthStr::width(text);
    if full_w <= max_width {
        return (text.to_string(), full_w);
    }
    if max_width == 0 {
        return (String::new(), 0);
    }
    let ell_w = UnicodeWidthChar::width('…').unwrap_or(1);
    if max_width < ell_w {
        return (".".repeat(max_width), max_width);
    }
    if max_width == ell_w {
        return ("…".to_string(), ell_w);
    }
    let target = max_width - ell_w;
    let (mut out, mut used) = (String::new(), 0usize);
    for ch in text.chars() {
        let ch_w = UnicodeWidthChar::width(ch).unwrap_or(0);
        if used + ch_w > target {
            break;
        }
        out.push(ch);
        used += ch_w;
    }
    out.push('…');
    (out, used + ell_w)
}

pub(super) fn style_cell_span(content: String, cell: &FormattedCell) -> MixedTextContent {
    match cell.kind {
        CellKind::Null => MixedTextContent::new(content)
            .color(Color::DarkGrey)
            .italic(),
        CellKind::Numeric => MixedTextContent::new(content).color(Color::Cyan),
        CellKind::Boolean => MixedTextContent::new(content).color(Color::Magenta),
        CellKind::Text => MixedTextContent::new(content).color(Color::White),
    }
}

pub(super) fn render_expanded_record_cards(
    obs: &DriverObservation,
    headers: &[String],
    preview_slice: &[Vec<serde_json::Value>],
    max_width: usize,
) -> Vec<Vec<MixedTextContent>> {
    let mut out = Vec::new();
    let row_total = obs.rows.len();
    let row_noun = if row_total == 1 { "row" } else { "rows" };
    match observation_read_completeness(obs) {
        ReadCompleteness::TruncatedAfterRows { returned, reason } => {
            out.push(vec![MixedTextContent::new(format!(
                "  ⚠ {} {row_noun} shown — STREAM TRUNCATED at {} (result set incomplete · expanded /x · {} cols)",
                returned.get(),
                format_read_truncation_reason(&reason),
                headers.len()
            ))
            .color(Color::Yellow)
            .weight(Weight::Bold)]);
        }
        _ => {
            out.push(vec![MixedTextContent::new(format!(
                "  ✓ {row_total} {row_noun} returned (expanded /x · {} cols)",
                headers.len()
            ))
            .color(Color::Green)]);
        }
    }

    let max_hdr_w = headers
        .iter()
        .map(|h| UnicodeWidthStr::width(h.as_str()))
        .max()
        .unwrap_or(4)
        .min(28);
    let rule_w = max_width.saturating_sub(4).clamp(20, 72);

    for (r_idx, raw_row) in preview_slice.iter().enumerate() {
        let title = format!("─[ RECORD {} ]", r_idx + 1);
        let fill = rule_w.saturating_sub(UnicodeWidthStr::width(title.as_str()));
        out.push(vec![MixedTextContent::new(format!(
            "  {title}{}",
            "─".repeat(fill)
        ))
        .color(Color::Cyan)]);
        for (c_idx, hdr) in headers.iter().enumerate() {
            let cell = format_sql_value(
                raw_row.get(c_idx).unwrap_or(&serde_json::Value::Null),
                false,
            );
            let hdr_pad = max_hdr_w.saturating_sub(UnicodeWidthStr::width(hdr.as_str()));
            let prefix = format!("  {hdr}{} │ ", " ".repeat(hdr_pad));
            out.push(vec![
                MixedTextContent::new(prefix)
                    .color(Color::Grey)
                    .weight(Weight::Bold),
                style_cell_span(cell.text.clone(), &cell),
            ]);
        }
    }

    if row_total > preview_slice.len() {
        let hidden = row_total - preview_slice.len();
        out.push(vec![MixedTextContent::new(format!(
            "  … {hidden} additional row(s) hidden (use /rows all or /export out.csv)"
        ))
        .color(Color::Grey)
        .italic()]);
    }
    out
}
