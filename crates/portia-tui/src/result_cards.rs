//! Cell formatting, display-width truncation, write-guard column styling, and `psql`-style `/x`
//! expanded vertical record cards (`─[ RECORD k ]─`) for SQL observations.

use iocraft::prelude::{Color, MixedTextContent, Weight};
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

/// Strip terminal escape / C0 / C1 control characters (preserving `\n` and `\t`) so untrusted
/// database cells or error strings can never inject CSI / OSC-52 sequences into the terminal.
#[must_use]
pub fn strip_terminal_control_chars(raw: &str) -> String {
    raw.chars()
        .filter(|&ch| {
            ch == '\n'
                || ch == '\t'
                || (!ch.is_ascii_control() && !('\u{0080}'..='\u{009f}').contains(&ch))
        })
        .collect()
}

pub(super) fn sanitize_single_line(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_ws = false;
    for ch in raw.chars() {
        if matches!(ch, '\n' | '\r' | '\t') {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else if !ch.is_ascii_control() && !('\u{0080}'..='\u{009f}').contains(&ch) {
            prev_ws = false;
            out.push(ch);
        }
    }
    out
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
                sanitize_single_line(s)
            } else {
                strip_terminal_control_chars(s)
            },
            kind: CellKind::Text,
        },
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => {
            let raw = val.to_string();
            FormattedCell {
                text: if single_line {
                    sanitize_single_line(&raw)
                } else {
                    strip_terminal_control_chars(&raw)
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
    if max_width <= ell_w {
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

pub(super) fn is_write_guard_col(col_name: &str, confirm_cols: &[String]) -> bool {
    let lower = col_name.to_ascii_lowercase();
    matches!(lower.as_str(), "write_guard" | "lock_state" | "change_freeze")
        || confirm_cols.iter().any(|spec| {
            spec.rsplit('.')
                .next()
                .unwrap_or(spec)
                .eq_ignore_ascii_case(col_name)
        })
}

pub(super) fn style_cell_span(
    content: String,
    cell: &FormattedCell,
    is_guard: bool,
) -> MixedTextContent {
    if is_guard {
        match cell.text.trim().to_ascii_uppercase().as_str() {
            "ASK" | "PENDING" => {
                return MixedTextContent::new(content)
                    .color(Color::Yellow)
                    .weight(Weight::Bold)
            }
            "DENY" | "LOCKED" | "FROZEN" | "BLOCKED" => {
                return MixedTextContent::new(content)
                    .color(Color::Red)
                    .weight(Weight::Bold)
            }
            "ALLOW" | "CLEAR" | "OPEN" => {
                return MixedTextContent::new(content).color(Color::Green)
            }
            _ => {}
        }
    }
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
    confirm_cols: &[String],
    max_width: usize,
) -> Vec<Vec<MixedTextContent>> {
    let mut out = Vec::new();
    let row_total = obs.rows.len();
    let row_noun = if row_total == 1 { "row" } else { "rows" };
    let mut badge = vec![MixedTextContent::new(format!(
        "  ✓ {row_total} {row_noun} returned (expanded /x · {} cols)",
        headers.len()
    ))
    .color(Color::Green)];
    if obs.steward_auth.requires_ask() {
        badge.push(
            MixedTextContent::new(" · CONFIRM: ASK REQUIRED")
                .color(Color::Yellow)
                .weight(Weight::Bold),
        );
    }
    out.push(badge);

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
            let is_guard = is_write_guard_col(hdr, confirm_cols);
            let hdr_pad = max_hdr_w.saturating_sub(UnicodeWidthStr::width(hdr.as_str()));
            let prefix = format!("  {hdr}{} │ ", " ".repeat(hdr_pad));
            out.push(vec![
                MixedTextContent::new(prefix)
                    .color(if is_guard { Color::Yellow } else { Color::Grey })
                    .weight(Weight::Bold),
                style_cell_span(cell.text.clone(), &cell, is_guard),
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
