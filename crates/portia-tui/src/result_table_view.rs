//! `iocraft` SQL result renderer supporting aligned Unicode box-drawing tables (default) and
//! `psql`-style `/x` expanded vertical record cards (`─[ RECORD k ]─`), plus `/rows <N|all>`.

pub use super::result_cards::truncate_display_width;
use super::result_cards::{
    format_sql_value, is_write_guard_col, render_expanded_record_cards, sanitize_single_line,
    style_cell_span, CellKind, FormattedCell,
};
use iocraft::prelude::{Color, MixedTextContent, Weight};
use portia_core::StewardAuthState;
use portia_sql::DriverObservation;
use unicode_width::UnicodeWidthStr;

const MAX_NATURAL_COL_WIDTH: usize = 40;
const MIN_COL_WIDTH: usize = 3;

fn pad_cell(text: &str, col_width: usize, right_align: bool) -> String {
    let (clipped, used_w) = truncate_display_width(text, col_width);
    let pad = col_width.saturating_sub(used_w);
    if pad == 0 {
        clipped
    } else if right_align {
        format!("{}{clipped}", " ".repeat(pad))
    } else {
        format!("{clipped}{}", " ".repeat(pad))
    }
}

fn compute_column_widths(
    headers: &[String],
    grid: &[Vec<FormattedCell>],
    max_width: usize,
) -> (usize, Vec<usize>) {
    let total_cols = headers.len();
    if total_cols == 0 {
        return (0, Vec::new());
    }
    let mut vis_cols = total_cols;
    while vis_cols > 1 && (3 + 3 * vis_cols + vis_cols * MIN_COL_WIDTH) > max_width {
        vis_cols -= 1;
    }

    let mut widths: Vec<usize> = (0..vis_cols)
        .map(|c| {
            let hdr_w = UnicodeWidthStr::width(headers[c].as_str());
            let max_cell = grid
                .iter()
                .filter_map(|row| row.get(c))
                .map(|cell| UnicodeWidthStr::width(cell.text.as_str()))
                .max()
                .unwrap_or(0);
            hdr_w
                .max(max_cell)
                .clamp(MIN_COL_WIDTH, MAX_NATURAL_COL_WIDTH)
        })
        .collect();

    let budget = max_width.saturating_sub(3 + 3 * vis_cols).max(vis_cols);
    let mut sum_w: usize = widths.iter().sum();
    let floor = MIN_COL_WIDTH.min(budget / vis_cols).max(1);

    while sum_w > budget {
        let Some((max_idx, &max_val)) = widths.iter().enumerate().max_by_key(|(_, &w)| w) else {
            break;
        };
        if max_val <= floor {
            break;
        }
        widths[max_idx] -= 1;
        sum_w -= 1;
    }
    (vis_cols, widths)
}

fn build_border_line(
    widths: &[usize],
    left: &str,
    mid: &str,
    right: &str,
) -> Vec<MixedTextContent> {
    let segs: Vec<String> = widths.iter().map(|&w| "─".repeat(w + 2)).collect();
    vec![MixedTextContent::new(format!("  {left}{}{right}", segs.join(mid))).color(Color::Grey)]
}

/// Render a non-empty [`DriverObservation`] row set into `(styled_lines, wrap_lines)`.
#[must_use]
pub fn render_observation_result_lines(
    obs: &DriverObservation,
    confirm_cols: &[String],
    max_width: usize,
    expanded_display: bool,
    row_display_limit: Option<usize>,
) -> (Vec<Vec<MixedTextContent>>, bool) {
    let row_total = obs.rows.len();
    let col_count = if !obs.columns.is_empty() {
        obs.columns.len()
    } else {
        obs.rows.first().map_or(0, Vec::len)
    };
    if row_total == 0 || col_count == 0 {
        return (Vec::new(), false);
    }

    let headers: Vec<String> = if !obs.columns.is_empty() {
        obs.columns
            .iter()
            .map(|c| sanitize_single_line(c))
            .collect()
    } else {
        (1..=col_count).map(|i| format!("col_{i}")).collect()
    };

    let visible_cap = row_display_limit.map_or(row_total, |cap| row_total.min(cap));
    let preview_slice = &obs.rows[..visible_cap];

    if expanded_display {
        return (
            render_expanded_record_cards(obs, &headers, preview_slice, confirm_cols, max_width),
            true,
        );
    }

    let grid: Vec<Vec<FormattedCell>> = preview_slice
        .iter()
        .map(|row| {
            (0..col_count)
                .map(|c| format_sql_value(row.get(c).unwrap_or(&serde_json::Value::Null), true))
                .collect()
        })
        .collect();

    let (vis_cols, widths) = compute_column_widths(&headers, &grid, max_width.max(24));
    let omitted_cols = col_count.saturating_sub(vis_cols);

    let numeric_cols: Vec<bool> = (0..vis_cols)
        .map(|c| {
            grid.iter().any(|r| r[c].kind == CellKind::Numeric)
                && grid
                    .iter()
                    .all(|r| matches!(r[c].kind, CellKind::Numeric | CellKind::Null))
        })
        .collect();
    let guard_cols: Vec<bool> = (0..vis_cols)
        .map(|c| is_write_guard_col(&headers[c], confirm_cols))
        .collect();

    let mut out = Vec::new();
    let row_noun = if row_total == 1 { "row" } else { "rows" };
    let mut badge = vec![
        MixedTextContent::new(format!("  ✓ {row_total} {row_noun} returned")).color(Color::Green),
    ];
    if obs.steward_auth.requires_ask() {
        badge.push(
            MixedTextContent::new(" · CONFIRM: ASK REQUIRED")
                .color(Color::Yellow)
                .weight(Weight::Bold),
        );
    } else if obs.steward_auth == StewardAuthState::Granted {
        badge.push(MixedTextContent::new(" · CONFIRM: GRANTED").color(Color::Green));
    }
    if omitted_cols > 0 {
        badge.push(
            MixedTextContent::new(format!(" · +{omitted_cols} cols (type /x to expand)"))
                .color(Color::Grey),
        );
    }
    out.push(badge);

    out.push(build_border_line(&widths, "┌", "┬", "┐"));

    let mut hdr_spans = vec![MixedTextContent::new("  │").color(Color::Grey)];
    for c in 0..vis_cols {
        let padded = pad_cell(&headers[c], widths[c], numeric_cols[c]);
        let col_color = if guard_cols[c] {
            Color::Yellow
        } else {
            Color::Cyan
        };
        hdr_spans.push(
            MixedTextContent::new(format!(" {padded} "))
                .color(col_color)
                .weight(Weight::Bold),
        );
        hdr_spans.push(MixedTextContent::new("│").color(Color::Grey));
    }
    out.push(hdr_spans);

    out.push(build_border_line(&widths, "├", "┼", "┤"));

    for row in &grid {
        let mut r_spans = vec![MixedTextContent::new("  │").color(Color::Grey)];
        for c in 0..vis_cols {
            let cell = &row[c];
            let padded = pad_cell(&cell.text, widths[c], numeric_cols[c]);
            r_spans.push(style_cell_span(format!(" {padded} "), cell, guard_cols[c]));
            r_spans.push(MixedTextContent::new("│").color(Color::Grey));
        }
        out.push(r_spans);
    }

    out.push(build_border_line(&widths, "└", "┴", "┘"));

    if row_total > visible_cap {
        let hidden = row_total - visible_cap;
        out.push(vec![MixedTextContent::new(format!(
            "  … {hidden} more row(s) omitted (showing {visible_cap}/{row_total}; /rows all or /export out.csv)"
        ))
        .color(Color::Grey)
        .italic()]);
    }

    (out, false)
}
