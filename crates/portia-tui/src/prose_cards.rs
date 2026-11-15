//! Write-confirmation mutation diff cards and Markdown-light `<to_user>` prose paragraph blocks.

use super::sql_highlight::strip_wire_route_tags;
use iocraft::prelude::{Color, MixedTextContent, Weight};
use portia_sql::{AskUserReply, DriverObservation};

/// Build write-confirmation & SQL mutation diff lines for `Mode::Write` observations.
#[must_use]
pub fn build_write_confirm_card_lines(obs: &DriverObservation) -> Vec<Vec<MixedTextContent>> {
    let mut out = Vec::new();
    let op_label = obs.operation.map_or("WRITE", |op| op.as_str());

    match &obs.ask_reply {
        Some(AskUserReply::WriteVetoed) => {
            out.push(vec![
                MixedTextContent::new(format!("  ✗ {op_label} vetoed by operator"))
                    .color(Color::Red)
                    .weight(Weight::Bold),
                MixedTextContent::new(format!(
                    " · 0 rows modified · db v{} · WRITE/ASK/RESULT sealed",
                    obs.db_version
                ))
                .color(Color::Yellow),
            ]);
            return out;
        }
        Some(AskUserReply::WriteRevised { operator_note }) => {
            let safe_note = portia_rpc::sanitize_terminal_single_line(operator_note);
            out.push(vec![
                MixedTextContent::new(format!("  ↻ {op_label} revision requested"))
                    .color(Color::Yellow)
                    .weight(Weight::Bold),
                MixedTextContent::new(format!(
                    " · 0 rows modified · db v{} · note: {safe_note}",
                    obs.db_version
                ))
                .color(Color::White),
            ]);
            return out;
        }
        Some(AskUserReply::Clarification { .. }) | None => {}
    }

    let row_noun = if obs.rows_affected == 1 {
        "row"
    } else {
        "rows"
    };

    out.push(vec![
        MixedTextContent::new(format!("  ✓ {op_label} applied"))
            .color(Color::Green)
            .weight(Weight::Bold),
        MixedTextContent::new(format!(
            " · {} {row_noun} affected · db v{}",
            obs.rows_affected, obs.db_version
        ))
        .color(Color::White),
    ]);

    if !obs.table_versions.is_empty() {
        let bumps: Vec<String> = obs
            .table_versions
            .iter()
            .map(|(tbl, ver)| {
                format!(
                    "{}@v{ver}",
                    portia_rpc::sanitize_terminal_single_line(tbl.as_str())
                )
            })
            .collect();
        out.push(vec![MixedTextContent::new(format!(
            "    versions: {}",
            bumps.join(", ")
        ))
        .color(Color::Grey)]);
    }

    out
}

/// Convert `<to_user>` prose or single-line JSON `Mode::Result` output into styled paragraphs for
/// native `iocraft` `MixedText(wrap: TextWrap::Wrap)` rendering.
#[must_use]
pub fn format_clean_result_blocks(raw_payload: &str) -> Vec<Vec<MixedTextContent>> {
    let cleaned =
        super::result_cards::strip_terminal_control_chars(&strip_wire_route_tags(raw_payload));
    if cleaned.is_empty() {
        return Vec::new();
    }

    if cleaned.starts_with('{') && cleaned.ends_with('}') && !cleaned.contains('\n') {
        if let Ok(serde_json::Value::Object(map)) =
            serde_json::from_str::<serde_json::Value>(&cleaned)
        {
            if !map.is_empty() {
                return map
                    .into_iter()
                    .map(|(k, v)| {
                        let v_txt = match v {
                            serde_json::Value::String(s) => s,
                            serde_json::Value::Null
                            | serde_json::Value::Bool(_)
                            | serde_json::Value::Number(_)
                            | serde_json::Value::Array(_)
                            | serde_json::Value::Object(_) => v.to_string(),
                        };
                        vec![
                            MixedTextContent::new(format!("  {k}: "))
                                .color(Color::Cyan)
                                .weight(Weight::Bold),
                            MixedTextContent::new(v_txt).color(Color::White),
                        ]
                    })
                    .collect();
            }
        }
    }

    format_user_prose_blocks(&cleaned, false)
}

/// Format multi-line Markdown-light `<to_user>` prose into styled `MixedTextContent` lines.
#[must_use]
pub fn format_user_prose_blocks(cleaned: &str, is_abstain: bool) -> Vec<Vec<MixedTextContent>> {
    let cleaned_safe = super::result_cards::strip_terminal_control_chars(cleaned);
    let mut out = Vec::new();
    let default_color = if is_abstain {
        Color::Yellow
    } else {
        Color::White
    };

    for raw_line in cleaned_safe.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            out.push(vec![MixedTextContent::new("")]);
            continue;
        }
        if let Some(heading) = trimmed
            .strip_prefix("### ")
            .or_else(|| trimmed.strip_prefix("## "))
            .or_else(|| trimmed.strip_prefix("# "))
        {
            out.push(vec![MixedTextContent::new(format!("  {}", heading.trim()))
                .color(Color::Cyan)
                .weight(Weight::Bold)]);
        } else if let Some(bullet) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("• "))
        {
            out.push(vec![
                MixedTextContent::new("  • ").color(Color::Cyan),
                MixedTextContent::new(bullet.trim()).color(default_color),
            ]);
        } else {
            out.push(vec![
                MixedTextContent::new(format!("  {trimmed}")).color(default_color)
            ]);
        }
    }
    out
}
