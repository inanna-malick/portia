//! Write-confirmation mutation diff cards and Markdown-light `<to_user>` prose paragraph blocks.

use super::sql_highlight::strip_wire_route_tags;
use iocraft::prelude::{Color, MixedTextContent, Weight};
use portia_rpc::{sanitize_terminal_single_line, sanitize_terminal_text};
use portia_sql::{AskUserReply, DriverObservation};

/// Build write-confirmation & SQL mutation diff lines for `Mode::Write` observations.
///
/// When an operator vetoes a proposed write after an earlier write already committed in the
/// active task (`has_committed_write_in_task == true`), `ABSTAIN` is sealed while `RESULT`
/// remains legal once verified (`automaton.rs`).
#[must_use]
pub fn build_write_confirm_card_lines(
    obs: &DriverObservation,
    has_committed_write_in_task: bool,
) -> Vec<Vec<MixedTextContent>> {
    let mut out = Vec::new();
    let op_label = obs.operation.map_or("WRITE", |op| op.as_str());

    match &obs.ask_reply {
        Some(AskUserReply::WriteVetoed) => {
            let seal_badge = if has_committed_write_in_task {
                "WRITE/ASK/ABSTAIN sealed · RESULT open"
            } else {
                "WRITE/ASK/RESULT sealed"
            };
            out.push(vec![
                MixedTextContent::new(format!("  ✗ {op_label} vetoed by operator"))
                    .color(Color::Red)
                    .weight(Weight::Bold),
                MixedTextContent::new(format!(
                    " · 0 rows modified · db v{} · {seal_badge}",
                    obs.db_version
                ))
                .color(Color::Yellow),
            ]);
            return out;
        }
        Some(AskUserReply::WriteRevised { operator_note }) => {
            let safe_note = sanitize_terminal_single_line(operator_note);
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
        Some(
            AskUserReply::PrematureNudge { .. }
            | AskUserReply::Clarification { .. }
            | AskUserReply::YieldedToUser,
        )
        | None => {}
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
            .map(|(tbl, ver)| format!("{}@v{ver}", sanitize_terminal_single_line(tbl.as_str())))
            .collect();
        out.push(vec![MixedTextContent::new(format!(
            "    versions: {}",
            bumps.join(", ")
        ))
        .color(Color::Grey)]);
    }

    out
}

/// Convert parsed [`portia_core::ResultPayload`] (or in-flight streaming `Mode::Result` text) into
/// styled paragraphs for native `iocraft` `MixedText(wrap: TextWrap::Wrap)` rendering.
#[must_use]
pub fn format_clean_result_blocks(
    result: Option<&portia_core::ResultPayload>,
    raw_payload: &str,
) -> Vec<Vec<MixedTextContent>> {
    if let Some(result) = result {
        return portia_rpc::format_result_lines(result)
            .into_iter()
            .map(|line| vec![MixedTextContent::new(line).color(Color::White)])
            .collect();
    }

    let cleaned = sanitize_terminal_text(&strip_wire_route_tags(raw_payload));
    format_user_prose_blocks(&cleaned, false)
}

/// Format multi-line Markdown-light `<to_user>` prose into styled `MixedTextContent` lines.
#[must_use]
pub fn format_user_prose_blocks(cleaned: &str, is_abstain: bool) -> Vec<Vec<MixedTextContent>> {
    let cleaned_safe = sanitize_terminal_text(cleaned);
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn write_veto_badge_distinguishes_zero_commit_vs_partial_commit_seal() {
        let obs = DriverObservation::ok_write_vetoed("ev-1", 1, BTreeMap::new(), None);
        let zero_commit_text: String = build_write_confirm_card_lines(&obs, false)[0]
            .iter()
            .map(|c| c.text.as_str())
            .collect();
        assert!(zero_commit_text.contains("WRITE/ASK/RESULT sealed"));

        let partial_commit_text: String = build_write_confirm_card_lines(&obs, true)[0]
            .iter()
            .map(|c| c.text.as_str())
            .collect();
        assert!(partial_commit_text.contains("WRITE/ASK/ABSTAIN sealed · RESULT open"));
        assert!(!partial_commit_text.contains("WRITE/ASK/RESULT sealed"));
    }
}
