//! Human-readable OODA turn transcript formatting for non-TUI REPL output.

use crate::driver::{AskInteractionMode, DriverObservation};
use crate::worker::SessionEvent;

/// Format completed [`SessionEvent`] turns as human-readable lines for non-TUI REPL output.
#[must_use]
pub fn format_human_readable_session_events(events: &[SessionEvent]) -> String {
    let mut lines = Vec::new();
    for ev in events {
        let route_name = ev
            .mode
            .route_tag()
            .open_tag()
            .trim_matches(|c| c == '<' || c == '>');
        let ask_mode_opt = (ev.mode == portia_core::Mode::Ask).then(|| {
            ev.ask_interaction_mode.clone().unwrap_or_else(|| {
                crate::driver::resolve_ask_interaction_mode(
                    &crate::driver::AskObservationState {
                        steward_ask_row_seen: false,
                        candidate_choices: &[],
                        read: crate::driver::ReadObservation::NoReadYet,
                    },
                    &ev.payload,
                )
            })
        });
        match &ask_mode_opt {
            Some(AskInteractionMode::ConversationalClarify) => lines.push(format!(
                "├─ [OODA: ORIENT] Mode: ASK · Chitchat (route: <{route_name}>)"
            )),
            Some(
                AskInteractionMode::StewardPermissionChoice { .. }
                | AskInteractionMode::MultiSelect { .. },
            ) => lines.push(format!(
                "├─ [OODA: ORIENT] Mode: ASK · Structured-GUI (route: <{route_name}>)"
            )),
            None => lines.push(format!(
                "├─ [OODA: ORIENT] Mode: {} (route: <{route_name}>)",
                ev.mode.as_str()
            )),
        }
        let clean_plan = ev.plan.trim();
        lines.push(format!(
            "├─ [OODA: DECIDE] Plan: {}",
            if clean_plan.is_empty() { "..." } else { clean_plan }
        ));
        match ev.mode {
            portia_core::Mode::Probe | portia_core::Mode::Read | portia_core::Mode::Write => {
                lines.push(format!("├─ [OODA: ACT -> sql] SQL {}:", ev.mode.as_str()));
                for pl_line in ev.payload.lines() {
                    lines.push(format!("│    sql> {pl_line}"));
                }
            }
            portia_core::Mode::Ask => {
                format_ask_event_lines(
                    &mut lines,
                    &ev.payload,
                    ask_mode_opt.unwrap_or(AskInteractionMode::ConversationalClarify),
                );
            }
            portia_core::Mode::Result => {
                lines.push("╰─ [OODA: RESULT -> to_user] Assistant:".to_string());
                for pl_line in ev.payload.lines() {
                    lines.push(format!("     {pl_line}"));
                }
            }
            portia_core::Mode::Abstain => {
                lines.push("╰─ [OODA: ABSTAIN -> to_user] Refusal:".to_string());
                for pl_line in ev.payload.lines() {
                    lines.push(format!("     {pl_line}"));
                }
            }
        }
        format_observation_lines(&mut lines, &ev.observation);
    }
    lines.join("\n")
}

fn format_ask_event_lines(lines: &mut Vec<String>, payload: &str, mode: AskInteractionMode) {
    match mode {
        AskInteractionMode::ConversationalClarify => {
            lines.push("╰─ [OODA: CHITCHAT -> to_user] Assistant:".to_string());
            for pl_line in crate::driver::format_ask_payload_for_display(payload).lines() {
                lines.push(format!("     {pl_line}"));
            }
        }
        AskInteractionMode::StewardPermissionChoice { question, choices } => {
            let has_lead = !question.trim().is_empty()
                && !question.trim().ends_with('?')
                && crate::driver::extract_ask_interaction_mode(&question).is_none();
            if has_lead {
                lines.push("├─ [OODA: CHAT -> STRUCTURED-GUI] Assistant:".to_string());
                for q_line in question.lines() {
                    lines.push(format!("│    {q_line}"));
                }
                lines.push("│    Steward Authorization (Select 1):".to_string());
            } else {
                lines.push(
                    "├─ [OODA: STRUCTURED-GUI -> to_user] Steward Authorization (Select 1):"
                        .to_string(),
                );
                for q_line in question.lines() {
                    lines.push(format!("│    {q_line}"));
                }
            }
            for opt in &choices {
                lines.push(format!("│      • {opt}"));
            }
        }
        AskInteractionMode::MultiSelect { question, choices } => {
            let has_lead = !question.trim().is_empty()
                && !question.trim().ends_with('?')
                && crate::driver::extract_ask_interaction_mode(&question).is_none();
            if has_lead {
                lines.push("├─ [OODA: CHAT -> STRUCTURED-GUI] Assistant:".to_string());
                for q_line in question.lines() {
                    lines.push(format!("│    {q_line}"));
                }
                lines.push(
                    "│    Select Candidate Row(s) (<Space> toggle, <Enter> submit):".to_string(),
                );
            } else {
                lines.push(
                    "├─ [OODA: STRUCTURED-GUI -> to_user] Candidate Disambiguation (Multi-Select):"
                        .to_string(),
                );
                for q_line in question.lines() {
                    lines.push(format!("│    {q_line}"));
                }
            }
            for opt in &choices {
                lines.push(format!("│      • {opt}"));
            }
        }
    }
}

fn format_observation_lines(lines: &mut Vec<String>, obs: &DriverObservation) {
    if !obs.ok {
        lines.push(format!(
            "├─ [OODA: OBSERVE <- SQLite Error]: {}",
            obs.error.as_deref().unwrap_or("unknown error")
        ));
    } else if obs.mode == portia_core::Mode::Ask {
        if obs.is_chat_continuation {
            lines.push(
                "├─ [OODA: COROUTINE CONTINUE] Proceeding to next OODA step...".to_string(),
            );
        } else if let Some(msg) = &obs.message {
            lines.push(format!("├─ [OODA: STEWARD REPLY] You: {msg}"));
        }
    } else if !obs.rows.is_empty() {
        lines.push(format!(
            "├─ [OODA: OBSERVE <- SQLite] {} row(s):",
            obs.rows.len()
        ));
        lines.push(format!("│    {}", obs.columns.join(" | ")));
        for row in obs.rows.iter().take(6) {
            let vals: Vec<String> = row.iter().map(ToString::to_string).collect();
            lines.push(format!("│    {}", vals.join(" | ")));
        }
        if obs.rows.len() > 6 {
            lines.push(format!("│    ... (+{} more rows)", obs.rows.len() - 6));
        }
    } else if obs.mode == portia_core::Mode::Write {
        lines.push(format!(
            "├─ [OODA: OBSERVE <- SQLite] Applied ({} row(s) updated)",
            obs.rows_affected
        ));
    } else if matches!(obs.mode, portia_core::Mode::Probe | portia_core::Mode::Read) {
        lines.push("├─ [OODA: OBSERVE <- SQLite] 0 rows".to_string());
    }
}
