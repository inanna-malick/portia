//! Interactive REPL/TUI slash-command grammar (`ReplCommand`) and human-readable OODA turn
//! transcript formatter (`format_human_readable_session_events`).

use super::session_runner::SessionEvent;
use portia_core::Mode;
use portia_sql::{
    extract_ask_interaction_mode, format_ask_payload_for_display, resolve_ask_interaction_mode,
    AskInteractionMode, AskObservationState, DriverObservation, ReadObservation,
};
use std::path::PathBuf;

/// Shared interactive command grammar for `portia-cli repl` and `portia-cli tui`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplCommand {
    Empty,
    Quit,
    Help,
    Reset,
    Tokens,
    DebugSidebar,
    TuiSnapshot,
    Status,
    ToggleExpandedDisplay,
    SetRowLimit(String),
    ExportResults(PathBuf),
    TaskPrompt(String),
}

/// Parse a raw interactive input line into a structured [`ReplCommand`].
#[must_use]
pub fn parse_repl_command(line: &str) -> ReplCommand {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return ReplCommand::Empty;
    }
    if trimmed.eq_ignore_ascii_case("/rows") {
        return ReplCommand::SetRowLimit(String::new());
    }
    if let Some(rest) = trimmed
        .strip_prefix("/rows ")
        .or_else(|| trimmed.strip_prefix("/rows\t"))
    {
        return ReplCommand::SetRowLimit(rest.trim().to_string());
    }
    if trimmed.eq_ignore_ascii_case("/export") {
        return ReplCommand::ExportResults(PathBuf::new());
    }
    if let Some(rest) = trimmed
        .strip_prefix("/export ")
        .or_else(|| trimmed.strip_prefix("/export\t"))
    {
        return ReplCommand::ExportResults(PathBuf::from(rest.trim()));
    }
    match trimmed {
        "quit" | "exit" | "\\q" | "/quit" | "/exit" => ReplCommand::Quit,
        "help" | "/help" | "?" => ReplCommand::Help,
        "reset" | "/reset" | "clear" | "/clear" => ReplCommand::Reset,
        "tokens" | "/tokens" => ReplCommand::Tokens,
        "trace" | "/trace" | "debug" | "/debug" | "sidebar" | "/sidebar" => {
            ReplCommand::DebugSidebar
        }
        "status" | "/status" => ReplCommand::Status,
        "/x" | "\\x" => ReplCommand::ToggleExpandedDisplay,
        "tui" | "/tui" => ReplCommand::TuiSnapshot,
        other => ReplCommand::TaskPrompt(other.to_string()),
    }
}

/// Format completed [`SessionEvent`] turns as human-readable lines for inline scrollback and REPL output.
#[must_use]
pub fn format_human_readable_session_events(events: &[SessionEvent]) -> String {
    let mut lines = Vec::new();
    for ev in events {
        let route_name = ev
            .mode
            .route_tag()
            .open_tag()
            .trim_matches(|c| c == '<' || c == '>');
        let ask_mode_opt = (ev.mode == Mode::Ask).then(|| {
            ev.ask_widget.clone().unwrap_or_else(|| {
                resolve_ask_interaction_mode(
                    &AskObservationState {
                        steward_ask_row_seen: false,
                        candidate_choices: &[],
                        read: ReadObservation::NoReadYet,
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
            if clean_plan.is_empty() {
                "..."
            } else {
                clean_plan
            }
        ));
        match ev.mode {
            Mode::Probe | Mode::Read | Mode::Write => {
                lines.push(format!("├─ [OODA: ACT -> sql] SQL {}:", ev.mode.as_str()));
                for pl_line in ev.payload.lines() {
                    lines.push(format!("│    sql> {pl_line}"));
                }
            }
            Mode::Ask => {
                format_ask_event_lines(
                    &mut lines,
                    &ev.payload,
                    ask_mode_opt.unwrap_or(AskInteractionMode::ConversationalClarify),
                );
            }
            Mode::Result => {
                lines.push("╰─ [OODA: RESULT -> to_user] Assistant:".to_string());
                for pl_line in ev.payload.lines() {
                    lines.push(format!("     {pl_line}"));
                }
            }
            Mode::Abstain => {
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
            for pl_line in format_ask_payload_for_display(payload).lines() {
                lines.push(format!("     {pl_line}"));
            }
        }
        AskInteractionMode::StewardPermissionChoice { question, choices } => {
            let has_lead = !question.trim().is_empty()
                && !question.trim().ends_with('?')
                && extract_ask_interaction_mode(&question).is_none();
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
                && extract_ask_interaction_mode(&question).is_none();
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
            "├─ [OODA: OBSERVE <- SQL Error]: {}",
            obs.error.as_deref().unwrap_or("unknown error")
        ));
    } else if obs.mode == Mode::Ask {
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
    } else if obs.mode == Mode::Write {
        lines.push(format!(
            "├─ [OODA: OBSERVE <- SQLite] Applied ({} row(s) updated)",
            obs.rows_affected
        ));
    } else if matches!(obs.mode, Mode::Probe | Mode::Read) {
        lines.push("├─ [OODA: OBSERVE <- SQLite] 0 rows".to_string());
    }
}
