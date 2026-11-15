//! Canonical terminal ANSI/CSI/OSC-52 control-sequence sanitizer (`G_Trust`), interactive
//! REPL/TUI slash-command grammar (`ReplCommand`), and dialect-neutral human-readable OODA turn
//! transcript formatter (`format_human_readable_session_events`).
//!
//! Shared across `portia-tui` and `portia-cli` (both `--features tui` and `--no-default-features`)
//! so untrusted database cells, column names, SQL errors, plans, and model payloads pass through
//! one single sanitized implementation (`0` shadow twins).

use portia_core::Mode;
use portia_runtime::SessionEvent;
use portia_sql::{
    extract_ask_interaction_mode, format_ask_payload_for_display, resolve_ask_interaction_mode,
    AskInteractionMode, AskObservationState, DriverObservation, ReadObservation,
};
use std::path::PathBuf;

/// Strip terminal escape sequences (CSI `\x1b[...`, OSC `\x1b]...`, Fe `\x1b@..._\x5f`) and
/// C0 (`< 0x20` except `\n` and `\t`), DEL (`\x7f`), and C1 (`\u{0080}..=\u{009f}`) control
/// characters from untrusted text before terminal rendering.
#[must_use]
pub fn sanitize_terminal_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    let consume_csi = |it: &mut std::iter::Peekable<std::str::Chars<'_>>| {
        while it.peek().is_some_and(|&ch| ('\x20'..='\x3f').contains(&ch)) {
            it.next();
        }
        if it.peek().is_some_and(|&ch| ('\x40'..='\x7e').contains(&ch)) {
            it.next();
        }
    };
    let consume_osc = |it: &mut std::iter::Peekable<std::str::Chars<'_>>| {
        while let Some(&ch) = it.peek() {
            if ch == '\n' {
                break;
            }
            it.next();
            if ch == '\x07' || ch == '\u{009c}' {
                break;
            }
            if ch == '\x1b' && it.peek() == Some(&'\\') {
                it.next();
                break;
            }
        }
    };
    while let Some(c) = chars.next() {
        match c {
            '\x1b' => match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    consume_csi(&mut chars);
                }
                Some(']') => {
                    chars.next();
                    consume_osc(&mut chars);
                }
                Some(fe) if ('\x40'..='\x5f').contains(&fe) => {
                    chars.next();
                }
                _ => {}
            },
            '\u{009b}' => consume_csi(&mut chars),
            '\u{009d}' => consume_osc(&mut chars),
            '\n' | '\t' => out.push(c),
            _ if (c as u32) < 0x20 || c == '\x7f' || ('\u{0080}'..='\u{009f}').contains(&c) => {}
            _ => out.push(c),
        }
    }
    out
}

/// Sanitize `raw` via [`sanitize_terminal_text`] and collapse `\n`/`\r`/`\t` runs to single spaces.
#[must_use]
pub fn sanitize_terminal_single_line(raw: &str) -> String {
    let stripped = sanitize_terminal_text(raw);
    let mut out = String::with_capacity(stripped.len());
    let mut prev_ws = false;
    for ch in stripped.chars() {
        if matches!(ch, '\n' | '\r' | '\t') {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            prev_ws = false;
            out.push(ch);
        }
    }
    out
}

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

fn sanitize_json_cell(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::String(s) => {
            serde_json::Value::String(sanitize_terminal_text(s)).to_string()
        }
        serde_json::Value::Null
        | serde_json::Value::Bool(_)
        | serde_json::Value::Number(_)
        | serde_json::Value::Array(_)
        | serde_json::Value::Object(_) => sanitize_terminal_text(&val.to_string()),
    }
}

/// Format completed [`SessionEvent`] turns as sanitized human-readable lines for REPL and inline output.
#[must_use]
pub fn format_human_readable_session_events(
    events: &[SessionEvent<DriverObservation>],
) -> String {
    let mut lines = Vec::new();
    for ev in events {
        let route_name = ev
            .mode
            .route_tag()
            .open_tag()
            .trim_matches(|c| c == '<' || c == '>');
        let clean_payload = sanitize_terminal_text(&ev.payload);
        let ask_mode_opt = (ev.mode == Mode::Ask).then(|| {
            ev.ask_widget.clone().unwrap_or_else(|| {
                resolve_ask_interaction_mode(
                    &AskObservationState {
                        steward_ask_row_seen: false,
                        candidate_choices: &[],
                        read: ReadObservation::NoReadYet,
                    },
                    &clean_payload,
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
        let clean_plan = sanitize_terminal_text(ev.plan.trim());
        lines.push(format!(
            "├─ [OODA: DECIDE] Plan: {}",
            if clean_plan.is_empty() {
                "..."
            } else {
                &clean_plan
            }
        ));
        match ev.mode {
            Mode::Probe | Mode::Read | Mode::Write => {
                lines.push(format!("├─ [OODA: ACT -> sql] SQL {}:", ev.mode.as_str()));
                for pl_line in clean_payload.lines() {
                    lines.push(format!("│    sql> {pl_line}"));
                }
            }
            Mode::Ask => {
                format_ask_event_lines(
                    &mut lines,
                    &clean_payload,
                    ask_mode_opt.unwrap_or(AskInteractionMode::ConversationalClarify),
                );
            }
            Mode::Result => {
                lines.push("╰─ [OODA: RESULT -> to_user] Assistant:".to_string());
                for pl_line in clean_payload.lines() {
                    lines.push(format!("     {pl_line}"));
                }
            }
            Mode::Abstain => {
                lines.push("╰─ [OODA: ABSTAIN -> to_user] Refusal:".to_string());
                for pl_line in clean_payload.lines() {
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
            let disp = sanitize_terminal_text(&format_ask_payload_for_display(payload));
            for pl_line in disp.lines() {
                lines.push(format!("     {pl_line}"));
            }
        }
        AskInteractionMode::StewardPermissionChoice { question, choices } => {
            push_structured_ask_lines(
                lines,
                &question,
                &choices,
                "├─ [OODA: STRUCTURED-GUI -> to_user] Write Confirmation (Select 1):",
                "│    Write Confirmation (Select 1):",
            );
        }
        AskInteractionMode::MultiSelect { question, choices } => {
            push_structured_ask_lines(
                lines,
                &question,
                &choices,
                "├─ [OODA: STRUCTURED-GUI -> to_user] Candidate Disambiguation (Multi-Select):",
                "│    Select Candidate Row(s) (<Space> toggle, <Enter> submit):",
            );
        }
    }
}

fn push_structured_ask_lines(
    lines: &mut Vec<String>,
    question: &str,
    choices: &[String],
    direct_banner: &str,
    lead_banner: &str,
) {
    let clean_q = sanitize_terminal_text(question);
    let has_lead = !clean_q.trim().is_empty()
        && !clean_q.trim().ends_with('?')
        && extract_ask_interaction_mode(&clean_q).is_none();
    if has_lead {
        lines.push("├─ [OODA: CHAT -> STRUCTURED-GUI] Assistant:".to_string());
        for q_line in clean_q.lines() {
            lines.push(format!("│    {q_line}"));
        }
        lines.push(lead_banner.to_string());
    } else {
        lines.push(direct_banner.to_string());
        for q_line in clean_q.lines() {
            lines.push(format!("│    {q_line}"));
        }
    }
    for opt in choices {
        lines.push(format!("│      • {}", sanitize_terminal_text(opt)));
    }
}

fn format_observation_lines(lines: &mut Vec<String>, obs: &DriverObservation) {
    if !obs.ok {
        lines.push(format!(
            "├─ [OODA: OBSERVE <- SQL Error]: {}",
            sanitize_terminal_text(obs.error.as_deref().unwrap_or("unknown error"))
        ));
    } else if obs.mode == Mode::Ask {
        if obs.is_chat_continuation {
            lines.push(
                "├─ [OODA: COROUTINE CONTINUE] Proceeding to next OODA step...".to_string(),
            );
        } else if let Some(msg) = &obs.message {
            lines.push(format!(
                "├─ [OODA: CONFIRM REPLY] You: {}",
                sanitize_terminal_text(msg)
            ));
        }
    } else if !obs.rows.is_empty() {
        lines.push(format!(
            "├─ [OODA: OBSERVE <- DB] {} row(s):",
            obs.rows.len()
        ));
        let clean_cols: Vec<String> = obs
            .columns
            .iter()
            .map(|c| sanitize_terminal_text(c))
            .collect();
        lines.push(format!("│    {}", clean_cols.join(" | ")));
        for row in obs.rows.iter().take(6) {
            let vals: Vec<String> = row.iter().map(sanitize_json_cell).collect();
            lines.push(format!("│    {}", vals.join(" | ")));
        }
        if obs.rows.len() > 6 {
            lines.push(format!("│    ... (+{} more rows)", obs.rows.len() - 6));
        }
    } else if obs.mode == Mode::Write {
        lines.push(format!(
            "├─ [OODA: OBSERVE <- DB] Applied ({} row(s) updated)",
            obs.rows_affected
        ));
    } else if matches!(obs.mode, Mode::Probe | Mode::Read) {
        lines.push("├─ [OODA: OBSERVE <- DB] 0 rows".to_string());
    }
}
