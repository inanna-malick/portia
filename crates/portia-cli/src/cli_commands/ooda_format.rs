//! Human-readable OODA turn transcript formatting for non-TUI REPL output.
//!
//! Sanitizes untrusted database cells, column names, errors, plans, and model payloads (`G_Trust`)
//! by stripping ESC (`\x1b`), C0 `< 0x20` (preserving `\n` and `\t`), DEL (`\x7f`), and C1
//! control characters (`\u{0080}..=\u{009f}`) so hostile rows cannot inject OSC-52 / CSI sequences.

use crate::driver::{AskInteractionMode, DriverObservation};
use crate::worker::SessionEvent;

/// Strip terminal escape sequences (CSI/OSC) and control characters (`\x1b`, C0 `< 0x20` except
/// `\n`/`\t`, `\x7f`, and C1 `\u{0080}..=\u{009f}`) from untrusted text before terminal rendering.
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

fn sanitize_json_cell(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::String(s) => {
            serde_json::Value::String(sanitize_terminal_text(s)).to_string()
        }
        _ => sanitize_terminal_text(&val.to_string()),
    }
}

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
        let clean_payload = sanitize_terminal_text(&ev.payload);
        let ask_mode_opt = (ev.mode == portia_core::Mode::Ask).then(|| {
            ev.ask_widget.clone().unwrap_or_else(|| {
                crate::driver::resolve_ask_interaction_mode(
                    &crate::driver::AskObservationState {
                        steward_ask_row_seen: false,
                        candidate_choices: &[],
                        read: crate::driver::ReadObservation::NoReadYet,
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
            if clean_plan.is_empty() { "..." } else { &clean_plan }
        ));
        match ev.mode {
            portia_core::Mode::Probe | portia_core::Mode::Read | portia_core::Mode::Write => {
                lines.push(format!("├─ [OODA: ACT -> sql] SQL {}:", ev.mode.as_str()));
                for pl_line in clean_payload.lines() {
                    lines.push(format!("│    sql> {pl_line}"));
                }
            }
            portia_core::Mode::Ask => {
                format_ask_event_lines(
                    &mut lines,
                    &clean_payload,
                    ask_mode_opt.unwrap_or(AskInteractionMode::ConversationalClarify),
                );
            }
            portia_core::Mode::Result => {
                lines.push("╰─ [OODA: RESULT -> to_user] Assistant:".to_string());
                for pl_line in clean_payload.lines() {
                    lines.push(format!("     {pl_line}"));
                }
            }
            portia_core::Mode::Abstain => {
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
            let disp = sanitize_terminal_text(&crate::driver::format_ask_payload_for_display(payload));
            for pl_line in disp.lines() {
                lines.push(format!("     {pl_line}"));
            }
        }
        AskInteractionMode::StewardPermissionChoice { question, choices } => {
            let clean_q = sanitize_terminal_text(&question);
            let has_lead = !clean_q.trim().is_empty()
                && !clean_q.trim().ends_with('?')
                && crate::driver::extract_ask_interaction_mode(&clean_q).is_none();
            if has_lead {
                lines.push("├─ [OODA: CHAT -> STRUCTURED-GUI] Assistant:".to_string());
                for q_line in clean_q.lines() {
                    lines.push(format!("│    {q_line}"));
                }
                lines.push("│    Write Confirmation (Select 1):".to_string());
            } else {
                lines.push(
                    "├─ [OODA: STRUCTURED-GUI -> to_user] Write Confirmation (Select 1):"
                        .to_string(),
                );
                for q_line in clean_q.lines() {
                    lines.push(format!("│    {q_line}"));
                }
            }
            for opt in &choices {
                lines.push(format!("│      • {}", sanitize_terminal_text(opt)));
            }
        }
        AskInteractionMode::MultiSelect { question, choices } => {
            let clean_q = sanitize_terminal_text(&question);
            let has_lead = !clean_q.trim().is_empty()
                && !clean_q.trim().ends_with('?')
                && crate::driver::extract_ask_interaction_mode(&clean_q).is_none();
            if has_lead {
                lines.push("├─ [OODA: CHAT -> STRUCTURED-GUI] Assistant:".to_string());
                for q_line in clean_q.lines() {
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
                for q_line in clean_q.lines() {
                    lines.push(format!("│    {q_line}"));
                }
            }
            for opt in &choices {
                lines.push(format!("│      • {}", sanitize_terminal_text(opt)));
            }
        }
    }
}

fn format_observation_lines(lines: &mut Vec<String>, obs: &DriverObservation) {
    if !obs.ok {
        lines.push(format!(
            "├─ [OODA: OBSERVE <- SQL Error]: {}",
            sanitize_terminal_text(obs.error.as_deref().unwrap_or("unknown error"))
        ));
    } else if obs.mode == portia_core::Mode::Ask {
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
            "├─ [OODA: OBSERVE <- SQLite] {} row(s):",
            obs.rows.len()
        ));
        let clean_cols: Vec<String> = obs.columns.iter().map(|c| sanitize_terminal_text(c)).collect();
        lines.push(format!("│    {}", clean_cols.join(" | ")));
        for row in obs.rows.iter().take(6) {
            let vals: Vec<String> = row.iter().map(sanitize_json_cell).collect();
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
