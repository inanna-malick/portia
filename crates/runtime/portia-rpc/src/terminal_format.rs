//! Canonical terminal ANSI/CSI/OSC-52 control-sequence sanitizer (`G_Trust`), interactive
//! REPL/TUI slash-command grammar (`ReplCommand`), and dialect-neutral human-readable OODA turn
//! transcript formatter (`format_human_readable_session_events`).
//!
//! Shared across `portia-tui` and `portia-cli` (both `--features tui` and `--no-default-features`)
//! so untrusted database cells, column names, SQL errors, plans, and model payloads pass through
//! one single sanitized implementation (`0` shadow twins).

use portia_core::{FirstRowAbortReason, Mode, ReadCompleteness, ReadTruncationReason};
use portia_runtime::SessionEvent;
use portia_sql::{
    format_abstain_payload_for_display, format_ask_payload_for_display, AskInteractionMode,
    AskUserReply, DriverObservation, SqlStreamLimitHit,
};
use std::path::PathBuf;

/// Classify a [`DriverObservation`] into the total 4-state [`ReadCompleteness`] witness so a
/// `0`-row deadline or row-byte-budget abort never masquerades as a verified empty table.
#[must_use]
pub fn observation_read_completeness(obs: &DriverObservation) -> ReadCompleteness {
    match (std::num::NonZeroUsize::new(obs.rows.len()), &obs.execution_limit_hit) {
        (None, None) => ReadCompleteness::CompleteEmpty,
        (Some(count), None) => ReadCompleteness::CompleteRows { count },
        (None, Some(hit)) => {
            let reason = match *hit {
                SqlStreamLimitHit::MaxElapsed {
                    limit_ms,
                    elapsed_ms,
                } => FirstRowAbortReason::Deadline {
                    limit_ms,
                    elapsed_ms,
                },
                SqlStreamLimitHit::MaxBytes {
                    limit_bytes,
                    materialized_bytes,
                } => FirstRowAbortReason::RowByteBudget {
                    limit_bytes,
                    first_row_bytes: materialized_bytes,
                },
                SqlStreamLimitHit::MaxRows { .. } => FirstRowAbortReason::MaxRowsZero,
            };
            ReadCompleteness::AbortedBeforeFirstRow { reason }
        }
        (Some(returned), Some(hit)) => {
            let reason = match *hit {
                SqlStreamLimitHit::MaxRows { limit } => {
                    ReadTruncationReason::MaxRows { limit_rows: limit }
                }
                SqlStreamLimitHit::MaxBytes {
                    limit_bytes,
                    materialized_bytes,
                } => ReadTruncationReason::MaxBytes {
                    limit_bytes,
                    materialized_bytes,
                },
                SqlStreamLimitHit::MaxElapsed {
                    limit_ms,
                    elapsed_ms,
                } => ReadTruncationReason::MaxElapsed {
                    limit_ms,
                    elapsed_ms,
                },
            };
            ReadCompleteness::TruncatedAfterRows { returned, reason }
        }
    }
}

#[must_use]
pub fn format_first_row_abort_reason(reason: &FirstRowAbortReason) -> String {
    match reason {
        FirstRowAbortReason::Deadline {
            limit_ms,
            elapsed_ms,
        } => format!("deadline {limit_ms}ms exceeded at {elapsed_ms}ms"),
        FirstRowAbortReason::RowByteBudget {
            limit_bytes,
            first_row_bytes,
        } => format!("first row {first_row_bytes} bytes exceeded max_bytes={limit_bytes}"),
        FirstRowAbortReason::MaxRowsZero => "max_rows=0 budget".to_string(),
    }
}

#[must_use]
pub fn format_read_truncation_reason(reason: &ReadTruncationReason) -> String {
    match reason {
        ReadTruncationReason::MaxRows { limit_rows } => format!("max_rows={limit_rows}"),
        ReadTruncationReason::MaxBytes {
            limit_bytes,
            materialized_bytes,
        } => format!("max_bytes={limit_bytes} ({materialized_bytes} bytes)"),
        ReadTruncationReason::MaxElapsed {
            limit_ms,
            elapsed_ms,
        } => format!("max_elapsed={limit_ms}ms ({elapsed_ms}ms)"),
    }
}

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

/// Render the committed row set before its terminal summary in the CLI and TUI.
pub fn format_result_lines(result: &portia_sql::ResultPayload) -> Vec<String> {
    let mut lines = Vec::new();
    if let Ok(relation) = portia_sql::TypedRelation::try_from(result.rows.as_slice()) {
        if !relation.columns.is_empty() {
            lines.push(
                relation
                    .columns
                    .iter()
                    .map(|c| sanitize_terminal_single_line(c))
                    .collect::<Vec<_>>()
                    .join(" | "),
            );
            lines.extend(relation.rows.iter().map(|row| {
                row.iter()
                    .map(|v| sanitize_json_cell(&v.to_wire_value()))
                    .collect::<Vec<_>>()
                    .join(" | ")
            }));
        }
    }
    lines.extend(
        sanitize_terminal_text(&result.summary)
            .lines()
            .map(str::to_owned),
    );
    lines
}

/// Format completed [`SessionEvent`] turns as sanitized human-readable lines for REPL and inline output.
#[must_use]
pub fn format_human_readable_session_events(events: &[SessionEvent<DriverObservation>]) -> String {
    let mut lines = Vec::new();
    for ev in events {
        let route_name = ev
            .mode
            .route_tag()
            .open_tag()
            .trim_matches(|c| c == '<' || c == '>');
        let clean_payload = sanitize_terminal_text(&ev.payload);
        let clean_thinking = sanitize_terminal_text(ev.thinking.trim());
        for (line_index, line) in clean_thinking.lines().enumerate() {
            let prefix = if line_index == 0 { "├─ [OODA: ORIENT] Thinking: " } else { "│    " };
            lines.push(format!("{prefix}{line}"));
        }
        let ask_mode_opt = ev.ask_widget.clone().or_else(|| {
            (ev.mode == Mode::Ask).then_some(AskInteractionMode::ConversationalClarify)
        });
        match &ask_mode_opt {
            Some(AskInteractionMode::ConversationalClarify) if ev.mode == Mode::Ask => {
                lines.push(format!(
                    "├─ [OODA: DECIDE] Mode: Ask · Chitchat (route: <{route_name}>)"
                ));
            }
            Some(AskInteractionMode::WriteSqlConfirm { .. }) => {
                lines.push(format!(
                    "├─ [OODA: DECIDE] Mode: {} · Confirmed (route: <{route_name}>)",
                    ev.mode.as_str()
                ));
            }
            Some(AskInteractionMode::ConversationalClarify) | None => {
                lines.push(format!(
                    "├─ [OODA: DECIDE] Mode: {} (route: <{route_name}>)",
                    ev.mode.as_str()
                ));
            }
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
                lines.push("╰─ [OODA: Result -> result] Assistant:".to_string());
                if let portia_core::relay::TypedTurnAction::SubmitResult { payload, .. } = &ev.action {
                    lines.extend(
                        format_result_lines(payload)
                            .into_iter()
                            .map(|s| format!("     {s}")),
                    );
                }
            }
            Mode::Abstain => {
                lines.push("╰─ [OODA: Hold -> to_user] Refusal:".to_string());
                let disp = sanitize_terminal_text(&format_abstain_payload_for_display(&clean_payload));
                for pl_line in disp.lines() {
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
        AskInteractionMode::WriteSqlConfirm { sql } => {
            lines.push("├─ [OODA: WRITE CONFIRM] SQL:".to_string());
            for s_line in sanitize_terminal_text(&sql).lines() {
                lines.push(format!("│    sql> {s_line}"));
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
    } else if obs.mode == Mode::Ask {
        if obs.is_chat_continuation {
            lines.push("├─ [OODA: COROUTINE CONTINUE] Proceeding to next OODA step...".to_string());
        } else if let Some(msg) = &obs.message {
            lines.push(format!(
                "├─ [OODA: CONFIRM REPLY] You: {}",
                sanitize_terminal_text(msg)
            ));
        }
    } else if !obs.rows.is_empty() {
        match observation_read_completeness(obs) {
            ReadCompleteness::TruncatedAfterRows { returned, reason } => {
                lines.push(format!(
                    "├─ [OODA: OBSERVE <- DB TRUNCATED] {} row(s) shown — STREAM TRUNCATED at {} (result set incomplete):",
                    returned.get(),
                    format_read_truncation_reason(&reason)
                ));
            }
            _ => {
                lines.push(format!(
                    "├─ [OODA: OBSERVE <- DB] {} row(s):",
                    obs.rows.len()
                ));
            }
        }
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
        match &obs.ask_reply {
            Some(AskUserReply::WriteVetoed) => {
                lines.push(
                    "├─ [OODA: CONFIRM REPLY] Operator vetoed SQL write (0 row(s) updated)"
                        .to_string(),
                );
            }
            Some(AskUserReply::WriteRevised { operator_note }) => {
                lines.push(format!(
                    "├─ [OODA: CONFIRM REPLY] Revise note: {}",
                    sanitize_terminal_text(operator_note)
                ));
            }
            Some(
                AskUserReply::PrematureNudge { .. }
                | AskUserReply::Clarification { .. }
                | AskUserReply::YieldedToUser,
            )
            | None => {
                lines.push(format!(
                    "├─ [OODA: OBSERVE <- DB] Applied ({} row(s) updated)",
                    obs.rows_affected
                ));
            }
        }
    } else if matches!(obs.mode, Mode::Probe | Mode::Read) {
        match observation_read_completeness(obs) {
            ReadCompleteness::AbortedBeforeFirstRow { reason } => {
                lines.push(format!(
                    "├─ [OODA: OBSERVE <- ABORTED BEFORE ROW 0] Query aborted before row 0 ({}) — table emptiness NOT verified",
                    format_first_row_abort_reason(&reason)
                ));
            }
            _ => {
                lines.push("├─ [OODA: OBSERVE <- DB] 0 rows".to_string());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::domain::WriteConfirmState;
    use portia_core::relay::TypedTurnAction;
    use std::collections::BTreeMap;

    #[test]
    fn format_human_readable_session_events_unwraps_abstain_json_reason_and_strips_ansi() {
        let obs = DriverObservation::ok_terminal(
            "ev-abs",
            Mode::Abstain,
            1,
            BTreeMap::new(),
            None,
            WriteConfirmState::Ready,
        );
        let reason = r#"{"reason": "Blocked by \u001b[31mFK constraint\u001b[0m on child rows."}"#;
        let ev = SessionEvent {
            mode: Mode::Abstain,
            route: Mode::Abstain.route_tag(),
            thinking: String::new(),
            plan: "Refuse blocked delete.".to_string(),
            payload: reason.to_string(),
            action: TypedTurnAction::parse_for_mode(Mode::Abstain, reason).unwrap(),
            observation: obs,
            ask_widget: None,
        };
        let rendered = format_human_readable_session_events(&[ev]);
        assert!(rendered.contains("Blocked by FK constraint on child rows."));
        assert!(!rendered.contains(r#"{"reason""#));
        assert!(!rendered.contains('\x1b'));
    }
}
