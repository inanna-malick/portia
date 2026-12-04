//! Power-user OODA trace transcript builder (`SidebarMode::RawTokenTrace`) for [`super::LeftTranscriptPane`].

use super::result_table::render_observation_result_lines;
use super::sql_highlight::{
    build_write_confirm_card_lines, format_clean_result_blocks, format_user_prose_blocks,
    strip_wire_route_tags,
};
use super::{append_thinking_lines, normalize_plan_text, TranscriptLine};
use crate::state::{InteractionItem, TwoPaneTuiState};
use iocraft::prelude::{Color, MixedTextContent, Weight};
use portia_core::Mode;
use portia_rpc::{sanitize_terminal_single_line, sanitize_terminal_text};
use portia_sql::{
    format_abstain_payload_for_display, format_ask_payload_for_display, CoroutineStepEffect,
};

pub(super) fn build_ooda_trace_lines(
    state: &TwoPaneTuiState,
    inner_width: usize,
) -> Vec<TranscriptLine> {
    let scale = state.model_scale_spec();
    let sep_w = inner_width.saturating_sub(2).max(20);
    let safe_db = sanitize_terminal_single_line(&state.db_path);
    let mut out = vec![TranscriptLine::wrapped(vec![MixedTextContent::new(
        format!(
            "Database: {safe_db} | Model: {} ({})",
            scale.scale_badge,
            scale.format_architecture_summary()
        ),
    )])];
    if !state.tables.is_empty() {
        let tbl_summary: Vec<String> = state
            .tables
            .iter()
            .map(|t| {
                format!(
                    "{} ({} cols, {} rows)",
                    sanitize_terminal_single_line(&t.table_name),
                    t.columns.len(),
                    t.row_count
                )
            })
            .collect();
        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
            format!("Tables:   {}", tbl_summary.join(", ")),
        )]));
    }
    out.push(TranscriptLine::no_wrap(vec![MixedTextContent::new(
        "─".repeat(sep_w),
    )
    .color(Color::Grey)]));

    if state.interactions.is_empty() {
        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
            "Ready — ask a question in English or type /help (/x, /rows, /export, /status, /trace).",
        )
        .color(Color::Grey)]));
        return out;
    }

    let mut has_committed_write_in_task = false;
    for item in &state.interactions {
        match item {
            InteractionItem::UserPrompt { user_text, .. } => {
                has_committed_write_in_task = false;
                let safe_user = sanitize_terminal_text(user_text);
                out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                    "┌─ [OODA: INQUIRE] You:",
                )
                .color(Color::Cyan)
                .weight(Weight::Bold)]));
                out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                    format!("│    {safe_user}"),
                )
                .color(Color::White)]));
                out.push(TranscriptLine::blank());
            }
            InteractionItem::AssistantTurn {
                turn_index,
                mode,
                thinking,
                plan,
                payload,
                result,
                ..
            } => {
                append_thinking_lines(&mut out, "├─ [OODA: ORIENT] Thinking: ", thinking);
                if state.undecided_turn == Some(*turn_index) {
                    continue;
                }
                let route_name = mode
                    .route_tag()
                    .open_tag()
                    .trim_matches(|c| c == '<' || c == '>');
                let step_effect = state.classify_coroutine_step_effect(*turn_index, *mode, payload);
                let (orient_txt, orient_col) = match (*mode, &step_effect) {
                    (Mode::Write, CoroutineStepEffect::SuspendForGuiChoice { .. }) => (
                        format!(
                            "├─ [OODA: DECIDE] Mode: Write · Confirm Breakpoint (route: <{route_name}>)"
                        ),
                        Color::Yellow,
                    ),
                    (Mode::Ask, _) => (
                        format!("├─ [OODA: DECIDE] Mode: Ask (route: <{route_name}>)"),
                        Color::Cyan,
                    ),
                    (
                        Mode::Probe | Mode::Read | Mode::Write | Mode::Result | Mode::Abstain,
                        CoroutineStepEffect::AutoContinueDb
                        | CoroutineStepEffect::YieldToPrompt
                        | CoroutineStepEffect::SuspendForGuiChoice { .. },
                    ) => (
                        format!(
                            "├─ [OODA: DECIDE] Mode: {} (route: <{route_name}>)",
                            mode.as_str()
                        ),
                        Color::Magenta,
                    ),
                };
                out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                    orient_txt,
                )
                .color(orient_col)
                .weight(Weight::Bold)]));

                let clean_plan = normalize_plan_text(plan);
                out.push(TranscriptLine::wrapped(vec![
                    MixedTextContent::new("├─ [OODA: DECIDE] Plan: ")
                        .color(Color::Cyan)
                        .weight(Weight::Bold),
                    MixedTextContent::new(clean_plan)
                        .color(Color::White)
                        .italic(),
                ]));

                if !payload.is_empty() || result.is_some() {
                    render_trace_payload(*mode, payload, result.as_ref(), &step_effect, &mut out);
                }
                out.push(TranscriptLine::blank());
            }
            InteractionItem::Observation { observation, .. } => {
                if !observation.ok {
                    out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                        "├─ [OODA: OBSERVE <- SQL Error]:",
                    )
                    .color(Color::Red)
                    .weight(Weight::Bold)]));
                    if let Some(err) = &observation.error {
                        let safe_err = sanitize_terminal_text(err);
                        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                            format!("│    {safe_err}"),
                        )
                        .color(Color::White)]));
                    }
                } else if observation.mode == Mode::Ask {
                    if let Some(msg) = &observation.message {
                        let safe_msg = sanitize_terminal_text(msg);
                        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                            "├─ [OODA: CLARIFICATION REPLY] You:",
                        )
                        .color(Color::Cyan)
                        .weight(Weight::Bold)]));
                        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                            format!("│    {safe_msg}"),
                        )
                        .color(Color::White)]));
                    }
                } else if !observation.rows.is_empty() {
                    let (tbl_lines, wrap_tbl) = render_observation_result_lines(
                        observation,
                        inner_width,
                        state.expanded_display,
                        state.row_display_limit,
                    );
                    for line in tbl_lines {
                        out.push(TranscriptLine {
                            contents: line,
                            wrap: wrap_tbl,
                        });
                    }
                } else if observation.mode == Mode::Write {
                    for line in
                        build_write_confirm_card_lines(observation, has_committed_write_in_task)
                    {
                        out.push(TranscriptLine::wrapped(line));
                    }
                } else if matches!(observation.mode, Mode::Read | Mode::Probe) {
                    match portia_rpc::observation_read_completeness(observation) {
                        portia_core::ReadCompleteness::AbortedBeforeFirstRow { reason } => {
                            out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                                format!(
                                    "├─ [OODA: OBSERVE <- ABORTED BEFORE ROW 0] Query aborted before row 0 ({}) — table emptiness NOT verified",
                                    portia_rpc::format_first_row_abort_reason(&reason)
                                ),
                            )
                            .color(Color::Red)
                            .weight(Weight::Bold)]));
                        }
                        _ => {
                            out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                                "├─ [OODA: OBSERVE <- DB] 0 rows",
                            )
                            .color(Color::Grey)]));
                        }
                    }
                }
                if observation.mode == Mode::Write
                    && observation.ok
                    && observation.rows_affected > 0
                {
                    has_committed_write_in_task = true;
                }
                out.push(TranscriptLine::blank());
            }
            InteractionItem::HarnessNote { title, detail } => {
                let safe_title = sanitize_terminal_single_line(title);
                let safe_detail = sanitize_terminal_text(detail);
                out.push(TranscriptLine::wrapped(vec![
                    MixedTextContent::new(format!("├─ [HARNESS: {safe_title}]"))
                        .color(Color::Yellow)
                        .weight(Weight::Bold),
                    MixedTextContent::new(format!(" {safe_detail}")).color(Color::Grey),
                ]));
                out.push(TranscriptLine::blank());
            }
        }
    }
    out
}

fn render_trace_payload(
    mode: Mode,
    payload: &str,
    result: Option<&portia_sql::ResultPayload>,
    step_effect: &CoroutineStepEffect,
    out: &mut Vec<TranscriptLine>,
) {
    match mode {
        Mode::Probe | Mode::Read | Mode::Write => {
            out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                format!("├─ [OODA: ACT -> sql] SQL {}:", mode.as_str()),
            )
            .color(Color::Yellow)
            .weight(Weight::Bold)]));
            let safe_sql = sanitize_terminal_text(&strip_wire_route_tags(payload));
            for pl_line in safe_sql.lines() {
                out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                    format!("│    sql> {pl_line}"),
                )
                .color(Color::Yellow)]));
            }
            if matches!(step_effect, CoroutineStepEffect::SuspendForGuiChoice { .. }) {
                out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                    "│    ⛨ Out-of-Context Write Confirmation (ALLOW | DENY | REVISE)",
                )
                .color(Color::Cyan)]));
            }
        }
        Mode::Ask => {
            out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                "╰─ [OODA: Ask -> to_user] Assistant:",
            )
            .color(Color::Green)
            .weight(Weight::Bold)]));
            let formatted_ask = strip_wire_route_tags(&format_ask_payload_for_display(payload));
            for block in format_user_prose_blocks(&formatted_ask, false) {
                out.push(TranscriptLine::wrapped(block));
            }
        }
        Mode::Result => {
            out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                "╰─ [OODA: Result -> result] Assistant:",
            )
            .color(Color::Green)
            .weight(Weight::Bold)]));
            for block in format_clean_result_blocks(result, payload) {
                out.push(TranscriptLine::wrapped(block));
            }
        }
        Mode::Abstain => {
            out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                "╰─ [OODA: Hold -> to_user] Refusal:",
            )
            .color(Color::Red)
            .weight(Weight::Bold)]));
            let clean_abs = strip_wire_route_tags(payload);
            let formatted_abs =
                strip_wire_route_tags(&format_abstain_payload_for_display(&clean_abs));
            for block in format_user_prose_blocks(&formatted_abs, true) {
                out.push(TranscriptLine::wrapped(block));
            }
        }
    }
}
