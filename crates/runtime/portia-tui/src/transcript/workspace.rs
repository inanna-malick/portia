//! Clean `Workspace` transcript line builder (`SidebarMode::Hidden`) for [`super::LeftTranscriptPane`].

use super::result_table::render_observation_result_lines;
use super::sql_highlight::{
    build_write_confirm_card_lines, format_clean_result_blocks, format_user_prose_blocks,
    highlight_sql_mixed_lines, strip_wire_route_tags,
};
use super::{append_thinking_lines, normalize_plan_text, TranscriptLine};
use crate::app::chrome::db_basename;
use crate::state::{InteractionItem, TwoPaneTuiState};
use iocraft::prelude::{Color, MixedTextContent, Weight};
use portia_core::Mode;
use portia_rpc::{sanitize_terminal_single_line, sanitize_terminal_text};
use portia_sql::{format_abstain_payload_for_display, format_ask_payload_for_display};

fn mode_pill(mode: Mode) -> (&'static str, Color) {
    match mode {
        Mode::Probe => ("[Probe]", Color::Cyan),
        Mode::Read => ("[Read]", Color::Cyan),
        Mode::Ask => ("[Ask]", Color::Magenta),
        Mode::Write => ("[Write]", Color::Yellow),
        Mode::Result => ("[Result]", Color::Green),
        Mode::Abstain => ("[Hold]", Color::Red),
    }
}

pub(super) fn build_clean_workspace_lines(
    state: &TwoPaneTuiState,
    inner_width: usize,
) -> Vec<TranscriptLine> {
    let mut out = Vec::new();
    let sep_w = inner_width.saturating_sub(2).max(20);
    let base = sanitize_terminal_single_line(db_basename(&state.db_path));
    let safe_cart = sanitize_terminal_single_line(&state.cartridge_label);
    let scale = state.model_scale_spec();

    if state.interactions.is_empty() {
        out.push(TranscriptLine::wrapped(vec![
            MixedTextContent::new(format!("Connected to {base}"))
                .color(Color::White)
                .weight(Weight::Bold),
            MixedTextContent::new(format!(" · {} table(s) loaded", state.tables.len()))
                .color(Color::Grey),
        ]));
        out.push(TranscriptLine::wrapped(vec![
            MixedTextContent::new("Model: ").color(Color::Grey),
            MixedTextContent::new(format!("{} ", scale.scale_badge))
                .color(Color::Magenta)
                .weight(Weight::Bold),
            MixedTextContent::new(format!(
                "({} · {}) · Cartridge: {safe_cart}",
                scale.canonical_family,
                scale.format_architecture_summary(),
            ))
            .color(Color::Grey),
        ]));
        if !state.tables.is_empty() {
            let summary: Vec<String> = state
                .tables
                .iter()
                .take(4)
                .map(|t| {
                    format!(
                        "{} ({})",
                        sanitize_terminal_single_line(&t.table_name),
                        t.row_count
                    )
                })
                .collect();
            out.push(TranscriptLine::wrapped(vec![
                MixedTextContent::new("Tables: ").color(Color::Grey),
                MixedTextContent::new(summary.join(", ")).color(Color::Grey),
            ]));
        }
        out.push(TranscriptLine::no_wrap(vec![MixedTextContent::new(
            "─".repeat(sep_w),
        )
        .color(Color::Grey)]));
        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
            "Ready — ask a question or give a task in English, or type /help (/x, /rows, /export, /status, /trace).",
        )
        .color(Color::Grey)]));
        return out;
    }

    let mut has_committed_write_in_task = false;
    for item in &state.interactions {
        match item {
            InteractionItem::UserPrompt { user_text, .. } => {
                has_committed_write_in_task = false;
                let cleaned_user = sanitize_terminal_text(&strip_wire_route_tags(user_text));
                out.push(TranscriptLine::wrapped(vec![
                    MixedTextContent::new("❯ ")
                        .color(Color::Cyan)
                        .weight(Weight::Bold),
                    MixedTextContent::new(cleaned_user)
                        .color(Color::White)
                        .weight(Weight::Bold),
                ]));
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
                append_thinking_lines(&mut out, "  Thinking: ", thinking);
                if state.undecided_turn == Some(*turn_index) {
                    continue;
                }
                let (pill, pill_color) = mode_pill(*mode);
                let normalized_plan = normalize_plan_text(plan);
                out.push(TranscriptLine::wrapped(vec![
                    MixedTextContent::new(format!("  {pill}"))
                        .color(pill_color)
                        .weight(Weight::Bold),
                    MixedTextContent::new(" Plan: ").color(Color::Grey),
                    MixedTextContent::new(normalized_plan)
                        .color(Color::Grey)
                        .italic(),
                ]));
                if !payload.trim().is_empty() || result.is_some() {
                    render_workspace_payload(*mode, payload, result.as_ref(), &mut out);
                }
                out.push(TranscriptLine::blank());
            }
            InteractionItem::Observation { observation, .. } => {
                render_workspace_observation(
                    state,
                    observation,
                    has_committed_write_in_task,
                    inner_width,
                    &mut out,
                );
                if observation.mode == Mode::Write
                    && observation.ok
                    && observation.rows_affected > 0
                {
                    has_committed_write_in_task = true;
                }
            }
            InteractionItem::HarnessNote { title, detail } => {
                let safe_title = sanitize_terminal_single_line(title);
                out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                    format!("  ℹ {safe_title}"),
                )
                .color(Color::Yellow)
                .weight(Weight::Bold)]));
                let safe_detail = sanitize_terminal_text(detail);
                for dl in safe_detail.lines().filter(|l| !l.trim().is_empty()) {
                    out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                        format!("    {}", dl.trim()),
                    )
                    .color(Color::Grey)]));
                }
                out.push(TranscriptLine::blank());
            }
        }
    }
    out
}

fn render_workspace_observation(
    state: &TwoPaneTuiState,
    observation: &portia_sql::DriverObservation,
    has_committed_write_in_task: bool,
    inner_width: usize,
    out: &mut Vec<TranscriptLine>,
) {
    if !observation.ok {
        let err_msg = sanitize_terminal_text(
            observation
                .error
                .as_deref()
                .unwrap_or("SQL execution failed"),
        );
        out.push(TranscriptLine::wrapped(vec![
            MixedTextContent::new("  ✗ Error: ")
                .color(Color::Red)
                .weight(Weight::Bold),
            MixedTextContent::new(err_msg).color(Color::White),
        ]));
    } else if observation.mode == Mode::Ask {
        if let Some(msg) = &observation.message {
            let safe_msg = sanitize_terminal_text(msg);
            out.push(TranscriptLine::wrapped(vec![
                MixedTextContent::new("  ↳ Reply: ").color(Color::Cyan),
                MixedTextContent::new(safe_msg)
                    .color(Color::White)
                    .weight(Weight::Bold),
            ]));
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
        for line in build_write_confirm_card_lines(observation, has_committed_write_in_task) {
            out.push(TranscriptLine::wrapped(line));
        }
    } else if matches!(observation.mode, Mode::Read | Mode::Probe) {
        match portia_rpc::observation_read_completeness(observation) {
            portia_core::ReadCompleteness::AbortedBeforeFirstRow { reason } => {
                out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                    format!(
                        "  ✗ Query aborted before row 0 ({}) — table emptiness NOT verified",
                        portia_rpc::format_first_row_abort_reason(&reason)
                    ),
                )
                .color(Color::Red)
                .weight(Weight::Bold)]));
            }
            _ => {
                out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                    "  ✓ 0 rows returned",
                )
                .color(Color::Grey)]));
            }
        }
    }
    out.push(TranscriptLine::blank());
}

fn render_workspace_payload(
    mode: Mode,
    payload: &str,
    result: Option<&portia_sql::ResultPayload>,
    out: &mut Vec<TranscriptLine>,
) {
    match mode {
        Mode::Probe | Mode::Read | Mode::Write => {
            for sql_line in highlight_sql_mixed_lines(payload, mode == Mode::Write) {
                out.push(TranscriptLine::wrapped(sql_line));
            }
        }
        Mode::Ask => {
            let clean_payload = strip_wire_route_tags(payload);
            let formatted = strip_wire_route_tags(&format_ask_payload_for_display(&clean_payload));
            for block in format_user_prose_blocks(&formatted, false) {
                out.push(TranscriptLine::wrapped(block));
            }
        }
        Mode::Result => {
            for block in format_clean_result_blocks(result, payload) {
                out.push(TranscriptLine::wrapped(block));
            }
        }
        Mode::Abstain => {
            let clean_abs = strip_wire_route_tags(payload);
            let formatted = strip_wire_route_tags(&format_abstain_payload_for_display(&clean_abs));
            for block in format_user_prose_blocks(&formatted, true) {
                out.push(TranscriptLine::wrapped(block));
            }
        }
    }
}
