//! Clean `Workspace` transcript line builder (`SidebarMode::Hidden`) for [`super::transcript_view::LeftTranscriptPane`].

use super::result_table_view::render_observation_result_lines;
use super::sql_highlight::{
    build_write_confirm_card_lines, format_clean_result_blocks, format_user_prose_blocks,
    highlight_sql_mixed_lines, strip_wire_route_tags,
};
use super::theme_chrome::db_basename;
use super::transcript_view::{normalize_plan_text, TranscriptLine};
use super::{InteractionItem, TwoPaneTuiState};
use iocraft::prelude::{Color, MixedTextContent, Weight};
use portia_core::Mode;
use portia_rpc::{is_escape_choice, sanitize_terminal_single_line, sanitize_terminal_text};
use portia_sql::{
    extract_ask_interaction_mode, format_ask_payload_for_display, AskInteractionMode,
    CoroutineStepEffect,
};

fn mode_pill(mode: Mode) -> (&'static str, Color) {
    match mode {
        Mode::Probe => ("[PROBE]", Color::Cyan),
        Mode::Read => ("[READ]", Color::Cyan),
        Mode::Ask => ("[ASK]", Color::Magenta),
        Mode::Write => ("[WRITE]", Color::Yellow),
        Mode::Result => ("[RESULT]", Color::Green),
        Mode::Abstain => ("[ABSTAIN]", Color::Red),
    }
}

fn push_workspace_gui_card(
    lead_in: &str,
    question: &str,
    banner: &str,
    choices: &[String],
    out: &mut Vec<TranscriptLine>,
) {
    let clean_lead = sanitize_terminal_text(lead_in);
    let has_lead = !clean_lead.trim().is_empty()
        && !clean_lead.trim().ends_with('?')
        && extract_ask_interaction_mode(&clean_lead).is_none();
    if has_lead {
        for block in format_user_prose_blocks(&clean_lead, false) {
            out.push(TranscriptLine::wrapped(block));
        }
    } else {
        let clean_q = sanitize_terminal_text(&strip_wire_route_tags(question));
        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
            format!("  {clean_q}"),
        )
        .color(Color::White)
        .weight(Weight::Bold)]));
    }
    out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
        banner.to_string(),
    )
    .color(Color::Yellow)
    .weight(Weight::Bold)]));
    for opt in choices {
        let clean_opt = sanitize_terminal_single_line(opt);
        let color = if is_escape_choice(&clean_opt) {
            Color::Grey
        } else {
            Color::Cyan
        };
        out.push(TranscriptLine::wrapped(vec![
            MixedTextContent::new("    • ").color(color),
            MixedTextContent::new(clean_opt).color(color),
        ]));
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

    for item in &state.interactions {
        match item {
            InteractionItem::UserPrompt { user_text, .. } => {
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
                plan,
                payload,
                ..
            } => {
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
                if !payload.trim().is_empty() {
                    render_workspace_payload(state, *turn_index, *mode, payload, &mut out);
                }
                out.push(TranscriptLine::blank());
            }
            InteractionItem::Observation { observation, .. } => {
                render_workspace_observation(state, observation, inner_width, &mut out);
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
            &state.confirm_guard_columns,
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
        for line in build_write_confirm_card_lines(observation) {
            out.push(TranscriptLine::wrapped(line));
        }
    } else if matches!(observation.mode, Mode::Read | Mode::Probe) {
        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
            "  ✓ 0 rows returned",
        )
        .color(Color::Grey)]));
    }
    out.push(TranscriptLine::blank());
}

fn render_workspace_payload(
    state: &TwoPaneTuiState,
    turn_index: usize,
    mode: Mode,
    payload: &str,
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
            match state.classify_coroutine_step_effect(turn_index, Mode::Ask, &clean_payload) {
                CoroutineStepEffect::SuspendForGuiChoice {
                    lead_in_prose,
                    gui_mode,
                } => {
                    let clean_lead = strip_wire_route_tags(&lead_in_prose);
                    match gui_mode {
                        AskInteractionMode::StewardPermissionChoice { question, choices } => {
                            push_workspace_gui_card(
                                &clean_lead,
                                &question,
                                "  ⛨ Write Confirmation (Select 1):",
                                &choices,
                                out,
                            );
                        }
                        AskInteractionMode::MultiSelect { question, choices } => {
                            push_workspace_gui_card(
                                &clean_lead,
                                &question,
                                "  ▸ Select Candidate Row(s) (<Space> toggle, <Enter> submit):",
                                &choices,
                                out,
                            );
                        }
                        AskInteractionMode::ConversationalClarify => {}
                    }
                }
                CoroutineStepEffect::AutoContinueDb | CoroutineStepEffect::YieldToPrompt => {
                    let formatted =
                        strip_wire_route_tags(&format_ask_payload_for_display(&clean_payload));
                    for block in format_user_prose_blocks(&formatted, false) {
                        out.push(TranscriptLine::wrapped(block));
                    }
                }
            }
        }
        Mode::Result => {
            for block in format_clean_result_blocks(payload) {
                out.push(TranscriptLine::wrapped(block));
            }
        }
        Mode::Abstain => {
            let clean_abs = strip_wire_route_tags(payload);
            for block in format_user_prose_blocks(&clean_abs, true) {
                out.push(TranscriptLine::wrapped(block));
            }
        }
    }
}
