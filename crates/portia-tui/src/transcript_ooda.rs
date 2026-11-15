//! Power-user OODA trace transcript builder (`SidebarMode::RawTokenTrace`) for [`super::transcript_view`].

use super::result_table_view::render_observation_result_lines;
use super::sql_highlight::{
    build_write_steward_card_lines, format_clean_result_blocks, format_user_prose_blocks,
    strip_wire_route_tags,
};
use super::transcript_view::{normalize_plan_text, TranscriptLine};
use super::{InteractionItem, TwoPaneTuiState};
use iocraft::prelude::{Color, MixedTextContent, Weight};
use portia_core::Mode;
use portia_sql::{
    extract_ask_interaction_mode, format_ask_payload_for_display, AskInteractionMode,
    CoroutineStepEffect,
};

fn push_trace_gui_card(
    lead_in_prose: &str,
    question: &str,
    choices: &[String],
    direct_header: &str,
    inner_banner: &str,
    out: &mut Vec<TranscriptLine>,
) {
    let has_prose_lead = !lead_in_prose.trim().is_empty()
        && !lead_in_prose.trim().ends_with('?')
        && extract_ask_interaction_mode(lead_in_prose).is_none();
    if has_prose_lead {
        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
            "├─ [OODA: CHAT -> STRUCTURED-GUI] Assistant:",
        )
        .color(Color::Green)
        .weight(Weight::Bold)]));
        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
            format!("│    {lead_in_prose}"),
        )
        .color(Color::White)]));
        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
            inner_banner,
        )
        .color(Color::Yellow)
        .weight(Weight::Bold)]));
    } else {
        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
            direct_header,
        )
        .color(Color::Yellow)
        .weight(Weight::Bold)]));
        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
            format!("│    {question}"),
        )
        .color(Color::White)
        .weight(Weight::Bold)]));
    }
    for opt in choices {
        let is_escape =
            opt.to_ascii_lowercase().starts_with("none of the above") || opt.starts_with("Other");
        let color = if is_escape { Color::Grey } else { Color::Cyan };
        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
            format!("│      • {opt}"),
        )
        .color(color)]));
    }
}

pub(super) fn build_ooda_trace_lines(
    state: &TwoPaneTuiState,
    inner_width: usize,
) -> Vec<TranscriptLine> {
    let scale = state.model_scale_spec();
    let sep_w = inner_width.saturating_sub(2).max(20);
    let mut out = vec![TranscriptLine::wrapped(vec![MixedTextContent::new(
        format!(
            "Database: {} | Model: {} ({})",
            state.db_path,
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
                    t.table_name,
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

    for item in &state.interactions {
        match item {
            InteractionItem::UserPrompt { user_text, .. } => {
                out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                    "┌─ [OODA: INQUIRE] You:",
                )
                .color(Color::Cyan)
                .weight(Weight::Bold)]));
                out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                    format!("│    {user_text}"),
                )
                .color(Color::White)]));
                out.push(TranscriptLine::blank());
            }
            InteractionItem::AssistantTurn {
                turn_index,
                mode,
                plan,
                payload,
                ..
            } => {
                let route_name = mode
                    .route_tag()
                    .open_tag()
                    .trim_matches(|c| c == '<' || c == '>');
                let step_effect = state.classify_coroutine_step_effect(*turn_index, *mode, payload);
                let (orient_txt, orient_col) = match (*mode, &step_effect) {
                    (Mode::Ask, CoroutineStepEffect::SuspendForGuiChoice { .. }) => (
                        format!(
                            "├─ [OODA: ORIENT] Mode: ASK · Structured-GUI (route: <{route_name}>)"
                        ),
                        Color::Magenta,
                    ),
                    (Mode::Ask, CoroutineStepEffect::YieldToPrompt) => (
                        format!("├─ [OODA: ORIENT] Mode: ASK · Chitchat (route: <{route_name}>)"),
                        Color::Cyan,
                    ),
                    (
                        Mode::Ask,
                        CoroutineStepEffect::AutoContinueDb,
                    )
                    | (
                        Mode::Probe | Mode::Read | Mode::Write | Mode::Result | Mode::Abstain,
                        CoroutineStepEffect::AutoContinueDb
                        | CoroutineStepEffect::YieldToPrompt
                        | CoroutineStepEffect::SuspendForGuiChoice { .. },
                    ) => (
                        format!(
                            "├─ [OODA: ORIENT] Mode: {} (route: <{route_name}>)",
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

                if !payload.is_empty() {
                    render_trace_payload(*mode, payload, step_effect, &mut out);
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
                        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                            format!("│    {err}"),
                        )
                        .color(Color::White)]));
                    }
                } else if observation.mode == Mode::Ask {
                    if let Some(msg) = &observation.message {
                        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                            "├─ [OODA: STEWARD REPLY] You:",
                        )
                        .color(Color::Cyan)
                        .weight(Weight::Bold)]));
                        out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                            format!("│    {msg}"),
                        )
                        .color(Color::White)]));
                    }
                } else if !observation.rows.is_empty() {
                    let (tbl_lines, wrap_tbl) = render_observation_result_lines(
                        observation,
                        &state.steward_policy_columns,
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
                    for line in build_write_steward_card_lines(observation) {
                        out.push(TranscriptLine::wrapped(line));
                    }
                }
                out.push(TranscriptLine::blank());
            }
            InteractionItem::HarnessNote { title, detail } => {
                out.push(TranscriptLine::wrapped(vec![
                    MixedTextContent::new(format!("├─ [HARNESS: {title}]"))
                        .color(Color::Yellow)
                        .weight(Weight::Bold),
                    MixedTextContent::new(format!(" {detail}")).color(Color::Grey),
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
    step_effect: CoroutineStepEffect,
    out: &mut Vec<TranscriptLine>,
) {
    match mode {
        Mode::Probe | Mode::Read | Mode::Write => {
            out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                format!("├─ [OODA: ACT -> sql] SQL {}:", mode.as_str()),
            )
            .color(Color::Yellow)
            .weight(Weight::Bold)]));
            for pl_line in strip_wire_route_tags(payload).lines() {
                out.push(TranscriptLine::wrapped(vec![MixedTextContent::new(
                    format!("│    sql> {pl_line}"),
                )
                .color(Color::Yellow)]));
            }
        }
        Mode::Ask => match step_effect {
            CoroutineStepEffect::SuspendForGuiChoice {
                lead_in_prose,
                gui_mode,
            } => match gui_mode {
                AskInteractionMode::StewardPermissionChoice { question, choices } => {
                    push_trace_gui_card(
                        &lead_in_prose,
                        &question,
                        &choices,
                        "├─ [OODA: STRUCTURED-GUI -> to_user] Steward Authorization (Select 1):",
                        "│    Steward Authorization (Select 1):",
                        out,
                    );
                }
                AskInteractionMode::MultiSelect { question, choices } => {
                    push_trace_gui_card(
                        &lead_in_prose,
                        &question,
                        &choices,
                        "├─ [OODA: STRUCTURED-GUI -> to_user] Candidate Disambiguation (Multi-Select):",
                        "│    Select Candidate Row(s) (<Space> toggle, <Enter> submit):",
                        out,
                    );
                }
                AskInteractionMode::ConversationalClarify => {}
            },
            CoroutineStepEffect::AutoContinueDb | CoroutineStepEffect::YieldToPrompt => {
                out.push(TranscriptLine::wrapped(vec![
                    MixedTextContent::new("╰─ [OODA: CHITCHAT -> to_user] Assistant:")
                        .color(Color::Green)
                        .weight(Weight::Bold),
                ]));
                let formatted_ask = strip_wire_route_tags(&format_ask_payload_for_display(payload));
                for block in format_user_prose_blocks(&formatted_ask, false) {
                    out.push(TranscriptLine::wrapped(block));
                }
            }
        },
        Mode::Result => {
            out.push(TranscriptLine::wrapped(vec![
                MixedTextContent::new("╰─ [OODA: RESULT -> to_user] Assistant:")
                    .color(Color::Green)
                    .weight(Weight::Bold),
            ]));
            for block in format_clean_result_blocks(payload) {
                out.push(TranscriptLine::wrapped(block));
            }
        }
        Mode::Abstain => {
            out.push(TranscriptLine::wrapped(vec![
                MixedTextContent::new("╰─ [OODA: ABSTAIN -> to_user] Refusal:")
                    .color(Color::Red)
                    .weight(Weight::Bold),
            ]));
            let clean_abs = strip_wire_route_tags(payload);
            for block in format_user_prose_blocks(&clean_abs, true) {
                out.push(TranscriptLine::wrapped(block));
            }
        }
    }
}
