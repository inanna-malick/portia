//! Structured `[MODE: ASK]` breakpoint form (`AskBreakpointView`), `context_hint` synthesis,
//! and algebraic reply/cancel resolution (`SuspendedAskResolution`) for `portia-rpc`.

use super::types::{
    ask_interaction_mode_slug, ask_prompt_kind_wire_str, ResumeSessionArgs, SuspendedAskState,
};
use anyhow::{bail, Result};
use portia_sql::{
    format_ask_context_hint, format_ask_payload_for_display, AskInteractionMode, AskPromptKind,
    LiveSqlSessionDriver,
};
use serde::Serialize;

/// Return `true` when `opt` represents the `"None of the above / Other"` custom-text escape choice.
#[must_use]
pub fn is_escape_choice(opt: &str) -> bool {
    let lower = opt.trim().to_ascii_lowercase();
    lower.starts_with("none of the above") || lower.starts_with("other")
}

/// Interactive widget classification emitted inside [`AskBreakpointView`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AskBreakpointWidgetKind {
    PermissionButtons,
    MultiSelectCheckboxes,
    FreeTextInput,
}

/// One selectable button or checkbox entry inside [`AskBreakpointView`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AskBreakpointOption {
    pub index: usize,
    pub label: String,
    pub is_custom_escape: bool,
}

/// Complete JSON breakpoint representation emitted on `"status": "awaiting_ask_reply"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AskBreakpointView {
    pub prompt_kind: &'static str,
    pub interaction_mode: &'static str,
    pub question: String,
    pub choices: Vec<String>,
    pub raw_payload: String,
    pub context_hint: Option<String>,
    pub widget: AskBreakpointWidgetKind,
    pub allow_multiple: bool,
    pub allow_custom_text: bool,
    pub options: Vec<AskBreakpointOption>,
    pub reply_instructions: String,
}

impl AskBreakpointView {
    #[must_use]
    pub fn build(
        prompt_kind: AskPromptKind,
        mode: &AskInteractionMode,
        raw_payload: &str,
        context_hint: Option<String>,
    ) -> Self {
        let (question, choices, widget, allow_multiple, reply_instructions) = match mode {
            AskInteractionMode::StewardPermissionChoice { question, choices } => (
                question.clone(),
                choices.clone(),
                AskBreakpointWidgetKind::PermissionButtons,
                false,
                "Call session.resume with decision ('ALLOW' | 'DENY'), selected_indices ([idx]), selected_choices ([label]), message (custom text), or cancel: true.".to_string(),
            ),
            AskInteractionMode::MultiSelect { question, choices } => (
                question.clone(),
                choices.clone(),
                AskBreakpointWidgetKind::MultiSelectCheckboxes,
                true,
                "Call session.resume with selected_indices ([i, j, ...]), selected_choices ([label, ...]), message (custom text when picking escape option), or cancel: true.".to_string(),
            ),
            AskInteractionMode::ConversationalClarify => (
                format_ask_payload_for_display(raw_payload),
                Vec::new(),
                AskBreakpointWidgetKind::FreeTextInput,
                false,
                "Call session.resume with message (clarification text) or cancel: true to abort the turn.".to_string(),
            ),
        };
        let options = choices
            .iter()
            .enumerate()
            .map(|(index, label)| AskBreakpointOption {
                index,
                label: label.clone(),
                is_custom_escape: is_escape_choice(label),
            })
            .collect();
        Self {
            prompt_kind: ask_prompt_kind_wire_str(prompt_kind),
            interaction_mode: ask_interaction_mode_slug(mode),
            question,
            choices,
            raw_payload: raw_payload.trim().to_string(),
            context_hint,
            widget,
            allow_multiple,
            allow_custom_text: true,
            options,
            reply_instructions,
        }
    }
}

/// Compute `context_hint` via [`portia_sql::format_ask_context_hint`].
#[must_use]
pub fn build_ask_context_hint(
    driver: &LiveSqlSessionDriver,
    confirm_columns: &[String],
) -> Option<String> {
    format_ask_context_hint(confirm_columns, driver.session_last_read_rows())
}

/// Validated action when `session.resume` is called in `SessionRunState::AwaitingAskReply`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SuspendedAskResolution {
    /// Equivalent to pressing `Esc`: abort only the paused in-flight turn.
    CancelTurn,
    /// Validated wire reply string to feed into `<tool_response>` on the warm KV cache.
    SubmitWireReply(String),
}

pub fn resolve_suspended_ask_input(
    suspended: &SuspendedAskState,
    args: &ResumeSessionArgs,
) -> Result<SuspendedAskResolution> {
    if args.cancel == Some(true) {
        return Ok(SuspendedAskResolution::CancelTurn);
    }

    if let Some(ref raw_dec) = args.decision {
        let upper = raw_dec.trim().to_ascii_uppercase();
        if upper == "ALLOW" {
            return Ok(SuspendedAskResolution::SubmitWireReply("ALLOW".to_string()));
        } else if upper == "DENY" {
            return Ok(SuspendedAskResolution::SubmitWireReply("DENY".to_string()));
        }
        bail!("invalid decision {raw_dec:?}: expected 'ALLOW' or 'DENY'");
    }

    let custom_msg = args
        .message
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if args.selected_indices.is_some() || args.selected_choices.is_some() {
        return resolve_structured_selection(&suspended.breakpoint, args, custom_msg);
    }

    let Some(msg) = custom_msg else {
        bail!(
            "empty [MODE: ASK] reply; provide decision, selected_indices, selected_choices, message, or cancel: true"
        );
    };
    Ok(SuspendedAskResolution::SubmitWireReply(msg.to_string()))
}

fn resolve_structured_selection(
    bp: &AskBreakpointView,
    args: &ResumeSessionArgs,
    custom_msg: Option<&str>,
) -> Result<SuspendedAskResolution> {
    let available = &bp.choices;
    if available.is_empty() {
        bail!(
            "current [MODE: ASK] prompt uses widget 'free_text_input' with 0 selectable options; pass 'message' instead"
        );
    }

    let mut picked_indices: Vec<usize> = Vec::new();
    if let Some(ref indices) = args.selected_indices {
        for &idx in indices {
            if idx >= available.len() {
                bail!(
                    "selected_indices entry {idx} is out of range (valid option indices: 0..{})",
                    available.len()
                );
            }
            if !picked_indices.contains(&idx) {
                picked_indices.push(idx);
            }
        }
    }
    if let Some(ref labels) = args.selected_choices {
        for raw_label in labels {
            let needle = raw_label.trim();
            let matched_idx = available
                .iter()
                .position(|c| c.trim() == needle)
                .or_else(|| {
                    available
                        .iter()
                        .position(|c| c.trim().eq_ignore_ascii_case(needle))
                })
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "selected_choices entry {raw_label:?} does not match any option in {available:?}"
                    )
                })?;
            if !picked_indices.contains(&matched_idx) {
                picked_indices.push(matched_idx);
            }
        }
    }

    if picked_indices.is_empty() {
        if let Some(msg) = custom_msg {
            return Ok(SuspendedAskResolution::SubmitWireReply(msg.to_string()));
        }
        bail!("selected_indices / selected_choices must select at least one option");
    }

    if !bp.allow_multiple && picked_indices.len() > 1 {
        bail!(
            "widget {:?} accepts at most 1 option, but {} options were selected",
            bp.widget,
            picked_indices.len()
        );
    }

    let mut non_escape_labels: Vec<String> = Vec::new();
    let mut picked_escape = false;
    for idx in picked_indices {
        let opt = &available[idx];
        if is_escape_choice(opt) {
            picked_escape = true;
        } else {
            non_escape_labels.push(normalize_option_wire_label(bp.widget, opt));
        }
    }

    if picked_escape && non_escape_labels.is_empty() && custom_msg.is_none() {
        bail!(
            "custom escape option ('None of the above' / 'Other') selected without custom text; also pass non-empty 'message'"
        );
    }

    if let Some(msg) = custom_msg {
        if non_escape_labels.is_empty() {
            return Ok(SuspendedAskResolution::SubmitWireReply(msg.to_string()));
        }
        non_escape_labels.push(msg.to_string());
    }
    Ok(SuspendedAskResolution::SubmitWireReply(
        non_escape_labels.join("; "),
    ))
}

fn normalize_option_wire_label(widget: AskBreakpointWidgetKind, opt: &str) -> String {
    match widget {
        AskBreakpointWidgetKind::PermissionButtons => {
            let upper = opt.trim().to_ascii_uppercase();
            if upper.starts_with("ALLOW") {
                "ALLOW".to_string()
            } else if upper.starts_with("DENY") {
                "DENY".to_string()
            } else {
                opt.trim().to_string()
            }
        }
        AskBreakpointWidgetKind::MultiSelectCheckboxes
        | AskBreakpointWidgetKind::FreeTextInput => opt.trim().to_string(),
    }
}
