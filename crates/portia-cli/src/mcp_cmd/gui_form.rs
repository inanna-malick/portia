//! Structured JSON `StewardDock` GUI form (`gui_form`), `context_hint` synthesis, and algebraic
//! reply/cancel resolution (`SuspendedAskResolution`) for `portia-cli mcp`.

use super::types::{MessageSubagentArgs, SuspendedAskState};
use crate::driver::{format_ask_context_hint, AskInteractionMode, LiveSqliteDailyDriver};
use crate::tui::steward_dock::is_escape_choice;
use crate::tui::TwoPaneTuiState;
use anyhow::{bail, Result};
use serde::Serialize;

/// Widget kind mirroring `crate::tui::steward_dock::ActiveAskKind` 1:1 on JSON wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum McpAskWidgetKind {
    PermissionButtons,
    MultiSelectCheckboxes,
    FreeTextInput,
}

/// One selectable button or checkbox entry inside [`McpAskGuiForm`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct McpAskGuiOption {
    pub index: usize,
    pub label: String,
    pub is_custom_escape: bool,
}

/// Complete JSON form representation of `StewardDock` emitted on `status == "awaiting_ask_reply"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct McpAskGuiForm {
    pub widget: McpAskWidgetKind,
    pub allow_multiple: bool,
    pub allow_custom_text: bool,
    pub options: Vec<McpAskGuiOption>,
    pub reply_instructions: String,
}

impl McpAskGuiForm {
    #[must_use]
    pub fn from_interaction_mode(mode: &AskInteractionMode) -> Self {
        match mode {
            AskInteractionMode::StewardPermissionChoice { choices, .. } => Self {
                widget: McpAskWidgetKind::PermissionButtons,
                allow_multiple: false,
                allow_custom_text: true,
                options: build_gui_options(choices),
                reply_instructions: "Call message_subagent with decision ('ALLOW' | 'DENY'), selected_indices ([idx]), selected_choices ([label]), message (custom text), or cancel: true.".to_string(),
            },
            AskInteractionMode::MultiSelect { choices, .. } => Self {
                widget: McpAskWidgetKind::MultiSelectCheckboxes,
                allow_multiple: true,
                allow_custom_text: true,
                options: build_gui_options(choices),
                reply_instructions: "Call message_subagent with selected_indices ([i, j, ...]), selected_choices ([label, ...]), message (custom text when picking escape option), or cancel: true.".to_string(),
            },
            AskInteractionMode::ConversationalClarify => Self {
                widget: McpAskWidgetKind::FreeTextInput,
                allow_multiple: false,
                allow_custom_text: true,
                options: Vec::new(),
                reply_instructions: "Call message_subagent with message (clarification text) or cancel: true to abort the turn.".to_string(),
            },
        }
    }
}

fn build_gui_options(choices: &[String]) -> Vec<McpAskGuiOption> {
    choices
        .iter()
        .enumerate()
        .map(|(index, label)| McpAskGuiOption {
            index,
            label: label.clone(),
            is_custom_escape: is_escape_choice(label),
        })
        .collect()
}

/// Compute `context_hint` via the shared `driver::format_ask_context_hint` source of truth.
#[must_use]
pub fn build_ask_context_hint(
    driver: &LiveSqliteDailyDriver,
    state: &TwoPaneTuiState,
) -> Option<String> {
    format_ask_context_hint(&state.steward_policy_columns, driver.session_last_read_rows())
}

/// Validated action when `message_subagent` is called in `SubagentRunState::Idle`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdleTaskStartInput {
    pub prompt: String,
    pub max_turns: Option<usize>,
}

/// Validated action when `message_subagent` is called in `SubagentRunState::AwaitingAskReply`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SuspendedAskResolution {
    /// Equivalent to pressing `Esc` in `StewardDock`: abort only the paused in-flight turn.
    CancelTurn,
    /// Validated wire reply string to feed into `<tool_response>` on the warm KV cache.
    SubmitWireReply(String),
}

pub fn resolve_idle_task_input(
    agent_id: &str,
    args: &MessageSubagentArgs,
) -> Result<IdleTaskStartInput> {
    if args.cancel == Some(true) {
        bail!("cannot cancel subagent {agent_id:?}: state is 'idle' (no in-flight [MODE: ASK] turn)");
    }
    if args.decision.is_some()
        || args.selected_indices.is_some()
        || args.selected_choices.is_some()
    {
        bail!(
            "subagent {agent_id:?} is 'idle' (not awaiting [MODE: ASK] reply); pass 'message' to start a new SQL task"
        );
    }
    let prompt = args
        .message
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!("'message' is required and must be non-empty when subagent is 'idle'")
        })?;
    Ok(IdleTaskStartInput {
        prompt: prompt.to_string(),
        max_turns: args.max_turns,
    })
}

pub fn resolve_suspended_ask_input(
    suspended: &SuspendedAskState,
    args: &MessageSubagentArgs,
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
        return resolve_structured_selection(suspended, args, custom_msg);
    }

    let Some(msg) = custom_msg else {
        bail!(
            "empty [MODE: ASK] reply; provide decision, selected_indices, selected_choices, message, or cancel: true"
        );
    };
    Ok(SuspendedAskResolution::SubmitWireReply(msg.to_string()))
}

fn resolve_structured_selection(
    suspended: &SuspendedAskState,
    args: &MessageSubagentArgs,
    custom_msg: Option<&str>,
) -> Result<SuspendedAskResolution> {
    let available = &suspended.choices;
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

    if !suspended.gui_form.allow_multiple && picked_indices.len() > 1 {
        bail!(
            "widget {:?} accepts at most 1 option, but {} options were selected",
            suspended.gui_form.widget,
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
            non_escape_labels.push(normalize_option_wire_label(
                suspended.gui_form.widget,
                opt,
            ));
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

fn normalize_option_wire_label(widget: McpAskWidgetKind, opt: &str) -> String {
    match widget {
        McpAskWidgetKind::PermissionButtons => {
            let upper = opt.trim().to_ascii_uppercase();
            if upper.starts_with("ALLOW") {
                "ALLOW".to_string()
            } else if upper.starts_with("DENY") {
                "DENY".to_string()
            } else {
                opt.trim().to_string()
            }
        }
        McpAskWidgetKind::MultiSelectCheckboxes | McpAskWidgetKind::FreeTextInput => {
            opt.trim().to_string()
        }
    }
}
