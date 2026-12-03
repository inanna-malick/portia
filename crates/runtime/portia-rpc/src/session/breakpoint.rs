//! Out-of-context `[MODE: Write]` confirmation (`WriteSqlConfirm`) and `[MODE: Ask]`
//! clarification (`ConversationalClarify`) breakpoint views (`AskBreakpointView`) and
//! algebraic `session.resume` reply resolution (`SuspendedAskResolution`) for `portia-rpc`.

use crate::types::{ask_interaction_mode_slug, ResumeSessionArgs, SuspendedAskState};
use anyhow::{bail, Result};
use portia_core::{SessionInterruptReply, SessionPolicyError, SessionResumeAction, WriteConfirmReply};
use portia_sql::{
    format_ask_payload_for_display, parse_clarification_reply, AskInteractionMode,
};
use serde::Serialize;

pub const WRITE_CONFIRM_OPTIONS: [&str; 2] = ["ALLOW", "DENY"];

/// Interactive widget classification emitted inside [`AskBreakpointView`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AskBreakpointWidgetKind {
    WriteSqlConfirm,
    FreeTextInput,
}

/// Complete JSON breakpoint representation emitted on `"status": "awaiting_ask_reply"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AskBreakpointView {
    pub prompt_kind: &'static str,
    pub interaction_mode: &'static str,
    pub widget: AskBreakpointWidgetKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sql: Option<String>,
    pub question: String,
    pub options: Vec<String>,
    pub accepts_revision_note: bool,
    pub allow_custom_text: bool,
    pub raw_payload: String,
    pub reply_instructions: String,
}

impl AskBreakpointView {
    #[must_use]
    pub fn build(mode: &AskInteractionMode, raw_payload: &str) -> Self {
        match mode {
            AskInteractionMode::WriteSqlConfirm { sql } => Self {
                prompt_kind: "write_confirm",
                interaction_mode: ask_interaction_mode_slug(mode),
                widget: AskBreakpointWidgetKind::WriteSqlConfirm,
                sql: Some(sql.clone()),
                question: format!("Confirm SQL write execution:\n{sql}"),
                options: WRITE_CONFIRM_OPTIONS
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect(),
                accepts_revision_note: true,
                allow_custom_text: true,
                raw_payload: raw_payload.trim().to_string(),
                reply_instructions: "Call session.resume with choice/decision ('ALLOW' | 'DENY'), index (0 | 1), revise/reply/message ('REVISE: <note>' or free-text revision note), or cancel: true.".to_string(),
            },
            AskInteractionMode::ConversationalClarify => Self {
                prompt_kind: "clarification",
                interaction_mode: ask_interaction_mode_slug(mode),
                widget: AskBreakpointWidgetKind::FreeTextInput,
                sql: None,
                question: format_ask_payload_for_display(raw_payload),
                options: Vec::new(),
                accepts_revision_note: false,
                allow_custom_text: true,
                raw_payload: raw_payload.trim().to_string(),
                reply_instructions:
                    "Call session.resume with reply/message (clarification text) or cancel: true to abort the turn."
                        .to_string(),
            },
        }
    }
}

/// Validated action when `session.resume` is called in `SessionRunState::AwaitingAskReply`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SuspendedAskResolution {
    /// Equivalent to pressing `Esc`: abort only the paused in-flight turn.
    CancelTurn,
    /// Validated wire reply string to feed into `<tool_response>` on the warm KV cache.
    SubmitReply(SessionInterruptReply),
}

pub fn resolve_suspended_ask_input(
    suspended: &SuspendedAskState,
    args: &ResumeSessionArgs,
) -> Result<SuspendedAskResolution> {
    let action = args.parse_action().map_err(|e| match e {
        SessionPolicyError::EmptyResumeAction => anyhow::anyhow!("empty session.resume action: {e}"),
        other => anyhow::Error::new(other),
    })?;
    resolve_suspended_ask_action(suspended, action)
}

/// Resolve a pre-validated [`SessionResumeAction`] witness against the active [`SuspendedAskState`]
/// without re-parsing raw JSON-RPC DTO strings.
pub fn resolve_suspended_ask_action(
    suspended: &SuspendedAskState,
    action: SessionResumeAction,
) -> Result<SuspendedAskResolution> {
    match (&suspended.interaction_mode, action) {
        (_, SessionResumeAction::CancelTurn) => Ok(SuspendedAskResolution::CancelTurn),
        (AskInteractionMode::WriteSqlConfirm { .. }, action) => {
            resolve_write_sql_confirm_action(action)
        }
        (AskInteractionMode::ConversationalClarify, action) => {
            resolve_conversational_clarify_action(action)
        }
    }
}

fn revision_reply(raw_note: &str) -> Result<SessionInterruptReply> {
    let trimmed = raw_note.trim();
    if trimmed.is_empty() {
        bail!("empty revision note in session.resume");
    }
    let body = match trimmed.split_once(':') {
        Some((prefix, rest)) if prefix.trim().eq_ignore_ascii_case("REVISE") => rest.trim(),
        _ => trimmed,
    };
    if body.is_empty() {
        bail!("empty revision note after 'REVISE:' prefix");
    }
    Ok(SessionInterruptReply::ReviseWrite {
        operator_note: body.to_owned(),
    })
}

fn parse_strict_choice_or_decision_label(raw_label: &str) -> Result<SessionInterruptReply> {
    let trimmed = raw_label.trim();
    let upper = trimmed.to_ascii_uppercase();
    if matches!(upper.as_str(), "ALLOW" | "APPROVE") {
        return Ok(SessionInterruptReply::ApproveWrite);
    }
    if matches!(upper.as_str(), "DENY" | "VETO" | "REJECT") {
        return Ok(SessionInterruptReply::VetoWrite);
    }
    if trimmed
        .split_once(':')
        .is_some_and(|(p, _)| p.trim().eq_ignore_ascii_case("REVISE"))
    {
        return revision_reply(trimmed);
    }
    bail!("invalid choice/decision {raw_label:?}: expected 'ALLOW' or 'DENY'")
}

fn resolve_write_sql_confirm_action(
    action: SessionResumeAction,
) -> Result<SuspendedAskResolution> {
    match action {
        SessionResumeAction::CancelTurn => Ok(SuspendedAskResolution::CancelTurn),
        SessionResumeAction::WriteConfirm(wc) => {
            let reply = match wc {
                WriteConfirmReply::Approve => SessionInterruptReply::ApproveWrite,
                WriteConfirmReply::Veto => SessionInterruptReply::VetoWrite,
                WriteConfirmReply::Revise(note) => revision_reply(&note)?,
            };
            Ok(SuspendedAskResolution::SubmitReply(reply))
        }
        SessionResumeAction::SelectSingleIndex(idx) => {
            if idx >= WRITE_CONFIRM_OPTIONS.len() {
                bail!("index {idx} is out of range (valid options: 0='ALLOW', 1='DENY')");
            }
            Ok(SuspendedAskResolution::SubmitReply(if idx == 0 {
                SessionInterruptReply::ApproveWrite
            } else {
                SessionInterruptReply::VetoWrite
            }))
        }
        SessionResumeAction::SelectMultipleIndices(indices) => {
            let mut picked: Vec<usize> = Vec::new();
            for idx in indices {
                if idx >= WRITE_CONFIRM_OPTIONS.len() {
                    bail!(
                        "selected_indices entry {idx} is out of range (valid options: 0..{})",
                        WRITE_CONFIRM_OPTIONS.len()
                    );
                }
                if !picked.contains(&idx) {
                    picked.push(idx);
                }
            }
            if picked.len() != 1 {
                bail!(
                    "WriteSqlConfirm accepts exactly 1 option, got {} selections",
                    picked.len()
                );
            }
            Ok(SuspendedAskResolution::SubmitReply(if picked[0] == 0 {
                SessionInterruptReply::ApproveWrite
            } else {
                SessionInterruptReply::VetoWrite
            }))
        }
        SessionResumeAction::SelectChoices(choices) => {
            if choices.len() == 1 {
                return Ok(SuspendedAskResolution::SubmitReply(
                    parse_strict_choice_or_decision_label(&choices[0])?,
                ));
            }
            let mut picked: Vec<usize> = Vec::new();
            for raw_label in &choices {
                let needle = raw_label.trim();
                let matched = WRITE_CONFIRM_OPTIONS
                    .iter()
                    .position(|opt| opt.eq_ignore_ascii_case(needle))
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "selected_choices entry {raw_label:?} does not match {:?}",
                            WRITE_CONFIRM_OPTIONS
                        )
                    })?;
                if !picked.contains(&matched) {
                    picked.push(matched);
                }
            }
            if picked.len() != 1 {
                bail!(
                    "WriteSqlConfirm accepts exactly 1 option, got {} selections",
                    picked.len()
                );
            }
            Ok(SuspendedAskResolution::SubmitReply(if picked[0] == 0 {
                SessionInterruptReply::ApproveWrite
            } else {
                SessionInterruptReply::VetoWrite
            }))
        }
        SessionResumeAction::Clarify(raw_reply) => {
            let wire = WriteConfirmReply::parse(&raw_reply)?.into();
            Ok(SuspendedAskResolution::SubmitReply(wire))
        }
    }
}

fn resolve_conversational_clarify_action(
    action: SessionResumeAction,
) -> Result<SuspendedAskResolution> {
    match action {
        SessionResumeAction::CancelTurn => Ok(SuspendedAskResolution::CancelTurn),
        SessionResumeAction::Clarify(raw_msg) => {
            let clarification = parse_clarification_reply(&raw_msg)?;
            Ok(SuspendedAskResolution::SubmitReply(
                SessionInterruptReply::ClarifyAnswer(clarification),
            ))
        }
        SessionResumeAction::WriteConfirm(_)
        | SessionResumeAction::SelectSingleIndex(_)
        | SessionResumeAction::SelectMultipleIndices(_)
        | SessionResumeAction::SelectChoices(_) => {
            bail!(
                "current [MODE: Ask] prompt uses widget 'free_text_input' with 0 selectable options; pass 'reply'/'message' instead"
            )
        }
    }
}
