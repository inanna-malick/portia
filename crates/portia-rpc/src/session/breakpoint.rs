//! Out-of-context `[MODE: WRITE]` confirmation (`WriteSqlConfirm`) and `[MODE: ASK]`
//! clarification (`ConversationalClarify`) breakpoint views (`AskBreakpointView`) and
//! algebraic `session.resume` reply resolution (`SuspendedAskResolution`) for `portia-rpc`.

use crate::types::{ask_interaction_mode_slug, ResumeSessionArgs, SuspendedAskState};
use anyhow::{bail, Result};
use portia_core::WriteConfirmReply;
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
    SubmitWireReply(String),
}

pub fn resolve_suspended_ask_input(
    suspended: &SuspendedAskState,
    args: &ResumeSessionArgs,
) -> Result<SuspendedAskResolution> {
    if args.cancel == Some(true) {
        return Ok(SuspendedAskResolution::CancelTurn);
    }

    match &suspended.interaction_mode {
        AskInteractionMode::WriteSqlConfirm { .. } => resolve_write_sql_confirm_input(args),
        AskInteractionMode::ConversationalClarify => resolve_conversational_clarify_input(args),
    }
}

fn format_revision_wire_reply(raw_note: &str) -> Result<String> {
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
    Ok(format!("REVISE: {body}"))
}

fn resolve_write_sql_confirm_input(args: &ResumeSessionArgs) -> Result<SuspendedAskResolution> {
    if let (Some(d), Some(c)) = (&args.decision, &args.choice) {
        if !d.trim().eq_ignore_ascii_case(c.trim()) {
            bail!("conflicting 'decision' ({d:?}) and 'choice' ({c:?}) in session.resume");
        }
    }
    if let (Some(r), Some(m)) = (&args.reply, &args.message) {
        if r.trim() != m.trim() {
            bail!("conflicting 'reply' ({r:?}) and 'message' ({m:?}) in session.resume");
        }
    }

    if let Some(ref raw_revise) = args.revise {
        if args.decision.is_some()
            || args.choice.is_some()
            || args.index.is_some()
            || args.selected_indices.is_some()
            || args.selected_choices.is_some()
        {
            bail!(
                "'revise' cannot be combined with 'decision', 'choice', or option index selection"
            );
        }
        return Ok(SuspendedAskResolution::SubmitWireReply(
            format_revision_wire_reply(raw_revise)?,
        ));
    }

    if let Some(raw_dec) = args.decision.as_deref().or(args.choice.as_deref()) {
        if args.index.is_some()
            || args.selected_indices.is_some()
            || args.selected_choices.is_some()
        {
            bail!(
                "'decision'/'choice' cannot be combined with 'index'/'selected_indices'/'selected_choices'"
            );
        }
        let trimmed = raw_dec.trim();
        let upper = trimmed.to_ascii_uppercase();
        if matches!(upper.as_str(), "ALLOW" | "APPROVE") {
            return Ok(SuspendedAskResolution::SubmitWireReply("ALLOW".to_string()));
        }
        if matches!(upper.as_str(), "DENY" | "VETO" | "REJECT") {
            return Ok(SuspendedAskResolution::SubmitWireReply("DENY".to_string()));
        }
        if trimmed
            .split_once(':')
            .is_some_and(|(p, _)| p.trim().eq_ignore_ascii_case("REVISE"))
        {
            return Ok(SuspendedAskResolution::SubmitWireReply(
                format_revision_wire_reply(trimmed)?,
            ));
        }
        bail!("invalid choice/decision {raw_dec:?}: expected 'ALLOW' or 'DENY'");
    }

    if args.index.is_some() || args.selected_indices.is_some() || args.selected_choices.is_some() {
        return resolve_write_confirm_option_index(args);
    }

    if let Some(raw_reply) = args.reply.as_deref().or(args.message.as_deref()) {
        let wire = match WriteConfirmReply::parse(raw_reply)? {
            WriteConfirmReply::Approve => "ALLOW".to_string(),
            WriteConfirmReply::Veto => "DENY".to_string(),
            WriteConfirmReply::Revise(note) => format!("REVISE: {note}"),
        };
        return Ok(SuspendedAskResolution::SubmitWireReply(wire));
    }

    bail!(
        "empty WriteSqlConfirm reply; provide choice/decision ('ALLOW'|'DENY'), index (0|1), reply/message/revise, or cancel: true"
    )
}

fn resolve_write_confirm_option_index(args: &ResumeSessionArgs) -> Result<SuspendedAskResolution> {
    let mut picked: Vec<usize> = Vec::new();
    if let Some(idx) = args.index {
        if idx >= WRITE_CONFIRM_OPTIONS.len() {
            bail!("index {idx} is out of range (valid options: 0='ALLOW', 1='DENY')");
        }
        picked.push(idx);
    }
    if let Some(ref indices) = args.selected_indices {
        if indices.is_empty() {
            bail!("selected_indices must select exactly one option (0='ALLOW' or 1='DENY')");
        }
        for &idx in indices {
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
    }
    if let Some(ref labels) = args.selected_choices {
        if labels.is_empty() {
            bail!("selected_choices must select exactly one option ('ALLOW' or 'DENY')");
        }
        for raw_label in labels {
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
    }
    if picked.len() != 1 {
        bail!(
            "WriteSqlConfirm accepts exactly 1 option, got {} selections",
            picked.len()
        );
    }
    Ok(SuspendedAskResolution::SubmitWireReply(
        WRITE_CONFIRM_OPTIONS[picked[0]].to_string(),
    ))
}

fn resolve_conversational_clarify_input(
    args: &ResumeSessionArgs,
) -> Result<SuspendedAskResolution> {
    if args.decision.is_some()
        || args.choice.is_some()
        || args.revise.is_some()
        || args.index.is_some()
        || args.selected_indices.is_some()
        || args.selected_choices.is_some()
    {
        bail!(
            "current [MODE: ASK] prompt uses widget 'free_text_input' with 0 selectable options; pass 'reply'/'message' instead"
        );
    }
    if let (Some(r), Some(m)) = (&args.reply, &args.message) {
        if r.trim() != m.trim() {
            bail!("conflicting 'reply' ({r:?}) and 'message' ({m:?}) in session.resume");
        }
    }
    let Some(raw_msg) = args.reply.as_deref().or(args.message.as_deref()) else {
        bail!("empty [MODE: ASK] reply; provide 'reply'/'message' or 'cancel: true'");
    };
    let clarification = parse_clarification_reply(raw_msg)?;
    Ok(SuspendedAskResolution::SubmitWireReply(clarification))
}
