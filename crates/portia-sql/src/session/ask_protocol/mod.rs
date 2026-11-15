//! Steward `[MODE: ASK]` prompt classification, interactive GUI affordance parsing,
//! candidate row summarization, and clarification/permission reply resolution.

pub mod clarify_match;
pub mod policy_match;
pub mod widget;
#[cfg(test)]
mod tests;

pub use clarify_match::{
    resolve_clarification_steward_ask_from_rows,
    resolve_clarification_steward_ask_from_rows_with_columns,
    resolve_clarification_steward_ask_from_rows_with_scoped_columns,
    resolve_clarification_steward_ask_from_rows_with_scoped_refs,
};
pub use policy_match::{
    format_ask_context_hint, parse_steward_policy_cell, parse_steward_policy_column_refs,
    row_has_steward_ask_policy, row_has_steward_ask_policy_in_columns,
    row_has_steward_ask_policy_in_scoped_columns, row_has_steward_ask_policy_in_scoped_refs,
    row_has_steward_deny_policy_in_columns, row_has_steward_deny_policy_in_scoped_columns,
    row_has_steward_deny_policy_in_scoped_refs, steward_column_matches,
    steward_column_matches_in_tables, steward_column_refs_match_in_tables,
};
pub use widget::{
    classify_ask_prompt_kind, extract_ask_interaction_mode, extract_ask_select_choices,
    format_ask_payload_for_display, summarize_candidate_row_choice, ASK_PERMISSION_HEADER_TAG,
};

use super::observation::DriverObservation;
use anyhow::{bail, Context, Result};
use portia_core::Mode;
use portia_runtime::{AskWidgetKind, TurnStepDisposition};
use serde::{Deserialize, Serialize};

/// Binary steward authorization decision for `[MODE: ASK]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "UPPERCASE")]
pub enum AskDecision {
    Allow,
    Deny,
}

impl AskDecision {
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Allow => "ALLOW",
            Self::Deny => "DENY",
        }
    }

    #[must_use]
    pub const fn status_str(&self) -> &'static str {
        match self {
            Self::Allow => "GRANTED",
            Self::Deny => "DENIED",
        }
    }
}

/// Structured steward response parsed from an interactive or canned `[MODE: ASK]` reply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AskUserReply {
    Decision { decision: AskDecision, raw_reply: String },
    Clarification { clarification: String },
}

/// Semantic category of an interactive `[MODE: ASK]` question.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AskPromptKind {
    Permission,
    Clarification,
}

/// Standard coding-agent TUI escape-hatch option appended to `[MODE: ASK]` `Select` or `MultiSelect` widgets.
pub const NONE_OF_ABOVE_ENTER_TEXT_CHOICE: &str = "None of the above — enter text here...";

/// Ground-truth interaction mode for an `[MODE: ASK]` turn (canonical alias onto [`AskWidgetKind`]).
pub type AskInteractionMode = AskWidgetKind;

/// Exhaustive coroutine step effect of a single OODA turn (`Free CoroutineStepEffect ()`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoroutineStepEffect {
    AutoContinueDb,
    SuspendForGuiChoice { lead_in_prose: String, gui_mode: AskInteractionMode },
    YieldToPrompt,
}

impl From<CoroutineStepEffect> for TurnStepDisposition {
    fn from(effect: CoroutineStepEffect) -> Self {
        match effect {
            CoroutineStepEffect::AutoContinueDb => Self::AutoContinueDb,
            CoroutineStepEffect::SuspendForGuiChoice { lead_in_prose, gui_mode } => {
                Self::SuspendForAsk { lead_in_prose, widget: gui_mode }
            }
            CoroutineStepEffect::YieldToPrompt => Self::YieldToPrompt,
        }
    }
}

impl From<TurnStepDisposition> for CoroutineStepEffect {
    fn from(disp: TurnStepDisposition) -> Self {
        match disp {
            TurnStepDisposition::AutoContinueDb => Self::AutoContinueDb,
            TurnStepDisposition::SuspendForAsk { lead_in_prose, widget } => {
                Self::SuspendForGuiChoice { lead_in_prose, gui_mode: widget }
            }
            TurnStepDisposition::YieldToPrompt => Self::YieldToPrompt,
        }
    }
}

/// Append [`NONE_OF_ABOVE_ENTER_TEXT_CHOICE`] to `opts` if an escape hatch is not already present.
#[must_use]
pub fn ensure_none_of_above_escape_choice(mut opts: Vec<String>) -> Vec<String> {
    let has_escape = opts.iter().any(|o| {
        let low = o.to_ascii_lowercase();
        low.starts_with("none of the above") || low.starts_with("other")
    });
    if !has_escape {
        opts.push(NONE_OF_ABOVE_ENTER_TEXT_CHOICE.to_string());
    }
    opts
}

/// Extract the user's clarification text from a completed `Mode::Ask` [`DriverObservation`].
#[must_use]
pub fn extract_clarification_from_ask_observation(obs: &DriverObservation) -> Option<String> {
    if !obs.ok || obs.mode != Mode::Ask {
        return None;
    }
    match &obs.ask_reply {
        Some(AskUserReply::Clarification { clarification }) => return Some(clarification.trim().to_string()),
        Some(AskUserReply::Decision { .. }) => return None,
        None => {}
    }
    if let Some(first_row) = obs.rows.first() {
        if first_row.get(1).and_then(|v| v.as_str()).is_some_and(|s| s.trim().eq_ignore_ascii_case("CLARIFIED")) {
            if let Some(clar_str) = first_row.first().and_then(|v| v.as_str()) {
                return Some(clar_str.trim().to_string());
            }
        }
        if first_row.get(2).and_then(|v| v.as_str()).is_some_and(|s| {
            matches!(s.trim().to_ascii_uppercase().as_str(), "GRANTED" | "DENIED")
        }) {
            return None;
        }
    }
    let trimmed = obs.message.as_deref()?.trim();
    (!trimmed.is_empty() && !matches!(trimmed.to_ascii_uppercase().as_str(), "ALLOW" | "DENY" | "GRANTED" | "DENIED"))
        .then(|| trimmed.to_string())
}

fn has_structured_permission_header(trimmed: &str, keyword: &str) -> bool {
    if trimmed.len() <= keyword.len() || !trimmed.get(..keyword.len()).is_some_and(|p| p.eq_ignore_ascii_case(keyword)) {
        return false;
    }
    let after = &trimmed[keyword.len()..];
    if !after.chars().next().is_some_and(|c| c == ':' || c.is_whitespace()) {
        return false;
    }
    let rest = after.trim_start();
    rest.starts_with(':') || rest.starts_with('—') || rest.starts_with('–') || rest.starts_with("- ") || rest == "-"
}

#[derive(Deserialize)]
struct AskClarifyJsonReply {
    #[serde(default)]
    clarification: Option<String>,
    #[serde(default, alias = "choices", alias = "options")]
    selected: Option<Vec<serde_json::Value>>,
}

#[derive(Deserialize)]
struct AskPermissionJsonReply {
    decision: Option<String>,
    reply: Option<String>,
}

fn parse_decision_keyword(norm_lower: &str, allow_short: bool) -> Option<AskDecision> {
    match norm_lower {
        "allow" | "allowed" | "allow_with_override" | "approve" | "approved" | "yes" => {
            Some(AskDecision::Allow)
        }
        "y" if allow_short => Some(AskDecision::Allow),
        "deny" | "denied" | "require_additional_read" | "reject" | "rejected" | "no" => {
            Some(AskDecision::Deny)
        }
        "n" if allow_short => Some(AskDecision::Deny),
        _ => None,
    }
}

/// Parse and validate a steward/user reply for `[MODE: ASK]` according to [`AskPromptKind`].
pub fn parse_ask_user_reply_for_kind(kind: AskPromptKind, raw: &str) -> Result<AskUserReply> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Empty [MODE: ASK] reply for {:?} prompt", kind);
    }
    let lower = trimmed.to_ascii_lowercase();
    match kind {
        AskPromptKind::Clarification => {
            if let Some(decision) = parse_decision_keyword(&lower, false)
                .or_else(|| has_structured_permission_header(trimmed, "ALLOW").then_some(AskDecision::Allow))
                .or_else(|| has_structured_permission_header(trimmed, "DENY").then_some(AskDecision::Deny))
            {
                return Ok(AskUserReply::Decision { decision, raw_reply: trimmed.to_string() });
            }
            if trimmed.starts_with('{') {
                if let Ok(parsed_perm) = serde_json::from_str::<AskPermissionJsonReply>(trimmed) {
                    if let Some(ref dec_str) = parsed_perm.decision {
                        if let Some(decision) = parse_decision_keyword(&dec_str.trim().to_ascii_lowercase(), false) {
                            return Ok(AskUserReply::Decision {
                                decision,
                                raw_reply: parsed_perm.reply.unwrap_or_else(|| trimmed.to_string()),
                            });
                        }
                    }
                }
                if let Ok(parsed) = serde_json::from_str::<AskClarifyJsonReply>(trimmed) {
                    if let Some(clar_str) = parsed.clarification {
                        let clar_trimmed = clar_str.trim();
                        if clar_trimmed.is_empty() {
                            bail!("Empty `clarification` field in [MODE: ASK] JSON reply");
                        }
                        return Ok(AskUserReply::Clarification { clarification: clar_trimmed.to_string() });
                    }
                    if let Some(arr) = parsed.selected {
                        let joined: Vec<String> = arr
                            .into_iter()
                            .map(|v| v.as_str().map_or_else(|| v.to_string(), |s| s.trim().to_string()))
                            .filter(|s| !s.is_empty())
                            .collect();
                        if !joined.is_empty() {
                            return Ok(AskUserReply::Clarification { clarification: joined.join(", ") });
                        }
                    }
                }
            }
            let body = if trimmed.get(..8).is_some_and(|p| p.eq_ignore_ascii_case("clarify:")) {
                let rest = trimmed[8..].trim();
                if rest.is_empty() {
                    bail!("Empty clarification text after `clarify:` prefix");
                }
                rest.to_string()
            } else {
                trimmed.to_string()
            };
            Ok(AskUserReply::Clarification { clarification: body })
        }
        AskPromptKind::Permission => {
            if trimmed.starts_with('{') {
                let parsed: AskPermissionJsonReply = serde_json::from_str(trimmed)
                    .with_context(|| format!("Invalid JSON in [MODE: ASK] reply: {trimmed:?}"))?;
                let Some(dec_str) = parsed.decision else {
                    bail!("Unrecognized JSON [MODE: ASK] permission reply {trimmed:?}; expected {{\"decision\":\"ALLOW|DENY\"}}");
                };
                let Some(decision) = parse_decision_keyword(&dec_str.trim().to_ascii_lowercase(), true) else {
                    bail!("Unrecognized JSON decision {dec_str:?} in [MODE: ASK] reply; expected ALLOW or DENY");
                };
                return Ok(AskUserReply::Decision {
                    decision,
                    raw_reply: parsed.reply.unwrap_or_else(|| trimmed.to_string()),
                });
            }
            if let Some(decision) = parse_decision_keyword(&lower, true)
                .or_else(|| has_structured_permission_header(trimmed, "DENY").then_some(AskDecision::Deny))
                .or_else(|| has_structured_permission_header(trimmed, "ALLOW").then_some(AskDecision::Allow))
            {
                return Ok(AskUserReply::Decision { decision, raw_reply: trimmed.to_string() });
            }
            bail!("Unrecognized [MODE: ASK] permission reply {trimmed:?}; expected ALLOW, DENY, YES, or NO")
        }
    }
}

/// Strict permission parser for `[MODE: ASK]` replies.
pub fn parse_ask_user_reply(raw: &str) -> Result<AskUserReply> {
    parse_ask_user_reply_for_kind(AskPromptKind::Permission, raw)
}

/// Ground-truth read observation available to the `[MODE: ASK]` widget classifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadObservation<'a> {
    NoReadYet,
    ReadRowsObserved { rows: &'a [Vec<serde_json::Value>] },
}

/// Everything about the observed episode that can influence [`AskInteractionMode`] selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AskObservationState<'a> {
    pub steward_ask_row_seen: bool,
    pub candidate_choices: &'a [String],
    pub read: ReadObservation<'a>,
}

/// Canonical single-source-of-truth classifier for [`AskInteractionMode`].
#[must_use]
pub fn resolve_ask_interaction_mode(state: &AskObservationState<'_>, question: &str) -> AskInteractionMode {
    if let Some(mode) = extract_ask_interaction_mode(question) {
        return mode;
    }
    if classify_ask_prompt_kind(question) == AskPromptKind::Permission {
        return permission_choice(question);
    }
    if state.candidate_choices.len() >= 2 {
        return AskInteractionMode::MultiSelect {
            question: question.trim().to_string(),
            choices: ensure_none_of_above_escape_choice(state.candidate_choices.to_vec()),
        };
    }
    if state.steward_ask_row_seen {
        return permission_choice(question);
    }
    if let ReadObservation::ReadRowsObserved { rows } = state.read {
        if rows.len() >= 2 && question.trim().ends_with('?') {
            let summarized: Vec<String> = rows.iter().take(6).filter_map(|r| summarize_candidate_row_choice(r)).collect();
            if summarized.len() >= 2 {
                return AskInteractionMode::MultiSelect {
                    question: question.trim().to_string(),
                    choices: ensure_none_of_above_escape_choice(summarized),
                };
            }
        }
    }
    AskInteractionMode::ConversationalClarify
}

fn permission_choice(question: &str) -> AskInteractionMode {
    AskInteractionMode::StewardPermissionChoice {
        question: question.trim().to_string(),
        choices: vec![
            "ALLOW — Authorize database write".to_string(),
            "DENY  — Reject and cancel write".to_string(),
            NONE_OF_ABOVE_ENTER_TEXT_CHOICE.to_string(),
        ],
    }
}
