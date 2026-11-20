//! Interactive `[MODE: ASK]` conversational clarification and out-of-context `[MODE: WRITE]`
//! confirmation reply types (`AskUserReply`, `CoroutineStepEffect`).

pub mod widget;
#[cfg(test)]
mod tests;

pub use portia_core::{WriteConfirmReply, WriteConfirmState};
pub use widget::{extract_ask_interaction_mode, format_ask_payload_for_display};

use super::observation::DriverObservation;
use anyhow::{bail, Result};
use portia_core::Mode;
use portia_runtime::{AskWidgetKind, TurnStepDisposition};
use serde::{Deserialize, Serialize};

/// Structured interactive response recorded on a `Mode::Ask` or `Mode::Write` [`DriverObservation`].
///
/// Note that [`WriteConfirmReply::Approve`] produces a normal committed [`DriverObservation::ok_write`]
/// with `ask_reply: None` so `yolo: false` (`Approve`) and `yolo: true` emit **100% byte-identical**
/// observations and `<tool_response>` wire chunks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AskUserReply {
    Clarification { clarification: String },
    PrematureNudge { message: String },
    YieldedToUser,
    WriteVetoed,
    WriteRevised { operator_note: String },
}

/// Ground-truth interaction mode for a suspended turn (canonical alias onto [`AskWidgetKind`]).
pub type AskInteractionMode = AskWidgetKind;

/// Exhaustive coroutine step effect of a single OODA turn (`Free CoroutineStepEffect ()`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoroutineStepEffect {
    AutoContinueDb,
    SuspendForGuiChoice {
        lead_in_prose: String,
        gui_mode: AskInteractionMode,
    },
    YieldToPrompt,
}

impl From<CoroutineStepEffect> for TurnStepDisposition {
    fn from(effect: CoroutineStepEffect) -> Self {
        match effect {
            CoroutineStepEffect::AutoContinueDb => Self::AutoContinueDb,
            CoroutineStepEffect::SuspendForGuiChoice {
                lead_in_prose,
                gui_mode,
            } => Self::SuspendForAsk {
                lead_in_prose,
                widget: gui_mode,
            },
            CoroutineStepEffect::YieldToPrompt => Self::YieldToPrompt,
        }
    }
}

impl From<TurnStepDisposition> for CoroutineStepEffect {
    fn from(disp: TurnStepDisposition) -> Self {
        match disp {
            TurnStepDisposition::AutoContinueDb => Self::AutoContinueDb,
            TurnStepDisposition::SuspendForAsk {
                lead_in_prose,
                widget,
            } => Self::SuspendForGuiChoice {
                lead_in_prose,
                gui_mode: widget,
            },
            TurnStepDisposition::YieldToPrompt => Self::YieldToPrompt,
        }
    }
}

#[derive(Deserialize)]
struct AskClarifyJsonReply {
    #[serde(default)]
    clarification: Option<String>,
    #[serde(default, alias = "choices", alias = "options")]
    selected: Option<Vec<serde_json::Value>>,
}

/// Parse and validate a user clarification reply for `[MODE: ASK]`.
pub fn parse_clarification_reply(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Empty [MODE: ASK] clarification reply");
    }
    if trimmed.starts_with('{') {
        if let Ok(parsed) = serde_json::from_str::<AskClarifyJsonReply>(trimmed) {
            if let Some(clar_str) = parsed.clarification {
                let clar_trimmed = clar_str.trim();
                if clar_trimmed.is_empty() {
                    bail!("Empty `clarification` field in [MODE: ASK] JSON reply");
                }
                return Ok(clar_trimmed.to_string());
            }
            if let Some(arr) = parsed.selected {
                let joined: Vec<String> = arr
                    .into_iter()
                    .map(|v| {
                        v.as_str()
                            .map_or_else(|| v.to_string(), |s| s.trim().to_string())
                    })
                    .filter(|s| !s.is_empty())
                    .collect();
                if !joined.is_empty() {
                    return Ok(joined.join(", "));
                }
            }
        }
    }
    if trimmed
        .get(..8)
        .is_some_and(|p| p.eq_ignore_ascii_case("clarify:"))
    {
        let rest = trimmed[8..].trim();
        if rest.is_empty() {
            bail!("Empty clarification text after `clarify:` prefix");
        }
        return Ok(rest.to_string());
    }
    Ok(trimmed.to_string())
}

/// Parse a user reply on `[MODE: ASK]` into [`AskUserReply::Clarification`].
pub fn parse_ask_user_reply(raw: &str) -> Result<AskUserReply> {
    Ok(AskUserReply::Clarification {
        clarification: parse_clarification_reply(raw)?,
    })
}

/// Extract the user's clarification text from a completed `Mode::Ask` [`DriverObservation`].
#[must_use]
pub fn extract_clarification_from_ask_observation(obs: &DriverObservation) -> Option<String> {
    if !obs.ok || obs.mode != Mode::Ask {
        return None;
    }
    match &obs.ask_reply {
        Some(AskUserReply::Clarification { clarification }) => {
            return Some(clarification.trim().to_string());
        }
        Some(
            AskUserReply::PrematureNudge { .. }
            | AskUserReply::YieldedToUser
            | AskUserReply::WriteVetoed
            | AskUserReply::WriteRevised { .. },
        ) => return None,
        None => {}
    }
    if let Some(first_row) = obs.rows.first() {
        if first_row
            .get(1)
            .and_then(|v| v.as_str())
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("CLARIFIED"))
        {
            if let Some(clar_str) = first_row.first().and_then(|v| v.as_str()) {
                return Some(clar_str.trim().to_string());
            }
        }
    }
    let trimmed = obs.message.as_deref()?.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}
