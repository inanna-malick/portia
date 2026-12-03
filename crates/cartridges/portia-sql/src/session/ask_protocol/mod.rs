//! Interactive `[MODE: Ask]` conversational clarification and out-of-context `[MODE: Write]`
//! confirmation reply types (`AskUserReply`, `CoroutineStepEffect`).

pub mod widget;
#[cfg(test)]
mod tests;

pub use portia_core::{WriteConfirmReply, WriteConfirmState};
pub use widget::{
    extract_ask_interaction_mode, format_abstain_payload_for_display,
    format_ask_payload_for_display,
};

use super::observation::DriverObservation;
use anyhow::{bail, Result};
use portia_core::Mode;
use portia_runtime::{AskWidgetKind, TurnStepDisposition};
use serde::{Deserialize, Serialize};

/// Structured interactive response recorded on a `Mode::Ask` or `Mode::Write` [`DriverObservation`].
///
/// Note that [`WriteConfirmReply::Approve`] produces a normal committed [`DriverObservation::ok_committed_write`]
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

/// Parse and validate a user clarification reply for `[MODE: Ask]`.
pub fn parse_clarification_reply(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Empty [MODE: Ask] clarification reply");
    }
    if trimmed.starts_with('{') {
        if let Ok(parsed) = serde_json::from_str::<AskClarifyJsonReply>(trimmed) {
            if let Some(clar_str) = parsed.clarification {
                let clar_trimmed = clar_str.trim();
                if clar_trimmed.is_empty() {
                    bail!("Empty `clarification` field in [MODE: Ask] JSON reply");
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

/// Parse a user reply on `[MODE: Ask]` into [`AskUserReply::Clarification`].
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
            let trimmed = clarification.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        }
        Some(
            AskUserReply::PrematureNudge { .. }
            | AskUserReply::YieldedToUser
            | AskUserReply::WriteVetoed
            | AskUserReply::WriteRevised { .. },
        )
        | None => None,
    }
}
