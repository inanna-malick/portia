//! Conversational `[MODE: ASK]` wire payload display formatting ().

use super::AskInteractionMode;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum AskWireWidget {
    Input {
        #[serde(alias = "textbox")]
        input: String,
    },
    Generic {
        #[serde(default, alias = "clarification", alias = "prompt", alias = "title")]
        question: Option<String>,
    },
}

impl AskWireWidget {
    fn prompt_text(&self) -> Option<&str> {
        let raw = match self {
            Self::Input { input } => Some(input.as_str()),
            Self::Generic { question } => question.as_deref(),
        }?;
        let trimmed = raw.trim();
        (!trimmed.is_empty()).then_some(trimmed)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum AskWireEnvelope {
    Elements {
        elements: Vec<AskWireWidget>,
        #[serde(default, alias = "question", alias = "clarification", alias = "prompt")]
        title: Option<String>,
    },
    Single(AskWireWidget),
}

/// Extract an [`AskInteractionMode`] when `question` carries a structured JSON input widget.
#[must_use]
pub fn extract_ask_interaction_mode(question: &str) -> Option<AskInteractionMode> {
    let trimmed = question.trim();
    if !trimmed.starts_with('{') {
        return None;
    }
    let env = serde_json::from_str::<AskWireEnvelope>(trimmed).ok()?;
    let has_prompt = match &env {
        AskWireEnvelope::Single(widget) => widget.prompt_text().is_some(),
        AskWireEnvelope::Elements { elements, title } => {
            elements.iter().any(|w| w.prompt_text().is_some())
                || title.as_deref().is_some_and(|t| !t.trim().is_empty())
        }
    };
    has_prompt.then_some(AskInteractionMode::ConversationalClarify)
}

/// Format a `[MODE: ASK]` payload for human-readable display in the TUI/REPL transcript.
#[must_use]
pub fn format_ask_payload_for_display(payload: &str) -> String {
    let trimmed = payload.trim();
    if trimmed.starts_with('{') {
        if let Ok(env) = serde_json::from_str::<AskWireEnvelope>(trimmed) {
            let extracted = match &env {
                AskWireEnvelope::Single(widget) => widget.prompt_text(),
                AskWireEnvelope::Elements { elements, title } => elements
                    .iter()
                    .find_map(AskWireWidget::prompt_text)
                    .or_else(|| title.as_deref().map(str::trim).filter(|s| !s.is_empty())),
            };
            if let Some(text) = extracted {
                return text.to_string();
            }
        }
    }
    trimmed.to_string()
}

/// Format a `[MODE: ABSTAIN]` payload for human-readable display in the TUI/REPL transcript,
/// unwrapping structured `{"reason": "..."}` JSON envelopes while preserving plain prose.
#[must_use]
pub fn format_abstain_payload_for_display(payload: &str) -> String {
    let trimmed = payload.trim();
    if trimmed.starts_with('{') {
        if let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(trimmed)
        {
            for key in ["reason", "message", "summary", "explanation"] {
                if let Some(text) = map
                    .get(key)
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    return text.to_string();
                }
            }
        }
    }
    trimmed.to_string()
}
