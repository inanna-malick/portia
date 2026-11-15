//! Interactive `[MODE: ASK]` wire widget deserialization (`AskWireWidget`), prompt-kind
//! classification, and human-readable display formatting.

use super::{ensure_none_of_above_escape_choice, AskInteractionMode, AskPromptKind};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum WireOptionItem {
    Str(String),
    Other(serde_json::Value),
}

impl WireOptionItem {
    fn into_non_empty_string(self) -> Option<String> {
        let s = match self {
            Self::Str(s) => s.trim().to_string(),
            Self::Other(val) => val.to_string(),
        };
        (!s.is_empty()).then_some(s)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum AskWireWidget {
    Input {
        #[serde(alias = "textbox")]
        input: String,
    },
    Multi {
        #[serde(alias = "multiselect")]
        multi: String,
        #[serde(default, alias = "candidates", alias = "choices")]
        options: Vec<WireOptionItem>,
    },
    Select {
        #[serde(alias = "choice")]
        select: String,
        #[serde(default, alias = "candidates", alias = "choices")]
        options: Vec<WireOptionItem>,
    },
    Generic {
        #[serde(default, alias = "clarification", alias = "prompt", alias = "title")]
        question: Option<String>,
        #[serde(default, alias = "candidates", alias = "choices")]
        options: Vec<WireOptionItem>,
    },
}

impl AskWireWidget {
    fn is_actionable(&self) -> bool {
        match self {
            Self::Input { .. } | Self::Multi { .. } | Self::Select { .. } => true,
            Self::Generic { question, options } => question.is_some() || !options.is_empty(),
        }
    }

    fn prompt_text(&self) -> Option<&str> {
        let raw = match self {
            Self::Input { input } => Some(input.as_str()),
            Self::Multi { multi, .. } => Some(multi.as_str()),
            Self::Select { select, .. } => Some(select.as_str()),
            Self::Generic { question, .. } => question.as_deref(),
        }?;
        let trimmed = raw.trim();
        (!trimmed.is_empty()).then_some(trimmed)
    }

    fn into_mode(
        self,
        fallback_title: Option<&str>,
        fallback_opts: Vec<WireOptionItem>,
    ) -> Option<AskInteractionMode> {
        let (is_select, prompt, raw_opts) = match self {
            Self::Input { .. } => return Some(AskInteractionMode::ConversationalClarify),
            Self::Multi { multi, options } => (false, Some(multi), options),
            Self::Select { select, options } => (true, Some(select), options),
            Self::Generic { question, options } => (false, question, options),
        };
        let opts: Vec<String> = (if raw_opts.is_empty() {
            fallback_opts
        } else {
            raw_opts
        })
        .into_iter()
        .filter_map(WireOptionItem::into_non_empty_string)
        .collect();
        if opts.len() < 2 {
            return None;
        }
        let choices = ensure_none_of_above_escape_choice(opts);
        let question = prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| fallback_title.map(str::trim).filter(|s| !s.is_empty()))
            .unwrap_or("Select option(s):")
            .to_string();
        Some(if is_select {
            AskInteractionMode::StewardPermissionChoice { question, choices }
        } else {
            AskInteractionMode::MultiSelect { question, choices }
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum AskWireEnvelope {
    Elements {
        elements: Vec<AskWireWidget>,
        #[serde(default, alias = "question", alias = "clarification", alias = "prompt")]
        title: Option<String>,
        #[serde(default, alias = "candidates", alias = "choices")]
        options: Vec<WireOptionItem>,
    },
    Single(AskWireWidget),
}

/// Parse an element-as-key JSON `[MODE: ASK]` payload (`{"multi": "...", "options": [...]}`,
/// `{"select": "...", "options": [...]}`, `{"input": "..."}`, or `{"elements": [...]}`) into
/// an [`AskInteractionMode`].
#[must_use]
pub fn extract_ask_interaction_mode(question: &str) -> Option<AskInteractionMode> {
    let trimmed = question.trim();
    if let Some((q_part, opts_part)) = trimmed.split_once("[Options:") {
        if let Some(inner) = opts_part.strip_suffix(']') {
            let opts: Vec<String> = inner
                .split('|')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect();
            if opts.len() >= 2 {
                let clean_q = q_part.trim();
                let question = if clean_q.is_empty() {
                    "Select option(s):".to_string()
                } else {
                    clean_q.to_string()
                };
                return Some(AskInteractionMode::MultiSelect {
                    question,
                    choices: ensure_none_of_above_escape_choice(opts),
                });
            }
        }
    }
    if !trimmed.starts_with('{') {
        return None;
    }
    match serde_json::from_str::<AskWireEnvelope>(trimmed).ok()? {
        AskWireEnvelope::Single(widget) => widget.into_mode(None, Vec::new()),
        AskWireEnvelope::Elements {
            elements,
            title,
            options,
        } => elements
            .into_iter()
            .find(AskWireWidget::is_actionable)
            .unwrap_or(AskWireWidget::Generic {
                question: None,
                options: Vec::new(),
            })
            .into_mode(title.as_deref(), options),
    }
}

/// Extract arbitrary `1-of-N` candidate choices from a structured JSON `[MODE: ASK]` payload.
#[must_use]
pub fn extract_ask_select_choices(question: &str) -> Option<(String, Vec<String>)> {
    match extract_ask_interaction_mode(question)? {
        AskInteractionMode::StewardPermissionChoice { question, choices }
        | AskInteractionMode::MultiSelect { question, choices } => Some((question, choices)),
        AskInteractionMode::ConversationalClarify => None,
    }
}

/// Format an `[MODE: ASK]` payload for human-readable display in the TUI/REPL transcript.
#[must_use]
pub fn format_ask_payload_for_display(payload: &str) -> String {
    let trimmed = payload.trim();
    if let Some(mode) = extract_ask_interaction_mode(trimmed) {
        match mode {
            AskInteractionMode::StewardPermissionChoice { question, choices }
            | AskInteractionMode::MultiSelect { question, choices } => {
                let display_opts: Vec<&str> = choices
                    .iter()
                    .map(String::as_str)
                    .filter(|s| {
                        let low = s.to_ascii_lowercase();
                        !low.starts_with("none of the above") && !low.starts_with("other")
                    })
                    .collect();
                return if display_opts.is_empty() {
                    question
                } else {
                    format!("{} [{}]", question, display_opts.join(" | "))
                };
            }
            AskInteractionMode::ConversationalClarify => {}
        }
    }
    if trimmed.starts_with('{') {
        if let Ok(env) = serde_json::from_str::<AskWireEnvelope>(trimmed) {
            let extracted = match &env {
                AskWireEnvelope::Single(widget) => widget.prompt_text(),
                AskWireEnvelope::Elements {
                    elements, title, ..
                } => elements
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

#[derive(Deserialize)]
struct AskKindWireProbe {
    #[serde(default)]
    kind: Option<String>,
    #[serde(default, alias = "decision")]
    select: Option<serde_json::Value>,
    #[serde(default, alias = "candidates", alias = "multi", alias = "input")]
    clarification: Option<serde_json::Value>,
}

/// Canonical inline header tag marking a free-text `[MODE: ASK]` payload as a Steward permission prompt.
pub const ASK_PERMISSION_HEADER_TAG: &str = "[permission]";

fn contains_ascii_case_insensitive(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    hb.windows(nb.len()).any(|win| win.eq_ignore_ascii_case(nb))
}

/// Classify a `[MODE: ASK]` payload into [`AskPromptKind::Permission`] vs [`AskPromptKind::Clarification`].
#[must_use]
pub fn classify_ask_prompt_kind(question: &str) -> AskPromptKind {
    let trimmed = question.trim();
    if trimmed.starts_with('{') {
        if let Ok(probe) = serde_json::from_str::<AskKindWireProbe>(trimmed) {
            if let Some(k) = probe.kind.as_deref().map(str::trim) {
                if k.eq_ignore_ascii_case("clarification") || k.eq_ignore_ascii_case("clarify") {
                    return AskPromptKind::Clarification;
                }
                if k.eq_ignore_ascii_case("permission") {
                    return AskPromptKind::Permission;
                }
            }
            if probe.select.is_some() {
                return AskPromptKind::Permission;
            }
            if probe.clarification.is_some() {
                return AskPromptKind::Clarification;
            }
        }
    }
    if contains_ascii_case_insensitive(trimmed, ASK_PERMISSION_HEADER_TAG) {
        return AskPromptKind::Permission;
    }
    AskPromptKind::Clarification
}

#[must_use]
pub fn summarize_candidate_row_choice(row: &[serde_json::Value]) -> Option<String> {
    let mut parts = Vec::with_capacity(3);
    for cell in row {
        let text = match cell {
            serde_json::Value::Null
            | serde_json::Value::Array(_)
            | serde_json::Value::Object(_) => continue,
            serde_json::Value::String(s) => {
                let t = s.trim();
                if t.is_empty() {
                    continue;
                }
                t.to_string()
            }
            serde_json::Value::Number(n) => n.to_string(),
            serde_json::Value::Bool(b) => b.to_string(),
        };
        parts.push(text);
        if parts.len() == 3 {
            break;
        }
    }
    match parts.len() {
        0 => None,
        1 => Some(parts.remove(0)),
        _ => Some(format!("{} ({})", parts[0], parts[1..].join(" · "))),
    }
}
