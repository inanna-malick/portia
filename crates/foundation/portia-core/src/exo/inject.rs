//! Closed algebraic turn-actuation sum types (`ExoGuidedTurnMode`: `SeededThink` vs `GuidedReplay`),
//! validated Markdown thinking stems (`ThinkStem`), verified worker wire contracts
//! (`ExoTurnActuationWire`), and exhaustive turn-provenance discrimination (`ExoTurnOrigin`).

use super::{
    decode_strict_json_object, ExoChannel, INKLING_NATURAL_VOCAB_LIMIT,
};
use crate::CoreProtocolError;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Exhaustive causal provenance of a completed `Exo` turn (`0` free-form `&str` tags).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ExoTurnOrigin {
    /// Standard un-intervened model turn (`Stock`).
    #[default]
    Stock,
    /// Counterfactual or batched sibling turn steered via `Visit-41` QR deflation (`DeflatedSibling`).
    DeflatedSibling,
    /// Surgical `<|content_thinking|>` stem prefill followed by autonomous continuation & opcode selection (`SeededThink`).
    SeededThink,
    /// Teacher-forced complete assistant turn (`{ thinking, plan?, channel, payload }`, `GuidedReplay`).
    GuidedReplay,
}

impl ExoTurnOrigin {
    pub const ALL: [Self; 4] = [
        Self::Stock,
        Self::DeflatedSibling,
        Self::SeededThink,
        Self::GuidedReplay,
    ];

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::DeflatedSibling => "deflated_sibling",
            Self::SeededThink => "seeded_think",
            Self::GuidedReplay => "guided_replay",
        }
    }

    /// Returns `true` iff the model autonomously chose the outbound `ExoChannel` opcode on its own
    /// manifold (`Stock | DeflatedSibling | SeededThink`), and `false` for teacher-forced
    /// `GuidedReplay` turns (preventing `D1` Fit/Guard calibration miners from conflating
    /// operator-authored prose/opcodes with autonomous coda decisions).
    #[inline]
    #[must_use]
    pub const fn is_autonomous_coda(self) -> bool {
        match self {
            Self::Stock | Self::DeflatedSibling | Self::SeededThink => true,
            Self::GuidedReplay => false,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_stock_ref(&self) -> bool {
        matches!(self, Self::Stock)
    }
}

impl fmt::Display for ExoTurnOrigin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ExoTurnOrigin {
    type Err = CoreProtocolError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "stock" => Ok(Self::Stock),
            "deflated_sibling" => Ok(Self::DeflatedSibling),
            "seeded_think" => Ok(Self::SeededThink),
            "guided_replay" => Ok(Self::GuidedReplay),
            other => Err(CoreProtocolError::BoundaryViolation(format!(
                "invalid ExoTurnOrigin {other:?}; expected stock, deflated_sibling, seeded_think, or guided_replay"
            ))),
        }
    }
}

/// Validated non-empty, NUL-free inner Markdown `<|content_thinking|>` stem for `SeededThink`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ThinkStem(String);

impl ThinkStem {
    /// Normalize `\r\n` line endings to `\n` without stripping trailing `\n` pivots, and reject
    /// empty strings, NUL/bare-CR control bytes, or outer `tml_v0` `<|content_thinking|>` framing tags.
    pub fn try_new(raw: impl Into<String>) -> Result<Self, CoreProtocolError> {
        let s = raw.into();
        let normalized = if s.contains("\r\n") {
            s.replace("\r\n", "\n")
        } else {
            s
        };
        if normalized.is_empty() {
            return Err(CoreProtocolError::BoundaryViolation(
                "ThinkStem must not be empty".to_string(),
            ));
        }
        if normalized.contains('\0') {
            return Err(CoreProtocolError::BoundaryViolation(
                "ThinkStem must not contain NUL ('\\0') bytes".to_string(),
            ));
        }
        if normalized.contains('\r') {
            return Err(CoreProtocolError::BoundaryViolation(
                "ThinkStem must not contain bare '\\r' carriage returns".to_string(),
            ));
        }
        let trimmed_start = normalized.trim_start();
        if trimmed_start.starts_with("<|message_model|>")
            || trimmed_start.starts_with("<|content_thinking|>")
        {
            return Err(CoreProtocolError::BoundaryViolation(
                "ThinkStem must contain inner Markdown thinking text without outer `<|message_model|>` or `<|content_thinking|>` envelope tags".to_string(),
            ));
        }
        Ok(Self(normalized))
    }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    #[inline]
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl AsRef<str> for ThinkStem {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ThinkStem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl TryFrom<String> for ThinkStem {
    type Error = CoreProtocolError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::try_new(value)
    }
}

impl From<ThinkStem> for String {
    fn from(stem: ThinkStem) -> Self {
        stem.0
    }
}

/// Unverified `--assistant-turn-json` payload representation before `ExoWireProfile` validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ExoGuidedPayloadInput {
    /// Exact wire-formatted payload string for the active `ExoWireProfile`.
    WireText(String),
    /// Structured JSON object allowed strictly on `ExoWireProfile::LegacyJson` JSON-object channels.
    StructuredJson(serde_json::Map<String, serde_json::Value>),
}

/// Boundary specification parsed from `--assistant-turn-json <PATH>` (`{ thinking, plan?, channel, payload }`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExoAssistantTurnSpec {
    #[serde(default, alias = "orient_thinking_md")]
    pub thinking: String,
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "plan_section_md")]
    pub plan: Option<String>,
    pub channel: ExoChannel,
    pub payload: ExoGuidedPayloadInput,
}

impl ExoAssistantTurnSpec {
    /// Parse `--assistant-turn-json` strictly, rejecting duplicate JSON keys at every nesting depth
    /// and unknown top-level fields.
    pub fn from_json_str(raw: &str) -> Result<Self, CoreProtocolError> {
        let strict_obj = decode_strict_json_object(raw)?;
        serde_json::from_value(serde_json::Value::Object(strict_obj)).map_err(|err| {
            CoreProtocolError::BoundaryViolation(format!("invalid assistant turn JSON: {err}"))
        })
    }
}

/// Closed 2-variant algebraic sum type representing a surgical turn-injection request (`0` Option-bags).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", content = "spec", rename_all = "snake_case")]
pub enum ExoGuidedTurnMode {
    /// Prefill a constrained Markdown `<|content_thinking|>` stem and let Inkling complete
    /// `<think>`, `ExoChannel` opcode, and payload natively (`--seed-think` / `--seed-think-file`).
    SeededThink(ThinkStem),
    /// Teacher-force and replay a verified assistant turn (`--assistant-turn-json`).
    GuidedReplay(ExoAssistantTurnSpec),
}

impl ExoGuidedTurnMode {
    #[inline]
    #[must_use]
    pub const fn turn_origin(&self) -> ExoTurnOrigin {
        match self {
            Self::SeededThink(_) => ExoTurnOrigin::SeededThink,
            Self::GuidedReplay(_) => ExoTurnOrigin::GuidedReplay,
        }
    }
}

fn validate_natural_token_slice(tokens: &[u32], field: &str) -> Result<(), CoreProtocolError> {
    for (idx, &tid) in tokens.iter().enumerate() {
        if tid >= INKLING_NATURAL_VOCAB_LIMIT {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{field}[{idx}] carries reserved/control token ID {tid} >= {INKLING_NATURAL_VOCAB_LIMIT}"
            )));
        }
    }
    Ok(())
}

/// Verified wire specification for `SeededThink` carried on `ExoIsaTurnRequestSpec`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExoSeededThinkWireSpec {
    pub stem_markdown: ThinkStem,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stem_token_ids: Vec<u32>,
}

impl ExoSeededThinkWireSpec {
    pub fn validate(&self, context: &str) -> Result<(), CoreProtocolError> {
        validate_natural_token_slice(&self.stem_token_ids, &format!("{context}.stem_token_ids"))
    }
}

/// Verified wire specification for `GuidedReplay` carried on `ExoIsaTurnRequestSpec`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExoGuidedReplayWireSpec {
    #[serde(default)]
    pub orient_thinking_md: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub orient_token_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_body_md: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plan_body_token_ids: Vec<u32>,
    pub channel: ExoChannel,
    pub raw_payload: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub payload_token_ids: Vec<u32>,
}

impl ExoGuidedReplayWireSpec {
    pub fn validate(&self, context: &str) -> Result<(), CoreProtocolError> {
        if self.orient_thinking_md.contains('\0')
            || self.raw_payload.contains('\0')
            || self
                .plan_body_md
                .as_deref()
                .is_some_and(|p| p.contains('\0'))
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context} contains forbidden NUL ('\\0') byte"
            )));
        }
        if self.plan_body_md.is_none() && !self.plan_body_token_ids.is_empty() {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.plan_body_token_ids must be empty when plan_body_md is None"
            )));
        }
        validate_natural_token_slice(
            &self.orient_token_ids,
            &format!("{context}.orient_token_ids"),
        )?;
        validate_natural_token_slice(
            &self.plan_body_token_ids,
            &format!("{context}.plan_body_token_ids"),
        )?;
        validate_natural_token_slice(
            &self.payload_token_ids,
            &format!("{context}.payload_token_ids"),
        )?;
        Ok(())
    }
}

/// Closed 2-variant turn-actuation wire contract on `ExoIsaTurnRequestSpec` (`0` Option-bags).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ExoTurnActuationWire {
    SeededThink(ExoSeededThinkWireSpec),
    GuidedReplay(ExoGuidedReplayWireSpec),
}

impl ExoTurnActuationWire {
    #[inline]
    #[must_use]
    pub const fn turn_origin(&self) -> ExoTurnOrigin {
        match self {
            Self::SeededThink(_) => ExoTurnOrigin::SeededThink,
            Self::GuidedReplay(_) => ExoTurnOrigin::GuidedReplay,
        }
    }

    pub fn validate(&self, context: &str) -> Result<(), CoreProtocolError> {
        match self {
            Self::SeededThink(spec) => spec.validate(context),
            Self::GuidedReplay(spec) => spec.validate(context),
        }
    }
}
