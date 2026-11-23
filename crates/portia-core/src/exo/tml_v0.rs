//! Verified `Inkling` `tml_v0` control tokens (`200000..200057`), `TmlReasoningEffort`
//! (`MilliScalar`), `TmlRouteTag`, duplicate-key-rejecting `TmlToolCallWire`, and 1-RTT
//! `GenerateSpan` / `ReplayFromSnapshot` coupler specs (`ADR-01`, `ADR-06`, `ADR-08`).

use super::ExoRoleEnvelope;
use crate::{CartridgeBank, CoreProtocolError, GrammarCartridgeSpec, PenOwner};
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::fmt;

pub const INKLING_VOCAB_SIZE: usize = 201_024;
pub const INKLING_UNPADDED_VOCAB_SIZE: usize = 200_058;
pub const INKLING_NATURAL_VOCAB_LIMIT: u32 = 199_998;
pub const INKLING_SWA_WINDOW_TOKENS: usize = 1_024;
pub const MAX_INKLING_THINKING_SPAN_TOKENS: usize = 4_096;

pub const TOK_MESSAGE_USER: u32 = 200_000;
pub const TOK_MESSAGE_MODEL: u32 = 200_001;
pub const TOK_MESSAGE_SYSTEM: u32 = 200_002;
pub const TOK_MESSAGE_TOOL: u32 = 200_003;
pub const TOK_CONTENT_TEXT: u32 = 200_004;
pub const TOK_CONTENT_IMAGE: u32 = 200_005;
pub const TOK_MODEL_END_SAMPLING: u32 = 200_006;
pub const TOK_CONTENT_THINKING: u32 = 200_008;
pub const TOK_END_MESSAGE: u32 = 200_010;
pub const TOK_CONTENT_TOOL_ERROR: u32 = 200_022;
pub const TOK_CONTENT_XML: u32 = 200_024;
pub const TOK_INVOKE_TOOL_JSON: u32 = 200_049;
/// Reserved by `Inkling2Processor` (`image_token = <|unused_200054|>`). Never allocate on text/tool wire.
pub const TOK_IMAGE_PLACEHOLDER: u32 = 200_054;
pub const TOK_INVOKE_TOOL_TEXT: u32 = 200_057;

/// Fixed-point `[0.0, 1.0)` scalar encoded in exact thousandths (`0 .. 1_000`),
/// keeping `TmlReasoningEffort` `Copy + Eq + Ord + Hash` without IEEE-754 `NaN` or rounding drift.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct MilliScalar(u16);

impl MilliScalar {
    pub const EXCLUSIVE_MAX: u16 = 1_000;

    #[inline]
    #[must_use]
    pub const fn try_new(milli: u16) -> Option<Self> {
        if milli < Self::EXCLUSIVE_MAX {
            Some(Self(milli))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn get_milli(self) -> u16 {
        self.0
    }

    #[inline]
    #[must_use]
    pub fn as_f64(self) -> f64 {
        f64::from(self.0) / 1_000.0
    }
}

impl<'de> Deserialize<'de> for MilliScalar {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u16::deserialize(deserializer)?;
        Self::try_new(raw).ok_or_else(|| {
            de::Error::custom(format!(
                "MilliScalar {raw} out of half-open range 0..{}",
                Self::EXCLUSIVE_MAX
            ))
        })
    }
}

impl fmt::Display for MilliScalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let whole = self.0 / 1_000;
        let rem = self.0 % 1_000;
        if rem == 0 {
            write!(f, "{whole}.0")
        } else if rem.is_multiple_of(100) {
            write!(f, "{whole}.{}", rem / 100)
        } else if rem.is_multiple_of(10) {
            write!(f, "{whole}.{:02}", rem / 10)
        } else {
            write!(f, "{whole}.{rem:03}")
        }
    }
}

/// Explicit `tml_v0` continuous thinking-effort level in `[0.0, 1.0)` (`ADR-01`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TmlReasoningEffort(pub MilliScalar);

impl TmlReasoningEffort {
    pub const NONE: Self = Self(MilliScalar(0));
    pub const MINIMAL: Self = Self(MilliScalar(100));
    pub const LOW: Self = Self(MilliScalar(200));
    pub const MEDIUM: Self = Self(MilliScalar(700));
    pub const HIGH: Self = Self(MilliScalar(900));
    pub const XHIGH: Self = Self(MilliScalar(990));

    #[must_use]
    pub const fn from_milli(milli: u16) -> Option<Self> {
        match MilliScalar::try_new(milli) {
            Some(ms) => Some(Self(ms)),
            None => None,
        }
    }

    #[must_use]
    pub fn parse_preset_or_decimal(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Some(Self::NONE),
            "minimal" => Some(Self::MINIMAL),
            "low" => Some(Self::LOW),
            "medium" => Some(Self::MEDIUM),
            "high" => Some(Self::HIGH),
            "xhigh" => Some(Self::XHIGH),
            other => {
                let val: f64 = other.parse().ok()?;
                if !val.is_finite() || !(0.0..1.0).contains(&val) {
                    return None;
                }
                let rounded = (val * 1_000.0).round() as u16;
                Self::from_milli(rounded)
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn milli(self) -> MilliScalar {
        self.0
    }
}

impl Default for TmlReasoningEffort {
    fn default() -> Self {
        Self::HIGH
    }
}

impl fmt::Display for TmlReasoningEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Native `tml_v0` assistant action content route tag (`ADR-01`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TmlRouteTag {
    /// `<|content_text|>...<|end_message|>` (`200_004`).
    ContentText,
    /// `<|content_invoke_tool_json|>...<|end_message|>` (`200_049`).
    InvokeToolJson,
    /// `<|content_invoke_tool_text|>...<|end_message|>` (`200_057`).
    InvokeToolText,
}

impl TmlRouteTag {
    #[inline]
    #[must_use]
    pub const fn open_token_id(self) -> u32 {
        match self {
            Self::ContentText => TOK_CONTENT_TEXT,
            Self::InvokeToolJson => TOK_INVOKE_TOOL_JSON,
            Self::InvokeToolText => TOK_INVOKE_TOOL_TEXT,
        }
    }

    #[inline]
    #[must_use]
    pub const fn open_token_str(self) -> &'static str {
        match self {
            Self::ContentText => "<|content_text|>",
            Self::InvokeToolJson => "<|content_invoke_tool_json|>",
            Self::InvokeToolText => "<|content_invoke_tool_text|>",
        }
    }

    #[inline]
    #[must_use]
    pub const fn close_token_id(self) -> u32 {
        TOK_END_MESSAGE
    }

    #[inline]
    #[must_use]
    pub const fn close_token_str(self) -> &'static str {
        "<|end_message|>"
    }
}

struct StrictJsonValue(Value);

impl<'de> Deserialize<'de> for StrictJsonValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StrictVisitor;

        impl<'de> Visitor<'de> for StrictVisitor {
            type Value = StrictJsonValue;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a valid JSON value without duplicate object keys")
            }

            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Bool(v)))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Number(v.into())))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Number(v.into())))
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                let n = serde_json::Number::from_f64(v)
                    .ok_or_else(|| E::custom("non-finite JSON number"))?;
                Ok(StrictJsonValue(Value::Number(n)))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::String(v.to_owned())))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::String(v)))
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Null))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Null))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::new();
                while let Some(StrictJsonValue(elem)) = seq.next_element()? {
                    items.push(elem);
                }
                Ok(StrictJsonValue(Value::Array(items)))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = Map::new();
                let mut seen = BTreeSet::new();
                while let Some((key, StrictJsonValue(val))) = map.next_entry::<String, StrictJsonValue>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!("duplicate JSON object key {key:?}")));
                    }
                    out.insert(key, val);
                }
                Ok(StrictJsonValue(Value::Object(out)))
            }
        }

        deserializer.deserialize_any(StrictVisitor)
    }
}

/// Native `tml_v0` `<|content_invoke_tool_json|>` payload (`{"name": ..., "args": {...}}`)
/// accepting either outer key order (`{"name","args"}` or `{"args","name"}`) while rejecting
/// duplicate keys, unknown outer keys, and non-object `args` fail-closed (`ADR-01`, `ADR-06`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TmlToolCallWire {
    pub name: String,
    pub args: Map<String, Value>,
}

impl TmlToolCallWire {
    pub fn parse_strict(raw: &str) -> Result<Self, CoreProtocolError> {
        serde_json::from_str(raw.trim()).map_err(|err| {
            CoreProtocolError::BoundaryViolation(format!("invalid tml_v0 tool call JSON: {err}"))
        })
    }
}

impl<'de> Deserialize<'de> for TmlToolCallWire {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let StrictJsonValue(root) = StrictJsonValue::deserialize(deserializer)?;
        let Value::Object(mut obj) = root else {
            return Err(de::Error::custom("expected JSON object for TmlToolCallWire"));
        };
        if obj.len() != 2 {
            return Err(de::Error::custom(
                "TmlToolCallWire requires exactly two outer fields: \"name\" and \"args\"",
            ));
        }
        let Some(Value::String(name)) = obj.remove("name") else {
            return Err(de::Error::custom("missing or non-string \"name\" field"));
        };
        if name.trim().is_empty() {
            return Err(de::Error::custom("\"name\" field must be non-empty"));
        }
        let Some(Value::Object(args)) = obj.remove("args") else {
            return Err(de::Error::custom("missing or non-object \"args\" field"));
        };
        Ok(Self { name, args })
    }
}

/// Pre-action `<|content_thinking|>...<|end_message|>` budget, mandatory `tml_v0` reasoning
/// effort, and post-turn rollback flag (`ADR-01`, `ADR-06`, `ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinkingSpanSpec {
    pub bank: CartridgeBank,
    pub effort: TmlReasoningEffort,
    pub max_tokens: usize,
    pub strip_completed_thinking_from_kv: bool,
}

impl ThinkingSpanSpec {
    #[must_use]
    pub const fn new(
        bank: CartridgeBank,
        effort: TmlReasoningEffort,
        max_tokens: usize,
    ) -> Self {
        Self {
            bank,
            effort,
            max_tokens: if max_tokens > MAX_INKLING_THINKING_SPAN_TOKENS {
                MAX_INKLING_THINKING_SPAN_TOKENS
            } else {
                max_tokens
            },
            strip_completed_thinking_from_kv: true,
        }
    }
}

/// Single routed tool or text branch inside `WorkerRequest::GenerateSpan` (`ADR-06`).
///
/// Outbound generation locks the causal outer prefix `{"name":"<tool>","args":` inside
/// `header_prefix_text` / `header_token_ids` so the GPU worker routes those `1–2` header tokens
/// under `OrientTrunk` *before* `args` begins, then switches immediately to `(payload_bank,
/// grammar_spec)` until `TOK_END_MESSAGE (200_010)`. Inbound `TmlToolCallWire::parse_strict`
/// continues accepting either outer `{"name","args"}` or `{"args","name"}` key order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutedSpanBranch {
    pub branch_id: String,
    pub route: TmlRouteTag,
    pub header_prefix_text: String,
    pub header_token_ids: Vec<u32>,
    pub payload_bank: CartridgeBank,
    pub grammar_spec: GrammarCartridgeSpec,
    pub max_payload_tokens: usize,
}

/// Strongly-typed identifier of a saved worker `TurnBoundarySnapshot` (`ADR-08`).
#[repr(transparent)]
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SnapshotId(pub String);

impl SnapshotId {
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SnapshotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Coalesced `(bank, pen, token_ids)` suffix span replayed after rolling back to a
/// `TurnBoundarySnapshot` (`ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplaySuffixSpan {
    pub bank: CartridgeBank,
    pub pen: PenOwner,
    pub token_ids: Vec<u32>,
}

/// Token-range and wire-envelope witness violations (`ADR-12`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
pub enum TokenFramingError {
    #[error(
        "plain BPE token at index {index} carries reserved/control ID {token_id} >= INKLING_NATURAL_VOCAB_LIMIT ({INKLING_NATURAL_VOCAB_LIMIT})"
    )]
    ControlOrReservedToken { index: usize, token_id: u32 },
    #[error("invalid framed tml_v0 wire token sequence: {detail}")]
    InvalidFramedWire { detail: String },
}

impl From<TokenFramingError> for CoreProtocolError {
    fn from(err: TokenFramingError) -> Self {
        Self::BoundaryViolation(err.to_string())
    }
}

/// Validate that `tokens` is a structurally well-formed `tml_v0` framed wire sequence (`ADR-12`):
/// - Rejects empty sequences, `TOK_IMAGE_PLACEHOLDER (200_054)`, out-of-range IDs
///   `>= INKLING_UNPADDED_VOCAB_SIZE (200_058)`, and reserved `<|unused_*|>` IDs outside the
///   legal `tml_v0` wire control set,
/// - Rejects unframed leading plain BPE tokens (`tokens[0] < 199_998`),
/// - Requires every opened content span to close with `TOK_END_MESSAGE (200_010)` (optionally
///   followed by `TOK_MODEL_END_SAMPLING (200_006)` or another framed block).
pub fn validate_framed_wire(tokens: &[u32]) -> Result<(), TokenFramingError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Cursor {
        Boundary,
        SystemHeaderLabel,
        RoleOpened,
        InsideContent,
    }

    if tokens.is_empty() {
        return Err(TokenFramingError::InvalidFramedWire {
            detail: "framed wire token slice must not be empty".to_string(),
        });
    }
    let mut cursor = Cursor::Boundary;
    for (idx, &tok) in tokens.iter().enumerate() {
        if tok == TOK_IMAGE_PLACEHOLDER || tok >= INKLING_UNPADDED_VOCAB_SIZE as u32 {
            return Err(TokenFramingError::InvalidFramedWire {
                detail: format!("forbidden or out-of-vocab token {tok} at index {idx}"),
            });
        }
        if tok < INKLING_NATURAL_VOCAB_LIMIT {
            match cursor {
                // `RoleOpened` permits native `tml_v0` header names (`<|message_model|>{fn.name}<|content_invoke_tool_json|>`
                // and `<|message_tool|>{fn.name}<|content_text|>`); closing `<|end_message|>` still requires `InsideContent`.
                Cursor::InsideContent | Cursor::SystemHeaderLabel | Cursor::RoleOpened => {}
                Cursor::Boundary => {
                    return Err(TokenFramingError::InvalidFramedWire {
                        detail: format!(
                            "unframed plain BPE token {tok} outside content block at index {idx}"
                        ),
                    });
                }
            }
            continue;
        }
        match tok {
            TOK_MESSAGE_SYSTEM => {
                if cursor != Cursor::Boundary {
                    return Err(TokenFramingError::InvalidFramedWire {
                        detail: format!("nested <|message_system|> at index {idx}"),
                    });
                }
                cursor = Cursor::SystemHeaderLabel;
            }
            TOK_MESSAGE_USER | TOK_MESSAGE_MODEL | TOK_MESSAGE_TOOL => {
                if cursor != Cursor::Boundary {
                    return Err(TokenFramingError::InvalidFramedWire {
                        detail: format!("nested role message opener {tok} at index {idx}"),
                    });
                }
                cursor = Cursor::RoleOpened;
            }
            TOK_CONTENT_XML => {
                if !matches!(cursor, Cursor::SystemHeaderLabel | Cursor::RoleOpened) {
                    return Err(TokenFramingError::InvalidFramedWire {
                        detail: format!("unexpected <|content_xml|> at index {idx}"),
                    });
                }
                cursor = Cursor::InsideContent;
            }
            TOK_CONTENT_TEXT
            | TOK_CONTENT_IMAGE
            | TOK_CONTENT_THINKING
            | TOK_CONTENT_TOOL_ERROR => {
                let legal_for_cursor = matches!(cursor, Cursor::RoleOpened)
                    || (matches!(cursor, Cursor::Boundary | Cursor::SystemHeaderLabel)
                        && tok == TOK_CONTENT_TEXT);
                if !legal_for_cursor {
                    return Err(TokenFramingError::InvalidFramedWire {
                        detail: format!("unexpected content opener {tok} at index {idx}"),
                    });
                }
                cursor = Cursor::InsideContent;
            }
            TOK_INVOKE_TOOL_JSON | TOK_INVOKE_TOOL_TEXT => {
                if !matches!(cursor, Cursor::RoleOpened | Cursor::Boundary) {
                    return Err(TokenFramingError::InvalidFramedWire {
                        detail: format!("unexpected tool-invoke opener {tok} at index {idx}"),
                    });
                }
                cursor = Cursor::InsideContent;
            }
            TOK_END_MESSAGE => {
                if cursor != Cursor::InsideContent {
                    return Err(TokenFramingError::InvalidFramedWire {
                        detail: format!("unmatched <|end_message|> at index {idx}"),
                    });
                }
                cursor = Cursor::Boundary;
            }
            TOK_MODEL_END_SAMPLING => {
                if cursor != Cursor::Boundary || idx == 0 {
                    return Err(TokenFramingError::InvalidFramedWire {
                        detail: format!(
                            "<|model_end_sampling|> must follow <|end_message|> (index {idx})"
                        ),
                    });
                }
            }
            other => {
                return Err(TokenFramingError::InvalidFramedWire {
                    detail: format!("reserved/unused control token {other} at index {idx}"),
                });
            }
        }
    }
    if cursor != Cursor::Boundary {
        return Err(TokenFramingError::InvalidFramedWire {
            detail: "unclosed tml_v0 frame missing trailing <|end_message|>".to_string(),
        });
    }
    Ok(())
}

/// Sealed natural-vocabulary BPE sequence guaranteed strictly `< INKLING_NATURAL_VOCAB_LIMIT`
/// (`199_998`), preventing untrusted file/command text from spoofing `tml_v0` control tokens (`ADR-12`).
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct PlainBpeTokens(Vec<u32>);

impl PlainBpeTokens {
    pub fn try_new(tokens: Vec<u32>) -> Result<Self, TokenFramingError> {
        if let Some((index, &token_id)) = tokens
            .iter()
            .enumerate()
            .find(|(_, &t)| t >= INKLING_NATURAL_VOCAB_LIMIT)
        {
            return Err(TokenFramingError::ControlOrReservedToken { index, token_id });
        }
        Ok(Self(tokens))
    }

    #[must_use]
    pub const fn empty() -> Self {
        Self(Vec::new())
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.0
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[must_use]
    pub fn into_vec(self) -> Vec<u32> {
        self.0
    }
}

impl<'de> Deserialize<'de> for PlainBpeTokens {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Vec::<u32>::deserialize(deserializer)?;
        Self::try_new(raw).map_err(de::Error::custom)
    }
}

/// Sealed wire-framed `tml_v0` token sequence constructible strictly via verified envelope
/// constructors or [`validate_framed_wire`]-checked deserialization (`ADR-12`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct FramedWireTokens(Vec<u32>);

impl<'de> Deserialize<'de> for FramedWireTokens {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Vec::<u32>::deserialize(deserializer)?;
        validate_framed_wire(&raw).map_err(de::Error::custom)?;
        Ok(Self(raw))
    }
}

impl FramedWireTokens {
    /// Validate an existing framed token vector fail-closed via [`validate_framed_wire`].
    pub fn try_from_validated(tokens: Vec<u32>) -> Result<Self, TokenFramingError> {
        validate_framed_wire(&tokens)?;
        Ok(Self(tokens))
    }

    /// `<|message_system|>{header_label_bpe}<|content_xml|>{xml_body_bpe}<|end_message|>`.
    #[must_use]
    pub fn frame_system_xml(header_label_bpe: &PlainBpeTokens, xml_body_bpe: &PlainBpeTokens) -> Self {
        let mut out = Vec::with_capacity(3 + header_label_bpe.len() + xml_body_bpe.len());
        out.push(TOK_MESSAGE_SYSTEM);
        out.extend_from_slice(header_label_bpe.as_slice());
        out.push(TOK_CONTENT_XML);
        out.extend_from_slice(xml_body_bpe.as_slice());
        out.push(TOK_END_MESSAGE);
        Self(out)
    }

    /// `<|message_{role}|><|content_text|>{body_bpe}<|end_message|>`.
    #[must_use]
    pub fn frame_role_text(role: ExoRoleEnvelope, body_bpe: &PlainBpeTokens) -> Self {
        let mut out = Vec::with_capacity(3 + body_bpe.len());
        out.push(role.token_id());
        out.push(TOK_CONTENT_TEXT);
        out.extend_from_slice(body_bpe.as_slice());
        out.push(TOK_END_MESSAGE);
        Self(out)
    }

    /// `[<|message_model|>]?<|content_text|>{body_bpe}<|end_message|>` (supporting `open_model_envelope = false`
    /// when a retained `<|content_thinking|>` block already opened `<|message_model|>`).
    #[must_use]
    pub fn frame_model_text(open_model_envelope: bool, body_bpe: &PlainBpeTokens) -> Self {
        let mut out = Vec::with_capacity(3 + body_bpe.len());
        if open_model_envelope {
            out.push(TOK_MESSAGE_MODEL);
        }
        out.push(TOK_CONTENT_TEXT);
        out.extend_from_slice(body_bpe.as_slice());
        out.push(TOK_END_MESSAGE);
        Self(out)
    }

    /// `<|message_tool|><|content_tool_error|>{error_bpe}<|end_message|>`.
    #[must_use]
    pub fn frame_tool_error(error_bpe: &PlainBpeTokens) -> Self {
        let mut out = Vec::with_capacity(3 + error_bpe.len());
        out.push(TOK_MESSAGE_TOOL);
        out.push(TOK_CONTENT_TOOL_ERROR);
        out.extend_from_slice(error_bpe.as_slice());
        out.push(TOK_END_MESSAGE);
        Self(out)
    }

    /// `<|message_model|><|content_thinking|>{effort_prefix_bpe}{thinking_bpe}<|end_message|>`.
    #[must_use]
    pub fn frame_model_thinking(
        effort_prefix_bpe: &PlainBpeTokens,
        thinking_bpe: &PlainBpeTokens,
    ) -> Self {
        let mut out = Vec::with_capacity(3 + effort_prefix_bpe.len() + thinking_bpe.len());
        out.push(TOK_MESSAGE_MODEL);
        out.push(TOK_CONTENT_THINKING);
        out.extend_from_slice(effort_prefix_bpe.as_slice());
        out.extend_from_slice(thinking_bpe.as_slice());
        out.push(TOK_END_MESSAGE);
        Self(out)
    }

    /// `[<|message_model|>]?<|content_invoke_tool_json|>{json_bpe}<|end_message|>`.
    #[must_use]
    pub fn frame_tool_invoke_json(open_model_envelope: bool, json_bpe: &PlainBpeTokens) -> Self {
        Self::frame_named_tool_invoke_json(open_model_envelope, &PlainBpeTokens::empty(), json_bpe)
    }

    /// Canonical `tml_v0` `[<|message_model|>]?{tool_name_bpe}<|content_invoke_tool_json|>{json_bpe}<|end_message|>`.
    #[must_use]
    pub fn frame_named_tool_invoke_json(
        open_model_envelope: bool,
        tool_name_bpe: &PlainBpeTokens,
        json_bpe: &PlainBpeTokens,
    ) -> Self {
        let mut out =
            Vec::with_capacity(3 + tool_name_bpe.len() + json_bpe.len());
        if open_model_envelope {
            out.push(TOK_MESSAGE_MODEL);
        }
        out.extend_from_slice(tool_name_bpe.as_slice());
        out.push(TOK_INVOKE_TOOL_JSON);
        out.extend_from_slice(json_bpe.as_slice());
        out.push(TOK_END_MESSAGE);
        Self(out)
    }

    /// Canonical `tml_v0` `<|message_tool|>{tool_name_bpe}<|content_text|>{obs_bpe}<|end_message|>`.
    #[must_use]
    pub fn frame_named_tool_obs(
        tool_name_bpe: &PlainBpeTokens,
        obs_bpe: &PlainBpeTokens,
    ) -> Self {
        let mut out = Vec::with_capacity(3 + tool_name_bpe.len() + obs_bpe.len());
        out.push(TOK_MESSAGE_TOOL);
        out.extend_from_slice(tool_name_bpe.as_slice());
        out.push(TOK_CONTENT_TEXT);
        out.extend_from_slice(obs_bpe.as_slice());
        out.push(TOK_END_MESSAGE);
        Self(out)
    }

    /// `[<|message_model|>]?<|content_invoke_tool_text|>{source_bpe}<|end_message|>`.
    #[must_use]
    pub fn frame_tool_invoke_text(
        open_model_envelope: bool,
        source_bpe: &PlainBpeTokens,
    ) -> Self {
        let mut out = Vec::with_capacity(3 + source_bpe.len());
        if open_model_envelope {
            out.push(TOK_MESSAGE_MODEL);
        }
        out.push(TOK_INVOKE_TOOL_TEXT);
        out.extend_from_slice(source_bpe.as_slice());
        out.push(TOK_END_MESSAGE);
        Self(out)
    }

    /// Append `<|model_end_sampling|>` (`200_006`) if not already sealed at the tail.
    #[must_use]
    pub fn seal_end_sampling(mut self) -> Self {
        if self.0.last().copied() != Some(TOK_MODEL_END_SAMPLING) {
            self.0.push(TOK_MODEL_END_SAMPLING);
        }
        self
    }

    /// Concatenate two already-framed wire token spans cleanly.
    #[must_use]
    pub fn concat_framed(mut self, other: &Self) -> Self {
        self.0.extend_from_slice(&other.0);
        self
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.0
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[must_use]
    pub fn into_vec(self) -> Vec<u32> {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_bpe_rejects_reserved_and_control_tokens_while_framed_wire_seals_envelopes() {
        assert!(PlainBpeTokens::try_new(vec![0, 42, 199_997]).is_ok());
        for bad in [
            INKLING_NATURAL_VOCAB_LIMIT,
            TOK_END_MESSAGE,
            TOK_IMAGE_PLACEHOLDER,
        ] {
            assert!(PlainBpeTokens::try_new(vec![12, bad]).is_err());
        }
        let body = PlainBpeTokens::try_new(vec![101, 102]).expect("valid natural BPE");
        let framed = FramedWireTokens::frame_tool_invoke_json(true, &body).seal_end_sampling();
        assert_eq!(
            framed.as_slice(),
            &[
                TOK_MESSAGE_MODEL,
                TOK_INVOKE_TOOL_JSON,
                101,
                102,
                TOK_END_MESSAGE,
                TOK_MODEL_END_SAMPLING
            ]
        );
        let roundtrip: FramedWireTokens =
            serde_json::from_str(&serde_json::to_string(&framed).expect("ser")).expect("de");
        assert_eq!(roundtrip, framed);

        let post_think = FramedWireTokens::frame_tool_invoke_json(false, &body).seal_end_sampling();
        let post_rt: FramedWireTokens =
            serde_json::from_str(&serde_json::to_string(&post_think).expect("ser")).expect("de");
        assert_eq!(post_rt, post_think);

        for bad_wire in [
            vec![],
            vec![42, TOK_END_MESSAGE],
            vec![TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 42],
            vec![TOK_MESSAGE_USER, TOK_CONTENT_TEXT, TOK_IMAGE_PLACEHOLDER, TOK_END_MESSAGE],
            vec![TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 200_058, TOK_END_MESSAGE],
        ] {
            assert!(
                serde_json::from_value::<FramedWireTokens>(serde_json::json!(bad_wire)).is_err(),
                "expected FramedWireTokens deserialize rejection for {bad_wire:?}"
            );
        }

        let bank = CartridgeBank::ExoPayload(super::super::ExoChannel::Rg);
        let bank_json = serde_json::to_string(&bank).expect("ser bank");
        assert_eq!(bank_json, "\"ExoPayload:rg\"");
        let bank_from_str: CartridgeBank = serde_json::from_str(&bank_json).expect("de str bank");
        let bank_from_obj: CartridgeBank =
            serde_json::from_str(r#"{"ExoPayload":"rg"}"#).expect("de legacy obj bank");
        assert_eq!(bank_from_str, bank);
        assert_eq!(bank_from_obj, bank);
    }

    #[test]
    fn tml_tool_call_wire_accepts_both_outer_key_orders_and_rejects_duplicate_keys() {
        let a = TmlToolCallWire::parse_strict(r#"{"name":"rg","args":{"path":".","pat":"foo"}}"#)
            .expect("name then args");
        let b = TmlToolCallWire::parse_strict(r#"{"args":{"pat":"foo","path":"."},"name":"rg"}"#)
            .expect("args then name");
        assert_eq!(a, b);

        for bad in [
            r#"{"name":"rg","name":"read","args":{}}"#,
            r#"{"name":"rg","args":{"pat":"a","pat":"b"}}"#,
            r#"{"name":"rg","args":{},"extra":1}"#,
            r#"{"name":"","args":{}}"#,
        ] {
            assert!(
                TmlToolCallWire::parse_strict(bad).is_err(),
                "expected duplicate/extra key rejection for {bad}"
            );
        }
    }
}
