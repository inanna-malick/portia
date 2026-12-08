//! Verified `Inkling-2-Mini` `tml_v0` + `15`-token `Exo` ISA framing witnesses (`InklingPlainBpeTokens`,
//! `FramedWireTokens`), `TmlReasoningEffort` (`MilliScalar`), Option C `ExoIsaBranchSpec` /
//! `ExoPlanGearShiftSpec` / `Visit41DeflationWireSpec` couplers, and strict duplicate-key-rejecting
//! JSON object decoding.

use super::{ExoChannel, ExoRoleEnvelope};
pub use crate::relay::protocol::inkling_exo_isa::{
    ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest, DEFAULT_DEFLATED_SIBLING_GAMMA,
    MAX_DEFLATED_SIBLINGS, MAX_DEFLATED_SIBLING_STEM_TOKENS,
};
use crate::{CartridgeBank, CoreProtocolError, GrammarCartridgeSpec, PenOwner};
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::fmt;
use std::path::PathBuf;

pub const INKLING_2_MINI_HIDDEN_SIZE: usize = 2_304;
pub const INKLING_VOCAB_SIZE: usize = 201_024;
pub const INKLING_UNPADDED_VOCAB_SIZE: usize = 200_058;
pub const INKLING_NATURAL_VOCAB_LIMIT: u32 = 199_998;
pub const INKLING_COLLAR_TOKENS: usize = 4;
pub const INKLING_SWA_WINDOW_TOKENS: usize = 1_024;
pub const DEFAULT_EXO_MAX_TURN_TOKENS: usize = 16_384;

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

/// Explicit `tml_v0` continuous thinking-effort level in `[0.0, 1.0)` (defaulting to `0.99` `XHigh099`).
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
    #[allow(non_upper_case_globals)]
    pub const XHigh099: Self = Self(MilliScalar(990));

    #[must_use]
    pub const fn from_milli(milli: u16) -> Option<Self> {
        match MilliScalar::try_new(milli) {
            Some(ms) => Some(Self(ms)),
            None => None,
        }
    }

    #[must_use]
    pub fn system_body(self) -> String {
        if self == Self::NONE {
            "Thinking effort level: 0".into()
        } else {
            format!("Thinking effort level: {self}")
        }
    }

    #[must_use]
    pub fn system_wire(self) -> String {
        format!("<|message_system|><|content_text|>{}<|end_message|>", self.system_body())
    }

    #[must_use]
    pub fn parse_preset_or_decimal(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Some(Self::NONE),
            "minimal" => Some(Self::MINIMAL),
            "low" => Some(Self::LOW),
            "medium" => Some(Self::MEDIUM),
            "high" => Some(Self::HIGH),
            "xhigh" | "xhigh099" | "max" => Some(Self::XHigh099),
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

    /// Returns `true` when `<|content_thinking|>` should open on turn start (`effort > 0`).
    #[inline]
    #[must_use]
    pub const fn opens_thinking_envelope(self) -> bool {
        (self.0).0 > 0
    }
}

impl Default for TmlReasoningEffort {
    fn default() -> Self {
        Self::XHigh099
    }
}

impl fmt::Display for TmlReasoningEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Native `tml_v0` base content route tags.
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

/// Strongly-typed identifier of a `48`-visit worker KV slot (`"default"`, `"actor/impl+parser"`).
#[repr(transparent)]
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct KvSlotId(pub String);

impl KvSlotId {
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    #[must_use]
    pub fn default_slot() -> Self {
        Self("default".to_string())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for KvSlotId {
    fn from(value: &str) -> Self {
        Self(value.to_string())
    }
}

impl From<String> for KvSlotId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl fmt::Display for KvSlotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Sampling configuration for `InklingExoIsaProtocol` turns (`temperature = 1.0`, `min_p = 0.02`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExoSamplingParams {
    pub temperature: f64,
    pub min_p: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

impl ExoSamplingParams {
    #[inline]
    #[must_use]
    pub const fn default_for_profile(profile: super::ExoWireProfile) -> Self {
        match profile {
            super::ExoWireProfile::LegacyJson | super::ExoWireProfile::NativeSympathetic => Self {
                temperature: 1.0,
                min_p: 0.02,
                seed: None,
            },
            super::ExoWireProfile::TmlNativeBash | super::ExoWireProfile::TmlNativeTools => Self {
                temperature: 1.0,
                min_p: 0.0,
                seed: None,
            },
        }
    }
}

impl Default for ExoSamplingParams {
    fn default() -> Self {
        Self::default_for_profile(super::ExoWireProfile::LegacyJson)
    }
}

/// Default lag horizon (`1..=4`) for whitened `Visit-41` cosine rut detection.
pub const DEFAULT_MAX_RUT_LAG: usize = 4;

/// Default commitment stem window (`0..M` tokens inside `<|content_thinking|>`) harvested at
/// `Visit-41` (`17@2` `resid_post`) during two-stage `GenerateDeflatedSiblings` fanout.
pub const DEFAULT_DEFLATED_SIBLING_STEM_TOKENS: usize = 32;

const fn default_max_rut_lag() -> usize {
    DEFAULT_MAX_RUT_LAG
}

/// Return `true` iff `raw` is a valid 64-character lowercase hexadecimal SHA-256 digest.
#[inline]
#[must_use]
pub fn is_valid_lowercase_sha256_hex(raw: &str) -> bool {
    raw.len() == 64
        && raw
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// `Visit-41` (`Pass 3 layers.17`, site `"17@2"`) `SymmetricQrDeflator` wire configuration
/// for breaking debugging ruts and mining orthogonal `t - 1` sibling forks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Visit41DeflationWireSpec {
    pub gamma: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prior_whitened_vectors: Vec<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rut_cosine_threshold: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_sha16: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safetensors_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safetensors_blob_sha256: Option<String>,
    #[serde(default = "default_max_rut_lag")]
    pub max_rut_lag: usize,
}

impl Default for Visit41DeflationWireSpec {
    fn default() -> Self {
        Self {
            gamma: 1.0,
            prior_whitened_vectors: Vec::new(),
            rut_cosine_threshold: Some(0.98),
            spec_sha16: None,
            safetensors_path: None,
            safetensors_blob_sha256: None,
            max_rut_lag: DEFAULT_MAX_RUT_LAG,
        }
    }
}

impl Visit41DeflationWireSpec {
    /// Validate finite scalar bounds, finite `prior_whitened_vectors`, `max_rut_lag >= 1`,
    /// and 64-character lowercase hex `safetensors_blob_sha256` when present.
    pub fn validate(&self, context: &str) -> Result<(), CoreProtocolError> {
        if !self.gamma.is_finite() || self.gamma < 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.gamma ({}) must be finite and >= 0.0",
                self.gamma
            )));
        }
        if self.max_rut_lag == 0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.max_rut_lag must be >= 1"
            )));
        }
        if let Some(thresh) = self.rut_cosine_threshold {
            if !thresh.is_finite() {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "{context}.rut_cosine_threshold must be finite"
                )));
            }
        }
        if self
            .prior_whitened_vectors
            .iter()
            .flat_map(|row| row.iter())
            .any(|v| !v.is_finite())
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "{context}.prior_whitened_vectors contains non-finite value"
            )));
        }
        if let Some(ref blob_sha) = self.safetensors_blob_sha256 {
            if !is_valid_lowercase_sha256_hex(blob_sha) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "{context}.safetensors_blob_sha256 ({blob_sha:?}) must be a 64-char lowercase hex SHA-256 digest"
                )));
            }
        }
        Ok(())
    }
}

/// Option C intra-CoT `## {Op} Plan` gear-shift triggered by `2`-token lookahead at
/// `<|end_message|><|message_model|><|content_invoke_tool_{op}|>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExoPlanGearShiftSpec {
    pub plan_bank: CartridgeBank,
    pub section_header_markdown: String,
    pub max_plan_tokens: usize,
    pub arm_visit41_deflator: bool,
}

/// Per-opcode branch specification inside `ExoIsaTurnRequestSpec` (`InklingExoIsaProtocol`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExoIsaBranchSpec {
    pub channel: ExoChannel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_gear_shift: Option<ExoPlanGearShiftSpec>,
    pub payload_bank: CartridgeBank,
    pub payload_grammar: GrammarCartridgeSpec,
    pub max_payload_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_hud_text: Option<String>,
}

struct StrictJsonValue(Value);

/// Deserialize a JSON value without losing object order or accepting duplicate keys.
pub fn deserialize_strict_json_value<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Value, D::Error> {
    StrictJsonValue::deserialize(deserializer).map(|value| value.0)
}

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
                while let Some((key, StrictJsonValue(val))) =
                    map.next_entry::<String, StrictJsonValue>()?
                {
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

/// Parse a direct JSON arguments object (`{...}`) rejecting duplicate keys at every nesting depth.
pub fn decode_strict_json_object(raw: &str) -> Result<Map<String, Value>, CoreProtocolError> {
    let StrictJsonValue(root) = serde_json::from_str(raw.trim()).map_err(|err| {
        CoreProtocolError::BoundaryViolation(format!("invalid tool payload JSON: {err}"))
    })?;
    match root {
        Value::Object(obj) => Ok(obj),
        _ => Err(CoreProtocolError::BoundaryViolation(
            "expected a JSON object `{...}` for tool payload".to_string(),
        )),
    }
}

/// Strongly-typed identifier of a saved worker `TurnBoundarySnapshot`.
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

/// Coalesced `(bank, pen, token_ids)` suffix span replayed or spliced across `DynamicCache` slots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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
    #[error("invalid framed tml_v0 / Exo ISA wire token sequence: {detail}")]
    InvalidFramedWire { detail: String },
}

impl From<TokenFramingError> for CoreProtocolError {
    fn from(err: TokenFramingError) -> Self {
        Self::BoundaryViolation(err.to_string())
    }
}

/// Validate that `tokens` is a structurally well-formed `tml_v0` + `15`-token `Exo` ISA wire sequence:
/// - Rejects empty sequences, `TOK_IMAGE_PLACEHOLDER (200_054)`, pruned `200_043` / `200_045`,
///   out-of-range IDs `>= INKLING_UNPADDED_VOCAB_SIZE (200_058)`, and unallocated `<|unused_*|>` IDs,
/// - Accepts all `6` `ExoRoleEnvelope` openers (`User, Model, System, Tool, Child=200_042, Parent=200_044`),
/// - Accepts all `13` `ExoChannel` single-token invoke openers (`200_039..200_057`) + `TOK_INVOKE_TOOL_JSON`,
/// - Requires every opened content span to close with `TOK_END_MESSAGE (200_010)`.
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
        if let Some(role) = ExoRoleEnvelope::from_token_id(tok) {
            if cursor != Cursor::Boundary {
                return Err(TokenFramingError::InvalidFramedWire {
                    detail: format!("nested role message opener {} ({tok}) at index {idx}", role.as_str()),
                });
            }
            cursor = match role {
                ExoRoleEnvelope::System => Cursor::SystemHeaderLabel,
                ExoRoleEnvelope::User
                | ExoRoleEnvelope::Model
                | ExoRoleEnvelope::Tool
                | ExoRoleEnvelope::Child
                | ExoRoleEnvelope::Parent => Cursor::RoleOpened,
            };
            continue;
        }
        if ExoChannel::from_token_id(tok).is_some() || tok == TOK_INVOKE_TOOL_JSON {
            if !matches!(cursor, Cursor::RoleOpened | Cursor::Boundary) {
                return Err(TokenFramingError::InvalidFramedWire {
                    detail: format!("unexpected tool-invoke opener {tok} at index {idx}"),
                });
            }
            cursor = Cursor::InsideContent;
            continue;
        }
        match tok {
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
                            "<|content_model_end_sampling|> must follow <|end_message|> (index {idx})"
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
pub struct InklingPlainBpeTokens(Vec<u32>);

impl InklingPlainBpeTokens {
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

/// Checkpoint-native text may contain IDs reserved by the fixed Inkling ISA.
impl TryFrom<crate::bpe::PlainBpeTokens> for InklingPlainBpeTokens {
    type Error = TokenFramingError;

    fn try_from(tokens: crate::bpe::PlainBpeTokens) -> Result<Self, Self::Error> {
        Self::try_new(tokens.into_ids())
    }
}

impl<'de> Deserialize<'de> for InklingPlainBpeTokens {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Vec::<u32>::deserialize(deserializer)?;
        Self::try_new(raw).map_err(de::Error::custom)
    }
}

/// Sealed wire-framed `tml_v0` / `Exo` ISA token sequence constructible strictly via verified
/// envelope constructors or [`validate_framed_wire`]-checked deserialization (`ADR-12`).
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
    pub fn frame_system_xml(header_label_bpe: &InklingPlainBpeTokens, xml_body_bpe: &InklingPlainBpeTokens) -> Self {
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
    pub fn frame_role_text(role: ExoRoleEnvelope, body_bpe: &InklingPlainBpeTokens) -> Self {
        let mut out = Vec::with_capacity(3 + body_bpe.len());
        out.push(role.token_id());
        out.push(TOK_CONTENT_TEXT);
        out.extend_from_slice(body_bpe.as_slice());
        out.push(TOK_END_MESSAGE);
        Self(out)
    }

    /// `<|message_{role}|>{header_bpe}<|content_text|>{obs_bpe}<|end_message|>`.
    #[must_use]
    pub fn frame_exo_role_obs(
        role: ExoRoleEnvelope,
        header_bpe: &InklingPlainBpeTokens,
        obs_bpe: &InklingPlainBpeTokens,
    ) -> Self {
        let mut out = Vec::with_capacity(3 + header_bpe.len() + obs_bpe.len());
        out.push(role.token_id());
        out.extend_from_slice(header_bpe.as_slice());
        out.push(TOK_CONTENT_TEXT);
        out.extend_from_slice(obs_bpe.as_slice());
        out.push(TOK_END_MESSAGE);
        Self(out)
    }

    /// `[<|message_model|>]?<|content_text|>{body_bpe}<|end_message|>`.
    #[must_use]
    pub fn frame_model_text(open_model_envelope: bool, body_bpe: &InklingPlainBpeTokens) -> Self {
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
    pub fn frame_tool_error(error_bpe: &InklingPlainBpeTokens) -> Self {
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
        effort_prefix_bpe: &InklingPlainBpeTokens,
        thinking_bpe: &InklingPlainBpeTokens,
    ) -> Self {
        let mut out = Vec::with_capacity(3 + effort_prefix_bpe.len() + thinking_bpe.len());
        out.push(TOK_MESSAGE_MODEL);
        out.push(TOK_CONTENT_THINKING);
        out.extend_from_slice(effort_prefix_bpe.as_slice());
        out.extend_from_slice(thinking_bpe.as_slice());
        out.push(TOK_END_MESSAGE);
        Self(out)
    }

    /// `[<|message_model|>]?<|content_invoke_tool_{op}|>{payload_bpe}<|end_message|>` (`15`-tok ISA).
    #[must_use]
    pub fn frame_exo_channel_invoke(
        open_model_envelope: bool,
        channel: ExoChannel,
        payload_bpe: &InklingPlainBpeTokens,
    ) -> Self {
        let mut out = Vec::with_capacity(3 + payload_bpe.len());
        if open_model_envelope {
            out.push(TOK_MESSAGE_MODEL);
        }
        out.push(channel.token_id());
        out.extend_from_slice(payload_bpe.as_slice());
        out.push(TOK_END_MESSAGE);
        Self(out)
    }

    /// `[<|message_model|>]?{tool_name_bpe}<|content_invoke_tool_json|>{payload_bpe}<|end_message|>`
    /// (first-party `tml_v0` structured tool call, e.g. `[200001, 33131 ('bash'), 200049, ..., 200010]`).
    #[must_use]
    pub fn frame_tml_tool_json_invoke(
        open_model_envelope: bool,
        tool_name_bpe: &InklingPlainBpeTokens,
        payload_bpe: &InklingPlainBpeTokens,
    ) -> Self {
        let mut out = Vec::with_capacity(3 + tool_name_bpe.len() + payload_bpe.len());
        if open_model_envelope {
            out.push(TOK_MESSAGE_MODEL);
        }
        out.extend_from_slice(tool_name_bpe.as_slice());
        out.push(TOK_INVOKE_TOOL_JSON);
        out.extend_from_slice(payload_bpe.as_slice());
        out.push(TOK_END_MESSAGE);
        Self(out)
    }

    /// Canonical `<|message_tool|>{tool_name_bpe}<|content_text|>{obs_bpe}<|end_message|>`.
    #[must_use]
    pub fn frame_named_tool_obs(
        tool_name_bpe: &InklingPlainBpeTokens,
        obs_bpe: &InklingPlainBpeTokens,
    ) -> Self {
        Self::frame_exo_role_obs(ExoRoleEnvelope::Tool, tool_name_bpe, obs_bpe)
    }

    /// Canonical `<|message_tool|>{tool_name_bpe}<|content_tool_error|>{error_bpe}<|end_message|>`.
    #[must_use]
    pub fn frame_named_tool_error(
        tool_name_bpe: &InklingPlainBpeTokens,
        error_bpe: &InklingPlainBpeTokens,
    ) -> Self {
        let mut out = Vec::with_capacity(3 + tool_name_bpe.len() + error_bpe.len());
        out.push(TOK_MESSAGE_TOOL);
        out.extend_from_slice(tool_name_bpe.as_slice());
        out.push(TOK_CONTENT_TOOL_ERROR);
        out.extend_from_slice(error_bpe.as_slice());
        out.push(TOK_END_MESSAGE);
        Self(out)
    }

    /// Append `<|content_model_end_sampling|>` (`200_006`) if not already sealed at the tail.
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
    fn plain_bpe_and_15_tok_exo_isa_framing_enforce_bounds_and_reject_pruned_peer_ids() {
        assert_eq!(TmlReasoningEffort::default(), TmlReasoningEffort::XHigh099);
        assert_eq!(TmlReasoningEffort::XHigh099.to_string(), "0.99");
        assert_eq!(ExoChannel::ALL.len(), 13);
        assert_eq!(ExoRoleEnvelope::ALL.len(), 6);
        assert_eq!(ExoRoleEnvelope::CLONED, [ExoRoleEnvelope::Child, ExoRoleEnvelope::Parent]);

        assert!(InklingPlainBpeTokens::try_new(vec![0, 42, 199_997]).is_ok());
        for bad in [
            INKLING_NATURAL_VOCAB_LIMIT,
            TOK_END_MESSAGE,
            TOK_IMAGE_PLACEHOLDER,
        ] {
            assert!(InklingPlainBpeTokens::try_new(vec![12, bad]).is_err());
        }

        let body = InklingPlainBpeTokens::try_new(vec![101, 102]).expect("valid natural BPE");
        for ch in ExoChannel::ALL {
            let framed = FramedWireTokens::frame_exo_channel_invoke(true, ch, &body).seal_end_sampling();
            assert_eq!(
                framed.as_slice(),
                &[
                    TOK_MESSAGE_MODEL,
                    ch.token_id(),
                    101,
                    102,
                    TOK_END_MESSAGE,
                    TOK_MODEL_END_SAMPLING
                ]
            );
            let roundtrip: FramedWireTokens =
                serde_json::from_str(&serde_json::to_string(&framed).expect("ser")).expect("de");
            assert_eq!(roundtrip, framed);
        }

        for role in ExoRoleEnvelope::ALL {
            let role_frame = FramedWireTokens::frame_role_text(role, &body);
            assert!(validate_framed_wire(role_frame.as_slice()).is_ok());
        }

        // Named tool observation and tool error carry the `{tool_name}` header after `<|message_tool|>`.
        let tool_name = InklingPlainBpeTokens::try_new(vec![331]).expect("valid natural BPE");
        let named_obs = FramedWireTokens::frame_named_tool_obs(&tool_name, &body);
        assert_eq!(
            named_obs.as_slice(),
            &[TOK_MESSAGE_TOOL, 331, TOK_CONTENT_TEXT, 101, 102, TOK_END_MESSAGE]
        );
        let named_err = FramedWireTokens::frame_named_tool_error(&tool_name, &body);
        assert_eq!(
            named_err.as_slice(),
            &[TOK_MESSAGE_TOOL, 331, TOK_CONTENT_TOOL_ERROR, 101, 102, TOK_END_MESSAGE]
        );
        assert!(validate_framed_wire(named_obs.as_slice()).is_ok());
        assert!(validate_framed_wire(named_err.as_slice()).is_ok());

        // Unused control slots (`200_043`, `200_045`) and reserved `TOK_IMAGE_PLACEHOLDER (200_054)` must fail closed.
        for bad_wire in [
            vec![],
            vec![42, TOK_END_MESSAGE],
            vec![200_043, TOK_CONTENT_TEXT, 42, TOK_END_MESSAGE],
            vec![TOK_MESSAGE_MODEL, 200_045, 42, TOK_END_MESSAGE],
            vec![TOK_MESSAGE_USER, TOK_CONTENT_TEXT, TOK_IMAGE_PLACEHOLDER, TOK_END_MESSAGE],
            vec![TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 42],
            vec![TOK_MODEL_END_SAMPLING],
        ] {
            assert!(
                validate_framed_wire(&bad_wire).is_err(),
                "expected validate_framed_wire to reject {bad_wire:?}"
            );
        }

        assert!(decode_strict_json_object(r#"{"a": 1, "b": 2}"#).is_ok());
        assert!(decode_strict_json_object(r#"{"a": 1, "a": 2}"#).is_err());
    }
}
