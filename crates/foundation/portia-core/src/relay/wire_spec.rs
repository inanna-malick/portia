//! Canonical wire chunk normalization witness (`NormalizedWireChunk`), KV prefill
//! dispositions, and constrained grammar cartridge specifications (`GrammarCartridgeSpec`, `SpanCartridge`).

use super::normalize_wire_chunk;
use crate::{CartridgeBank, Mode};
use serde::{Deserialize, Serialize};
use std::{borrow::Cow, sync::Arc};

/// Opaque witness newtype guaranteeing that an outbound worker wire chunk has been
/// canonicalized through [`normalize_wire_chunk`] before crossing the JSON-over-stdio
/// boundary.
///
/// The inner `String` field is private so unnormalized strings cannot be wrapped directly
/// outside this module:
///
/// ```compile_fail
/// use portia_core::NormalizedWireChunk;
///
/// let _unverified = NormalizedWireChunk("unnormalized".to_string());
/// ```
///
/// Callers must construct values via [`NormalizedWireChunk::normalize`] (and `serde`
/// deserialization likewise canonicalizes through [`NormalizedWireChunk::normalize`]):
///
/// ```
/// use portia_core::{NormalizedWireChunk, Mode};
///
/// let chunk = NormalizedWireChunk::normalize("\nPlan: ", Some(Mode::Read));
/// assert_eq!(chunk.as_str(), "\nPlan:");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct NormalizedWireChunk(String);

pub(super) fn is_user_prompt_envelope(raw: &str) -> bool {
    (raw.starts_with("<|im_start|>user\n") && !raw.starts_with("<|im_start|>user\n<tool_response>\n"))
        || raw.starts_with("<|message_system|>")
        || raw.starts_with("<|message_user|>")
        || raw.starts_with("<|message_tool|>")
        || raw.starts_with("<|message_model|>")
        || raw.starts_with("<|message_child|>")
        || raw.starts_with("<|message_parent|>")
}

impl<'de> Deserialize<'de> for NormalizedWireChunk {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        if is_user_prompt_envelope(&raw) {
            Ok(Self(raw))
        } else {
            Ok(Self::normalize(&raw, None))
        }
    }
}

impl NormalizedWireChunk {
    /// Wrap a `<|im_start|>user\n...<|im_end|>\n` user prompt envelope **verbatim** without
    /// rewriting any tags or substrings inside user-supplied content.
    #[must_use]
    pub fn from_user_prompt_envelope(user_prompt_envelope: impl Into<String>) -> Self {
        Self(user_prompt_envelope.into())
    }

    /// Canonicalize `raw_text` under `selected_mode` into a verified normalized wire chunk.
    pub fn normalize(raw_text: &str, selected_mode: Option<Mode>) -> Self {
        Self(normalize_wire_chunk(raw_text, selected_mode))
    }

    /// Borrow the canonicalized wire string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consume the witness wrapper and return the owned canonicalized `String`.
    pub fn into_inner(self) -> String {
        self.0
    }
}

impl AsRef<str> for NormalizedWireChunk {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

/// Explicit KV / DeltaNet session cache disposition required on every worker `Prefill` request
/// so session reset vs. anaphoric follow-up retention is decided solely in Rust.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvPrefillDisposition {
    /// Clear `past_key_values` before prefilling (fresh session or explicit `/reset`).
    ResetSessionKv,
    /// Preserve `past_key_values` across turns in a stateful REPL / TUI session.
    PreserveStatefulSessionKv,
    /// Append an intra-turn chunk (`HarnessPen` framing, `<tool_response>`, or continuation)
    /// into the active turn's live `past_key_values`.
    AppendIntraTurnKv,
}

impl KvPrefillDisposition {
    /// Whether the worker must clear `past_key_values` before consuming this prefill chunk.
    pub const fn should_reset_kv(self) -> bool {
        match self {
            Self::ResetSessionKv => true,
            Self::PreserveStatefulSessionKv | Self::AppendIntraTurnKv => false,
        }
    }
}

/// Prompt-blind `H = 0` syntax/schema grammar cartridge co-mounted alongside
/// [`CartridgeBank`] across `ModeLabel`, `PlanBody`, and `PayloadBody`.
pub trait PayloadGrammarAutomaton {
    /// Closed set of epistemically legal [`Mode`]s at `[MODE:` given current environment provenance
    /// (with zero access to `user_prompt`).
    fn legal_modes(&self) -> Vec<Mode> {
        Mode::ALL.to_vec()
    }

    /// Return the declarative [`GrammarCartridgeSpec`] (`LarkGrammar`, `JsonSchema`, `LiteralSet`,
    /// or `Unconstrained`) for `mode` during `PayloadBody`.
    fn grammar_cartridge_spec(&self, mode: Mode) -> GrammarCartridgeSpec {
        match mode {
            Mode::Result => crate::GrammarCartridgeSpec::result_payload(),
            Mode::Probe | Mode::Read | Mode::Write | Mode::Ask | Mode::Abstain => GrammarCartridgeSpec::Unconstrained,
        }
    }
}

/// Provably non-empty literal alternative set: `Vec::new()` is **not representable**, so a
/// [`GrammarCartridgeSpec::LiteralSet`] can never claim `is_constrained()` while lowering to no
/// grammar at all.
///
/// `#[serde(try_from = "Vec<String>")]` is load-bearing: [`GrammarCartridgeSpec`] travels over the
/// worker JSON RPC (`WorkerRequest::SampleToken { grammar_spec }`), so a transparent newtype would
/// let a legacy or hostile `"spec": []` re-open exactly the hole this type closes. Deserialization
/// goes through [`NonEmptyLiterals::try_new`] and fails closed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "Vec<String>", into = "Vec<String>")]
pub struct NonEmptyLiterals(Vec<String>);

/// Why a [`NonEmptyLiterals`] construction / deserialization was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("LiteralSet requires at least one alternative (use GrammarCartridgeSpec::Unconstrained)")]
pub struct EmptyLiteralSet;

impl NonEmptyLiterals {
    /// Fallible constructor: the single gate that makes the invariant hold.
    pub fn try_new(items: Vec<String>) -> Result<Self, EmptyLiteralSet> {
        if items.is_empty() {
            Err(EmptyLiteralSet)
        } else {
            Ok(Self(items))
        }
    }

    /// Infallible for callers that already hold at least one alternative.
    #[must_use]
    pub fn from_nonempty(first: String, rest: impl IntoIterator<Item = String>) -> Self {
        let mut out = vec![first];
        out.extend(rest);
        Self(out)
    }

    #[must_use]
    pub fn as_slice(&self) -> &[String] {
        &self.0
    }

    #[must_use]
    pub fn into_inner(self) -> Vec<String> {
        self.0
    }
}

impl TryFrom<Vec<String>> for NonEmptyLiterals {
    type Error = EmptyLiteralSet;

    fn try_from(items: Vec<String>) -> Result<Self, Self::Error> {
        Self::try_new(items)
    }
}

impl From<NonEmptyLiterals> for Vec<String> {
    fn from(nonempty: NonEmptyLiterals) -> Self {
        nonempty.0
    }
}

/// Declarative `H = 0` context-specific constrained grammar specification co-mounted with a
/// [`CartridgeBank`] (`H > 0` weight surgery) for the duration of a syntax span `[t_0, t_e)`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "spec", rename_all = "snake_case")]
pub enum GrammarCartridgeSpec {
    /// Free-form natural language (e.g. `PlanBody` or prose `Result` / `Ask` / `Abstain`).
    #[default]
    Unconstrained,
    /// Context-free grammar in `llguidance` Lark EBNF syntax (`start: ...`),
    /// loaded from a `.lark` grammar file and parameterized with live symbols (`PRAGMA table_info` / AST scope).
    LarkGrammar(Arc<String>),
    /// JSON Schema constraint (e.g. `Ask · Structured-GUI` widgets or typed JSON reports).
    JsonSchema(serde_json::Value),
    /// Closed, **non-empty** finite set of allowed literal strings/continuations (e.g. `ModeLabel`).
    LiteralSet(NonEmptyLiterals),
}

impl GrammarCartridgeSpec {
    /// Share the original source buffer across cached specializations and mounted spans.
    pub fn lark(source: impl Into<String>) -> Self {
        Self::LarkGrammar(Arc::new(source.into()))
    }

    pub fn result_payload() -> Self {
        Self::lark(portia_sql_types::ResultPayload::lark_grammar())
    }

    pub fn result_payload_with_row_limit(max: Option<usize>) -> Self {
        Self::lark(portia_sql_types::ResultPayload::lark_grammar_with_row_limit(max))
    }

    pub fn result_payload_with_row_bounds(min: usize, max: Option<usize>) -> Self {
        Self::lark(portia_sql_types::ResultPayload::lark_grammar_with_row_bounds(min, max))
    }

    pub fn sql_result_commit() -> Self {
        Self::lark(portia_sql_types::ResultPayload::sql_commit_lark_grammar())
    }

    pub fn sql_result_commit_with_row_bounds(min: usize, max: Option<usize>) -> Self {
        Self::lark(
            portia_sql_types::ResultPayload::sql_commit_lark_grammar_with_row_bounds(min, max),
        )
    }

    pub const fn is_constrained(&self) -> bool {
        !matches!(self, Self::Unconstrained)
    }

    /// Lower any constrained [`GrammarCartridgeSpec`] into its canonical `llguidance` Lark string
    /// (`None` iff `Unconstrained`).
    #[must_use]
    pub fn to_llguidance_lark(&self) -> Option<Cow<'_, str>> {
        match self {
            Self::Unconstrained => None,
            Self::LarkGrammar(src) => Some(Cow::Borrowed(src.as_str())),
            Self::JsonSchema(schema) => Some(Cow::Owned(format!("start: %json {schema}"))),
            Self::LiteralSet(items) => {
                let alts: Vec<String> = items
                    .as_slice()
                    .iter()
                    .map(|s| {
                        let escaped = s
                            .replace('\\', "\\\\")
                            .replace('"', "\\\"")
                            .replace('\n', "\\n")
                            .replace('\r', "\\r");
                        format!("\"{escaped}\"")
                    })
                    .collect();
                Some(Cow::Owned(format!("start: {}", alts.join(" | "))))
            }
        }
    }
}

/// Staging source of the `H = 0` [`GrammarCartridgeSpec`] paired with a [`CartridgeBank`] inside a [`SpanCartridge`].
///
/// Portia splits weight steering and output syntax into **two stages** sharing the same
/// [`CartridgeBank`] / [`Mode`] phase spine:
/// - **Stage 1 — Compile-Time Weight Circuits (`ir::Circuit` -> `ΔW` slots):** Schema-agnostic
///   residual rotations compiled once per base checkpoint (`0.8B / 2B / 4B / 9B`).
/// - **Stage 2 — Turn-Time Grammar Masks (`PayloadGrammarAutomaton` -> `Lark`):** Either computed
///   dynamically per turn over live environment state (`TurnStatefulAutomaton`, e.g. progressive
///   SQL `SHOW TABLES;` -> `DESCRIBE <table>;` discovery) or embedded statically in the manifest
///   (`StaticEmbeddedManifest`, via `HostSpan::with_mode_grammar`) for fixed-grammar circuits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanGrammarSource {
    /// Grammar is synthesized per turn by a [`PayloadGrammarAutomaton`], keeping the compiled
    /// weight manifest schema-agnostic (`mode_grammars` empty).
    #[default]
    TurnStatefulAutomaton,
    /// Fixed per-mode grammar is embedded directly into `WireCartridgeManifestJson::mode_grammars`.
    StaticEmbeddedManifest,
}

impl SpanGrammarSource {
    #[inline]
    #[must_use]
    pub const fn embeds_in_manifest(self) -> bool {
        matches!(self, Self::StaticEmbeddedManifest)
    }
}

/// A coupled Portia Span Cartridge: `H > 0` Weight Surgery paired with an optional `H = 0`
/// Context-Specific Constrained Grammar (`llguidance` Lark EBNF / JSON Schema).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanCartridge {
    pub weight_bank: CartridgeBank,
    pub grammar: GrammarCartridgeSpec,
}

impl SpanCartridge {
    #[must_use]
    pub const fn new(weight_bank: CartridgeBank, grammar: GrammarCartridgeSpec) -> Self {
        Self {
            weight_bank,
            grammar,
        }
    }

    #[must_use]
    pub const fn unconstrained(weight_bank: CartridgeBank) -> Self {
        Self {
            weight_bank,
            grammar: GrammarCartridgeSpec::Unconstrained,
        }
    }

    /// Router span cartridge (`CartridgeBank::OrientTrunk`) paired with a `ModeLabel` grammar
    /// (or `Unconstrained` when `RelayMachine` drives `PayloadGrammarAutomaton::legal_modes` per turn).
    #[must_use]
    pub const fn orient_trunk(grammar: GrammarCartridgeSpec) -> Self {
        Self::new(CartridgeBank::OrientTrunk, grammar)
    }

    /// Per-mode `<think>\nPlan:` span cartridge (`CartridgeBank::ModePlan(mode)`).
    #[must_use]
    pub const fn mode_plan(mode: Mode, grammar: GrammarCartridgeSpec) -> Self {
        Self::new(CartridgeBank::ModePlan(mode), grammar)
    }

    /// Per-mode payload span cartridge (`CartridgeBank::ModePayload(mode)`).
    #[must_use]
    pub const fn mode_payload(mode: Mode, grammar: GrammarCartridgeSpec) -> Self {
        Self::new(CartridgeBank::ModePayload(mode), grammar)
    }

    /// Dynamic [`crate::MountPolicy`] corresponding to `self.weight_bank`.
    #[inline]
    #[must_use]
    pub const fn mount_policy(&self) -> crate::MountPolicy {
        crate::MountPolicy::DynamicBank(self.weight_bank)
    }

    /// Whether `self.grammar` applies a non-trivial `H = 0` BPE token mask.
    #[inline]
    #[must_use]
    pub const fn is_constrained(&self) -> bool {
        self.grammar.is_constrained()
    }
}

/// Uses the canonical completion grammar and leaves other payloads unconstrained.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnconstrainedGrammarCartridge;

impl PayloadGrammarAutomaton for UnconstrainedGrammarCartridge {}

/// A [`PayloadGrammarAutomaton`] that contributes **only** a legality seal: exactly `modes` are
/// admissible at `[MODE:` and Result retains its canonical completion grammar.
///
/// This is the narrowest way to wire a caller-supplied `allowed_modes` set into
/// [`super::RelayMachine`] without pretending to constrain the payload — a caller that drops its
/// `&[Mode]` cannot silently degrade into "all six modes are legal".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegalModeSet(pub Vec<Mode>);

impl LegalModeSet {
    /// Canonical, deduplicated, sorted admissible-mode set.
    ///
    /// An empty input is preserved (`legal_modes() == []`, i.e. nothing is admissible) rather than
    /// widened: a scenario with no admissible mode must fail closed. It is almost always a
    /// scenario-construction bug, so it is flagged in debug builds; use [`Self::all`] to opt into
    /// the unrestricted escape hatch explicitly.
    #[must_use]
    pub fn new(modes: impl IntoIterator<Item = Mode>) -> Self {
        let mut out: Vec<Mode> = Vec::new();
        for mode in modes {
            if !out.contains(&mode) {
                out.push(mode);
            }
        }
        out.sort();
        debug_assert!(
            !out.is_empty(),
            "LegalModeSet::new received zero admissible modes; use LegalModeSet::all() explicitly"
        );
        Self(out)
    }

    /// The unrestricted escape hatch: every [`Mode`] is admissible.
    #[must_use]
    pub fn all() -> Self {
        Self(Mode::ALL.to_vec())
    }

    /// The canonical admissible modes.
    #[must_use]
    pub fn as_slice(&self) -> &[Mode] {
        &self.0
    }
}

impl Default for LegalModeSet {
    fn default() -> Self {
        Self::all()
    }
}

impl PayloadGrammarAutomaton for LegalModeSet {
    fn legal_modes(&self) -> Vec<Mode> {
        self.0.clone()
    }


}

/// Wire label of a [`Mode`] in its canonical `[MODE: …]` spelling (`"PROBE"`, `"RESULT"`, …).
///
/// Internal Rust types stay [`Mode`]; only the JSON edge is a string, and it can only be one of the
/// six canonical labels. Rejects (at deserialization) any label that is not a `Mode`, mirroring the
/// check the stdio worker already performs on its side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WireModeLabel(pub Mode);

impl WireModeLabel {
    #[must_use]
    pub const fn mode(self) -> Mode {
        self.0
    }
}

impl Serialize for WireModeLabel {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0.as_str())
    }
}

impl<'de> Deserialize<'de> for WireModeLabel {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Mode::parse_flexible(&raw)
            .map(Self)
            .ok_or_else(|| serde::de::Error::custom(format!("invalid Mode label {raw:?}")))
    }
}
