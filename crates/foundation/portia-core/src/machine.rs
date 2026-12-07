//! Generic indexed-continuation coalgebra, pure observation/environment contracts, and
//! `<tool_response>` wire chunk primitives (`ADR-05`, `ADR-08`, `ADR-11`: `Logic ⊥ Driver`,
//! `|Type| == |ValidStates|`).

use crate::coords::{CapturedLayerState, LayerMap, SiteMap};
use crate::exo::{Collar4SpliceWireSpec, ExoSpliceReceipt, ReplaySuffixSpan, SnapshotId};
use crate::relay::protocol::{
    ExoIsaTurnOutput, ExoIsaTurnRequestSpec, QwenChatMlProtocol, WireProtocol,
};
use crate::relay::{CompletedRelayTurn, RelayPhase};
use crate::{
    CartridgeBank, CoreProtocolError, GrammarCartridgeSpec, KvPrefillDisposition,
    NormalizedWireChunk, Mode, PenOwner,
};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// Standard `Send + Sync` boxed error boundary for domain-environment callbacks.
pub type BoxedEnvError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// Neutralize raw Qwen3.5 ChatML special tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`) and
/// `</tool_response>` tags inside untrusted `user_prompt` text while preserving `<schema>...</schema>`.
#[must_use]
pub fn sanitize_user_prompt_for_chatml(user_prompt: &str) -> Cow<'_, str> {
    const FORBIDDEN: [&str; 5] = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<tool_response>",
        "</tool_response>",
    ];
    if !FORBIDDEN.iter().any(|tok| user_prompt.contains(tok)) {
        return Cow::Borrowed(user_prompt);
    }
    let sanitized = user_prompt
        .replace("<|im_start|>", "<\u{200b}|im_start|>")
        .replace("<|im_end|>", "<\u{200b}|im_end|>")
        .replace("<|endoftext|>", "<\u{200b}|endoftext|>")
        .replace("<tool_response>", "<\u{200b}tool_response>")
        .replace("</tool_response>", "</\u{200b}tool_response>");
    Cow::Owned(sanitized)
}

/// The harness frames untrusted operator text independently of a tool continuation.
#[must_use]
pub fn format_user_prompt_envelope(user_prompt: &str) -> String {
    let safe = sanitize_user_prompt_for_chatml(user_prompt);
    format!("<|im_start|>user\n{safe}<|im_end|>\n")
}

/// Escape `<` and `>` as RFC 8259 Unicode escapes (`\u003c`, `\u003e`) across serialized JSON
/// `<tool_response>` payloads so untrusted database cells, column identifiers, or tool outputs
/// cannot inject raw `</tool_response>` or ChatML `<|im_end|>` / `<|im_start|>` tokens.
#[must_use]
pub fn escape_json_angle_brackets_for_wire(obs_json: &str) -> Cow<'_, str> {
    if !obs_json.contains(['<', '>']) {
        return Cow::Borrowed(obs_json);
    }
    let mut out = String::with_capacity(obs_json.len() + 16);
    for ch in obs_json.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            other => out.push(other),
        }
    }
    Cow::Owned(out)
}

/// Neutralize ChatML and route-tag breakout markers inside plain-text `<tool_response>` bodies
/// (`S2_ddl_sketch` / `R2_psql_regress_out`) without escaping ordinary SQL `<`, `>`, `<=`, `>=`,
/// `<>`, or `->` operators.
#[must_use]
pub fn sanitize_tool_response_text_for_wire(body_text: &str) -> Cow<'_, str> {
    let lower_needed = body_text.contains(['\0', '\u{200b}'])
        || body_text.contains("<|")
        || body_text.contains("|>")
        || body_text.contains("</")
        || body_text.contains("<tool_")
        || body_text.contains("<TOOL_")
        || body_text.contains("<schema")
        || body_text.contains("<SCHEMA")
        || body_text.contains("<think")
        || body_text.contains("<THINK")
        || body_text.contains("<sql")
        || body_text.contains("<SQL")
        || body_text.contains("<result")
        || body_text.contains("<RESULT")
        || body_text.contains("<to_user")
        || body_text.contains("<TO_USER");
    if !lower_needed {
        // Also check mixed-case `<Tool_Response` etc. only if `<` is present at all.
        if !body_text.contains('<') {
            return Cow::Borrowed(body_text);
        }
        let lower = body_text.to_ascii_lowercase();
        if ![
            "<tool_response",
            "<schema",
            "<think",
            "<sql>",
            "<result>",
            "<to_user>",
        ]
        .iter()
        .any(|needle| lower.contains(needle))
        {
            return Cow::Borrowed(body_text);
        }
    }
    let mut s = body_text
        .replace('\u{200b}', "\u{200b}z")
        .replace('\0', "\u{200b}0")
        .replace("<|", "<\u{200b}|")
        .replace("|>", "|\u{200b}>")
        .replace("</", "<\u{200b}/");
    for tag in [
        "tool_response",
        "schema",
        "think",
        "sql>",
        "result>",
        "to_user>",
    ] {
        loop {
            let lower = s.to_ascii_lowercase();
            let needle = format!("<{tag}");
            let Some(pos) = lower.find(&needle) else {
                break;
            };
            s.insert(pos + 1, '\u{200b}');
        }
    }
    Cow::Owned(s)
}

/// Recover literal text after the observation envelope has been removed.
#[must_use]
pub fn decode_tool_response_text(body: &str) -> Cow<'_, str> {
    if !body.contains('\u{200b}') {
        return Cow::Borrowed(body);
    }
    let mut decoded = String::with_capacity(body.len());
    let mut chars = body.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '\u{200b}' {
            decoded.push(ch);
        } else if chars.next_if_eq(&'z').is_some() {
            decoded.push('\u{200b}');
        } else if chars.next_if_eq(&'0').is_some() {
            decoded.push('\0');
        }
    }
    Cow::Owned(decoded)
}

/// Canonicalized `<tool_response>` / tool-observation wire chunk wrapping [`NormalizedWireChunk`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ObservationWireChunk(NormalizedWireChunk);

impl ObservationWireChunk {
    pub const OPEN: &'static str = "<|im_start|>user\n<tool_response>\n";
    pub const CLOSE: &'static str = "\n</tool_response><|im_end|>\n";

    #[must_use]
    pub const fn from_normalized(chunk: NormalizedWireChunk) -> Self {
        Self(chunk)
    }

    /// Wrap a pre-sanitized wire envelope (such as `tml_v0` `<|message_tool|>...<|end_message|>`)
    /// **verbatim** without running ChatML `<tool_response>` JSON normalization.
    #[must_use]
    pub fn from_verbatim_envelope(envelope: impl Into<String>) -> Self {
        Self(NormalizedWireChunk::from_user_prompt_envelope(envelope))
    }

    /// Wrap a JSON `<tool_response>` body in `<|im_start|>user\n<tool_response>\n...` with `<`/`>` escaped.
    #[must_use]
    pub fn from_tool_response_json(mode: Mode, obs_json: &str) -> Self {
        let safe_json = escape_json_angle_brackets_for_wire(obs_json);
        let raw = format!("{}{safe_json}{}", Self::OPEN, Self::CLOSE);
        Self(NormalizedWireChunk::normalize(&raw, Some(mode)))
    }

    /// Wrap a plain-text `<tool_response>` body (`S2_ddl_sketch` / `R2_psql_regress_out`) while
    /// preserving SQL `<`/`>`/`<=`/`>=`/`->` operators and neutralizing wire breakout tags.
    #[must_use]
    pub fn from_tool_response_text(mode: Mode, body_text: &str) -> Self {
        let safe_text = sanitize_tool_response_text_for_wire(body_text);
        let raw = format!("{}{safe_text}{}", Self::OPEN, Self::CLOSE);
        Self(NormalizedWireChunk::normalize(&raw, Some(mode)))
    }

    /// Extract the inner `<tool_response>` body slice between [`Self::OPEN`] and [`Self::CLOSE`].
    pub fn extract_tool_response_body(wire: &str) -> Result<&str, CoreProtocolError> {
        wire.strip_prefix(Self::OPEN)
            .and_then(|body| body.strip_suffix(Self::CLOSE))
            .ok_or_else(|| {
                CoreProtocolError::BoundaryViolation(
                    "expected a complete tool-response envelope".to_string(),
                )
            })
    }

    /// Decode a recorded `<tool_response>` JSON body strictly.
    pub fn decode_tool_response<'wire, T: Deserialize<'wire>>(
        wire: &'wire str,
    ) -> Result<T, CoreProtocolError> {
        let json = wire
            .strip_prefix(Self::OPEN)
            .and_then(|body| body.strip_suffix(Self::CLOSE))
            .ok_or_else(|| {
                CoreProtocolError::BoundaryViolation(
                    "expected a complete tool-response envelope".to_string(),
                )
            })?;
        serde_json::from_str(json).map_err(|err| {
            CoreProtocolError::BoundaryViolation(format!("invalid tool-response JSON: {err}"))
        })
    }

    #[must_use]
    pub fn normalize(raw_wire: &str, mode: Mode) -> Self {
        Self(NormalizedWireChunk::normalize(raw_wire, Some(mode)))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    #[must_use]
    pub const fn as_normalized(&self) -> &NormalizedWireChunk {
        &self.0
    }

    #[must_use]
    pub fn into_normalized(self) -> NormalizedWireChunk {
        self.0
    }

    #[must_use]
    pub fn into_string(self) -> String {
        self.0.into_inner()
    }
}

impl std::ops::Deref for ObservationWireChunk {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl AsRef<str> for ObservationWireChunk {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl std::fmt::Display for ObservationWireChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<ObservationWireChunk> for NormalizedWireChunk {
    fn from(chunk: ObservationWireChunk) -> Self {
        chunk.0
    }
}

impl From<ObservationWireChunk> for String {
    fn from(chunk: ObservationWireChunk) -> Self {
        chunk.0.into_inner()
    }
}

/// Interactive widget classification shared across SQL, Rust AST, `Exo`, TUI, and JSON-RPC sessions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AskWidgetKind {
    /// `[MODE: Ask]` conversational clarification (`<to_user>...</to_user>` -> free-text reply).
    ConversationalClarify,
    /// Out-of-context `[MODE: Write]` confirmation dock showing exact SQL (`Approve | Veto | Revise(note)`).
    WriteSqlConfirm { sql: String },
}

impl AskWidgetKind {
    #[must_use]
    pub const fn slug(&self) -> &'static str {
        match self {
            Self::ConversationalClarify => "conversational_clarify",
            Self::WriteSqlConfirm { .. } => "write_sql_confirm",
        }
    }
}

/// Exhaustive step disposition of a completed assistant turn (`Free TurnStepDisposition ()`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TurnStepDisposition {
    /// Execute domain action, prefill observation, and continue OODA loop.
    AutoContinueDb,
    /// Suspend for interactive `WriteSqlConfirm` or `ConversationalClarify` dock.
    SuspendForAsk {
        lead_in_prose: String,
        widget: AskWidgetKind,
    },
    /// Terminal turn (`Result`, `Abstain`, `Exo::Respond`, or chitchat `Ask`) yielding back to caller.
    YieldToPrompt,
}

/// Domain-agnostic observation contract implemented by `DriverObservation` (`portia-sql`),
/// `RustAstObservation` (`portia_worlds_extra::rust_ast`), and `ExoToolOutcome` (`portia-exo`).
pub trait EpisodeObservation<P: WireProtocol = QwenChatMlProtocol>:
    Clone + std::fmt::Debug
{
    fn event_id(&self) -> &str;
    fn mode(&self) -> P::ModeId;
    fn is_ok(&self) -> bool;
    /// Cartridge prefill bank routed for this observation (`Prefill:ToolObs` vs `Prefill:ToolObsError`).
    fn observation_prefill_bank(&self) -> crate::CartridgeBank {
        crate::CartridgeBank::tool_observation(self.is_ok())
    }
    fn error_message(&self) -> Option<&str>;
    fn rows_affected(&self) -> usize;
    /// True iff this observation represents a durably committed domain mutation
    /// (for SQL, backed by an explicit transaction commit receipt rather than `rows_affected > 0`).
    fn write_committed(&self) -> bool {
        self.is_ok() && self.rows_affected() > 0
    }
    /// True iff this observation represents a committed mutation by this session that net-advanced
    /// domain state (`db_version_after > db_version_before` on SQL `WriteCommitReceipt`).
    fn write_mutated_state(&self) -> bool {
        self.write_committed()
    }
    fn has_ask_reply(&self) -> bool;
    fn is_chat_continuation(&self) -> bool;
    fn format_wire_chunk(&self) -> Result<ObservationWireChunk, BoxedEnvError>;
    /// When a cursor-based `Mode::Result` commit (`RETURN rows\n<summary>`) resolves against the
    /// session's verified `last_read` cursor, returns the materialized [`portia_sql_types::ResultPayload`].
    fn resolved_result_payload(&self) -> Option<portia_sql_types::ResultPayload> {
        None
    }
}

/// Snapshot-rollback + suffix-prefill demand emitted on `Fold` / `Rewind` (`ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayFromSnapshotDemand {
    pub snapshot_id: SnapshotId,
    pub prefix_unchanged_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_prefix_sha256: Option<String>,
    pub suffix_spans: Vec<ReplaySuffixSpan>,
    pub save_post_replay_snapshot: Option<SnapshotId>,
}

/// Worker reply matching [`ReplayFromSnapshotDemand`] (`ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayFromSnapshotReply {
    pub snapshot_id: SnapshotId,
    pub prefix_unchanged_tokens: usize,
    pub replayed_suffix_tokens: usize,
    pub seq_len_after: usize,
}

/// `4`-token `ShortConv`-collared KV splice demand emitted on `Fold` (`ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpliceKvSlotDemand {
    pub splice: Collar4SpliceWireSpec,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replacement_spans: Vec<ReplaySuffixSpan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub save_post_splice_snapshot: Option<SnapshotId>,
}

/// Worker reply matching [`SpliceKvSlotDemand`] (`ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpliceKvSlotReply {
    pub receipt: ExoSpliceReceipt,
    pub seq_len_after: usize,
}

/// Pure zero-I/O environment-state coalgebra implemented by `ExoEpisodeState` (`portia-exo`) and
/// deterministic test models without requiring `portia-runtime` (`ADR-05`, `ADR-11`).
pub trait CoalgebraDomainEnv<P: WireProtocol>: Sized {
    fn sql_session_socket(&self) -> Option<portia_sql_types::SqlSessionSocket> {
        None
    }

    type Observation: EpisodeObservation<P>;

    fn state_version(&self) -> u64;

    fn write_confirm_state(&self) -> crate::WriteConfirmState {
        crate::WriteConfirmState::Ready
    }

    fn open_turn_spec(&self, turn_index: usize) -> Result<P::TurnSpec, BoxedEnvError>;

    fn classify_turn(&self, completed: &CompletedRelayTurn<P>, turn_index: usize)
        -> TurnStepDisposition;

    fn take_pending_kv_splice(
        &mut self,
        _observation: &Self::Observation,
    ) -> Option<SpliceKvSlotDemand> {
        None
    }

    fn take_pending_snapshot_replay(
        &mut self,
        _observation: &Self::Observation,
    ) -> Option<ReplayFromSnapshotDemand> {
        None
    }

    fn chitchat_turn_observation(&self, _ui_turn_index: usize) -> Option<Self::Observation> {
        None
    }
}

/// Linear continuation token accepting *only* the exact `Reply` type matching its emitted request.
pub trait IndexedContinuation<Reply>: Sized {
    type Step;
    type Error: std::error::Error;

    fn resume(self, reply: Reply) -> Result<Self::Step, Self::Error>;
}

/// Pure `HarnessPen` prefill demand emitted by [`TurnCoalgebraStep::Prefill`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillDemand {
    pub requested_bank: CartridgeBank,
    pub resolved_bank: CartridgeBank,
    pub pen: PenOwner,
    pub chunk: NormalizedWireChunk,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub token_batches: Vec<Vec<u32>>,
    pub kv_disposition: KvPrefillDisposition,
}

/// Reply token matching [`PrefillDemand`] (`ADR-03`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PrefillReply {
    /// Checkpoint identity measured at the first task prefill, retained for deterministic replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_family: Option<crate::ModelFamily>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qwen_thinking_tokens: Option<crate::bpe::QwenThinkingTokens>,
    pub token_ids: Vec<u32>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::coords::keyed_by_layer"
    )]
    pub captured_layers: LayerMap<CapturedLayerState>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::coords::keyed_by_site"
    )]
    pub captured_sites: SiteMap<CapturedLayerState>,
}

/// Pure per-token sample demand emitted by [`TurnCoalgebraStep::SampleToken`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleTokenDemand {
    pub requested_bank: CartridgeBank,
    pub resolved_bank: CartridgeBank,
    pub pen: PenOwner,
    pub phase: RelayPhase,
    pub allowed_token_ids: Option<Vec<u32>>,
    pub grammar_spec: Option<GrammarCartridgeSpec>,
}

/// Reply token matching [`SampleTokenDemand`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleTokenReply {
    pub token_id: u32,
    pub token_piece: String,
    pub token_ids: Vec<u32>,
}

/// Pure per-token KV-consume demand emitted by [`TurnCoalgebraStep::ConsumeToken`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsumeTokenDemand {
    pub requested_bank: CartridgeBank,
    pub resolved_bank: CartridgeBank,
    pub pen: PenOwner,
    pub token_id: u32,
}

/// Reply token matching [`ConsumeTokenDemand`] (`ADR-03`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ConsumeTokenReply {
    pub token_ids: Vec<u32>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::coords::keyed_by_layer"
    )]
    pub captured_layers: LayerMap<CapturedLayerState>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::coords::keyed_by_site"
    )]
    pub captured_sites: SiteMap<CapturedLayerState>,
}

/// Pure 1-RTT Option C turn generation demand emitted by [`TurnCoalgebraStep::GenerateSpan`].
pub type GenerateSpanDemand = ExoIsaTurnRequestSpec;

/// Reply token matching [`GenerateSpanDemand`].
pub type GenerateSpanReply = ExoIsaTurnOutput;

/// Stack-allocated continuation awaiting [`PrefillReply`].
#[derive(Debug, Clone, PartialEq)]
pub struct TurnPrefillCont<P: WireProtocol> {
    pub state: P::State,
    pub spec: P::TurnSpec,
}

/// Stack-allocated continuation awaiting [`SampleTokenReply`].
#[derive(Debug, Clone, PartialEq)]
pub struct TurnSampleCont<P: WireProtocol> {
    pub state: P::State,
    pub spec: P::TurnSpec,
}

/// Stack-allocated continuation awaiting [`ConsumeTokenReply`].
#[derive(Debug, Clone, PartialEq)]
pub struct TurnConsumeCont<P: WireProtocol> {
    pub state: P::State,
    pub spec: P::TurnSpec,
}

/// Stack-allocated continuation awaiting [`GenerateSpanReply`].
#[derive(Debug, Clone, PartialEq)]
pub struct TurnSpanCont<P: WireProtocol> {
    pub state: P::State,
    pub spec: P::TurnSpec,
}

impl<P: WireProtocol> IndexedContinuation<PrefillReply> for TurnPrefillCont<P> {
    type Step = TurnCoalgebraStep<P>;
    type Error = CoreProtocolError;

    fn resume(self, reply: PrefillReply) -> Result<Self::Step, Self::Error> {
        P::resume_prefill_coalgebra(self.state, self.spec, reply)
    }
}

impl<P: WireProtocol> IndexedContinuation<SampleTokenReply> for TurnSampleCont<P> {
    type Step = TurnCoalgebraStep<P>;
    type Error = CoreProtocolError;

    fn resume(self, reply: SampleTokenReply) -> Result<Self::Step, Self::Error> {
        P::resume_sample_coalgebra(self.state, self.spec, reply)
    }
}

impl<P: WireProtocol> IndexedContinuation<ConsumeTokenReply> for TurnConsumeCont<P> {
    type Step = TurnCoalgebraStep<P>;
    type Error = CoreProtocolError;

    fn resume(self, reply: ConsumeTokenReply) -> Result<Self::Step, Self::Error> {
        P::resume_consume_coalgebra(self.state, self.spec, reply)
    }
}

impl<P: WireProtocol> IndexedContinuation<GenerateSpanReply> for TurnSpanCont<P> {
    type Step = TurnCoalgebraStep<P>;
    type Error = CoreProtocolError;

    fn resume(self, reply: GenerateSpanReply) -> Result<Self::Step, Self::Error> {
        P::resume_span_coalgebra(self.state, self.spec, reply)
    }
}

/// Pure, zero-I/O turn-level step frame parameterized over `P: WireProtocol` (`ADR-05`).
#[must_use]
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum TurnCoalgebraStep<P: WireProtocol> {
    Prefill {
        req: PrefillDemand,
        cont: TurnPrefillCont<P>,
    },
    SampleToken {
        req: SampleTokenDemand,
        cont: TurnSampleCont<P>,
    },
    ConsumeToken {
        req: ConsumeTokenDemand,
        cont: TurnConsumeCont<P>,
    },
    GenerateSpan {
        req: GenerateSpanDemand,
        cont: TurnSpanCont<P>,
    },
    Complete(CompletedRelayTurn<P>),
}
