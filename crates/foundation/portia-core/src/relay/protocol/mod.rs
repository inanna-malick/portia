//! Generic `WireProtocol` abstraction unifying token-stepped `QwenChatMlProtocol` (`[MODE:`
//! straddled-BPE relay) and 1-RTT Option C `InklingExoIsaProtocol` (`15`-token Special-Token ISA).

pub mod inkling_exo_isa;
pub mod qwen_chatml;
pub mod sibling_deflation;

pub use inkling_exo_isa::{
    ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest, ExoIsaTurnAction, ExoIsaTurnOutput,
    ExoIsaTurnRequestSpec, InklingExoIsaProtocol, InklingExoRelayState,
    DEFAULT_DEFLATED_SIBLING_GAMMA, DEFAULT_DEFLATED_SIBLING_STEM_TOKENS, MAX_DEFLATED_SIBLINGS,
};
pub use qwen_chatml::{QwenChatMlProtocol, QwenTurnGrammarSpec};
pub use sibling_deflation::{
    partition_qwen_sibling_tokens, Bf16LayerForwardInspection, BranchlessBankMuxWireSpec,
    CausalSwapArmWireResult, DeflatedSiblingsWireReply, DeflatedSiblingsWireRequest,
    DirectionalDonorSwapWireSummary, GenerateRawTokensBatchReply, GenerateRawTokensBatchRequest,
    GenerateRawTokensReply, GenerateRawTokensRequest, GenerationStopReason,
    InspectBf16ForwardReply, InspectBf16ForwardRequest, LayerHookPoint, PostDivergenceBranchSpan,
    PreDivergenceCursor, PreDivergenceCursorSource, QwenDeflatedSiblingsReply,
    QwenDeflatedSiblingsRequest, QwenDeflationArm, QwenInterventionSiteSpec,
    QwenPairwiseCursorRecord, QwenPinSubspaceSpec, QwenPrefixSpanSpec, QwenSiblingLaneOutput,
    QwenSiblingTurnSpec, RawKvPersistence, ReloadCartridgeReply, ReloadCartridgeRequest,
    SiblingDivergenceVerdict, SiblingPairVerdictKind, TopTokenLogit, VerifyCausalForkSwapReply,
    VerifyCausalForkSwapRequest, WhitenerArtifactRef, MAX_QWEN_DEFLATION_STEM_SPAN,
};

use super::{BankResolutionPolicy, CompletedRelayTurn, PenSpanRecord, RelayPhase};
use crate::machine::{
    ConsumeTokenReply, GenerateSpanReply, PrefillReply, SampleTokenReply, TurnCoalgebraStep,
};
use crate::{CartridgeBank, CoreProtocolError, Mode, RouteTag};
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::fmt;

/// Execution transport granularity of a [`WireProtocol`] (`ADR-01`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelayDispatchStyle {
    /// Per-token `SampleToken` + `ConsumeToken` stepping for straddled-BPE delimiters (`Qwen3.5`).
    TokenSteppedRelay,
    /// Single-RTT GPU `GenerateSpan` execution over non-straddling control tokens (`Inkling tml_v0`).
    SpanRpcRelay,
}

/// Protocol spine parameterizing `RelayMachine<P>`, `TurnCoalgebraStep<P>`, `EpistemicDomainEnv<P>`,
/// and `EpisodeMachine<Obs, P>` (`ADR-01`, `ADR-05`).
pub trait WireProtocol: Clone + fmt::Debug + PartialEq + Eq + 'static {
    type ModeId: Copy
        + Clone
        + fmt::Debug
        + PartialEq
        + Eq
        + Ord
        + std::hash::Hash
        + Serialize
        + DeserializeOwned;
    type Route: Copy
        + Clone
        + fmt::Debug
        + PartialEq
        + Eq
        + std::hash::Hash
        + Serialize
        + DeserializeOwned;
    type Action: Clone + fmt::Debug + PartialEq + Eq + Serialize + DeserializeOwned;
    type TurnSpec: Clone + fmt::Debug + PartialEq;
    type State: Clone + fmt::Debug + PartialEq;
    /// Token-stepped data grammars need a literal scanner. Native ISA protocols use unit.
    type PayloadSyntax: Copy;
    fn bind_data_syntax(inside_data_literal: fn(&str) -> bool) -> Self::PayloadSyntax;

    const DISPATCH_STYLE: RelayDispatchStyle;

    /// Open a pure `TurnCoalgebraStep<Self>` from `spec` and `bank_resolution` (`ADR-05`).
    fn begin_turn_coalgebra(
        bank_resolution: BankResolutionPolicy,
        spec: &Self::TurnSpec,
        thinking_tokens: Option<crate::bpe::QwenThinkingTokens>,
        syntax: Self::PayloadSyntax,
    ) -> TurnCoalgebraStep<Self>;

    /// Verify single-pen ownership and bank-detach laws across a completed turn's `spans`.
    fn verify_pen_schedule(spans: &[PenSpanRecord], syntax: Self::PayloadSyntax) -> Result<(), CoreProtocolError>;

    /// Resume a `TurnPrefillCont<Self>` continuation with `reply` (`ADR-05`).
    fn resume_prefill_coalgebra(
        _state: Self::State,
        _spec: Self::TurnSpec,
        _reply: PrefillReply,
    ) -> Result<TurnCoalgebraStep<Self>, CoreProtocolError> {
        Err(CoreProtocolError::BoundaryViolation(
            "protocol does not emit TurnPrefillCont".to_string(),
        ))
    }

    /// Resume a `TurnSampleCont<Self>` continuation with `reply` (`ADR-05`).
    fn resume_sample_coalgebra(
        _state: Self::State,
        _spec: Self::TurnSpec,
        _reply: SampleTokenReply,
    ) -> Result<TurnCoalgebraStep<Self>, CoreProtocolError> {
        Err(CoreProtocolError::BoundaryViolation(
            "protocol does not emit TurnSampleCont".to_string(),
        ))
    }

    /// Apply a complete, acknowledged multi-token thinking span during token-stepped wire replay.
    fn replay_thinking_span(
        _state: Self::State,
        _token_ids: Vec<u32>,
        _text: &str,
    ) -> Result<Self::State, CoreProtocolError> {
        Err(CoreProtocolError::BoundaryViolation(
            "protocol does not support batched thinking spans in token-stepped replay".into(),
        ))
    }

    /// Replace a pending Post thinking sample with a deterministic consume of its native closer.
    fn force_thinking_close(
        _state: Self::State,
        _spec: Self::TurnSpec,
    ) -> Result<TurnCoalgebraStep<Self>, CoreProtocolError> {
        Err(CoreProtocolError::BoundaryViolation("protocol has no Post thinking closer".into()))
    }

    /// Resume a `TurnConsumeCont<Self>` continuation with `reply` (`ADR-05`).
    fn resume_consume_coalgebra(
        _state: Self::State,
        _spec: Self::TurnSpec,
        _reply: ConsumeTokenReply,
    ) -> Result<TurnCoalgebraStep<Self>, CoreProtocolError> {
        Err(CoreProtocolError::BoundaryViolation(
            "protocol does not emit TurnConsumeCont".to_string(),
        ))
    }

    /// Resume a `TurnSpanCont<Self>` continuation with `reply` (`ADR-05`).
    fn resume_span_coalgebra(
        _state: Self::State,
        _spec: Self::TurnSpec,
        _reply: GenerateSpanReply,
    ) -> Result<TurnCoalgebraStep<Self>, CoreProtocolError> {
        Err(CoreProtocolError::BoundaryViolation(
            "protocol does not emit TurnSpanCont".to_string(),
        ))
    }

    /// Active [`RelayPhase`] inside `state` for `EpisodeWireSpan` attribution.
    fn current_phase(_state: &Self::State) -> RelayPhase {
        RelayPhase::TurnOpenPrefill
    }

    /// Number of [`PenSpanRecord`]s already committed inside `state`.
    fn current_span_count(_state: &Self::State) -> usize {
        0
    }

    /// Accumulated wire text inside `state` for `TokenBudgetExceeded` diagnostics.
    fn partial_wire_text(_state: &Self::State) -> String {
        String::new()
    }

    /// Most recently committed [`PenSpanRecord`] inside `state` (used on `ConsumeToken` completion).
    fn last_recorded_span(_state: &Self::State) -> Option<&PenSpanRecord> {
        None
    }

    /// Canonical requested consume [`CartridgeBank`] for the most recently planned trunk token.
    fn last_requested_consume_bank(_state: &Self::State) -> Option<CartridgeBank> {
        None
    }

    /// Project a selected Qwen [`Mode`] for `EpisodeWireSpan::inferred_mode` when applicable.
    fn current_qwen_inferred_mode(_state: &Self::State, _phase: RelayPhase) -> Option<Mode> {
        None
    }

    /// Project `Self::ModeId` to [`Mode`] when `Self` uses Qwen's 6-mode vocabulary.
    fn mode_as_qwen_mode(_mode: Self::ModeId) -> Option<Mode> {
        None
    }

    /// Project `Self::Route` to [`RouteTag`] for `EpisodeSpanKind::ToolObservation`.
    fn route_as_span_route(_route: Self::Route) -> RouteTag {
        RouteTag::ToDatabase
    }
}

/// Verify `spans` against protocol `P`'s single-pen schedule DFA (`ADR-01`).
pub fn verify_protocol_pen_schedule<P: WireProtocol>(
    spans: &[PenSpanRecord],
    syntax: P::PayloadSyntax,
) -> Result<(), CoreProtocolError> {
    P::verify_pen_schedule(spans, syntax)
}

/// Alias preserving source compatibility for Qwen callers referring to `CompletedQwenTurn`.
pub type CompletedQwenRelayTurn = CompletedRelayTurn<QwenChatMlProtocol>;
