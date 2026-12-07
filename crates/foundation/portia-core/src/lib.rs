//! `portia-core` — Shared Vocabulary, Phase-Bank Spine, Single-Pen Automaton, & Hylomorphism Kernel.
//!
//! ## Two-Stage `SpanCartridge` Architecture (`Compile-Time Circuit ⋉ Turn-Time Automaton`)
//!
//! Portia pairs continuous weight-space steering (`portia_compiler::ir::Circuit` $\to \Delta W$) with
//! discrete BPE logit masking ([`PayloadGrammarAutomaton`] $\to$ [`GrammarCartridgeSpec`]) across one
//! shared set of phase and coordinate newtypes:
//! - **Shared Phase & Coordinate Spine:** [`Mode`], [`RouteTag`], [`CartridgeBank`], [`MountPolicy`],
//!   [`PenOwner`], [`LayerIndex`], [`TokenId`], [`BaseIntermediateSize`], [`PhysicalSlotIndex`], and
//!   [`NormalizedWireChunk`].
//! - **Why Two Stages ([`SpanGrammarSource`]):** Weight circuits (`ir::Circuit`) are compiled **once
//!   per base checkpoint** (`CompileTime`) and remain **schema-agnostic** across any database —
//!   composing $K$ unimodal `Locus` sub-cone diodes (`2K` slots, e.g. `20` `EpistemicRuleTag`s = `40` slots)
//!   into piecewise-linear non-convex [`Mode`] regions on [`CartridgeBank::OrientTrunk`] — whereas
//!   relational grammars (`EpistemicSqlGrammarCartridge`) evolve **per turn** (`TurnTime`, `< 2 ms`)
//!   as `SHOW TABLES;` and `DESCRIBE <table>;` progressively unlock live table metadata.
//!   At runtime, [`relay::RelayMachine`] mounts `CartridgeBank` slots and activates `GrammarCartridgeSpec`
//!   masks on the exact same BPE token boundaries (`|ActivePen(t)| == 1`).

use thiserror::Error;

pub mod bpe;
pub use bpe::PlainBpeTokens;
pub mod coords;
pub use coords::wire_layer;
pub mod domain;
pub mod exo;
pub mod hylo;
pub mod language;
pub mod machine;
mod mount_policy;
pub mod provenance;
pub mod relay;
pub use provenance::{WireCartridgeHeader, TOTAL_RESERVED_SLOTS};

#[cfg(any(test, feature = "proptest-support"))]
pub use coords::proptest_support;
pub use coords::{
    banks_keyed_by_coord, keyed_by_coord, AnchorId, AnchorParent, BaseIntermediateSize,
    CanonicalCoordMapWire, CaptureValues, CapturedLayerState, ContainerId, CoordError,
    ExoPatchableTokenId, ExpertIndex, GitCommitSha, GlobalStep, JjChangeId, JjOpId, LayerIndex,
    LayerMap, LoopSiteCoord, ManifestCoordKey, PhysicalSlotIndex, PhysicalSlotSpan,
    RecurrentLoopTopology, RelativeSlotOffset, SiteMap, TokenId, TokenOffset, TokenSpan,
    VisitIndex, VisitStepIndex,
};
pub use domain::{
    FirstRowAbortReason, PriorReadState, ReadCompleteness,
    ReadTruncationReason, ResultRowPresence, SessionInterruptReply,
    SessionPolicyError, SessionResumeAction, SessionWritePolicy,
    WriteConfirmParseError, WriteConfirmReply, WriteConfirmState,
};
pub use portia_sql_types::{
    Mode, ModeAffordanceSpec, ResultPayload, ResultRowObject, ResultRowSource, ResultWireCommit,
    RouteTag, RouterSlotPair, SessionAffordanceTemplate,
};
pub use exo::{
    decode_strict_json_object, validate_framed_wire, AnchorExecVerdict, CaptureSpecItem,
    CaptureSpecManifest, CartridgeRequestSpec, Collar4SpliceWireSpec, D1AnchorKind,
    D1ExperimentArm, DeflateSelector, DeflateTurnResolution, DeflationBasisSource,
    EpisodeH0Verdict, EpisodeLineageKey, ExoAnchorKind, ExoAssistantTurnSpec, ExoChannel,
    ExoForkKind, ExoGuidedPayloadInput, ExoGuidedReplayWireSpec, ExoGuidedTurnMode,
    ExoIsaBranchSpec, ExoPlanGearShiftSpec, ExoRoleEnvelope, ExoSamplingParams,
    ExoSeededThinkWireSpec, ExoSpliceReceipt, ExoSpliceRegime, ExoTurnActuationWire,
    ExoTurnOrigin, ExportedWorkspacePatch, FlightBreakpointPolicy, FlightTurnSelector,
    FramedWireTokens, HabitatKlResult, HardwareProfilePreset, HippocraticPreflightReport,
    KvSlotId, MilliScalar, NamedTokenSpan, ParquetSafetensorsBundlePaths, PatchEvalArmSpec,
    PatchEvalArmWeights, PatchEvalPromptItem, PatchEvalSpecManifest, PatchEvalTargetSpec,
    PatchExportOrigin, InklingPlainBpeTokens, PostExecYieldPolicy, ProcessExitState,
    ReplaySuffixSpan, RepoSlug, ResourceProfileError, RouteScoreDomain, RunResourceProfile,
    SidecarExportTarget, SnapshotId, ThinkStem, TmlReasoningEffort, TmlRouteTag,
    TokenFramingError, TrajectoryRole, Visit41DeflationWireSpec,
    WorkerEndpointSpec, WorkspaceMutationState, DEEPSWE_MULTI_SEGMENT_REPO_PREFIXES,
    DEFAULT_EXO_KERNEL_CARD, DEFAULT_EXO_MAX_TURN_TOKENS, DEFAULT_MAX_RUT_LAG,
    EXO_TOOL_DECLARE_XML,
    INKLING_2_MINI_HIDDEN_SIZE, INKLING_COLLAR_TOKENS, INKLING_NATURAL_VOCAB_LIMIT,
    INKLING_SWA_WINDOW_TOKENS, INKLING_UNPADDED_VOCAB_SIZE, INKLING_VOCAB_SIZE, TOK_CONTENT_IMAGE,
    TOK_CONTENT_TEXT, TOK_CONTENT_THINKING, TOK_CONTENT_TOOL_ERROR, TOK_CONTENT_XML,
    TOK_END_MESSAGE, TOK_IMAGE_PLACEHOLDER, TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT,
    TOK_MESSAGE_MODEL, TOK_MESSAGE_SYSTEM, TOK_MESSAGE_TOOL, TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
};
pub use machine::{
    decode_tool_response_text, escape_json_angle_brackets_for_wire, format_user_prompt_envelope,
    sanitize_tool_response_text_for_wire, sanitize_user_prompt_for_chatml, AskWidgetKind,
    BoxedEnvError, CoalgebraDomainEnv, EpisodeObservation, GenerateSpanDemand, GenerateSpanReply,
    IndexedContinuation, ObservationWireChunk, ReplayFromSnapshotDemand, ReplayFromSnapshotReply,
    SpliceKvSlotDemand, SpliceKvSlotReply, TurnCoalgebraStep, TurnStepDisposition,
};
pub use mount_policy::{
    CartridgeBank, ExoHyloPhase, ExoRoleStance, MountPolicy, NonBaseCartridgeBank, PenOwner,
    PrefillSegmentKind, WireBankKey,
};
pub use provenance::{
    ArtifactKind, ArtifactProvenanceRecord, AxisMismatch, CanonicalClientPath, CanonicalRepoId,
    CheckpointCompatibilityKey, CompatibilityAxis, ComputeDtype, LayerAttentionKind,
    MeasuredWorkerHello, ModelFamily, ModelSourceSpec, OutputHeadBinding, ProvenanceAttestation,
    ProvenanceError, QueryLayout, QwenScaleBand, QwenToolTokenWitness, QwenTuningVariant,
    RmsNormWeightConvention, SqlCartridgeLookup,
};
pub use relay::{
    format_assistant_turn_payload_framing, format_settled_assistant_turn_spec,
    SettledAssistantTurnSpec, ThinkingBudgetPolicy,
    partition_qwen_sibling_tokens, Bf16LayerForwardInspection, CausalSwapArmWireResult,
    DeflatedSiblingsWireReply, DeflatedSiblingsWireRequest, DirectionalDonorSwapWireSummary,
    EmptyLiteralSet, ExoIsaTurnAction, ExoIsaTurnOutput, ExoIsaTurnRequestSpec,
    GenerateRawTokensBatchReply, GenerateRawTokensBatchRequest, GenerateRawTokensReply,
    GenerateRawTokensRequest, GenerationStopReason, GrammarCartridgeSpec, InklingExoIsaProtocol,
    InspectBf16ForwardReply, InspectBf16ForwardRequest, KvPrefillDisposition, LayerHookPoint,
    LegalModeSet, NormalizedWireChunk, NonEmptyLiterals, PayloadGrammarAutomaton,
    PlannedTrunkStep, PostDivergenceBranchSpan, PreDivergenceCursor, PreDivergenceCursorSource,
    QwenChatMlProtocol, QwenDeflatedSiblingsReply, QwenDeflatedSiblingsRequest, QwenDeflationArm,
    QwenInterventionSiteSpec, QwenPairwiseCursorRecord, QwenPinSubspaceSpec, QwenPrefixSpanSpec,
    QwenSiblingLaneOutput, QwenSiblingTurnSpec, QwenTurnWireStyle, RawKvPersistence,
    SiblingDivergenceVerdict, SiblingPairVerdictKind, SpanCartridge, SpanGrammarSource,
    TopTokenLogit, UnconstrainedGrammarCartridge, VerifyCausalForkSwapReply,
    VerifyCausalForkSwapRequest, WhitenerArtifactRef, WireModeLabel, WireProtocol,
};

#[derive(Debug, Error)]
pub enum CoreProtocolError {
    #[error("invalid mode label: {0:?}")]
    InvalidModeLabel(String),
    #[error("single-pen handoff violation at step {step}: {detail}")]
    SinglePenViolation { step: usize, detail: String },
    #[error("unexpected framing or boundary token: {0}")]
    BoundaryViolation(String),
    /// The router emitted a mode that the mounted [`relay::PayloadGrammarAutomaton`] seals for the
    /// current epistemic state. Legal-model gate: a sealed mode must fail **here**, at the mode
    /// boundary, instead of reaching a payload grammar (which could panic or, worse, fall open to
    /// unconstrained generation).
    #[error("mode {mode:?} is sealed for the current state (legal modes: {legal:?})")]
    IllegalModeForState { mode: Mode, legal: Vec<Mode> },
}
