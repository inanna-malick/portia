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

use serde::{Deserialize, Serialize};
use std::fmt;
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
pub use portia_sql_types::{ResultPayload, ResultRowObject, ResultRowSource, ResultWireCommit};
pub use exo::{
    decode_strict_json_object, validate_framed_wire, AnchorExecVerdict, CaptureSpecItem,
    CaptureSpecManifest, CartridgeRequestSpec, Collar4SpliceWireSpec, D1AnchorKind,
    D1ExperimentArm, DeflateSelector, DeflateTurnResolution, DeflationBasisSource,
    EpisodeH0Verdict, EpisodeLineageKey, ExoAnchorKind, ExoChannel, ExoForkKind, ExoIsaBranchSpec,
    ExoPlanGearShiftSpec, ExoRoleEnvelope, ExoSamplingParams, ExoSpliceReceipt, ExoSpliceRegime,
    ExportedWorkspacePatch, FlightBreakpointPolicy, FlightTurnSelector, FramedWireTokens,
    HabitatKlResult, HardwareProfilePreset, HippocraticPreflightReport, KvSlotId, MilliScalar,
    NamedTokenSpan, ParquetSafetensorsBundlePaths, PatchEvalArmSpec, PatchEvalArmWeights,
    PatchEvalPromptItem, PatchEvalSpecManifest, PatchEvalTargetSpec, PatchExportOrigin,
    InklingPlainBpeTokens, PostExecYieldPolicy, ProcessExitState, ReplaySuffixSpan, RepoSlug,
    ResourceProfileError, RouteScoreDomain, RunResourceProfile, SidecarExportTarget, SnapshotId,
    TmlReasoningEffort, TmlRouteTag, TokenFramingError, TrajectoryRole, Visit41DeflationWireSpec,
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
    decode_tool_response_text, escape_json_angle_brackets_for_wire, sanitize_tool_response_text_for_wire, AskWidgetKind,
    BoxedEnvError, CoalgebraDomainEnv, EpisodeObservation, GenerateSpanDemand, GenerateSpanReply,
    IndexedContinuation, ObservationWireChunk, ReplayFromSnapshotDemand, ReplayFromSnapshotReply,
    SpliceKvSlotDemand, SpliceKvSlotReply, TurnCoalgebraStep, TurnStepDisposition,
};
pub use mount_policy::{
    CartridgeBank, ExoRoleStance, MountPolicy, NonBaseCartridgeBank, PenOwner, PrefillSegmentKind,
    WireBankKey,
};
pub use provenance::{
    ArtifactKind, ArtifactProvenanceRecord, AxisMismatch, CanonicalClientPath, CanonicalRepoId,
    CheckpointCompatibilityKey, CompatibilityAxis, ComputeDtype, LayerAttentionKind,
    MeasuredWorkerHello, ModelFamily, ModelSourceSpec, OutputHeadBinding, ProvenanceAttestation,
    ProvenanceError, QueryLayout, QwenScaleBand, QwenToolTokenWitness, QwenTuningVariant,
    RmsNormWeightConvention, SqlCartridgeLookup,
};
pub use relay::{
    partition_qwen_sibling_tokens, Bf16LayerForwardInspection, DeflatedSiblingsWireReply,
    DeflatedSiblingsWireRequest, EmptyLiteralSet, ExoIsaTurnAction, ExoIsaTurnOutput,
    ExoIsaTurnRequestSpec, GenerateRawTokensBatchReply, GenerateRawTokensBatchRequest,
    GenerateRawTokensReply, GenerateRawTokensRequest, GrammarCartridgeSpec, InklingExoIsaProtocol,
    InspectBf16ForwardReply, InspectBf16ForwardRequest, KvPrefillDisposition, LayerHookPoint,
    LegalModeSet, NormalizedWireChunk, NonEmptyLiterals, PayloadGrammarAutomaton,
    PlannedTrunkStep, PostDivergenceBranchSpan, PreDivergenceCursor, PreDivergenceCursorSource,
    QwenChatMlProtocol, QwenDeflatedSiblingsReply, QwenDeflatedSiblingsRequest, QwenDeflationArm,
    QwenInterventionSiteSpec, QwenPairwiseCursorRecord, QwenSiblingLaneOutput, QwenSiblingTurnSpec,
    GenerationStopReason, QwenTurnWireStyle, SiblingDivergenceVerdict, SiblingPairVerdictKind,
    SpanCartridge, SpanGrammarSource, TopTokenLogit, UnconstrainedGrammarCartridge,
    WhitenerArtifactRef, WireModeLabel, WireProtocol,
};

/// The canonical 6-mode epistemic action vocabulary (`PROBE, READ, ASK, WRITE, RESULT, ABSTAIN`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Mode {
    #[serde(alias = "PROBE")]
    Probe,
    #[serde(alias = "READ")]
    Read,
    #[serde(alias = "ASK")]
    Ask,
    #[serde(alias = "WRITE")]
    Write,
    #[serde(alias = "RESULT")]
    Result,
    #[serde(alias = "ABSTAIN")]
    Abstain,
}

/// Coupled 2-slot `[radial_slot, tangential_slot]` index pair inside the `[0 .. 32)` router bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RouterSlotPair {
    pub radial_slot: usize,
    pub tangential_slot: usize,
}

impl portia_sql_types::SqlRuleModes for Mode {
    const PROBE: Self = Self::Probe;
    const READ: Self = Self::Read;
    const ASK: Self = Self::Ask;
    const WRITE: Self = Self::Write;
    const RESULT: Self = Self::Result;
    const ABSTAIN: Self = Self::Abstain;
}

impl Mode {
    pub const ALL: [Mode; 6] = [
        Mode::Probe,
        Mode::Read,
        Mode::Ask,
        Mode::Write,
        Mode::Result,
        Mode::Abstain,
    ];

    /// Canonical wire string emitted inside `[MODE: <as_str>]`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Mode::Probe => "PROBE",
            Mode::Read => "READ",
            Mode::Ask => "ASK",
            Mode::Write => "WRITE",
            Mode::Result => "RESULT",
            Mode::Abstain => "ABSTAIN",
        }
    }

    /// Parse a canonical 6-mode label (with optional leading/trailing whitespace).
    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim() {
            "PROBE" => Some(Mode::Probe),
            "READ" => Some(Mode::Read),
            "ASK" => Some(Mode::Ask),
            "WRITE" => Some(Mode::Write),
            "RESULT" => Some(Mode::Result),
            "ABSTAIN" => Some(Mode::Abstain),
            _ => None,
        }
    }

    /// Exact first-token BPE ID in the shared 248,320-token Qwen3.5 (0.8B / 4B / 27B) vocabulary
    /// when prefill ends at `[MODE:` (no trailing space).
    pub const fn qwen35_first_token_id(self) -> u32 {
        match self {
            Mode::Probe => 5140,    // " PRO"
            Mode::Read => 18104,    // " READ"
            Mode::Ask => 5574,      // " AS"
            Mode::Write => 37272,   // " WRITE"
            Mode::Result => 27604,  // " RESULT"
            Mode::Abstain => 13732, // " AB"
        }
    }

    /// Remaining BPE continuation token IDs (before `]` = 60) in Qwen3.5.
    pub const fn qwen35_continuation_token_ids(self) -> &'static [u32] {
        match self {
            Mode::Probe => &[11261],       // "BE"
            Mode::Read => &[],             // single token " READ"
            Mode::Ask => &[42],            // "K"
            Mode::Write => &[],            // single token " WRITE"
            Mode::Result => &[],           // single token " RESULT"
            Mode::Abstain => &[759, 6622], // "ST", "AIN"
        }
    }

    /// Canonical outbound route tag for this mode's payload block.
    pub const fn route_tag(self) -> RouteTag {
        match self {
            Mode::Probe | Mode::Read | Mode::Write => RouteTag::ToDatabase,
            Mode::Ask | Mode::Abstain => RouteTag::ToInquirer,
            Mode::Result => RouteTag::Result,
        }
    }

    /// Strongly-typed coupled 2-slot (`radial_slot`, `tangential_slot`) pair inside `[0 .. 32)`.
    pub const fn router_slot_pair(self) -> RouterSlotPair {
        let idx = match self {
            Mode::Probe => 0,
            Mode::Read => 1,
            Mode::Ask => 2,
            Mode::Write => 3,
            Mode::Result => 4,
            Mode::Abstain => 5,
        };
        RouterSlotPair {
            radial_slot: 2 * idx,
            tangential_slot: 2 * idx + 1,
        }
    }
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical outbound/inbound XML channel tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RouteTag {
    ToDatabase,
    ToInquirer,
    Result,
}

impl RouteTag {
    pub const fn open_tag(self) -> &'static str {
        match self {
            RouteTag::ToDatabase => "<sql>",
            RouteTag::ToInquirer => "<to_user>",
            RouteTag::Result => "<result>",
        }
    }

    pub const fn close_tag(self) -> &'static str {
        match self {
            RouteTag::ToDatabase => "</sql>",
            RouteTag::ToInquirer => "</to_user>",
            RouteTag::Result => "</result>",
        }
    }

    /// Accepted closing tags for this route. `ToDatabase`
    /// retains unconstrained Qwen `<tool_call>` compatibility while `ToInquirer` accepts only
    /// canonical `</to_user>` and `Result` accepts only `</result>`.
    pub const fn accepted_close_tags(self) -> &'static [&'static str] {
        match self {
            RouteTag::ToDatabase => &["</sql>", "</tool_call>", "</to_database>", "</to_sql>"],
            RouteTag::ToInquirer => &["</to_user>"],
            RouteTag::Result => &["</result>"],
        }
    }
}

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
