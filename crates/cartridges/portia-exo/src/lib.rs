//! `portia-exo` — Pure Algebraic & Coalgebraic `Exo` Coding VM (`schema`, `automaton`, `dom`,
//! `scheduler`) Paired With Parametric `JjSandbox<P>` and `portia-exo-guest`.

#![forbid(unsafe_code)]
#![deny(clippy::wildcard_enum_match_arm)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod automaton;
pub mod dom;
pub mod error;
pub mod sandbox;
pub mod scheduler;
pub mod schema;
pub mod types;

pub use automaton::exo_isa_wire::{render_byte0_legend_for_profile, ExoWireProfile};
pub use schema::wire_codec::{LegacyJsonToolset, NativeCodingToolset, ReviewerReadOnlyToolset};

pub use automaton::{
    advance, build_exo_isa_branches, classify_context_pressure, detect_neglected_clause_indices,
    encode_channel_payload, format_fold_kv_hud, legal_channels, outcome_to_transition_event,
    parse_channel_payload, ContextPressure, ExoActorRole, ExoBranchOptions, ExoEpisodeState,
    ExoEpistemicState, ExoTransitionEvent, FoldHudTelemetry, GuidedTurnValidationError,
    LegalExoChannelSet, SessionAccessMode, TmlNotebookConfig, VerifiedExoTurnActuation,
    VerifiedGuidedExoTurn, VerifiedSeededThink, WorktreePosture, DEFAULT_MAX_PLAN_GEAR_TOKENS,
    DEFAULT_MAX_TOOL_PAYLOAD_TOKENS,
};
pub use dom::{
    compute_collar4_splice_plan, compute_resolved_snapshot_replay_plan,
    compute_resolved_spans_prefix_sha256, compute_resolved_token_tape_prefix_sha256,
    compute_snapshot_replay_plan, compute_spans_prefix_sha256, compute_token_tape_prefix_sha256,
    evaluate_fold_program, flatten_token_tape, parse_fold_program, pen_spans_to_replay_spans,
    validate_tree_turn_span_consistency, BracketKey, Collar4SplicePlan, ContextNode, ContextTree,
    DomEditOutcome, FlattenedTokenTape, FoldExpr, FoldProgram, FoldStmt, MarkdownDoc,
    MarkdownSection, RetainedContextSpec, SnapshotReplayPlan, ThinkingLensOp, TurnRecordNode,
    TurnSelector, MAX_FOLD_AST_NODES,
};
pub use error::{ActorIdError, HarnessInternalError, ModelVisibleToolError, RelPathError, SandboxError};
pub use portia_core::exo::{
    CaptureSpecItem, CaptureSpecManifest, Collar4SpliceWireSpec, ExoAnchorKind,
    ExoAssistantTurnSpec, ExoChannel, ExoForkKind, ExoGuidedPayloadInput,
    ExoGuidedReplayWireSpec, ExoGuidedTurnMode, ExoIsaBranchSpec, ExoPlanGearShiftSpec,
    ExoRoleEnvelope, ExoSamplingParams, ExoSeededThinkWireSpec, ExoSpliceReceipt,
    ExoSpliceRegime, ExoTurnActuationWire, ExoTurnOrigin, ExportedWorkspacePatch,
    FlightBreakpointPolicy, FramedWireTokens, HabitatKlResult, HippocraticPreflightReport,
    InklingPlainBpeTokens, KvSlotId, NamedTokenSpan, ParquetSafetensorsBundlePaths,
    PatchEvalArmSpec, PatchEvalArmWeights, PatchEvalPromptItem, PatchEvalSpecManifest,
    PatchEvalTargetSpec, PatchExportOrigin, RunResourceProfile, ThinkStem, TokenFramingError,
    Visit41DeflationWireSpec, DEFAULT_EXO_KERNEL_CARD, DEFAULT_EXO_MAX_TURN_TOKENS,
    DEFAULT_MAX_RUT_LAG, EXO_TOOL_DECLARE_XML, INKLING_COLLAR_TOKENS,
    INKLING_NATURAL_VOCAB_LIMIT, INKLING_SWA_WINDOW_TOKENS, INKLING_UNPADDED_VOCAB_SIZE,
    INKLING_VOCAB_SIZE,
};
pub use portia_core::{ExoHyloPhase, ExoRoleStance, GitCommitSha, JjOpId};
pub use sandbox::{
    archive_vcs_replay_tar_gz, compute_repo_hash16, copy_dir_recursive_preserving_symlinks,
    exo_control_root_for_repo, export_clean_workspace_patch, list_local_jj_op_log_ids,
    preinit_reset_workspace, restore_local_jj_op_and_checkout, restore_vcs_replay_tar_gz,
    sanitize_unified_git_patch, ContainerGuestClient, DisposableSandboxDir, ExecOutput,
    ExoToolExecResult, FlightWorkspaceSource, GuestEnvelope, GuestExecPort, GuestOp, GuestOpReply,
    GuestReplyEnvelope, InProcessGuestPort, JjSandbox, ObservationBudgeter,
    PersistedActorWorkspaceEntry, PersistedSandboxState, PythonReplOutput, SealedCheckpoint,
    TrackedTreeDigest, EXIT_CODE_MISSING_JJ_DIR, EXO_SANDBOX_SENTINEL_FILENAME,
    GUEST_PROTOCOL_VERSION, MAX_GUEST_FRAME_BYTES, MAX_OBSERVATION_BYTES,
    MAX_READ_TOTAL_PAYLOAD_BYTES, MAX_SINGLE_READ_LINE_BYTES, TRACKED_GIT_EXCLUDE_PATTERNS,
};
pub use scheduler::{
    build_cross_role_reprefill_spans, build_deflation_wire_spec_safetensors,
    build_subagent_charter, extract_clause_token_spans, max_next_turn_id_in_tree,
    persist_deflation_basis_safetensors, replay_episode_tape_on_cpu,
    resolve_tokenizer_json_for_model, resolve_tokenizer_json_in_cache_root,
    top5_opcode_logits_from_map, validate_disjoint_fork_leases,
    validate_disjoint_grouped_sibling_leases, ActorNodeId, ActorNodeState, ActorRunStatus,
    ActorScheduler, ActorSchedulerConfig, ActorTurnOutcome, AbortedActorTurn, ActorTurnStreamRecord,
    AttenuatedChildLease, BuiltSubagentCharter, BytePlusOneBpeEncoder, CheckpointPauseReason,
    ChildCloneBootOutcome, ClonedKvLineage, DoorwayCharter, ExoTurnAnchorTelemetry,
    HfPlainBpeEncoder, PenSpanWindow, PersistedActorNodeState, PersistedSchedulerState,
    PlainBpeEncoder, SchedulerError, SchedulerRunReceipt, SupervisorMailboxMsg,
    DEFAULT_HARD_FOLD_CONTEXT_TOKENS, DEFAULT_SOFT_FOLD_CONTEXT_TOKENS,
    EXO_DOORWAY_CHARTER_MAX_TOKENS,
};
#[cfg(any(test, feature = "proptest-support"))]
pub use schema::proptest_support;
pub use schema::{
    all_exo_tool_schemas, compile_tool_unordered_lark, exo_tool_schema, is_trivial_verify_cmd,
    render_exo_tool_declare_json, ExoToolSpec, JsonSchemaFrame, ObjectProperty, SchemaNode,
    ToolSchemaDef, UnorderedJsonObjectLark, EXO_TOOL_DECLARE_JSON,
};
pub use types::{
    normalize_exo_wire_body, ActorId, BashRequest, CheckpointId, CommitRequest, EditRequest,
    EscalateRequest, ExoToolCall, ExoToolOutcome, FileSpanExcerpt, FoldRequest, ForkBootMode,
    ForkRequest, LineSpanSpec, MsgParentRequest, MsgSubagentRequest, NonEmptyVec, OwnedPathSet,
    PythonRequest, ReadContinuation, ReadRequest, RespondRequest, RewindRequest, RgRequest,
    SingleFileEdit, SubtaskSpec, TurnId, WorkspaceLease, WorkspaceRelPath,
};
