//! `portia-runtime` — Resumable `EpisodeMachine<Obs, P>` Coroutine, Indexed Continuation
//! Coalgebra (`EpisodeStep`), Domain-Environment Coalgebra, Exact 4-Span / Snapshot Replay,
//! Calibration Capture Harvester, and Dumb-Tensor JSON-Stdio Worker Client.

pub mod calibration;
pub mod env;
pub mod episode;
pub mod error;
pub mod stdio_client;
pub mod wire;

pub use calibration::{
    CalibrationTurnTokens, classify_payload_capture_boundaries,
    drive_calibration_turn_with_prefix_cache, drive_teacher_forced_or_on_policy_capture_turn,
    plan_ended_complete_sentence, validate_alternating_chatml_roles, validate_calibration_history,
    CalibrationHistoryEntry, CalibrationPlanMode, CalibrationPrefixSlotCache,
    CalibrationThinkingTrace, CalibrationModeChoice, CalibrationThoughtEmission, RejectedThinkingObservation, CalibrationTurnCapture, CaptureBoundary, CapturedPayloadBoundaryRow, CapturedPlanStepRow,
    ForcedPayloadSpec, RouterBackgroundStep, MAX_CALIBRATION_PREFIX_SLOTS,
};
pub use env::{
    sealed_mode_empty_payload_spec, AskChitchatPolicy, AskWidgetKind, CachedTurnGrammar,
    EpistemicDomainEnv, EpisodeObservation, TurnStepDisposition,
};
pub use episode::{
    attach_session_error, drive_episode_async, drive_episode_replay, drive_episode_sync,
    drive_episode_with_worker, drive_single_relay_turn, drive_single_relay_turn_with_forced_mode,
    emit_session_outcome_stderr, replay_episode_from_tape, summarize_session_outcome,
    ThinkingBudgetPolicy, ThinkingSampling, TurnDecodePolicy, CycleModePolicy, EpisodeConfig, EpisodeEnvCoalgebra, EpisodeExecCont, EpisodeLedger,
    EpisodeMachine, EpisodeReplayTape, EpisodeRunOutput, EpisodeSpliceCont, EpisodeStep,
    EpisodeStreamEvent, EpisodeYield, ExecActionDemand, ExecActionReply, ForcedModeAtTurn, RecordedEffectReply, RecordedThinkingPrefix,
    ReplayFromSnapshotDemand, ReplayFromSnapshotReply, RunCompletionState, SessionEvent,
    SessionOutcomeStatus, SessionResetPolicy, WarmKvSessionState, SessionRunError, SessionSummaryReceipt,
    SpliceKvSlotDemand, SpliceKvSlotReply, TurnCycleDetector, DEFAULT_MAX_TOKENS_PER_TURN,
};
pub use portia_core::{
    CartridgeRequestSpec, CoalgebraDomainEnv, PostExecYieldPolicy, WorkerEndpointSpec,
};
pub use error::{
    BoxedEnvError, CalibrationError, ReplayError, Result, RuntimeError, WireFormatError,
    WorkerFatalError, WorkerLaunchError,
};
pub use stdio_client::{
    build_http_worker_reqwest_client, connect_configured_http_worker, connect_qwen_worker_endpoint, connect_worker_from_specs,
    derive_worker_origin_url, hash_local_file_sha256, is_http_worker_url, is_inkling_worker_model,
    is_remote_http_worker_url, is_remote_worker_target,
    normalize_worker_rpc_endpoints,
    find_worker_cartridge_path, resolve_and_inspect_worker_cartridge, resolve_cartridge_request_spec_with_env,
    resolve_default_cartridge_label, resolve_default_cartridge_label_for_model,
    resolve_default_worker_argv, resolve_default_worker_command,
    resolve_effective_cartridge_request_spec, resolve_explicit_cartridge_against_roots,
    spawn_configured_worker, spawn_configured_worker_with_resolved,
    validate_cartridge_request, with_frontier_active, CaptureRequest, CaptureValues,
    CapturedLayerState, ClonedKvSlotOutcome, ConfiguredWorkerClient, ConsumeTokenOutcome,
    FrontierBatchWidths, FrontierSlotReply, FrontierSlotRequest, FrontierStdioWorker, PhysicalQwenWorker, WeakPhysicalQwenWorker,
    GeneratedDeflatedSiblingsOutcome, GeneratedQwenDeflatedSiblingsOutcome,
    GeneratedRawTokensBatchOutcome, GeneratedRawTokensOutcome, GeneratedSpanOutcome,
    HttpBlobClient, HttpInklingWorkerClient,
    InactiveSlotsPagedOutcome, InspectedBf16ForwardOutcome, MountedCartridgeState, PrefillOutcome,
    ReplayedSnapshotOutcome, ResolvedWorkerCartridge, RuntimeProvenance, SampledTokenOutcome,
    SharedStdioWorkerHandle, SplicedKvSlotOutcome, StdioQwenWorkerClient,
    VerifiedCausalForkSwapOutcome, Visit48SidecarOutcome,
    WorkerErrorKind, WorkerRequest, WorkerResponse, WorkerTransport, DEFAULT_INKLING_CONTROL_RPC_TIMEOUT_SECS,
    DEFAULT_INKLING_SPAN_RPC_TIMEOUT_SECS, DEFAULT_WORKER_RPC_TIMEOUT_SECS, MAX_WORKER_LINE_BYTES,
};
#[doc(hidden)]
pub use stdio_client::FrontierActiveToken;
pub use wire::{
    allocate_unique_json_column_keys, build_initial_prompt,
    emit_active_replay_spans_for_turn, emit_settled_replay_spans_for_turn, emit_replay_spans_for_completed_turn,
    fold_settled_turn_from_recorded_spans, ACTIVE_ASSISTANT_TURN_SPAN_COUNT, SETTLED_ASSISTANT_TURN_SPAN_COUNT,
    emit_replay_spans_for_episode, emit_replay_spans_for_episode_with_policy,
    escape_json_angle_brackets_for_wire, fast_forward_turn_in_env,
    format_user_prompt_envelope,
    partition_task_prompt_prefill_spans, partition_user_prompt_prefill_spans,
    replay_wire_spans_into_worker, sanitize_user_prompt_for_chatml, truncate_wire_cell_value,
    EpisodeSpanKind, EpisodeWireSpan, ObservationWireChunk, PlannedPrefillSpan,
    MAX_WIRE_CELL_CHARS, MAX_WIRE_OBSERVATION_ROWS, MAX_WIRE_PROBE_ROWS,
};
