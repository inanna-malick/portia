//! `portia-runtime` — Single Resumable `EpisodeMachine` Coroutine, Domain-Environment Coalgebra,
//! Exact 4-Span Replay, Calibration Capture Harvester, and Dumb-Tensor JSON-Stdio Worker Client.
//!
//! Organized into a prompt-blind [`env`] coalgebra plus four cohesive rooms (`|Type| == |ValidStates|`):
//! - [`calibration`]: Teacher-forced & on-policy capture harvester, boundary tags, and ChatML role invariants.
//! - [`episode`]: Resumable [`EpisodeMachine`] coroutine, `Sample -> Plan -> Consume` relay driver, and cycle accounting.
//! - [`stdio_client`]: Live OS-pipe [`StdioQwenWorkerClient`], `kv_slot`-multiplexed [`stdio_client::SharedStdioWorkerHandle`], worker protocol, and launcher.
//! - [`wire`]: Pretrain-LOTL envelopes, ChatML boundary sanitization, annotated wire spans, and exact 4-span replay.

pub mod calibration;
pub mod env;
pub mod episode;
pub mod stdio_client;
pub mod wire;

pub use calibration::{
    canonical_mode_header_tokens_with_pieces, classify_payload_capture_boundaries,
    drive_calibration_turn_with_prefix_cache, drive_teacher_forced_or_on_policy_capture_turn,
    plan_ended_complete_sentence, validate_alternating_chatml_roles, validate_calibration_history,
    CalibrationHistoryEntry, CalibrationPlanMode, CalibrationPrefixSlotCache,
    CalibrationTurnCapture, CaptureBoundary, CapturedPayloadBoundaryRow, CapturedPlanStepRow,
    ForcedPayloadSpec, RouterBackgroundStep, MAX_CALIBRATION_PREFIX_SLOTS,
};
pub use env::{
    sealed_mode_empty_payload_spec, AskChitchatPolicy, AskWidgetKind, CachedTurnGrammar,
    EpistemicDomainEnv, EpisodeObservation, TurnStepDisposition,
};
pub use episode::{
    attach_session_error, drive_episode_with_worker, drive_single_relay_turn,
    emit_session_outcome_stderr, summarize_session_outcome, EpisodeConfig, EpisodeMachine,
    EpisodeRunOutput, EpisodeStreamEvent, EpisodeYield, RunCompletionState, SessionEvent,
    SessionOutcomeStatus, SessionResetPolicy, SessionRunError, SessionSummaryReceipt,
    TurnCycleDetector, DEFAULT_MAX_TOKENS_PER_TURN,
};
pub use stdio_client::{
    is_unpatched_base_cartridge_sentinel, resolve_default_cartridge_label,
    resolve_default_cartridge_label_for_model, resolve_default_worker_argv,
    resolve_default_worker_command, resolve_explicit_cartridge_against_roots,
    spawn_configured_worker, validate_explicit_cartridge_path, CaptureRequest, CaptureValues,
    CapturedLayerState, CartridgeSelection, ConsumeTokenOutcome, MountedCartridgeState,
    PrefillOutcome, RuntimeProvenance, SampledTokenOutcome, StdioQwenWorkerClient,
    WorkerFatalError, WorkerRequest, WorkerResponse, WorkerTransport,
    DEFAULT_WORKER_RPC_TIMEOUT_SECS, MAX_WORKER_LINE_BYTES,
};
pub use wire::{
    allocate_unique_json_column_keys, build_lotl_followup_prompt, build_lotl_initial_prompt,
    emit_replay_spans_for_completed_turn, emit_replay_spans_for_episode, emit_replay_spans_for_turn,
    escape_json_angle_brackets_for_wire, fast_forward_turn_in_env,
    format_lotl_user_prompt_envelope, partition_user_prompt_prefill_spans,
    replay_wire_spans_into_worker, sanitize_user_prompt_for_chatml, truncate_wire_cell_value,
    EpisodeSpanKind, EpisodeWireSpan, ObservationWireChunk, PlannedPrefillSpan,
    MAX_WIRE_CELL_CHARS, MAX_WIRE_OBSERVATION_ROWS, MAX_WIRE_PROBE_ROWS,
};
