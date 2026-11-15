//! `portia-runtime` — Single Resumable `EpisodeMachine` Coroutine, Domain-Environment Coalgebra,
//! Exact 4-Span Replay, Calibration Capture Harvester, and Dumb-Tensor JSON-Stdio Worker Client.
//!
//! Replaces all four duplicate turn/episode drivers (`portia-cli` `session_loop`, `mcp_cmd::coroutine`,
//! `oracle_capture_harvester` + `oracle_capture_repl`, and `beam_tree` 4-span replay) under strict
//! `<= 350` LOC per file and `|Type| == |ValidStates|`.

pub mod calibration;
mod calibration_forced;
mod calibration_plan;
pub mod calibration_types;
pub mod cycle;
pub mod env;
pub mod episode_machine;
mod episode_steps;
pub mod episode_types;
pub mod mount_state;
pub mod protocol;
pub mod relay_driver;
pub mod replay;
pub mod spans;
pub mod stdio_client;
mod stdio_client_ext;
mod stdio_pipes;
pub mod wire_chunks;
pub mod worker_launch;

pub use calibration::{
    canonical_mode_header_tokens_with_pieces, classify_payload_capture_boundaries,
    drive_teacher_forced_or_on_policy_capture_turn, plan_ended_complete_sentence,
    validate_alternating_chatml_roles, CalibrationPlanMode, CalibrationTurnCapture,
    CaptureBoundary, CapturedPayloadBoundaryRow, CapturedPlanStepRow, ForcedPayloadSpec,
    RouterBackgroundStep,
};
pub use cycle::{
    attach_session_error, emit_session_outcome_stderr, summarize_session_outcome,
    RunCompletionState, SessionEvent, SessionOutcomeStatus, SessionRunError,
    SessionSummaryReceipt, TurnCycleDetector,
};
pub use env::{
    sealed_mode_empty_payload_spec, AskChitchatPolicy, AskWidgetKind, CachedTurnGrammar,
    EpistemicDomainEnv, EpisodeObservation, TurnStepDisposition,
};
pub use episode_machine::{
    drive_episode_with_worker, drive_single_relay_turn, EpisodeConfig, EpisodeMachine,
    EpisodeRunOutput, EpisodeStreamEvent, EpisodeYield, SessionResetPolicy,
};
pub use episode_types::DEFAULT_MAX_TOKENS_PER_TURN;
pub use protocol::{
    is_unpatched_base_cartridge_sentinel, validate_explicit_cartridge_path, CaptureRequest,
    CaptureValues, CapturedLayerState, CartridgeSelection, ConsumeTokenOutcome,
    MountedCartridgeState, PrefillOutcome, RuntimeProvenance, SampledTokenOutcome, WorkerRequest,
    WorkerResponse, WorkerTransport,
};
pub use replay::{
    emit_replay_spans_for_completed_turn, emit_replay_spans_for_episode, emit_replay_spans_for_turn,
    fast_forward_turn_in_env, replay_wire_spans_into_worker, AnnotatedSpan, EpisodeSpanKind,
    EpisodeWireSpan,
};
pub use stdio_client::{
    StdioQwenWorkerClient, DEFAULT_WORKER_RPC_TIMEOUT_SECS, MAX_WORKER_LINE_BYTES,
};
pub use wire_chunks::{
    allocate_unique_json_column_keys, build_lotl_followup_prompt, build_lotl_initial_prompt,
    format_lotl_user_prompt_envelope, partition_calibration_prefix_wire,
    partition_user_prompt_prefill_spans, truncate_wire_cell_value, CalibrationPrefillChunk,
    ObservationWireChunk, PlannedPrefillSpan, MAX_WIRE_CELL_CHARS, MAX_WIRE_OBSERVATION_ROWS,
    MAX_WIRE_PROBE_ROWS,
};
pub use worker_launch::{
    resolve_default_cartridge_label, resolve_default_cartridge_label_for_model,
    resolve_default_worker_argv, resolve_default_worker_command,
    resolve_explicit_cartridge_against_roots, spawn_configured_worker,
};
