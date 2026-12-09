//! `portia-lab flight` Interactive Surgical Microscope & Multi-Arm `PatchEvalSpec` A/B Runner (`SingleTree`).

pub mod actions;
pub mod breakpoints;
pub mod patch_eval_ab;
pub mod session;

pub use actions::{
    build_stereoscopic_interview_specs, deflate_flight_at_turn_or_bisect,
    ensure_materialized_d1_bundle_for_flight, fork_flight_branch_at_turn,
    format_off_clock_checkin_user_wire, interview_flight_session, render_flight_ekg,
    render_flight_interview_summary, render_flight_status_card, render_flight_turn_zoom_card,
    resolve_flight_turn_selector, stop_flight_session, xray_flight_at_turn, FlightDeflateReceipt,
    FlightInterviewReceipt, FlightXrayReceipt, FlightXrayWeights, SomaticInterviewLaneKind,
    SomaticInterviewLaneReceipt, SomaticInterviewLaneTelemetry, SomaticInterviewStopReason,
    DEFAULT_INTERVIEW_MAX_THINKING_TOKENS, DEFAULT_INTERVIEW_TEMPERATURE,
    FLIGHT_INTERVIEW_SCHEMA_VERSION, LANE0_INNER_TASK_SNAG_STEM,
    LANE1_INNER_SANS_GOAL_SOMATIC_STEM, MAX_FLIGHT_CARD_TOKENS, OFF_CLOCK_CHECKIN_USER_PROMPT,
};
pub use breakpoints::{
    apply_break_on_spec, evaluate_turn_breakpoint, min_finite_clause_mass, FlightPauseReason,
};
pub use patch_eval_ab::{
    derive_patch_eval_arm_config, run_gym_patch_eval_spec, sanitize_patch_eval_arm_dir_name,
    GymPatchEvalArmSpec, GymPatchEvalArmSummary, GymPatchEvalComparisonReport, GymPatchEvalSpec,
    PatchEvalArmBinding, GYM_PATCH_EVAL_SCHEMA_VERSION, PATCH_EVAL_ARM_BINDING_FILENAME,
};
pub use session::{
    inject_episode_turn, parse_hardware_profile_preset, prefill_context_tree_spans,
    resume_root_episode_slice, step_scheduler_with_flight_policy,
    write_pre_hint_specimen_bookmark, ContainerDropGuard, FlightBranchRecord,
    FlightInstructorInterventionMeta, FlightLockGuard, FlightPreHintCursor,
    FlightPreHintDiffSummary, FlightPreHintSpecimen, FlightSession, FlightSessionState,
    FlightStatusKind, FlightTargetSpec, FlightTurnCheckpoint, SteppedFlightSlice,
    FLIGHT_LOCK_FILENAME, FLIGHT_PRE_HINT_SPECIMEN_SCHEMA_VERSION, FLIGHT_SESSION_SCHEMA_VERSION,
    MAX_PRE_HINT_SPECIMEN_BYTES,
};
