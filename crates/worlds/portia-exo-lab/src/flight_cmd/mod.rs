//! `portia-lab flight` Interactive Surgical Microscope & Multi-Arm `PatchEvalSpec` A/B Runner (`SingleTree`).

pub mod actions;
pub mod breakpoints;
pub mod patch_eval_ab;
pub mod session;

pub use actions::{
    deflate_flight_at_turn_or_bisect, ensure_materialized_d1_bundle_for_flight,
    fork_flight_branch_at_turn, render_flight_ekg, render_flight_status_card,
    render_flight_turn_zoom_card, resolve_flight_turn_selector, stop_flight_session,
    xray_flight_at_turn, FlightDeflateReceipt, FlightXrayWeights, FlightXrayReceipt, MAX_FLIGHT_CARD_TOKENS,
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
    resume_root_episode_slice, step_scheduler_with_flight_policy, ContainerDropGuard,
    FlightBranchRecord, FlightLockGuard, FlightSession, FlightSessionState, FlightStatusKind,
    FlightTargetSpec, FlightTurnCheckpoint, SteppedFlightSlice, FLIGHT_LOCK_FILENAME,
    FLIGHT_SESSION_SCHEMA_VERSION,
};
