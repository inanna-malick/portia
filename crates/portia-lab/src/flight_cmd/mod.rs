//! `portia-lab flight` Interactive Surgical Microscope & Multi-Arm `PatchEvalSpec` A/B Runner (`SingleTree`).

pub mod actions;
pub mod breakpoints;
pub mod patch_eval_ab;
pub mod session;

pub use actions::{
    deflate_flight_at_turn_or_bisect, ensure_materialized_d1_bundle_for_flight,
    fork_flight_branch_at_turn, parse_turn_selector_u32, render_flight_ekg,
    render_flight_status_card, render_flight_turn_zoom_card, stop_flight_session,
    xray_flight_at_turn, FlightDeflateReceipt, FlightXrayReceipt, MAX_FLIGHT_CARD_TOKENS,
};
pub use breakpoints::{
    apply_break_on_spec, evaluate_turn_breakpoint, min_finite_clause_mass, FlightPauseReason,
};
pub use patch_eval_ab::{
    run_gym_patch_eval_spec, GymPatchEvalArmSpec, GymPatchEvalArmSummary,
    GymPatchEvalComparisonReport, GymPatchEvalSpec, GYM_PATCH_EVAL_SCHEMA_VERSION,
};
pub use session::{
    parse_hardware_profile_preset, step_scheduler_with_flight_policy,
    synthesize_top5_opcode_logits, FlightBranchRecord, FlightSession, FlightSessionState,
    FlightStatusKind, FlightTargetSpec, FlightTurnCheckpoint, SteppedFlightSlice,
    FLIGHT_SESSION_SCHEMA_VERSION,
};
