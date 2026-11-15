//! Compositional Epistemic Regime & Trailhead Combinator eDSL (`RegimeExpr`),
//! Futamura-1 / Futamura-2 partial evaluation, and differential obligation types.
//!
//! Provides stack-safe [`crate::hylo::MappableFrame`] catamorphisms (`RegimeExprFrame<Child>` +
//! `collapse_frames`) over observable episode states (`PocketObsState`), priority-ordered rule
//! extraction (`GuardedModeRule`), activation row binding (`GuardedRuleStateBinding`), and
//! trajectory-preserving monotonic invariant specialization.

mod atoms;
mod combinators;
mod eval;
mod expr;
mod simplify;
mod simplify_rules;
mod specialize;

#[cfg(test)]
mod tests;

pub use atoms::{EpistemicAtom, OperatorDecision, PocketObsState, RowBoundaryState};
pub use combinators::{
    candidate_count_eq, candidate_count_gt, candidates_observed,
    canonical_compile_fixture_row_states, canonical_pocket_regime_dsl, confirm_required, emit_mode,
    has_schema_probe, is_locked_or_denied, operation_eq, operator_decision_is, post_write_verified,
    writes_applied_eq, writes_applied_gt, zero_row_toctou_race,
};
pub use eval::RegimeEvaluation;
pub use expr::{RegimeExpr, RegimeExprFrame};
pub use simplify_rules::{partition_states_by_guard, GuardedModeRule, GuardedRuleStateBinding};
