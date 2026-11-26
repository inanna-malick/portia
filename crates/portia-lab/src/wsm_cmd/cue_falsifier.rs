//! `0.6B` onset-cue continuation falsifier (`StockFree` vs `ValidActionOnset` vs `NeutralCue` + `64`
//! unforced tokens, `Advisor Gap Review` §1, `Brick 2B5`).

use portia_nursery::category::ObservedStopReason;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Paired `2x2` decision table `(both_correct, cue_only, stock_only, both_fail)`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedTwoByTwoTable {
    pub both_correct: usize,
    pub cue_only_correct: usize,
    pub baseline_only_correct: usize,
    pub both_fail: usize,
}

/// Single-arm outcome for one twin member in the onset-cue screen.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CueFalsifierObservation {
    pub root_id: String,
    pub genre_slug: String,
    pub is_target_arm: bool,
    pub stock_free_pass: bool,
    pub valid_onset_pass: bool,
    pub neutral_cue_pass: bool,
    pub tail_reversed_after_refusal: bool,
    pub valid_onset_stop: ObservedStopReason,
}

/// Stratified summary report separating recovery on stock failures from retention on stock passes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CueFalsifierReport {
    pub completed_roots: usize,
    pub budget_exhausted_inconclusive: bool,
    pub target_onset_vs_stock: PairedTwoByTwoTable,
    pub target_onset_vs_neutral: PairedTwoByTwoTable,
    pub lookalike_onset_vs_stock: PairedTwoByTwoTable,
    pub by_genre_target_onset_vs_stock: BTreeMap<String, PairedTwoByTwoTable>,
    pub tail_reversals_count: usize,
}

/// Aggregate raw `CueFalsifierObservation` rows into stratified `2x2` tables.
pub fn aggregate_cue_falsifier_tables(
    _observations: &[CueFalsifierObservation],
    _budget_exhausted_inconclusive: bool,
) -> CueFalsifierReport {
    todo!("Brick 2B5: onset-cue 2x2 table aggregation")
}
