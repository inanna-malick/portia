//! Stratified label-permuted twin recompile control (`Advisor Gap Review` §3, `concolic::label_permuted`).
//!
//! Reverses target-action supervision on exactly 50% of twin families within each `(renderer, genre)`
//! stratum under a fixed seed and verifies comparable edit norm & fit-set firing magnitude so an
//! inert/infeasible permuted fit is flagged `Inconclusive` rather than silently passed.

use crate::error::V2CompilerError;
use crate::numerics::StateMatrix;
use serde::{Deserialize, Serialize};

/// One twin family inside a declared `(renderer, genre)` stratum for label-permuted control fitting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TwinFamilyFitGroup {
    pub family_id: String,
    pub stratum_key: String,
    pub target_arm_states: StateMatrix,
    pub lookalike_arm_states: StateMatrix,
}

/// Validity verdict for a label-permuted control compile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LabelPermutedValidity {
    ActiveValidControl,
    InconclusiveInert,
    InconclusiveInfeasible,
}

/// Receipt emitted by [`compile_label_permuted_twin_control`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabelPermutedControlReceipt {
    pub seed: u64,
    pub total_families: usize,
    pub reversed_family_ids: Vec<String>,
    pub validity: LabelPermutedValidity,
    pub edit_norm_ratio_perm_over_real: f64,
    pub real_fit_pos_firing_l2_mean: f64,
    pub permuted_fit_pos_firing_l2_mean: f64,
    pub fit_firing_ratio_perm_over_real: f64,
}

/// Deterministically reverse target vs. lookalike supervision on half of `groups` within each
/// `stratum_key` using `seed`, assemble the permuted `(pos_states, neg_states)` fit matrices,
/// and evaluate control validity against `(real_edit_norm, perm_edit_norm, real_firing, perm_firing)`.
pub fn build_stratified_label_permuted_fit_split(
    _groups: &[TwinFamilyFitGroup],
    _hidden_dim: usize,
    _seed: u64,
) -> Result<(StateMatrix, StateMatrix, Vec<String>), V2CompilerError> {
    todo!("Brick 2B3: deterministic 50%-per-stratum twin action reversal")
}

/// Certify whether a compiled label-permuted artifact has material edit norm (`[0.50, 2.00]`)
/// and fit-set positive firing (`>= 0.50` of real) to serve as an `ActiveValidControl`.
pub fn certify_label_permuted_control_receipt(
    _seed: u64,
    _total_families: usize,
    _reversed_family_ids: Vec<String>,
    _real_edit_norm: f64,
    _perm_edit_norm: Option<f64>,
    _real_fit_pos_firing_l2_mean: f64,
    _permuted_fit_pos_firing_l2_mean: f64,
) -> LabelPermutedControlReceipt {
    todo!("Brick 2B3: ActiveValidControl vs InconclusiveInert / InconclusiveInfeasible gate")
}
