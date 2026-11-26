//! Weighted counterfactual sibling-midpoint covariance `G_pair` and strict `PreDivergenceCursor`
//! extraction without post-divergence fallback (`discovery::sibling_cov`).

use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::StateMatrix;
use serde::{Deserialize, Serialize};

/// Partition membership for a harvested sibling pair (`DevGuard` pairs are forbidden from `G_pair` fitting!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SiblingObservationSplit {
    CalibrationFit,
    DevGuard,
}

/// Paired passing vs. failing sibling trajectory summary anchored at exact `k_div`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiblingPairObservation {
    pub pair_id: String,
    pub split: SiblingObservationSplit,
    pub world_weight: f64,
    pub k_div: Option<usize>,
    /// Mandatory pre-decision cursor row (`prompt[-1]` when `k_div == Some(0)`, or consumed `k_div - 1`).
    pub pre_divergence_pos_row: Option<Vec<f64>>,
    pub pre_divergence_neg_row: Option<Vec<f64>>,
    /// Mean post-divergence span rows (`[k_div..)`), present only when both suffixes are non-empty.
    pub post_divergence_pos_mean: Option<Vec<f64>>,
    pub post_divergence_neg_mean: Option<Vec<f64>>,
}

/// Receipt for weighted centered sibling-midpoint covariance `G_pair = Σ w_i (m_i - m̄)(m_i - m̄)^T / Σ w_i`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiblingMidpointCovarianceReceipt {
    pub num_fit_pairs_used: usize,
    pub hidden_dim: usize,
    pub total_weight: f64,
    pub trace_g_pair: f64,
    pub nuisance_basis: OrthonormalSubspace,
}

/// Fit `G_pair = Σ w_i (m_i - m̄)(m_i - m̄)^T / Σ w_i` over `CalibrationFit` sibling midpoints
/// `m_i = 0.5 * (post^+ + post^-)`, rejecting `DevGuard` rows and projecting orthogonal to `q_intent`.
pub fn fit_weighted_sibling_midpoint_covariance(
    _pairs: &[SiblingPairObservation],
    _hidden_dim: usize,
    _q_intent: Option<&OrthonormalSubspace>,
    _max_nuisance_rank: usize,
) -> Result<(StateMatrix, SiblingMidpointCovarianceReceipt), V2CompilerError> {
    todo!("Brick 2B3: weighted centered G_pair covariance & nuisance basis")
}

/// Extract strict `(pos_pre_cursors, neg_pre_cursors)` for pre-decision routing detectors,
/// failing closed with [`V2CompilerError::MissingPreDivergenceCursor`] instead of falling back
/// to post-divergence tokens!
pub fn extract_strict_pre_divergence_cursors(
    _pairs: &[SiblingPairObservation],
    _hidden_dim: usize,
) -> Result<(StateMatrix, StateMatrix), V2CompilerError> {
    todo!("Brick 2B3: strict PreDivergenceCursor extraction with zero post-divergence fallback")
}
