//! Joint native-width MLP slot dormancy ranking & ablation feasibility certificate
//! (`solvers::swiglu::slot_ablation`).

use crate::error::V2CompilerError;
use crate::discovery::DownstreamSwigluBlock;
use crate::numerics::StateMatrix;
use serde::{Deserialize, Serialize};

/// Certificate recording joint ablation collateral of a candidate native MLP slot set across
/// calibration and `pos = 0` guard states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeSlotAblationCertificate {
    pub layer_idx: usize,
    pub candidate_slot_indices: Vec<usize>,
    pub per_slot_max_write_l2: Vec<f64>,
    pub joint_ablation_max_delta_l2: f64,
    pub joint_ablation_rms_ratio: f64,
    pub max_allowed_delta_l2: f64,
    pub feasible_for_native_replace: bool,
}

/// Rank all `intermediate_size` native slots in `block` by empirical contribution `||c_j SiLU(g_j·x)(u_j·x)||_2`
/// across `calibration_states` (including `pos = 0`) and evaluate the **joint** ablation delta of the
/// quietest `num_slots` candidates.
pub fn certify_native_slot_ablation(
    _block: &DownstreamSwigluBlock,
    _calibration_states: &StateMatrix,
    _num_slots: usize,
    _max_allowed_delta_l2: f64,
) -> Result<NativeSlotAblationCertificate, V2CompilerError> {
    todo!("Brick 2B2: empirical per-position native slot ranking & joint ablation gate")
}
