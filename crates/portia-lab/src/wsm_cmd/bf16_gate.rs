//! Physical `bf16` silent-prefix & `Delta x_0 + W_1(x_1 - x_0)` layer-restoration gate (`Brick 2B5`).

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16PhysicalGateArmReceipt {
    pub arm_name: String,
    pub max_abs_logit_diff_vs_control: f64,
    pub argmax_match_fraction: f64,
    pub pos0_exact_zero_fraction: f64,
    pub max_protected_proj_frob: f64,
    pub restored_input_direct_delta_l2: f64,
    pub upstream_drift_mediated_l2: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16PhysicalGateReport {
    pub prefixes_checked: usize,
    pub zero_widen_vs_stock: Bf16PhysicalGateArmReceipt,
    pub active_vs_zero_widen: Bf16PhysicalGateArmReceipt,
    pub sham_vs_zero_widen: Option<Bf16PhysicalGateArmReceipt>,
    pub gate_holds: bool,
}

pub fn run_bf16_physical_gate(
    _stock_dir: &Path,
    _zero_widen_dir: &Path,
    _active_dir: &Path,
    _sham_dir: Option<&Path>,
) -> Result<Bf16PhysicalGateReport> {
    todo!("Brick 2B5: physical bf16 silent-prefix & restored-input gate")
}
