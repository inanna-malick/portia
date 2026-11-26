//! Universal Conic Carrier SOCP (`max_{||u||_2 <= 1, Q_prot^T u = 0} rho s.t. x_i^T u >= rho`)
//! and exact-zero `bf16` reverse-bias (`z_neg <= -100.0`, below `t = 97.46` subnormal floor)
//! certificates (`solvers::conic::carrier`).

use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::StateMatrix;
use half::bf16;
use serde::{Deserialize, Serialize};

/// Exact IEEE-754 `bf16` round-to-nearest subnormal underflow bound for `SiLU(-t)` (`t >= 97.46`).
pub const DEFAULT_EXACT_BF16_ZERO_GATE_CEILING: f64 = -100.0;

/// Off-state silence configuration for `SwiGLU` gate compilation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExactBf16ZeroConfig {
    /// Maximum allowed `w_gate · x` on `X_0 ∪ X_neg ∪ X_bg` (`<= -100.0` underflows `bf16` `SiLU` to `-0.0`).
    pub z_neg_max: f64,
    /// Require every quantized `bf16` SwiGLU output cell on off-states to equal exact `0.0`.
    pub require_exact_bf16_zero: bool,
}

impl Default for ExactBf16ZeroConfig {
    fn default() -> Self {
        Self {
            z_neg_max: DEFAULT_EXACT_BF16_ZERO_GATE_CEILING,
            require_exact_bf16_zero: true,
        }
    }
}

/// Certified unit direction `u` strictly positive across all fit & guard states (including `pos = 0`)
/// while orthogonal to `Q_prot` (`0` calibration-mean fallback!).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrictCarrierCertificate {
    pub unit_carrier: Vec<f64>,
    pub unit_carrier_bf16: Vec<u16>,
    pub rho_fit_f64: f64,
    pub min_fit_margin_bf16: f64,
    pub min_guard_margin_bf16: Option<f64>,
    pub worst_pos0_margin_bf16: f64,
    pub protected_subspace_leak_l2: f64,
}

/// Solve `max_{||u||_2 <= 1, Q_prot^T u = 0} rho` subject to `x_i · u >= rho` for all rows in
/// `pos0_states` and `fit_states`. Fails closed with [`V2CompilerError::CarrierInfeasible`] when
/// `rho <= 0` or `min_fit_margin_bf16 <= 0` (witnessing `0 ∈ conv(P_{Q^\perp} X)`).
pub fn solve_universal_conic_carrier(
    _context: &str,
    _pos0_states: &StateMatrix,
    _fit_states: &StateMatrix,
    _guard_states: Option<&StateMatrix>,
    _q_protected: Option<&OrthonormalSubspace>,
) -> Result<StrictCarrierCertificate, V2CompilerError> {
    todo!("Brick 2B2: Clarabel SOCP universal conic carrier with pos=0 & hull-infeasibility witness")
}

/// Evaluate a quantized `bf16` `SwiGLU` column `(w_gate, w_up, w_down)` across `states` in exact
/// `bf16` operand precision, returning `(max_output_l2_bf16, exact_zero_row_fraction, max_gate_bf16)`.
pub fn eval_deployed_bf16_swiglu_column(
    _states: &StateMatrix,
    _w_gate_bf16: &[bf16],
    _w_up_bf16: &[bf16],
    _w_down_bf16: &[bf16],
) -> Result<(f64, f64, f64), V2CompilerError> {
    todo!("Brick 2B2: exact bf16 SwiGLU column evaluation & -0.0 underflow check")
}
