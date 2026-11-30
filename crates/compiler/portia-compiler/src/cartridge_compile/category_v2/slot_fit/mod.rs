//! Per-obligation readout conditioning, `bf16` SwiGLU diode fitting, deployed `bf16` audits,
//! [`CompiledObligationRecord`], and [`NativeSlotDeltaNorm`] (`cartridge_compile::category_v2::slot_fit`).

use super::spec::{
    default_write_scale, CategoryCompileOptions, CategorySlotObligationSpec,
    HydratedTopLevelGeometry,
};
use crate::concolic::label_permuted::TwinFamilyFitGroup;
use crate::discovery::sibling_cov::{
    extract_strict_pre_divergence_cursors, fit_weighted_sibling_midpoint_covariance,
    strict_pre_decision_pairs, SiblingCapture, SiblingMidpointCovarianceReceipt,
    SiblingObservationSplit, SiblingPairObservation,
};
use crate::discovery::DownstreamSwigluBlock;
use crate::error::V2CompilerError;
use crate::ir::lowered_plan::SidecarRowMatrices;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use crate::phase_mmu::dc_slots::{
    compile_bf16_zero_slot_with_options, compile_strict_dc_slot, Bf16ZeroSlotOptions,
};
use crate::solvers::conic::carrier::{
    eval_bf16_silu, eval_deployed_bf16_swiglu_column, ExactBf16ZeroConfig,
};
use crate::solvers::V2SolverConfig;
use crate::wire::receipt::{ModeDecodeAudit, ResidualSource};
use crate::wire::{
    CompiledSlotBf16, WireBisimulationReceipt, DEFAULT_SWIGLU_LEAK_CEILING,
};
use anyhow::{bail, Result};
use half::bf16;

/// Base native MLP slot weights `W_orig[sj] = (w_gate[sj], w_up[sj], w_down_cols[sj])`
/// used to compute `||W_new - W_orig[sj]||_F` under `StaticPlacementMode::NativeSlotReplace`
/// (versus `||W_new||_F` against zero-initialized widened slots).
#[derive(Debug, Clone, Copy)]
pub(super) struct NativeSlotDeltaNorm<'a> {
    pub w_gate_orig: &'a [f64],
    pub w_up_orig: &'a [f64],
    pub w_down_col_orig: &'a [f64],
}

impl<'a> NativeSlotDeltaNorm<'a> {
    #[inline]
    pub fn from_block_slot(blk: &'a DownstreamSwigluBlock, slot_idx: usize) -> Self {
        Self {
            w_gate_orig: blk.w_gate.row(slot_idx),
            w_up_orig: blk.w_up.row(slot_idx),
            w_down_col_orig: blk.w_down_cols.row(slot_idx),
        }
    }

    pub fn validate_dim(&self, context: &'static str, d: usize) -> Result<(), V2CompilerError> {
        if self.w_gate_orig.len() != d
            || self.w_up_orig.len() != d
            || self.w_down_col_orig.len() != d
        {
            return Err(V2CompilerError::DimensionMismatch {
                context,
                expected: d,
                actual: self
                    .w_gate_orig
                    .len()
                    .min(self.w_up_orig.len())
                    .min(self.w_down_col_orig.len()),
            });
        }
        Ok(())
    }

    /// Active replacement deltas `(w_gate - w_gate_orig, w_up - w_up_orig, w_down - w_down_col_orig)`.
    pub fn delta_triplets(&self, slot: &CompiledSlotBf16) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let d_gate = slot
            .w_gate
            .iter()
            .zip(self.w_gate_orig)
            .map(|(w, &w0)| w.to_f64() - w0)
            .collect();
        let d_up = slot
            .w_up
            .iter()
            .zip(self.w_up_orig)
            .map(|(w, &w0)| w.to_f64() - w0)
            .collect();
        let d_down = slot
            .w_down
            .iter()
            .zip(self.w_down_col_orig)
            .map(|(w, &w0)| w.to_f64() - w0)
            .collect();
        (d_gate, d_up, d_down)
    }

    /// Frobenius edit norm `||W_new - W_orig[sj]||_F` against this native MLP slot.
    pub fn frobenius_norm_from(&self, slot: &CompiledSlotBf16) -> f64 {
        slot.w_gate
            .iter()
            .zip(self.w_gate_orig)
            .chain(slot.w_up.iter().zip(self.w_up_orig))
            .chain(slot.w_down.iter().zip(self.w_down_col_orig))
            .map(|(w, &w0)| (w.to_f64() - w0).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    /// Frobenius norm `||W_new||_F` (widened slot baseline where `W_orig == 0`).
    pub fn slot_frobenius_norm(slot: &CompiledSlotBf16) -> f64 {
        slot.w_gate
            .iter()
            .chain(&slot.w_up)
            .chain(&slot.w_down)
            .map(|v| v.to_f64().powi(2))
            .sum::<f64>()
            .sqrt()
    }

    /// Placement-aware edit norm: `||W_new - W_orig[sj]||_F` for `Some(native_base)` or
    /// `||W_new||_F` for widened slots (`None`).
    #[allow(dead_code)]
    pub fn edit_frobenius_norm(slot: &CompiledSlotBf16, native_base: Option<Self>) -> f64 {
        match native_base {
            Some(base) => base.frobenius_norm_from(slot),
            None => Self::slot_frobenius_norm(slot),
        }
    }

    /// Storage-precision (`bf16`) Frobenius edit norm `||bf16(W_new) - bf16(W_orig[sj])||_F`
    /// for native slot replacements or `||bf16(W_new)||_F` for widened slots.
    pub fn deployed_bf16_edit_frobenius_norm(
        slot: &CompiledSlotBf16,
        native_base: Option<Self>,
    ) -> f64 {
        match native_base {
            Some(base) => slot
                .w_gate
                .iter()
                .zip(base.w_gate_orig)
                .chain(slot.w_up.iter().zip(base.w_up_orig))
                .chain(slot.w_down.iter().zip(base.w_down_col_orig))
                .map(|(w, &w0)| {
                    let b0 = bf16::from_f32(w0 as f32).to_f64();
                    (w.to_f64() - b0).powi(2)
                })
                .sum::<f64>()
                .sqrt(),
            None => Self::slot_frobenius_norm(slot),
        }
    }
}

/// Evaluate mean positive firing write L2 norm `E[||bf16(act_bf16(bf16(x)) * w_down)||_2]`
/// strictly in deployed `bf16` precision (`bf16` input rounding, `bf16` projections, `bf16` SiLU,
/// `bf16` intermediate product, and `bf16` down-projection output).
pub(super) fn mean_deployed_bf16_firing_l2(
    states: &StateMatrix,
    slot: &CompiledSlotBf16,
) -> Result<f64, V2CompilerError> {
    const CTX: &str = "mean_deployed_bf16_firing_l2";
    let d = states.hidden_dim();
    if slot.w_gate.len() != d || slot.w_up.len() != d || slot.w_down.len() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: CTX,
            expected: d,
            actual: slot.w_gate.len().min(slot.w_up.len()).min(slot.w_down.len()),
        });
    }
    if slot
        .w_gate
        .iter()
        .chain(&slot.w_up)
        .chain(&slot.w_down)
        .any(|w| !w.is_finite())
    {
        return Err(V2CompilerError::NonFiniteValue { context: CTX });
    }
    let mut x_bf16 = vec![bf16::ZERO; d];
    let mut y_f64 = vec![0.0_f64; d];
    let mut sum_l2 = 0.0_f64;
    for r in 0..states.nrows() {
        for (j, &xj) in states.row(r).iter().enumerate() {
            if !xj.is_finite() {
                return Err(V2CompilerError::NonFiniteValue { context: CTX });
            }
            let xq = bf16::from_f64(xj);
            if !xq.is_finite() {
                return Err(V2CompilerError::NonFiniteValue { context: CTX });
            }
            x_bf16[j] = xq;
        }
        let g_sum: f32 = x_bf16
            .iter()
            .zip(&slot.w_gate)
            .map(|(&x, &w)| x.to_f32() * w.to_f32())
            .sum();
        let u_sum: f32 = x_bf16
            .iter()
            .zip(&slot.w_up)
            .map(|(&x, &w)| x.to_f32() * w.to_f32())
            .sum();
        let g = bf16::from_f32(g_sum);
        let u = bf16::from_f32(u_sum);
        let silu_g = eval_bf16_silu(g);
        let act = bf16::from_f32(silu_g.to_f32() * u.to_f32());
        if !g.is_finite() || !u.is_finite() || !act.is_finite() {
            return Err(V2CompilerError::NonFiniteValue { context: CTX });
        }
        let act_f32 = act.to_f32();
        for (j, &wd) in slot.w_down.iter().enumerate() {
            let yq = bf16::from_f32(act_f32 * wd.to_f32());
            if !yq.is_finite() {
                return Err(V2CompilerError::NonFiniteValue { context: CTX });
            }
            y_f64[j] = yq.to_f64();
        }
        let yn = l2_norm(&y_f64);
        if !yn.is_finite() {
            return Err(V2CompilerError::NonFiniteValue { context: CTX });
        }
        sum_l2 += yn;
    }
    Ok(sum_l2 / (states.nrows().max(1) as f64))
}

/// Merge `base_q` with per-obligation protection subspaces (such as midpoint-deflation bases)
/// without dropping full-rank saturation (`max_rank = min(rows, d)` so `rank == d` fails closed in `sham_c1`).
pub(super) fn merge_protection_subspaces(
    d: usize,
    base_q: Option<&OrthonormalSubspace>,
    extra: &[Option<&OrthonormalSubspace>],
) -> Result<Option<OrthonormalSubspace>, V2CompilerError> {
    let mut rows: Vec<Vec<f64>> = Vec::new();
    if let Some(bq) = base_q {
        for c in 0..bq.rank() {
            rows.push(bq.basis_col(c).to_vec());
        }
    }
    for sub in extra.iter().flatten() {
        for c in 0..sub.rank() {
            rows.push(sub.basis_col(c).to_vec());
        }
    }
    if rows.is_empty() {
        return Ok(None);
    }
    let mat = StateMatrix::from_rows("q_prot_sham_merged", &rows)?;
    let merged = OrthonormalSubspace::from_row_space_svd(
        "q_prot_sham_merged",
        &mat,
        1e-7,
        rows.len().min(d.max(1)),
    )?;
    Ok((merged.rank() > 0).then_some(merged))
}

#[derive(Debug, Clone)]
pub(super) struct SlotPostBf16Audit {
    pub pos_rows_checked: usize,
    pub min_pos_gate_bf16: f64,
    pub min_pos_chordal_cos_bf16: f64,
    pub max_off_gate_bf16: Option<f64>,
    pub max_off_leak_l2_bf16: f64,
    pub dev_neg_rows_checked: usize,
    pub dev_neg_max_gate_bf16: Option<f64>,
    pub dev_neg_max_leak_l2_bf16: Option<f64>,
    pub dev_neg_exact_zero_fraction: Option<f64>,
    pub post_bf16_forbidden_leak: Option<f64>,
    pub exact_zero_ok: bool,
}

#[derive(Debug, Clone, Default)]
pub(super) struct CategorySlotSolverOptions {
    pub unnormalized_residual_norm: Option<f64>,
    pub min_positive_gate_margin: Option<f64>,
    pub universal_positive_w_up_carrier: bool,
    pub q_protected_gate: Option<OrthonormalSubspace>,
    pub gate_nuisance_cov_rows: Vec<Vec<f64>>,
    pub gate_gamma_nuisance: f64,
}

/// Named per-obligation compilation record replacing positional tuple indexing across
/// native-replacement, widened-manifest, and label-permuted control stages.
pub(super) struct CompiledObligationRecord {
    pub obligation: CategorySlotObligationSpec,
    pub slot: CompiledSlotBf16,
    pub conditioned_dir: Vec<f64>,
    pub on_cal_mat: StateMatrix,
    pub pos0_opt_mat: Option<StateMatrix>,
    pub off_mat: Option<StateMatrix>,
    pub extra_off_mat: Option<StateMatrix>,
    pub guard_mat: Option<StateMatrix>,
    pub dev_neg_mat: Option<StateMatrix>,
    pub audit: SlotPostBf16Audit,
    pub req_exact_zero: bool,
    pub write_scale: f64,
    pub solver_opts: CategorySlotSolverOptions,
    pub mean_pos_firing: f64,
}

/// Condition `raw_readout` against weighted `CalibrationFit` sibling midpoint covariance `G_pair`
/// (`(I + gamma * G_pair)^{-1} P_{Q^\perp} r`) in $O(r \cdot d)$ while preserving `ker(q_protected)`.
pub fn condition_readout_with_sibling_cov(
    raw_readout: &[f64],
    fit_pairs: &[SiblingPairObservation],
    q_protected: Option<&OrthonormalSubspace>,
    gamma: f64,
    max_nuisance_rank: usize,
) -> Result<(Vec<f64>, SiblingMidpointCovarianceReceipt), V2CompilerError> {
    const CTX: &str = "condition_readout_with_sibling_cov";
    let d = raw_readout.len();
    if d == 0 {
        return Err(V2CompilerError::EmptyMatrix {
            context: CTX,
            nrows: 1,
            ncols: 0,
        });
    }
    if raw_readout.iter().any(|v| !v.is_finite()) || !gamma.is_finite() {
        return Err(V2CompilerError::NonFiniteValue { context: CTX });
    }
    if gamma < 0.0 {
        return Err(V2CompilerError::InvalidConfig {
            context: CTX,
            reason: "gamma < 0".into(),
        });
    }
    let (_g_pair, receipt) =
        fit_weighted_sibling_midpoint_covariance(fit_pairs, d, None, max_nuisance_rank)?;
    let mut r_vec = match q_protected {
        Some(qp) if qp.rank() > 0 => qp.project_out(raw_readout),
        _ => raw_readout.to_vec(),
    };
    if gamma > 0.0 && receipt.nuisance_basis.rank() > 0 {
        let base_r = r_vec.clone();
        for c in 0..receipt.nuisance_basis.rank() {
            let eig = receipt.nuisance_basis.singular_values()[c].powi(2);
            let shrink = (gamma * eig) / (1.0 + gamma * eig);
            let col = receipt.nuisance_basis.basis_col(c);
            let proj = dot_f64(col, &base_r);
            for (dst, &vc) in r_vec.iter_mut().zip(col.iter()) {
                *dst -= shrink * proj * vc;
            }
        }
    }
    if let Some(qp) = q_protected.filter(|q| q.rank() > 0) {
        r_vec = qp.project_out(&qp.project_out(&r_vec));
    }
    let unit =
        normalize_unit_vec(&r_vec).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
            rule: CTX.to_string(),
            norm: l2_norm(&r_vec),
        })?;
    Ok((unit, receipt))
}

/// Closed-form ridge Gram whitening of an unscaled token-readout vector against final RMSNorm
/// `norm_scale` (`δh_j = (s_j / (s_j^2 + λ_eff)) * u_j`, `λ_eff = lambda_rel * median(s^2)`).
///
/// Naive `s_j * u_j` pre-multiplication compounds with final RMSNorm's `s_j` into `s_j^2 * u_j`
/// (`> 1000×` amplification on outlier channels such as `"ElBlocked"`), whereas ridge Gram
/// whitening yields uniform post-RMSNorm `s_j * δh_j = (s_j^2 / (s_j^2 + λ_eff)) * u_j` across
/// active channels while attenuating near-zero dead channels (`s_j -> 0`).
pub fn whiten_readout_against_norm_weight(
    unscaled: &[f64],
    norm_scale: &[f64],
    lambda_rel: f64,
) -> Result<Vec<f64>, V2CompilerError> {
    const CTX: &str = "whiten_readout_against_norm_weight";
    let d = unscaled.len();
    if d == 0 {
        return Err(V2CompilerError::EmptyMatrix {
            context: CTX,
            nrows: 1,
            ncols: 0,
        });
    }
    if norm_scale.len() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: CTX,
            expected: d,
            actual: norm_scale.len(),
        });
    }
    if unscaled.iter().chain(norm_scale).any(|v| !v.is_finite()) || !lambda_rel.is_finite() {
        return Err(V2CompilerError::NonFiniteValue { context: CTX });
    }
    if lambda_rel <= 0.0 {
        return Err(V2CompilerError::InvalidConfig {
            context: CTX,
            reason: format!("lambda_rel must be > 0.0, got {lambda_rel}"),
        });
    }
    let mut s2_vals: Vec<f64> = norm_scale
        .iter()
        .map(|&s| s * s)
        .filter(|&v| v > 1e-12)
        .collect();
    let median_s2 = if s2_vals.is_empty() {
        1.0
    } else {
        s2_vals.sort_by(|a, b| a.total_cmp(b));
        s2_vals[s2_vals.len() / 2].max(1e-6)
    };
    let lam_eff = (lambda_rel * median_s2).max(1e-8);
    Ok(unscaled
        .iter()
        .zip(norm_scale.iter())
        .map(|(&u, &s)| (s / (s * s + lam_eff)) * u)
        .collect())
}

fn eval_deployed_bf16_positive_audit(
    states: &StateMatrix,
    slot: &CompiledSlotBf16,
    target_unit_dir: &[f64],
) -> Result<(f64, f64), V2CompilerError> {
    let d = states.hidden_dim();
    if slot.w_gate.len() != d
        || slot.w_up.len() != d
        || slot.w_down.len() != d
        || target_unit_dir.len() != d
    {
        return Err(V2CompilerError::DimensionMismatch {
            context: "eval_deployed_bf16_positive_audit",
            expected: d,
            actual: slot.w_gate.len().min(target_unit_dir.len()),
        });
    }
    let mut x_bf16 = vec![bf16::ZERO; d];
    let mut y_f64 = vec![0.0_f64; d];
    let mut min_gate = f64::INFINITY;
    let mut min_cos = f64::INFINITY;

    for r in 0..states.nrows() {
        for (j, &xj) in states.row(r).iter().enumerate() {
            x_bf16[j] = bf16::from_f64(xj);
        }
        let g_sum: f32 = x_bf16
            .iter()
            .zip(slot.w_gate.iter())
            .map(|(&x, &w)| x.to_f32() * w.to_f32())
            .sum();
        let u_sum: f32 = x_bf16
            .iter()
            .zip(slot.w_up.iter())
            .map(|(&x, &w)| x.to_f32() * w.to_f32())
            .sum();
        let g = bf16::from_f32(g_sum);
        let u = bf16::from_f32(u_sum);
        let act = bf16::from_f32(eval_bf16_silu(g).to_f32() * u.to_f32());
        let act_f32 = act.to_f32();
        for (j, &wd) in slot.w_down.iter().enumerate() {
            y_f64[j] = f64::from(bf16::from_f32(act_f32 * wd.to_f32()).to_f32());
        }
        let yn = l2_norm(&y_f64);
        let cos_r = if yn > 1e-30 {
            (dot_f64(&y_f64, target_unit_dir) / yn).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        min_gate = min_gate.min(g.to_f64());
        min_cos = min_cos.min(cos_r);
    }
    Ok((min_gate, min_cos))
}

mod fit;
pub(super) use fit::{
    build_bisimulation_receipt, compile_one_category_slot_with_options, stack_state_matrices,
    summarize_dev_neg_audits,
};

mod assemble;
pub(super) use assemble::compile_obligation_records;

#[cfg(test)]
mod tests;
