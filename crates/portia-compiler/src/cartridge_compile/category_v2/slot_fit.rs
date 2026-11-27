//! Per-obligation readout conditioning, `bf16` SwiGLU diode fitting, deployed `bf16` audits,
//! [`CompiledObligationRecord`], and [`NativeSlotDeltaNorm`] (`cartridge_compile::category_v2::slot_fit`).

use super::spec::{
    default_write_scale, CategorySlotObligationSpec, CategoryV2CompileInputSpec,
    HydratedTopLevelGeometry,
};
use crate::concolic::label_permuted::TwinFamilyFitGroup;
use crate::discovery::sibling_cov::{
    extract_strict_pre_divergence_cursors, fit_weighted_sibling_midpoint_covariance,
    SiblingMidpointCovarianceReceipt, SiblingObservationSplit, SiblingPairObservation,
};
use crate::discovery::DownstreamSwigluBlock;
use crate::error::V2CompilerError;
use crate::ir::lowered_plan::SidecarRowMatrices;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use crate::phase_mmu::dc_slots::{
    compile_bf16_zero_slot, compile_bf16_zero_slot_with_options, compile_strict_dc_slot,
    Bf16ZeroSlotOptions,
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

pub(super) fn stack_state_matrices(
    context: &'static str,
    a: &StateMatrix,
    b: &StateMatrix,
) -> Result<StateMatrix, V2CompilerError> {
    let d = a.hidden_dim();
    if b.hidden_dim() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context,
            expected: d,
            actual: b.hidden_dim(),
        });
    }
    let mut rows = Vec::with_capacity(a.nrows() + b.nrows());
    for r in 0..a.nrows() {
        rows.push(a.row(r).to_vec());
    }
    for r in 0..b.nrows() {
        rows.push(b.row(r).to_vec());
    }
    StateMatrix::from_rows(context, &rows)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_one_category_slot_with_options(
    rule_id: &str,
    slot_offset: usize,
    pos0_mat: Option<&StateMatrix>,
    fit_mat: &StateMatrix,
    off_mat: Option<&StateMatrix>,
    guard_mat: Option<&StateMatrix>,
    dev_neg_mat: Option<&StateMatrix>,
    unit_dir: &[f64],
    write_scale: f64,
    req_exact_zero: bool,
    q_protected: Option<&OrthonormalSubspace>,
    solver_opts: &CategorySlotSolverOptions,
) -> Result<(CompiledSlotBf16, SlotPostBf16Audit), V2CompilerError> {
    let d = fit_mat.hidden_dim();
    if let Some(unnorm) = solver_opts.unnormalized_residual_norm {
        if !unnorm.is_finite() || unnorm <= 0.0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "compile_one_category_slot(unnormalized_residual_norm)",
                reason: format!("unnormalized_residual_norm must be finite and > 0.0, got {unnorm}"),
            });
        }
    }
    let mut dir_proj = unit_dir.to_vec();
    if let Some(qp) = q_protected.filter(|q| q.rank() > 0) {
        dir_proj = qp.project_out(&qp.project_out(&dir_proj));
    }
    let clean_dir = normalize_unit_vec(&dir_proj).ok_or_else(|| {
        V2CompilerError::DegenerateProjectedTarget {
            rule: rule_id.to_string(),
            norm: l2_norm(&dir_proj),
        }
    })?;

    let on_mat = match pos0_mat {
        Some(p0) => stack_state_matrices("compile_one_category_slot(pos0_union_fit)", p0, fit_mat)?,
        None => fit_mat.clone(),
    };
    let mean_on_norm = (0..on_mat.nrows())
        .map(|r| l2_norm(on_mat.row(r)))
        .sum::<f64>()
        / (on_mat.nrows().max(1) as f64);
    let effective_res_norm = solver_opts
        .unnormalized_residual_norm
        .unwrap_or(mean_on_norm)
        .max(1.0);
    let gate_q_protected = solver_opts.q_protected_gate.as_ref().or(q_protected);

    let solve_bf16_diode =
        |on_states: &StateMatrix, off_states: &StateMatrix, z_cfg: ExactBf16ZeroConfig| {
            let mut base_cfg =
                V2SolverConfig::for_hidden_dim(d, on_states.nrows(), off_states.nrows());
            base_cfg.g_pos_band = base_cfg.g_pos_band.max(1.25);
            if !solver_opts.gate_nuisance_cov_rows.is_empty()
                && solver_opts.gate_gamma_nuisance > 0.0
            {
                base_cfg.nuisance_cov_rows = solver_opts.gate_nuisance_cov_rows.clone();
                base_cfg.gamma_nuisance = solver_opts.gate_gamma_nuisance;
            }
            if let Some(g_pos_min) = solver_opts.min_positive_gate_margin {
                return compile_bf16_zero_slot_with_options(
                    rule_id,
                    slot_offset,
                    on_states,
                    off_states,
                    effective_res_norm,
                    &clean_dir,
                    write_scale,
                    gate_q_protected,
                    &base_cfg,
                    z_cfg,
                    Bf16ZeroSlotOptions {
                        min_positive_gate_margin: Some(g_pos_min),
                    },
                );
            }
            match compile_bf16_zero_slot(
                rule_id,
                slot_offset,
                on_states,
                off_states,
                effective_res_norm,
                &clean_dir,
                write_scale,
                gate_q_protected,
                &base_cfg,
                z_cfg,
            ) {
                Ok(s) => Ok(s),
                Err(_) => {
                    let mut wide_cone_cfg = base_cfg;
                    wide_cone_cfg.g_pos_target = 12.0;
                    wide_cone_cfg.g_pos_band = 10.5;
                    wide_cone_cfg.trust_radius = wide_cone_cfg.trust_radius.max(128.0);
                    compile_bf16_zero_slot(
                        rule_id,
                        slot_offset,
                        on_states,
                        off_states,
                        effective_res_norm,
                        &clean_dir,
                        write_scale,
                        gate_q_protected,
                        &wide_cone_cfg,
                        z_cfg,
                    )
                }
            }
        };

    let slot = if let Some(off) = off_mat {
        let z_cfg = if req_exact_zero {
            ExactBf16ZeroConfig::default()
        } else {
            ExactBf16ZeroConfig {
                z_neg_max: -8.5,
                require_exact_bf16_zero: false,
            }
        };
        solve_bf16_diode(&on_mat, off, z_cfg)?
    } else {
        if req_exact_zero {
            return Err(V2CompilerError::InvalidConfig {
                context: "compile_category_v2_bundle",
                reason: format!("`{rule_id}` sets require_exact_bf16_zero=true without off-states"),
            });
        }
        let (dc_slot, dc_cert) = compile_strict_dc_slot(
            rule_id,
            slot_offset,
            pos0_mat.unwrap_or(fit_mat),
            fit_mat,
            guard_mat,
            gate_q_protected,
            effective_res_norm,
            &clean_dir,
            4.0,
            write_scale,
        )?;
        if let Some(gm_margin) = dc_cert.min_guard_margin_bf16 {
            if !gm_margin.is_finite() || gm_margin <= 0.0 {
                return Err(V2CompilerError::CarrierInfeasible {
                    context: format!("{rule_id}(guard_states)"),
                    hull_residual_l2: 0.0,
                    min_margin: gm_margin,
                });
            }
        }
        dc_slot
    };

    let (mut min_pos_g, mut min_pos_cos) =
        eval_deployed_bf16_positive_audit(&on_mat, &slot, &clean_dir)?;
    let mut pos_rows_checked = on_mat.nrows();
    let (max_off_l2, mut exact_zero_ok, max_off_g) = if let Some(off) = off_mat {
        let (l2, zf, mg) =
            eval_deployed_bf16_swiglu_column(off, &slot.w_gate, &slot.w_up, &slot.w_down)?;
        (
            l2,
            req_exact_zero && l2 == 0.0 && (zf - 1.0).abs() <= 1e-12,
            Some(mg),
        )
    } else {
        (0.0, false, None)
    };
    if let Some(gm) = guard_mat {
        let (g_min_g, g_min_cos) = eval_deployed_bf16_positive_audit(gm, &slot, &clean_dir)?;
        if !g_min_g.is_finite() || g_min_g < 0.5 {
            return Err(V2CompilerError::InfeasibleDiode {
                rule: rule_id.to_string(),
                status: format!("held-out positive guard_mat gate {g_min_g:.4} < 0.5"),
                min_pos_gate_bf16: g_min_g,
                req_min_pos: 0.5,
                max_neg_gate_bf16: max_off_g.unwrap_or(0.0),
                req_max_neg: if req_exact_zero {
                    ExactBf16ZeroConfig::default().z_neg_max
                } else {
                    -8.5
                },
            });
        }
        min_pos_g = min_pos_g.min(g_min_g);
        min_pos_cos = min_pos_cos.min(g_min_cos);
        pos_rows_checked += gm.nrows();
    }

    let (dev_neg_rows_checked, dev_neg_max_gate_bf16, dev_neg_max_leak_l2_bf16, dev_neg_exact_zero_fraction) =
        if let Some(dnm) = dev_neg_mat {
            if dnm.hidden_dim() != d {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "compile_one_category_slot(dev_neg_mat)",
                    expected: d,
                    actual: dnm.hidden_dim(),
                });
            }
            let (dn_l2, dn_zf, dn_mg) =
                eval_deployed_bf16_swiglu_column(dnm, &slot.w_gate, &slot.w_up, &slot.w_down)?;
            if !dn_l2.is_finite() || !dn_zf.is_finite() || !dn_mg.is_finite() {
                return Err(V2CompilerError::NonFiniteValue {
                    context: "compile_one_category_slot(dev_neg_mat)",
                });
            }
            let leak_ceiling =
                (DEFAULT_SWIGLU_LEAK_CEILING * ((d as f64) / 1024.0).sqrt().min(2.0)).max(0.05);
            if req_exact_zero {
                let dn_zero_ok = dn_l2 == 0.0 && (dn_zf - 1.0).abs() <= 1e-12;
                exact_zero_ok &= dn_zero_ok;
                if !dn_zero_ok {
                    return Err(V2CompilerError::InfeasibleDiode {
                        rule: rule_id.to_string(),
                        status: format!(
                            "held-out dev_guard negative rows violated exact bf16 zero (max_gate={dn_mg:.4}, leak_l2={dn_l2:.4e}, exact_zero_fraction={dn_zf:.4})"
                        ),
                        min_pos_gate_bf16: min_pos_g,
                        req_min_pos: 0.5,
                        max_neg_gate_bf16: dn_mg,
                        req_max_neg: ExactBf16ZeroConfig::default().z_neg_max,
                    });
                }
            } else if dn_mg > -8.5 || dn_l2 > leak_ceiling {
                return Err(V2CompilerError::InfeasibleDiode {
                    rule: rule_id.to_string(),
                    status: format!(
                        "held-out dev_guard negative rows leaked (max_gate={dn_mg:.4}, leak_l2={dn_l2:.4e}, ceiling={leak_ceiling:.4})"
                    ),
                    min_pos_gate_bf16: min_pos_g,
                    req_min_pos: 0.5,
                    max_neg_gate_bf16: dn_mg,
                    req_max_neg: -8.5,
                });
            }
            (dnm.nrows(), Some(dn_mg), Some(dn_l2), Some(dn_zf))
        } else {
            (0, None, None, None)
        };

    let post_bf16_forbidden_leak = q_protected.filter(|q| q.rank() > 0).map(|qp| {
        let wd_f64: Vec<f64> = slot.w_down.iter().map(|v| v.to_f64()).collect();
        let wn = l2_norm(&wd_f64).max(1e-12);
        qp.leakage_norm(&wd_f64) / wn
    });

    Ok((
        slot,
        SlotPostBf16Audit {
            pos_rows_checked,
            min_pos_gate_bf16: min_pos_g,
            min_pos_chordal_cos_bf16: min_pos_cos,
            max_off_gate_bf16: max_off_g,
            max_off_leak_l2_bf16: max_off_l2,
            dev_neg_rows_checked,
            dev_neg_max_gate_bf16,
            dev_neg_max_leak_l2_bf16,
            dev_neg_exact_zero_fraction,
            post_bf16_forbidden_leak,
            exact_zero_ok,
        },
    ))
}

pub(super) fn summarize_dev_neg_audits(
    audits: &[SlotPostBf16Audit],
) -> Option<(f64, f64, usize)> {
    let total_rows: usize = audits.iter().map(|a| a.dev_neg_rows_checked).sum();
    if total_rows == 0 {
        return None;
    }
    let max_gate = audits
        .iter()
        .filter_map(|a| a.dev_neg_max_gate_bf16)
        .fold(f64::NEG_INFINITY, f64::max);
    let weighted_zero_rows: f64 = audits
        .iter()
        .filter_map(|a| {
            a.dev_neg_exact_zero_fraction
                .map(|zf| zf * (a.dev_neg_rows_checked as f64))
        })
        .sum();
    let exact_zero_frac = weighted_zero_rows / (total_rows as f64);
    Some((max_gate, exact_zero_frac, total_rows))
}

pub(super) fn build_bisimulation_receipt(
    d: usize,
    audits: &[SlotPostBf16Audit],
    neg_rows_checked: usize,
) -> WireBisimulationReceipt {
    let post_forb = audits
        .iter()
        .filter_map(|a| a.post_bf16_forbidden_leak)
        .reduce(f64::max);
    WireBisimulationReceipt {
        total_leaves_verified: audits.len(),
        positive_rows_checked: audits.iter().map(|a| a.pos_rows_checked).sum(),
        negative_rows_checked: neg_rows_checked,
        min_positive_gate_pre_silu: audits
            .iter()
            .map(|a| a.min_pos_gate_bf16)
            .fold(f64::INFINITY, f64::min),
        max_negative_gate_pre_silu: audits
            .iter()
            .flat_map(|a| [a.max_off_gate_bf16, a.dev_neg_max_gate_bf16])
            .flatten()
            .fold(f64::NEG_INFINITY, f64::max),
        max_negative_swiglu_leak_l2: audits
            .iter()
            .map(|a| a.max_off_leak_l2_bf16.max(a.dev_neg_max_leak_l2_bf16.unwrap_or(0.0)))
            .fold(0.0, f64::max),
        leak_ceiling: (DEFAULT_SWIGLU_LEAK_CEILING * ((d as f64) / 1024.0).sqrt().min(2.0))
            .max(0.05),
        min_positive_chordal_cosine: audits
            .iter()
            .map(|a| a.min_pos_chordal_cos_bf16)
            .fold(f64::INFINITY, f64::min),
        mode_decode: ModeDecodeAudit::Unchecked,
        residual_source: ResidualSource::SolverPostFitGateAndPushAudit,
        post_bf16_forbidden_leak_rad: post_forb,
        post_bf16_forbidden_leak_tan: None,
        epistemic_bridges: Vec::new(),
        deltanet_controls: Vec::new(),
        reflex_clamps: Vec::new(),
    }
}

fn build_obligation_solver_options(
    spec: &CategoryV2CompileInputSpec,
    ob: &CategorySlotObligationSpec,
    d: usize,
    fit_mat: &StateMatrix,
    ob_fit_pairs: &[SiblingPairObservation],
    base_q_protected: Option<&OrthonormalSubspace>,
) -> Result<CategorySlotSolverOptions> {
    let unnormalized_residual_norm = ob
        .unnormalized_residual_norm
        .or(spec.unnormalized_residual_norm);
    let min_positive_gate_margin = ob
        .min_positive_gate_margin
        .or(spec.min_positive_gate_margin);
    let use_midpoint_deflation = ob
        .pair_midpoint_gate_deflation
        .or(spec.pair_midpoint_gate_deflation)
        .unwrap_or(false);

    if !use_midpoint_deflation {
        return Ok(CategorySlotSolverOptions {
            unnormalized_residual_norm,
            min_positive_gate_margin,
            q_protected_gate: None,
            gate_nuisance_cov_rows: Vec::new(),
            gate_gamma_nuisance: 0.0,
        });
    }

    let mut midpoints: Vec<Vec<f64>> = Vec::new();
    if !ob.paired_lookalike_activations.is_empty() {
        if ob.paired_lookalike_activations.len() != fit_mat.nrows() {
            bail!(
                "obligation `{}` sets `paired_lookalike_activations` len ({}) != `positive_activations` len ({})",
                ob.obligation_id,
                ob.paired_lookalike_activations.len(),
                fit_mat.nrows()
            );
        }
        for (r, lk_row) in ob.paired_lookalike_activations.iter().enumerate() {
            if lk_row.len() != d {
                bail!(
                    "obligation `{}` `paired_lookalike_activations[{r}]` len ({}) != hidden_dim ({d})",
                    ob.obligation_id,
                    lk_row.len()
                );
            }
            let pos_row = fit_mat.row(r);
            midpoints.push(
                pos_row
                    .iter()
                    .zip(lk_row.iter())
                    .map(|(&a, &b)| 0.5 * (a + b))
                    .collect(),
            );
        }
    } else if !spec.twin_family_groups.is_empty() {
        let scoped_groups: Vec<&TwinFamilyFitGroup> = if let Some(ref ob_s) = ob.stratum {
            let matching: Vec<&TwinFamilyFitGroup> = spec
                .twin_family_groups
                .iter()
                .filter(|g| &g.stratum_key == ob_s)
                .collect();
            if matching.len() >= 2 {
                matching
            } else {
                spec.twin_family_groups.iter().collect()
            }
        } else {
            spec.twin_family_groups.iter().collect()
        };
        for g in scoped_groups {
            if g.target_arm_states.hidden_dim() != d || g.lookalike_arm_states.hidden_dim() != d {
                bail!(
                    "twin_family_group `{}` hidden_dim mismatch for obligation `{}`",
                    g.family_id,
                    ob.obligation_id
                );
            }
            let mu_t = g.target_arm_states.mean_row();
            let mu_l = g.lookalike_arm_states.mean_row();
            midpoints.push(
                mu_t.iter()
                    .zip(mu_l.iter())
                    .map(|(&a, &b)| 0.5 * (a + b))
                    .collect(),
            );
        }
    } else {
        for sp in ob_fit_pairs {
            if let (Some(ref rp), Some(ref rn)) =
                (&sp.pre_divergence_pos_row, &sp.pre_divergence_neg_row)
            {
                if rp.len() == d && rn.len() == d {
                    midpoints.push(
                        rp.iter()
                            .zip(rn.iter())
                            .map(|(&a, &b)| 0.5 * (a + b))
                            .collect(),
                    );
                }
            }
        }
    }

    if midpoints.is_empty() {
        bail!(
            "obligation `{}` sets `pair_midpoint_gate_deflation=true`, but no twin midpoints (`paired_lookalike_activations`, `twin_family_groups`, or `sibling_pairs`) were supplied",
            ob.obligation_id
        );
    }

    let null_rank = ob
        .pair_midpoint_nullspace_rank
        .or(spec.pair_midpoint_nullspace_rank)
        .unwrap_or(1);
    let q_protected_gate = if null_rank > 0 {
        let mid_mat = StateMatrix::from_rows("pair_midpoint_uncentered", &midpoints)?;
        let mid_sub = OrthonormalSubspace::from_row_space_svd(
            "pair_midpoint_uncentered",
            &mid_mat,
            1e-7,
            null_rank.min((d / 4).max(1)),
        )?;
        let mut combined_rows: Vec<Vec<f64>> = Vec::new();
        if let Some(qp) = base_q_protected {
            for k in 0..qp.rank() {
                combined_rows.push(qp.basis_col(k).to_vec());
            }
        }
        for k in 0..mid_sub.rank() {
            combined_rows.push(mid_sub.basis_col(k).to_vec());
        }
        if combined_rows.is_empty() {
            None
        } else {
            let cm = StateMatrix::from_rows("q_prot_gate_merged", &combined_rows)?;
            Some(OrthonormalSubspace::from_row_space_svd(
                "q_prot_gate_merged",
                &cm,
                1e-7,
                combined_rows.len().min(d.saturating_sub(2).max(1)),
            )?)
        }
    } else {
        None
    };

    let (gate_nuisance_cov_rows, gate_gamma_nuisance) = if midpoints.len() >= 2 {
        let mid_mat = StateMatrix::from_rows("pair_midpoint_centered", &midpoints)?;
        let mu = mid_mat.mean_row();
        let centered: Vec<Vec<f64>> = midpoints
            .iter()
            .map(|r| r.iter().zip(mu.iter()).map(|(&v, &m)| v - m).collect())
            .collect();
        (centered, 20.0)
    } else {
        (Vec::new(), 0.0)
    };

    Ok(CategorySlotSolverOptions {
        unnormalized_residual_norm,
        min_positive_gate_margin,
        q_protected_gate,
        gate_nuisance_cov_rows,
        gate_gamma_nuisance,
    })
}

pub(super) fn compile_obligation_records(
    spec: &CategoryV2CompileInputSpec,
    geom: &HydratedTopLevelGeometry,
    sc_mats: &Option<SidecarRowMatrices>,
    obligations: &[CategorySlotObligationSpec],
    dom_exact_zero: bool,
) -> Result<(Vec<CompiledObligationRecord>, bool)> {
    let d = geom.hidden_dim;
    let mut compiled = Vec::with_capacity(obligations.len());
    let mut exact_zero_all = true;

    for (ord, ob) in obligations.iter().enumerate() {
        let l = ob.layer_idx;
        let ob_pairs: Vec<SiblingPairObservation> = spec
            .sibling_pairs
            .iter()
            .filter(|p| p.layer_idx.is_none_or(|pl| pl == l))
            .cloned()
            .collect();
        if !spec.sibling_pairs.is_empty() && ob_pairs.is_empty() {
            bail!(
                "sibling_pairs supplied ({} total), but 0 match obligation `{}` at layer_idx={l}",
                spec.sibling_pairs.len(),
                ob.obligation_id
            );
        }
        let mut seen_hp = None;
        for sp in &ob_pairs {
            if let Some(hp) = sp.hook_point {
                if let Some(prev) = seen_hp {
                    if prev != hp {
                        bail!(
                            "mixed sibling_pairs hook_point ({prev:?} vs {hp:?}) for obligation `{}` at layer_idx={l}",
                            ob.obligation_id
                        );
                    }
                } else {
                    seen_hp = Some(hp);
                }
            }
        }
        let ob_fit_pairs: Vec<SiblingPairObservation> = ob_pairs
            .iter()
            .filter(|p| p.split == SiblingObservationSplit::CalibrationFit)
            .cloned()
            .collect();
        if spec.sibling_cov_gamma > 0.0 && !ob_pairs.is_empty() && ob_fit_pairs.is_empty() {
            let _ = fit_weighted_sibling_midpoint_covariance(&ob_pairs, d, None, 1)?;
        }
        let mut ob_guard_rows = geom.base_guard_rows.clone();
        let mut ob_dev_neg_rows = if !ob.guard_negative_activations.is_empty() {
            ob.guard_negative_activations.clone()
        } else {
            geom.base_guard_neg_rows.clone()
        };
        for sp in ob_pairs
            .iter()
            .filter(|p| p.split == SiblingObservationSplit::DevGuard)
        {
            if let Some(ref r) = sp.pre_divergence_pos_row {
                ob_guard_rows.push(r.clone());
            }
            if let Some(ref rn) = sp.pre_divergence_neg_row {
                ob_dev_neg_rows.push(rn.clone());
            }
        }
        let guard_mat = (!ob_guard_rows.is_empty())
            .then(|| StateMatrix::from_rows("guard", &ob_guard_rows))
            .transpose()?;
        let dev_neg_mat = (!ob_dev_neg_rows.is_empty())
            .then(|| StateMatrix::from_rows("dev_guard_neg", &ob_dev_neg_rows))
            .transpose()?;
        let pre_div = if spec.use_strict_pre_divergence_cursors {
            if !ob_pairs.is_empty() && ob_fit_pairs.is_empty() {
                return Err(V2CompilerError::InvalidConfig {
                    context: "compile_category_v2_bundle",
                    reason: format!(
                        "obligation `{}` received only DevGuard sibling_pairs (0 CalibrationFit pairs) under use_strict_pre_divergence_cursors",
                        ob.obligation_id
                    ),
                }
                .into());
            }
            if !ob_fit_pairs.is_empty() || ob.positive_activations.is_empty() {
                Some(extract_strict_pre_divergence_cursors(&ob_fit_pairs, d)?)
            } else {
                None
            }
        } else {
            None
        };

        let pos_r = if !ob.positive_activations.is_empty() {
            ob.positive_activations.clone()
        } else if let Some((ref pc, _)) = pre_div {
            (0..pc.nrows()).map(|i| pc.row(i).to_vec()).collect()
        } else if !geom.top_pos.is_empty() {
            geom.top_pos.clone()
        } else if let Some(r) = sc_mats
            .as_ref()
            .and_then(|m| m.get(&format!("activations.{l}")))
        {
            r.clone()
        } else {
            bail!(
                "obligation `{}` lacks positive activations",
                ob.obligation_id
            );
        };
        let fit_mat = StateMatrix::from_rows("fit", &pos_r)?;
        let p0_r = if !ob.pos0_activations.is_empty() {
            ob.pos0_activations.clone()
        } else {
            geom.top_pos0.clone()
        };
        let bg_r = if !ob.background_activations.is_empty() {
            ob.background_activations.clone()
        } else {
            geom.top_bg.clone()
        };
        let mut off_r = Vec::new();
        let mut extra_off_r = Vec::new();
        if spec.pos0_is_off_state {
            off_r.extend(p0_r.iter().cloned());
        }
        if !ob.negative_activations.is_empty() {
            off_r.extend(ob.negative_activations.iter().cloned());
        } else if let Some((_, ref nc)) = pre_div {
            off_r.extend((0..nc.nrows()).map(|i| nc.row(i).to_vec()));
        } else if !geom.top_neg.is_empty() {
            off_r.extend(geom.top_neg.iter().cloned());
        }
        off_r.extend(bg_r.iter().cloned());
        extra_off_r.extend(bg_r);
        if spec.pos0_is_off_state {
            extra_off_r.extend(p0_r.iter().cloned());
        }
        let pos0_opt_mat = (!spec.pos0_is_off_state && !p0_r.is_empty())
            .then(|| StateMatrix::from_rows("pos0", &p0_r))
            .transpose()?;
        let off_mat = (!off_r.is_empty())
            .then(|| StateMatrix::from_rows("off", &off_r))
            .transpose()?;
        let extra_off_mat = (!extra_off_r.is_empty())
            .then(|| StateMatrix::from_rows("extra_off", &extra_off_r))
            .transpose()?;

        let unscaled: Vec<f64> = if let Some(p) =
            ob.promote_unembed.as_ref().or(spec.promote_unembed.as_ref())
        {
            match ob
                .suppress_unembed
                .as_ref()
                .or(spec.suppress_unembed.as_ref())
            {
                Some(s) => p.iter().zip(s).map(|(a, b)| a - b).collect(),
                None => p.clone(),
            }
        } else if !ob.target_readout_vector.is_empty() {
            ob.target_readout_vector.clone()
        } else {
            spec.target_readout_vector.clone()
        };
        if unscaled.len() != d {
            bail!(
                "readout vector length ({}) != hidden_dim ({d})",
                unscaled.len()
            );
        }
        let scaled: Vec<f64> = match geom.norm_scale.as_ref() {
            Some(sc) => unscaled.iter().zip(sc).map(|(u, s)| u * s).collect(),
            None => unscaled,
        };
        let raw_dir =
            normalize_unit_vec(&scaled).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
                rule: ob.obligation_id.clone(),
                norm: 0.0,
            })?;
        let conditioned_dir = if spec.sibling_cov_gamma > 0.0 && !ob_fit_pairs.is_empty() {
            condition_readout_with_sibling_cov(
                &raw_dir,
                &ob_fit_pairs,
                geom.q_protected.as_ref(),
                spec.sibling_cov_gamma,
                spec.sibling_max_nuisance_rank,
            )?
            .0
        } else {
            raw_dir
        };
        let req_exact_zero = ob.require_exact_bf16_zero.unwrap_or(dom_exact_zero);
        let write_scale = if ob.write_scale > 0.0 {
            ob.write_scale
        } else {
            default_write_scale()
        };
        let solver_opts = build_obligation_solver_options(
            spec,
            ob,
            d,
            &fit_mat,
            &ob_fit_pairs,
            geom.q_protected.as_ref(),
        )?;
        let (slot, audit) = compile_one_category_slot_with_options(
            &ob.obligation_id,
            ord,
            pos0_opt_mat.as_ref(),
            &fit_mat,
            off_mat.as_ref(),
            guard_mat.as_ref(),
            dev_neg_mat.as_ref(),
            &conditioned_dir,
            write_scale,
            req_exact_zero,
            geom.q_protected.as_ref(),
            &solver_opts,
        )?;
        if !req_exact_zero || !audit.exact_zero_ok {
            exact_zero_all = false;
        }
        let on_cal_mat = match pos0_opt_mat.as_ref() {
            Some(p0) => stack_state_matrices("cal_pos0_fit", p0, &fit_mat)?,
            None => fit_mat.clone(),
        };
        let mean_pos_firing = mean_deployed_bf16_firing_l2(&on_cal_mat, &slot)?;
        compiled.push(CompiledObligationRecord {
            obligation: ob.clone(),
            slot,
            conditioned_dir,
            on_cal_mat,
            pos0_opt_mat,
            off_mat,
            extra_off_mat,
            guard_mat,
            dev_neg_mat,
            audit,
            req_exact_zero,
            write_scale,
            solver_opts,
            mean_pos_firing,
        });
    }

    Ok((compiled, exact_zero_all))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge_compile::category_v2::compile_category_v2_bundle;
    use crate::ir::lowered_plan::{
        CircuitDomainSpec, CircuitPlacementKind, LoweredCircuitPlan, StaticPlacementMode,
        CIRCUIT_PLAN_V2_SCHEMA_VERSION,
    };

    #[test]
    fn unnormalized_residual_norm_and_midpoint_deflated_onesided_margin_rescue_template_shift() {
        let d = 16;
        let tmp = tempfile::tempdir().expect("tempdir");

        // Construct W4A fit pairs sharing a large common-mode wrapper offset (+60 along e_0),
        // while the true causal twin contrast is +20 vs -20 along e_1, and background sits along e_2 = +30.
        // Unseen W4B guard rows omit the +60 e_0 wrapper offset (`e_0 = 0, e_1 = +20`).
        let mut pos_rows = Vec::new();
        let mut lk_rows = Vec::new();
        for k in 0..6 {
            let mut p = vec![0.0_f64; d];
            p[0] = 60.0; // W4A shared template offset
            p[1] = 20.0; // Causal positive signal
            p[3 + (k % 4)] = 2.0;
            let mut l = vec![0.0_f64; d];
            l[0] = 60.0; // W4A shared template offset (identical in lookalike!)
            l[1] = -20.0; // Causal lookalike signal
            l[3 + (k % 4)] = 2.0;
            pos_rows.push(p);
            lk_rows.push(l);
        }
        // Additional non-Discourse negatives at e_0 = -30, e_2 = +30 (tempts legacy solver to use +e_0!):
        let mut bg_rows = Vec::new();
        for k in 0..6 {
            let mut b = vec![0.0_f64; d];
            b[0] = -30.0;
            b[2] = 30.0 + (k as f64);
            bg_rows.push(b);
        }
        // W4B template-shifted positive guard row: e_0 = -15.0 (different renderer wrapper!), e_1 = +20.0:
        let mut w4b_guard = vec![0.0_f64; d];
        w4b_guard[0] = -15.0;
        w4b_guard[1] = 20.0;

        let mut readout = vec![0.0_f64; d];
        readout[10] = 1.0;
        let norm_weight = vec![1.0_f64; d];

        let base_plan = LoweredCircuitPlan {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
            placement: CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
            },
            topology: None,
            domain_spec: CircuitDomainSpec::CategoryDiscourse {
                stratum_filter: None,
                require_exact_bf16_zero: true,
            },
            circuit: None,
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        };

        let mk_spec = |unnorm: Option<f64>, g_min: Option<f64>, deflate: bool| {
            let mut neg_all = lk_rows.clone();
            neg_all.extend(bg_rows.clone());
            CategoryV2CompileInputSpec {
                lowered_circuit_plan_v2: Some(base_plan.clone()),
                model_family: Some("Qwen/Qwen3-0.6B".to_string()),
                base_intermediate_size: Some(3072),
                widened_slots: Some(1),
                allow_synthetic_fixture_targets: true,
                norm_weight: norm_weight.clone(),
                guard_activations: vec![w4b_guard.clone()],
                slot_obligations: vec![CategorySlotObligationSpec {
                    obligation_id: "test_ob".to_string(),
                    layer_idx: 25,
                    positive_activations: pos_rows.clone(),
                    negative_activations: neg_all,
                    paired_lookalike_activations: if deflate {
                        lk_rows.clone()
                    } else {
                        Vec::new()
                    },
                    target_readout_vector: readout.clone(),
                    write_scale: 0.25,
                    unnormalized_residual_norm: unnorm,
                    min_positive_gate_margin: g_min,
                    pair_midpoint_gate_deflation: Some(deflate),
                    require_exact_bf16_zero: Some(true),
                    ..Default::default()
                }],
                ..Default::default()
            }
        };

        // [control]: Legacy pinched band without midpoint deflation latches onto +e_0 and fails W4B guard!
        let ctrl_in = tmp.path().join("ctrl_in.json");
        std::fs::write(
            &ctrl_in,
            serde_json::to_vec_pretty(&mk_spec(None, None, false)).unwrap(),
        )
        .unwrap();
        assert!(
            compile_category_v2_bundle(&ctrl_in, true, &tmp.path().join("ctrl_out.json")).is_err(),
            "legacy pinched gate without midpoint deflation should fail W4B shifted guard"
        );

        // [witness A vs B]: With one-sided margin >= 35.0 + midpoint deflation, W4B guard passes
        // AND unnormalized_residual_norm = Some(420.0) scales firing L2 cleanly over default (~63.3)!
        let wit_default_norm_in = tmp.path().join("wit_def_in.json");
        std::fs::write(
            &wit_default_norm_in,
            serde_json::to_vec_pretty(&mk_spec(None, Some(35.0), true)).unwrap(),
        )
        .unwrap();
        let out_def = compile_category_v2_bundle(
            &wit_default_norm_in,
            true,
            &tmp.path().join("wit_def_out.json"),
        )
        .expect("midpoint-deflated one-sided compile succeeds on W4B guard");
        assert!(out_def.bisimulation_holds && out_def.exact_bf16_zero_verified);

        let wit_420_in = tmp.path().join("wit_420_in.json");
        std::fs::write(
            &wit_420_in,
            serde_json::to_vec_pretty(&mk_spec(Some(420.0), Some(35.0), true)).unwrap(),
        )
        .unwrap();
        let out_420 =
            compile_category_v2_bundle(&wit_420_in, true, &tmp.path().join("wit_420_out.json"))
                .expect("unnormalized_residual_norm=420 compile succeeds");
        assert!(out_420.bisimulation_holds && out_420.exact_bf16_zero_verified);

        let entry_def = &out_def.manifest.permanent_static[&portia_core::LayerIndex::new(25)][0];
        let entry_420 = &out_420.manifest.permanent_static[&portia_core::LayerIndex::new(25)][0];
        let ev_def = entry_def.eval_gates_acts_and_delta_h(&w4b_guard).unwrap();
        let ev_420 = entry_420.eval_gates_acts_and_delta_h(&w4b_guard).unwrap();
        assert!(
            ev_420.pre_silu_gates[0] >= 30.0,
            "expected W4B guard gate >= 30.0, got {}",
            ev_420.pre_silu_gates[0]
        );
        let ratio = ev_420.post_swiglu_acts[0].abs() / ev_def.post_swiglu_acts[0].abs().max(1e-9);
        assert!(
            (ratio - (420.0 / 63.3)).abs() < 1.2,
            "expected ~6.6x residual bus gain scaling, got ratio={ratio:.2} (act_def={}, act_420={})",
            ev_def.post_swiglu_acts[0],
            ev_420.post_swiglu_acts[0]
        );
    }

    #[test]
    fn astra_b9_b10_b15_b16_c7_compiler_controls_and_attestation_invariants_hold() {
        use crate::ir::lowered_plan::bind_and_verify_activation_sidecar;
        use crate::numerics::activation_sidecar::write_f64_row_matrices_sidecar;
        use crate::wire::{WireCartridgeManifestJson, WireVocabChannelPatchJson};
        use portia_core::RmsNormWeightConvention;
        use std::collections::BTreeMap;
        use std::path::PathBuf;

        let tmp = tempfile::tempdir().expect("tempdir");

        // 1. `[B10 witness 1 — bf16 firing audit vs f64]`:
        // `x = (1, 1 + 2^-10)`, `gate = (1, 0)`, `up = (-1, 1)`, `down = (1, 0)`:
        // real-valued f64 firing is positive while deployed `bf16` input rounding yields `0.0`.
        let x_mat =
            StateMatrix::from_rows("x", &[vec![1.0, 1.0 + 2.0_f64.powi(-10)]]).expect("x_mat");
        let slot_2d = CompiledSlotBf16 {
            slot_offset: 0,
            w_gate: vec![bf16::from_f32(1.0), bf16::from_f32(0.0)],
            w_up: vec![bf16::from_f32(-1.0), bf16::from_f32(1.0)],
            w_down: vec![bf16::from_f32(1.0), bf16::from_f32(0.0)],
        };
        assert!(
            slot_2d.eval_gate_and_act(x_mat.row(0)).1 > 0.0,
            "f64 proxy sees positive firing"
        );
        assert_eq!(
            mean_deployed_bf16_firing_l2(&x_mat, &slot_2d).unwrap(),
            0.0,
            "deployed bf16 firing audit MUST report 0.0 after bf16 input rounding"
        );

        let d = 16usize;
        let base_plan = LoweredCircuitPlan {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
            placement: CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
            },
            topology: None,
            domain_spec: CircuitDomainSpec::CategoryDiscourse {
                stratum_filter: None,
                require_exact_bf16_zero: true,
            },
            circuit: None,
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        };

        let mut pos_rows = Vec::new();
        let mut lk_rows = Vec::new();
        for k in 0..4 {
            let mut p = vec![0.0_f64; d];
            p[0] = 40.0; // Midpoint direction along `e_0`
            p[1] = 20.0;
            p[3 + k] = 1.0;
            let mut l = vec![0.0_f64; d];
            l[0] = 40.0;
            l[1] = -20.0;
            l[3 + k] = 1.0;
            pos_rows.push(p);
            lk_rows.push(l);
        }
        let mut readout = vec![0.0_f64; d];
        readout[8] = 1.0;
        let norm_w = vec![1.0_f64; d];

        // 2. `[B9 — widened sham_c1 honors per-obligation midpoint protection basis]`:
        let sham_out = tmp.path().join("b9_sham.json");
        let b9_spec = CategoryV2CompileInputSpec {
            lowered_circuit_plan_v2: Some(base_plan.clone()),
            model_family: Some("Qwen/Qwen3-0.6B-Base".into()),
            base_intermediate_size: Some(64),
            widened_slots: Some(1),
            allow_synthetic_fixture_targets: true,
            norm_weight: norm_w.clone(),
            emit_sham_c1_out: Some(sham_out.clone()),
            slot_obligations: vec![CategorySlotObligationSpec {
                obligation_id: "b9_ob".into(),
                layer_idx: 2,
                positive_activations: pos_rows.clone(),
                negative_activations: lk_rows.clone(),
                paired_lookalike_activations: lk_rows.clone(),
                target_readout_vector: readout.clone(),
                min_positive_gate_margin: Some(25.0),
                pair_midpoint_gate_deflation: Some(true),
                require_exact_bf16_zero: Some(true),
                ..Default::default()
            }],
            ..Default::default()
        };
        let b9_in = tmp.path().join("b9_in.json");
        std::fs::write(&b9_in, serde_json::to_vec_pretty(&b9_spec).unwrap()).unwrap();
        let _ = compile_category_v2_bundle(&b9_in, true, &tmp.path().join("b9_out.json"))
            .expect("B9 midpoint-deflated sham compile");
        let sham_m =
            WireCartridgeManifestJson::from_json_str(&std::fs::read_to_string(&sham_out).unwrap())
                .unwrap();
        let sham_entry = &sham_m.permanent_static[&portia_core::LayerIndex::new(2)][0];
        let mid_dir = {
            let mut m = vec![0.0_f64; d];
            m[0] = 40.0;
            for k in 0..4 {
                m[3 + k] = 0.25;
            }
            normalize_unit_vec(&m).unwrap()
        };
        let sham_g: Vec<f64> = sham_entry.w_gate[0].iter().map(|&v| f64::from(v)).collect();
        assert!(
            dot_f64(&sham_g, &mid_dir).abs() <= 1e-4,
            "widened sham_c1 must project out per-obligation midpoint protection basis"
        );

        // 3. `[B10 witness 2 — label_permuted preserves vocab_patches when base_vocab_rows is absent]`:
        let lp_out = tmp.path().join("b10_lp.json");
        let mut groups = Vec::new();
        for idx in 0..4 {
            let mut t = vec![0.0_f64; d];
            t[1 + idx] = 30.0;
            let mut l = vec![0.0_f64; d];
            l[5 + idx] = 30.0;
            groups.push(TwinFamilyFitGroup {
                family_id: format!("fam_{idx}"),
                stratum_key: "s0".into(),
                target_arm_states: StateMatrix::from_rows("t", &[t]).unwrap(),
                lookalike_arm_states: StateMatrix::from_rows("l", &[l]).unwrap(),
            });
        }
        let vp = WireVocabChannelPatchJson {
            label: "vp_tok100".into(),
            token_id: 100,
            token_str: "tok100".into(),
            donor_token_id: 101,
            embed_row: vec![0.125_f32; d],
            unembed_row: None,
        };
        let pos_lp: Vec<Vec<f64>> = groups
            .iter()
            .map(|g| g.target_arm_states.row(0).to_vec())
            .collect();
        let neg_lp: Vec<Vec<f64>> = groups
            .iter()
            .map(|g| g.lookalike_arm_states.row(0).to_vec())
            .collect();
        let b10_spec = CategoryV2CompileInputSpec {
            lowered_circuit_plan_v2: Some(base_plan.clone()),
            model_family: Some("Qwen/Qwen3-0.6B-Base".into()),
            base_intermediate_size: Some(64),
            widened_slots: Some(1),
            allow_synthetic_fixture_targets: true,
            norm_weight: norm_w.clone(),
            twin_family_groups: groups,
            vocab_patches: vec![vp.clone()],
            emit_label_permuted_out: Some(lp_out.clone()),
            slot_obligations: vec![CategorySlotObligationSpec {
                obligation_id: "b10_ob".into(),
                layer_idx: 2,
                positive_activations: pos_lp,
                negative_activations: neg_lp,
                target_readout_vector: readout.clone(),
                require_exact_bf16_zero: Some(true),
                ..Default::default()
            }],
            ..Default::default()
        };
        let b10_in = tmp.path().join("b10_in.json");
        std::fs::write(&b10_in, serde_json::to_vec_pretty(&b10_spec).unwrap()).unwrap();
        let b10_res = compile_category_v2_bundle(&b10_in, true, &tmp.path().join("b10_out.json"))
            .expect("B10 label-permuted compile");
        assert_eq!(b10_res.label_permuted_out_json.as_deref(), Some(lp_out.as_path()));
        let lp_doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&lp_out).unwrap()).unwrap();
        assert_eq!(
            lp_doc["label_permuted_intervention_metadata"]["vocab_patches_preserved_verbatim"]
                .as_bool(),
            Some(true)
        );
        let lp_m = WireCartridgeManifestJson::from_json_str(
            &std::fs::read_to_string(&lp_out).unwrap(),
        )
        .unwrap();
        assert_eq!(lp_m.vocab_patches, vec![vp]);

        // 4. `[B15 — dev_guard negative rows audited in bf16 & recorded in receipt]`:
        let mut b15_ok_spec = b9_spec.clone();
        b15_ok_spec.emit_sham_c1_out = None;
        b15_ok_spec.guard_negative_activations = vec![lk_rows[0].clone()];
        let b15_ok_in = tmp.path().join("b15_ok_in.json");
        let b15_ok_out = tmp.path().join("b15_ok_out.json");
        std::fs::write(&b15_ok_in, serde_json::to_vec_pretty(&b15_ok_spec).unwrap()).unwrap();
        let b15_bundle = compile_category_v2_bundle(&b15_ok_in, true, &b15_ok_out)
            .expect("silenced dev_guard negative must pass");
        assert_eq!(b15_bundle.dev_neg_exact_zero_fraction, Some(1.0));
        assert!(b15_bundle.dev_neg_max_gate_bf16.is_some_and(|g| g <= -97.5));
        let b15_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&b15_ok_out).unwrap()).unwrap();
        assert_eq!(b15_json["dev_neg_exact_zero_fraction"].as_f64(), Some(1.0));

        let mut b15_bad_spec = b15_ok_spec;
        b15_bad_spec.guard_negative_activations = vec![pos_rows[0].clone()]; // Known firing positive!
        let b15_bad_in = tmp.path().join("b15_bad_in.json");
        std::fs::write(&b15_bad_in, serde_json::to_vec_pretty(&b15_bad_spec).unwrap()).unwrap();
        assert!(
            compile_category_v2_bundle(&b15_bad_in, true, &tmp.path().join("b15_bad_out.json"))
                .is_err(),
            "B15 witness: firing dev_guard negative MUST fail closed"
        );

        // 5. `[B16 — sidecar + inline obligation fit vectors change attested capture_sha256]`:
        let sc_path = tmp.path().join("b16.safetensors");
        let e1 = vec![{
            let mut r = vec![0.0_f64; d];
            r[1] = 30.0;
            r
        }];
        let neg_sc = vec![{
            let mut r = vec![0.0_f64; d];
            r[12] = 30.0;
            r
        }];
        write_f64_row_matrices_sidecar(
            &sc_path,
            &BTreeMap::from([
                ("positive_activations".into(), e1.as_slice()),
                ("negative_activations".into(), neg_sc.as_slice()),
                ("geometry.norm_weight".into(), std::slice::from_ref(&norm_w)),
            ]),
        )
        .unwrap();
        let (sc_rcpt, _) = bind_and_verify_activation_sidecar(&sc_path, None, None).unwrap();
        let mk_b16 = |ob_pos: Vec<Vec<f64>>| CategoryV2CompileInputSpec {
            lowered_circuit_plan_v2: Some(base_plan.clone()),
            model_family: Some("Qwen/Qwen3-0.6B-Base".into()),
            base_intermediate_size: Some(64),
            widened_slots: Some(1),
            allow_synthetic_fixture_targets: true,
            activations_safetensors: Some(PathBuf::from("b16.safetensors")),
            activations_safetensors_sha256: Some(sc_rcpt.raw_safetensors_sha256.clone()),
            activations_logical_sha256: Some(sc_rcpt.logical_capture_sha256.clone()),
            slot_obligations: vec![CategorySlotObligationSpec {
                obligation_id: "b16_ob".into(),
                layer_idx: 2,
                positive_activations: ob_pos,
                target_readout_vector: readout.clone(),
                require_exact_bf16_zero: Some(true),
                ..Default::default()
            }],
            ..Default::default()
        };
        let b16_pure_in = tmp.path().join("b16_pure.json");
        std::fs::write(
            &b16_pure_in,
            serde_json::to_vec_pretty(&mk_b16(Vec::new())).unwrap(),
        )
        .unwrap();
        let out_pure =
            compile_category_v2_bundle(&b16_pure_in, true, &tmp.path().join("b16_pure_out.json"))
                .unwrap();

        let e2 = vec![{
            let mut r = vec![0.0_f64; d];
            r[2] = 20.0;
            r
        }];
        let b16_e2_in = tmp.path().join("b16_e2.json");
        std::fs::write(
            &b16_e2_in,
            serde_json::to_vec_pretty(&mk_b16(e2)).unwrap(),
        )
        .unwrap();
        let out_e2 =
            compile_category_v2_bundle(&b16_e2_in, true, &tmp.path().join("b16_e2_out.json"))
                .unwrap();

        let e3 = vec![{
            let mut r = vec![0.0_f64; d];
            r[3] = 20.0;
            r
        }];
        let b16_e3_in = tmp.path().join("b16_e3.json");
        std::fs::write(
            &b16_e3_in,
            serde_json::to_vec_pretty(&mk_b16(e3)).unwrap(),
        )
        .unwrap();
        let out_e3 =
            compile_category_v2_bundle(&b16_e3_in, true, &tmp.path().join("b16_e3_out.json"))
                .unwrap();

        let sha_pure = out_pure
            .manifest
            .header
            .as_ref()
            .and_then(|h| h.capture_sha256.as_deref())
            .unwrap();
        let sha_e2 = out_e2
            .manifest
            .header
            .as_ref()
            .and_then(|h| h.capture_sha256.as_deref())
            .unwrap();
        let sha_e3 = out_e3
            .manifest
            .header
            .as_ref()
            .and_then(|h| h.capture_sha256.as_deref())
            .unwrap();
        assert_eq!(sha_pure, sc_rcpt.logical_capture_sha256);
        assert_ne!(sha_e2, sha_pure);
        assert_ne!(sha_e3, sha_e2);
        assert_ne!(sha_e3, sha_pure);

        // 6. `[C7 — topology-free canonical Qwen3 rejects explicit OnePlusOffset]`:
        let mut c7_bad = b9_spec;
        c7_bad.emit_sham_c1_out = None;
        c7_bad.rmsnorm_convention = Some(RmsNormWeightConvention::OnePlusOffset);
        let c7_bad_in = tmp.path().join("c7_bad_in.json");
        std::fs::write(&c7_bad_in, serde_json::to_vec_pretty(&c7_bad).unwrap()).unwrap();
        assert!(
            compile_category_v2_bundle(&c7_bad_in, true, &tmp.path().join("c7_bad_out.json"))
                .is_err(),
            "C7 witness: canonical dense Qwen3 with topology=None MUST reject OnePlusOffset"
        );

        let mut c7_q35_bad = c7_bad;
        c7_q35_bad.model_family = Some("Qwen/Qwen3.5-0.8B-Base".into());
        c7_q35_bad.rmsnorm_convention = Some(RmsNormWeightConvention::DirectWeight);
        let c7_q35_bad_in = tmp.path().join("c7_q35_bad_in.json");
        std::fs::write(
            &c7_q35_bad_in,
            serde_json::to_vec_pretty(&c7_q35_bad).unwrap(),
        )
        .unwrap();
        assert!(
            compile_category_v2_bundle(
                &c7_q35_bad_in,
                true,
                &tmp.path().join("c7_q35_bad_out.json")
            )
            .is_err(),
            "canonical Qwen3.5 with topology=None MUST reject DirectWeight"
        );
    }
}
