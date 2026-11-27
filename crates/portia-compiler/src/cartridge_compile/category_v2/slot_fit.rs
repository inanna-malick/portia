//! Per-obligation readout conditioning, `bf16` SwiGLU diode fitting, deployed `bf16` audits,
//! [`CompiledObligationRecord`], and [`NativeSlotDeltaNorm`] (`cartridge_compile::category_v2::slot_fit`).

use super::spec::{
    default_write_scale, CategorySlotObligationSpec, CategoryV2CompileInputSpec,
    HydratedTopLevelGeometry,
};
use crate::discovery::sibling_cov::{
    extract_strict_pre_divergence_cursors, fit_weighted_sibling_midpoint_covariance,
    SiblingMidpointCovarianceReceipt, SiblingObservationSplit, SiblingPairObservation,
};
use crate::discovery::DownstreamSwigluBlock;
use crate::error::V2CompilerError;
use crate::ir::lowered_plan::SidecarRowMatrices;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use crate::phase_mmu::dc_slots::{compile_bf16_zero_slot, compile_strict_dc_slot};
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
    pub fn edit_frobenius_norm(slot: &CompiledSlotBf16, native_base: Option<Self>) -> f64 {
        match native_base {
            Some(base) => base.frobenius_norm_from(slot),
            None => Self::slot_frobenius_norm(slot),
        }
    }
}

pub(super) fn mean_firing_l2(states: &StateMatrix, slot: &CompiledSlotBf16) -> f64 {
    let down_l2: f64 = slot
        .w_down
        .iter()
        .map(|v| v.to_f64().powi(2))
        .sum::<f64>()
        .sqrt();
    let sum: f64 = (0..states.nrows())
        .map(|r| slot.eval_gate_and_act(states.row(r)).1.abs() * down_l2)
        .sum();
    sum / (states.nrows().max(1) as f64)
}

#[derive(Debug, Clone)]
pub(super) struct SlotPostBf16Audit {
    pub pos_rows_checked: usize,
    pub min_pos_gate_bf16: f64,
    pub min_pos_chordal_cos_bf16: f64,
    pub max_off_gate_bf16: Option<f64>,
    pub max_off_leak_l2_bf16: f64,
    pub post_bf16_forbidden_leak: Option<f64>,
    pub exact_zero_ok: bool,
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
    pub audit: SlotPostBf16Audit,
    pub req_exact_zero: bool,
    pub write_scale: f64,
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
pub(super) fn compile_one_category_slot(
    rule_id: &str,
    slot_offset: usize,
    pos0_mat: Option<&StateMatrix>,
    fit_mat: &StateMatrix,
    off_mat: Option<&StateMatrix>,
    guard_mat: Option<&StateMatrix>,
    unit_dir: &[f64],
    write_scale: f64,
    req_exact_zero: bool,
    q_protected: Option<&OrthonormalSubspace>,
) -> Result<(CompiledSlotBf16, SlotPostBf16Audit), V2CompilerError> {
    let d = fit_mat.hidden_dim();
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
    let mean_res_norm = (0..on_mat.nrows())
        .map(|r| l2_norm(on_mat.row(r)))
        .sum::<f64>()
        / (on_mat.nrows().max(1) as f64);

    let solve_bf16_diode =
        |on_states: &StateMatrix, off_states: &StateMatrix, z_cfg: ExactBf16ZeroConfig| {
            let mut base_cfg =
                V2SolverConfig::for_hidden_dim(d, on_states.nrows(), off_states.nrows());
            base_cfg.g_pos_band = base_cfg.g_pos_band.max(1.25);
            match compile_bf16_zero_slot(
                rule_id,
                slot_offset,
                on_states,
                off_states,
                mean_res_norm.max(1.0),
                &clean_dir,
                write_scale,
                q_protected,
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
                        mean_res_norm.max(1.0),
                        &clean_dir,
                        write_scale,
                        q_protected,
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
            q_protected,
            mean_res_norm.max(1.0),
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
    let (max_off_l2, exact_zero_ok, max_off_g) = if let Some(off) = off_mat {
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
            post_bf16_forbidden_leak,
            exact_zero_ok,
        },
    ))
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
            .filter_map(|a| a.max_off_gate_bf16)
            .fold(f64::NEG_INFINITY, f64::max),
        max_negative_swiglu_leak_l2: audits
            .iter()
            .map(|a| a.max_off_leak_l2_bf16)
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
        for sp in ob_pairs
            .iter()
            .filter(|p| p.split == SiblingObservationSplit::DevGuard)
        {
            if let Some(ref r) = sp.pre_divergence_pos_row {
                ob_guard_rows.push(r.clone());
            }
        }
        let guard_mat = (!ob_guard_rows.is_empty())
            .then(|| StateMatrix::from_rows("guard", &ob_guard_rows))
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
        let (slot, audit) = compile_one_category_slot(
            &ob.obligation_id,
            ord,
            pos0_opt_mat.as_ref(),
            &fit_mat,
            off_mat.as_ref(),
            guard_mat.as_ref(),
            &conditioned_dir,
            write_scale,
            req_exact_zero,
            geom.q_protected.as_ref(),
        )?;
        if !req_exact_zero || !audit.exact_zero_ok {
            exact_zero_all = false;
        }
        let on_cal_mat = match pos0_opt_mat.as_ref() {
            Some(p0) => stack_state_matrices("cal_pos0_fit", p0, &fit_mat)?,
            None => fit_mat.clone(),
        };
        let mean_pos_firing = mean_firing_l2(&on_cal_mat, &slot);
        compiled.push(CompiledObligationRecord {
            obligation: ob.clone(),
            slot,
            conditioned_dir,
            on_cal_mat,
            pos0_opt_mat,
            off_mat,
            extra_off_mat,
            guard_mat,
            audit,
            req_exact_zero,
            write_scale,
            mean_pos_firing,
        });
    }

    Ok((compiled, exact_zero_all))
}
