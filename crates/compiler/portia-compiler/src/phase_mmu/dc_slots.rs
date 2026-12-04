//! Homogeneous DC-Carrier Constant-On SwiGLU Slots for the 9-Bank Phase-Multiplexed MMU,
//! with opt-in Universal Conic Carrier (`pos = 0` safe, `0` mean fallback) and `-100` exact-zero
//! `bf16` reverse-bias (`ExactBf16ZeroConfig`) compilation.

mod one_sided_gate;
use one_sided_gate::solve_one_sided_conic_gate;
mod seven_bank;
pub use seven_bank::{compile_seven_bank_phase_asid_mmu, compile_seven_bank_phase_asid_mmu_strict};

use crate::discovery::gqa_bus::GqaPointerLayer;
use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{
    dot_f64, l2_norm, normalize_unit_vec, quantize_slice_bf16_f64, silu_f64, slice_to_bf16_vec,
    StateMatrix,
};
use crate::phase_mmu::{
    synthesize_joint_kv_4color_codebook, JointKvPhaseMmuCodebook, PhaseMmuCompileConfig,
    PhaseMmuSegment,
};
use crate::solvers::conic::active_set::{ACTIVE_SET_INIT_ON_ROWS, ACTIVE_SET_MIN_NEG_ROWS};
use crate::solvers::conic::carrier::{
    eval_bf16_silu, eval_deployed_bf16_swiglu_column, solve_universal_conic_carrier,
    ExactBf16ZeroConfig, StrictCarrierCertificate, DEFAULT_EXACT_BF16_ZERO_GATE_CEILING,
};
use crate::solvers::conic::qp::solve_conic_linear_vector;
use crate::solvers::conic::subspace::try_reduce_to_orthonormal_row_space;
use crate::solvers::{
    build_diagonal_csc, build_row_sequential_csc, NullspacePolicy, V2SolverConfig,
};
use crate::wire::layer::LayerMap;
use crate::wire::{
    CompiledSlotBf16, WireCartridgeHeader, WireCartridgeManifestJson, WireSlotEntryJson,
};
use clarabel::solver::{
    DefaultSettingsBuilder, DefaultSolver, IPSolver, SolverStatus, SupportedConeT,
};
use half::bf16;
use portia_core::{CartridgeBank, GrammarCartridgeSpec, Mode, PrefillSegmentKind, WireBankKey};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Optional one-sided positive gate halfspace & post-`SiLU` `w_up` compensation options for
/// [`compile_bf16_zero_slot_with_options`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Bf16ZeroSlotOptions {
    /// When `Some(g_pos_min)` (`g_pos_min > 0.0`), replaces the two-sided
    /// `|w_gate · x_on - target| <= band` equality band with a true one-sided Clarabel SOCP
    /// halfspace `w_gate · x_on >= g_pos_min + bf16_pos_pad` (e.g. `+25..+45`), and compensates
    /// `w_up` per-row (`target_mag / SiLU(w_gate_bf16 · x_on[i])`) so post-`SiLU` residual write
    /// L2 matches `impulse_scale * mean_residual_norm` without upper-clamping positive gate margin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_positive_gate_margin: Option<f64>,
    /// Fit `w_up` as a strictly positive universal conic carrier across `on_states ∪ off_states`
    /// (`w_up_bf16 · x > 0` everywhere), eliminating `(-SiLU_trough) * (-w_up) > 0` sign-inversion
    /// false fires when unseen inputs drift into the `[-6, 0)` `SiLU` negative trough.
    #[serde(default)]
    pub universal_positive_w_up_carrier: bool,
}

/// Compile a single Homogeneous DC-Carrier Constant-On SwiGLU slot (`100%` active while its
/// phase bank is mounted, `0.000%` active when unmounted). Preserves legacy SQL v3 defaults.
pub fn compile_dc_carrier_phase_slot(
    slot_offset: usize,
    calibration_pre_mlp: &StateMatrix,
    mean_residual_norm: f64,
    unit_submerged_dir: &[f64],
    gate_drive: f64,
    impulse_scale: f64,
) -> Result<CompiledSlotBf16, V2CompilerError> {
    let mean_x = calibration_pre_mlp.mean_row();
    let u_dc = normalize_unit_vec(&mean_x).ok_or(V2CompilerError::DegenerateProjectedTarget {
        rule: "dc_carrier".to_string(),
        norm: l2_norm(&mean_x),
    })?;
    let c_dc = dot_f64(&mean_x, &u_dc).max(0.25);
    let wg_f64: Vec<f64> = u_dc.iter().map(|&u| (gate_drive / c_dc) * u).collect();
    let denom = (silu_f64(gate_drive) * c_dc).max(0.1);
    let target_mag = impulse_scale * mean_residual_norm;
    let wu_f64: Vec<f64> = u_dc.iter().map(|&u| (target_mag / denom) * u).collect();

    Ok(CompiledSlotBf16 {
        slot_offset,
        w_gate: slice_to_bf16_vec(&wg_f64),
        w_up: slice_to_bf16_vec(&wu_f64),
        w_down: slice_to_bf16_vec(unit_submerged_dir),
    })
}

/// Opt-in strict universal-conic-carrier DC slot compiler (`0` calibration-mean fallback).
/// Guarantees positive `bf16` gate drive across both `pos0_pre_mlp` and `calibration_pre_mlp`
/// inside `q_protected_gate^\perp`, failing closed with [`V2CompilerError::CarrierInfeasible`]
/// if `0 ∈ conv(P_{Q^\perp} (pos0 ∪ fit))`.
#[allow(clippy::too_many_arguments)]
pub fn compile_strict_dc_slot(
    rule_name: &str,
    slot_offset: usize,
    pos0_pre_mlp: &StateMatrix,
    calibration_pre_mlp: &StateMatrix,
    guard_pre_mlp: Option<&StateMatrix>,
    q_protected_gate: Option<&OrthonormalSubspace>,
    mean_residual_norm: f64,
    unit_submerged_dir: &[f64],
    gate_drive: f64,
    impulse_scale: f64,
) -> Result<(CompiledSlotBf16, StrictCarrierCertificate), V2CompilerError> {
    let d = calibration_pre_mlp.hidden_dim();
    if unit_submerged_dir.len() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: "compile_strict_dc_slot(unit_submerged_dir)",
            expected: d,
            actual: unit_submerged_dir.len(),
        });
    }
    if !gate_drive.is_finite() || gate_drive <= 0.0 || !impulse_scale.is_finite() {
        return Err(V2CompilerError::InvalidConfig {
            context: "compile_strict_dc_slot",
            reason: format!(
                "gate_drive ({gate_drive}) must be > 0 and impulse_scale ({impulse_scale}) finite"
            ),
        });
    }

    let cert = solve_universal_conic_carrier(
        rule_name,
        pos0_pre_mlp,
        calibration_pre_mlp,
        guard_pre_mlp,
        q_protected_gate,
    )?;
    let c_min = cert.min_fit_margin_bf16;
    let u_carrier_f64: Vec<f64> = cert
        .unit_carrier_bf16
        .iter()
        .copied()
        .map(|bits| bf16::from_bits(bits).to_f64())
        .collect();

    let gate_scale = gate_drive / c_min;
    let wg_f64: Vec<f64> = u_carrier_f64.iter().map(|&u| gate_scale * u).collect();
    let wg_bf16 = slice_to_bf16_vec(&wg_f64);
    let wg_q_f64: Vec<f64> = wg_bf16.iter().map(|v| v.to_f64()).collect();

    let mut sum_base_act = 0.0_f64;
    let mut total_rows = 0usize;
    for st in [pos0_pre_mlp, calibration_pre_mlp] {
        for r in 0..st.nrows() {
            let xr = quantize_slice_bf16_f64(st.row(r));
            let g = dot_f64(&wg_q_f64, &xr);
            let u_proj = dot_f64(&u_carrier_f64, &xr);
            sum_base_act += silu_f64(g) * u_proj;
            total_rows += 1;
        }
    }
    let mean_base_act = (sum_base_act / (total_rows.max(1) as f64)).max(1e-6);
    let target_mag = impulse_scale * mean_residual_norm;
    let up_scale = target_mag / mean_base_act;
    let wu_f64: Vec<f64> = u_carrier_f64.iter().map(|&u| up_scale * u).collect();

    let slot = CompiledSlotBf16 {
        slot_offset,
        w_gate: wg_bf16,
        w_up: slice_to_bf16_vec(&wu_f64),
        w_down: slice_to_bf16_vec(unit_submerged_dir),
    };
    Ok((slot, cert))
}

/// Compile a 1-slot `SwiGLU` diode with opt-in [`ExactBf16ZeroConfig`] (`z_neg_max <= -100.0`),
/// verifying in exact `bf16` operand precision that off-state rows (`pos = 0`, sibling negatives,
/// and background) underflow `SiLU` below `t = 97.46` to exact `0.0`.
#[allow(clippy::too_many_arguments)]
pub fn compile_bf16_zero_slot(
    rule_name: &str,
    slot_offset: usize,
    on_states: &StateMatrix,
    off_states: &StateMatrix,
    mean_residual_norm: f64,
    unit_submerged_dir: &[f64],
    impulse_scale: f64,
    q_protected_gate: Option<&OrthonormalSubspace>,
    solver_cfg: &V2SolverConfig,
    zero_cfg: ExactBf16ZeroConfig,
) -> Result<CompiledSlotBf16, V2CompilerError> {
    compile_bf16_zero_slot_with_options(
        rule_name,
        slot_offset,
        on_states,
        off_states,
        mean_residual_norm,
        unit_submerged_dir,
        impulse_scale,
        q_protected_gate,
        solver_cfg,
        zero_cfg,
        Bf16ZeroSlotOptions::default(),
    )
}

/// Compile a 1-slot `SwiGLU` diode with [`ExactBf16ZeroConfig`] and optional one-sided positive
/// gate halfspace margin + per-row post-`SiLU` `w_up` compensation ([`Bf16ZeroSlotOptions`]).
#[allow(clippy::too_many_arguments)]
pub fn compile_bf16_zero_slot_with_options(
    rule_name: &str,
    slot_offset: usize,
    on_states: &StateMatrix,
    off_states: &StateMatrix,
    mean_residual_norm: f64,
    unit_submerged_dir: &[f64],
    impulse_scale: f64,
    q_protected_gate: Option<&OrthonormalSubspace>,
    solver_cfg: &V2SolverConfig,
    zero_cfg: ExactBf16ZeroConfig,
    options: Bf16ZeroSlotOptions,
) -> Result<CompiledSlotBf16, V2CompilerError> {
    let d = on_states.hidden_dim();
    if off_states.hidden_dim() != d || unit_submerged_dir.len() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: "compile_bf16_zero_slot",
            expected: d,
            actual: off_states.hidden_dim().min(unit_submerged_dir.len()),
        });
    }
    if !zero_cfg.z_neg_max.is_finite() {
        return Err(V2CompilerError::NonFiniteValue {
            context: "compile_bf16_zero_slot(z_neg_max)",
        });
    }
    if zero_cfg.require_exact_bf16_zero && zero_cfg.z_neg_max > DEFAULT_EXACT_BF16_ZERO_GATE_CEILING
    {
        return Err(V2CompilerError::InvalidConfig {
            context: "compile_bf16_zero_slot",
            reason: format!(
                "require_exact_bf16_zero requires z_neg_max <= {DEFAULT_EXACT_BF16_ZERO_GATE_CEILING:.1} (below -97.46 bf16 subnormal floor), got {}",
                zero_cfg.z_neg_max
            ),
        });
    }
    if let Some(g_min) = options.min_positive_gate_margin {
        if !g_min.is_finite() || g_min <= 0.0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "compile_bf16_zero_slot_with_options(min_positive_gate_margin)",
                reason: format!("min_positive_gate_margin must be finite and > 0.0, got {g_min}"),
            });
        }
    }

    let on_bf16 = on_states.quantize_bf16();
    let off_bf16 = off_states.quantize_bf16();
    let n_on = on_bf16.nrows();

    let mut gate_cfg = solver_cfg.clone();
    gate_cfg.g_neg_ceiling = zero_cfg.z_neg_max;
    gate_cfg.bf16_neg_pad = solver_cfg.bf16_neg_pad.max(1.5);
    let min_off_norm = (0..off_bf16.nrows())
        .map(|r| l2_norm(off_bf16.row(r)))
        .fold(f64::INFINITY, f64::min)
        .max(1e-3);
    let min_on_norm = (0..n_on)
        .map(|r| l2_norm(on_bf16.row(r)))
        .fold(f64::INFINITY, f64::min)
        .max(1e-3);
    let neg_bound = gate_cfg.g_neg_ceiling - gate_cfg.bf16_neg_pad;

    let (wg_f64, req_min_pos) = if let Some(g_pos_min) = options.min_positive_gate_margin {
        let bf16_pos_pad = 0.75_f64.max(0.02 * g_pos_min);
        let pos_floor = g_pos_min + bf16_pos_pad;
        let span_needed = (pos_floor - neg_bound).abs() / min_off_norm.min(min_on_norm);
        gate_cfg.trust_radius = solver_cfg.trust_radius.max(6.0 * span_needed + 64.0);
        let wg = solve_one_sided_conic_gate(
            rule_name,
            &on_bf16,
            pos_floor,
            (&off_bf16, neg_bound),
            q_protected_gate,
            &gate_cfg,
        )?;
        (wg, (g_pos_min - 0.5).max(0.5))
    } else {
        let span_needed = (gate_cfg.g_pos_target - neg_bound).abs() / min_off_norm;
        gate_cfg.trust_radius = solver_cfg.trust_radius.max(4.0 * span_needed + 32.0);
        let gate_targets = vec![gate_cfg.g_pos_target; n_on];
        let gate_bands = vec![gate_cfg.g_pos_band; n_on];
        let wg = solve_conic_linear_vector(
            rule_name,
            &on_bf16,
            &gate_targets,
            &gate_bands,
            Some((&off_bf16, neg_bound)),
            q_protected_gate,
            &gate_cfg,
        )?;
        let req = (gate_cfg.g_pos_target - gate_cfg.g_pos_band - 0.25).max(0.5);
        (wg, req)
    };

    let wg_bf16 = slice_to_bf16_vec(&wg_f64);
    let target_mag = impulse_scale * mean_residual_norm;

    let wu_f64 = if options.universal_positive_w_up_carrier {
        let cert = solve_universal_conic_carrier(
            &format!("{rule_name}:up_universal"),
            &on_bf16,
            &off_bf16,
            None,
            q_protected_gate,
        )?;
        let u_carrier_f64: Vec<f64> = cert
            .unit_carrier_bf16
            .iter()
            .copied()
            .map(|bits| bf16::from_bits(bits).to_f64())
            .collect();
        let mut sum_base_act = 0.0_f64;
        for r in 0..n_on {
            let g_sum: f32 = on_states
                .row(r)
                .iter()
                .zip(wg_bf16.iter())
                .map(|(&xj, &wj)| bf16::from_f64(xj).to_f32() * wj.to_f32())
                .sum();
            let s_f = eval_bf16_silu(bf16::from_f32(g_sum)).to_f64().max(0.25);
            let u_proj = dot_f64(&u_carrier_f64, on_bf16.row(r)).max(1e-6);
            sum_base_act += s_f * u_proj;
        }
        let mean_base_act = (sum_base_act / (n_on.max(1) as f64)).max(1e-6);
        let up_scale = target_mag / mean_base_act;
        u_carrier_f64.iter().map(|&u| up_scale * u).collect()
    } else if options.min_positive_gate_margin.is_some() {
        // Compensate `w_up` against the exact deployed `bf16` post-`SiLU` gate on each positive row
        // so `SiLU(w_gate_bf16 · x_i) * (w_up_bf16 · x_i) ≈ target_mag` without upper-clamping `g_i`.
        let mut row_gates_bf16 = Vec::with_capacity(n_on);
        let mut row_silus = Vec::with_capacity(n_on);
        for r in 0..n_on {
            let g_sum: f32 = on_states
                .row(r)
                .iter()
                .zip(wg_bf16.iter())
                .map(|(&xj, &wj)| bf16::from_f64(xj).to_f32() * wj.to_f32())
                .sum();
            let g_b = bf16::from_f32(g_sum);
            let s_f = eval_bf16_silu(g_b).to_f64().max(0.25);
            row_gates_bf16.push(g_b.to_f64());
            row_silus.push(s_f);
        }
        let up_targets: Vec<f64> = row_silus.iter().map(|&s| target_mag / s).collect();
        let max_up_t = up_targets.iter().copied().fold(0.0_f64, f64::max);
        let min_up_t = up_targets.iter().copied().fold(f64::INFINITY, f64::min);
        let mut up_cfg = gate_cfg.clone();
        up_cfg.trust_radius = gate_cfg
            .trust_radius
            .max(8.0 * (max_up_t / min_on_norm) + 32.0);

        let up_bands_tight: Vec<f64> = up_targets
            .iter()
            .map(|&t| (0.12 * t.abs()).max(0.08))
            .collect();
        let up_bands_wide: Vec<f64> = up_targets
            .iter()
            .map(|&t| (0.35 * t.abs()).max(0.16))
            .collect();

        let cand_up = solve_conic_linear_vector(
            &format!("{rule_name}:up"),
            &on_bf16,
            &up_targets,
            &up_bands_tight,
            None,
            q_protected_gate,
            &up_cfg,
        )
        .or_else(|_| {
            solve_conic_linear_vector(
                &format!("{rule_name}:up_wide"),
                &on_bf16,
                &up_targets,
                &up_bands_wide,
                None,
                q_protected_gate,
                &up_cfg,
            )
        });

        let valid_cand = match cand_up {
            Ok(wu) => {
                let min_p = on_bf16
                    .matvec(&wu)?
                    .into_iter()
                    .fold(f64::INFINITY, f64::min);
                (min_p.is_finite() && min_p > 0.05 * min_up_t.max(1e-3)).then_some(wu)
            }
            Err(_) => None,
        };
        if let Some(wu) = valid_cand {
            wu
        } else {
            // Exact mean post-`SiLU` carrier fallback: `mean_i [SiLU(g_i) * (scale * g_i)] == target_mag`.
            let mean_g_silu = (row_gates_bf16
                .iter()
                .zip(row_silus.iter())
                .map(|(&g, &s)| g * s)
                .sum::<f64>()
                / (n_on.max(1) as f64))
                .max(0.25);
            let scale_up = target_mag / mean_g_silu;
            wg_f64.iter().map(|&v| v * scale_up).collect()
        }
    } else {
        let target_up = target_mag / silu_f64(gate_cfg.g_pos_target).max(0.25);
        let up_targets = vec![target_up; n_on];
        let up_bands = vec![(0.10 * target_up.abs()).max(0.08); n_on];
        let mut wu = solve_conic_linear_vector(
            &format!("{rule_name}:up"),
            &on_bf16,
            &up_targets,
            &up_bands,
            None,
            q_protected_gate,
            &gate_cfg,
        )?;
        let min_up_proj = on_bf16
            .matvec(&wu)?
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        if !min_up_proj.is_finite() || min_up_proj <= 0.05 * target_up.max(1e-3) {
            let gp_pre = on_bf16.matvec(&wg_f64)?;
            let mean_g_silu = (gp_pre
                .iter()
                .map(|&g| g * silu_f64(g).max(0.25))
                .sum::<f64>()
                / (n_on.max(1) as f64))
                .max(0.25);
            let scale_up = target_mag / mean_g_silu;
            wu = wg_f64.iter().map(|&v| v * scale_up).collect();
        }
        wu
    };

    let slot = CompiledSlotBf16 {
        slot_offset,
        w_gate: wg_bf16,
        w_up: slice_to_bf16_vec(&wu_f64),
        w_down: slice_to_bf16_vec(unit_submerged_dir),
    };

    if options.universal_positive_w_up_carrier {
        for (ctx_mat, st) in [("on_states", on_states), ("off_states", off_states)] {
            for r in 0..st.nrows() {
                let u_sum: f32 = st
                    .row(r)
                    .iter()
                    .zip(slot.w_up.iter())
                    .map(|(&xj, &wj)| bf16::from_f64(xj).to_f32() * wj.to_f32())
                    .sum();
                let u_b = bf16::from_f32(u_sum).to_f64();
                if !u_b.is_finite() || u_b <= 0.0 {
                    return Err(V2CompilerError::CarrierInfeasible {
                        context: format!("{rule_name}:universal_w_up({ctx_mat}[{r}])"),
                        hull_residual_l2: 0.0,
                        min_margin: u_b,
                    });
                }
            }
        }
    }

    let min_pos_gate = {
        let wg_q: Vec<f64> = slot.w_gate.iter().map(|v| v.to_f64()).collect();
        let gp = on_bf16.matvec(&wg_q)?;
        gp.iter().copied().fold(f64::INFINITY, f64::min)
    };
    let (max_off_l2, exact_zero_frac, max_neg_gate) =
        eval_deployed_bf16_swiglu_column(off_states, &slot.w_gate, &slot.w_up, &slot.w_down)?;
    let zero_violated =
        zero_cfg.require_exact_bf16_zero && (exact_zero_frac < 1.0 || max_off_l2 > 0.0);

    if min_pos_gate < req_min_pos || max_neg_gate > zero_cfg.z_neg_max + 0.5 || zero_violated {
        return Err(V2CompilerError::InfeasibleDiode {
            rule: rule_name.to_string(),
            status: format!(
                "post-bf16 exact-zero verification failed (exact_zero_frac={exact_zero_frac:.4}, max_off_l2={max_off_l2:.3e})"
            ),
            min_pos_gate_bf16: min_pos_gate,
            req_min_pos,
            max_neg_gate_bf16: max_neg_gate,
            req_max_neg: zero_cfg.z_neg_max,
        });
    }
    Ok(slot)
}

#[cfg(test)]
mod tests;
