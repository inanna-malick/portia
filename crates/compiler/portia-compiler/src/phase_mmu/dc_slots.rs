//! Homogeneous DC-Carrier Constant-On SwiGLU Slots for the 7-Bank Phase-Multiplexed MMU,
//! with opt-in Universal Conic Carrier (`pos = 0` safe, `0` mean fallback) and `-100` exact-zero
//! `bf16` reverse-bias (`ExactBf16ZeroConfig`) compilation.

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

#[allow(clippy::too_many_arguments)]
fn solve_single_one_sided_conic_pass(
    rule_name: &str,
    on_cursor_bf16: &StateMatrix,
    pos_floor: f64,
    off_cursor_ceiling: (&StateMatrix, f64),
    q_preserve: Option<&OrthonormalSubspace>,
    config: &V2SolverConfig,
) -> Result<Vec<f64>, V2CompilerError> {
    let n_on = on_cursor_bf16.nrows();
    let d = on_cursor_bf16.hidden_dim();
    let nuis_full = if !config.nuisance_cov_rows.is_empty() && config.gamma_nuisance > 0.0 {
        let m = StateMatrix::from_rows("nuisance_cov_rows", &config.nuisance_cov_rows)?;
        if m.hidden_dim() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "solve_one_sided_conic_gate(nuisance_cov_rows)",
                expected: d,
                actual: m.hidden_dim(),
            });
        }
        Some(m)
    } else {
        None
    };

    let reduced = try_reduce_to_orthonormal_row_space(
        on_cursor_bf16,
        Some(off_cursor_ceiling),
        nuis_full.as_ref(),
        q_preserve,
        config.nullspace_policy,
    )?;

    let (on_eff, (off_eff, neg_ceiling), nuis_eff, p_dim) = match &reduced {
        Some(red) => {
            let (om, oc) = red
                .off_red
                .as_ref()
                .expect("off_cursor_ceiling supplied to subspace reduction");
            (&red.on_red, (om, *oc), red.nuis_red.as_ref(), red.rank())
        }
        None => (
            on_cursor_bf16,
            off_cursor_ceiling,
            nuis_full.as_ref(),
            d,
        ),
    };

    let n_nuis = nuis_eff.map_or(0, StateMatrix::nrows);
    let nuis_scale = if n_nuis > 0 {
        (config.gamma_nuisance / (n_nuis as f64)).sqrt()
    } else {
        0.0
    };
    let q_rank = q_preserve.map_or(0, OrthonormalSubspace::rank);
    let strict_eq_rows = match (&reduced, config.nullspace_policy) {
        (None, NullspacePolicy::StrictZeroCone) => q_rank,
        (Some(_), NullspacePolicy::StrictZeroCone)
        | (_, NullspacePolicy::BoundedSocSlack { .. }) => 0,
    };

    let n_vars = p_dim + n_nuis;
    let mut p_diag = Vec::with_capacity(n_vars);
    p_diag.resize(p_dim, config.lambda_ridge.max(1e-6));
    p_diag.resize(n_vars, 1.0);
    let p_csc = build_diagonal_csc(&p_diag, 1e-15);

    let n_eq = n_nuis + strict_eq_rows;
    let n_neg = off_eff.nrows();
    let n_ineq = n_on + n_neg;
    let n_trust_soc = p_dim + 1;
    let n_slack_soc = match config.nullspace_policy {
        NullspacePolicy::BoundedSocSlack { .. } if q_rank > 0 => q_rank + 1,
        NullspacePolicy::BoundedSocSlack { .. } | NullspacePolicy::StrictZeroCone => 0,
    };

    let ineq0 = n_eq;
    let soc0 = ineq0 + n_ineq;
    let s0 = soc0 + n_trust_soc;
    let total_rows = s0 + n_slack_soc;

    let mut b_vec = vec![0.0_f64; total_rows];
    for i in 0..n_on {
        b_vec[ineq0 + i] = -pos_floor;
    }
    for r in 0..n_neg {
        b_vec[ineq0 + n_on + r] = neg_ceiling;
    }
    b_vec[soc0] = config.trust_radius;
    if let NullspacePolicy::BoundedSocSlack { max_l2_leak } = config.nullspace_policy {
        if q_rank > 0 {
            b_vec[s0] = max_l2_leak;
        }
    }

    let a_csc = build_row_sequential_csc(total_rows, n_vars, 1e-15, |push| {
        if let Some(nm) = nuis_eff {
            for i in 0..n_nuis {
                let row = nm.row(i);
                for (j, &val) in row.iter().enumerate() {
                    push(i, j, nuis_scale * val);
                }
                push(i, p_dim + i, -1.0);
            }
        }
        if strict_eq_rows > 0 {
            let qp = q_preserve.expect("q_rank > 0");
            for k in 0..strict_eq_rows {
                let col = qp.basis_col(k);
                let r_idx = n_nuis + k;
                for (j, &val) in col.iter().enumerate() {
                    push(r_idx, j, val);
                }
            }
        }
        for i in 0..n_on {
            let row = on_eff.row(i);
            let r_idx = ineq0 + i;
            for (j, &val) in row.iter().enumerate() {
                push(r_idx, j, -val);
            }
        }
        for r in 0..n_neg {
            let row = off_eff.row(r);
            let r_idx = ineq0 + n_on + r;
            for (j, &val) in row.iter().enumerate() {
                push(r_idx, j, val);
            }
        }
        for j in 0..p_dim {
            push(soc0 + 1 + j, j, -1.0);
        }
        if n_slack_soc > 0 {
            match &reduced {
                Some(red) => {
                    for (k, qrow) in red.q_slack_red.iter().enumerate() {
                        let r_idx = s0 + 1 + k;
                        for (j, &val) in qrow.iter().enumerate() {
                            push(r_idx, j, -val);
                        }
                    }
                }
                None => {
                    let qp = q_preserve.expect("q_rank > 0");
                    for k in 0..q_rank {
                        let col = qp.basis_col(k);
                        let r_idx = s0 + 1 + k;
                        for (j, &val) in col.iter().enumerate() {
                            push(r_idx, j, -val);
                        }
                    }
                }
            }
        }
    });

    let mut cones = Vec::with_capacity(4);
    if n_eq > 0 {
        cones.push(SupportedConeT::ZeroConeT(n_eq));
    }
    cones.push(SupportedConeT::NonnegativeConeT(n_ineq));
    cones.push(SupportedConeT::SecondOrderConeT(n_trust_soc));
    if n_slack_soc > 0 {
        cones.push(SupportedConeT::SecondOrderConeT(n_slack_soc));
    }

    let q_lin = vec![0.0_f64; n_vars];
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .max_iter(400)
        .tol_gap_abs(1e-8)
        .tol_gap_rel(1e-8)
        .tol_feas(1e-8)
        .build()
        .expect("valid Clarabel SOCP settings");

    let mut solver = DefaultSolver::new(&p_csc, &q_lin, &a_csc, &b_vec, &cones, settings);
    solver.solve();

    let status = solver.solution.status;
    if !matches!(status, SolverStatus::Solved | SolverStatus::AlmostSolved) {
        return Err(V2CompilerError::InfeasibleDiode {
            rule: rule_name.to_string(),
            status: format!("{status:?}"),
            min_pos_gate_bf16: f64::NAN,
            req_min_pos: pos_floor,
            max_neg_gate_bf16: f64::NAN,
            req_max_neg: neg_ceiling,
        });
    }

    let z_sol = &solver.solution.x[0..p_dim];
    let mut w_sol = match &reduced {
        Some(red) => red.lift_to_full(z_sol, d),
        None => z_sol.to_vec(),
    };
    if matches!(config.nullspace_policy, NullspacePolicy::StrictZeroCone) {
        if let Some(qp) = q_preserve {
            w_sol = qp.project_out(&w_sol);
        }
    }
    Ok(w_sol)
}

fn solve_one_sided_conic_gate(
    rule_name: &str,
    on_cursor_bf16: &StateMatrix,
    pos_floor: f64,
    off_cursor_ceiling: (&StateMatrix, f64),
    q_preserve: Option<&OrthonormalSubspace>,
    config: &V2SolverConfig,
) -> Result<Vec<f64>, V2CompilerError> {
    let n_on = on_cursor_bf16.nrows();
    let (neg_mat, neg_ceiling) = off_cursor_ceiling;
    let n_neg = neg_mat.nrows();
    let d = on_cursor_bf16.hidden_dim();

    if n_on <= ACTIVE_SET_INIT_ON_ROWS && n_neg <= ACTIVE_SET_MIN_NEG_ROWS {
        return solve_single_one_sided_conic_pass(
            rule_name,
            on_cursor_bf16,
            pos_floor,
            off_cursor_ceiling,
            q_preserve,
            config,
        );
    }

    let mut pos_in_active = vec![false; n_on];
    let mut active_pos = Vec::with_capacity(ACTIVE_SET_INIT_ON_ROWS + 64);
    if n_on <= ACTIVE_SET_INIT_ON_ROWS {
        pos_in_active.fill(true);
        active_pos.extend(0..n_on);
    } else {
        let last = n_on - 1;
        for k in 0..ACTIVE_SET_INIT_ON_ROWS {
            let idx = k * last / (ACTIVE_SET_INIT_ON_ROWS - 1).max(1);
            if !pos_in_active[idx] {
                pos_in_active[idx] = true;
                active_pos.push(idx);
            }
        }
    }

    let mut neg_in_active = vec![false; n_neg];
    let mut active_neg = Vec::with_capacity(256);
    if n_neg <= ACTIVE_SET_MIN_NEG_ROWS {
        neg_in_active.fill(true);
        active_neg.extend(0..n_neg);
    } else {
        let mut mu_on = on_cursor_bf16.mean_row();
        let mut mu_neg = neg_mat.mean_row();
        if matches!(config.nullspace_policy, NullspacePolicy::StrictZeroCone) {
            if let Some(qp) = q_preserve {
                mu_on = qp.project_out(&mu_on);
                mu_neg = qp.project_out(&mu_neg);
            }
        }
        let u_on = normalize_unit_vec(&mu_on).unwrap_or_else(|| vec![0.0; d]);
        let u_neg = normalize_unit_vec(&mu_neg).unwrap_or_else(|| vec![0.0; d]);
        let probe: Vec<f64> = (0..d).map(|j| 2.0 * u_on[j] - u_neg[j]).collect();
        let mut init_scores: Vec<(f64, usize)> =
            (0..n_neg).map(|r| (dot_f64(neg_mat.row(r), &probe), r)).collect();
        init_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, r) in init_scores.iter().take(64.min(n_neg)) {
            neg_in_active[r] = true;
            active_neg.push(r);
        }
        active_neg.sort_unstable();
    }

    let n_nuis = if config.gamma_nuisance > 0.0 {
        config.nuisance_cov_rows.len()
    } else {
        0
    };
    let max_subspace_rows = ((2 * d) / 3).saturating_sub(n_nuis).max(512);
    let mut last_w: Option<Vec<f64>> = None;

    for _round in 0..40 {
        let mut on_flat = Vec::with_capacity(active_pos.len() * d);
        for &idx in &active_pos {
            on_flat.extend_from_slice(on_cursor_bf16.row(idx));
        }
        let sub_on = StateMatrix::try_new("pos_onesided_active", active_pos.len(), d, on_flat)?;

        let mut neg_flat = Vec::with_capacity(active_neg.len() * d);
        for &r in &active_neg {
            neg_flat.extend_from_slice(neg_mat.row(r));
        }
        let sub_neg = StateMatrix::try_new("neg_onesided_active", active_neg.len(), d, neg_flat)?;

        let w_cand = solve_single_one_sided_conic_pass(
            rule_name,
            &sub_on,
            pos_floor,
            (&sub_neg, neg_ceiling),
            q_preserve,
            config,
        )?;

        let mut violated_pos: Vec<(f64, usize)> = Vec::new();
        for (idx, &is_act) in pos_in_active.iter().enumerate() {
            if !is_act {
                let viol = pos_floor - dot_f64(on_cursor_bf16.row(idx), &w_cand);
                if viol > 1e-8 {
                    violated_pos.push((viol, idx));
                }
            }
        }
        let mut max_active_neg_viol = 0.0_f64;
        let mut active_neg_slacks: Vec<(f64, usize)> = Vec::with_capacity(active_neg.len());
        let mut violated_neg: Vec<(f64, usize)> = Vec::new();
        for (r, &is_act) in neg_in_active.iter().enumerate() {
            let viol = dot_f64(neg_mat.row(r), &w_cand) - neg_ceiling;
            if is_act {
                max_active_neg_viol = max_active_neg_viol.max(viol);
                active_neg_slacks.push((viol, r));
            } else if viol > 1e-8 {
                violated_neg.push((viol, r));
            }
        }

        if violated_pos.is_empty() && violated_neg.is_empty() && max_active_neg_viol <= 1e-6 {
            return Ok(w_cand);
        }
        last_w = Some(w_cand);
        if violated_pos.is_empty() && violated_neg.is_empty() {
            break;
        }

        violated_pos.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        violated_neg.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let add_p = 32.min(violated_pos.len());
        let add_n = 64.min(violated_neg.len());

        if active_pos.len() + active_neg.len() + add_p + add_n > max_subspace_rows
            && active_neg_slacks.len() > 128
        {
            active_neg_slacks.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let max_evict = active_neg_slacks.len() / 2;
            for &(slk, r) in active_neg_slacks.iter().take(max_evict) {
                if slk <= -1.0 {
                    neg_in_active[r] = false;
                }
            }
            active_neg.retain(|&r| neg_in_active[r]);
        }

        for &(_, idx) in violated_pos.iter().take(add_p) {
            pos_in_active[idx] = true;
            active_pos.push(idx);
        }
        active_pos.sort_unstable();
        for &(_, r) in violated_neg.iter().take(add_n) {
            neg_in_active[r] = true;
            active_neg.push(r);
        }
        active_neg.sort_unstable();
    }

    last_w.ok_or_else(|| V2CompilerError::InfeasibleDiode {
        rule: rule_name.to_string(),
        status: "one-sided active-set loop exhausted".to_string(),
        min_pos_gate_bf16: f64::NAN,
        req_min_pos: pos_floor,
        max_neg_gate_bf16: f64::NAN,
        req_max_neg: neg_ceiling,
    })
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

    let wu_f64 = if options.min_positive_gate_margin.is_some() {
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

/// Compile the complete 7-bank Phase-Multiplexed 4-Color `ASID` MMU (`Prefill:Schema`,
/// `Prefill:User`, `Prefill:ToolObs`, `ModePlan:Read`, `ModePayload:Read`, `ModePlan:Result`,
/// `ModePayload:Result`) time-multiplexed into **just 2 physical SwiGLU slots (`widened_slots = 2`)**!
pub fn compile_seven_bank_phase_asid_mmu(
    cfg: &PhaseMmuCompileConfig,
    gqa: &GqaPointerLayer,
    w_u_top_basis: Option<&OrthonormalSubspace>,
    calibration_pre_mlp: &StateMatrix,
    cursor_ref_h: &[f64],
    mean_residual_norm: f64,
    mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
) -> Result<(WireCartridgeManifestJson, JointKvPhaseMmuCodebook), V2CompilerError> {
    if cfg.upstream_mlp_layer >= gqa.layer_idx {
        return Err(V2CompilerError::NonCausalLayerHop {
            rule: "compile_seven_bank_phase_asid_mmu".to_string(),
            upstream: cfg.upstream_mlp_layer,
            downstream: gqa.layer_idx,
        });
    }
    let q_sub = gqa.build_submerged_forbidden_basis(w_u_top_basis, gqa.w_v_proj.nrows())?;
    let codebook = synthesize_joint_kv_4color_codebook(
        gqa,
        &cfg.copy_heads,
        &cfg.distractor_heads,
        cursor_ref_h,
        &q_sub,
    )?;

    let mk_slot = |off: usize, dir: &[f64], scale: f64| {
        compile_dc_carrier_phase_slot(
            off,
            calibration_pre_mlp,
            mean_residual_norm,
            dir,
            cfg.gate_drive,
            scale,
        )
    };
    let manifest = pack_seven_bank_manifest(cfg, &codebook, mode_grammars, mk_slot)?;
    Ok((manifest, codebook))
}

/// Opt-in strict-carrier variant of [`compile_seven_bank_phase_asid_mmu`] certifying positive
/// `bf16` carrier margin across `pos0_pre_mlp ∪ calibration_pre_mlp` with `0` mean fallback.
#[allow(clippy::too_many_arguments)]
pub fn compile_seven_bank_phase_asid_mmu_strict(
    cfg: &PhaseMmuCompileConfig,
    gqa: &GqaPointerLayer,
    w_u_top_basis: Option<&OrthonormalSubspace>,
    pos0_pre_mlp: &StateMatrix,
    calibration_pre_mlp: &StateMatrix,
    guard_pre_mlp: Option<&StateMatrix>,
    q_protected_gate: Option<&OrthonormalSubspace>,
    cursor_ref_h: &[f64],
    mean_residual_norm: f64,
    mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
) -> Result<
    (
        WireCartridgeManifestJson,
        JointKvPhaseMmuCodebook,
        StrictCarrierCertificate,
    ),
    V2CompilerError,
> {
    if cfg.upstream_mlp_layer >= gqa.layer_idx {
        return Err(V2CompilerError::NonCausalLayerHop {
            rule: "compile_seven_bank_phase_asid_mmu_strict".to_string(),
            upstream: cfg.upstream_mlp_layer,
            downstream: gqa.layer_idx,
        });
    }
    let q_sub = gqa.build_submerged_forbidden_basis(w_u_top_basis, gqa.w_v_proj.nrows())?;
    let codebook = synthesize_joint_kv_4color_codebook(
        gqa,
        &cfg.copy_heads,
        &cfg.distractor_heads,
        cursor_ref_h,
        &q_sub,
    )?;
    let cert = solve_universal_conic_carrier(
        "seven_bank_strict_dc_carrier",
        pos0_pre_mlp,
        calibration_pre_mlp,
        guard_pre_mlp,
        q_protected_gate,
    )?;

    let mk_slot = |off: usize, dir: &[f64], scale: f64| {
        compile_strict_dc_slot(
            "seven_bank_strict_dc_slot",
            off,
            pos0_pre_mlp,
            calibration_pre_mlp,
            guard_pre_mlp,
            q_protected_gate,
            mean_residual_norm,
            dir,
            cfg.gate_drive,
            scale,
        )
        .map(|(slot, _)| slot)
    };
    let manifest = pack_seven_bank_manifest(cfg, &codebook, mode_grammars, mk_slot)?;
    Ok((manifest, codebook, cert))
}

fn pack_seven_bank_manifest<F>(
    cfg: &PhaseMmuCompileConfig,
    codebook: &JointKvPhaseMmuCodebook,
    mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    mut mk_slot: F,
) -> Result<WireCartridgeManifestJson, V2CompilerError>
where
    F: FnMut(usize, &[f64], f64) -> Result<CompiledSlotBf16, V2CompilerError>,
{
    let lk = portia_core::LayerIndex::new(cfg.upstream_mlp_layer);
    let base_m = cfg.base_intermediate_size;
    let mut banks: BTreeMap<WireBankKey, LayerMap<Vec<WireSlotEntryJson>>> = BTreeMap::new();

    let mut insert_bank =
        |bank: CartridgeBank, slots: Vec<CompiledSlotBf16>| -> Result<(), V2CompilerError> {
            let entry = WireSlotEntryJson::from_contiguous_slots(&slots, base_m)?;
            banks
                .entry(WireBankKey(bank))
                .or_default()
                .insert(lk, vec![entry]);
            Ok(())
        };

    for (seg_pol, seg_id) in [
        (
            PrefillSegmentKind::Schema,
            PhaseMmuSegment::AuthoritativeSchema,
        ),
        (
            PrefillSegmentKind::User,
            PhaseMmuSegment::UserPresupposition,
        ),
        (
            PrefillSegmentKind::ToolObs,
            PhaseMmuSegment::VerifiedObservation,
        ),
    ] {
        insert_bank(
            CartridgeBank::PrefillSegment(seg_pol),
            vec![mk_slot(
                0,
                &codebook.write_key_tags[seg_id as usize],
                cfg.write_impulse_scale,
            )?],
        )?;
    }

    for (mode, target_seg) in [
        (Mode::Read, PhaseMmuSegment::AuthoritativeSchema),
        (Mode::Result, PhaseMmuSegment::VerifiedObservation),
    ] {
        insert_bank(
            CartridgeBank::ModePlan(mode),
            vec![
                mk_slot(
                    0,
                    &codebook.write_key_tags[PhaseMmuSegment::EphemeralScratchpad as usize],
                    cfg.write_impulse_scale,
                )?,
                mk_slot(
                    1,
                    &codebook.read_query_selectors[target_seg as usize],
                    cfg.read_impulse_scale,
                )?,
            ],
        )?;
        insert_bank(
            CartridgeBank::ModePayload(mode),
            vec![mk_slot(
                0,
                &codebook.read_query_selectors[target_seg as usize],
                cfg.read_impulse_scale,
            )?],
        )?;
    }

    let manifest = WireCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: cfg.model_id.clone(),
            checkpoint_revision: None,
            capture_sha256: None,
        }),
        model_id: Some(cfg.model_id.clone()),
        checkpoint_compatibility: None,
        provenance_record: None,
        base_intermediate_size: base_m,
        widened_slots: 2,
        banks,
        permanent_static: BTreeMap::new(),
        vocab_patches: Vec::new(),
        softcapped_swiglu: None,
        mode_grammars,
        bisimulation_receipt: None,
    };
    manifest.verify_schema_integrity()?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_dc_slot_and_exact_bf16_zero_slot_enforce_pos0_and_subnormal_silence() {
        let d = 8;
        let mut x0 = vec![0.0_f64; d];
        x0[0] = -0.44 * 484.0;
        x0[1] = (1.0_f64 - 0.44 * 0.44).sqrt() * 484.0;
        let pos0 = StateMatrix::from_rows("pos0", &[x0]).expect("pos0");
        let fit = StateMatrix::from_rows(
            "fit",
            &[
                vec![123.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                vec![123.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
            ],
        )
        .expect("fit");
        let mut dir = vec![0.0_f64; d];
        dir[4] = 1.0;

        let (strict_slot, cert) = compile_strict_dc_slot(
            "strict_dc_test",
            0,
            &pos0,
            &fit,
            None,
            None,
            100.0,
            &dir,
            4.0,
            0.25,
        )
        .expect("strict dc slot");
        assert!(cert.worst_pos0_margin_bf16 > 0.0);
        let (g0, a0) = strict_slot.eval_gate_and_act(pos0.row(0));
        assert!(g0 >= 3.9 && a0 > 0.0);

        let on_st = StateMatrix::from_rows(
            "on",
            &[
                vec![10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                vec![10.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
            ],
        )
        .expect("on");
        let off_st = StateMatrix::from_rows(
            "off",
            &[
                vec![-10.0, 48.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                vec![0.0, 12.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
        )
        .expect("off");

        let zero_slot = compile_bf16_zero_slot(
            "bf16_zero_test",
            0,
            &on_st,
            &off_st,
            50.0,
            &dir,
            0.2,
            None,
            &V2SolverConfig::default(),
            ExactBf16ZeroConfig::default(),
        )
        .expect("exact bf16 zero slot");
        let (off_l2, zero_frac, max_g) = eval_deployed_bf16_swiglu_column(
            &off_st,
            &zero_slot.w_gate,
            &zero_slot.w_up,
            &zero_slot.w_down,
        )
        .expect("eval off");
        assert_eq!(off_l2, 0.0);
        assert_eq!(zero_frac, 1.0);
        assert!(max_g <= -100.0);
    }

    #[test]
    fn one_sided_gate_margin_avoids_band_pinch_and_compensates_post_silu_up() {
        let d = 16;
        let mut dir = vec![0.0_f64; d];
        dir[6] = 1.0;

        // Row 0 has 1x causal signal (+12 along e_0); Row 1 has 2.5x causal signal (+30 along e_0).
        // Two-sided band clamps both near +3.2; one-sided margin >= 35 lets Row 1 exceed +80 freely
        // while compensating w_up per row so deployed bf16 write L2 stays matched to target_mag!
        let mut r0 = vec![0.0_f64; d];
        r0[0] = 12.0;
        r0[2] = 4.0;
        let mut r1 = vec![0.0_f64; d];
        r1[0] = 30.0;
        r1[3] = 4.0;
        let on_st = StateMatrix::from_rows("on_onesided", &[r0, r1]).expect("on");

        let mut n0 = vec![0.0_f64; d];
        n0[0] = -12.0;
        n0[1] = 20.0;
        let mut n1 = vec![0.0_f64; d];
        n1[1] = 25.0;
        let off_st = StateMatrix::from_rows("off_onesided", &[n0, n1]).expect("off");

        let ctrl = compile_bf16_zero_slot(
            "ctrl_twosided",
            0,
            &on_st,
            &off_st,
            420.0,
            &dir,
            0.20,
            None,
            &V2SolverConfig::default(),
            ExactBf16ZeroConfig::default(),
        )
        .expect("ctrl slot");
        let (g_ctrl_1, _) = ctrl.eval_gate_and_act(on_st.row(1));
        assert!(g_ctrl_1 < 6.0, "two-sided band pinched g_ctrl_1={g_ctrl_1}");

        let wit = compile_bf16_zero_slot_with_options(
            "wit_onesided",
            0,
            &on_st,
            &off_st,
            420.0,
            &dir,
            0.20,
            None,
            &V2SolverConfig::default(),
            ExactBf16ZeroConfig::default(),
            Bf16ZeroSlotOptions {
                min_positive_gate_margin: Some(35.0),
            },
        )
        .expect("one-sided slot");

        let (g_wit_0, act_wit_0) = wit.eval_gate_and_act(on_st.row(0));
        let (g_wit_1, act_wit_1) = wit.eval_gate_and_act(on_st.row(1));
        assert!(g_wit_0 >= 34.5, "expected g_wit_0 >= 34.5, got {g_wit_0}");
        assert!(
            g_wit_1 > 75.0,
            "expected un-pinched g_wit_1 > 75.0, got {g_wit_1}"
        );
        // Target write mag = 0.20 * 420.0 = 84.0; both rows stay tightly compensated near 84.0!
        assert!(
            (act_wit_0 - 84.0).abs() <= 15.0 && (act_wit_1 - 84.0).abs() <= 15.0,
            "expected post-SiLU compensated acts near 84.0, got ({act_wit_0:.2}, {act_wit_1:.2})"
        );

        let (off_l2, zero_frac, max_g) = eval_deployed_bf16_swiglu_column(
            &off_st,
            &wit.w_gate,
            &wit.w_up,
            &wit.w_down,
        )
        .expect("eval off");
        assert_eq!(off_l2, 0.0);
        assert_eq!(zero_frac, 1.0);
        assert!(max_g <= -100.0);
    }
}
