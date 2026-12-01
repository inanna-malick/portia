//! Co-mounted same-mode unimodal sub-cone solver for `OrientTrunk` (`solvers::swiglu::sibling_subcones`).
//!
//! When $K \ge 2$ unimodal `Locus` obligations share the same `Mode` on `OrientTrunk` (e.g.
//! `R0_chitchat_ask` vs `R6_ask_ambiguous_candidates` across an XOR parity square, or the 5-subcone
//! `Mode::Read` union `R3a..R9`), leaving sibling same-mode rows unconstrained on `w_gate` while
//! flooring `w_up >= +0.50` creates three bilinear SwiGLU failure modes:
//! 1. **Negative `SiLU` trough cancellation:** `w_gate · x_sib ≈ -1.28` (`SiLU(-1.28) = -0.2785`)
//!    multiplied by `u >= +0.50` produces negative activation that fights the owning sub-cone's diode.
//! 2. **Wrong-frame double-firing over-rotation:** `w_gate · x_sib > +3.2` causes multiple diodes
//!    with distinct `StiefelChordalFrame` radial bases ($\overline{\mathbf{h}}_{R_0} \neq \overline{\mathbf{h}}_{R_6}$)
//!    to fire simultaneously, distorting $\|\mathbf{h} + \Delta\mathbf{h}\|_2$ and over-rotating past $\frac{\pi}{2}$.
//! 3. **Antipodal `w_up` conflict:** forcing `w_up · x_sib >= +0.50` conflicts with whitening and
//!    nullspace preservation on non-convex / antipodal XOR sub-cones.
//!
//! This module implements a two-tier exact conic law:
//! - **Tier 1 (Exact Unimodal Reverse-Bias):** Whenever sibling same-mode rows are linearly
//!   separable from `on_cursor` within `trust_radius`, they are reverse-biased alongside `off_cursor`
//!   (`w_gate · x <= g_neg_ceiling - bf16_neg_pad`, `SiLU <= -0.0027`) with **zero** cross-subcone
//!   `w_up` floor, so at any state $\mathbf{x}$ only the matching unimodal rule's diode fires.
//! - **Tier 2 (L1 Soft-Margin Partition + Non-Trough Safe Band):** If a subset of same-mode sibling
//!   rows overlaps `conv(on_cursor)`, an exact $\ell_1$-slack SOCP partitions `sib_bf16` into
//!   reverse-biased disjoint rows (`<= neg_bound`) and overlapping rows bounded strictly outside
//!   both the `[-6.0, -0.15]` `SiLU` negative trough and `> g_pos_target + g_pos_band` runaway.

use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, quantize_slice_bf16_f64, StateMatrix};
use crate::solvers::conic::qp::solve_conic_linear_vector;
use crate::solvers::{
    build_diagonal_csc, build_row_sequential_csc, NullspacePolicy, V2SolverConfig,
};
use clarabel::solver::{
    DefaultSettingsBuilder, DefaultSolver, IPSolver, SolverStatus, SupportedConeT,
};

pub(crate) struct SiblingSubconeFit {
    pub w_gate_q: Vec<f64>,
    pub w_up_rad_q: Vec<f64>,
    pub gp_on: Vec<f64>,
    pub min_gp: f64,
    pub max_gn_enforced: f64,
}

#[derive(Clone, Copy, Debug)]
enum SiblingGateBand {
    NegativeTail,
    ActiveRange,
}

impl SiblingGateBand {
    fn accepts(self, quantized_gate: f64, high: f64) -> bool {
        quantized_gate.is_finite() && match self {
            Self::NegativeTail => quantized_gate <= -4.0,
            Self::ActiveRange => (-0.15..=high).contains(&quantized_gate),
        }
    }
}

fn l2_dist_sq(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum()
}

fn eval_min_on_gate(
    on_bf16: &StateMatrix,
    extra_on_bf16: Option<&StateMatrix>,
    w_gate_q: &[f64],
) -> Result<(Vec<f64>, f64), V2CompilerError> {
    let gp = on_bf16.matvec(w_gate_q)?;
    let mut min_gp = gp.iter().copied().fold(f64::INFINITY, f64::min);
    if let Some(ext) = extra_on_bf16 {
        for g in ext.matvec(w_gate_q)? {
            min_gp = min_gp.min(g);
        }
    }
    Ok((gp, min_gp))
}

#[allow(clippy::too_many_arguments)]
fn solve_soft_l1_sibling_probe(
    on_bf16: &StateMatrix,
    extra_on_bf16: Option<&StateMatrix>,
    off_bf16: &StateMatrix,
    sib_bf16: &StateMatrix,
    w_hard_fallback: &[f64],
    neg_bound: f64,
    q_preserve: Option<&OrthonormalSubspace>,
    config: &V2SolverConfig,
) -> Result<Vec<f64>, V2CompilerError> {
    let d = on_bf16.hidden_dim();
    let on_all = match extra_on_bf16 {
        Some(ext) if ext.nrows() > 0 => StateMatrix::vstack("soft_on_all", &[on_bf16, ext])?,
        _ => on_bf16.clone(),
    };
    let sub_off;
    let off_eff: &StateMatrix = if off_bf16.nrows() > 256 {
        let mut scores: Vec<(f64, usize)> = (0..off_bf16.nrows())
            .map(|r| (dot_f64(off_bf16.row(r), w_hard_fallback), r))
            .collect();
        scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scores.truncate(256);
        scores.sort_unstable_by_key(|&(_, r)| r);
        let rows: Vec<Vec<f64>> = scores
            .into_iter()
            .map(|(_, r)| off_bf16.row(r).to_vec())
            .collect();
        sub_off = StateMatrix::from_rows("soft_off_top", &rows)?;
        &sub_off
    } else {
        off_bf16
    };

    let n_on = on_all.nrows();
    let n_off = off_eff.nrows();
    let n_sib = sib_bf16.nrows();
    let q_rank = q_preserve.map_or(0, OrthonormalSubspace::rank);
    let strict_eq = match config.nullspace_policy {
        NullspacePolicy::StrictZeroCone => q_rank,
        NullspacePolicy::BoundedSocSlack { .. } => 0,
    };
    let slack_soc = match config.nullspace_policy {
        NullspacePolicy::BoundedSocSlack { .. } if q_rank > 0 => q_rank + 1,
        NullspacePolicy::BoundedSocSlack { .. } | NullspacePolicy::StrictZeroCone => 0,
    };

    let off_e = d;
    let off_xi = d + n_on;
    let n_vars = off_xi + n_sib;

    let mut p_diag = vec![config.lambda_ridge; d];
    p_diag.resize(off_xi, 1200.0);
    p_diag.resize(n_vars, 1e-6);
    let p_csc = build_diagonal_csc(&p_diag, 1e-15);

    let mut q_lin = vec![0.0_f64; n_vars];
    q_lin[off_xi..n_vars].fill(50.0);

    let n_eq = n_on + strict_eq;
    let n_ineq = 2 * n_on + n_off + 2 * n_sib;
    let n_trust_soc = d + 1;
    let ineq0 = n_eq;
    let soc0 = ineq0 + n_ineq;
    let s0 = soc0 + n_trust_soc;
    let total_rows = s0 + slack_soc;

    let mut b_vec = vec![0.0_f64; total_rows];
    b_vec[..n_on].fill(config.g_pos_target);
    for i in 0..n_on {
        b_vec[ineq0 + i] = config.g_pos_band;
        b_vec[ineq0 + n_on + i] = config.g_pos_band;
    }
    let off_ineq_start = ineq0 + 2 * n_on;
    for r in 0..n_off {
        b_vec[off_ineq_start + r] = neg_bound;
    }
    let sib_ineq_start = off_ineq_start + n_off;
    for s in 0..n_sib {
        b_vec[sib_ineq_start + s] = neg_bound;
    }
    b_vec[soc0] = config.trust_radius;
    if let NullspacePolicy::BoundedSocSlack { max_l2_leak } = config.nullspace_policy {
        if q_rank > 0 {
            b_vec[s0] = max_l2_leak;
        }
    }

    let a_csc = build_row_sequential_csc(total_rows, n_vars, 1e-15, |push| {
        for i in 0..n_on {
            for (j, &v) in on_all.row(i).iter().enumerate() {
                push(i, j, v);
            }
            push(i, off_e + i, -1.0);
        }
        if strict_eq > 0 {
            let qp = q_preserve.expect("q_rank > 0");
            for k in 0..strict_eq {
                for (j, &v) in qp.basis_col(k).iter().enumerate() {
                    push(n_on + k, j, v);
                }
            }
        }
        for i in 0..n_on {
            push(ineq0 + i, off_e + i, 1.0);
        }
        for i in 0..n_on {
            push(ineq0 + n_on + i, off_e + i, -1.0);
        }
        for r in 0..n_off {
            for (j, &v) in off_eff.row(r).iter().enumerate() {
                push(off_ineq_start + r, j, v);
            }
        }
        for s in 0..n_sib {
            for (j, &v) in sib_bf16.row(s).iter().enumerate() {
                push(sib_ineq_start + s, j, v);
            }
            push(sib_ineq_start + s, off_xi + s, -1.0);
        }
        let xi_nonneg_start = sib_ineq_start + n_sib;
        for s in 0..n_sib {
            push(xi_nonneg_start + s, off_xi + s, -1.0);
        }
        for j in 0..d {
            push(soc0 + 1 + j, j, -1.0);
        }
        if slack_soc > 0 {
            let qp = q_preserve.expect("q_rank > 0");
            for k in 0..q_rank {
                for (j, &v) in qp.basis_col(k).iter().enumerate() {
                    push(s0 + 1 + k, j, -v);
                }
            }
        }
    });

    let mut cones = vec![
        SupportedConeT::ZeroConeT(n_eq),
        SupportedConeT::NonnegativeConeT(n_ineq),
        SupportedConeT::SecondOrderConeT(n_trust_soc),
    ];
    if slack_soc > 0 {
        cones.push(SupportedConeT::SecondOrderConeT(slack_soc));
    }
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .max_iter(300)
        .tol_gap_abs(1e-7)
        .tol_gap_rel(1e-7)
        .tol_feas(1e-7)
        .build()
        .expect("valid Clarabel settings");
    let mut solver = DefaultSolver::new(&p_csc, &q_lin, &a_csc, &b_vec, &cones, settings);
    solver.solve();
    if matches!(
        solver.solution.status,
        SolverStatus::Solved | SolverStatus::AlmostSolved
    ) {
        Ok(solver.solution.x[..d].to_vec())
    } else {
        Ok(w_hard_fallback.to_vec())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_unipolar_with_sibling_subcones(
    rule_name: &str,
    on_bf16: &StateMatrix,
    extra_on_bf16: Option<&StateMatrix>,
    off_bf16: &StateMatrix,
    sib_bf16: &StateMatrix,
    q_preserve_gate: Option<&OrthonormalSubspace>,
    config: &V2SolverConfig,
) -> Result<SiblingSubconeFit, V2CompilerError> {
    let n_on = on_bf16.nrows();
    let neg_bound = config.g_neg_ceiling - config.bf16_neg_pad;
    let req_min_pos = (config.g_pos_target - config.g_pos_band - 0.25).max(0.5);
    let gate_targets = vec![config.g_pos_target; n_on];
    let gate_bands = vec![config.g_pos_band; n_on];
    let rad_targets = vec![1.0_f64; n_on];
    let rad_bands = vec![0.18_f64; n_on];

    // Tier 1: Fast Cauchy-Schwarz pre-check + exact reverse-bias across all sibling sub-cones.
    let min_sep_dist = ((req_min_pos - neg_bound) / (config.trust_radius.max(1.0) + 1.0)).max(0.0);
    let min_sep_sq = min_sep_dist * min_sep_dist;
    let all_cauchy_separable = (0..sib_bf16.nrows()).all(|s| {
        let xs = sib_bf16.row(s);
        (0..n_on).all(|p| l2_dist_sq(xs, on_bf16.row(p)) >= min_sep_sq)
    });

    if all_cauchy_separable {
        let all_off = StateMatrix::vstack("off_plus_same_mode_sib", &[off_bf16, sib_bf16])?;
        if let Ok(w_gate_f64) = solve_conic_linear_vector(
            rule_name,
            on_bf16,
            &gate_targets,
            &gate_bands,
            Some((&all_off, neg_bound)),
            q_preserve_gate,
            config,
        ) {
            let w_gate_q = quantize_slice_bf16_f64(&w_gate_f64);
            let (gp_on, min_gp) = eval_min_on_gate(on_bf16, extra_on_bf16, &w_gate_q)?;
            let gn_all = all_off.matvec(&w_gate_q)?;
            let max_gn = gn_all.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if min_gp >= req_min_pos && max_gn <= config.g_neg_ceiling + 1e-3 {
                let w_up_f64 = solve_conic_linear_vector(
                    rule_name,
                    on_bf16,
                    &rad_targets,
                    &rad_bands,
                    None,
                    q_preserve_gate,
                    config,
                )?;
                return Ok(SiblingSubconeFit {
                    w_gate_q,
                    w_up_rad_q: quantize_slice_bf16_f64(&w_up_f64),
                    gp_on,
                    min_gp,
                    max_gn_enforced: max_gn,
                });
            }
        }
    }

    // Tier 2: Verify hard cross-mode/background feasibility first, then partition overlapping
    // same-mode sibling rows via an L1 soft-margin probe and clamp them into safe non-trough bands.
    let w_hard_f64 = solve_conic_linear_vector(
        rule_name,
        on_bf16,
        &gate_targets,
        &gate_bands,
        Some((off_bf16, neg_bound)),
        q_preserve_gate,
        config,
    )?;

    let w_soft = solve_soft_l1_sibling_probe(
        on_bf16,
        extra_on_bf16,
        off_bf16,
        sib_bf16,
        &w_hard_f64,
        neg_bound,
        q_preserve_gate,
        config,
    )?;
    let g_soft = sib_bf16.matvec(&w_soft)?;
    let g_hi = config.g_pos_target + config.g_pos_band;

    let mut sep_rows: Vec<Vec<f64>> = Vec::new();
    let mut gate_witnesses = Vec::new();
    let mut ov_gate_targets = gate_targets.clone();
    let mut ov_gate_bands = gate_bands.clone();
    let mut ov_up_rows: Vec<Vec<f64>> = Vec::new();
    let mut ov_up_targets = rad_targets.clone();
    let mut ov_up_bands = rad_bands.clone();

    for (s, &gs) in g_soft.iter().enumerate() {
        if gs <= neg_bound + 0.08 {
            sep_rows.push(sib_bf16.row(s).to_vec());
        } else if gs <= -4.20 {
            // Already below the `[-3.5, -0.35]` SiLU negative trough (`SiLU(-4.2) = -0.062`):
            // keep inside `[neg_bound - 0.5, -4.15]` instead of yanking up to `+0.14`.
            let lo = neg_bound - 0.50;
            let hi = -4.15;
            gate_witnesses.push((s, SiblingGateBand::NegativeTail));
            ov_gate_targets.push(0.5 * (lo + hi));
            ov_gate_bands.push(0.5 * (hi - lo));
        } else if gs <= 0.15 {
            gate_witnesses.push((s, SiblingGateBand::ActiveRange));
            ov_gate_targets.push(0.14);
            ov_gate_bands.push(0.10);
        } else {
            let lo = (gs - 0.12).clamp(0.10, (g_hi - 0.20).max(0.12));
            gate_witnesses.push((s, SiblingGateBand::ActiveRange));
            ov_gate_targets.push(0.5 * (lo + g_hi));
            ov_gate_bands.push(0.5 * (g_hi - lo).max(0.10));
            ov_up_rows.push(sib_bf16.row(s).to_vec());
            ov_up_targets.push(0.60);
            ov_up_bands.push(0.56);
        }
    }

    let eff_off = if sep_rows.is_empty() {
        off_bf16.clone()
    } else {
        let sep_mat = StateMatrix::from_rows("sib_separable_off", &sep_rows)?;
        StateMatrix::vstack("off_plus_sep_sib", &[off_bf16, &sep_mat])?
    };
    let eff_on_gate = if gate_witnesses.is_empty() {
        on_bf16.clone()
    } else {
        let rows = gate_witnesses.iter().map(|&(index, _)| sib_bf16.row(index).to_vec()).collect::<Vec<_>>();
        let ov_mat = StateMatrix::from_rows("sib_overlap_gate", &rows)?;
        StateMatrix::vstack("on_plus_ov_gate", &[on_bf16, &ov_mat])?
    };

    // Disable `gamma_within_cov` when heterogeneous safe-band targets are appended, and keep
    // `extra_on_cursor_rows` enforced by appending them directly when `ov_gate_rows` is non-empty.
    let mut gate_cfg = config.clone();
    if !gate_witnesses.is_empty() {
        gate_cfg.gamma_within_cov = 0.0;
    }
    if let Some(ext) = extra_on_bf16.filter(|_| !gate_witnesses.is_empty()) {
        let mut ext_rows = Vec::with_capacity(ext.nrows());
        for r in 0..ext.nrows() {
            ext_rows.push(ext.row(r).to_vec());
            ov_gate_targets.push(config.g_pos_target);
            ov_gate_bands.push(config.g_pos_band);
        }
        let ext_mat = StateMatrix::from_rows("ext_on_gate", &ext_rows)?;
        let full_on = StateMatrix::vstack("full_on_plus_ov_gate", &[&eff_on_gate, &ext_mat])?;
        gate_cfg.extra_on_cursor_rows.clear();
        let w_gate_f64 = solve_conic_linear_vector(
            rule_name,
            &full_on,
            &ov_gate_targets,
            &ov_gate_bands,
            Some((&eff_off, neg_bound)),
            q_preserve_gate,
            &gate_cfg,
        )?;
        return finalize_tier2_fit(
            rule_name,
            on_bf16,
            extra_on_bf16,
            &eff_off,
            sib_bf16,
            &gate_witnesses,
            &ov_up_rows,
            &ov_up_targets,
            &ov_up_bands,
            &w_gate_f64,
            req_min_pos,
            q_preserve_gate,
            config,
        );
    }

    let w_gate_f64 = solve_conic_linear_vector(
        rule_name,
        &eff_on_gate,
        &ov_gate_targets,
        &ov_gate_bands,
        Some((&eff_off, neg_bound)),
        q_preserve_gate,
        &gate_cfg,
    )?;
    finalize_tier2_fit(
        rule_name,
        on_bf16,
        extra_on_bf16,
        &eff_off,
        sib_bf16,
        &gate_witnesses,
        &ov_up_rows,
        &ov_up_targets,
        &ov_up_bands,
        &w_gate_f64,
        req_min_pos,
        q_preserve_gate,
        config,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_tier2_fit(
    rule_name: &str,
    on_bf16: &StateMatrix,
    extra_on_bf16: Option<&StateMatrix>,
    eff_off: &StateMatrix,
    siblings: &StateMatrix,
    gate_witnesses: &[(usize, SiblingGateBand)],
    ov_up_rows: &[Vec<f64>],
    ov_up_targets: &[f64],
    ov_up_bands: &[f64],
    w_gate_f64: &[f64],
    req_min_pos: f64,
    q_preserve_gate: Option<&OrthonormalSubspace>,
    config: &V2SolverConfig,
) -> Result<SiblingSubconeFit, V2CompilerError> {
    let w_gate_q = quantize_slice_bf16_f64(w_gate_f64);
    let (gp_on, min_gp) = eval_min_on_gate(on_bf16, extra_on_bf16, &w_gate_q)?;
    let gn = eff_off.matvec(&w_gate_q)?;
    let max_gn = gn.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if min_gp < req_min_pos || max_gn > config.g_neg_ceiling + 1e-3 {
        return Err(V2CompilerError::InfeasibleDiode {
            rule: rule_name.to_string(),
            status: "post-bf16 Tier-2 sibling sub-cone verification failed".to_string(),
            min_pos_gate_bf16: min_gp,
            req_min_pos,
            max_neg_gate_bf16: max_gn,
            req_max_neg: config.g_neg_ceiling,
        });
    }
    let g_hi_ceil = config.g_pos_target + config.g_pos_band + 0.35;
    for &(row, band) in gate_witnesses {
        let g = dot_f64(siblings.row(row), &w_gate_q);
        if !band.accepts(g, g_hi_ceil) {
            return Err(V2CompilerError::InfeasibleDiode {
                rule: rule_name.to_string(),
                status: format!(
                    "overlapping same-mode sibling {row} gate {g:.3} escaped its {band:?} safe band"
                ),
                min_pos_gate_bf16: min_gp,
                req_min_pos,
                max_neg_gate_bf16: max_gn,
                req_max_neg: config.g_neg_ceiling,
            });
        }
    }

    let w_up_f64 = if ov_up_rows.is_empty() {
        let n_on = on_bf16.nrows();
        solve_conic_linear_vector(
            rule_name,
            on_bf16,
            &vec![1.0_f64; n_on],
            &vec![0.18_f64; n_on],
            None,
            q_preserve_gate,
            config,
        )?
    } else {
        let ov_up_mat = StateMatrix::from_rows("sib_overlap_up", ov_up_rows)?;
        let full_up_on = StateMatrix::vstack("on_plus_ov_up", &[on_bf16, &ov_up_mat])?;
        let mut up_cfg = config.clone();
        up_cfg.gamma_within_cov = 0.0;
        up_cfg.extra_on_cursor_rows.clear();
        solve_conic_linear_vector(
            rule_name,
            &full_up_on,
            ov_up_targets,
            ov_up_bands,
            None,
            q_preserve_gate,
            &up_cfg,
        )?
    };
    Ok(SiblingSubconeFit {
        w_gate_q,
        w_up_rad_q: quantize_slice_bf16_f64(&w_up_f64),
        gp_on,
        min_gp,
        max_gn_enforced: max_gn,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantized_tier_two_gates_keep_their_individual_safe_band() {
        let on = StateMatrix::from_rows("on", &[vec![1.0, 0.0]]).unwrap();
        let off = StateMatrix::from_rows("off", &[vec![0.0, 1.0]]).unwrap();
        let siblings = StateMatrix::from_rows("siblings", &[vec![0.0, 0.5], vec![0.0, 0.0]]).unwrap();
        let fit = |negative_band| finalize_tier2_fit(
            "sibling", &on, None, &off, &siblings,
            &[(0, negative_band), (1, SiblingGateBand::ActiveRange)],
            &[], &[], &[], &[3.25, -9.0], 3.0, None, &V2SolverConfig::default(),
        );
        assert!(fit(SiblingGateBand::NegativeTail).is_ok());
        assert!(fit(SiblingGateBand::ActiveRange).is_err());
        assert!(!SiblingGateBand::NegativeTail.accepts(-3.0, 4.0));
    }
}
