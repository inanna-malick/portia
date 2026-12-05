use super::*;
use crate::solvers::conic::active_set::{ACTIVE_SET_INIT_ON_ROWS, ACTIVE_SET_MIN_NEG_ROWS};
use crate::solvers::conic::subspace::try_reduce_to_orthonormal_row_space;
use crate::solvers::{build_diagonal_csc, build_row_sequential_csc, NullspacePolicy};
use clarabel::solver::{
    DefaultSettingsBuilder, DefaultSolver, IPSolver, SolverStatus, SupportedConeT,
};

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
        None => (on_cursor_bf16, off_cursor_ceiling, nuis_full.as_ref(), d),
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

pub(super) fn solve_one_sided_conic_gate(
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
        let mut init_scores: Vec<(f64, usize)> = (0..n_neg)
            .map(|r| (dot_f64(neg_mat.row(r), &probe), r))
            .collect();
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
