//! Post-sigmoid `Inkling2LoopTopKRouter` (`b < b_(8) - eps_bg`, deadlock-free) and full-rank
//! (`rtol = 1e-12`) shrinkage-Fisher `SoftcappedSwiGLU` Zener diode compiler (`inkling::router_and_diode`).

use super::jacobian::{sigmoid_f64, softcapped_gate_fn, softcapped_swiglu};
use super::{
    project_rows_onto_basis, row_subspace_basis, solve_linear_mat, solve_linear_vec,
    InklingCompilerError, INKLING_GATE_SOFTCAP, INKLING_ROUTED_SCALING_FACTOR,
    INKLING_TOP_K_EXPERTS, INKLING_UP_SOFTCAP,
};
use crate::numerics::{dot_f64, normalize_unit_vec, StateMatrix};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use portia_core::{CartridgeBank, LayerIndex, VisitIndex};
use serde::{Deserialize, Serialize};

/// Raised when a candidate post-sigmoid `e_score_correction_bias` (`sigma(z) + b`) cannot enter `top-k`
/// on positive cursors (for example, pre-activation `-8.0` where `sigma(z) - 8.0 <= -7.0 < tau_8`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, thiserror::Error)]
#[error("DeadlockedRouterBiasError: {reason}")]
pub struct DeadlockedRouterBiasError {
    pub candidate_bias: f64,
    pub b_kth: f64,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub reason: String,
}

/// Audit receipt for a candidate post-sigmoid `e_score_correction_bias` value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouterBiasAudit {
    pub candidate_bias: f64,
    pub b_kth: f64,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub is_deadlocked: bool,
    pub exceeds_bg_ceiling: bool,
    pub reason: String,
}

pub(crate) fn kth_largest(vals: &[f64], k: usize) -> f64 {
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    sorted[k - 1]
}

/// Verify whether `candidate_bias` lies inside the live sub-unit post-sigmoid window
/// `(max(tau8_pos_max - 1, -1), b_(top_k) - eps_bg)`.
pub fn audit_router_bias_candidate(
    candidate_bias: f64,
    base_router_bias: &[f64],
    tau8_pos_max: Option<f64>,
    top_k: usize,
    eps_bg: f64,
) -> Result<RouterBiasAudit, InklingCompilerError> {
    if top_k == 0 || base_router_bias.len() < top_k {
        return Err(InklingCompilerError::InvalidSpec {
            context: "audit_router_bias_candidate",
            reason: format!(
                "expected >= {top_k} base experts (top_k > 0), got {}",
                base_router_bias.len()
            ),
        });
    }
    if !candidate_bias.is_finite()
        || !eps_bg.is_finite()
        || eps_bg < 0.0
        || base_router_bias.iter().any(|b| !b.is_finite())
    {
        return Err(InklingCompilerError::NonFinite {
            context: "audit_router_bias_candidate",
        });
    }
    let b_kth = kth_largest(base_router_bias, top_k);
    let upper = b_kth - eps_bg;
    let lower = tau8_pos_max.map_or(b_kth - 1.0, |tau| tau - 1.0);

    if candidate_bias <= -1.0 || candidate_bias <= lower {
        let reason = format!(
            "post-sigmoid score sigma(z)+b <= {:.4} deadlocks below top-{top_k} threshold ({lower:.4})",
            1.0 + candidate_bias
        );
        return Ok(RouterBiasAudit {
            candidate_bias,
            b_kth,
            lower_bound: lower,
            upper_bound: upper,
            is_deadlocked: true,
            exceeds_bg_ceiling: false,
            reason,
        });
    }
    if candidate_bias >= upper {
        let reason = format!(
            "candidate_bias={candidate_bias:.5} >= b_({top_k})-eps_bg ({upper:.5}); loses 0% background bound"
        );
        return Ok(RouterBiasAudit {
            candidate_bias,
            b_kth,
            lower_bound: lower,
            upper_bound: upper,
            is_deadlocked: false,
            exceeds_bg_ceiling: true,
            reason,
        });
    }
    Ok(RouterBiasAudit {
        candidate_bias,
        b_kth,
        lower_bound: lower,
        upper_bound: upper,
        is_deadlocked: false,
        exceeds_bg_ceiling: false,
        reason: "ok".to_string(),
    })
}

/// Forward outputs of `Inkling2LoopTopKRouter` over an `(N, d)` batch.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingRouterSimulation {
    pub logits: StateMatrix,
    pub topk_weights: Vec<Vec<f64>>,
    pub topk_indices: Vec<Vec<usize>>,
    pub selection_scores: StateMatrix,
}

/// Exact `Inkling2LoopTopKRouter` forward pass in `fp64`:
/// `scores = sigmoid(X * W_router^T)`, `selection_scores = scores + b`, `indices = topk(selection_scores, k)`,
/// `weights = (scores[indices] / (sum(scores[indices]) + 1e-20)) * routed_scaling_factor`.
pub fn simulate_inkling_topk_router(
    hidden_states: &StateMatrix,
    router_weight: &StateMatrix,
    router_bias: &[f64],
    top_k: usize,
    routed_scaling_factor: f64,
) -> Result<InklingRouterSimulation, InklingCompilerError> {
    let n = hidden_states.nrows();
    let d = hidden_states.hidden_dim();
    let e_cnt = router_weight.nrows();
    if router_weight.hidden_dim() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "simulate_inkling_topk_router::router_weight",
            expected: d,
            actual: router_weight.hidden_dim(),
        });
    }
    if router_bias.len() != e_cnt {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "simulate_inkling_topk_router::router_bias",
            expected: e_cnt,
            actual: router_bias.len(),
        });
    }
    if top_k == 0 || top_k > e_cnt {
        return Err(InklingCompilerError::InvalidSpec {
            context: "simulate_inkling_topk_router",
            reason: format!("top_k={top_k} out of 1..={e_cnt}"),
        });
    }

    let x_mat = hidden_states.to_faer();
    let w_mat = router_weight.to_faer();
    let mut logits_faer = Mat::<f64>::zeros(n, e_cnt);
    matmul(
        logits_faer.as_mut(),
        Accum::Replace,
        x_mat.as_ref(),
        w_mat.as_ref().transpose(),
        1.0,
        Par::rayon(0),
    );

    let mut logits_data = Vec::with_capacity(n * e_cnt);
    let mut sel_data = Vec::with_capacity(n * e_cnt);
    let mut topk_weights = Vec::with_capacity(n);
    let mut topk_indices = Vec::with_capacity(n);

    for r in 0..n {
        let mut scores_r = Vec::with_capacity(e_cnt);
        let mut order: Vec<(usize, f64)> = Vec::with_capacity(e_cnt);
        for e in 0..e_cnt {
            let z = logits_faer[(r, e)];
            let s = sigmoid_f64(z);
            let sel = s + router_bias[e];
            logits_data.push(z);
            sel_data.push(sel);
            scores_r.push(s);
            order.push((e, sel));
        }
        order.sort_by(|(ia, va), (ib, vb)| vb.total_cmp(va).then_with(|| ia.cmp(ib)));
        let idx_r: Vec<usize> = order[..top_k].iter().map(|&(idx, _)| idx).collect();
        let gathered: Vec<f64> = idx_r.iter().map(|&idx| scores_r[idx]).collect();
        let sum_g: f64 = gathered.iter().sum::<f64>() + 1e-20;
        let w_r: Vec<f64> = gathered
            .into_iter()
            .map(|g| (g / sum_g) * routed_scaling_factor)
            .collect();
        topk_indices.push(idx_r);
        topk_weights.push(w_r);
    }

    Ok(InklingRouterSimulation {
        logits: StateMatrix::try_new("router_logits", n, e_cnt, logits_data)?,
        topk_weights,
        topk_indices,
        selection_scores: StateMatrix::try_new("router_selection_scores", n, e_cnt, sel_data)?,
    })
}

/// Partition `x_pos` into `1..=max_subcones` genuinely distinct spherical sub-cones via deterministic
/// farthest-first initialization + 20-step spherical k-means.
pub fn split_spherical_subcones(
    x_pos: &StateMatrix,
    max_subcones: usize,
    min_internal_cos: f64,
    min_cluster_size: usize,
) -> Result<Vec<Vec<usize>>, InklingCompilerError> {
    let n = x_pos.nrows();
    let d = x_pos.hidden_dim();
    let min_cs = min_cluster_size.max(1);
    let mut unit: Vec<Vec<f64>> = Vec::with_capacity(n);
    for r in 0..n {
        unit.push(normalize_unit_vec(x_pos.row(r)).ok_or(
            InklingCompilerError::DegenerateReadout {
                context: "split_spherical_subcones",
                reason: format!("zero-norm row {r} in x_pos"),
            },
        )?);
    }
    let all_idx: Vec<usize> = (0..n).collect();
    if max_subcones <= 1 || n < 2 * min_cs {
        return Ok(vec![all_idx]);
    }

    let mean_unit_dir = |indices: &[usize]| -> Option<Vec<f64>> {
        if indices.is_empty() {
            return None;
        }
        let mut sum = vec![0.0_f64; d];
        for &i in indices {
            for j in 0..d {
                sum[j] += unit[i][j];
            }
        }
        normalize_unit_vec(&sum)
    };

    let Some(c1) = mean_unit_dir(&all_idx) else {
        return Ok(vec![all_idx]);
    };
    let c1_sims: Vec<f64> = unit.iter().map(|u| dot_f64(u, &c1)).collect();
    let mut prev_mean_cos = c1_sims.iter().sum::<f64>() / (n as f64);
    let min_cos_1 = c1_sims.iter().copied().fold(f64::INFINITY, f64::min);
    if min_cos_1 >= min_internal_cos {
        return Ok(vec![all_idx]);
    }

    let mut best_groups = vec![all_idx];
    let k_upper = max_subcones.min(n / min_cs);
    for k in 2..=k_upper {
        let first_idx = c1_sims
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let mut centers = vec![unit[first_idx].clone()];
        for _ in 1..k {
            let mut worst_i = 0usize;
            let mut worst_sim = f64::INFINITY;
            for (i, u) in unit.iter().enumerate() {
                let max_sim = centers
                    .iter()
                    .map(|c| dot_f64(u, c))
                    .fold(f64::NEG_INFINITY, f64::max);
                if max_sim < worst_sim {
                    worst_sim = max_sim;
                    worst_i = i;
                }
            }
            centers.push(unit[worst_i].clone());
        }

        let mut labels = vec![0usize; n];
        for _ in 0..20 {
            for (i, u) in unit.iter().enumerate() {
                let mut best_cid = 0usize;
                let mut best_sim = f64::NEG_INFINITY;
                for (cid, c) in centers.iter().enumerate() {
                    let s = dot_f64(u, c);
                    if s > best_sim {
                        best_sim = s;
                        best_cid = cid;
                    }
                }
                labels[i] = best_cid;
            }
            for (cid, center_slot) in centers.iter_mut().enumerate() {
                let members: Vec<usize> = (0..n).filter(|&i| labels[i] == cid).collect();
                if let Some(updated) = mean_unit_dir(&members) {
                    *center_slot = updated;
                }
            }
        }

        let groups: Vec<Vec<usize>> = (0..k)
            .map(|cid| (0..n).filter(|&i| labels[i] == cid).collect::<Vec<_>>())
            .filter(|g| !g.is_empty())
            .collect();
        if groups.len() < k || groups.iter().any(|g| g.len() < min_cs) {
            break;
        }
        let mut g_centers = Vec::with_capacity(k);
        for g in &groups {
            let Some(gc) = mean_unit_dir(g) else {
                return Ok(best_groups);
            };
            g_centers.push(gc);
        }
        let mut max_inter_cos = -1.0_f64;
        for a in 0..k {
            for b in (a + 1)..k {
                max_inter_cos = max_inter_cos.max(dot_f64(&g_centers[a], &g_centers[b]));
            }
        }
        let mut weighted_cos_sum = 0.0_f64;
        let mut min_intra_cos = f64::INFINITY;
        for (g, gc) in groups.iter().zip(&g_centers) {
            for &idx in g {
                let c = dot_f64(&unit[idx], gc);
                weighted_cos_sum += c;
                min_intra_cos = min_intra_cos.min(c);
            }
        }
        let mean_cos = weighted_cos_sum / (n as f64);
        if max_inter_cos >= min_internal_cos || (mean_cos - prev_mean_cos) < 0.015 {
            break;
        }
        best_groups = groups;
        prev_mean_cos = mean_cos;
        if min_intra_cos >= min_internal_cos {
            break;
        }
    }
    Ok(best_groups)
}

pub(crate) fn slice_rows(
    mat: &StateMatrix,
    indices: &[usize],
    context: &'static str,
) -> Result<StateMatrix, InklingCompilerError> {
    let d = mat.hidden_dim();
    let mut data = Vec::with_capacity(indices.len() * d);
    for &i in indices {
        data.extend_from_slice(mat.row(i));
    }
    Ok(StateMatrix::try_new(context, indices.len(), d, data)?)
}

pub(crate) fn mat_row_mean(m: &Mat<f64>) -> Vec<f64> {
    let (nr, nc) = (m.nrows(), m.ncols());
    let inv_n = 1.0 / (nr.max(1) as f64);
    (0..nc)
        .map(|c| (0..nr).map(|r| m[(r, c)]).sum::<f64>() * inv_n)
        .collect()
}

pub(crate) fn add_centered_cov_scaled(acc: &mut Mat<f64>, z: &Mat<f64>, scale: f64) {
    let (nr, nc) = (z.nrows(), z.ncols());
    if nr == 0 {
        return;
    }
    let mu = mat_row_mean(z);
    let zc = Mat::from_fn(nr, nc, |r, c| z[(r, c)] - mu[c]);
    matmul(
        acc.as_mut(),
        Accum::Add,
        zc.as_ref().transpose(),
        zc.as_ref(),
        scale,
        Par::Seq,
    );
}

pub(crate) fn add_outer_gram_scaled(acc: &mut Mat<f64>, z: &Mat<f64>, scale: f64) {
    if z.nrows() == 0 {
        return;
    }
    matmul(
        acc.as_mut(),
        Accum::Add,
        z.as_ref().transpose(),
        z.as_ref(),
        scale,
        Par::Seq,
    );
}

pub(crate) fn matvec_faer(m: &Mat<f64>, v: &[f64]) -> Vec<f64> {
    (0..m.nrows())
        .map(|r| (0..m.ncols()).map(|c| m[(r, c)] * v[c]).sum())
        .collect()
}

pub(crate) fn stats_min_max_mean_std_pop(vals: &[f64]) -> (f64, f64, f64, f64) {
    let n = vals.len().max(1) as f64;
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    let mut sum = 0.0_f64;
    for &v in vals {
        mn = mn.min(v);
        mx = mx.max(v);
        sum += v;
    }
    let mean = sum / n;
    let std = if vals.len() > 1 {
        let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
        var.sqrt()
    } else {
        0.0
    };
    (mn, mx, mean, std)
}

/// Full-rank (`rtol = 1e-12`, zero artificial rank truncation) shrinkage-Fisher gate solver
/// with Gaussian tail calibration and worst-violator safety polish.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_shrinkage_fisher_gate(
    x_pos: &StateMatrix,
    neg_groups: &[&StateMatrix],
    pos_target: f64,
    neg_ceiling: f64,
    pos_min_floor: Option<f64>,
    tail_z_neg: f64,
    tail_z_pos: f64,
    within_weight: f64,
    pair_midpoints: Option<&StateMatrix>,
) -> Result<Vec<f64>, InklingCompilerError> {
    if neg_groups.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "solve_shrinkage_fisher_gate::neg_groups",
        });
    }
    let mut basis_inputs: Vec<&StateMatrix> = Vec::with_capacity(2 + neg_groups.len());
    basis_inputs.push(x_pos);
    basis_inputs.extend_from_slice(neg_groups);
    if let Some(pm) = pair_midpoints {
        basis_inputs.push(pm);
    }
    let basis = row_subspace_basis(&basis_inputs, 1e-12)?;
    let r = basis.rank();

    let zp = project_rows_onto_basis(x_pos, &basis);
    let z_ngs: Vec<Mat<f64>> = neg_groups
        .iter()
        .map(|g| project_rows_onto_basis(g, &basis))
        .collect();
    let zn_rows: usize = z_ngs.iter().map(Mat::nrows).sum();
    let mut zn_all = Mat::<f64>::zeros(zn_rows, r);
    let mut cur_r = 0usize;
    for zg in &z_ngs {
        for i in 0..zg.nrows() {
            for j in 0..r {
                zn_all[(cur_r, j)] = zg[(i, j)];
            }
            cur_r += 1;
        }
    }

    let mut cov_w = Mat::<f64>::zeros(r, r);
    let mut total_n = zp.nrows();
    if zp.nrows() > 1 {
        add_centered_cov_scaled(&mut cov_w, &zp, 1.0 / ((zp.nrows() - 1) as f64));
    }
    for zg in &z_ngs {
        total_n += zg.nrows();
        if zg.nrows() > 1 {
            add_centered_cov_scaled(&mut cov_w, zg, 1.0 / ((zg.nrows() - 1) as f64));
        }
    }
    let inv_blk = 1.0 / ((1 + z_ngs.len()) as f64);
    for i in 0..r {
        for j in 0..r {
            cov_w[(i, j)] *= inv_blk;
        }
    }
    if let Some(pm) = pair_midpoints {
        let zm = project_rows_onto_basis(pm, &basis);
        add_centered_cov_scaled(&mut cov_w, &zm, 2.0 / (zm.nrows().max(1) as f64));
    }

    let trace_cov: f64 = (0..r).map(|i| cov_w[(i, i)]).sum();
    let iso_var = trace_cov / (total_n.min(r).max(1) as f64);
    let ridge = (2.0 * iso_var).max(1e-2);

    let mut gram = Mat::<f64>::zeros(r, r);
    add_outer_gram_scaled(&mut gram, &zp, 1.0 / (zp.nrows() as f64));
    add_outer_gram_scaled(&mut gram, &zn_all, 1.0 / (zn_all.nrows() as f64));
    for i in 0..r {
        for j in 0..r {
            gram[(i, j)] += within_weight * cov_w[(i, j)];
        }
        gram[(i, i)] += ridge;
    }

    let k_means = 1 + z_ngs.len();
    let mut mean_vecs: Vec<Vec<f64>> = Vec::with_capacity(k_means);
    mean_vecs.push(mat_row_mean(&zp));
    for zg in &z_ngs {
        mean_vecs.push(mat_row_mean(zg));
    }
    let means_t = Mat::from_fn(r, k_means, |i, k| mean_vecs[k][i]);
    let u_dirs_t = solve_linear_mat(&gram, &means_t, "solve_shrinkage_fisher_gate::gram")?;
    let means = means_t.as_ref().transpose().to_owned();
    let mut m_gram = Mat::<f64>::zeros(k_means, k_means);
    matmul(
        m_gram.as_mut(),
        Accum::Replace,
        means.as_ref(),
        u_dirs_t.as_ref(),
        1.0,
        Par::Seq,
    );
    for k in 0..k_means {
        m_gram[(k, k)] += 1e-6;
    }

    let mut rhs = Vec::with_capacity(k_means);
    rhs.push(pos_target + 1.0);
    rhs.extend(std::iter::repeat_n(neg_ceiling - 2.0, z_ngs.len()));
    let mut coeffs = solve_linear_vec(&m_gram, &rhs, "solve_shrinkage_fisher_gate::m_gram")?;
    let coeffs_to_theta = |c: &[f64]| -> Vec<f64> {
        (0..r)
            .map(|i| (0..k_means).map(|k| u_dirs_t[(i, k)] * c[k]).sum())
            .collect()
    };
    let mut theta = coeffs_to_theta(&coeffs);
    let min_floor = pos_min_floor.unwrap_or(pos_target - 1.2);

    for _ in 0..10 {
        let p_vals = matvec_faer(&zp, &theta);
        let (p_min, _, p_mean, p_std) = stats_min_max_mean_std_pop(&p_vals);
        let d_pos = (min_floor - p_min.min(p_mean - tail_z_pos * p_std)).max(0.0);
        let mut d_negs = Vec::with_capacity(z_ngs.len());
        for zg in &z_ngs {
            let n_vals = matvec_faer(zg, &theta);
            let (_, n_max, n_mean, n_std) = stats_min_max_mean_std_pop(&n_vals);
            d_negs.push(((neg_ceiling - 0.35) - n_max.max(n_mean + tail_z_neg * n_std)).min(0.0));
        }
        if d_pos <= 0.0 && d_negs.iter().all(|&dn| dn >= 0.0) {
            break;
        }
        let mut delta_rhs = Vec::with_capacity(k_means);
        delta_rhs.push(d_pos);
        delta_rhs.extend_from_slice(&d_negs);
        let dc = solve_linear_vec(&m_gram, &delta_rhs, "solve_shrinkage_fisher_gate::tail_cal")?;
        for k in 0..k_means {
            coeffs[k] += dc[k];
        }
        theta = coeffs_to_theta(&coeffs);
    }

    // Active-set worst-violator guard if an outlier straddles zero before empirical scaling:
    for _ in 0..24 {
        let p_vals = matvec_faer(&zp, &theta);
        let n_vals = matvec_faer(&zn_all, &theta);
        let (mut worst_p_def, mut p_idx) = (0.0_f64, 0usize);
        for (i, &pv) in p_vals.iter().enumerate() {
            let def = (min_floor + 0.1) - pv;
            if def > worst_p_def {
                worst_p_def = def;
                p_idx = i;
            }
        }
        let (mut worst_n_exc, mut n_idx) = (0.0_f64, 0usize);
        for (i, &nv) in n_vals.iter().enumerate() {
            let exc = nv - (neg_ceiling - 0.1);
            if exc > worst_n_exc {
                worst_n_exc = exc;
                n_idx = i;
            }
        }
        if worst_p_def <= 0.0 && worst_n_exc <= 0.0 {
            break;
        }
        if worst_p_def >= worst_n_exc {
            let zv: Vec<f64> = (0..r).map(|j| zp[(p_idx, j)]).collect();
            let sd = solve_linear_vec(&gram, &zv, "solve_shrinkage_fisher_gate::polish_pos")?;
            let denom = dot_f64(&zv, &sd).max(1e-12);
            for j in 0..r {
                theta[j] += (worst_p_def / denom) * sd[j];
            }
        } else {
            let zv: Vec<f64> = (0..r).map(|j| zn_all[(n_idx, j)]).collect();
            let sd = solve_linear_vec(&gram, &zv, "solve_shrinkage_fisher_gate::polish_neg")?;
            let denom = dot_f64(&zv, &sd).max(1e-12);
            for j in 0..r {
                theta[j] -= (worst_n_exc / denom) * sd[j];
            }
        }
    }

    let p_min_emp = matvec_faer(&zp, &theta)
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    let n_max_emp = matvec_faer(&zn_all, &theta)
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);
    if (p_min_emp < min_floor || n_max_emp > neg_ceiling) && p_min_emp > 1e-4 && n_max_emp < -1e-4 {
        let scale = 1.0_f64
            .max(min_floor / p_min_emp)
            .max(neg_ceiling.abs() / n_max_emp.abs());
        for t in &mut theta {
            *t *= scale;
        }
    }
    Ok(basis.lift(&theta))
}

pub(crate) fn solve_up_vector(
    x_pos: &StateMatrix,
    x_neg_all: Option<&StateMatrix>,
    x_bg: &StateMatrix,
    up_pos: f64,
) -> Result<Vec<f64>, InklingCompilerError> {
    let mut blocks = vec![x_pos, x_bg];
    if let Some(xn) = x_neg_all {
        blocks.push(xn);
    }
    let basis = row_subspace_basis(&blocks, 1e-12)?;
    let r = basis.rank();
    let zp = project_rows_onto_basis(x_pos, &basis);
    let zb = project_rows_onto_basis(x_bg, &basis);

    let mut zb_cov = Mat::<f64>::zeros(r, r);
    add_centered_cov_scaled(&mut zb_cov, &zb, 1.0);
    let trace_zb: f64 = (0..r).map(|i| zb_cov[(i, i)]).sum();
    let iso = trace_zb / ((zb.nrows() * zb.nrows().min(r)).max(1) as f64);

    let mut gram = Mat::<f64>::zeros(r, r);
    add_outer_gram_scaled(&mut gram, &zp, 1.0 / (zp.nrows() as f64));
    add_centered_cov_scaled(&mut gram, &zp, 2.0 / (zp.nrows().max(1) as f64));
    if let Some(xn) = x_neg_all {
        let zn = project_rows_onto_basis(xn, &basis);
        add_outer_gram_scaled(&mut gram, &zn, 4.0 / (zn.nrows().max(1) as f64));
    }
    add_outer_gram_scaled(&mut gram, &zb, 40.0 / (zb.nrows().max(1) as f64));
    let ridge = (40.0 * iso).max(5e-2);
    for i in 0..r {
        gram[(i, i)] += ridge;
    }

    let mu_p = mat_row_mean(&zp);
    let mut theta = solve_linear_vec(&gram, &mu_p, "solve_up_vector::gram")?;
    let p_vals = matvec_faer(&zp, &theta);
    let mean_p = p_vals.iter().sum::<f64>() / (p_vals.len().max(1) as f64);
    if mean_p.abs() > 1e-6 {
        let scale = up_pos / mean_p;
        for t in &mut theta {
            *t *= scale;
        }
    }
    Ok(basis.lift(&theta))
}

/// Maximum permitted background pre-sigmoid router logit on verified quiet alcoves (`z_router(x_bg) <= -4.5`,
/// `sigmoid(-4.5) = 0.01099`, cutting `||w_r||_2` `2x-4x` while keeping `0.0%` Top-8 background entry).
pub const QUIET_ALCOVE_BG_LOGIT_CEILING: f64 = -4.5;

/// Router slot placement regime (`Appended129` `128 -> 128 + K` widened expert vs. in-place `QuietAlcove`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouterSlotDisposition {
    #[default]
    Appended129,
    QuietAlcove,
}

/// Options for `compile_static_moe_router_row` and `compile_in_place_alcove_router_row`.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticRouterOptions {
    pub disposition: RouterSlotDisposition,
    pub requested_bias: Option<f64>,
    pub eps_bg: f64,
    pub pos_logit_target: f64,
    pub bg_logit_ceiling: f64,
    pub top_k: usize,
    pub routed_scaling_factor: f64,
}

impl Default for StaticRouterOptions {
    fn default() -> Self {
        Self {
            disposition: RouterSlotDisposition::Appended129,
            requested_bias: None,
            eps_bg: 0.01,
            pos_logit_target: 12.0,
            bg_logit_ceiling: -12.0,
            top_k: INKLING_TOP_K_EXPERTS,
            routed_scaling_factor: INKLING_ROUTED_SCALING_FACTOR,
        }
    }
}

impl StaticRouterOptions {
    /// Quiet-alcove router options (`L20.e33`, `L21.e8`, `L22.e113`, `L18.{e4, e78}`):
    /// enforces `z_router(x_bg) <= -4.5` verified against `untouched_rw` `tau8_bg_min`, reducing `||w_r||_2` `2x-4x`.
    #[must_use]
    pub fn quiet_alcove() -> Self {
        Self {
            disposition: RouterSlotDisposition::QuietAlcove,
            requested_bias: None,
            eps_bg: 0.01,
            pos_logit_target: 7.5,
            bg_logit_ceiling: QUIET_ALCOVE_BG_LOGIT_CEILING,
            top_k: INKLING_TOP_K_EXPERTS,
            routed_scaling_factor: INKLING_ROUTED_SCALING_FACTOR,
        }
    }
}

pub(crate) fn select_strict_open_window_bias(lower: f64, upper: f64) -> f64 {
    let strict_upper = upper - 1e-4_f64.min(0.25 * (upper - lower));
    let default_cand = strict_upper.min(-0.035);
    if default_cand > lower {
        default_cand
    } else {
        0.5 * (lower + upper)
    }
}

pub(crate) fn effective_bg_logit_ceiling_against_tau8(
    base_bg_ceiling: f64,
    disposition: RouterSlotDisposition,
    bias_val: f64,
    tau8_bg_min: f64,
) -> Result<f64, InklingCompilerError> {
    if !base_bg_ceiling.is_finite() {
        return Err(InklingCompilerError::NonFinite {
            context: "StaticRouterOptions::bg_logit_ceiling",
        });
    }
    let disp_cap = match disposition {
        RouterSlotDisposition::Appended129 => base_bg_ceiling,
        RouterSlotDisposition::QuietAlcove => base_bg_ceiling.min(QUIET_ALCOVE_BG_LOGIT_CEILING),
    };
    let headroom = tau8_bg_min - bias_val - 2e-3;
    if headroom <= 1e-6 {
        return Err(InklingCompilerError::RouterBiasExceedsBackgroundCeiling {
            candidate_bias: bias_val,
            upper_bound: tau8_bg_min,
            reason: format!(
                "router_bias ({bias_val:.5}) leaves <= 0 post-sigmoid margin below simulated tau8_bg_min ({tau8_bg_min:.5})"
            ),
        });
    }
    let tau_logit_cap = if headroom >= 0.5 {
        0.0
    } else {
        (headroom / (1.0 - headroom)).ln()
    };
    Ok(disp_cap.min(tau_logit_cap).min(QUIET_ALCOVE_BG_LOGIT_CEILING))
}

/// Compiled post-sigmoid `Inkling2LoopTopKRouter` row and sub-unit `e_score_correction_bias` (`128 -> 128 + k`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StaticRouterRowResult {
    pub router_weight: Vec<f32>,
    pub router_bias: f64,
    pub b_kth: f64,
    pub tau8_pos_max: f64,
    pub tau8_bg_min: f64,
    pub pos_margins: Vec<f32>,
    pub bg_margins: Vec<f32>,
    pub pos_top8_entry_count: usize,
    pub bg_top8_entry_count: usize,
    pub pos_top8_entry_rate: f64,
    pub bg_top8_entry_rate: f64,
    pub universal_bound_satisfied_rate: f64,
    pub mean_pos_route_weight: f64,
}

/// Compile an unconstrained-norm post-sigmoid MoE router row + sub-unit correction bias `b_{128+k} < b_(top_k) - eps_bg`,
/// rejecting pre-activation deadlocks (`-8.0`) with [`DeadlockedRouterBiasError`] and guaranteeing `0.0%` background entry.
pub fn compile_static_moe_router_row(
    x_pos: &StateMatrix,
    x_bg: &StateMatrix,
    base_router_weight: &StateMatrix,
    base_router_bias: &[f64],
    x_neg: Option<&StateMatrix>,
    options: &StaticRouterOptions,
) -> Result<StaticRouterRowResult, InklingCompilerError> {
    let d = x_pos.hidden_dim();
    if x_bg.hidden_dim() != d || base_router_weight.hidden_dim() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_static_moe_router_row",
            expected: d,
            actual: x_bg.hidden_dim().min(base_router_weight.hidden_dim()),
        });
    }
    let sim_pos = simulate_inkling_topk_router(
        x_pos,
        base_router_weight,
        base_router_bias,
        options.top_k,
        options.routed_scaling_factor,
    )?;
    let sim_bg = simulate_inkling_topk_router(
        x_bg,
        base_router_weight,
        base_router_bias,
        options.top_k,
        options.routed_scaling_factor,
    )?;

    let tau8_pos: Vec<f64> = (0..x_pos.nrows())
        .map(|r| kth_largest(sim_pos.selection_scores.row(r), options.top_k))
        .collect();
    let tau8_bg: Vec<f64> = (0..x_bg.nrows())
        .map(|r| kth_largest(sim_bg.selection_scores.row(r), options.top_k))
        .collect();
    let tau8_pos_max = tau8_pos.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let tau8_bg_min = tau8_bg.iter().copied().fold(f64::INFINITY, f64::min);
    let b_kth = kth_largest(base_router_bias, options.top_k);

    let bias_val = if let Some(req_b) = options.requested_bias {
        let audit = audit_router_bias_candidate(
            req_b,
            base_router_bias,
            Some(tau8_pos_max),
            options.top_k,
            options.eps_bg,
        )?;
        if audit.is_deadlocked {
            return Err(DeadlockedRouterBiasError {
                candidate_bias: audit.candidate_bias,
                b_kth: audit.b_kth,
                lower_bound: audit.lower_bound,
                upper_bound: audit.upper_bound,
                reason: audit.reason,
            }
            .into());
        }
        if audit.exceeds_bg_ceiling {
            return Err(InklingCompilerError::RouterBiasExceedsBackgroundCeiling {
                candidate_bias: audit.candidate_bias,
                upper_bound: audit.upper_bound,
                reason: audit.reason,
            });
        }
        req_b
    } else {
        let upper = b_kth - options.eps_bg;
        let lower = tau8_pos_max - 1.0 + 1e-3;
        if lower >= upper {
            return Err(DeadlockedRouterBiasError {
                candidate_bias: 0.5 * (lower + upper),
                b_kth,
                lower_bound: lower,
                upper_bound: upper,
                reason: format!("empty post-sigmoid bias window ({lower:.5}, {upper:.5})"),
            }
            .into());
        }
        select_strict_open_window_bias(lower, upper)
    };

    let mut owned_neg_slices = Vec::new();
    if let Some(xn) = x_neg {
        if xn.hidden_dim() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compile_static_moe_router_row::x_neg",
                expected: d,
                actual: xn.hidden_dim(),
            });
        }
        for idxs in split_spherical_subcones(xn, 4, 0.88, 2)? {
            owned_neg_slices.push(slice_rows(xn, &idxs, "router_neg_subcone")?);
        }
    }
    let mut neg_refs: Vec<&StateMatrix> = vec![x_bg];
    neg_refs.extend(owned_neg_slices.iter());

    let eff_bg_ceiling = effective_bg_logit_ceiling_against_tau8(
        options.bg_logit_ceiling,
        options.disposition,
        bias_val,
        tau8_bg_min,
    )?;

    let w_row_f64 = solve_shrinkage_fisher_gate(
        x_pos,
        &neg_refs,
        options.pos_logit_target,
        eff_bg_ceiling,
        Some(options.pos_logit_target),
        4.8,
        3.5,
        2.0,
        None,
    )?;
    // Quantize router row to f32 (matching fp32 `Inkling2LoopTopKRouter` storage) before post-fit audit:
    let router_weight_f32: Vec<f32> = w_row_f64.iter().map(|&v| v as f32).collect();
    let w_row_q: Vec<f64> = router_weight_f32.iter().map(|&v| f64::from(v)).collect();
    let max_z_bg = (0..x_bg.nrows())
        .map(|r| dot_f64(x_bg.row(r), &w_row_q))
        .fold(f64::NEG_INFINITY, f64::max);
    if max_z_bg > QUIET_ALCOVE_BG_LOGIT_CEILING + 1e-3 {
        return Err(InklingCompilerError::RouterBiasExceedsBackgroundCeiling {
            candidate_bias: max_z_bg,
            upper_bound: QUIET_ALCOVE_BG_LOGIT_CEILING,
            reason: format!(
                "compiled router z_router(x_bg) max={max_z_bg:.4} exceeds ceiling {QUIET_ALCOVE_BG_LOGIT_CEILING:.2}"
            ),
        });
    }

    let new_idx = base_router_weight.nrows();
    let mut wid_w_data = Vec::with_capacity((new_idx + 1) * d);
    wid_w_data.extend_from_slice(base_router_weight.as_slice());
    wid_w_data.extend_from_slice(&w_row_q);
    let widened_w = StateMatrix::try_new("widened_router_w", new_idx + 1, d, wid_w_data)?;
    let mut widened_b = base_router_bias.to_vec();
    widened_b.push(bias_val);

    let wid_pos = simulate_inkling_topk_router(
        x_pos,
        &widened_w,
        &widened_b,
        options.top_k,
        options.routed_scaling_factor,
    )?;
    let wid_bg = simulate_inkling_topk_router(
        x_bg,
        &widened_w,
        &widened_b,
        options.top_k,
        options.routed_scaling_factor,
    )?;

    let mut pos_hits = 0usize;
    let mut pos_rw_sum = 0.0_f64;
    for r in 0..x_pos.nrows() {
        if let Some(pos_slot) = wid_pos.topk_indices[r].iter().position(|&e| e == new_idx) {
            pos_hits += 1;
            pos_rw_sum += wid_pos.topk_weights[r][pos_slot];
        }
    }
    let bg_hits = wid_bg
        .topk_indices
        .iter()
        .filter(|idxs| idxs.contains(&new_idx))
        .count();
    let mean_pos_rw = if pos_hits > 0 {
        pos_rw_sum / (pos_hits as f64)
    } else {
        1.0
    };
    let pos_margins: Vec<f32> = (0..x_pos.nrows())
        .map(|r| (wid_pos.selection_scores.row(r)[new_idx] - tau8_pos[r]) as f32)
        .collect();
    let bg_margins: Vec<f32> = (0..x_bg.nrows())
        .map(|r| (wid_bg.selection_scores.row(r)[new_idx] - tau8_bg[r]) as f32)
        .collect();
    let bound_ok = (0..x_bg.nrows())
        .filter(|&r| wid_bg.selection_scores.row(r)[new_idx] < b_kth)
        .count();

    Ok(StaticRouterRowResult {
        router_weight: router_weight_f32,
        router_bias: bias_val,
        b_kth,
        tau8_pos_max,
        tau8_bg_min,
        pos_margins,
        bg_margins,
        pos_top8_entry_count: pos_hits,
        bg_top8_entry_count: bg_hits,
        pos_top8_entry_rate: (pos_hits as f64) / (x_pos.nrows() as f64),
        bg_top8_entry_rate: (bg_hits as f64) / (x_bg.nrows() as f64),
        universal_bound_satisfied_rate: (bound_ok as f64) / (x_bg.nrows() as f64),
        mean_pos_route_weight: mean_pos_rw,
    })
}

/// Operating targets and Gate-1 CV bounds for `SoftcappedSwiGLU` Zener diodes (`g_pos >= +5.8`, `g_neg <= -8.5`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiodeTargets {
    pub gate_pos: f64,
    pub gate_neg: f64,
    pub up_pos: f64,
    pub max_subcones: usize,
    pub min_internal_cos: f64,
    pub max_bg_abs_act: f64,
    pub min_pos_gate_cv: f64,
    pub gate_softcap: f64,
    pub up_softcap: f64,
}

impl Default for DiodeTargets {
    fn default() -> Self {
        Self {
            gate_pos: 7.0,
            gate_neg: -8.5,
            up_pos: 1.0,
            max_subcones: 3,
            min_internal_cos: 0.92,
            max_bg_abs_act: 0.02,
            min_pos_gate_cv: 1.5,
            gate_softcap: INKLING_GATE_SOFTCAP,
            up_softcap: INKLING_UP_SOFTCAP,
        }
    }
}

impl DiodeTargets {
    pub fn verify(&self) -> Result<(), InklingCompilerError> {
        if self.gate_pos <= 1.5 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "DiodeTargets",
                reason: format!("gate_pos ({}) must exceed +1.5", self.gate_pos),
            });
        }
        if self.gate_neg > -6.0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "DiodeTargets",
                reason: format!(
                    "gate_neg ({}) risks SoftcappedSwiGLU trough (-0.270 at -1.22); require <= -6.0 (default -8.5)",
                    self.gate_neg
                ),
            });
        }
        if self.max_subcones == 0
            || !(-1.0 < self.min_internal_cos && self.min_internal_cos <= 1.0)
            || self.max_bg_abs_act <= 0.0
            || self.gate_softcap <= 0.0
            || self.up_softcap <= 0.0
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "DiodeTargets",
                reason: "invalid subcone or softcap bounds".to_string(),
            });
        }
        Ok(())
    }
}

/// In-sample and Leave-Scenario-Group-Out CV Gate-1 diagnostics for a compiled `SoftcappedSwiGLU` Zener diode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gate1SlotDiagnostics {
    pub obligation_id: String,
    pub subcone_count: usize,
    pub min_pos_gate: f64,
    pub mean_pos_gate: f64,
    pub max_neg_gate: f64,
    pub max_neg_abs_gate_fn: f64,
    pub mean_pos_act: f64,
    pub max_bg_abs_act: f64,
    pub cv_min_pos_gate: f64,
    pub cv_max_bg_abs_act: f64,
    pub deployed_slot_passed: bool,
    pub gate1_passed: bool,
}

/// One compiled `SoftcappedSwiGLU` Zener diode slot (`w_gate, w_up, w_down`) + optional post-sigmoid router row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledInklingSlot {
    pub slot_id: String,
    pub layer_idx: LayerIndex,
    pub target_bank: CartridgeBank,
    pub pass_filter: Option<VisitIndex>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
    pub router_weight: Option<Vec<f32>>,
    pub router_bias: Option<f32>,
    pub post_conv_calibrated: bool,
}

/// Compiled `1..=K` sub-cone Zener diode slots + Gate-1 LGO-CV diagnostics and activation traces.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledInklingSlotBundle {
    pub slots: Vec<CompiledInklingSlot>,
    pub diagnostics: Gate1SlotDiagnostics,
    pub pos_gates: Vec<f64>,
    pub neg_gates: Vec<f64>,
    pub bg_gates: Vec<f64>,
    pub pos_acts: Vec<f64>,
    pub neg_acts: Vec<f64>,
    pub bg_acts: Vec<f64>,
    pub router_results: Vec<StaticRouterRowResult>,
}

fn eval_patch_bank(
    x: &StateMatrix,
    w_gates: &[Vec<f64>],
    w_ups: &[Vec<f64>],
    gate_cap: f64,
    up_cap: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut max_gates = Vec::with_capacity(x.nrows());
    let mut sum_acts = Vec::with_capacity(x.nrows());
    for r in 0..x.nrows() {
        let row = x.row(r);
        let mut mg = f64::NEG_INFINITY;
        let mut act = 0.0_f64;
        for (wg, wu) in w_gates.iter().zip(w_ups.iter()) {
            let g = dot_f64(row, wg);
            let u = dot_f64(row, wu);
            mg = mg.max(g);
            act += softcapped_swiglu(g, u, gate_cap, up_cap);
        }
        max_gates.push(mg);
        sum_acts.push(act);
    }
    (max_gates, sum_acts)
}

struct SubconeBankFit {
    subcones: Vec<Vec<usize>>,
    w_gates: Vec<Vec<f64>>,
    w_ups: Vec<Vec<f64>>,
}

fn fit_subcone_bank(
    xp: &StateMatrix,
    xn: &StateMatrix,
    xb: &StateMatrix,
    diode: &DiodeTargets,
    pair_midpoints: Option<&StateMatrix>,
) -> Result<SubconeBankFit, InklingCompilerError> {
    let subcones = split_spherical_subcones(xp, diode.max_subcones, diode.min_internal_cos, 2)?;
    let xn_parts: Vec<StateMatrix> = split_spherical_subcones(xn, 4, 0.88, 2)?
        .into_iter()
        .map(|idxs| slice_rows(xn, &idxs, "diode_xn_part"))
        .collect::<Result<Vec<_>, _>>()?;

    let mut w_gates = Vec::with_capacity(subcones.len());
    let mut w_ups = Vec::with_capacity(subcones.len());
    for (sc_idx, idxs) in subcones.iter().enumerate() {
        let xp_sub = slice_rows(xp, idxs, "diode_xp_sub")?;
        let mut sib_mats = Vec::new();
        for (j, other) in subcones.iter().enumerate() {
            if j != sc_idx {
                sib_mats.push(slice_rows(xp, other, "diode_sib_sub")?);
            }
        }
        let mut neg_refs: Vec<&StateMatrix> = vec![xb];
        neg_refs.extend(xn_parts.iter());
        neg_refs.extend(sib_mats.iter());
        let wg = solve_shrinkage_fisher_gate(
            &xp_sub,
            &neg_refs,
            diode.gate_pos,
            diode.gate_neg,
            None,
            4.2,
            3.0,
            2.0,
            pair_midpoints,
        )?;
        let mut xn_stack_refs: Vec<&StateMatrix> = vec![xn];
        xn_stack_refs.extend(sib_mats.iter());
        let xn_sub = StateMatrix::vstack("diode_xn_sub", &xn_stack_refs)?;
        let wu = solve_up_vector(&xp_sub, Some(&xn_sub), xb, diode.up_pos)?;
        w_gates.push(wg);
        w_ups.push(wu);
    }
    Ok(SubconeBankFit {
        subcones,
        w_gates,
        w_ups,
    })
}

/// Compile `1..=K` full-rank shrinkage-Fisher `SoftcappedSwiGLU` Zener-diode slots (`g_pos >= +5.8`,
/// `g_neg <= -8.5` where `|f_gate(g_neg)| < 1.3e-3`) with optional post-sigmoid `Top-8` router rows
/// and Leave-Repo-Out / Leave-Scenario-Group-Out CV Gate-1 diagnostics (`M-2`).
#[allow(clippy::too_many_arguments)]
pub fn compile_inkling_zener_diode_slot(
    obligation_id: &str,
    layer_idx: LayerIndex,
    target_bank: CartridgeBank,
    pass_filter: Option<VisitIndex>,
    diode: &DiodeTargets,
    x_pos: &StateMatrix,
    x_neg: &StateMatrix,
    x_bg: &StateMatrix,
    w_down: &[f64],
    x_pos_other_passes: Option<&StateMatrix>,
    pos_group_ids: Option<&[usize]>,
    neg_group_ids: Option<&[usize]>,
    bg_group_ids: Option<&[usize]>,
    pair_midpoints: Option<&StateMatrix>,
    base_router_weight: Option<&StateMatrix>,
    base_router_bias: Option<&[f64]>,
    post_conv_calibrated: bool,
) -> Result<CompiledInklingSlotBundle, InklingCompilerError> {
    diode.verify()?;
    let d = x_pos.hidden_dim();
    if x_neg.hidden_dim() != d || x_bg.hidden_dim() != d || w_down.len() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_inkling_zener_diode_slot",
            expected: d,
            actual: x_neg.hidden_dim().min(x_bg.hidden_dim()).min(w_down.len()),
        });
    }
    if base_router_weight.is_some() != base_router_bias.is_some() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_zener_diode_slot",
            reason: "must provide both base_router_weight and base_router_bias or neither"
                .to_string(),
        });
    }

    let xn_eff = if let (Some(_), Some(x_other)) = (pass_filter, x_pos_other_passes) {
        StateMatrix::vstack("diode_xn_with_other_passes", &[x_neg, x_other])?
    } else {
        x_neg.clone()
    };

    let SubconeBankFit {
        subcones,
        w_gates,
        w_ups,
    } = fit_subcone_bank(x_pos, &xn_eff, x_bg, diode, pair_midpoints)?;
    let mut xp_subs = Vec::with_capacity(subcones.len());
    let mut router_results = Vec::new();
    let router_opts = StaticRouterOptions::default();

    for (sc_idx, idxs) in subcones.iter().enumerate() {
        let xp_sub = slice_rows(x_pos, idxs, "slot_xp_sub")?;
        let mut sib_mats = Vec::new();
        for (j, other) in subcones.iter().enumerate() {
            if j != sc_idx {
                sib_mats.push(slice_rows(x_pos, other, "slot_sib_sub")?);
            }
        }
        let mut xn_refs: Vec<&StateMatrix> = vec![&xn_eff];
        xn_refs.extend(sib_mats.iter());
        let xn_sub = StateMatrix::vstack("slot_xn_sub", &xn_refs)?;

        if let (Some(brw), Some(brb)) = (base_router_weight, base_router_bias) {
            let rr = compile_static_moe_router_row(
                &xp_sub,
                x_bg,
                brw,
                brb,
                Some(&xn_sub),
                &router_opts,
            )?;
            router_results.push(rr);
        }
        xp_subs.push(xp_sub);
    }

    // Joint `128 + R` Top-8 post-sigmoid router simulation across all `R = subcones.len()` sidecar slots
    // (matching runtime `sidecar_banks.py` joint `128 + R` Top-K competition and weight normalization):
    if let (Some(brw), Some(brb)) = (base_router_weight, base_router_bias) {
        let e_base = brw.nrows();
        let r_slots = router_results.len();
        let mut joint_w_data = Vec::with_capacity((e_base + r_slots) * d);
        joint_w_data.extend_from_slice(brw.as_slice());
        let mut joint_b = brb.to_vec();
        for rr in &router_results {
            joint_w_data.extend(rr.router_weight.iter().map(|&v| f64::from(v)));
            joint_b.push(rr.router_bias);
        }
        let joint_rw =
            StateMatrix::try_new("joint_128_plus_r_router_w", e_base + r_slots, d, joint_w_data)?;
        let joint_bg_sim = simulate_inkling_topk_router(
            x_bg,
            &joint_rw,
            &joint_b,
            router_opts.top_k,
            router_opts.routed_scaling_factor,
        )?;
        let rival_kth = |scores: &[f64], self_e: usize, k: usize| -> f64 {
            let mut rivals: Vec<f64> = scores
                .iter()
                .enumerate()
                .filter_map(|(idx, &s)| (idx != self_e).then_some(s))
                .collect();
            rivals.sort_by(|a, b| b.total_cmp(a));
            rivals[k.min(rivals.len()) - 1]
        };

        for (sc_idx, rr) in router_results.iter_mut().enumerate() {
            let target_e = e_base + sc_idx;
            let xp_sub = &xp_subs[sc_idx];
            let joint_pos_sim = simulate_inkling_topk_router(
                xp_sub,
                &joint_rw,
                &joint_b,
                router_opts.top_k,
                router_opts.routed_scaling_factor,
            )?;

            let mut pos_hits = 0usize;
            let mut pos_rw_sum = 0.0_f64;
            let mut pos_margins = Vec::with_capacity(xp_sub.nrows());
            let mut tau8_pos_max = f64::NEG_INFINITY;
            for r in 0..xp_sub.nrows() {
                let sel_row = joint_pos_sim.selection_scores.row(r);
                let tau_r = rival_kth(sel_row, target_e, router_opts.top_k);
                tau8_pos_max = tau8_pos_max.max(tau_r);
                pos_margins.push((sel_row[target_e] - tau_r) as f32);
                if let Some(pos_slot) = joint_pos_sim.topk_indices[r]
                    .iter()
                    .position(|&e| e == target_e)
                {
                    pos_hits += 1;
                    pos_rw_sum += joint_pos_sim.topk_weights[r][pos_slot];
                }
            }

            let mut bg_hits = 0usize;
            let mut bg_margins = Vec::with_capacity(x_bg.nrows());
            let mut tau8_bg_min = f64::INFINITY;
            let mut bound_ok = 0usize;
            for r in 0..x_bg.nrows() {
                let sel_row = joint_bg_sim.selection_scores.row(r);
                let tau_r = rival_kth(sel_row, target_e, router_opts.top_k);
                tau8_bg_min = tau8_bg_min.min(tau_r);
                bg_margins.push((sel_row[target_e] - tau_r) as f32);
                if joint_bg_sim.topk_indices[r].contains(&target_e) {
                    bg_hits += 1;
                }
                if sel_row[target_e] < rr.b_kth {
                    bound_ok += 1;
                }
            }

            rr.tau8_pos_max = tau8_pos_max;
            rr.tau8_bg_min = tau8_bg_min;
            rr.pos_margins = pos_margins;
            rr.bg_margins = bg_margins;
            rr.pos_top8_entry_count = pos_hits;
            rr.bg_top8_entry_count = bg_hits;
            rr.pos_top8_entry_rate = (pos_hits as f64) / (xp_sub.nrows() as f64);
            rr.bg_top8_entry_rate = (bg_hits as f64) / (x_bg.nrows() as f64);
            rr.universal_bound_satisfied_rate = (bound_ok as f64) / (x_bg.nrows() as f64);
            rr.mean_pos_route_weight = if pos_hits > 0 {
                pos_rw_sum / (pos_hits as f64)
            } else {
                1.0
            };
        }
    }

    let mut slots = Vec::with_capacity(subcones.len());
    for (sc_idx, ((xp_sub, wg), wu)) in xp_subs.iter().zip(&w_gates).zip(&w_ups).enumerate() {
        let sc_router = router_results.get(sc_idx);

        let mut act_sum = 0.0_f64;
        for r in 0..xp_sub.nrows() {
            let row = xp_sub.row(r);
            act_sum += softcapped_swiglu(
                dot_f64(row, wg),
                dot_f64(row, wu),
                diode.gate_softcap,
                diode.up_softcap,
            );
        }
        let mean_act = (act_sum / (xp_sub.nrows() as f64)).max(1e-4);
        let route_w = sc_router.map_or(1.0, |rr| rr.mean_pos_route_weight);
        let wd_scale = 1.0 / (mean_act * route_w);

        let slot_id = if subcones.len() == 1 {
            obligation_id.to_string()
        } else {
            format!("{obligation_id}__sc{sc_idx}")
        };
        slots.push(CompiledInklingSlot {
            slot_id,
            layer_idx,
            target_bank,
            pass_filter,
            w_gate: wg.iter().map(|&v| v as f32).collect(),
            w_up: wu.iter().map(|&v| v as f32).collect(),
            w_down: w_down.iter().map(|&v| (v * wd_scale) as f32).collect(),
            router_weight: sc_router.map(|rr| rr.router_weight.clone()),
            router_bias: sc_router.map(|rr| rr.router_bias as f32),
            post_conv_calibrated,
        });
    }

    let emitted_w_gates: Vec<Vec<f64>> = slots
        .iter()
        .map(|s| s.w_gate.iter().map(|&v| f64::from(v)).collect())
        .collect();
    let emitted_w_ups: Vec<Vec<f64>> = slots
        .iter()
        .map(|s| s.w_up.iter().map(|&v| f64::from(v)).collect())
        .collect();

    let (pos_gates, pos_acts) = eval_patch_bank(
        x_pos,
        &emitted_w_gates,
        &emitted_w_ups,
        diode.gate_softcap,
        diode.up_softcap,
    );
    let (neg_gates, neg_acts) = eval_patch_bank(
        &xn_eff,
        &emitted_w_gates,
        &emitted_w_ups,
        diode.gate_softcap,
        diode.up_softcap,
    );
    let (bg_gates, bg_acts) = eval_patch_bank(
        x_bg,
        &emitted_w_gates,
        &emitted_w_ups,
        diode.gate_softcap,
        diode.up_softcap,
    );

    let g_ids: Vec<usize> = match pos_group_ids {
        Some(explicit) => {
            if explicit.len() != x_pos.nrows() {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "compile_inkling_zener_diode_slot::pos_group_ids",
                    expected: x_pos.nrows(),
                    actual: explicit.len(),
                });
            }
            explicit.to_vec()
        }
        None => {
            let n_folds = x_pos.nrows().clamp(1, 5);
            (0..x_pos.nrows()).map(|i| i % n_folds).collect()
        }
    };
    let xn_eff_gids: Option<Vec<usize>> = match neg_group_ids {
        Some(ng) => {
            if ng.len() == xn_eff.nrows() {
                Some(ng.to_vec())
            } else if ng.len() == x_neg.nrows() {
                let mut v = ng.to_vec();
                if xn_eff.nrows() > x_neg.nrows() {
                    let extra = xn_eff.nrows() - x_neg.nrows();
                    if let Some(pg) =
                        pos_group_ids.filter(|pg| !pg.is_empty() && extra.is_multiple_of(pg.len()))
                    {
                        for _ in 0..(extra / pg.len()) {
                            v.extend_from_slice(pg);
                        }
                    } else {
                        return Err(InklingCompilerError::DimensionMismatch {
                            context: "compile_inkling_zener_diode_slot::neg_group_ids_with_other_passes",
                            expected: xn_eff.nrows(),
                            actual: ng.len(),
                        });
                    }
                }
                Some(v)
            } else {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "compile_inkling_zener_diode_slot::neg_group_ids",
                    expected: x_neg.nrows(),
                    actual: ng.len(),
                });
            }
        }
        None => None,
    };
    if let Some(bg_g) = bg_group_ids {
        if bg_g.len() != x_bg.nrows() {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compile_inkling_zener_diode_slot::bg_group_ids",
                expected: x_bg.nrows(),
                actual: bg_g.len(),
            });
        }
    }

    let mut unique_groups = g_ids.clone();
    if let Some(ref ng_v) = xn_eff_gids {
        unique_groups.extend_from_slice(ng_v);
    }
    if let Some(bg_g) = bg_group_ids {
        unique_groups.extend_from_slice(bg_g);
    }
    unique_groups.sort_unstable();
    unique_groups.dedup();

    let (cv_min_pg, cv_max_bg) = if unique_groups.len() >= 2 {
        let k_folds = unique_groups.len();
        let mut min_pg = f64::INFINITY;
        let mut max_ba = 0.0_f64;
        let mut any_pos_eval = false;
        let mut any_bg_eval = false;
        for (f_idx, &gid) in unique_groups.iter().enumerate() {
            let tr_idx: Vec<usize> = (0..x_pos.nrows()).filter(|&i| g_ids[i] != gid).collect();
            let va_idx: Vec<usize> = (0..x_pos.nrows()).filter(|&i| g_ids[i] == gid).collect();
            let n_tr_idx: Vec<usize> = match xn_eff_gids.as_deref() {
                Some(ng_v) => (0..xn_eff.nrows()).filter(|&i| ng_v[i] != gid).collect(),
                None if xn_eff.nrows() >= k_folds => {
                    (0..xn_eff.nrows()).filter(|&i| i % k_folds != f_idx).collect()
                }
                None => (0..xn_eff.nrows()).collect(),
            };
            let (b_tr_idx, b_va_idx): (Vec<usize>, Vec<usize>) = match bg_group_ids {
                Some(bg_g) => (
                    (0..x_bg.nrows()).filter(|&i| bg_g[i] != gid).collect(),
                    (0..x_bg.nrows()).filter(|&i| bg_g[i] == gid).collect(),
                ),
                None if x_bg.nrows() >= k_folds => (
                    (0..x_bg.nrows()).filter(|&i| i % k_folds != f_idx).collect(),
                    (0..x_bg.nrows()).filter(|&i| i % k_folds == f_idx).collect(),
                ),
                None => ((0..x_bg.nrows()).collect(), (0..x_bg.nrows()).collect()),
            };
            if tr_idx.is_empty()
                || n_tr_idx.is_empty()
                || b_tr_idx.is_empty()
                || (va_idx.is_empty() && b_va_idx.is_empty())
            {
                continue;
            }
            let xp_tr = slice_rows(x_pos, &tr_idx, "cv_xp_tr")?;
            let xn_tr = slice_rows(&xn_eff, &n_tr_idx, "cv_xn_tr")?;
            let bg_tr = slice_rows(x_bg, &b_tr_idx, "cv_bg_tr")?;
            let cv_fit = fit_subcone_bank(&xp_tr, &xn_tr, &bg_tr, diode, None)?;
            if !va_idx.is_empty() {
                let xp_va = slice_rows(x_pos, &va_idx, "cv_xp_va")?;
                let (pg_va, _) = eval_patch_bank(
                    &xp_va,
                    &cv_fit.w_gates,
                    &cv_fit.w_ups,
                    diode.gate_softcap,
                    diode.up_softcap,
                );
                for &g in &pg_va {
                    min_pg = min_pg.min(g);
                }
                any_pos_eval = true;
            }
            if !b_va_idx.is_empty() {
                let bg_va = slice_rows(x_bg, &b_va_idx, "cv_bg_va")?;
                let (_, ba_va) = eval_patch_bank(
                    &bg_va,
                    &cv_fit.w_gates,
                    &cv_fit.w_ups,
                    diode.gate_softcap,
                    diode.up_softcap,
                );
                for &a in &ba_va {
                    max_ba = max_ba.max(a.abs());
                }
                any_bg_eval = true;
            }
        }
        let eff_min_pg = if any_pos_eval {
            min_pg
        } else {
            pos_gates.iter().copied().fold(f64::INFINITY, f64::min)
        };
        let eff_max_ba = if any_bg_eval {
            max_ba
        } else {
            bg_acts.iter().map(|a| a.abs()).fold(0.0_f64, f64::max)
        };
        (eff_min_pg, eff_max_ba)
    } else {
        (
            pos_gates.iter().copied().fold(f64::INFINITY, f64::min),
            bg_acts.iter().map(|a| a.abs()).fold(0.0_f64, f64::max),
        )
    };

    let min_pos_gate = pos_gates.iter().copied().fold(f64::INFINITY, f64::min);
    let mean_pos_gate = pos_gates.iter().sum::<f64>() / (pos_gates.len() as f64);
    let mean_pos_act = pos_acts.iter().sum::<f64>() / (pos_acts.len() as f64);
    let max_bg_abs_act = bg_acts.iter().map(|a| a.abs()).fold(0.0_f64, f64::max);
    let mut max_neg_gate = f64::NEG_INFINITY;
    let mut max_neg_abs_gate_fn = 0.0_f64;
    for &g in neg_gates.iter().chain(bg_gates.iter()) {
        max_neg_gate = max_neg_gate.max(g);
        max_neg_abs_gate_fn =
            max_neg_abs_gate_fn.max(softcapped_gate_fn(g, diode.gate_softcap).abs());
    }
    let router_passed = router_results
        .iter()
        .all(|rr| rr.bg_top8_entry_count == 0 && rr.pos_top8_entry_count > 0);
    let deployed_slot_passed = min_pos_gate >= diode.min_pos_gate_cv
        && max_bg_abs_act < diode.max_bg_abs_act
        && max_neg_gate <= diode.gate_neg + 0.5
        && router_passed;
    let gate1_passed = deployed_slot_passed
        && cv_min_pg >= diode.min_pos_gate_cv
        && max_bg_abs_act.max(cv_max_bg) < diode.max_bg_abs_act;

    Ok(CompiledInklingSlotBundle {
        slots,
        diagnostics: Gate1SlotDiagnostics {
            obligation_id: obligation_id.to_string(),
            subcone_count: subcones.len(),
            min_pos_gate,
            mean_pos_gate,
            max_neg_gate,
            max_neg_abs_gate_fn,
            mean_pos_act,
            max_bg_abs_act,
            cv_min_pos_gate: cv_min_pg,
            cv_max_bg_abs_act: cv_max_bg,
            deployed_slot_passed,
            gate1_passed,
        },
        pos_gates,
        neg_gates,
        bg_gates,
        pos_acts,
        neg_acts,
        bg_acts,
        router_results,
    })
}

/// Default target false-positive rate for split-conformal diode calibration (`0.0025 <= 0.005`).
pub const DEFAULT_CONFORMAL_ALPHA: f64 = 0.0025;

/// Hard Gate-1 ceiling on split-conformal significance level (`Spec 02 §1`, `alpha <= 0.005`).
pub const MAX_GATE1_CONFORMAL_ALPHA: f64 = 0.005;

/// Default Hippocratic ceiling on Shannon-entropy-weighted chain-rule KL (`1e-3` nats, `Spec 02 §1`).
pub const DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS: f64 = 1e-3;

/// Exact finite-sample Vovk `(n + 1)` split-conformal upper-tail gate receipt (`Spec 02 §1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplitConformalThreshold {
    pub threshold: f64,
    pub alpha: f64,
    pub certified_fpr_bound: f64,
    pub empirical_fpr: f64,
    pub empirical_tpr: Option<f64>,
    pub min_pos_margin: Option<f64>,
    pub n_bg: usize,
    pub rank_index_1based: usize,
    pub clamped_to_max_bg: bool,
}

impl SplitConformalThreshold {
    /// Calibrate an exact Vovk `(n + 1)` finite-sample conformal threshold over exchangeable
    /// calibration background scores `scores_bg` (`rank = (n + 1) - floor((n + 1) * alpha)`).
    pub fn calibrate(
        scores_bg: &[f64],
        scores_pos: Option<&[f64]>,
        alpha: f64,
        strict_infinite_tail: bool,
    ) -> Result<Self, InklingCompilerError> {
        if scores_bg.is_empty() {
            return Err(InklingCompilerError::EmptyInput {
                context: "SplitConformalThreshold::calibrate::scores_bg",
            });
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "SplitConformalThreshold::calibrate",
                reason: format!("alpha ({alpha}) must lie strictly in (0.0, 1.0)"),
            });
        }
        if scores_bg.iter().any(|v| !v.is_finite()) {
            return Err(InklingCompilerError::NonFinite {
                context: "SplitConformalThreshold::calibrate::scores_bg",
            });
        }
        if let Some(sp) = scores_pos {
            if sp.is_empty() {
                return Err(InklingCompilerError::EmptyInput {
                    context: "SplitConformalThreshold::calibrate::scores_pos",
                });
            }
            if sp.iter().any(|v| !v.is_finite()) {
                return Err(InklingCompilerError::NonFinite {
                    context: "SplitConformalThreshold::calibrate::scores_pos",
                });
            }
        }

        let mut sorted_bg = scores_bg.to_vec();
        sorted_bg.sort_by(f64::total_cmp);
        let n = sorted_bg.len();
        let m = n + 1;
        let mut tail_count = ((m as f64) * alpha).round() as usize;
        if (tail_count as f64) / (m as f64) > alpha {
            tail_count = tail_count.saturating_sub(1);
        }
        let mut rank_1based = m - tail_count;
        let clamped_to_max_bg = rank_1based > n && !strict_infinite_tail;
        if clamped_to_max_bg {
            rank_1based = n;
        }
        let threshold = if rank_1based <= n {
            sorted_bg[rank_1based - 1]
        } else {
            f64::INFINITY
        };
        let certified_fpr_bound = ((m - rank_1based.min(m)) as f64) / (m as f64);
        let bg_exceed = sorted_bg.iter().filter(|&&s| s > threshold).count();
        let empirical_fpr = (bg_exceed as f64) / (n as f64);

        let (empirical_tpr, min_pos_margin) = if let Some(sp) = scores_pos {
            let hits = sp.iter().filter(|&&p| p > threshold).count();
            let min_p = sp.iter().copied().fold(f64::INFINITY, f64::min);
            (
                Some((hits as f64) / (sp.len() as f64)),
                Some(min_p - threshold),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            threshold,
            alpha,
            certified_fpr_bound,
            empirical_fpr,
            empirical_tpr,
            min_pos_margin,
            n_bg: n,
            rank_index_1based: rank_1based,
            clamped_to_max_bg,
        })
    }

    /// Enforce `Spec 02 §1` Gate-1 conformal significance requirement (`alpha <= 0.005` and un-clamped finite tail).
    pub fn verify_gate1(&self) -> Result<(), InklingCompilerError> {
        if self.alpha > MAX_GATE1_CONFORMAL_ALPHA {
            return Err(InklingCompilerError::InvalidSpec {
                context: "SplitConformalThreshold::verify_gate1",
                reason: format!(
                    "alpha ({}) exceeds Gate-1 ceiling ({MAX_GATE1_CONFORMAL_ALPHA})",
                    self.alpha
                ),
            });
        }
        if !self.threshold.is_finite() || self.certified_fpr_bound > self.alpha + 1e-15 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "SplitConformalThreshold::verify_gate1",
                reason: format!(
                    "insufficient calibration background samples (n_bg={}) for certified alpha={}",
                    self.n_bg, self.alpha
                ),
            });
        }
        Ok(())
    }
}

/// Verify that training and conformal-calibration folds share `0` repository identifiers (`Spec 02 §1`).
pub fn verify_disjoint_repo_groups(
    train_repo_ids: &[usize],
    cal_repo_ids: &[usize],
) -> Result<(), InklingCompilerError> {
    let mut tr_set: Vec<usize> = train_repo_ids.to_vec();
    tr_set.sort_unstable();
    tr_set.dedup();
    for &cid in cal_repo_ids {
        if tr_set.binary_search(&cid).is_ok() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "verify_disjoint_repo_groups",
                reason: format!(
                    "shared repo identifier {cid} violates Leave-Repo-Out conformal split"
                ),
            });
        }
    }
    Ok(())
}

/// Leave-Repo-Out / group cross-validation conformal diode report (`Spec 02 §1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConformalRepoCvReport {
    pub alpha: f64,
    pub num_repo_groups: usize,
    pub pooled_conformal: SplitConformalThreshold,
    pub out_of_fold_bg_fpr: f64,
    pub out_of_fold_pos_tpr: f64,
    pub min_out_of_fold_pos_margin: f64,
    pub gate1_conformal_passed: bool,
}

/// Evaluate Leave-Repo-Out group cross-validation + Vovk `(n + 1)` conformal calibration (`alpha <= 0.005`),
/// guaranteeing `0` shared repo identifiers between train folds (`pos_tr ∪ neg_tr ∪ bg_tr`) and held-out
/// calibration/evaluation folds (`M-2`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_conformal_diode_repo_cv(
    x_pos: &StateMatrix,
    pos_repo_ids: &[usize],
    x_neg: &StateMatrix,
    neg_repo_ids: &[usize],
    x_bg: &StateMatrix,
    bg_repo_ids: &[usize],
    diode: &DiodeTargets,
    alpha: f64,
) -> Result<ConformalRepoCvReport, InklingCompilerError> {
    evaluate_conformal_diode_repo_cv_with_midpoints(
        x_pos,
        pos_repo_ids,
        x_neg,
        neg_repo_ids,
        x_bg,
        bg_repo_ids,
        None,
        None,
        diode,
        alpha,
    )
}

/// Like [`evaluate_conformal_diode_repo_cv`], additionally filtering optional `pair_midpoints` by
/// `midpoint_repo_ids` inside each fold so Leave-Repo-Out conformal calibration evaluates the exact
/// same fitting procedure (`xn_eff` + in-fold `pair_midpoints`, quantized to `f32`) as the deployed slot (`B13.3`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_conformal_diode_repo_cv_with_midpoints(
    x_pos: &StateMatrix,
    pos_repo_ids: &[usize],
    x_neg: &StateMatrix,
    neg_repo_ids: &[usize],
    x_bg: &StateMatrix,
    bg_repo_ids: &[usize],
    pair_midpoints: Option<&StateMatrix>,
    midpoint_repo_ids: Option<&[usize]>,
    diode: &DiodeTargets,
    alpha: f64,
) -> Result<ConformalRepoCvReport, InklingCompilerError> {
    diode.verify()?;
    if alpha <= 0.0 || alpha > MAX_GATE1_CONFORMAL_ALPHA || !alpha.is_finite() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "evaluate_conformal_diode_repo_cv",
            reason: format!(
                "alpha ({alpha}) must lie in (0.0, {MAX_GATE1_CONFORMAL_ALPHA}] per Spec 02 §1"
            ),
        });
    }
    let d = x_pos.hidden_dim();
    if x_neg.hidden_dim() != d
        || x_bg.hidden_dim() != d
        || pair_midpoints.is_some_and(|pm| pm.hidden_dim() != d)
    {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "evaluate_conformal_diode_repo_cv::hidden_dim",
            expected: d,
            actual: x_neg.hidden_dim().min(x_bg.hidden_dim()),
        });
    }
    if pos_repo_ids.len() != x_pos.nrows()
        || neg_repo_ids.len() != x_neg.nrows()
        || bg_repo_ids.len() != x_bg.nrows()
    {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "evaluate_conformal_diode_repo_cv::repo_ids",
            expected: x_pos.nrows() + x_neg.nrows() + x_bg.nrows(),
            actual: pos_repo_ids.len() + neg_repo_ids.len() + bg_repo_ids.len(),
        });
    }
    if let Some(pm) = pair_midpoints {
        let Some(pm_repos) = midpoint_repo_ids else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "evaluate_conformal_diode_repo_cv::midpoint_repo_ids",
                reason: "pair_midpoints requires midpoint_repo_ids to enforce fold disjointness"
                    .to_string(),
            });
        };
        if pm_repos.len() != pm.nrows() {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "evaluate_conformal_diode_repo_cv::midpoint_repo_ids",
                expected: pm.nrows(),
                actual: pm_repos.len(),
            });
        }
    }

    let mut all_repos: Vec<usize> = pos_repo_ids
        .iter()
        .chain(neg_repo_ids.iter())
        .chain(bg_repo_ids.iter())
        .copied()
        .collect();
    all_repos.sort_unstable();
    all_repos.dedup();
    if all_repos.len() < 2 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "evaluate_conformal_diode_repo_cv",
            reason: "Leave-Repo-Out conformal CV requires at least 2 distinct repo groups"
                .to_string(),
        });
    }

    let mut oof_bg_scores = Vec::with_capacity(x_bg.nrows());
    let mut oof_pos_scores = Vec::with_capacity(x_pos.nrows());

    for &heldout_repo in &all_repos {
        let p_tr_idx: Vec<usize> = (0..x_pos.nrows())
            .filter(|&i| pos_repo_ids[i] != heldout_repo)
            .collect();
        let p_va_idx: Vec<usize> = (0..x_pos.nrows())
            .filter(|&i| pos_repo_ids[i] == heldout_repo)
            .collect();
        let n_tr_idx: Vec<usize> = (0..x_neg.nrows())
            .filter(|&i| neg_repo_ids[i] != heldout_repo)
            .collect();
        let b_tr_idx: Vec<usize> = (0..x_bg.nrows())
            .filter(|&i| bg_repo_ids[i] != heldout_repo)
            .collect();
        let b_va_idx: Vec<usize> = (0..x_bg.nrows())
            .filter(|&i| bg_repo_ids[i] == heldout_repo)
            .collect();
        if p_tr_idx.is_empty() || n_tr_idx.is_empty() || b_tr_idx.is_empty() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "evaluate_conformal_diode_repo_cv",
                reason: format!(
                    "holding out repo {heldout_repo} left an empty training split (pos_tr={}, neg_tr={}, bg_tr={})",
                    p_tr_idx.len(),
                    n_tr_idx.len(),
                    b_tr_idx.len()
                ),
            });
        }
        let mut tr_repos: Vec<usize> = p_tr_idx
            .iter()
            .map(|&i| pos_repo_ids[i])
            .chain(n_tr_idx.iter().map(|&i| neg_repo_ids[i]))
            .chain(b_tr_idx.iter().map(|&i| bg_repo_ids[i]))
            .collect();

        let pm_tr_owned = if let (Some(pm), Some(pm_repos)) = (pair_midpoints, midpoint_repo_ids) {
            let pm_idx: Vec<usize> = (0..pm.nrows())
                .filter(|&i| pm_repos[i] != heldout_repo)
                .collect();
            tr_repos.extend(pm_idx.iter().map(|&i| pm_repos[i]));
            if pm_idx.is_empty() {
                None
            } else {
                Some(slice_rows(pm, &pm_idx, "conformal_cv_pm_tr")?)
            }
        } else {
            None
        };
        verify_disjoint_repo_groups(&tr_repos, &[heldout_repo])?;

        let xp_tr = slice_rows(x_pos, &p_tr_idx, "conformal_cv_xp_tr")?;
        let xn_tr = slice_rows(x_neg, &n_tr_idx, "conformal_cv_xn_tr")?;
        let xb_tr = slice_rows(x_bg, &b_tr_idx, "conformal_cv_xb_tr")?;
        let fit = fit_subcone_bank(&xp_tr, &xn_tr, &xb_tr, diode, pm_tr_owned.as_ref())?;
        let fit_wg_f32: Vec<Vec<f64>> = fit
            .w_gates
            .iter()
            .map(|wg| wg.iter().map(|&v| f64::from(v as f32)).collect())
            .collect();
        let fit_wu_f32: Vec<Vec<f64>> = fit
            .w_ups
            .iter()
            .map(|wu| wu.iter().map(|&v| f64::from(v as f32)).collect())
            .collect();

        if !b_va_idx.is_empty() {
            let xb_va = slice_rows(x_bg, &b_va_idx, "conformal_cv_xb_va")?;
            let (bg_g, _) = eval_patch_bank(
                &xb_va,
                &fit_wg_f32,
                &fit_wu_f32,
                diode.gate_softcap,
                diode.up_softcap,
            );
            oof_bg_scores.extend(bg_g);
        }
        if !p_va_idx.is_empty() {
            let xp_va = slice_rows(x_pos, &p_va_idx, "conformal_cv_xp_va")?;
            let (pos_g, _) = eval_patch_bank(
                &xp_va,
                &fit_wg_f32,
                &fit_wu_f32,
                diode.gate_softcap,
                diode.up_softcap,
            );
            oof_pos_scores.extend(pos_g);
        }
    }

    let pooled_conformal =
        SplitConformalThreshold::calibrate(&oof_bg_scores, Some(&oof_pos_scores), alpha, false)?;
    let oof_bg_fpr = pooled_conformal.empirical_fpr;
    let oof_pos_tpr = pooled_conformal.empirical_tpr.unwrap_or(0.0);
    let min_margin = pooled_conformal.min_pos_margin.unwrap_or(f64::NEG_INFINITY);
    let gate1_conformal_passed = pooled_conformal.certified_fpr_bound <= alpha + 1e-15
        && oof_pos_tpr >= 1.0 - 1e-12
        && min_margin > 0.0;

    Ok(ConformalRepoCvReport {
        alpha,
        num_repo_groups: all_repos.len(),
        pooled_conformal,
        out_of_fold_bg_fpr: oof_bg_fpr,
        out_of_fold_pos_tpr: oof_pos_tpr,
        min_out_of_fold_pos_margin: min_margin,
        gate1_conformal_passed,
    })
}

/// Receipt for Shannon-entropy-weighted chain-rule KL ($\overline{\mathrm{KL}}_H$, `Spec 02 §1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntropyWeightedKlReport {
    /// $\overline{\mathrm{KL}}_H = \frac{\sum_t H(P_t)\,\mathrm{KL}(P_t \| Q_t)}{\sum_t H(P_t)}$ in nats.
    pub kl_h_nats: f64,
    pub unweighted_mean_kl_nats: f64,
    pub max_step_kl_nats: f64,
    pub total_entropy_nats: f64,
    pub num_tokens: usize,
    pub budget_nats: f64,
    pub within_budget: bool,
}

fn log_softmax_row(row: &[f64], logit_softcap: Option<f64>) -> Vec<f64> {
    let mapped: Vec<f64> = match logit_softcap {
        Some(cap) => row.iter().map(|&z| cap * (z / cap).tanh()).collect(),
        None => row.to_vec(),
    };
    let max_z = mapped.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = mapped.iter().map(|&z| (z - max_z).exp()).sum();
    let lse = max_z + sum_exp.ln();
    mapped.into_iter().map(|z| z - lse).collect()
}

/// Compute Shannon-entropy-weighted chain-rule KL ($\overline{\mathrm{KL}}_H = \frac{\sum_t H(P_t)\,\mathrm{KL}(P_t \| Q_t)}{\sum_t H(P_t)}$)
/// from `[num_tokens, vocab]` base and patched logits (optionally applying `30 * tanh(z / 30)` softcapping),
/// eliminating `H ~ 0` deterministic syntax-token dilution (`Spec 02 §1`).
pub fn shannon_entropy_weighted_kl_from_logits(
    base_logits: &StateMatrix,
    patched_logits: &StateMatrix,
    logit_softcap: Option<f64>,
    budget_nats: f64,
) -> Result<EntropyWeightedKlReport, InklingCompilerError> {
    let t_cnt = base_logits.nrows();
    let v_cnt = base_logits.hidden_dim();
    if patched_logits.nrows() != t_cnt || patched_logits.hidden_dim() != v_cnt {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "shannon_entropy_weighted_kl_from_logits",
            expected: t_cnt * v_cnt,
            actual: patched_logits.nrows() * patched_logits.hidden_dim(),
        });
    }
    if let Some(cap) = logit_softcap {
        if !cap.is_finite() || cap <= 0.0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "shannon_entropy_weighted_kl_from_logits",
                reason: format!("logit_softcap ({cap}) must be finite and > 0"),
            });
        }
    }
    if !budget_nats.is_finite() || budget_nats < 0.0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "shannon_entropy_weighted_kl_from_logits",
            reason: format!("budget_nats ({budget_nats}) must be finite and >= 0"),
        });
    }

    let mut weighted_kl_sum = 0.0_f64;
    let mut entropy_sum = 0.0_f64;
    let mut unweighted_kl_sum = 0.0_f64;
    let mut max_step_kl = 0.0_f64;

    for t in 0..t_cnt {
        let log_p = log_softmax_row(base_logits.row(t), logit_softcap);
        let log_q = log_softmax_row(patched_logits.row(t), logit_softcap);
        let mut h_t = 0.0_f64;
        let mut kl_t = 0.0_f64;
        for (&lp, &lq) in log_p.iter().zip(log_q.iter()) {
            let p = lp.exp();
            if p > 0.0 {
                h_t -= p * lp;
                kl_t += p * (lp - lq);
            }
        }
        let h_t = h_t.max(0.0);
        let kl_t = kl_t.max(0.0);
        entropy_sum += h_t;
        weighted_kl_sum += h_t * kl_t;
        unweighted_kl_sum += kl_t;
        max_step_kl = max_step_kl.max(kl_t);
    }

    let unweighted_mean_kl = unweighted_kl_sum / (t_cnt as f64);
    let kl_h = if entropy_sum > 1e-15 {
        weighted_kl_sum / entropy_sum
    } else {
        unweighted_mean_kl
    };

    Ok(EntropyWeightedKlReport {
        kl_h_nats: kl_h,
        unweighted_mean_kl_nats: unweighted_mean_kl,
        max_step_kl_nats: max_step_kl,
        total_entropy_nats: entropy_sum,
        num_tokens: t_cnt,
        budget_nats,
        within_budget: kl_h <= budget_nats,
    })
}

/// Compute Shannon-entropy-weighted chain-rule KL ($\overline{\mathrm{KL}}_H$) directly from
/// normalized probability distributions `base_probs` ($P_t$) and `patched_probs` ($Q_t$) of shape `[T, V]`.
pub fn shannon_entropy_weighted_kl_from_probs(
    base_probs: &StateMatrix,
    patched_probs: &StateMatrix,
    budget_nats: f64,
) -> Result<EntropyWeightedKlReport, InklingCompilerError> {
    let t_cnt = base_probs.nrows();
    let v_cnt = base_probs.hidden_dim();
    if patched_probs.nrows() != t_cnt || patched_probs.hidden_dim() != v_cnt {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "shannon_entropy_weighted_kl_from_probs",
            expected: t_cnt * v_cnt,
            actual: patched_probs.nrows() * patched_probs.hidden_dim(),
        });
    }
    if !budget_nats.is_finite() || budget_nats < 0.0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "shannon_entropy_weighted_kl_from_probs",
            reason: format!("budget_nats ({budget_nats}) must be finite and >= 0"),
        });
    }

    let mut weighted_kl_sum = 0.0_f64;
    let mut entropy_sum = 0.0_f64;
    let mut unweighted_kl_sum = 0.0_f64;
    let mut max_step_kl = 0.0_f64;

    for t in 0..t_cnt {
        let p_row = base_probs.row(t);
        let q_row = patched_probs.row(t);
        let p_sum: f64 = p_row.iter().sum();
        let q_sum: f64 = q_row.iter().sum();
        if p_row.iter().any(|&v| v < -1e-12)
            || q_row.iter().any(|&v| v < -1e-12)
            || (p_sum - 1.0).abs() > 1e-4
            || (q_sum - 1.0).abs() > 1e-4
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "shannon_entropy_weighted_kl_from_probs",
                reason: format!(
                    "step {t} rows must be valid simplex probability distributions (sums=({p_sum:.6}, {q_sum:.6}))"
                ),
            });
        }
        let mut h_t = 0.0_f64;
        let mut kl_t = 0.0_f64;
        for (&p_raw, &q_raw) in p_row.iter().zip(q_row.iter()) {
            let p = p_raw.max(0.0) / p_sum;
            let q = (q_raw.max(0.0) / q_sum).max(1e-30);
            if p > 0.0 {
                let lp = p.ln();
                h_t -= p * lp;
                kl_t += p * (lp - q.ln());
            }
        }
        let h_t = h_t.max(0.0);
        let kl_t = kl_t.max(0.0);
        entropy_sum += h_t;
        weighted_kl_sum += h_t * kl_t;
        unweighted_kl_sum += kl_t;
        max_step_kl = max_step_kl.max(kl_t);
    }

    let unweighted_mean_kl = unweighted_kl_sum / (t_cnt as f64);
    let kl_h = if entropy_sum > 1e-15 {
        weighted_kl_sum / entropy_sum
    } else {
        unweighted_mean_kl
    };

    Ok(EntropyWeightedKlReport {
        kl_h_nats: kl_h,
        unweighted_mean_kl_nats: unweighted_mean_kl,
        max_step_kl_nats: max_step_kl,
        total_entropy_nats: entropy_sum,
        num_tokens: t_cnt,
        budget_nats,
        within_budget: kl_h <= budget_nats,
    })
}
