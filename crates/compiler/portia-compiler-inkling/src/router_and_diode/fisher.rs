use super::*;
use faer::linalg::solvers::Solve;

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
    rhs.push(pos_target);
    rhs.extend(std::iter::repeat_n(neg_ceiling - 2.0, z_ngs.len()));
    let mut coeffs = solve_linear_vec(&m_gram, &rhs, "solve_shrinkage_fisher_gate::m_gram")?;
    let coeffs_to_theta = |c: &[f64]| -> Vec<f64> {
        (0..r)
            .map(|i| (0..k_means).map(|k| u_dirs_t[(i, k)] * c[k]).sum())
            .collect()
    };
    let mut theta = coeffs_to_theta(&coeffs);
    let min_floor = pos_min_floor.unwrap_or((pos_target - 0.8).max(0.5 * pos_target));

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

    // Active-set worst-violator polish using pre-factored `gram` (`O(r^2)` per step)
    // so full-rank background banks (`400+` orthogonal `x_bg` modes) satisfy `g_neg <= neg_ceiling`
    // while keeping `g_pos` inside the Zener Fisher window `[min_floor, pos_ceil]` without scalar blow-up:
    let gram_lu = gram.partial_piv_lu();
    let solve_gram_vec =
        |rhs: &[f64], context: &'static str| -> Result<Vec<f64>, InklingCompilerError> {
            let b = Mat::from_fn(rhs.len(), 1, |i, _| rhs[i]);
            let sol = gram_lu.solve(&b);
            let mut out = Vec::with_capacity(sol.nrows());
            for i in 0..sol.nrows() {
                let v = sol[(i, 0)];
                if !v.is_finite() {
                    return Err(InklingCompilerError::LinearSolveFailed { context });
                }
                out.push(v);
            }
            Ok(out)
        };
    let pos_ceil = pos_target.max(diode::MAX_ZENER_FISHER_GATE_POS);
    let max_polish_iters = (4 * r).clamp(64, 2048);
    for _ in 0..max_polish_iters {
        let p_vals = matvec_faer(&zp, &theta);
        let n_vals = matvec_faer(&zn_all, &theta);
        let (mut worst_p_def, mut p_idx) = (0.0_f64, 0usize);
        let (mut worst_p_exc, mut p_exc_idx) = (0.0_f64, 0usize);
        for (i, &pv) in p_vals.iter().enumerate() {
            let def = (min_floor + 0.08) - pv;
            if def > worst_p_def {
                worst_p_def = def;
                p_idx = i;
            }
            let exc = pv - (pos_ceil - 0.05);
            if exc > worst_p_exc {
                worst_p_exc = exc;
                p_exc_idx = i;
            }
        }
        let (mut worst_n_exc, mut n_idx) = (0.0_f64, 0usize);
        for (i, &nv) in n_vals.iter().enumerate() {
            let exc = nv - (neg_ceiling - 0.08);
            if exc > worst_n_exc {
                worst_n_exc = exc;
                n_idx = i;
            }
        }
        if worst_p_def <= 0.0 && worst_n_exc <= 0.0 && worst_p_exc <= 0.0 {
            break;
        }
        if worst_p_def > 0.0 && worst_p_def >= worst_n_exc {
            let zv: Vec<f64> = (0..r).map(|j| zp[(p_idx, j)]).collect();
            let sd = solve_gram_vec(&zv, "solve_shrinkage_fisher_gate::polish_pos")?;
            let denom = dot_f64(&zv, &sd).max(1e-12);
            for j in 0..r {
                theta[j] += (worst_p_def / denom) * sd[j];
            }
        } else if worst_n_exc > 0.0 {
            let zv: Vec<f64> = (0..r).map(|j| zn_all[(n_idx, j)]).collect();
            let sd = solve_gram_vec(&zv, "solve_shrinkage_fisher_gate::polish_neg")?;
            let denom = dot_f64(&zv, &sd).max(1e-12);
            for j in 0..r {
                theta[j] -= (worst_n_exc / denom) * sd[j];
            }
        } else {
            let zv: Vec<f64> = (0..r).map(|j| zp[(p_exc_idx, j)]).collect();
            let sd = solve_gram_vec(&zv, "solve_shrinkage_fisher_gate::polish_pos_ceil")?;
            let denom = dot_f64(&zv, &sd).max(1e-12);
            for j in 0..r {
                theta[j] -= (0.5 * worst_p_exc / denom) * sd[j];
            }
        }
    }

    let p_vals_emp = matvec_faer(&zp, &theta);
    let p_min_emp = p_vals_emp.iter().copied().fold(f64::INFINITY, f64::min);
    let p_max_emp = p_vals_emp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let n_max_emp = matvec_faer(&zn_all, &theta)
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);
    if (p_min_emp < min_floor || n_max_emp > neg_ceiling) && p_min_emp > 1e-4 && n_max_emp < -1e-4 {
        let raw_scale = 1.0_f64
            .max(min_floor / p_min_emp)
            .max(neg_ceiling.abs() / n_max_emp.abs());
        let max_safe_scale = if p_max_emp > 1e-4 {
            (pos_ceil / p_max_emp).max(1.0)
        } else {
            raw_scale
        };
        let scale = raw_scale.min(max_safe_scale);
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
