use super::*;

pub(super) fn build_non_cloned_unembed_faer<U: VocabRowSource + ?Sized>(
    unembed_weight: &U,
    unpadded_limit: usize,
    excluded_ids: &BTreeSet<u32>,
) -> Option<Mat<f64>> {
    let keep_ids = unembed_weight.available_competitor_ids(unpadded_limit, excluded_ids);
    if keep_ids.is_empty() {
        return None;
    }
    let d = unembed_weight.hidden_dim();
    Some(Mat::from_fn(keep_ids.len(), d, |i, j| {
        unembed_weight
            .get_row(keep_ids[i])
            .expect("available_competitor_ids returned missing row")[j]
    }))
}

pub(super) fn max_base_logits_against_kept(y_mat: &StateMatrix, u_kept: Option<&Mat<f64>>) -> Vec<f64> {
    let n = y_mat.nrows();
    let Some(uk) = u_kept else {
        return vec![0.0_f64; n];
    };
    let y_f = y_mat.to_faer();
    let mut logits = Mat::<f64>::zeros(n, uk.nrows());
    matmul(
        logits.as_mut(),
        Accum::Replace,
        y_f.as_ref(),
        uk.as_ref().transpose(),
        1.0,
        Par::rayon(0),
    );
    (0..n)
        .map(|r| {
            (0..uk.nrows())
                .map(|c| logits[(r, c)])
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .collect()
}

/// Full-rank (`rtol = 1e-12`) multi-depth Fisher-whitened unembed row solver with `0.35` normalized
/// semantic tool-name contrast prior (`u_semantic_prior`), depth-bucket (`Turn 1 / 4 / 7+`) drift
/// cancellation, Gaussian tail calibration, and 64-step worst-violator polish.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_calibrated_unembed_row(
    y_pos: &StateMatrix,
    neg_groups_with_ceilings: &[(&StateMatrix, f64)],
    u_donor: &[f64],
    pos_floor: f64,
    u_semantic_prior: Option<&[f64]>,
    pos_depth_buckets: Option<&[IsaDepthBucket]>,
    pos_group_ids: Option<&[usize]>,
    depth_drift_weight: f64,
    tail_z_pos: f64,
    tail_z_neg: f64,
    within_weight: f64,
) -> Result<Vec<f64>, InklingCompilerError> {
    let d = y_pos.hidden_dim();
    let pos_groups: Vec<StateMatrix> = split_spherical_subcones(y_pos, 3, 0.90, 2)?
        .into_iter()
        .map(|idxs| slice_rows(y_pos, &idxs, "unembed_pos_subcone"))
        .collect::<Result<Vec<_>, _>>()?;

    let mut extra_rows_data = u_donor.to_vec();
    let mut extra_nrows = 1usize;
    if let Some(sem) = u_semantic_prior {
        extra_rows_data.extend_from_slice(sem);
        extra_nrows += 1;
    }
    let extra_mat = StateMatrix::try_new("unembed_priors", extra_nrows, d, extra_rows_data)?;

    let mut basis_blocks: Vec<&StateMatrix> = vec![y_pos];
    for &(ng, _) in neg_groups_with_ceilings {
        basis_blocks.push(ng);
    }
    basis_blocks.push(&extra_mat);
    let basis = row_subspace_basis(&basis_blocks, 1e-12)?;
    let r = basis.rank();

    let zp_list: Vec<Mat<f64>> = pos_groups
        .iter()
        .map(|pg| project_rows_onto_basis(pg, &basis))
        .collect();
    let zn_list: Vec<Mat<f64>> = neg_groups_with_ceilings
        .iter()
        .map(|&(ng, _)| project_rows_onto_basis(ng, &basis))
        .collect();
    let neg_ceilings: Vec<f64> = neg_groups_with_ceilings.iter().map(|&(_, c)| c).collect();

    let zp_all = project_rows_onto_basis(y_pos, &basis);
    let zn_tot: usize = zn_list.iter().map(Mat::nrows).sum();
    let mut zn_all = Mat::<f64>::zeros(zn_tot, r);
    let mut row_c = 0usize;
    for ng in &zn_list {
        for i in 0..ng.nrows() {
            for j in 0..r {
                zn_all[(row_c, j)] = ng[(i, j)];
            }
            row_c += 1;
        }
    }

    let z_donor = basis.coords(u_donor);
    let d_pos_min = matvec_faer(&zp_all, &z_donor)
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    let d_neg_max = matvec_faer(&zn_all, &z_donor)
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);

    let mut z_prior = if d_pos_min > 0.0 && d_neg_max < -0.5 && (d_pos_min - d_neg_max) > 1.5 {
        z_donor.iter().map(|&v| 0.25 * v).collect()
    } else {
        vec![0.0_f64; r]
    };
    if let Some(sem) = u_semantic_prior {
        let z_sem = basis.coords(sem);
        let sem_norm = l2_norm(&z_sem);
        if sem_norm > 1e-12 {
            for j in 0..r {
                z_prior[j] += 0.35 * (z_sem[j] / sem_norm);
            }
        }
    }

    let mut cov_w = Mat::<f64>::zeros(r, r);
    let mut total_n = 0usize;
    let mut cov_terms = 0usize;
    if zp_all.nrows() > 1 {
        add_centered_cov_scaled(&mut cov_w, &zp_all, 1.0 / ((zp_all.nrows() - 1) as f64));
        cov_terms += 1;
    }
    for z_blk in zp_list.iter().chain(zn_list.iter()) {
        total_n += z_blk.nrows();
        if z_blk.nrows() > 1 {
            add_centered_cov_scaled(&mut cov_w, z_blk, 1.0 / ((z_blk.nrows() - 1) as f64));
            cov_terms += 1;
        }
    }

    let mut cov_depth = Mat::<f64>::zeros(r, r);
    if let Some(buckets) = pos_depth_buckets {
        if buckets.len() != zp_all.nrows() {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "solve_calibrated_unembed_row::pos_depth_buckets",
                expected: zp_all.nrows(),
                actual: buckets.len(),
            });
        }
        let mu_all = mat_row_mean(&zp_all);
        let mut drift_rows: Vec<Vec<f64>> = Vec::new();
        for b in IsaDepthBucket::ALL {
            let b_idxs: Vec<usize> = (0..zp_all.nrows())
                .filter(|&i| buckets[i] == b)
                .collect();
            if b_idxs.is_empty() {
                continue;
            }
            let zb = Mat::from_fn(b_idxs.len(), r, |i, j| zp_all[(b_idxs[i], j)]);
            if pos_group_ids.is_none() && zb.nrows() > 1 {
                add_centered_cov_scaled(&mut cov_w, &zb, 1.0 / ((zb.nrows() - 1) as f64));
                cov_terms += 1;
            }
            let mu_b = mat_row_mean(&zb);
            drift_rows.push((0..r).map(|j| mu_b[j] - mu_all[j]).collect());
        }
        if let Some(gids) = pos_group_ids {
            if gids.len() != zp_all.nrows() {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "solve_calibrated_unembed_row::pos_group_ids",
                    expected: zp_all.nrows(),
                    actual: gids.len(),
                });
            }
            // Depth-bucketed within-group covariance + per-group depth-drift deltas (`Turn 1 / 4 / 7+ / >= 8,192`):
            let mut unique_g: Vec<usize> = gids.to_vec();
            unique_g.sort_unstable();
            unique_g.dedup();
            for &gid in &unique_g {
                let g_idxs: Vec<usize> = (0..zp_all.nrows()).filter(|&i| gids[i] == gid).collect();
                if g_idxs.is_empty() {
                    continue;
                }
                let zg = Mat::from_fn(g_idxs.len(), r, |i, j| zp_all[(g_idxs[i], j)]);
                let mu_g = mat_row_mean(&zg);
                for b in IsaDepthBucket::ALL {
                    let gb_idxs: Vec<usize> = g_idxs
                        .iter()
                        .copied()
                        .filter(|&i| buckets[i] == b)
                        .collect();
                    if gb_idxs.is_empty() {
                        continue;
                    }
                    let zgb = Mat::from_fn(gb_idxs.len(), r, |i, j| zp_all[(gb_idxs[i], j)]);
                    if zgb.nrows() > 1 {
                        add_centered_cov_scaled(
                            &mut cov_w,
                            &zgb,
                            1.0 / ((zgb.nrows() - 1) as f64),
                        );
                        cov_terms += 1;
                    }
                    let mu_gb = mat_row_mean(&zgb);
                    drift_rows.push((0..r).map(|j| mu_gb[j] - mu_g[j]).collect());
                }
            }
        }
        if !drift_rows.is_empty() {
            let d_mat = Mat::from_fn(drift_rows.len(), r, |i, j| drift_rows[i][j]);
            add_outer_gram_scaled(&mut cov_depth, &d_mat, 1.0 / (drift_rows.len() as f64));
        }
    }

    let inv_blks = 1.0 / (cov_terms.max(1) as f64);
    for i in 0..r {
        for j in 0..r {
            cov_w[(i, j)] *= inv_blks;
        }
    }
    let trace_cov: f64 = (0..r).map(|i| cov_w[(i, i)]).sum();
    let iso_var = trace_cov / (total_n.min(r).max(1) as f64);
    let ridge = (2.0 * iso_var).max(1e-2);

    let mut gram = Mat::<f64>::zeros(r, r);
    add_outer_gram_scaled(&mut gram, &zp_all, 1.0 / (zp_all.nrows() as f64));
    add_outer_gram_scaled(&mut gram, &zn_all, 1.0 / (zn_all.nrows() as f64));
    let d_weight = depth_drift_weight.max(0.0);
    for i in 0..r {
        for j in 0..r {
            gram[(i, j)] += within_weight * cov_w[(i, j)] + d_weight * cov_depth[(i, j)];
        }
        gram[(i, i)] += ridge;
    }

    let k_means = zp_list.len() + zn_list.len();
    let mut mean_vecs = Vec::with_capacity(k_means);
    for pg in &zp_list {
        mean_vecs.push(mat_row_mean(pg));
    }
    for ng in &zn_list {
        mean_vecs.push(mat_row_mean(ng));
    }
    let means_t = Mat::from_fn(r, k_means, |i, k| mean_vecs[k][i]);
    let u_dirs_t = solve_linear_mat(&gram, &means_t, "solve_calibrated_unembed_row::gram")?;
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

    let means_z_prior = matvec_faer(&means, &z_prior);
    let mut init_rhs = Vec::with_capacity(k_means);
    for &mp in means_z_prior.iter().take(zp_list.len()) {
        init_rhs.push((pos_floor + 2.2) - mp);
    }
    for (idx, &c) in neg_ceilings.iter().enumerate() {
        init_rhs.push((c - 2.5) - means_z_prior[zp_list.len() + idx]);
    }
    let mut coeffs = solve_linear_vec(&m_gram, &init_rhs, "solve_calibrated_unembed_row::m_gram")?;
    let coeffs_to_theta = |c: &[f64]| -> Vec<f64> {
        (0..r)
            .map(|i| z_prior[i] + (0..k_means).map(|k| u_dirs_t[(i, k)] * c[k]).sum::<f64>())
            .collect()
    };
    let mut theta = coeffs_to_theta(&coeffs);

    for _ in 0..16 {
        let mut d_pos_list = Vec::with_capacity(zp_list.len());
        for pg in &zp_list {
            let pv = matvec_faer(pg, &theta);
            let (p_min, _, p_mean, p_std) = stats_min_max_mean_std_pop(&pv);
            d_pos_list.push(((pos_floor + 0.45) - p_min.min(p_mean - tail_z_pos * p_std)).max(0.0));
        }
        let mut d_neg_list = Vec::with_capacity(zn_list.len());
        for (ng, &cv) in zn_list.iter().zip(&neg_ceilings) {
            let nv = matvec_faer(ng, &theta);
            let (_, n_max, n_mean, n_std) = stats_min_max_mean_std_pop(&nv);
            d_neg_list.push(((cv - 0.45) - n_max.max(n_mean + tail_z_neg * n_std)).min(0.0));
        }
        if d_pos_list.iter().all(|&dp| dp <= 0.0) && d_neg_list.iter().all(|&dn| dn >= 0.0) {
            break;
        }
        let mut delta_rhs = Vec::with_capacity(k_means);
        delta_rhs.extend_from_slice(&d_pos_list);
        delta_rhs.extend_from_slice(&d_neg_list);
        let dc = solve_linear_vec(&m_gram, &delta_rhs, "solve_calibrated_unembed_row::tail")?;
        for k in 0..k_means {
            coeffs[k] += dc[k];
        }
        theta = coeffs_to_theta(&coeffs);
    }

    for _ in 0..64 {
        let pv_all = matvec_faer(&zp_all, &theta);
        let mut max_pos_def = f64::NEG_INFINITY;
        let mut pos_idx = 0usize;
        for (i, &pv) in pv_all.iter().enumerate() {
            let def = (pos_floor + 0.25) - pv;
            if def > max_pos_def {
                max_pos_def = def;
                pos_idx = i;
            }
        }
        let mut worst_neg_exc = -1.0_f64;
        let mut worst_neg_vec: Option<Vec<f64>> = None;
        for (ng, &cv) in zn_list.iter().zip(&neg_ceilings) {
            let nv = matvec_faer(ng, &theta);
            for (i, &val) in nv.iter().enumerate() {
                let exc = val - (cv - 0.25);
                if exc > worst_neg_exc {
                    worst_neg_exc = exc;
                    worst_neg_vec = Some((0..r).map(|j| ng[(i, j)]).collect());
                }
            }
        }
        if max_pos_def <= 0.0 && worst_neg_exc <= 0.0 {
            break;
        }
        if max_pos_def >= worst_neg_exc {
            let z_v: Vec<f64> = (0..r).map(|j| zp_all[(pos_idx, j)]).collect();
            let sd = solve_linear_vec(&gram, &z_v, "solve_calibrated_unembed_row::polish_pos")?;
            let denom = dot_f64(&z_v, &sd).max(1e-12);
            for j in 0..r {
                theta[j] += (max_pos_def / denom) * sd[j];
            }
        } else if let Some(z_v) = worst_neg_vec {
            let sd = solve_linear_vec(&gram, &z_v, "solve_calibrated_unembed_row::polish_neg")?;
            let denom = dot_f64(&z_v, &sd).max(1e-12);
            for j in 0..r {
                theta[j] -= (worst_neg_exc / denom) * sd[j];
            }
        }
    }
    Ok(basis.lift(&theta))
}

/// Compile inbound `<|message_{child,parent}|>` (`200042` from donor `200003` `TOK_MESSAGE_TOOL`,
/// `200044` from donor `200000` `TOK_MESSAGE_USER`) vocabulary patches with `unembed_row = None`.
pub fn compile_role_envelope_vocab_patches<E: VocabRowSource + ?Sized>(
    embed_weight: &E,
    tint_ids_by_role: &BTreeMap<ExoRoleEnvelope, Vec<u32>>,
    unembed_limit: usize,
    embed_norm_weight: Option<&[f64]>,
    tint_alpha: f64,
    eps: f64,
) -> Result<Vec<WireVocabChannelPatchJson>, InklingCompilerError> {
    let d = embed_weight.hidden_dim();
    let limit = unembed_limit.min(INKLING_UNPADDED_VOCAB_SIZE) as u32;
    let bounds = verify_exo_isa_in_bounds_with_limit(limit)?;

    let common_role_donors = build_common_embed_donor_basis(
        embed_weight,
        &[
            TOK_MESSAGE_TOOL,
            TOK_MESSAGE_USER,
            TOK_INVOKE_TOOL_JSON,
            TOK_INVOKE_TOOL_TEXT,
        ],
        embed_norm_weight,
        eps,
    )?;
    let mut role_qr_bank = Vec::new();
    let mut out = Vec::with_capacity(bounds.cloned_roles.len());
    for role in bounds.cloned_roles {
        let Some(tids) = tint_ids_by_role.get(&role) else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_role_envelope_vocab_patches",
                reason: format!("missing tint_ids_by_role for {}", role.as_str()),
            });
        };
        let donor_id = match role {
            ExoRoleEnvelope::Child => TOK_MESSAGE_TOOL,
            ExoRoleEnvelope::Parent => TOK_MESSAGE_USER,
            other => other.donor_token_id(),
        };
        let (e_row, _) = compile_channel_embed_row_with_qr_bank(
            embed_weight,
            donor_id,
            tids,
            tint_alpha,
            embed_norm_weight,
            eps,
            &common_role_donors,
            &mut role_qr_bank,
        )?;
        let embed_f32 = to_sphere_polished_f32(
            &e_row,
            (d as f64).sqrt(),
            "compile_role_envelope_vocab_patches::embed_row",
        )?;
        out.push(WireVocabChannelPatchJson {
            label: format!("role:{}", role.as_str()),
            token_id: role.token_id(),
            token_str: role.token_str().to_string(),
            donor_token_id: donor_id,
            embed_row: embed_f32,
            unembed_row: None,
        });
    }
    Ok(out)
}

/// Options controlling `compile_exo_isa_vocab_patches` (`Wave-9A` defaults: `tint_alpha = 0.60`,
/// `depth_penalty = 8.0`).
#[derive(Debug, Clone, PartialEq)]
pub struct VocabIsaCompileOptions {
    pub tint_alpha: f64,
    pub target_logit_delta: f64,
    pub bg_logit_ceiling: f64,
    pub logit_softcap: f64,
    pub depth_penalty: f64,
    pub conserve_donor_mass: bool,
    pub conserve_joint_mass: bool,
    pub patch_native_text_unembed: bool,
    pub use_semantic_prior: bool,
    pub eps: f64,
}

impl Default for VocabIsaCompileOptions {
    fn default() -> Self {
        Self {
            tint_alpha: 0.60,
            target_logit_delta: 5.5,
            bg_logit_ceiling: -6.0,
            logit_softcap: INKLING_LOGIT_SOFTCAP,
            depth_penalty: 8.0,
            conserve_donor_mass: true,
            conserve_joint_mass: true,
            patch_native_text_unembed: true,
            use_semantic_prior: true,
            eps: INKLING_RMS_EPS,
        }
    }
}

pub(super) fn project_orth_unit_against_axis(v: &[f64], axis_unit: &[f64]) -> Vec<f64> {
    let d = v.len();
    let p1 = dot_f64(v, axis_unit);
    let mut perp: Vec<f64> = (0..d).map(|j| v[j] - p1 * axis_unit[j]).collect();
    let p2 = dot_f64(&perp, axis_unit);
    for j in 0..d {
        perp[j] -= p2 * axis_unit[j];
    }
    if let Some(u) = normalize_unit_vec(&perp) {
        return u;
    }
    for basis_idx in 0..d {
        let mut cand = vec![0.0_f64; d];
        cand[basis_idx] = 1.0;
        let cp1 = dot_f64(&cand, axis_unit);
        for j in 0..d {
            cand[j] -= cp1 * axis_unit[j];
        }
        let cp2 = dot_f64(&cand, axis_unit);
        for j in 0..d {
            cand[j] -= cp2 * axis_unit[j];
        }
        if let Some(u) = normalize_unit_vec(&cand) {
            return u;
        }
    }
    vec![0.0_f64; d]
}

#[inline]
pub(super) fn softcap_logit(raw: f64, cap: f64) -> f64 {
    if cap > 0.0 && cap.is_finite() {
        cap * (raw / cap).tanh()
    } else {
        raw
    }
}

pub(super) const CARRIER_MASS_CONSERVATION_TOL_NATS: f64 = 1e-3;
pub(super) const BG_SOFTCAP_CEILING_TOL_LOGITS: f64 = 1e-4;

pub(super) fn invert_softcap_ceiling(soft_ceil: f64, logit_softcap: f64) -> f64 {
    let ratio = (soft_ceil / logit_softcap).clamp(-0.999_999_999_999, 0.999_999_999_999);
    logit_softcap * ratio.atanh()
}

/// Bisect shared polar angle `theta_0` in `[theta_min, theta_max]` under exact `30 * tanh((y @ u) / 30)`
/// softcapping so `u_c = cos(theta_0) * y_neut_hat + sin(theta_0) * v_perp_c` has **identical** intrinsic
/// carrier cosine across all calibrated opcodes while strictly satisfying **both** donor partition-mass
/// conservation and background-state softcapped logit ceilings (failing closed if infeasible, `B13.4`).
#[allow(clippy::too_many_arguments)]
pub(super) fn bisect_shared_carrier_theta0(
    _y_neut_cal: &[f64],
    y_neut_hat: &[f64],
    y_neut_norm: f64,
    donor_soft_lse: f64,
    target_channels: &[ExoChannel],
    v_perp_by_ch: &BTreeMap<ExoChannel, Vec<f64>>,
    y_bg_and_ceils: Option<(&StateMatrix, &[f64])>,
    logit_softcap: f64,
) -> Result<f64, InklingCompilerError> {
    let theta_min = 0.05_f64;
    let theta_max = std::f64::consts::PI - 0.05_f64;
    let target_single_soft = donor_soft_lse - (target_channels.len() as f64).ln();

    // `g_part(theta)` is strictly monotonically decreasing on `[theta_min, theta_max]`:
    let g_part = |theta: f64| -> f64 {
        softcap_logit(y_neut_norm * theta.cos(), logit_softcap) - target_single_soft
    };

    if g_part(theta_min) < -CARRIER_MASS_CONSERVATION_TOL_NATS
        || g_part(theta_max) > CARRIER_MASS_CONSERVATION_TOL_NATS
    {
        return Err(InklingCompilerError::InvalidSpec {
            context: "bisect_shared_carrier_theta0::donor_partition_infeasible",
            reason: format!(
                "neutral carrier norm {y_neut_norm:.4} cannot match target softcapped logit {target_single_soft:.4} on [{theta_min:.3}, {theta_max:.3}] (g_min={:.4}, g_max={:.4})",
                g_part(theta_min),
                g_part(theta_max)
            ),
        });
    }

    let theta_part = if g_part(theta_min) <= 0.0 {
        theta_min
    } else if g_part(theta_max) >= 0.0 {
        theta_max
    } else {
        let (mut lo, mut hi) = (theta_min, theta_max);
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            if g_part(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };

    if g_part(theta_part).abs() > CARRIER_MASS_CONSERVATION_TOL_NATS {
        return Err(InklingCompilerError::InvalidSpec {
            context: "bisect_shared_carrier_theta0::donor_partition_residual",
            reason: format!(
                "carrier angle {theta_part:.6} violated donor partition conservation (|g_part|={:.4e} > {CARRIER_MASS_CONSERVATION_TOL_NATS:.1e})",
                g_part(theta_part).abs()
            ),
        });
    }

    let Some((y_bg, bg_soft_ceils)) = y_bg_and_ceils else {
        return Ok(theta_part);
    };
    if y_bg.nrows() == 0 {
        return Ok(theta_part);
    }

    let bg_c_dots: Vec<f64> = (0..y_bg.nrows())
        .map(|r| dot_f64(y_bg.row(r), y_neut_hat))
        .collect();
    let bg_p_max: Vec<f64> = (0..y_bg.nrows())
        .map(|r| {
            let yr = y_bg.row(r);
            target_channels
                .iter()
                .map(|ch| dot_f64(yr, &v_perp_by_ch[ch]))
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .collect();

    let bg_violation = |theta: f64| -> f64 {
        let (ct, st) = (theta.cos(), theta.sin());
        let mut worst = f64::NEG_INFINITY;
        for r in 0..y_bg.nrows() {
            let z = ct * bg_c_dots[r] + st * bg_p_max[r];
            worst = worst.max(softcap_logit(z, logit_softcap) - bg_soft_ceils[r]);
        }
        worst
    };

    if bg_violation(theta_part) <= BG_SOFTCAP_CEILING_TOL_LOGITS {
        return Ok(theta_part);
    }

    // Only admit a perturbed angle inside the tight neutral-mass conservation band
    // `|g_part(theta)| <= CARRIER_MASS_CONSERVATION_TOL_NATS`; if no angle satisfies BOTH
    // neutral-mass conservation AND background ceilings, fail closed (`B13.4`).
    let mass_band_half_step = 0.02_f64;
    let lo_band = (theta_part - mass_band_half_step).max(theta_min);
    let hi_band = (theta_part + mass_band_half_step).min(theta_max);
    let mut best_both: Option<f64> = None;
    for i in 0..=128 {
        let cand = lo_band + (hi_band - lo_band) * (i as f64 / 128.0);
        if g_part(cand).abs() <= CARRIER_MASS_CONSERVATION_TOL_NATS * 0.5
            && bg_violation(cand) <= 0.0
            && best_both.is_none_or(|prev| (cand - theta_part).abs() < (prev - theta_part).abs())
        {
            best_both = Some(cand);
        }
    }
    if let Some(ok_theta) = best_both {
        return Ok(ok_theta);
    }

    Err(InklingCompilerError::InvalidSpec {
        context: "bisect_shared_carrier_theta0::joint_mass_and_bg_ceiling_infeasible",
        reason: format!(
            "no carrier angle satisfies both neutral donor partition-mass conservation (theta_part={theta_part:.5}) and background logit ceiling (bg_violation_at_theta_part={:.4})",
            bg_violation(theta_part)
        ),
    })
}
