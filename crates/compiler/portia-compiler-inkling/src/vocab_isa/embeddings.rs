use super::*;

pub(super) fn normalize_final_states(
    h: &StateMatrix,
    norm_weight: Option<&[f64]>,
    eps: f64,
) -> Result<StateMatrix, InklingCompilerError> {
    let d = h.hidden_dim();
    if let Some(nw) = norm_weight {
        if nw.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "normalize_final_states::norm_weight",
                expected: d,
                actual: nw.len(),
            });
        }
    }
    let mut data = Vec::with_capacity(h.nrows() * d);
    for r in 0..h.nrows() {
        let normed = match norm_weight {
            Some(nw) => weighted_rms_norm(h.row(r), nw, eps)?,
            None => unweighted_rms_norm(h.row(r), eps),
        };
        data.extend_from_slice(&normed);
    }
    Ok(StateMatrix::try_new(
        "normalized_final_states",
        h.nrows(),
        d,
        data,
    )?)
}

pub(super) fn logsumexp_f64(vals: &[f64]) -> f64 {
    let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_v.is_finite() {
        return max_v;
    }
    let sum_exp: f64 = vals.iter().map(|&v| (v - max_v).exp()).sum();
    max_v + sum_exp.ln()
}

/// Linear-probe top-1 separability and Leave-One-Group-Out CV confusion-matrix report on `h_final`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelSeparabilityReport {
    pub in_sample_top1_acc: f64,
    pub cv_top1_acc: f64,
    pub min_channel_cv_acc: f64,
    pub mean_margin: f64,
    pub num_channels: usize,
    pub per_channel_cv_acc: BTreeMap<ExoChannel, f64>,
    pub channel_order: Vec<ExoChannel>,
    /// `[true_cls][pred_cls]` Leave-One-Group-Out (or Hat-LOO) CV confusion matrix aligned with `channel_order`.
    pub cv_confusion_matrix: Vec<Vec<usize>>,
    pub max_off_diagonal_confusions: usize,
}

/// Measure pre-cartridge ridge linear-probe top-1 separability across `ExoChannel` cursors
/// (supporting Leave-Scenario-Group-Out CV via `group_ids_by_channel` or analytical Hat-matrix LOO-CV).
pub fn probe_h_final_channel_separability(
    h_pos_by_channel: &BTreeMap<ExoChannel, StateMatrix>,
    norm_weight: Option<&[f64]>,
    group_ids_by_channel: Option<&BTreeMap<ExoChannel, Vec<usize>>>,
    ridge: f64,
    eps: f64,
) -> Result<ChannelSeparabilityReport, InklingCompilerError> {
    if h_pos_by_channel.len() < 2 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "probe_h_final_channel_separability",
            reason: "requires at least 2 ExoChannels".to_string(),
        });
    }
    let channels: Vec<ExoChannel> = h_pos_by_channel.keys().copied().collect();
    let d = h_pos_by_channel
        .values()
        .next()
        .expect("non-empty")
        .hidden_dim();

    let mut y_blocks = Vec::with_capacity(channels.len());
    let mut labels = Vec::new();
    for (cls_idx, &ch) in channels.iter().enumerate() {
        let hm = &h_pos_by_channel[&ch];
        if hm.hidden_dim() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "probe_h_final_channel_separability",
                expected: d,
                actual: hm.hidden_dim(),
            });
        }
        let yb = normalize_final_states(hm, norm_weight, eps)?;
        labels.extend(std::iter::repeat_n(cls_idx, yb.nrows()));
        y_blocks.push(yb);
    }
    let y_refs: Vec<&StateMatrix> = y_blocks.iter().collect();
    let y_all = StateMatrix::vstack("probe_y_all", &y_refs)?;
    let n_tot = y_all.nrows();
    let n_cls = channels.len();

    let basis = row_subspace_basis(&[&y_all], 1e-12)?;
    let z_all = project_rows_onto_basis(&y_all, &basis);
    let r = z_all.ncols();

    let mut zt_z = Mat::<f64>::zeros(r, r);
    add_outer_gram_scaled(&mut zt_z, &z_all, 1.0);
    let trace_z: f64 = (0..r).map(|i| zt_z[(i, i)]).sum();
    let reg = (ridge * trace_z / (n_tot.min(r).max(1) as f64)).max(1e-6);
    let mut gram = zt_z;
    for i in 0..r {
        gram[(i, i)] += reg;
    }

    let targets = Mat::from_fn(
        n_tot,
        n_cls,
        |row_i, c| {
            if labels[row_i] == c {
                1.0
            } else {
                0.0
            }
        },
    );
    let mut zt_y = Mat::<f64>::zeros(r, n_cls);
    matmul(
        zt_y.as_mut(),
        Accum::Replace,
        z_all.as_ref().transpose(),
        targets.as_ref(),
        1.0,
        Par::Seq,
    );
    let w_in = solve_linear_mat(&gram, &zt_y, "probe_h_final_channel_separability::gram")?;
    let mut scores_in = Mat::<f64>::zeros(n_tot, n_cls);
    matmul(
        scores_in.as_mut(),
        Accum::Replace,
        z_all.as_ref(),
        w_in.as_ref(),
        1.0,
        Par::Seq,
    );

    let argmax_row = |m: &Mat<f64>, row: usize| -> usize {
        (0..m.ncols())
            .max_by(|&a, &b| m[(row, a)].total_cmp(&m[(row, b)]))
            .unwrap_or(0)
    };

    let mut in_hits = 0usize;
    let mut margin_sum = 0.0_f64;
    for row_i in 0..n_tot {
        if argmax_row(&scores_in, row_i) == labels[row_i] {
            in_hits += 1;
        }
        let mut s_row: Vec<f64> = (0..n_cls).map(|c| scores_in[(row_i, c)]).collect();
        s_row.sort_by(|a, b| b.total_cmp(a));
        margin_sum += s_row[0] - s_row[1];
    }

    let cv_preds: Vec<usize> = if let Some(g_map) = group_ids_by_channel {
        let mut g_all = Vec::with_capacity(n_tot);
        for &ch in &channels {
            let Some(gv) = g_map.get(&ch) else {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "probe_h_final_channel_separability",
                    reason: format!("missing group_ids_by_channel entry for {ch}"),
                });
            };
            if gv.len() != h_pos_by_channel[&ch].nrows() {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "probe_h_final_channel_separability::group_ids",
                    expected: h_pos_by_channel[&ch].nrows(),
                    actual: gv.len(),
                });
            }
            g_all.extend_from_slice(gv);
        }
        let mut unique_g = g_all.clone();
        unique_g.sort_unstable();
        unique_g.dedup();
        if unique_g.len() < 2 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "probe_h_final_channel_separability",
                reason: "Leave-Group-Out CV requires at least 2 distinct scenario groups"
                    .to_string(),
            });
        }
        let mut preds = vec![0usize; n_tot];
        for &gid in &unique_g {
            let tr_rows: Vec<usize> = (0..n_tot).filter(|&i| g_all[i] != gid).collect();
            let va_rows: Vec<usize> = (0..n_tot).filter(|&i| g_all[i] == gid).collect();
            let z_tr = Mat::from_fn(tr_rows.len(), r, |i, j| z_all[(tr_rows[i], j)]);
            let y_tr = Mat::from_fn(tr_rows.len(), n_cls, |i, c| targets[(tr_rows[i], c)]);
            let z_va = Mat::from_fn(va_rows.len(), r, |i, j| z_all[(va_rows[i], j)]);
            let mut g_tr = Mat::<f64>::zeros(r, r);
            add_outer_gram_scaled(&mut g_tr, &z_tr, 1.0);
            for i in 0..r {
                g_tr[(i, i)] += reg;
            }
            let mut zt_y_tr = Mat::<f64>::zeros(r, n_cls);
            matmul(
                zt_y_tr.as_mut(),
                Accum::Replace,
                z_tr.as_ref().transpose(),
                y_tr.as_ref(),
                1.0,
                Par::Seq,
            );
            let w_tr = solve_linear_mat(&g_tr, &zt_y_tr, "probe_lgo_cv::gram")?;
            let mut s_va = Mat::<f64>::zeros(va_rows.len(), n_cls);
            matmul(
                s_va.as_mut(),
                Accum::Replace,
                z_va.as_ref(),
                w_tr.as_ref(),
                1.0,
                Par::Seq,
            );
            for (local_i, &orig_i) in va_rows.iter().enumerate() {
                preds[orig_i] = argmax_row(&s_va, local_i);
            }
        }
        preds
    } else {
        let z_t = z_all.as_ref().transpose().to_owned();
        let g_inv_zt = solve_linear_mat(&gram, &z_t, "probe_loo_cv::hat")?;
        (0..n_tot)
            .map(|row_i| {
                let h_ii = (0..r)
                    .map(|j| z_all[(row_i, j)] * g_inv_zt[(j, row_i)])
                    .sum::<f64>()
                    .min(1.0 - 1e-9);
                let denom = 1.0 - h_ii;
                (0..n_cls)
                    .max_by(|&a, &b| {
                        let sa = (scores_in[(row_i, a)] - h_ii * targets[(row_i, a)]) / denom;
                        let sb = (scores_in[(row_i, b)] - h_ii * targets[(row_i, b)]) / denom;
                        sa.total_cmp(&sb)
                    })
                    .unwrap_or(0)
            })
            .collect()
    };

    let cv_hits = (0..n_tot).filter(|&i| cv_preds[i] == labels[i]).count();
    let mut cv_confusion_matrix = vec![vec![0usize; n_cls]; n_cls];
    for i in 0..n_tot {
        cv_confusion_matrix[labels[i]][cv_preds[i]] += 1;
    }
    let mut max_off_diagonal_confusions = 0usize;
    for (r_idx, row) in cv_confusion_matrix.iter().enumerate() {
        for (c_idx, &cnt) in row.iter().enumerate() {
            if r_idx != c_idx {
                max_off_diagonal_confusions = max_off_diagonal_confusions.max(cnt);
            }
        }
    }
    let mut per_channel_cv_acc = BTreeMap::new();
    let mut min_ch_acc = 1.0_f64;
    for (cls_i, &ch) in channels.iter().enumerate() {
        let ch_rows: Vec<usize> = (0..n_tot).filter(|&i| labels[i] == cls_i).collect();
        let ch_hits = ch_rows.iter().filter(|&&i| cv_preds[i] == cls_i).count();
        let acc = (ch_hits as f64) / (ch_rows.len().max(1) as f64);
        min_ch_acc = min_ch_acc.min(acc);
        per_channel_cv_acc.insert(ch, acc);
    }

    Ok(ChannelSeparabilityReport {
        in_sample_top1_acc: (in_hits as f64) / (n_tot as f64),
        cv_top1_acc: (cv_hits as f64) / (n_tot as f64),
        min_channel_cv_acc: min_ch_acc,
        mean_margin: margin_sum / (n_tot as f64),
        num_channels: n_cls,
        per_channel_cv_acc,
        channel_order: channels,
        cv_confusion_matrix,
        max_off_diagonal_confusions,
    })
}

/// Sequence-depth bucket (`Turn 1`, `Turn 4`, `Turn 7+`, `BeyondLogScaleFloor` `>= 8,192` tokens)
/// for multi-depth Fisher whitening (`Spec 02 §2`, `Wave-9A`), cancelling sequence-depth and
/// long-context log-scale attention floor drift (`v_depth`) across coding episodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IsaDepthBucket {
    Turn1,
    Turn4,
    Turn7Plus,
    BeyondLogScaleFloor,
}

impl IsaDepthBucket {
    pub const ALL: [Self; 4] = [
        Self::Turn1,
        Self::Turn4,
        Self::Turn7Plus,
        Self::BeyondLogScaleFloor,
    ];

    /// Classify a 1-based episode turn index (`1..=3` -> `Turn1`, `4..=6` -> `Turn4`, `>= 7` -> `Turn7Plus`).
    #[inline]
    #[must_use]
    pub const fn from_turn_1based(turn_1based: usize) -> Self {
        if turn_1based <= 3 {
            Self::Turn1
        } else if turn_1based <= 6 {
            Self::Turn4
        } else {
            Self::Turn7Plus
        }
    }

    /// Classify both 1-based turn index and live KV context length (`>= 8,192` -> `BeyondLogScaleFloor`).
    #[inline]
    #[must_use]
    pub const fn from_turn_and_kv_tokens(turn_1based: usize, kv_tokens: usize) -> Self {
        if kv_tokens >= INKLING_LOG_SCALE_FLOOR_KV_TOKENS {
            Self::BeyondLogScaleFloor
        } else {
            Self::from_turn_1based(turn_1based)
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Turn1 => "turn_1",
            Self::Turn4 => "turn_4",
            Self::Turn7Plus => "turn_7_plus",
            Self::BeyondLogScaleFloor => "beyond_log_scale_floor",
        }
    }
}

/// Optional per-channel depth-bucket (`Turn 1 / 4 / 7+ / >= 8,192`) and repo-group metadata for multi-depth
/// Fisher whitening (`compile_exo_isa_vocab_patches_multidepth`) and Leave-One-Group-Out CV (`M-2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiDepthVocabMetadata {
    pub depth_buckets_by_channel: BTreeMap<ExoChannel, Vec<IsaDepthBucket>>,
    pub group_ids_by_channel: Option<BTreeMap<ExoChannel, Vec<usize>>>,
    #[serde(default)]
    pub bg_group_ids: Option<Vec<usize>>,
    #[serde(default)]
    pub carrier_group_ids: Option<Vec<usize>>,
    pub depth_drift_weight: f64,
}

impl MultiDepthVocabMetadata {
    #[must_use]
    pub fn new(depth_buckets_by_channel: BTreeMap<ExoChannel, Vec<IsaDepthBucket>>) -> Self {
        Self {
            depth_buckets_by_channel,
            group_ids_by_channel: None,
            bg_group_ids: None,
            carrier_group_ids: None,
            depth_drift_weight: 8.0,
        }
    }
}

/// Project an `fp64` vector onto the Modula hypersphere $S^{d-1}(\sqrt{d})$ ($\|\mathbf{w}_E\|_2 = \sqrt{d}$).
pub fn project_embed_to_modula_sphere(v: &[f64]) -> Result<Vec<f64>, InklingCompilerError> {
    if v.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "project_embed_to_modula_sphere",
        });
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(InklingCompilerError::NonFinite {
            context: "project_embed_to_modula_sphere",
        });
    }
    let norm = l2_norm(v);
    if norm <= 1e-12 {
        return Err(InklingCompilerError::DegenerateReadout {
            context: "project_embed_to_modula_sphere",
            reason: "near-zero embedding vector cannot be projected onto S^{d-1}(sqrt(d))"
                .to_string(),
        });
    }
    let scale = (v.len() as f64).sqrt() / norm;
    Ok(v.iter().map(|&x| x * scale).collect())
}

/// Project an `fp64` vector onto the exact unit hypersphere $S^{d-1}(1.0)$ ($\|\mathbf{w}_U\|_2 = 1.0000$).
pub fn project_unembed_to_unit_sphere(v: &[f64]) -> Result<Vec<f64>, InklingCompilerError> {
    if v.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "project_unembed_to_unit_sphere",
        });
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(InklingCompilerError::NonFinite {
            context: "project_unembed_to_unit_sphere",
        });
    }
    normalize_unit_vec(v).ok_or_else(|| InklingCompilerError::DegenerateReadout {
        context: "project_unembed_to_unit_sphere",
        reason: "near-zero unembedding vector cannot be projected onto S^{d-1}(1.0)".to_string(),
    })
}

pub(super) fn to_sphere_polished_f32(
    v: &[f64],
    target_radius: f64,
    context: &'static str,
) -> Result<Vec<f32>, InklingCompilerError> {
    if v.is_empty() {
        return Err(InklingCompilerError::EmptyInput { context });
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(InklingCompilerError::NonFinite { context });
    }
    safetensors_surgeon::inkling::project_sphere_f64_to_f32(v, target_radius, context, 0).map_err(
        |e| InklingCompilerError::DegenerateReadout {
            context,
            reason: e.to_string(),
        },
    )
}

fn map_to_guarded_post_embed_norm(
    vec: &[f64],
    embed_norm_weight: Option<&[f64]>,
    eps: f64,
) -> Result<Vec<f64>, InklingCompilerError> {
    let mut z = match embed_norm_weight {
        Some(nw) => weighted_rms_norm(vec, nw, eps)?,
        None => unweighted_rms_norm(vec, eps),
    };
    if let Some(nw) = embed_norm_weight {
        for (zi, &wi) in z.iter_mut().zip(nw) {
            if wi.abs() < 1e-4 {
                *zi = 0.0;
            }
        }
    }
    Ok(z)
}

pub(super) fn two_pass_gs_against_orthonormal(vec: &[f64], basis: &[Vec<f64>]) -> Vec<f64> {
    let mut r = vec.to_vec();
    for _pass in 0..2 {
        for q in basis {
            let proj = dot_f64(&r, q);
            for (rj, &qj) in r.iter_mut().zip(q) {
                *rj -= proj * qj;
            }
        }
    }
    r
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_channel_embed_row_with_qr_bank<E: VocabRowSource + ?Sized>(
    embed_weight: &E,
    donor_token_id: u32,
    tint_token_ids: &[u32],
    tint_alpha: f64,
    embed_norm_weight: Option<&[f64]>,
    eps: f64,
    common_donor_basis_z: &[Vec<f64>],
    accepted_sibling_tints_z: &mut Vec<Vec<f64>>,
) -> Result<(Vec<f64>, f64), InklingCompilerError> {
    if !(0.0..1.0).contains(&tint_alpha) || !tint_alpha.is_finite() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_channel_embed_row",
            reason: format!("tint_alpha={tint_alpha} must be in [0.0, 1.0)"),
        });
    }
    let v_rows = embed_weight.vocab_bound();
    let d = embed_weight.hidden_dim();
    if (donor_token_id as usize) >= v_rows
        || tint_token_ids.is_empty()
        || tint_token_ids.iter().any(|&t| (t as usize) >= v_rows)
    {
        return Err(InklingCompilerError::VocabBounds {
            reason: format!(
                "donor_token_id={donor_token_id} or tint_token_ids out of [0, {v_rows})"
            ),
        });
    }
    if let Some(nw) = embed_norm_weight {
        if nw.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compile_channel_embed_row::embed_norm_weight",
                expected: d,
                actual: nw.len(),
            });
        }
        if nw.iter().any(|v| !v.is_finite()) {
            return Err(InklingCompilerError::NonFinite {
                context: "compile_channel_embed_row::embed_norm_weight",
            });
        }
    }

    let e_donor = embed_weight.get_row(donor_token_id).ok_or_else(|| {
        InklingCompilerError::VocabBounds {
            reason: format!("missing donor_token_id={donor_token_id} in VocabRowSource"),
        }
    })?;
    let donor_norm = l2_norm(e_donor);
    let mut e_tint = vec![0.0_f64; d];
    let inv_t = 1.0 / (tint_token_ids.len() as f64);
    for &tid in tint_token_ids {
        let tr = embed_weight
            .get_row(tid)
            .ok_or_else(|| InklingCompilerError::VocabBounds {
                reason: format!("missing tint token_id={tid} in VocabRowSource"),
            })?;
        for j in 0..d {
            e_tint[j] += tr[j] * inv_t;
        }
    }
    let tint_norm = l2_norm(&e_tint);
    if donor_norm <= 1e-12 || tint_norm <= 1e-12 {
        return Err(InklingCompilerError::DegenerateReadout {
            context: "compile_channel_embed_row",
            reason: "near-zero donor or tint embedding vector".to_string(),
        });
    }

    // 1. Map donor and tint into guarded post-`embed_norm` metric space `z = w_embed_norm * (e / rms(e))`:
    let z_don = map_to_guarded_post_embed_norm(e_donor, embed_norm_weight, eps)?;
    let z_tint = map_to_guarded_post_embed_norm(&e_tint, embed_norm_weight, eps)?;
    let q_don =
        normalize_unit_vec(&z_don).ok_or_else(|| InklingCompilerError::DegenerateReadout {
            context: "compile_channel_embed_row",
            reason: "near-zero post-embed_norm donor vector".to_string(),
        })?;

    // 2. Project semantic tint onto the common donor orthogonal complement + 2-pass cross-channel QR:
    let z_target = if tint_alpha > 0.0 {
        let mut r_don_orth = two_pass_gs_against_orthonormal(&z_tint, common_donor_basis_z);
        r_don_orth = two_pass_gs_against_orthonormal(&r_don_orth, std::slice::from_ref(&q_don));
        let r_cross_orth = two_pass_gs_against_orthonormal(&r_don_orth, accepted_sibling_tints_z);

        let chosen_q_tint = if l2_norm(&r_cross_orth) > 1e-9 {
            let q_t = normalize_unit_vec(&r_cross_orth).expect("norm > 1e-9");
            accepted_sibling_tints_z.push(q_t.clone());
            Some(q_t)
        } else {
            normalize_unit_vec(&r_don_orth)
        };

        if let Some(q_tint) = chosen_q_tint {
            let blended_z: Vec<f64> = (0..d)
                .map(|j| (1.0 - tint_alpha) * q_don[j] + tint_alpha * q_tint[j])
                .collect();
            normalize_unit_vec(&blended_z).ok_or_else(|| {
                InklingCompilerError::DegenerateReadout {
                    context: "compile_channel_embed_row",
                    reason: "degenerate QR blend in post-embed_norm space".to_string(),
                }
            })?
        } else {
            q_don.clone()
        }
    } else {
        q_don.clone()
    };

    // 3. Invert `e_raw_i = z_target_i / w_embed_norm_i` guarding `|w_embed_norm_i| < 1e-4` and project onto S^{d-1}(sqrt(d)):
    let e_raw: Vec<f64> = match embed_norm_weight {
        Some(nw) => (0..d)
            .map(|i| {
                if nw[i].abs() < 1e-4 {
                    0.0
                } else {
                    z_target[i] / nw[i]
                }
            })
            .collect(),
        None => z_target,
    };
    let e_new = project_embed_to_modula_sphere(&e_raw)?;

    let y_new = match embed_norm_weight {
        Some(nw) => weighted_rms_norm(&e_new, nw, eps)?,
        None => unweighted_rms_norm(&e_new, eps),
    };
    let cos = dot_f64(&y_new, &z_don) / (l2_norm(&y_new) * l2_norm(&z_don)).max(1e-15);
    Ok((e_new, cos))
}

pub(super) fn build_common_embed_donor_basis<E: VocabRowSource + ?Sized>(
    embed_weight: &E,
    donor_ids: &[u32],
    embed_norm_weight: Option<&[f64]>,
    eps: f64,
) -> Result<Vec<Vec<f64>>, InklingCompilerError> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for &did in donor_ids {
        let Some(row) = embed_weight.get_row(did) else {
            continue;
        };
        if l2_norm(row) <= 1e-12 {
            continue;
        }
        let z = map_to_guarded_post_embed_norm(row, embed_norm_weight, eps)?;
        let r = two_pass_gs_against_orthonormal(&z, &basis);
        if l2_norm(&r) > 1e-9 {
            if let Some(q) = normalize_unit_vec(&r) {
                basis.push(q);
            }
        }
    }
    Ok(basis)
}

/// Compile a Modula-projected `fp64` embedding row (`||e_new||_2 == sqrt(d)`):
/// projects semantic tints onto the common `{200049, 200057}` donor orthogonal complement in
/// post-`embed_norm` space `z = w_embed_norm * (e / rms(e))`, blends with `tint_alpha`,
/// inverts via `e_raw_i = z_i / w_embed_norm_i` (guarding `|w_embed_norm_i| < 1e-4`), and projects
/// onto $S^{d-1}(\sqrt{d})$, returning `(e_new, post_norm_donor_cos)`.
pub fn compile_channel_embed_row<E: VocabRowSource + ?Sized>(
    embed_weight: &E,
    donor_token_id: u32,
    tint_token_ids: &[u32],
    tint_alpha: f64,
    embed_norm_weight: Option<&[f64]>,
    eps: f64,
) -> Result<(Vec<f64>, f64), InklingCompilerError> {
    let common_donors = build_common_embed_donor_basis(
        embed_weight,
        &[donor_token_id, TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT],
        embed_norm_weight,
        eps,
    )?;
    let mut qr_bank = Vec::new();
    compile_channel_embed_row_with_qr_bank(
        embed_weight,
        donor_token_id,
        tint_token_ids,
        tint_alpha,
        embed_norm_weight,
        eps,
        &common_donors,
        &mut qr_bank,
    )
}
