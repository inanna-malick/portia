//! Untied `15`-token (`< 200_058`, zero vocabulary resize) multi-depth Fisher `WireVocabChannelPatchJson`
//! compiler, `h_final` LGO-CV separability probe, and zero-resize `tokenizer.json` patcher (`inkling::vocab_isa`).

use super::jacobian::{unweighted_rms_norm, weighted_rms_norm};
use super::router_and_diode::{
    add_centered_cov_scaled, add_outer_gram_scaled, mat_row_mean, matvec_faer, slice_rows,
    split_spherical_subcones, stats_min_max_mean_std_pop,
};
use super::{
    lift_from_basis, project_rows_onto_basis, project_vec_onto_basis, row_subspace_basis,
    solve_linear_mat, solve_linear_vec, InklingCompilerError, INKLING_LOGIT_SOFTCAP,
    INKLING_RMS_EPS,
};
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use crate::wire::WireVocabChannelPatchJson;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use portia_core::exo::{
    ExoChannel, ExoRoleEnvelope, INKLING_UNPADDED_VOCAB_SIZE, TOK_IMAGE_PLACEHOLDER,
    TOK_MESSAGE_TOOL, TOK_MESSAGE_USER,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// All `44` verified free `<|unused_...|>` special-token IDs strictly `< 200_058`,
/// explicitly excluding `200_054` (`TOK_IMAGE_PLACEHOLDER`).
pub const UNUSED_IN_BOUNDS_TOKEN_IDS: [u32; 44] = [
    199_998, 200_007, 200_009, 200_011, 200_012, 200_013, 200_014, 200_015, 200_016, 200_017,
    200_018, 200_019, 200_020, 200_021, 200_023, 200_025, 200_026, 200_027, 200_029, 200_030,
    200_031, 200_032, 200_033, 200_034, 200_035, 200_036, 200_037, 200_038, 200_039, 200_040,
    200_041, 200_042, 200_043, 200_044, 200_045, 200_046, 200_047, 200_048, 200_050, 200_051,
    200_052, 200_053, 200_055, 200_056,
];

/// Verified `Exo` single-token ISA summary (`12` cloned opcodes + `1` native `Python` + `2` cloned role envelopes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExoIsaBoundsReport {
    pub cloned_channels: Vec<ExoChannel>,
    pub native_channel: ExoChannel,
    pub cloned_roles: Vec<ExoRoleEnvelope>,
}

/// Jointly verify all `13` `ExoChannel` opcodes (`12` cloned + `1` native `Python`) and `6`
/// `ExoRoleEnvelope` tokens (`2` cloned `[Child, Parent]` + `4` native `[User, Model, System, Tool]`)
/// sit `< 200_058` with `0` collisions and `0` overlap with `200_054` (`TOK_IMAGE_PLACEHOLDER`).
pub fn verify_exo_isa_in_bounds() -> Result<ExoIsaBoundsReport, InklingCompilerError> {
    verify_exo_isa_in_bounds_with_limit(INKLING_UNPADDED_VOCAB_SIZE as u32)
}

pub fn verify_exo_isa_in_bounds_with_limit(
    unpadded_limit: u32,
) -> Result<ExoIsaBoundsReport, InklingCompilerError> {
    if unpadded_limit == 0 {
        return Err(InklingCompilerError::VocabBounds {
            reason: "unpadded_limit must be > 0".to_string(),
        });
    }
    let allowed_unused: BTreeSet<u32> = UNUSED_IN_BOUNDS_TOKEN_IDS.into_iter().collect();
    if allowed_unused.contains(&TOK_IMAGE_PLACEHOLDER) {
        return Err(InklingCompilerError::VocabBounds {
            reason: "TOK_IMAGE_PLACEHOLDER present in UNUSED_IN_BOUNDS_TOKEN_IDS".to_string(),
        });
    }

    let mut seen_ids = BTreeSet::new();
    let mut seen_strs = BTreeSet::new();
    let mut seen_unused = BTreeSet::new();
    let mut cloned_ids = BTreeSet::new();
    let mut donor_ids = BTreeSet::new();

    let mut cloned_channels = Vec::new();
    let mut native_channels = Vec::new();

    for ch in ExoChannel::ALL {
        let tid = ch.token_id();
        let u_don = ch.unembed_donor_token_id();
        let e_don = ch.embed_donor_token_id();
        if tid == TOK_IMAGE_PLACEHOLDER
            || u_don == TOK_IMAGE_PLACEHOLDER
            || e_don == TOK_IMAGE_PLACEHOLDER
        {
            return Err(InklingCompilerError::VocabBounds {
                reason: format!(
                    "channel {ch} touches reserved TOK_IMAGE_PLACEHOLDER ({TOK_IMAGE_PLACEHOLDER})"
                ),
            });
        }
        if tid >= unpadded_limit || u_don >= unpadded_limit || e_don >= unpadded_limit {
            return Err(InklingCompilerError::VocabBounds {
                reason: format!("channel {ch} token/donor >= unpadded_limit ({unpadded_limit})"),
            });
        }
        if !seen_ids.insert(tid) || !seen_strs.insert(ch.token_str()) {
            return Err(InklingCompilerError::VocabBounds {
                reason: format!("duplicate token_id or token_str on channel {ch}"),
            });
        }
        donor_ids.insert(u_don);
        donor_ids.insert(e_don);
        if let Some(orig) = ch.original_unused_str() {
            if !allowed_unused.contains(&tid)
                || tid == u_don
                || tid == e_don
                || !seen_unused.insert(orig)
            {
                return Err(InklingCompilerError::VocabBounds {
                    reason: format!("invalid cloned channel slot {ch} (tid={tid}, orig={orig})"),
                });
            }
            cloned_ids.insert(tid);
            cloned_channels.push(ch);
        } else {
            native_channels.push(ch);
        }
    }

    let mut cloned_roles = Vec::new();
    for role in ExoRoleEnvelope::ALL {
        let tid = role.token_id();
        let don = role.donor_token_id();
        if tid == TOK_IMAGE_PLACEHOLDER || don == TOK_IMAGE_PLACEHOLDER {
            return Err(InklingCompilerError::VocabBounds {
                reason: format!("role {} touches TOK_IMAGE_PLACEHOLDER", role.as_str()),
            });
        }
        if tid >= unpadded_limit || don >= unpadded_limit {
            return Err(InklingCompilerError::VocabBounds {
                reason: format!(
                    "role {} token/donor >= unpadded_limit ({unpadded_limit})",
                    role.as_str()
                ),
            });
        }
        if !seen_ids.insert(tid) || !seen_strs.insert(role.token_str()) {
            return Err(InklingCompilerError::VocabBounds {
                reason: format!("duplicate token_id or token_str on role {}", role.as_str()),
            });
        }
        donor_ids.insert(don);
        if let Some(orig) = role.original_unused_str() {
            if !allowed_unused.contains(&tid) || tid == don || !seen_unused.insert(orig) {
                return Err(InklingCompilerError::VocabBounds {
                    reason: format!("invalid cloned role slot {} (tid={tid})", role.as_str()),
                });
            }
            let expected_don = match role {
                ExoRoleEnvelope::Child => TOK_MESSAGE_TOOL,
                ExoRoleEnvelope::Parent => TOK_MESSAGE_USER,
                _ => don,
            };
            if don != expected_don {
                return Err(InklingCompilerError::VocabBounds {
                    reason: format!(
                        "role {} donor_token_id={} != expected {expected_don}",
                        role.as_str(),
                        don
                    ),
                });
            }
            cloned_ids.insert(tid);
            cloned_roles.push(role);
        }
    }

    if donor_ids.iter().any(|d| cloned_ids.contains(d)) {
        return Err(InklingCompilerError::VocabBounds {
            reason: "donor_token_id collides with a cloned unused token slot".to_string(),
        });
    }
    if native_channels != [ExoChannel::Python]
        || cloned_channels.len() != 12
        || cloned_roles.len() != 2
    {
        return Err(InklingCompilerError::VocabBounds {
            reason: format!(
                "expected 12 cloned channels + Python + 2 cloned roles, got {} / {:?} / {}",
                cloned_channels.len(),
                native_channels,
                cloned_roles.len()
            ),
        });
    }
    Ok(ExoIsaBoundsReport {
        cloned_channels,
        native_channel: ExoChannel::Python,
        cloned_roles,
    })
}

fn normalize_final_states(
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

fn logsumexp_f64(vals: &[f64]) -> f64 {
    let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_v.is_finite() {
        return max_v;
    }
    let sum_exp: f64 = vals.iter().map(|&v| (v - max_v).exp()).sum();
    max_v + sum_exp.ln()
}

/// Linear-probe top-1 separability report (in-sample and LOO / Leave-Group-Out CV) on `h_final`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelSeparabilityReport {
    pub in_sample_top1_acc: f64,
    pub cv_top1_acc: f64,
    pub min_channel_cv_acc: f64,
    pub mean_margin: f64,
    pub num_channels: usize,
    pub per_channel_cv_acc: BTreeMap<ExoChannel, f64>,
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
    })
}

/// Sequence-depth bucket (`Turn 1`, `Turn 4`, `Turn 7+`) for multi-depth Fisher whitening (`Spec 02 §2`),
/// cancelling sequence-depth drift (`v_depth`) across long coding episodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IsaDepthBucket {
    Turn1,
    Turn4,
    Turn7Plus,
}

impl IsaDepthBucket {
    pub const ALL: [Self; 3] = [Self::Turn1, Self::Turn4, Self::Turn7Plus];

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

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Turn1 => "turn_1",
            Self::Turn4 => "turn_4",
            Self::Turn7Plus => "turn_7_plus",
        }
    }
}

/// Optional per-channel depth-bucket (`Turn 1 / 4 / 7+`) and repo-group metadata for multi-depth
/// Fisher whitening (`compile_exo_isa_vocab_patches_multidepth`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiDepthVocabMetadata {
    pub depth_buckets_by_channel: BTreeMap<ExoChannel, Vec<IsaDepthBucket>>,
    pub group_ids_by_channel: Option<BTreeMap<ExoChannel, Vec<usize>>>,
    pub depth_drift_weight: f64,
}

impl MultiDepthVocabMetadata {
    #[must_use]
    pub fn new(depth_buckets_by_channel: BTreeMap<ExoChannel, Vec<IsaDepthBucket>>) -> Self {
        Self {
            depth_buckets_by_channel,
            group_ids_by_channel: None,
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

fn to_sphere_polished_f32(
    v: &[f64],
    target_radius: f64,
    context: &'static str,
) -> Result<Vec<f32>, InklingCompilerError> {
    if v.is_empty() {
        return Err(InklingCompilerError::EmptyInput { context });
    }
    let nrm = l2_norm(v);
    if !nrm.is_finite() || nrm <= 1e-12 {
        return Err(InklingCompilerError::DegenerateReadout {
            context,
            reason: "near-zero vector during Modula hypersphere f32 projection".to_string(),
        });
    }
    let scale = target_radius / nrm;
    let mut out: Vec<f32> = v.iter().map(|&x| (x * scale) as f32).collect();
    let nrm2 = out
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if nrm2 > 1e-12 {
        let polish = target_radius / nrm2;
        for x in &mut out {
            *x = (f64::from(*x) * polish) as f32;
        }
    }
    Ok(out)
}

/// Compile a Modula-projected `fp64` embedding row (`||e_new||_2 == sqrt(d)`):
/// blends and QR-orthogonalizes donor + tint in post-`embed_norm` space `z = w_embed_norm * (e / rms(e))`,
/// inverts via `e_raw_i = z_i / w_embed_norm_i` (guarding `|w_embed_norm_i| < 1e-4`), and projects onto
/// $S^{d-1}(\sqrt{d})$, returning `(e_new, post_norm_donor_cos)`.
pub fn compile_channel_embed_row(
    embed_weight: &StateMatrix,
    donor_token_id: u32,
    tint_token_ids: &[u32],
    tint_alpha: f64,
    embed_norm_weight: Option<&[f64]>,
    eps: f64,
) -> Result<(Vec<f64>, f64), InklingCompilerError> {
    if !(0.0..1.0).contains(&tint_alpha) || !tint_alpha.is_finite() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_channel_embed_row",
            reason: format!("tint_alpha={tint_alpha} must be in [0.0, 1.0)"),
        });
    }
    let v_rows = embed_weight.nrows();
    let d = embed_weight.hidden_dim();
    let don_idx = donor_token_id as usize;
    if don_idx >= v_rows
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

    let e_donor = embed_weight.row(don_idx);
    let donor_norm = l2_norm(e_donor);
    let mut e_tint = vec![0.0_f64; d];
    let inv_t = 1.0 / (tint_token_ids.len() as f64);
    for &tid in tint_token_ids {
        let tr = embed_weight.row(tid as usize);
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

    // 1. Map donor and tint into post-`embed_norm` metric space `z = w_embed_norm * (e / rms(e))`:
    let z_don = match embed_norm_weight {
        Some(nw) => weighted_rms_norm(e_donor, nw, eps)?,
        None => unweighted_rms_norm(e_donor, eps),
    };
    let z_tint = match embed_norm_weight {
        Some(nw) => weighted_rms_norm(&e_tint, nw, eps)?,
        None => unweighted_rms_norm(&e_tint, eps),
    };
    let q_don = normalize_unit_vec(&z_don).ok_or_else(|| InklingCompilerError::DegenerateReadout {
        context: "compile_channel_embed_row",
        reason: "near-zero post-embed_norm donor vector".to_string(),
    })?;

    // 2. 2-pass QR orthogonalization of `z_tint` against `q_don` and blend in post-`embed_norm` space:
    let z_target = if tint_alpha > 0.0 {
        let p1 = dot_f64(&z_tint, &q_don);
        let mut r_tint: Vec<f64> = (0..d).map(|j| z_tint[j] - p1 * q_don[j]).collect();
        let p2 = dot_f64(&r_tint, &q_don);
        for j in 0..d {
            r_tint[j] -= p2 * q_don[j];
        }
        if let Some(q_tint) = normalize_unit_vec(&r_tint) {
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
            .map(|i| if nw[i].abs() < 1e-4 { 0.0 } else { z_target[i] / nw[i] })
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

fn build_non_cloned_unembed_faer(
    unembed_weight: &StateMatrix,
    excluded_ids: &BTreeSet<usize>,
) -> Option<Mat<f64>> {
    let v_cnt = unembed_weight.nrows();
    let keep_cols: Vec<usize> = (0..v_cnt).filter(|c| !excluded_ids.contains(c)).collect();
    if keep_cols.is_empty() {
        return None;
    }
    let d = unembed_weight.hidden_dim();
    Some(Mat::from_fn(keep_cols.len(), d, |i, j| {
        unembed_weight.row(keep_cols[i])[j]
    }))
}

fn max_base_logits_against_kept(y_mat: &StateMatrix, u_kept: Option<&Mat<f64>>) -> Vec<f64> {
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
fn solve_calibrated_unembed_row(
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
    let r = basis.nrows();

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

    let z_donor = project_vec_onto_basis(u_donor, &basis);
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
        let z_sem = project_vec_onto_basis(sem, &basis);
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
        if let Some(gids) = pos_group_ids {
            if gids.len() != zp_all.nrows() {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "solve_calibrated_unembed_row::pos_group_ids",
                    expected: zp_all.nrows(),
                    actual: gids.len(),
                });
            }
            // Depth-bucketed within-group covariance + per-group depth-drift deltas (`Turn 1 / 4 / 7+`):
            let mut unique_g: Vec<usize> = gids.to_vec();
            unique_g.sort_unstable();
            unique_g.dedup();
            let mut drift_rows: Vec<Vec<f64>> = Vec::new();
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
            if !drift_rows.is_empty() {
                let d_mat = Mat::from_fn(drift_rows.len(), r, |i, j| drift_rows[i][j]);
                add_outer_gram_scaled(&mut cov_depth, &d_mat, 1.0 / (drift_rows.len() as f64));
            }
        } else {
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
                if zb.nrows() > 1 {
                    add_centered_cov_scaled(&mut cov_w, &zb, 1.0 / ((zb.nrows() - 1) as f64));
                    cov_terms += 1;
                }
                let mu_b = mat_row_mean(&zb);
                drift_rows.push((0..r).map(|j| mu_b[j] - mu_all[j]).collect());
            }
            if !drift_rows.is_empty() {
                let d_mat = Mat::from_fn(drift_rows.len(), r, |i, j| drift_rows[i][j]);
                add_outer_gram_scaled(&mut cov_depth, &d_mat, 1.0 / (drift_rows.len() as f64));
            }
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
    Ok(lift_from_basis(&basis, &theta))
}

/// Compile inbound `<|message_{child,parent}|>` (`200042` from donor `200003` `TOK_MESSAGE_TOOL`,
/// `200044` from donor `200000` `TOK_MESSAGE_USER`) vocabulary patches with `unembed_row = None`.
pub fn compile_role_envelope_vocab_patches(
    embed_weight: &StateMatrix,
    tint_ids_by_role: &BTreeMap<ExoRoleEnvelope, Vec<u32>>,
    unembed_limit: usize,
    embed_norm_weight: Option<&[f64]>,
    tint_alpha: f64,
    eps: f64,
) -> Result<Vec<WireVocabChannelPatchJson>, InklingCompilerError> {
    let d = embed_weight.hidden_dim();
    let limit = unembed_limit.min(INKLING_UNPADDED_VOCAB_SIZE) as u32;
    let bounds = verify_exo_isa_in_bounds_with_limit(limit)?;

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
        let (e_row, _) = compile_channel_embed_row(
            embed_weight,
            donor_id,
            tids,
            tint_alpha,
            embed_norm_weight,
            eps,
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

/// Options controlling `compile_exo_isa_vocab_patches`.
#[derive(Debug, Clone, PartialEq)]
pub struct VocabIsaCompileOptions {
    pub tint_alpha: f64,
    pub target_logit_delta: f64,
    pub bg_logit_ceiling: f64,
    pub logit_softcap: f64,
    pub conserve_donor_mass: bool,
    pub conserve_joint_mass: bool,
    pub patch_native_text_unembed: bool,
    pub use_semantic_prior: bool,
    pub eps: f64,
}

impl Default for VocabIsaCompileOptions {
    fn default() -> Self {
        Self {
            tint_alpha: 0.18,
            target_logit_delta: 5.5,
            bg_logit_ceiling: -6.0,
            logit_softcap: INKLING_LOGIT_SOFTCAP,
            conserve_donor_mass: true,
            conserve_joint_mass: true,
            patch_native_text_unembed: true,
            use_semantic_prior: true,
            eps: INKLING_RMS_EPS,
        }
    }
}

/// Compile untied `WireVocabChannelPatchJson` rows for the `15`-token `Exo` ISA (`12` cloned `ExoChannel`s
/// + native `Python` `200057` + `2` cloned `ExoRoleEnvelope`s `< 200_058`):
/// - Every `embed_row` lies on the exact Modula hypersphere $S^{d-1}(\sqrt{d})$ (`48.0000` at $d = 2304$).
/// - Every calibrated `unembed_row` lies on the exact unit hypersphere $S^{d-1}(1.0)$ (`1.0000`) while
///   preserving joint softmax partition mass (`conserve_joint_mass`) across `{200049, 200057}`.
#[allow(clippy::too_many_arguments)]
pub fn compile_exo_isa_vocab_patches(
    embed_weight: &StateMatrix,
    unembed_weight: &StateMatrix,
    tint_ids_by_channel: &BTreeMap<ExoChannel, Vec<u32>>,
    tint_ids_by_role: &BTreeMap<ExoRoleEnvelope, Vec<u32>>,
    h_pos_by_channel: Option<&BTreeMap<ExoChannel, StateMatrix>>,
    h_bg: Option<&StateMatrix>,
    norm_weight: Option<&[f64]>,
    embed_norm_weight: Option<&[f64]>,
    carrier_states: Option<&StateMatrix>,
    options: &VocabIsaCompileOptions,
) -> Result<Vec<WireVocabChannelPatchJson>, InklingCompilerError> {
    compile_exo_isa_vocab_patches_multidepth(
        embed_weight,
        unembed_weight,
        tint_ids_by_channel,
        tint_ids_by_role,
        h_pos_by_channel,
        h_bg,
        norm_weight,
        embed_norm_weight,
        carrier_states,
        None,
        options,
    )
}

fn project_orth_unit_against_axis(v: &[f64], axis_unit: &[f64]) -> Vec<f64> {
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
fn softcap_logit(raw: f64, cap: f64) -> f64 {
    if cap > 0.0 && cap.is_finite() {
        cap * (raw / cap).tanh()
    } else {
        raw
    }
}

/// Bisect shared polar angle `theta_0` in `[theta_min, theta_max]` under exact `30 * tanh((y @ u) / 30)`
/// softcapping so `u_c = cos(theta_0) * y_neut_hat + sin(theta_0) * v_perp_c` has **identical** intrinsic
/// carrier cosine across all `13` opcodes while conserving donor partition mass and background-state margins.
#[allow(clippy::too_many_arguments)]
fn bisect_shared_carrier_theta0(
    y_neut_cal: &[f64],
    y_neut_hat: &[f64],
    y_neut_norm: f64,
    donor_soft_lse: f64,
    target_channels: &[ExoChannel],
    v_perp_by_ch: &BTreeMap<ExoChannel, Vec<f64>>,
    y_bg_and_ceils: Option<(&StateMatrix, &[f64])>,
    logit_softcap: f64,
) -> f64 {
    let theta_min = 0.05_f64;
    let theta_max = std::f64::consts::PI - 0.05_f64;
    let target_single_soft = donor_soft_lse - (target_channels.len() as f64).ln();

    // `g_part(theta)` is strictly monotonically decreasing on `[theta_min, theta_max]`:
    let g_part = |theta: f64| -> f64 {
        softcap_logit(y_neut_norm * theta.cos(), logit_softcap) - target_single_soft
    };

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

    let Some((y_bg, bg_soft_ceils)) = y_bg_and_ceils else {
        return theta_part;
    };
    if y_bg.nrows() == 0 {
        return theta_part;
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

    if bg_violation(theta_part) <= 0.0 {
        let _ = y_neut_cal;
        return theta_part;
    }

    // Search outward from `theta_part` for the closest feasible `theta_0` satisfying `bg_violation(theta_0) <= 0.0`:
    let half_pi = 0.5 * std::f64::consts::PI;
    let mut best_feasible: Option<f64> = None;
    for &(end_a, end_b) in &[
        (theta_part, half_pi),
        (theta_part, theta_max),
        (theta_part, theta_min),
    ] {
        if (end_b - end_a).abs() < 1e-9 || bg_violation(end_b) > 0.0 {
            continue;
        }
        // `end_a == theta_part` has `> 0.0`, `end_b` has `<= 0.0`: bisect toward `theta_part`!
        let (mut bad_t, mut ok_t) = (end_a, end_b);
        for _ in 0..64 {
            let mid = 0.5 * (bad_t + ok_t);
            if bg_violation(mid) > 0.0 {
                bad_t = mid;
            } else {
                ok_t = mid;
            }
        }
        if best_feasible.is_none_or(|prev| (ok_t - theta_part).abs() < (prev - theta_part).abs()) {
            best_feasible = Some(ok_t);
        }
    }
    best_feasible.unwrap_or(theta_part)
}

/// Multi-depth (`Turn 1 / 4 / 7+` depth-bucketed within-group covariance) Fisher ISA compiler
/// projecting all `embed_row`s onto $S^{d-1}(\sqrt{d})$ and all `unembed_row`s onto $S^{d-1}(1.0)$.
#[allow(clippy::too_many_arguments)]
pub fn compile_exo_isa_vocab_patches_multidepth(
    embed_weight: &StateMatrix,
    unembed_weight: &StateMatrix,
    tint_ids_by_channel: &BTreeMap<ExoChannel, Vec<u32>>,
    tint_ids_by_role: &BTreeMap<ExoRoleEnvelope, Vec<u32>>,
    h_pos_by_channel: Option<&BTreeMap<ExoChannel, StateMatrix>>,
    h_bg: Option<&StateMatrix>,
    norm_weight: Option<&[f64]>,
    embed_norm_weight: Option<&[f64]>,
    carrier_states: Option<&StateMatrix>,
    multidepth: Option<&MultiDepthVocabMetadata>,
    options: &VocabIsaCompileOptions,
) -> Result<Vec<WireVocabChannelPatchJson>, InklingCompilerError> {
    let d = embed_weight.hidden_dim();
    if unembed_weight.hidden_dim() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_exo_isa_vocab_patches::hidden_dim",
            expected: d,
            actual: unembed_weight.hidden_dim(),
        });
    }
    if !options.target_logit_delta.is_finite()
        || options.target_logit_delta <= 0.0
        || (h_pos_by_channel.is_some() && h_bg.is_none())
    {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_exo_isa_vocab_patches",
            reason:
                "target_logit_delta must be > 0 and h_bg is required when h_pos_by_channel is Some"
                    .to_string(),
        });
    }
    if !options.logit_softcap.is_finite() || options.logit_softcap <= 0.0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_exo_isa_vocab_patches",
            reason: format!(
                "logit_softcap ({}) must be finite and > 0",
                options.logit_softcap
            ),
        });
    }

    let unpadded_v = unembed_weight.nrows().min(INKLING_UNPADDED_VOCAB_SIZE);
    if embed_weight.nrows() < unpadded_v {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_exo_isa_vocab_patches::embed_rows",
            expected: unpadded_v,
            actual: embed_weight.nrows(),
        });
    }
    let u_sliced = if unembed_weight.nrows() > unpadded_v {
        let indices: Vec<usize> = (0..unpadded_v).collect();
        slice_rows(unembed_weight, &indices, "unembed_sliced_unpadded")?
    } else {
        unembed_weight.clone()
    };

    let bounds = verify_exo_isa_in_bounds_with_limit(unpadded_v as u32)?;
    let target_channels: Vec<ExoChannel> = if options.patch_native_text_unembed {
        ExoChannel::ALL.to_vec()
    } else {
        bounds.cloned_channels.clone()
    };

    for &ch in &target_channels {
        let Some(tids) = tint_ids_by_channel.get(&ch) else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_exo_isa_vocab_patches",
                reason: format!("missing tint_ids_by_channel for {ch}"),
            });
        };
        if tids.is_empty() || tids.iter().any(|&t| (t as usize) >= unpadded_v) {
            return Err(InklingCompilerError::VocabBounds {
                reason: format!("invalid tint_ids_by_channel for {ch} (unpadded_v={unpadded_v})"),
            });
        }
    }

    let mut embed_rows: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
    for &ch in &target_channels {
        let e_row = if ch.original_unused_str().is_some() {
            compile_channel_embed_row(
                embed_weight,
                ch.embed_donor_token_id(),
                &tint_ids_by_channel[&ch],
                options.tint_alpha,
                embed_norm_weight,
                options.eps,
            )?
            .0
        } else {
            project_embed_to_modula_sphere(embed_weight.row(ch.token_id() as usize))?
        };
        embed_rows.insert(ch, e_row);
    }

    let mut donor_groups: BTreeMap<u32, Vec<ExoChannel>> = BTreeMap::new();
    for &ch in &target_channels {
        donor_groups
            .entry(ch.unembed_donor_token_id())
            .or_default()
            .push(ch);
    }

    let mut tint_unembed_means: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
    for (&ch, tids) in tint_ids_by_channel {
        if !tids.is_empty() && tids.iter().all(|&t| (t as usize) < u_sliced.nrows()) {
            let mut mean_u = vec![0.0_f64; d];
            let inv_k = 1.0 / (tids.len() as f64);
            for &t in tids {
                let r = u_sliced.row(t as usize);
                for j in 0..d {
                    mean_u[j] += r[j] * inv_k;
                }
            }
            tint_unembed_means.insert(ch, mean_u);
        }
    }

    let mut unembed_rows: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
    if let Some(h_pos_map) = h_pos_by_channel {
        let h_bg_mat = h_bg.expect("checked Some");
        for &ch in &target_channels {
            if !h_pos_map.contains_key(&ch) {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_exo_isa_vocab_patches",
                    reason: format!("h_pos_by_channel missing positive states for {ch}"),
                });
            }
        }
        let mut y_pos_map: BTreeMap<ExoChannel, StateMatrix> = BTreeMap::new();
        for (&ch, hm) in h_pos_map {
            y_pos_map.insert(ch, normalize_final_states(hm, norm_weight, options.eps)?);
        }
        let y_bg_norm = normalize_final_states(h_bg_mat, norm_weight, options.eps)?;
        let patched_ids: BTreeSet<usize> = target_channels
            .iter()
            .map(|c| c.token_id() as usize)
            .collect();
        let u_kept = build_non_cloned_unembed_faer(&u_sliced, &patched_ids);

        let bg_base_max = max_base_logits_against_kept(&y_bg_norm, u_kept.as_ref());
        let min_bg_base = bg_base_max
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let bg_ceil_eff = options.bg_logit_ceiling.min(min_bg_base - 2.0) - 1.5;
        let bg_soft_ceil_cap = softcap_logit(options.bg_logit_ceiling, options.logit_softcap);
        let bg_soft_ceils: Vec<f64> = bg_base_max
            .iter()
            .map(|&bm| (softcap_logit(bm, options.logit_softcap) - 1.5).min(bg_soft_ceil_cap))
            .collect();

        let bg_subcone_mats: Vec<StateMatrix> = split_spherical_subcones(&y_bg_norm, 4, 0.85, 2)?
            .into_iter()
            .map(|idxs| slice_rows(&y_bg_norm, &idxs, "vocab_bg_subcone"))
            .collect::<Result<Vec<_>, _>>()?;

        let mut pos_floors: BTreeMap<ExoChannel, f64> = BTreeMap::new();
        for &ch in &target_channels {
            let max_base = max_base_logits_against_kept(&y_pos_map[&ch], u_kept.as_ref())
                .into_iter()
                .fold(f64::NEG_INFINITY, f64::max);
            pos_floors.insert(
                ch,
                options
                    .target_logit_delta
                    .max(max_base + options.target_logit_delta),
            );
        }

        let mut native_ceilings: BTreeMap<ExoChannel, f64> = BTreeMap::new();
        for (&ch, y_nat) in &y_pos_map {
            if !pos_floors.contains_key(&ch) {
                let u_nat = u_sliced.row(ch.token_id() as usize);
                let min_nat = (0..y_nat.nrows())
                    .map(|r| dot_f64(y_nat.row(r), u_nat))
                    .fold(f64::INFINITY, f64::min);
                native_ceilings.insert(ch, min_nat - (options.target_logit_delta + 3.0));
            }
        }

        let mut sem_priors: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
        if options.use_semantic_prior {
            for &ch in &target_channels {
                if let Some(self_v) = tint_unembed_means.get(&ch) {
                    let others: Vec<&Vec<f64>> = tint_unembed_means
                        .iter()
                        .filter(|(&k, _)| k != ch)
                        .map(|(_, v)| v)
                        .collect();
                    let contrast = if others.is_empty() {
                        self_v.clone()
                    } else {
                        let inv_o = 1.0 / (others.len() as f64);
                        (0..d)
                            .map(|j| self_v[j] - others.iter().map(|o| o[j]).sum::<f64>() * inv_o)
                            .collect()
                    };
                    sem_priors.insert(ch, contrast);
                }
            }
        }

        for &ch in &target_channels {
            let mut neg_list: Vec<(&StateMatrix, f64)> =
                bg_subcone_mats.iter().map(|m| (m, bg_ceil_eff)).collect();
            for (&sib_ch, y_sib) in &y_pos_map {
                if sib_ch != ch {
                    let ceil = pos_floors
                        .get(&sib_ch)
                        .map(|&pf| pf - options.target_logit_delta)
                        .or_else(|| native_ceilings.get(&sib_ch).copied())
                        .unwrap_or(options.bg_logit_ceiling);
                    neg_list.push((y_sib, ceil));
                }
            }

            let don_id = ch.unembed_donor_token_id();
            let mut u_donor = u_sliced.row(don_id as usize).to_vec();
            let k_don = donor_groups[&don_id].len();
            if options.conserve_donor_mass && k_don > 1 {
                if let Some(u_don_hat) = normalize_unit_vec(&u_donor) {
                    let don_mat = StateMatrix::try_new("u_donor_row", 1, d, u_donor.clone())?;
                    let y_don = normalize_final_states(&don_mat, norm_weight, options.eps)?;
                    let denom = dot_f64(y_don.row(0), &u_don_hat).abs().max(1e-6);
                    let shift = (k_don as f64).ln() / denom;
                    for j in 0..d {
                        u_donor[j] -= shift * u_don_hat[j];
                    }
                }
            }

            let ch_depths = multidepth.and_then(|md| md.depth_buckets_by_channel.get(&ch).map(Vec::as_slice));
            let ch_groups = multidepth
                .and_then(|md| md.group_ids_by_channel.as_ref())
                .and_then(|gm| gm.get(&ch).map(Vec::as_slice));
            let drift_w = multidepth.map_or(0.0, |md| md.depth_drift_weight);

            let row_solved = solve_calibrated_unembed_row(
                &y_pos_map[&ch],
                &neg_list,
                &u_donor,
                pos_floors[&ch],
                sem_priors.get(&ch).map(Vec::as_slice),
                ch_depths,
                ch_groups,
                drift_w,
                3.2,
                4.5,
                2.5,
            )?;
            unembed_rows.insert(ch, row_solved);
        }

        // Compute `y_neut_cal` from `carrier_states` if supplied, or neutral Turn-1 / cursor mean
        // so all calibrated opcodes share `u_c = cos(theta_0) * y_neut_hat + sin(theta_0) * v_perp_c`
        // on $S^{d-1}(1.0)$ under exact `30 * tanh((y @ u) / 30)` softcapping:
        let y_neut_opt: Option<Vec<f64>> =
            if options.conserve_donor_mass || options.conserve_joint_mass {
                if let Some(cs) = carrier_states {
                    Some(normalize_final_states(cs, norm_weight, options.eps)?.mean_row())
                } else if let Some(md) = multidepth {
                    let mut turn1_sum = vec![0.0_f64; d];
                    let mut turn1_cnt = 0usize;
                    for &ch in &target_channels {
                        if let Some(buckets) = md.depth_buckets_by_channel.get(&ch) {
                            let ym = &y_pos_map[&ch];
                            for (r, &b) in buckets.iter().enumerate() {
                                if b == IsaDepthBucket::Turn1 && r < ym.nrows() {
                                    let row = ym.row(r);
                                    for j in 0..d {
                                        turn1_sum[j] += row[j];
                                    }
                                    turn1_cnt += 1;
                                }
                            }
                        }
                    }
                    if turn1_cnt > 0 {
                        let inv = 1.0 / (turn1_cnt as f64);
                        Some(turn1_sum.into_iter().map(|v| v * inv).collect())
                    } else {
                        let y_refs: Vec<&StateMatrix> = y_pos_map.values().collect();
                        Some(StateMatrix::vstack("all_cursor_carrier", &y_refs)?.mean_row())
                    }
                } else {
                    let y_refs: Vec<&StateMatrix> = y_pos_map.values().collect();
                    Some(StateMatrix::vstack("all_cursor_carrier", &y_refs)?.mean_row())
                }
            } else {
                None
            };

        if let Some(y_neut_cal) = y_neut_opt {
            let y_neut_norm = l2_norm(&y_neut_cal);
            if y_neut_norm > 1e-8 {
                let mu_hat: Vec<f64> = y_neut_cal.iter().map(|&v| v / y_neut_norm).collect();
                let mut v_perp_by_ch: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
                for &ch in &target_channels {
                    let v_p = project_orth_unit_against_axis(&unembed_rows[&ch], &mu_hat);
                    v_perp_by_ch.insert(ch, v_p);
                }

                // Multi-class margin + background suppression polish on $S^{d-1}(1.0) \cap \hat{y}_{\text{neut}}^\perp$:
                if target_channels.len() >= 2 {
                    let sample_norm = l2_norm(y_pos_map[&target_channels[0]].row(0)).max(1.0);
                    let margin_target =
                        0.22 * sample_norm / (target_channels.len() as f64).sqrt();
                    for step_idx in 0..48 {
                        let mut worst_def = 0.0_f64;
                        let mut worst_pair: Option<(ExoChannel, ExoChannel, Vec<f64>)> = None;
                        for &ch in &target_channels {
                            let ym = &y_pos_map[&ch];
                            for r in 0..ym.nrows() {
                                let yr = ym.row(r);
                                let s_self = dot_f64(yr, &v_perp_by_ch[&ch]);
                                let mut best_rival = f64::NEG_INFINITY;
                                let mut rival_ch = ch;
                                for &oth in &target_channels {
                                    if oth != ch {
                                        let s_oth = dot_f64(yr, &v_perp_by_ch[&oth]);
                                        if s_oth > best_rival {
                                            best_rival = s_oth;
                                            rival_ch = oth;
                                        }
                                    }
                                }
                                let def = margin_target - (s_self - best_rival);
                                if def > worst_def {
                                    worst_def = def;
                                    worst_pair = Some((ch, rival_ch, yr.to_vec()));
                                }
                            }
                        }

                        let mut worst_bg_exc = 0.0_f64;
                        let mut worst_bg_item: Option<(ExoChannel, Vec<f64>)> = None;
                        for r in 0..y_bg_norm.nrows() {
                            let yr = y_bg_norm.row(r);
                            let c_proj = dot_f64(yr, &mu_hat);
                            let yr_perp_sq = (dot_f64(yr, yr) - c_proj * c_proj).max(0.0);
                            if yr_perp_sq <= 1e-8 {
                                continue;
                            }
                            let bg_perp_ceil = -0.05 * yr_perp_sq.sqrt();
                            for &ch in &target_channels {
                                let exc = dot_f64(yr, &v_perp_by_ch[&ch]) - bg_perp_ceil;
                                if exc > worst_bg_exc {
                                    worst_bg_exc = exc;
                                    worst_bg_item = Some((ch, yr.to_vec()));
                                }
                            }
                        }

                        if worst_def <= 0.0 && worst_bg_exc <= 0.0 {
                            break;
                        }
                        let lr = 0.12 / (1.0 + 0.03 * (step_idx as f64));
                        if worst_def >= worst_bg_exc {
                            if let Some((win_ch, riv_ch, yr)) = worst_pair {
                                let y_perp = project_orth_unit_against_axis(&yr, &mu_hat);
                                if let Some(vw) = v_perp_by_ch.get_mut(&win_ch) {
                                    let nudged: Vec<f64> =
                                        (0..d).map(|j| vw[j] + lr * y_perp[j]).collect();
                                    *vw = project_orth_unit_against_axis(&nudged, &mu_hat);
                                }
                                if riv_ch != win_ch {
                                    if let Some(vr) = v_perp_by_ch.get_mut(&riv_ch) {
                                        let nudged: Vec<f64> =
                                            (0..d).map(|j| vr[j] - 0.5 * lr * y_perp[j]).collect();
                                        *vr = project_orth_unit_against_axis(&nudged, &mu_hat);
                                    }
                                }
                            }
                        } else if let Some((bad_ch, bg_r)) = worst_bg_item {
                            let bg_perp = project_orth_unit_against_axis(&bg_r, &mu_hat);
                            if let Some(vb) = v_perp_by_ch.get_mut(&bad_ch) {
                                let nudged: Vec<f64> =
                                    (0..d).map(|j| vb[j] - 0.6 * lr * bg_perp[j]).collect();
                                *vb = project_orth_unit_against_axis(&nudged, &mu_hat);
                            }
                        }
                    }
                }

                if options.conserve_joint_mass {
                    let don_soft_logits: Vec<f64> = donor_groups
                        .keys()
                        .map(|&d_id| {
                            softcap_logit(
                                dot_f64(&y_neut_cal, u_sliced.row(d_id as usize)),
                                options.logit_softcap,
                            )
                        })
                        .collect();
                    let lse_donors_soft = logsumexp_f64(&don_soft_logits);
                    let theta_0 = bisect_shared_carrier_theta0(
                        &y_neut_cal,
                        &mu_hat,
                        y_neut_norm,
                        lse_donors_soft,
                        &target_channels,
                        &v_perp_by_ch,
                        Some((&y_bg_norm, &bg_soft_ceils)),
                        options.logit_softcap,
                    );
                    let (cos_t0, sin_t0) = (theta_0.cos(), theta_0.sin());
                    for &ch in &target_channels {
                        let vp = &v_perp_by_ch[&ch];
                        let spherical: Vec<f64> = (0..d)
                            .map(|j| cos_t0 * mu_hat[j] + sin_t0 * vp[j])
                            .collect();
                        unembed_rows.insert(ch, project_unembed_to_unit_sphere(&spherical)?);
                    }
                } else {
                    for (&don_id, g_chs) in &donor_groups {
                        let s_don = softcap_logit(
                            dot_f64(&y_neut_cal, u_sliced.row(don_id as usize)),
                            options.logit_softcap,
                        );
                        let theta_g = bisect_shared_carrier_theta0(
                            &y_neut_cal,
                            &mu_hat,
                            y_neut_norm,
                            s_don,
                            g_chs,
                            &v_perp_by_ch,
                            Some((&y_bg_norm, &bg_soft_ceils)),
                            options.logit_softcap,
                        );
                        let (cos_tg, sin_tg) = (theta_g.cos(), theta_g.sin());
                        for &ch in g_chs {
                            let vp = &v_perp_by_ch[&ch];
                            let spherical: Vec<f64> = (0..d)
                                .map(|j| cos_tg * mu_hat[j] + sin_tg * vp[j])
                                .collect();
                            unembed_rows.insert(ch, project_unembed_to_unit_sphere(&spherical)?);
                        }
                    }
                }
            } else {
                for &ch in &target_channels {
                    let u_unit = project_unembed_to_unit_sphere(&unembed_rows[&ch])?;
                    unembed_rows.insert(ch, u_unit);
                }
            }
        } else {
            for &ch in &target_channels {
                let u_unit = project_unembed_to_unit_sphere(&unembed_rows[&ch])?;
                unembed_rows.insert(ch, u_unit);
            }
        }
    } else {
        for &ch in &target_channels {
            let u_donor = u_sliced.row(ch.unembed_donor_token_id() as usize);
            let u_norm = l2_norm(u_donor);
            if u_norm <= 1e-12 {
                return Err(InklingCompilerError::DegenerateReadout {
                    context: "compile_exo_isa_vocab_patches::cold",
                    reason: format!("zero donor unembed row at {}", ch.unembed_donor_token_id()),
                });
            }
            let self_t = &tint_unembed_means[&ch];
            let others: Vec<&Vec<f64>> = tint_unembed_means
                .iter()
                .filter(|(&k, _)| k != ch)
                .map(|(_, v)| v)
                .collect();
            let contrast: Vec<f64> = if others.is_empty() {
                self_t.clone()
            } else {
                let inv_o = 1.0 / (others.len() as f64);
                (0..d)
                    .map(|j| self_t[j] - others.iter().map(|o| o[j]).sum::<f64>() * inv_o)
                    .collect()
            };
            let c_norm = l2_norm(&contrast);
            let mix: Vec<f64> = (0..d)
                .map(|j| {
                    let c_unit = if c_norm > 1e-12 {
                        contrast[j] / c_norm
                    } else {
                        0.0
                    };
                    (1.0 - options.tint_alpha) * (u_donor[j] / u_norm) + options.tint_alpha * c_unit
                })
                .collect();
            unembed_rows.insert(ch, project_unembed_to_unit_sphere(&mix)?);
        }

        if options.conserve_joint_mass || options.conserve_donor_mass {
            let src_opt = carrier_states.or(h_bg);
            let y_neut = if let Some(src) = src_opt {
                normalize_final_states(src, norm_weight, options.eps)?.mean_row()
            } else {
                let mut don_rows = Vec::with_capacity(donor_groups.len() * d);
                for &don_id in donor_groups.keys() {
                    don_rows.extend_from_slice(u_sliced.row(don_id as usize));
                }
                let dm = StateMatrix::try_new("cold_u_dons", donor_groups.len(), d, don_rows)?;
                normalize_final_states(&dm, norm_weight, options.eps)?.mean_row()
            };
            let yn_norm = l2_norm(&y_neut);
            if yn_norm > 1e-8 {
                let mu_hat: Vec<f64> = y_neut.iter().map(|&v| v / yn_norm).collect();
                let mut v_perp_by_ch: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
                for &ch in &target_channels {
                    v_perp_by_ch.insert(ch, project_orth_unit_against_axis(&unembed_rows[&ch], &mu_hat));
                }
                if options.conserve_joint_mass {
                    let don_soft: Vec<f64> = donor_groups
                        .keys()
                        .map(|&d_id| {
                            softcap_logit(
                                dot_f64(&y_neut, u_sliced.row(d_id as usize)),
                                options.logit_softcap,
                            )
                        })
                        .collect();
                    let lse_don = logsumexp_f64(&don_soft);
                    let theta_0 = bisect_shared_carrier_theta0(
                        &y_neut,
                        &mu_hat,
                        yn_norm,
                        lse_don,
                        &target_channels,
                        &v_perp_by_ch,
                        None,
                        options.logit_softcap,
                    );
                    let (cos_t0, sin_t0) = (theta_0.cos(), theta_0.sin());
                    for &ch in &target_channels {
                        let vp = &v_perp_by_ch[&ch];
                        let spherical: Vec<f64> = (0..d)
                            .map(|j| cos_t0 * mu_hat[j] + sin_t0 * vp[j])
                            .collect();
                        unembed_rows.insert(ch, project_unembed_to_unit_sphere(&spherical)?);
                    }
                } else {
                    for (&don_id, g_chs) in &donor_groups {
                        if g_chs.len() > 1 {
                            let s_don = softcap_logit(
                                dot_f64(&y_neut, u_sliced.row(don_id as usize)),
                                options.logit_softcap,
                            );
                            let theta_g = bisect_shared_carrier_theta0(
                                &y_neut,
                                &mu_hat,
                                yn_norm,
                                s_don,
                                g_chs,
                                &v_perp_by_ch,
                                None,
                                options.logit_softcap,
                            );
                            let (cos_tg, sin_tg) = (theta_g.cos(), theta_g.sin());
                            for &ch in g_chs {
                                let vp = &v_perp_by_ch[&ch];
                                let spherical: Vec<f64> = (0..d)
                                    .map(|j| cos_tg * mu_hat[j] + sin_tg * vp[j])
                                    .collect();
                                unembed_rows.insert(ch, project_unembed_to_unit_sphere(&spherical)?);
                            }
                        }
                    }
                }
            }
        }
    }

    let target_embed_radius = (d as f64).sqrt();
    let mut patches = Vec::with_capacity(target_channels.len() + 2);
    for &ch in &target_channels {
        let embed_f32 = to_sphere_polished_f32(
            &embed_rows[&ch],
            target_embed_radius,
            "compile_exo_isa_vocab_patches::embed_row",
        )?;
        let unembed_f32 = to_sphere_polished_f32(
            &unembed_rows[&ch],
            1.0,
            "compile_exo_isa_vocab_patches::unembed_row",
        )?;
        patches.push(WireVocabChannelPatchJson {
            label: format!("channel:{}", ch.as_str()),
            token_id: ch.token_id(),
            token_str: ch.token_str().to_string(),
            donor_token_id: ch.unembed_donor_token_id(),
            embed_row: embed_f32,
            unembed_row: Some(unembed_f32),
        });
    }
    let role_patches = compile_role_envelope_vocab_patches(
        embed_weight,
        tint_ids_by_role,
        unpadded_v,
        embed_norm_weight,
        options.tint_alpha,
        options.eps,
    )?;
    patches.extend(role_patches);
    Ok(patches)
}

/// Map from rewritten special token ID (`u32`) to its new special-token string.
pub type RewrittenTokenizerMap = BTreeMap<u32, String>;

/// Rewrite all `14` `<|unused_2000XX|>` ISA tokens (`12` outbound opcodes + `2` supervision roles)
/// in `tokenizer.json` and `tokenizer_config.json` (plus optional `special_tokens_map.json`) in
/// `output_dir` with `0` vocabulary resize.
pub fn patch_inkling_tokenizer_files(
    input_dir: &Path,
    output_dir: &Path,
) -> Result<RewrittenTokenizerMap, InklingCompilerError> {
    let bounds = verify_exo_isa_in_bounds()?;
    let tok_json_in = input_dir.join("tokenizer.json");
    let tok_cfg_in = input_dir.join("tokenizer_config.json");
    let raw_tok =
        std::fs::read_to_string(&tok_json_in).map_err(|e| InklingCompilerError::InvalidSpec {
            context: "patch_inkling_tokenizer_files",
            reason: format!("reading {}: {e}", tok_json_in.display()),
        })?;
    let raw_cfg =
        std::fs::read_to_string(&tok_cfg_in).map_err(|e| InklingCompilerError::InvalidSpec {
            context: "patch_inkling_tokenizer_files",
            reason: format!("reading {}: {e}", tok_cfg_in.display()),
        })?;

    let mut by_id: BTreeMap<u32, (&'static str, &'static str)> = BTreeMap::new();
    let mut by_unused: BTreeMap<&'static str, &'static str> = BTreeMap::new();
    for ch in bounds.cloned_channels {
        let orig = ch.original_unused_str().expect("cloned channel");
        by_id.insert(ch.token_id(), (orig, ch.token_str()));
        by_unused.insert(orig, ch.token_str());
    }
    for role in bounds.cloned_roles {
        let orig = role.original_unused_str().expect("cloned role");
        by_id.insert(role.token_id(), (orig, role.token_str()));
        by_unused.insert(orig, role.token_str());
    }

    let mut tok_val: serde_json::Value =
        serde_json::from_str(&raw_tok).map_err(|e| InklingCompilerError::InvalidSpec {
            context: "patch_inkling_tokenizer_files::tokenizer_json",
            reason: e.to_string(),
        })?;
    let mut cfg_val: serde_json::Value =
        serde_json::from_str(&raw_cfg).map_err(|e| InklingCompilerError::InvalidSpec {
            context: "patch_inkling_tokenizer_files::tokenizer_config_json",
            reason: e.to_string(),
        })?;

    let added_len = tok_val
        .get("added_tokens")
        .and_then(|v| v.as_array())
        .ok_or_else(|| InklingCompilerError::InvalidSpec {
            context: "patch_inkling_tokenizer_files",
            reason: "tokenizer.json missing array field added_tokens".to_string(),
        })?
        .len();
    let orig_cfg_vocab_size = cfg_val.get("vocab_size").cloned();

    let mut seen_added = BTreeSet::new();
    if let Some(arr) = tok_val
        .get_mut("added_tokens")
        .and_then(|v| v.as_array_mut())
    {
        for entry in arr.iter_mut() {
            let Some(tid_u64) = entry.get("id").and_then(|v| v.as_u64()) else {
                continue;
            };
            let tid = tid_u64 as u32;
            if let Some(&(orig_u, new_str)) = by_id.get(&tid) {
                let cur = entry
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default();
                if cur != orig_u && cur != new_str {
                    return Err(InklingCompilerError::VocabBounds {
                        reason: format!("added_tokens id={tid} unexpected content={cur:?} (expected {orig_u:?})"),
                    });
                }
                entry["content"] = serde_json::Value::String(new_str.to_string());
                entry["special"] = serde_json::Value::Bool(true);
                seen_added.insert(tid);
            }
        }
    }
    if seen_added.len() != by_id.len() {
        return Err(InklingCompilerError::VocabBounds {
            reason: "tokenizer.json added_tokens missing one or more cloned ISA IDs".to_string(),
        });
    }

    if let Some(vocab_obj) = tok_val
        .get_mut("model")
        .and_then(|m| m.get_mut("vocab"))
        .and_then(|v| v.as_object_mut())
    {
        let orig_len = vocab_obj.len();
        let old_entries: Vec<(String, serde_json::Value)> = vocab_obj
            .iter()
            .map(|(k, v)| {
                let nk = by_unused
                    .get(k.as_str())
                    .map_or_else(|| k.clone(), |&s| s.to_string());
                (nk, v.clone())
            })
            .collect();
        vocab_obj.clear();
        for (k, v) in old_entries {
            vocab_obj.insert(k, v);
        }
        if vocab_obj.len() != orig_len {
            return Err(InklingCompilerError::VocabBounds {
                reason: "tokenizer.json model.vocab size mutated during zero-resize patch"
                    .to_string(),
            });
        }
    }

    let decoder_map = cfg_val
        .get_mut("added_tokens_decoder")
        .and_then(|v| v.as_object_mut())
        .ok_or_else(|| InklingCompilerError::InvalidSpec {
            context: "patch_inkling_tokenizer_files",
            reason: "tokenizer_config.json missing object added_tokens_decoder".to_string(),
        })?;
    let orig_dec_len = decoder_map.len();
    for (&tid, &(orig_u, new_str)) in &by_id {
        let key = tid.to_string();
        let Some(entry) = decoder_map.get_mut(&key) else {
            return Err(InklingCompilerError::VocabBounds {
                reason: format!("added_tokens_decoder missing key {key:?}"),
            });
        };
        let cur = entry
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        if cur != orig_u && cur != new_str {
            return Err(InklingCompilerError::VocabBounds {
                reason: format!("added_tokens_decoder[{key:?}] unexpected content={cur:?}"),
            });
        }
        entry["content"] = serde_json::Value::String(new_str.to_string());
        entry["special"] = serde_json::Value::Bool(true);
    }

    if let Some(ast_arr) = cfg_val
        .get_mut("additional_special_tokens")
        .and_then(|v| v.as_array_mut())
    {
        for item in ast_arr.iter_mut() {
            if let Some(s) = item.as_str() {
                if let Some(&new_s) = by_unused.get(s) {
                    *item = serde_json::Value::String(new_s.to_string());
                }
            }
        }
    }

    if tok_val["added_tokens"].as_array().map(Vec::len) != Some(added_len)
        || cfg_val["added_tokens_decoder"]
            .as_object()
            .map(serde_json::Map::len)
            != Some(orig_dec_len)
        || cfg_val.get("vocab_size") != orig_cfg_vocab_size.as_ref()
    {
        return Err(InklingCompilerError::VocabBounds {
            reason: "tokenizer length mutated during zero-resize patch".to_string(),
        });
    }

    std::fs::create_dir_all(output_dir).map_err(|e| InklingCompilerError::InvalidSpec {
        context: "patch_inkling_tokenizer_files",
        reason: format!("creating {}: {e}", output_dir.display()),
    })?;
    std::fs::write(
        output_dir.join("tokenizer.json"),
        format!(
            "{}\n",
            serde_json::to_string_pretty(&tok_val).expect("json")
        ),
    )
    .map_err(|e| InklingCompilerError::InvalidSpec {
        context: "patch_inkling_tokenizer_files",
        reason: e.to_string(),
    })?;
    std::fs::write(
        output_dir.join("tokenizer_config.json"),
        format!(
            "{}\n",
            serde_json::to_string_pretty(&cfg_val).expect("json")
        ),
    )
    .map_err(|e| InklingCompilerError::InvalidSpec {
        context: "patch_inkling_tokenizer_files",
        reason: e.to_string(),
    })?;

    let spec_map_in = input_dir.join("special_tokens_map.json");
    if spec_map_in.is_file() {
        let sm_raw = std::fs::read_to_string(&spec_map_in).map_err(|e| {
            InklingCompilerError::InvalidSpec {
                context: "patch_inkling_tokenizer_files",
                reason: e.to_string(),
            }
        })?;
        let mut sm_val: serde_json::Value =
            serde_json::from_str(&sm_raw).map_err(|e| InklingCompilerError::InvalidSpec {
                context: "patch_inkling_tokenizer_files",
                reason: e.to_string(),
            })?;
        if let Some(arr) = sm_val
            .get_mut("additional_special_tokens")
            .and_then(|v| v.as_array_mut())
        {
            for item in arr.iter_mut() {
                if let Some(s) = item.as_str() {
                    if let Some(&new_s) = by_unused.get(s) {
                        *item = serde_json::Value::String(new_s.to_string());
                    }
                }
            }
        }
        std::fs::write(
            output_dir.join("special_tokens_map.json"),
            format!("{}\n", serde_json::to_string_pretty(&sm_val).expect("json")),
        )
        .map_err(|e| InklingCompilerError::InvalidSpec {
            context: "patch_inkling_tokenizer_files",
            reason: e.to_string(),
        })?;
    }

    Ok(by_id
        .into_iter()
        .map(|(tid, (_, tstr))| (tid, tstr.to_string()))
        .collect())
}
