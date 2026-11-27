//! Untied `15`-token (`< 200_058`, zero vocabulary resize) multi-depth Fisher `WireVocabChannelPatchJson`
//! compiler and `h_final` LGO-CV separability + confusion-matrix probe (`inkling::vocab_isa`).

use super::jacobian::{project_orthogonal_two_pass, unweighted_rms_norm, weighted_rms_norm};
use super::router_and_diode::{
    add_centered_cov_scaled, add_outer_gram_scaled, mat_row_mean, matvec_faer, slice_rows,
    split_spherical_subcones, stats_min_max_mean_std_pop,
};
use super::skeleton::HydratedInklingSkeleton;
use super::{
    project_rows_onto_basis, row_subspace_basis, solve_linear_mat, solve_linear_vec,
    InklingCompilerError, INKLING_LOGIT_SOFTCAP, INKLING_RMS_EPS,
};
use portia_numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use portia_arch::wire::WireVocabChannelPatchJson;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use portia_core::exo::{
    ExoChannel, ExoRoleEnvelope, INKLING_UNPADDED_VOCAB_SIZE, TOK_IMAGE_PLACEHOLDER,
    TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT, TOK_MESSAGE_TOOL, TOK_MESSAGE_USER,
};
use portia_core::ExoPatchableTokenId;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Context token threshold (`8,192` tokens) at and above which `Inkling2Loop` enters its
/// long-context log-scale attention floor regime (`IsaDepthBucket::BeyondLogScaleFloor`).
pub const INKLING_LOG_SCALE_FLOOR_KV_TOKENS: usize = 8_192;

/// Indexed vocabulary row source (`embed.weight` or `unembed.weight` / `lm_head.weight`)
/// allowing `vocab_isa` solvers to run over compact `< 3 MB` [`SparseVocabTable`] slices
/// from [`HydratedInklingSkeleton`] without allocating a `7.4 GB` dense `201,024 x 2,304` `StateMatrix`.
pub trait VocabRowSource {
    /// Model hidden dimension `d`.
    fn hidden_dim(&self) -> usize;

    /// Logical unpadded/padded row index bound (`token_id < vocab_bound()`).
    fn vocab_bound(&self) -> usize;

    /// Lookup row `token_id` in `fp64`, returning `None` if absent or out of bounds.
    fn get_row(&self, token_id: u32) -> Option<&[f64]>;

    /// Available competitor token IDs `< unpadded_limit` excluding `excluded_ids`.
    fn available_competitor_ids(
        &self,
        unpadded_limit: usize,
        excluded_ids: &BTreeSet<u32>,
    ) -> Vec<u32>;
}

impl VocabRowSource for StateMatrix {
    #[inline]
    fn hidden_dim(&self) -> usize {
        StateMatrix::hidden_dim(self)
    }

    #[inline]
    fn vocab_bound(&self) -> usize {
        self.nrows()
    }

    #[inline]
    fn get_row(&self, token_id: u32) -> Option<&[f64]> {
        let idx = token_id as usize;
        (idx < self.nrows()).then(|| self.row(idx))
    }

    fn available_competitor_ids(
        &self,
        unpadded_limit: usize,
        excluded_ids: &BTreeSet<u32>,
    ) -> Vec<u32> {
        let cap = self.nrows().min(unpadded_limit) as u32;
        (0..cap).filter(|id| !excluded_ids.contains(id)).collect()
    }
}

/// Sparse `token_id -> fp64 row` vocabulary table hydrated from `inkling_skeleton.safetensors`
/// (`vocab.special_*` + `vocab.lexical_*`, `< 200` rows total).
#[derive(Debug, Clone, PartialEq)]
pub struct SparseVocabTable {
    pub hidden_dim: usize,
    pub unpadded_vocab_size: usize,
    pub rows: BTreeMap<u32, Vec<f64>>,
}

impl SparseVocabTable {
    pub fn try_new(
        hidden_dim: usize,
        unpadded_vocab_size: usize,
        rows: BTreeMap<u32, Vec<f64>>,
    ) -> Result<Self, InklingCompilerError> {
        if hidden_dim == 0 || unpadded_vocab_size == 0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "SparseVocabTable::try_new",
                reason: "hidden_dim and unpadded_vocab_size must be > 0".to_string(),
            });
        }
        for (&tid, row) in &rows {
            if row.len() != hidden_dim {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "SparseVocabTable::try_new",
                    expected: hidden_dim,
                    actual: row.len(),
                });
            }
            if row.iter().any(|v| !v.is_finite()) {
                return Err(InklingCompilerError::NonFinite {
                    context: "SparseVocabTable::try_new",
                });
            }
            let _ = tid;
        }
        Ok(Self {
            hidden_dim,
            unpadded_vocab_size,
            rows,
        })
    }

    /// Build sparse `embed.weight` table directly from a hydrated skeleton (`< 200` rows, `0` `7.4 GB` alloc).
    pub fn from_skeleton_embed(
        skeleton: &HydratedInklingSkeleton,
    ) -> Result<Self, InklingCompilerError> {
        let rows = skeleton.sparse_embed_rows();
        if rows.is_empty() {
            return Err(InklingCompilerError::EmptyInput {
                context: "SparseVocabTable::from_skeleton_embed",
            });
        }
        let limit = skeleton
            .vocab_metadata
            .unpadded_vocab_size
            .max(skeleton.config.unpadded_vocab_size);
        Self::try_new(skeleton.config.hidden_size, limit, rows)
    }

    /// Build sparse `unembed.weight` / `lm_head.weight` table directly from a hydrated skeleton.
    pub fn from_skeleton_unembed(
        skeleton: &HydratedInklingSkeleton,
    ) -> Result<Self, InklingCompilerError> {
        let rows = skeleton.sparse_unembed_rows();
        if rows.is_empty() {
            return Err(InklingCompilerError::EmptyInput {
                context: "SparseVocabTable::from_skeleton_unembed",
            });
        }
        let limit = skeleton
            .vocab_metadata
            .unpadded_vocab_size
            .max(skeleton.config.unpadded_vocab_size);
        Self::try_new(skeleton.config.hidden_size, limit, rows)
    }
}

impl VocabRowSource for SparseVocabTable {
    #[inline]
    fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    #[inline]
    fn vocab_bound(&self) -> usize {
        self.unpadded_vocab_size
    }

    #[inline]
    fn get_row(&self, token_id: u32) -> Option<&[f64]> {
        self.rows.get(&token_id).map(Vec::as_slice)
    }

    fn available_competitor_ids(
        &self,
        unpadded_limit: usize,
        excluded_ids: &BTreeSet<u32>,
    ) -> Vec<u32> {
        let cap = self.unpadded_vocab_size.min(unpadded_limit) as u32;
        self.rows
            .keys()
            .copied()
            .filter(|&id| id < cap && !excluded_ids.contains(&id))
            .collect()
    }
}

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
                ExoRoleEnvelope::User
                | ExoRoleEnvelope::Model
                | ExoRoleEnvelope::System
                | ExoRoleEnvelope::Tool => don,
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

/// Build the canonical `14` zero-resize [`safetensors_surgeon::inkling::SpecialTokenRewriteSpec`]
/// entries for the `15`-token `Exo` Parent-Hub ISA (`12` cloned `ExoChannel` opcodes + `2` cloned
/// `ExoRoleEnvelope` tokens, preserving `200_054` `TOK_IMAGE_PLACEHOLDER`).
pub fn canonical_exo_isa_tokenizer_rewrite_specs(
) -> Result<Vec<safetensors_surgeon::inkling::SpecialTokenRewriteSpec>, InklingCompilerError> {
    let report = verify_exo_isa_in_bounds()?;
    let mut specs = Vec::with_capacity(report.cloned_channels.len() + report.cloned_roles.len());
    for ch in ExoChannel::ALL {
        if let Some(expected_old) = ch.original_unused_str() {
            let core_tid = ExoPatchableTokenId::from(ch);
            let token_id =
                safetensors_surgeon::ExoPatchableTokenId::try_new(core_tid.get()).map_err(|e| {
                    InklingCompilerError::VocabBounds {
                        reason: e.to_string(),
                    }
                })?;
            specs.push(safetensors_surgeon::inkling::SpecialTokenRewriteSpec {
                token_id,
                expected_old_token: expected_old.to_string(),
                new_token: ch.token_str().to_string(),
            });
        }
    }
    for role in ExoRoleEnvelope::ALL {
        if let Some(expected_old) = role.original_unused_str() {
            let core_tid = ExoPatchableTokenId::try_from(role).map_err(|e| {
                InklingCompilerError::VocabBounds {
                    reason: e.to_string(),
                }
            })?;
            let token_id =
                safetensors_surgeon::ExoPatchableTokenId::try_new(core_tid.get()).map_err(|e| {
                    InklingCompilerError::VocabBounds {
                        reason: e.to_string(),
                    }
                })?;
            specs.push(safetensors_surgeon::inkling::SpecialTokenRewriteSpec {
                token_id,
                expected_old_token: expected_old.to_string(),
                new_token: role.token_str().to_string(),
            });
        }
    }
    Ok(specs)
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

fn to_sphere_polished_f32(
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

fn two_pass_gs_against_orthonormal(vec: &[f64], basis: &[Vec<f64>]) -> Vec<f64> {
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
fn compile_channel_embed_row_with_qr_bank<E: VocabRowSource + ?Sized>(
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

fn build_common_embed_donor_basis<E: VocabRowSource + ?Sized>(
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

fn build_non_cloned_unembed_faer<U: VocabRowSource + ?Sized>(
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

const CARRIER_MASS_CONSERVATION_TOL_NATS: f64 = 1e-3;
const BG_SOFTCAP_CEILING_TOL_LOGITS: f64 = 1e-4;

fn invert_softcap_ceiling(soft_ceil: f64, logit_softcap: f64) -> f64 {
    let ratio = (soft_ceil / logit_softcap).clamp(-0.999_999_999_999, 0.999_999_999_999);
    logit_softcap * ratio.atanh()
}

/// Bisect shared polar angle `theta_0` in `[theta_min, theta_max]` under exact `30 * tanh((y @ u) / 30)`
/// softcapping so `u_c = cos(theta_0) * y_neut_hat + sin(theta_0) * v_perp_c` has **identical** intrinsic
/// carrier cosine across all calibrated opcodes while strictly satisfying **both** donor partition-mass
/// conservation and background-state softcapped logit ceilings (failing closed if infeasible, `B13.4`).
#[allow(clippy::too_many_arguments)]
fn bisect_shared_carrier_theta0(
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

/// Multi-depth (`Turn 1 / 4 / 7+ / >= 8,192` depth-bucketed within-group covariance) Fisher ISA compiler
/// projecting all `embed_row`s onto $S^{d-1}(\sqrt{d})$ (with `tint_alpha = 0.60`, common `{200049, 200057}`
/// donor orthogonal complement projection, and cross-channel 2-pass QR) and all `unembed_row`s onto $S^{d-1}(1.0)$.
#[allow(clippy::too_many_arguments)]
pub fn compile_exo_isa_vocab_patches_multidepth<E, U>(
    embed_weight: &E,
    unembed_weight: &U,
    tint_ids_by_channel: &BTreeMap<ExoChannel, Vec<u32>>,
    tint_ids_by_role: &BTreeMap<ExoRoleEnvelope, Vec<u32>>,
    h_pos_by_channel: Option<&BTreeMap<ExoChannel, StateMatrix>>,
    h_bg: Option<&StateMatrix>,
    norm_weight: Option<&[f64]>,
    embed_norm_weight: Option<&[f64]>,
    carrier_states: Option<&StateMatrix>,
    multidepth: Option<&MultiDepthVocabMetadata>,
    options: &VocabIsaCompileOptions,
) -> Result<Vec<WireVocabChannelPatchJson>, InklingCompilerError>
where
    E: VocabRowSource + ?Sized,
    U: VocabRowSource + ?Sized,
{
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
    if !options.depth_penalty.is_finite() || options.depth_penalty < 0.0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_exo_isa_vocab_patches",
            reason: format!(
                "depth_penalty ({}) must be finite and >= 0",
                options.depth_penalty
            ),
        });
    }

    let unpadded_v = unembed_weight.vocab_bound().min(INKLING_UNPADDED_VOCAB_SIZE);
    if embed_weight.vocab_bound() < unpadded_v {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_exo_isa_vocab_patches::embed_rows",
            expected: unpadded_v,
            actual: embed_weight.vocab_bound(),
        });
    }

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

    let common_embed_donors = build_common_embed_donor_basis(
        embed_weight,
        &[TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT],
        embed_norm_weight,
        options.eps,
    )?;
    let mut cross_channel_qr_bank: Vec<Vec<f64>> = Vec::with_capacity(target_channels.len());
    let mut embed_rows: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
    for &ch in &target_channels {
        let e_row = if ch.original_unused_str().is_some() {
            compile_channel_embed_row_with_qr_bank(
                embed_weight,
                ch.embed_donor_token_id(),
                &tint_ids_by_channel[&ch],
                options.tint_alpha,
                embed_norm_weight,
                options.eps,
                &common_embed_donors,
                &mut cross_channel_qr_bank,
            )?
            .0
        } else {
            let nat_e = embed_weight.get_row(ch.token_id()).ok_or_else(|| {
                InklingCompilerError::VocabBounds {
                    reason: format!("missing native channel embed row {}", ch.token_id()),
                }
            })?;
            project_embed_to_modula_sphere(nat_e)?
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

    let get_unembed_row = |tid: u32, ctx: &'static str| -> Result<&[f64], InklingCompilerError> {
        if (tid as usize) >= unpadded_v {
            return Err(InklingCompilerError::VocabBounds {
                reason: format!("{ctx}: token_id={tid} >= unpadded_v={unpadded_v}"),
            });
        }
        unembed_weight
            .get_row(tid)
            .ok_or_else(|| InklingCompilerError::VocabBounds {
                reason: format!("{ctx}: missing unembed row token_id={tid}"),
            })
    };

    let mut common_unembed_donors = Vec::with_capacity(donor_groups.len());
    for &did in donor_groups.keys() {
        common_unembed_donors.push(get_unembed_row(did, "common_unembed_donors")?.to_vec());
    }

    let mut tint_unembed_means: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
    for (&ch, tids) in tint_ids_by_channel {
        if !tids.is_empty() && tids.iter().all(|&t| (t as usize) < unpadded_v) {
            let mut mean_u = vec![0.0_f64; d];
            let mut valid_cnt = 0usize;
            for &t in tids {
                if let Some(r) = unembed_weight.get_row(t) {
                    for j in 0..d {
                        mean_u[j] += r[j];
                    }
                    valid_cnt += 1;
                }
            }
            if valid_cnt > 0 {
                let inv_k = 1.0 / (valid_cnt as f64);
                for v in &mut mean_u {
                    *v *= inv_k;
                }
                let orth_u =
                    project_orthogonal_two_pass(&mean_u, &common_unembed_donors, &[], 1e-12)?;
                tint_unembed_means.insert(
                    ch,
                    if l2_norm(&orth_u) > 1e-12 {
                        orth_u
                    } else {
                        mean_u
                    },
                );
            }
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
        let patched_ids: BTreeSet<u32> = target_channels.iter().map(|c| c.token_id()).collect();
        let u_kept = build_non_cloned_unembed_faer(unembed_weight, unpadded_v, &patched_ids);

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
                let u_nat = get_unembed_row(ch.token_id(), "native_ceiling")?;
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
            let mut u_donor = get_unembed_row(don_id, "calibrated_donor")?.to_vec();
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

            let ch_depths =
                multidepth.and_then(|md| md.depth_buckets_by_channel.get(&ch).map(Vec::as_slice));
            let ch_groups = multidepth
                .and_then(|md| md.group_ids_by_channel.as_ref())
                .and_then(|gm| gm.get(&ch).map(Vec::as_slice));
            let drift_w = multidepth.map_or(options.depth_penalty, |md| {
                md.depth_drift_weight.max(options.depth_penalty)
            });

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
            if y_neut_norm <= 1e-8 {
                return Err(InklingCompilerError::DegenerateReadout {
                    context: "compile_exo_isa_vocab_patches_multidepth::y_neut_cal",
                    reason: format!(
                        "neutral carrier state norm {y_neut_norm:.3e} <= 1e-8 while donor mass conservation was requested"
                    ),
                });
            }
            let mu_hat: Vec<f64> = y_neut_cal.iter().map(|&v| v / y_neut_norm).collect();
            let mut v_perp_by_ch: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
            for &ch in &target_channels {
                let v_p = project_orth_unit_against_axis(&unembed_rows[&ch], &mu_hat);
                v_perp_by_ch.insert(ch, v_p);
            }

            let mut don_soft_logits = Vec::with_capacity(donor_groups.len());
            for &d_id in donor_groups.keys() {
                let u_d = get_unembed_row(d_id, "joint_donor")?;
                don_soft_logits.push(softcap_logit(dot_f64(&y_neut_cal, u_d), options.logit_softcap));
            }
            let lse_donors_soft = logsumexp_f64(&don_soft_logits);

            // Estimate reference `theta_ref` per channel so the perpendicular polish loop directly
            // enforces the true `bg_soft_ceils` requirement `(cos * c_proj + sin * perp_dot) <= z_ceil`:
            let mut ref_theta_by_ch: BTreeMap<ExoChannel, f64> = BTreeMap::new();
            if options.conserve_joint_mass {
                let target_single = lse_donors_soft - (target_channels.len() as f64).ln();
                let z_req = invert_softcap_ceiling(target_single, options.logit_softcap);
                let cos_ref = (z_req / y_neut_norm).clamp(-0.998, 0.998);
                let th = cos_ref.acos();
                for &ch in &target_channels {
                    ref_theta_by_ch.insert(ch, th);
                }
            } else {
                for (&don_id, g_chs) in &donor_groups {
                    let u_d = get_unembed_row(don_id, "group_donor")?;
                    let s_don = softcap_logit(dot_f64(&y_neut_cal, u_d), options.logit_softcap);
                    let target_single = s_don - (g_chs.len() as f64).ln();
                    let z_req = invert_softcap_ceiling(target_single, options.logit_softcap);
                    let cos_ref = (z_req / y_neut_norm).clamp(-0.998, 0.998);
                    let th = cos_ref.acos();
                    for &ch in g_chs {
                        ref_theta_by_ch.insert(ch, th);
                    }
                }
            }

            let bg_raw_ceils: Vec<f64> = bg_soft_ceils
                .iter()
                .map(|&sc| invert_softcap_ceiling(sc, options.logit_softcap))
                .collect();
            let bg_perp_rows: Vec<(Vec<f64>, f64, f64)> = (0..y_bg_norm.nrows())
                .map(|r| {
                    let yr = y_bg_norm.row(r);
                    let c_proj = dot_f64(yr, &mu_hat);
                    let a_r: Vec<f64> = (0..d).map(|j| yr[j] - c_proj * mu_hat[j]).collect();
                    let a_sq = dot_f64(&a_r, &a_r);
                    (a_r, a_sq, c_proj)
                })
                .collect();

            let project_channel_onto_bg_cap =
                |ch: ExoChannel, v_cur: &mut Vec<f64>, sweeps: usize| -> f64 {
                    let th = ref_theta_by_ch[&ch];
                    let cos_th = th.cos();
                    let sin_th = th.sin().max(1e-4);
                    let mut max_exc = 0.0_f64;
                    for _ in 0..sweeps {
                        let mut changed = false;
                        for ((a_r, a_sq, c_proj), &bg_raw_ceil) in
                            bg_perp_rows.iter().zip(bg_raw_ceils.iter())
                        {
                            if *a_sq <= 1e-12 {
                                continue;
                            }
                            let a_norm = a_sq.sqrt();
                            let default_perp_ceil = -0.05 * a_norm;
                            let req_perp_ceil = ((bg_raw_ceil - 0.02) - cos_th * c_proj) / sin_th;
                            let eff_ceil = default_perp_ceil.min(req_perp_ceil);
                            if eff_ceil <= -0.995 * a_norm {
                                continue;
                            }
                            let cur_dot = dot_f64(a_r, v_cur);
                            if cur_dot > eff_ceil {
                                let step = 1.05 * (cur_dot - eff_ceil) / *a_sq;
                                for j in 0..d {
                                    v_cur[j] -= step * a_r[j];
                                }
                                if l2_norm(v_cur) <= 1e-9 {
                                    for j in 0..d {
                                        v_cur[j] = -a_r[j] / a_norm;
                                    }
                                } else {
                                    *v_cur = project_orth_unit_against_axis(v_cur, &mu_hat);
                                }
                                changed = true;
                            }
                        }
                        if !changed {
                            break;
                        }
                    }
                    for ((a_r, a_sq, c_proj), &bg_raw_ceil) in
                        bg_perp_rows.iter().zip(bg_raw_ceils.iter())
                    {
                        if *a_sq <= 1e-12 {
                            continue;
                        }
                        let default_perp_ceil = -0.05 * a_sq.sqrt();
                        let req_perp_ceil = ((bg_raw_ceil - 0.02) - cos_th * c_proj) / sin_th;
                        let eff_ceil = default_perp_ceil.min(req_perp_ceil);
                        max_exc = max_exc.max(dot_f64(a_r, v_cur) - eff_ceil);
                    }
                    max_exc
                };

            for &ch in &target_channels {
                if let Some(vc) = v_perp_by_ch.get_mut(&ch) {
                    let _ = project_channel_onto_bg_cap(ch, vc, 8);
                }
            }

            // Multi-class margin + exact spherical-cap background ceiling polish on $S^{d-1}(1.0) \cap \hat{y}_{\text{neut}}^\perp$:
            let sample_norm = l2_norm(y_pos_map[&target_channels[0]].row(0)).max(1.0);
            let margin_target = if target_channels.len() >= 2 {
                0.22 * sample_norm / (target_channels.len() as f64).sqrt()
            } else {
                0.0
            };
            for step_idx in 0..64 {
                let mut worst_def = 0.0_f64;
                let mut worst_pair: Option<(ExoChannel, ExoChannel, Vec<f64>)> = None;
                if target_channels.len() >= 2 {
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
                }
                if worst_def <= 0.0 {
                    break;
                }
                let lr = 0.16 / (1.0 + 0.03 * (step_idx as f64));
                if let Some((win_ch, riv_ch, yr)) = worst_pair {
                    let y_perp = project_orth_unit_against_axis(&yr, &mu_hat);
                    if let Some(vw) = v_perp_by_ch.get_mut(&win_ch) {
                        let nudged: Vec<f64> = (0..d).map(|j| vw[j] + lr * y_perp[j]).collect();
                        *vw = project_orth_unit_against_axis(&nudged, &mu_hat);
                        let _ = project_channel_onto_bg_cap(win_ch, vw, 4);
                    }
                    if riv_ch != win_ch {
                        if let Some(vr) = v_perp_by_ch.get_mut(&riv_ch) {
                            let nudged: Vec<f64> =
                                (0..d).map(|j| vr[j] - 0.5 * lr * y_perp[j]).collect();
                            *vr = project_orth_unit_against_axis(&nudged, &mu_hat);
                            let _ = project_channel_onto_bg_cap(riv_ch, vr, 4);
                        }
                    }
                }
            }
            for &ch in &target_channels {
                if let Some(vc) = v_perp_by_ch.get_mut(&ch) {
                    let _ = project_channel_onto_bg_cap(ch, vc, 12);
                }
            }

            if options.conserve_joint_mass {
                let theta_0 = bisect_shared_carrier_theta0(
                    &y_neut_cal,
                    &mu_hat,
                    y_neut_norm,
                    lse_donors_soft,
                    &target_channels,
                    &v_perp_by_ch,
                    Some((&y_bg_norm, &bg_soft_ceils)),
                    options.logit_softcap,
                )?;
                let (cos_t0, sin_t0) = (theta_0.cos(), theta_0.sin());
                for &ch in &target_channels {
                    let vp = &v_perp_by_ch[&ch];
                    let spherical: Vec<f64> =
                        (0..d).map(|j| cos_t0 * mu_hat[j] + sin_t0 * vp[j]).collect();
                    unembed_rows.insert(ch, project_unembed_to_unit_sphere(&spherical)?);
                }
                let emitted_soft: Vec<f64> = target_channels
                    .iter()
                    .map(|ch| {
                        let u_f32_rt: Vec<f64> = unembed_rows[ch]
                            .iter()
                            .map(|&v| f64::from(v as f32))
                            .collect();
                        softcap_logit(dot_f64(&y_neut_cal, &u_f32_rt), options.logit_softcap)
                    })
                    .collect();
                let lse_emitted = logsumexp_f64(&emitted_soft);
                if (lse_emitted - lse_donors_soft).abs() > CARRIER_MASS_CONSERVATION_TOL_NATS {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "compile_exo_isa_vocab_patches_multidepth::joint_mass_verification",
                        reason: format!(
                            "emitted vocabulary rows failed joint donor partition-mass conservation (lse_emitted={lse_emitted:.5} vs lse_donors={lse_donors_soft:.5})"
                        ),
                    });
                }
            } else {
                for (&don_id, g_chs) in &donor_groups {
                    let u_d = get_unembed_row(don_id, "group_donor")?;
                    let s_don = softcap_logit(dot_f64(&y_neut_cal, u_d), options.logit_softcap);
                    let theta_g = bisect_shared_carrier_theta0(
                        &y_neut_cal,
                        &mu_hat,
                        y_neut_norm,
                        s_don,
                        g_chs,
                        &v_perp_by_ch,
                        Some((&y_bg_norm, &bg_soft_ceils)),
                        options.logit_softcap,
                    )?;
                    let (cos_tg, sin_tg) = (theta_g.cos(), theta_g.sin());
                    for &ch in g_chs {
                        let vp = &v_perp_by_ch[&ch];
                        let spherical: Vec<f64> =
                            (0..d).map(|j| cos_tg * mu_hat[j] + sin_tg * vp[j]).collect();
                        unembed_rows.insert(ch, project_unembed_to_unit_sphere(&spherical)?);
                    }
                    let grp_soft: Vec<f64> = g_chs
                        .iter()
                        .map(|ch| {
                            let u_f32_rt: Vec<f64> = unembed_rows[ch]
                                .iter()
                                .map(|&v| f64::from(v as f32))
                                .collect();
                            softcap_logit(dot_f64(&y_neut_cal, &u_f32_rt), options.logit_softcap)
                        })
                        .collect();
                    let lse_grp = logsumexp_f64(&grp_soft);
                    if (lse_grp - s_don).abs() > CARRIER_MASS_CONSERVATION_TOL_NATS {
                        return Err(InklingCompilerError::InvalidSpec {
                            context: "compile_exo_isa_vocab_patches_multidepth::donor_group_mass_verification",
                            reason: format!(
                                "emitted donor group {don_id} failed partition-mass conservation (lse_group={lse_grp:.5} vs s_donor={s_don:.5})"
                            ),
                        });
                    }
                }
            }
        } else {
            for &ch in &target_channels {
                let u_unit = project_unembed_to_unit_sphere(&unembed_rows[&ch])?;
                unembed_rows.insert(ch, u_unit);
            }
        }

        // Verify background ceiling across ALL emitted `f32`-quantized channel unembed rows (`B13.4`):
        for &ch in &target_channels {
            let u_f32_rt: Vec<f64> = unembed_rows[&ch]
                .iter()
                .map(|&v| f64::from(v as f32))
                .collect();
            for (r, &bg_soft_ceil) in bg_soft_ceils.iter().enumerate() {
                let s_bg = softcap_logit(
                    dot_f64(y_bg_norm.row(r), &u_f32_rt),
                    options.logit_softcap,
                );
                if s_bg > bg_soft_ceil + BG_SOFTCAP_CEILING_TOL_LOGITS {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "compile_exo_isa_vocab_patches_multidepth::bg_ceiling_verification",
                        reason: format!(
                            "emitted unembed row for {ch} violated background logit ceiling at row {r} (soft_logit={s_bg:.4} > ceil={bg_soft_ceil:.4})"
                        ),
                    });
                }
            }
        }
    } else {
        let mut cold_qr_bank: Vec<Vec<f64>> = Vec::with_capacity(target_channels.len());
        for &ch in &target_channels {
            let u_donor = get_unembed_row(ch.unembed_donor_token_id(), "cold_donor")?;
            let u_norm = l2_norm(u_donor);
            if u_norm <= 1e-12 {
                return Err(InklingCompilerError::DegenerateReadout {
                    context: "compile_exo_isa_vocab_patches::cold",
                    reason: format!("zero donor unembed row at {}", ch.unembed_donor_token_id()),
                });
            }
            let Some(self_t) = tint_unembed_means.get(&ch) else {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_exo_isa_vocab_patches::cold",
                    reason: format!("missing tint_unembed_means for {ch}"),
                });
            };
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
            let qr_c = two_pass_gs_against_orthonormal(&contrast, &cold_qr_bank);
            let c_unit_vec = if l2_norm(&qr_c) > 1e-9 {
                let q = normalize_unit_vec(&qr_c).expect("norm > 1e-9");
                cold_qr_bank.push(q.clone());
                Some(q)
            } else {
                normalize_unit_vec(&contrast)
            };
            let mix: Vec<f64> = (0..d)
                .map(|j| {
                    let c_unit = c_unit_vec.as_ref().map_or(0.0, |q| q[j]);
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
                    don_rows.extend_from_slice(get_unembed_row(don_id, "cold_u_dons")?);
                }
                let dm = StateMatrix::try_new("cold_u_dons", donor_groups.len(), d, don_rows)?;
                normalize_final_states(&dm, norm_weight, options.eps)?.mean_row()
            };
            let yn_norm = l2_norm(&y_neut);
            if yn_norm > 1e-8 {
                let mu_hat: Vec<f64> = y_neut.iter().map(|&v| v / yn_norm).collect();
                let mut v_perp_by_ch: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
                for &ch in &target_channels {
                    v_perp_by_ch.insert(
                        ch,
                        project_orth_unit_against_axis(&unembed_rows[&ch], &mu_hat),
                    );
                }
                if options.conserve_joint_mass {
                    let mut don_soft = Vec::with_capacity(donor_groups.len());
                    for &d_id in donor_groups.keys() {
                        let u_d = get_unembed_row(d_id, "cold_joint_donor")?;
                        don_soft.push(softcap_logit(dot_f64(&y_neut, u_d), options.logit_softcap));
                    }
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
                    )?;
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
                            let u_d = get_unembed_row(don_id, "cold_group_donor")?;
                            let s_don =
                                softcap_logit(dot_f64(&y_neut, u_d), options.logit_softcap);
                            let theta_g = bisect_shared_carrier_theta0(
                                &y_neut,
                                &mu_hat,
                                yn_norm,
                                s_don,
                                g_chs,
                                &v_perp_by_ch,
                                None,
                                options.logit_softcap,
                            )?;
                            let (cos_tg, sin_tg) = (theta_g.cos(), theta_g.sin());
                            for &ch in g_chs {
                                let vp = &v_perp_by_ch[&ch];
                                let spherical: Vec<f64> = (0..d)
                                    .map(|j| cos_tg * mu_hat[j] + sin_tg * vp[j])
                                    .collect();
                                unembed_rows
                                    .insert(ch, project_unembed_to_unit_sphere(&spherical)?);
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

/// Leave-One-Group-Out cross-validation confusion-matrix report for calibrated `15`-token `Exo` ISA
/// `unembed` patches under `30 * tanh(z / 30)` softcapped decoding (`Wave-9A`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocabIsaLgoCvReport {
    pub num_groups: usize,
    pub channel_order: Vec<ExoChannel>,
    pub cv_top1_acc: f64,
    pub min_channel_cv_acc: f64,
    pub per_channel_cv_acc: BTreeMap<ExoChannel, f64>,
    pub confusion_matrix: Vec<Vec<usize>>,
    pub max_off_diagonal_confusions: usize,
}

/// Evaluate Leave-One-Group-Out cross-validation top-1 accuracy and the `[C x C]` confusion matrix
/// for [`compile_exo_isa_vocab_patches_multidepth`] across disjoint repo/scenario groups.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_exo_isa_unembed_lgo_cv<E, U>(
    embed_weight: &E,
    unembed_weight: &U,
    tint_ids_by_channel: &BTreeMap<ExoChannel, Vec<u32>>,
    tint_ids_by_role: &BTreeMap<ExoRoleEnvelope, Vec<u32>>,
    h_pos_by_channel: &BTreeMap<ExoChannel, StateMatrix>,
    h_bg: &StateMatrix,
    norm_weight: Option<&[f64]>,
    embed_norm_weight: Option<&[f64]>,
    carrier_states: Option<&StateMatrix>,
    multidepth: &MultiDepthVocabMetadata,
    options: &VocabIsaCompileOptions,
) -> Result<VocabIsaLgoCvReport, InklingCompilerError>
where
    E: VocabRowSource + ?Sized,
    U: VocabRowSource + ?Sized,
{
    let Some(group_map) = &multidepth.group_ids_by_channel else {
        return Err(InklingCompilerError::InvalidSpec {
            context: "evaluate_exo_isa_unembed_lgo_cv",
            reason: "multidepth.group_ids_by_channel is required for Leave-One-Group-Out CV"
                .to_string(),
        });
    };
    let Some(bg_gids) = &multidepth.bg_group_ids else {
        return Err(InklingCompilerError::InvalidSpec {
            context: "evaluate_exo_isa_unembed_lgo_cv",
            reason: "multidepth.bg_group_ids is required so h_bg never leaks held-out groups"
                .to_string(),
        });
    };
    if bg_gids.len() != h_bg.nrows() {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "evaluate_exo_isa_unembed_lgo_cv::bg_group_ids",
            expected: h_bg.nrows(),
            actual: bg_gids.len(),
        });
    }
    let carrier_gids_opt = if let Some(cs) = carrier_states {
        let Some(cgids) = multidepth.carrier_group_ids.as_deref() else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "evaluate_exo_isa_unembed_lgo_cv",
                reason: "multidepth.carrier_group_ids is required when carrier_states is provided"
                    .to_string(),
            });
        };
        if cgids.len() != cs.nrows() {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "evaluate_exo_isa_unembed_lgo_cv::carrier_group_ids",
                expected: cs.nrows(),
                actual: cgids.len(),
            });
        }
        Some(cgids)
    } else {
        None
    };

    let channels: Vec<ExoChannel> = h_pos_by_channel.keys().copied().collect();
    if channels.len() < 2 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "evaluate_exo_isa_unembed_lgo_cv",
            reason: "requires at least 2 ExoChannels".to_string(),
        });
    }

    let mut all_groups = BTreeSet::new();
    for &ch in &channels {
        let Some(gids) = group_map.get(&ch) else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "evaluate_exo_isa_unembed_lgo_cv",
                reason: format!("missing group_ids for {ch}"),
            });
        };
        if gids.len() != h_pos_by_channel[&ch].nrows() {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "evaluate_exo_isa_unembed_lgo_cv::group_ids",
                expected: h_pos_by_channel[&ch].nrows(),
                actual: gids.len(),
            });
        }
        for &g in gids {
            all_groups.insert(g);
        }
    }
    if all_groups.len() < 2 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "evaluate_exo_isa_unembed_lgo_cv",
            reason: "Leave-One-Group-Out CV requires at least 2 distinct groups".to_string(),
        });
    }

    let n_cls = channels.len();
    let mut confusion_matrix = vec![vec![0usize; n_cls]; n_cls];
    let mut total_eval = 0usize;
    let mut total_hits = 0usize;

    for &heldout_g in &all_groups {
        let mut h_tr = BTreeMap::new();
        let mut d_tr = BTreeMap::new();
        let mut g_tr = BTreeMap::new();
        let mut tr_group_union = Vec::new();
        for &ch in &channels {
            let hm = &h_pos_by_channel[&ch];
            let gids = &group_map[&ch];
            let tr_idxs: Vec<usize> = (0..hm.nrows()).filter(|&i| gids[i] != heldout_g).collect();
            if tr_idxs.is_empty() {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "evaluate_exo_isa_unembed_lgo_cv",
                    reason: format!("holding out group {heldout_g} left empty train set for {ch}"),
                });
            }
            h_tr.insert(ch, slice_rows(hm, &tr_idxs, "isa_lgo_cv_tr")?);
            if let Some(b_vec) = multidepth.depth_buckets_by_channel.get(&ch) {
                d_tr.insert(ch, tr_idxs.iter().map(|&i| b_vec[i]).collect());
            }
            let ch_tr_gids: Vec<usize> = tr_idxs.iter().map(|&i| gids[i]).collect();
            tr_group_union.extend_from_slice(&ch_tr_gids);
            g_tr.insert(ch, ch_tr_gids);
        }

        let bg_tr_idxs: Vec<usize> = (0..h_bg.nrows())
            .filter(|&i| bg_gids[i] != heldout_g)
            .collect();
        if bg_tr_idxs.is_empty() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "evaluate_exo_isa_unembed_lgo_cv",
                reason: format!("holding out group {heldout_g} left empty h_bg train split"),
            });
        }
        let h_bg_tr = slice_rows(h_bg, &bg_tr_idxs, "isa_lgo_cv_bg_tr")?;
        let bg_tr_gids: Vec<usize> = bg_tr_idxs.iter().map(|&i| bg_gids[i]).collect();
        tr_group_union.extend_from_slice(&bg_tr_gids);

        let (carrier_tr_opt, carrier_tr_gids_opt) = match (carrier_states, carrier_gids_opt) {
            (Some(cs), Some(cgids)) => {
                let c_tr_idxs: Vec<usize> = (0..cs.nrows())
                    .filter(|&i| cgids[i] != heldout_g)
                    .collect();
                if c_tr_idxs.is_empty() {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "evaluate_exo_isa_unembed_lgo_cv",
                        reason: format!(
                            "holding out group {heldout_g} left empty carrier_states train split"
                        ),
                    });
                }
                let c_tr_gids: Vec<usize> = c_tr_idxs.iter().map(|&i| cgids[i]).collect();
                tr_group_union.extend_from_slice(&c_tr_gids);
                (
                    Some(slice_rows(cs, &c_tr_idxs, "isa_lgo_cv_carrier_tr")?),
                    Some(c_tr_gids),
                )
            }
            _ => (None, None),
        };

        super::router_and_diode::verify_disjoint_repo_groups(&tr_group_union, &[heldout_g])?;

        let fold_md = MultiDepthVocabMetadata {
            depth_buckets_by_channel: d_tr,
            group_ids_by_channel: Some(g_tr),
            bg_group_ids: Some(bg_tr_gids),
            carrier_group_ids: carrier_tr_gids_opt,
            depth_drift_weight: multidepth.depth_drift_weight,
        };
        let patches = compile_exo_isa_vocab_patches_multidepth(
            embed_weight,
            unembed_weight,
            tint_ids_by_channel,
            tint_ids_by_role,
            Some(&h_tr),
            Some(&h_bg_tr),
            norm_weight,
            embed_norm_weight,
            carrier_tr_opt.as_ref(),
            Some(&fold_md),
            options,
        )?;
        let mut u_fold: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
        for vp in &patches {
            if let Some(ch_str) = vp.label.strip_prefix("channel:") {
                if let Some(ch) = ExoChannel::parse_flexible(ch_str) {
                    if let Some(ur) = &vp.unembed_row {
                        u_fold.insert(ch, ur.iter().map(|&x| f64::from(x)).collect());
                    }
                }
            }
        }

        for (true_idx, &ch) in channels.iter().enumerate() {
            let hm = &h_pos_by_channel[&ch];
            let gids = &group_map[&ch];
            let va_idxs: Vec<usize> = (0..hm.nrows()).filter(|&i| gids[i] == heldout_g).collect();
            if va_idxs.is_empty() {
                continue;
            }
            let h_va = slice_rows(hm, &va_idxs, "isa_lgo_cv_va")?;
            let y_va = normalize_final_states(&h_va, norm_weight, options.eps)?;
            for r in 0..y_va.nrows() {
                let yr = y_va.row(r);
                let pred_idx = (0..n_cls)
                    .max_by(|&a, &b| {
                        let sa = softcap_logit(
                            dot_f64(yr, &u_fold[&channels[a]]),
                            options.logit_softcap,
                        );
                        let sb = softcap_logit(
                            dot_f64(yr, &u_fold[&channels[b]]),
                            options.logit_softcap,
                        );
                        sa.total_cmp(&sb)
                    })
                    .unwrap_or(0);
                confusion_matrix[true_idx][pred_idx] += 1;
                total_eval += 1;
                if pred_idx == true_idx {
                    total_hits += 1;
                }
            }
        }
    }

    let mut per_channel_cv_acc = BTreeMap::new();
    let mut min_ch_acc = 1.0_f64;
    let mut max_off_diag = 0usize;
    for (cls_i, &ch) in channels.iter().enumerate() {
        let row_sum: usize = confusion_matrix[cls_i].iter().sum();
        let hits = confusion_matrix[cls_i][cls_i];
        let acc = (hits as f64) / (row_sum.max(1) as f64);
        min_ch_acc = min_ch_acc.min(acc);
        per_channel_cv_acc.insert(ch, acc);
        for (pred_i, &cnt) in confusion_matrix[cls_i].iter().enumerate() {
            if pred_i != cls_i {
                max_off_diag = max_off_diag.max(cnt);
            }
        }
    }

    Ok(VocabIsaLgoCvReport {
        num_groups: all_groups.len(),
        channel_order: channels,
        cv_top1_acc: (total_hits as f64) / (total_eval.max(1) as f64),
        min_channel_cv_acc: min_ch_acc,
        per_channel_cv_acc,
        confusion_matrix,
        max_off_diagonal_confusions: max_off_diag,
    })
}
