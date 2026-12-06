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
    ExoChannel, ExoRoleEnvelope, ExoWireProfile, INKLING_UNPADDED_VOCAB_SIZE, TOK_IMAGE_PLACEHOLDER,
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

/// All `41` verified free `<|unused_...|>` special-token IDs strictly `< 200_058`, explicitly
/// excluding `200_054` (`TOK_IMAGE_PLACEHOLDER`) and the `3` real audio control tokens `200_020`
/// (`<|content_audio_input|>`), `200_023` (`<|audio|>`) and `200_043` (`<|audio_end|>`).
pub const UNUSED_IN_BOUNDS_TOKEN_IDS: [u32; 41] = [
    199_998, 200_007, 200_009, 200_011, 200_012, 200_013, 200_014, 200_015, 200_016, 200_017,
    200_018, 200_019, 200_021, 200_025, 200_026, 200_027, 200_029, 200_030, 200_031, 200_032,
    200_033, 200_034, 200_035, 200_036, 200_037, 200_038, 200_039, 200_040, 200_041, 200_042,
    200_044, 200_045, 200_046, 200_047, 200_048, 200_050, 200_051, 200_052, 200_053, 200_055,
    200_056,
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

mod embeddings;
use embeddings::{
    build_common_embed_donor_basis, compile_channel_embed_row_with_qr_bank, logsumexp_f64,
    normalize_final_states, to_sphere_polished_f32, two_pass_gs_against_orthonormal,
};
pub use embeddings::{
    compile_channel_embed_row, probe_h_final_channel_separability, project_embed_to_modula_sphere,
    project_unembed_to_unit_sphere, ChannelSeparabilityReport, IsaDepthBucket,
    MultiDepthVocabMetadata,
};

mod unembed;
use unembed::{
    bisect_shared_carrier_theta0, build_non_cloned_unembed_faer, invert_softcap_ceiling,
    max_base_logits_against_kept, project_orth_unit_against_axis, softcap_logit,
    solve_calibrated_unembed_row, BG_SOFTCAP_CEILING_TOL_LOGITS,
    CARRIER_MASS_CONSERVATION_TOL_NATS,
};
pub use unembed::{compile_role_envelope_vocab_patches, VocabIsaCompileOptions};

mod calibration;
use calibration::calibrate_unembed_rows;

mod multidepth;
pub use multidepth::{
    compile_exo_isa_vocab_patches_multidepth,
    compile_exo_isa_vocab_patches_multidepth_for_profile,
};
pub(crate) use multidepth::channel_embed_patches;

mod cross_validation;
pub use cross_validation::{evaluate_exo_isa_unembed_lgo_cv, VocabIsaLgoCvReport};
