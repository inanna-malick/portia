//! Checkpoint weight-geometry payload and readout-target derivation (`cartridge_compile::input_specs`).

use super::TokenReadoutContrastSpec;
use crate::numerics::checkpoint::io::{
    inspect_exact_safetensor_matrix_2d_shape, load_exact_safetensor_f64,
    load_w_u_top_singular_subspace_with_layout, resolve_checkpoint_layout,
};
use crate::numerics::checkpoint::qwen_geometry::{
    extract_compiler_weight_geometry_with_options, named_readout_rows, CheckpointGeometryOptions,
    ExtractedCompilerWeightGeometry, Qwen35CheckpointConfig,
};
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, effective_rmsnorm_scale, normalize_unit_vec, StateMatrix};
use anyhow::{bail, ensure, Context, Result};
use portia_core::{Mode, RmsNormWeightConvention, TokenId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Canonical serde default for `mean_natural_token_norm` shared across RPC and compiler DTOs.
pub const DEFAULT_MEAN_NATURAL_TOKEN_NORM: f64 = 1.0;

pub const fn default_mean_natural_token_norm() -> f64 {
    DEFAULT_MEAN_NATURAL_TOKEN_NORM
}

fn non_empty_2d(m: &[Vec<f64>]) -> bool {
    m.first().is_some_and(|r| !r.is_empty())
}

/// Complete weight-space geometry payload extracted from a loaded `Qwen3` or `Qwen3.5` checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompilerWeightGeometrySpec {
    #[serde(default)]
    pub rmsnorm_convention: RmsNormWeightConvention,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vocab_top_k_eigvecs: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub protected_sql_embeddings: Vec<Vec<f64>>,
    #[serde(alias = "final_norm_weight", alias = "model_norm_weight")]
    pub norm_weight: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_post_attention_layernorm_weight: Vec<f64>,
    #[serde(default = "default_mean_natural_token_norm")]
    pub mean_natural_token_norm: f64,
    #[serde(default)]
    pub named_token_unembeddings: BTreeMap<String, Vec<f64>>,
}

impl Default for CompilerWeightGeometrySpec {
    fn default() -> Self {
        Self {
            rmsnorm_convention: RmsNormWeightConvention::OnePlusOffset,
            vocab_top_k_eigvecs: Vec::new(),
            protected_sql_embeddings: Vec::new(),
            norm_weight: Vec::new(),
            target_post_attention_layernorm_weight: Vec::new(),
            mean_natural_token_norm: DEFAULT_MEAN_NATURAL_TOKEN_NORM,
            named_token_unembeddings: BTreeMap::new(),
        }
    }
}

impl CompilerWeightGeometrySpec {
    /// Convert a pure-Rust [`ExtractedCompilerWeightGeometry`] into a serializable [`CompilerWeightGeometrySpec`].
    #[must_use]
    pub fn from_extracted(ext: &ExtractedCompilerWeightGeometry) -> Self {
        Self {
            rmsnorm_convention: ext.config.rmsnorm_convention,
            vocab_top_k_eigvecs: ext.vocab_top_k_eigvecs.clone(),
            protected_sql_embeddings: ext.protected_sql_embeddings.clone(),
            norm_weight: ext.norm_weight.clone(),
            target_post_attention_layernorm_weight: ext
                .target_post_attention_layernorm_weight
                .clone(),
            mean_natural_token_norm: ext.mean_natural_token_norm,
            named_token_unembeddings: ext.named_token_unembeddings.clone(),
        }
    }

    /// Extract [`CompilerWeightGeometrySpec`] directly from a `.safetensors` checkpoint directory.
    pub fn extract_from_checkpoint(
        checkpoint_dir: &Path,
        opts: &CheckpointGeometryOptions<'_>,
    ) -> Result<Self> {
        let ext = extract_compiler_weight_geometry_with_options(checkpoint_dir, opts)?;
        Ok(Self::from_extracted(&ext))
    }

    /// Rebind [`CompilerWeightGeometrySpec`] against an already-authenticated checkpoint substrate,
    /// reusing layer-independent norm/subspace witnesses when present while refreshing target-layer
    /// layernorm weights and requested token readout rows without reparsing `tokenizer.json`.
    pub fn rebind_from_checkpoint(
        checkpoint_dir: &Path,
        target_layer: usize,
        mode_starters: &BTreeMap<Mode, u32>,
        named_token_ids: &[u32],
        prior: &Self,
        reusable_vocab_top_k_eigvecs: Option<Vec<Vec<f64>>>,
        reusable_protected_sql_embeddings: Option<Vec<Vec<f64>>>,
    ) -> Result<Self> {
        let config = Qwen35CheckpointConfig::from_checkpoint_dir(checkpoint_dir)?;
        let layout = resolve_checkpoint_layout(checkpoint_dir, &config)?;
        let d = config.d_model;
        let resolved_router_layer = config.resolve_router_layer(Some(target_layer))?;
        let (norm_shape, norm_weight) =
            load_exact_safetensor_f64(checkpoint_dir, &layout.final_norm_tensor_key)?;
        ensure!(
            norm_shape == [d]
                && prior.rmsnorm_convention == config.rmsnorm_convention
                && prior.norm_weight == norm_weight,
            "checkpoint final norm geometry disagrees with source capture geometry"
        );
        let target_post_attn_key = format!(
            "{}.{resolved_router_layer}.post_attention_layernorm.weight",
            layout.layer_prefix
        );
        let (post_shape, target_post_attention_layernorm_weight) =
            load_exact_safetensor_f64(checkpoint_dir, &target_post_attn_key)?;
        ensure!(
            post_shape == [d],
            "checkpoint {target_post_attn_key} shape {post_shape:?} != [{d}]"
        );
        let (vocab_rows, wu_cols) =
            inspect_exact_safetensor_matrix_2d_shape(checkpoint_dir, &layout.output_head_tensor_key)?;
        ensure!(wu_cols == d, "checkpoint output head width {wu_cols} != {d}");
        let vocab_top_k_eigvecs = match reusable_vocab_top_k_eigvecs {
            Some(rows) if non_empty_2d(&rows) => {
                ensure!(
                    rows.iter().all(|r| r.len() == d),
                    "reusable `geometry.vocab_top_k_eigvecs` row width != {d}"
                );
                rows
            }
            _ => {
                let wu_top_k = 96usize;
                let eff_wu_rank = if d > 16 {
                    wu_top_k.min(d - 16).min(vocab_rows)
                } else {
                    wu_top_k.min(d).min(vocab_rows)
                };
                let basis = load_w_u_top_singular_subspace_with_layout(
                    checkpoint_dir,
                    eff_wu_rank,
                    &layout,
                    config.rmsnorm_convention,
                )?;
                (0..basis.rank()).map(|k| basis.basis_col(k).to_vec()).collect()
            }
        };
        let protected_sql_embeddings = match reusable_protected_sql_embeddings {
            Some(rows) if non_empty_2d(&rows) => {
                ensure!(
                    rows.iter().all(|r| r.len() == d),
                    "reusable `geometry.protected_sql_embeddings` row width != {d}"
                );
                rows
            }
            _ => Vec::new(),
        };
        let named_token_unembeddings = named_readout_rows(
            checkpoint_dir,
            &layout,
            mode_starters,
            vocab_rows,
            named_token_ids,
        )?;
        Ok(Self {
            rmsnorm_convention: config.rmsnorm_convention,
            vocab_top_k_eigvecs,
            protected_sql_embeddings,
            norm_weight,
            target_post_attention_layernorm_weight,
            mean_natural_token_norm: prior.mean_natural_token_norm,
            named_token_unembeddings,
        })
    }

    /// Whether any 2D weight/subspace matrix transferable to `geometry.*` sidecar tensors is
    /// currently populated inline on `self`.
    #[must_use]
    pub fn has_inline_safetensors_matrices(&self) -> bool {
        non_empty_2d(&self.vocab_top_k_eigvecs) || non_empty_2d(&self.protected_sql_embeddings)
    }

    /// Move all non-empty 2D float matrices out of `self` in $O(1)$ (`mem::take`) under canonical
    /// `geometry.*` `.safetensors` sidecar keys.
    #[must_use]
    pub fn take_safetensors_matrices(&mut self) -> BTreeMap<String, Vec<Vec<f64>>> {
        let mut out = BTreeMap::new();
        if non_empty_2d(&self.vocab_top_k_eigvecs) {
            out.insert(
                "geometry.vocab_top_k_eigvecs".to_string(),
                std::mem::take(&mut self.vocab_top_k_eigvecs),
            );
        }
        if non_empty_2d(&self.protected_sql_embeddings) {
            out.insert(
                "geometry.protected_sql_embeddings".to_string(),
                std::mem::take(&mut self.protected_sql_embeddings),
            );
        }
        out
    }

    /// Hydrate empty 2D matrix fields on `self` from `geometry.*` sidecar tensors, failing closed
    /// on mixed inline+sidecar 2D matrices or unrecognized keys.
    pub fn restore_safetensors_matrices(
        &mut self,
        matrices: BTreeMap<String, Vec<Vec<f64>>>,
        source_desc: &str,
    ) -> Result<()> {
        if matrices.is_empty() {
            return Ok(());
        }
        if self.has_inline_safetensors_matrices() {
            bail!(
                "mixed inline 2D geometry matrices and `geometry.*` `.safetensors` sidecar tensors in {source_desc}"
            );
        }
        for (name, rows) in matrices {
            if name == "geometry.vocab_top_k_eigvecs" {
                if !self.vocab_top_k_eigvecs.is_empty() {
                    bail!("duplicate `vocab_top_k_eigvecs` in {source_desc}");
                }
                self.vocab_top_k_eigvecs = rows;
            } else if name == "geometry.protected_sql_embeddings" {
                if !self.protected_sql_embeddings.is_empty() {
                    bail!("duplicate `protected_sql_embeddings` in {source_desc}");
                }
                self.protected_sql_embeddings = rows;
            } else {
                bail!("unexpected geometry tensor key `{name}` in {source_desc}");
            }
        }
        Ok(())
    }

    fn compile_contrast_from_rows(
        &self,
        rows: &[Vec<f64>],
        promote_indices: &[usize],
        suppress_indices: &[usize],
        suppress_weight: f64,
        convention: RmsNormWeightConvention,
    ) -> Result<Option<Vec<f64>>> {
        if promote_indices.is_empty() {
            bail!("token contrast requires at least 1 promoted row");
        }
        if !suppress_weight.is_finite() || suppress_weight < 0.0 {
            bail!("suppress_weight ({suppress_weight}) must be finite and >= 0.0");
        }
        let d = self.norm_weight.len();
        if d == 0 {
            bail!("CompilerWeightGeometrySpec norm_weight is empty");
        }
        let eff_norm = effective_rmsnorm_scale(convention, &self.norm_weight);
        let eff_row = |idx: usize| -> Vec<f64> {
            rows[idx]
                .iter()
                .zip(&eff_norm)
                .map(|(&v, &s)| v * s)
                .collect()
        };

        let mut promo_dedup = Vec::new();
        let mut u_promo_mean = vec![0.0; d];
        for &idx in promote_indices {
            if !promo_dedup.contains(&idx) {
                let u = eff_row(idx);
                for c in 0..d {
                    u_promo_mean[c] += u[c];
                }
                promo_dedup.push(idx);
            }
        }
        let inv_p = 1.0 / (promo_dedup.len() as f64);
        for val in &mut u_promo_mean {
            *val *= inv_p;
        }

        let mut suppression_count = 0;
        let mut u_sup_mean = vec![0.0; d];
        for &idx in suppress_indices {
            if !promo_dedup.contains(&idx) {
                let u = eff_row(idx);
                for c in 0..d {
                    u_sup_mean[c] += u[c];
                }
                suppression_count += 1;
            }
        }

        let v_dir = if suppression_count == 0 {
            u_promo_mean
        } else {
            let inv_s = 1.0 / (suppression_count as f64);
            for val in &mut u_sup_mean {
                *val *= inv_s;
            }
            (0..d)
                .map(|c| u_promo_mean[c] - suppress_weight * u_sup_mean[c])
                .collect()
        };

        ensure!(crate::numerics::l2_norm(&v_dir).is_finite(), "non-finite readout contrast");
        Ok(normalize_unit_vec(&v_dir))
    }

    /// Derive a unit-normalized readout vector for an explicit [`TokenReadoutContrastSpec`].
    pub fn derive_safe_token_readout_vector(
        &self,
        contrast: &TokenReadoutContrastSpec,
    ) -> Result<Vec<f64>> {
        self.derive_safe_token_readout_vector_with_convention(contrast, self.rmsnorm_convention)
    }

    /// Derive a unit-normalized readout vector under an explicit [`RmsNormWeightConvention`].
    pub fn derive_safe_token_readout_vector_with_convention(
        &self,
        contrast: &TokenReadoutContrastSpec,
        convention: RmsNormWeightConvention,
    ) -> Result<Vec<f64>> {
        self.optional_token_readout(contrast, convention)?.context("degenerate readout contrast vector")
    }

    /// A finite contrast with no resolvable norm has no physical direction.
    pub fn try_token_readout(&self, contrast: &TokenReadoutContrastSpec) -> Result<Option<Vec<f64>>> {
        self.optional_token_readout(contrast, self.rmsnorm_convention)
    }

    fn optional_token_readout(
        &self,
        contrast: &TokenReadoutContrastSpec,
        convention: RmsNormWeightConvention,
    ) -> Result<Option<Vec<f64>>> {
        if contrast.promote_token_ids.is_empty() {
            bail!("token contrast needs a promoted token");
        }
        let d = self.norm_weight.len();
        let token_ids: Vec<TokenId> = contrast
            .promote_token_ids
            .iter()
            .chain(&contrast.suppress_token_ids)
            .chain(contrast.competitor_by_row.values())
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut rows = Vec::with_capacity(token_ids.len());
        for tid in &token_ids {
            let row = self
                .named_token_unembeddings
                .get(&tid.to_string())
                .ok_or_else(|| {
                    anyhow::anyhow!("token contrast missing unembedding for token {tid}")
                })?;
            if row.len() != d {
                bail!("token {tid} unembedding dimension mismatch");
            }
            rows.push(row.clone());
        }
        let remap = |ids: &[TokenId]| -> Vec<usize> {
            ids.iter()
                .map(|tid| token_ids.binary_search(tid).expect("collected token"))
                .collect()
        };
        let mut suppressed = Vec::new();
        for token in &contrast.suppress_token_ids {
            if !suppressed.contains(token) {
                suppressed.push(*token);
            }
        }
        suppressed.extend(contrast.competitor_by_row.values().copied());
        self.compile_contrast_from_rows(
            &rows,
            &remap(&contrast.promote_token_ids),
            &remap(&suppressed),
            contrast.suppress_weight,
            convention,
        )
    }

    /// Derive unit-normalized natural BPE mode readout directions orthogonal to `protected_sql_embeddings`.
    pub fn derive_mode_readout_targets(&self) -> Result<BTreeMap<Mode, Vec<f64>>> {
        self.derive_mode_readout_targets_with_convention(self.rmsnorm_convention)
    }

    /// Derive unit-normalized mode readout directions under an explicit [`RmsNormWeightConvention`].
    pub fn derive_mode_readout_targets_with_convention(
        &self,
        convention: RmsNormWeightConvention,
    ) -> Result<BTreeMap<Mode, Vec<f64>>> {
        self.optional_mode_readouts(convention)?.into_iter().map(|(mode, direction)| {
            Ok((mode, direction.with_context(|| format!("degenerate mode readout target for {mode:?}"))?))
        }).collect()
    }

    pub(crate) fn optional_mode_readouts(
        &self,
        convention: RmsNormWeightConvention,
    ) -> Result<BTreeMap<Mode, Option<Vec<f64>>>> {
        let d = self.norm_weight.len();
        if d == 0 {
            bail!("CompilerWeightGeometrySpec norm_weight is empty");
        }
        let sql_basis = if self.protected_sql_embeddings.is_empty() {
            None
        } else {
            let mat = StateMatrix::from_rows("sql_embeddings", &self.protected_sql_embeddings)?;
            if mat.hidden_dim() != d {
                bail!("protected_sql_embeddings hidden_dim != {d}");
            }
            Some(OrthonormalSubspace::from_row_space_svd(
                "sql_basis",
                &mat,
                1e-9,
                d.saturating_sub(1).max(1),
            )?)
        };

        let mut ordered_modes: Vec<(Mode, Vec<f64>)> = Vec::new();
        for mode in Mode::ALL {
            if let Some(vec) = self.named_token_unembeddings.get(mode.as_str()) {
                ensure!(vec.len() == d, "{mode:?} unembedding dimension mismatch");
                ordered_modes.push((mode, vec.clone()));
            }
        }
        if ordered_modes.is_empty() {
            return Ok(BTreeMap::new());
        }

        let rows: Vec<Vec<f64>> = ordered_modes.iter().map(|(_, v)| v.clone()).collect();
        let n_m = rows.len();
        let mut out = BTreeMap::new();
        for (idx, &(mode, _)) in ordered_modes.iter().enumerate() {
            let others: Vec<usize> = (0..n_m).filter(|&j| j != idx).collect();
            let mut unit_v = self.compile_contrast_from_rows(&rows, &[idx], &others, 1.0, convention)?;
            if let (Some(q_sql), Some(v)) = (&sql_basis, &unit_v) {
                let proj = q_sql.project_out(v);
                ensure!(crate::numerics::l2_norm(&proj).is_finite(), "non-finite projected mode direction");
                unit_v = normalize_unit_vec(&proj);
                debug_assert!(unit_v.as_ref().is_none_or(|u| self.protected_sql_embeddings.iter().all(|r| dot_f64(u, r).abs() < 1e-8)));
            }
            out.insert(mode, unit_v);
        }
        Ok(out)
    }
}
