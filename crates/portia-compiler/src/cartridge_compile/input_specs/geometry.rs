//! Checkpoint weight-geometry payload and readout-target derivation (`cartridge_compile::input_specs`).

use super::anti_echo::DownstreamMlpAntiEchoSpec;
use super::qk_vectors::QkLayerVectorsSpec;
use super::weights::DeltaNetLayerWeightSpec;
use super::TokenReadoutContrastSpec;
use crate::numerics::checkpoint::qwen_geometry::{
    extract_compiler_weight_geometry_with_options, CheckpointGeometryOptions,
    ExtractedCompilerWeightGeometry,
};
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{apply_qwen35_rmsnorm_1p_weight, dot_f64, normalize_unit_vec, StateMatrix};
use crate::solvers::deltanet::scrub::RetentionSchedule;
use crate::wire::layer::LayerMap;
use anyhow::{bail, Result};
use portia_core::{LayerIndex, Mode, TokenId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Canonical serde default for `mean_natural_token_norm` shared across RPC and compiler DTOs.
pub const DEFAULT_MEAN_NATURAL_TOKEN_NORM: f64 = 1.0;

pub const fn default_mean_natural_token_norm() -> f64 {
    DEFAULT_MEAN_NATURAL_TOKEN_NORM
}

fn state_matrix_to_rows(m: &StateMatrix) -> Vec<Vec<f64>> {
    (0..m.nrows()).map(|r| m.row(r).to_vec()).collect()
}

/// Complete weight-space geometry payload extracted from a loaded Qwen3.5 checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompilerWeightGeometrySpec {
    #[serde(default)]
    pub vocab_top_k_eigvecs: Vec<Vec<f64>>,
    #[serde(default)]
    pub protected_sql_embeddings: Vec<Vec<f64>>,
    #[serde(alias = "final_norm_weight", alias = "model_norm_weight")]
    pub norm_weight: Vec<f64>,
    #[serde(default = "default_mean_natural_token_norm")]
    pub mean_natural_token_norm: f64,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::wire::layer::keyed_by_layer"
    )]
    pub qk_layer_vectors: LayerMap<QkLayerVectorsSpec>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::wire::layer::keyed_by_layer"
    )]
    pub deltanet_layer_weights: LayerMap<DeltaNetLayerWeightSpec>,
    #[serde(default)]
    pub named_token_unembeddings: BTreeMap<String, Vec<f64>>,
    #[serde(default)]
    pub downstream_mlp_anti_echo: Option<DownstreamMlpAntiEchoSpec>,
}

impl CompilerWeightGeometrySpec {
    /// Convert a pure-Rust [`ExtractedCompilerWeightGeometry`] (`numerics::qwen_checkpoint`) into
    /// a serializable [`CompilerWeightGeometrySpec`], indexing upstream pre-sublayer hooks at `l - 1`.
    #[must_use]
    pub fn from_extracted(ext: &ExtractedCompilerWeightGeometry) -> Self {
        let mut qk_layer_vectors = LayerMap::new();
        for (&l, gqa) in &ext.gqa_layers {
            if l >= 1 {
                qk_layer_vectors.insert(
                    LayerIndex::new(l - 1),
                    QkLayerVectorsSpec {
                        w_q: Some(state_matrix_to_rows(&gqa.w_q_proj)),
                        w_k: Some(state_matrix_to_rows(&gqa.w_k_proj)),
                        w_v: Some(state_matrix_to_rows(&gqa.w_v_proj)),
                        num_q_heads: Some(gqa.num_q_heads),
                        num_kv_heads: Some(gqa.num_kv_heads),
                        head_dim: Some(gqa.head_dim),
                        rotary_dim: Some(gqa.rotary_dim),
                        q_norm_weight: Some(gqa.q_norm_scale.iter().map(|&s| s - 1.0).collect()),
                        k_norm_weight: Some(gqa.k_norm_scale.iter().map(|&s| s - 1.0).collect()),
                        ln_gamma: Some(gqa.input_norm_scale.iter().map(|&s| s - 1.0).collect()),
                        ..QkLayerVectorsSpec::default()
                    },
                );
            }
        }

        let mut deltanet_layer_weights = LayerMap::new();
        for (&l, dn) in &ext.deltanet_layers {
            if l >= 1 {
                let (a_log, dt_bias) = match &dn.retention {
                    RetentionSchedule::Uniform => (None, None),
                    RetentionSchedule::PerHead(p) => {
                        (Some(p.a_log().to_vec()), Some(p.dt_bias().to_vec()))
                    }
                };
                deltanet_layer_weights.insert(
                    LayerIndex::new(l - 1),
                    DeltaNetLayerWeightSpec {
                        in_proj_a: state_matrix_to_rows(&dn.w_a_proj),
                        in_proj_b: state_matrix_to_rows(&dn.w_b_proj),
                        input_layernorm_weight: dn
                            .input_norm_scale
                            .iter()
                            .map(|&s| s - 1.0)
                            .collect(),
                        v_mmu: None,
                        a_log,
                        dt_bias,
                        w_z_head_means: dn.w_z_head_means.as_ref().map(state_matrix_to_rows),
                    },
                );
            }
        }

        Self {
            vocab_top_k_eigvecs: ext.vocab_top_k_eigvecs.clone(),
            protected_sql_embeddings: ext.protected_sql_embeddings.clone(),
            norm_weight: ext.norm_weight.clone(),
            mean_natural_token_norm: ext.mean_natural_token_norm,
            qk_layer_vectors,
            deltanet_layer_weights,
            named_token_unembeddings: ext.named_token_unembeddings.clone(),
            downstream_mlp_anti_echo: ext
                .downstream_anti_echo_slice
                .as_ref()
                .map(DownstreamMlpAntiEchoSpec::from),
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

    fn compile_contrast_from_rows(
        &self,
        rows: &[Vec<f64>],
        promote_indices: &[usize],
        suppress_indices: &[usize],
        suppress_weight: f64,
    ) -> Result<Vec<f64>> {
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
        let eff_row =
            |idx: usize| -> Vec<f64> { apply_qwen35_rmsnorm_1p_weight(&rows[idx], &self.norm_weight) };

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

        let mut sup_dedup = Vec::new();
        let mut u_sup_mean = vec![0.0; d];
        for &idx in suppress_indices {
            if !promo_dedup.contains(&idx) && !sup_dedup.contains(&idx) {
                let u = eff_row(idx);
                for c in 0..d {
                    u_sup_mean[c] += u[c];
                }
                sup_dedup.push(idx);
            }
        }

        let v_dir = if sup_dedup.is_empty() {
            u_promo_mean
        } else {
            let inv_s = 1.0 / (sup_dedup.len() as f64);
            for val in &mut u_sup_mean {
                *val *= inv_s;
            }
            (0..d)
                .map(|c| u_promo_mean[c] - suppress_weight * u_sup_mean[c])
                .collect()
        };

        normalize_unit_vec(&v_dir)
            .ok_or_else(|| anyhow::anyhow!("degenerate readout contrast vector"))
    }

    /// Derive a unit-normalized readout vector for an explicit [`TokenReadoutContrastSpec`].
    pub fn derive_safe_token_readout_vector(
        &self,
        contrast: &TokenReadoutContrastSpec,
    ) -> Result<Vec<f64>> {
        if contrast.promote_token_ids.is_empty() {
            bail!("token contrast needs a promoted token");
        }
        let d = self.norm_weight.len();
        let token_ids: Vec<TokenId> = contrast
            .promote_token_ids
            .iter()
            .chain(&contrast.suppress_token_ids)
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
        self.compile_contrast_from_rows(
            &rows,
            &remap(&contrast.promote_token_ids),
            &remap(&contrast.suppress_token_ids),
            contrast.suppress_weight,
        )
    }

    /// Derive unit-normalized natural BPE mode readout directions orthogonal to `protected_sql_embeddings`.
    pub fn derive_mode_readout_targets(&self) -> Result<BTreeMap<Mode, Vec<f64>>> {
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
            let tid_key = mode.qwen35_first_token_id().to_string();
            let candidates = [
                format!("{mode:?}"),
                tid_key,
                mode.as_str().to_string(),
                format!(" {}", mode.as_str()),
            ];
            for key in candidates {
                if let Some(vec) = self.named_token_unembeddings.get(&key) {
                    if vec.len() == d {
                        ordered_modes.push((mode, vec.clone()));
                        break;
                    }
                }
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
            let mut unit_v = self.compile_contrast_from_rows(&rows, &[idx], &others, 1.0)?;
            if let Some(ref q_sql) = sql_basis {
                let proj = q_sql.project_out(&unit_v);
                unit_v = normalize_unit_vec(&proj).ok_or_else(|| {
                    anyhow::anyhow!("degenerate mode readout target for {mode:?}")
                })?;
                debug_assert!(self
                    .protected_sql_embeddings
                    .iter()
                    .all(|r| dot_f64(&unit_v, r).abs() < 1e-8));
            }
            out.insert(mode, unit_v);
        }
        Ok(out)
    }
}
