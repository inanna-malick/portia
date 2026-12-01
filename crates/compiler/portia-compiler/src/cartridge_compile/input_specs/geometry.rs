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
use crate::numerics::{
    dot_f64, effective_rmsnorm_scale, normalize_unit_vec, raw_from_effective_rmsnorm_scale,
    StateMatrix,
};
use crate::solvers::deltanet::scrub::RetentionSchedule;
use crate::wire::layer::LayerMap;
use anyhow::{bail, ensure, Context, Result};
use portia_core::{LayerIndex, Mode, RmsNormWeightConvention, TokenId};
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

fn non_empty_2d(m: &[Vec<f64>]) -> bool {
    m.first().is_some_and(|r| !r.is_empty())
}

fn non_empty_opt_2d(m: Option<&Vec<Vec<f64>>>) -> bool {
    m.is_some_and(|rows| non_empty_2d(rows))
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

impl Default for CompilerWeightGeometrySpec {
    fn default() -> Self {
        Self {
            rmsnorm_convention: RmsNormWeightConvention::OnePlusOffset,
            vocab_top_k_eigvecs: Vec::new(),
            protected_sql_embeddings: Vec::new(),
            norm_weight: Vec::new(),
            target_post_attention_layernorm_weight: Vec::new(),
            mean_natural_token_norm: DEFAULT_MEAN_NATURAL_TOKEN_NORM,
            qk_layer_vectors: LayerMap::new(),
            deltanet_layer_weights: LayerMap::new(),
            named_token_unembeddings: BTreeMap::new(),
            downstream_mlp_anti_echo: None,
        }
    }
}

impl CompilerWeightGeometrySpec {
    /// Convert a pure-Rust [`ExtractedCompilerWeightGeometry`] (`numerics::qwen_checkpoint`) into
    /// a serializable [`CompilerWeightGeometrySpec`], indexing upstream pre-sublayer hooks at `l - 1`.
    #[must_use]
    pub fn from_extracted(ext: &ExtractedCompilerWeightGeometry) -> Self {
        let conv = ext.config.rmsnorm_convention;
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
                        q_norm_weight: Some(raw_from_effective_rmsnorm_scale(
                            conv,
                            &gqa.q_norm_scale,
                        )),
                        k_norm_weight: Some(raw_from_effective_rmsnorm_scale(
                            conv,
                            &gqa.k_norm_scale,
                        )),
                        ln_gamma: Some(raw_from_effective_rmsnorm_scale(
                            conv,
                            &gqa.input_norm_scale,
                        )),
                        rmsnorm_convention: Some(conv),
                        ..QkLayerVectorsSpec::default()
                    },
                );
            }
        }
        for (&l, attn) in &ext.qwen_attention_layers {
            if l >= 1 {
                let lk = LayerIndex::new(l - 1);
                qk_layer_vectors.entry(lk).or_insert_with(|| QkLayerVectorsSpec {
                    w_q: Some(state_matrix_to_rows(&attn.w_q_proj)),
                    w_k: Some(state_matrix_to_rows(&attn.w_k_proj)),
                    w_v: Some(state_matrix_to_rows(&attn.w_v_proj)),
                    num_q_heads: Some(attn.num_q_heads),
                    num_kv_heads: Some(attn.num_kv_heads),
                    head_dim: Some(attn.head_dim),
                    rotary_dim: Some(attn.rotary_dim),
                    q_norm_weight: attn
                        .q_norm_scale
                        .as_ref()
                        .map(|s| raw_from_effective_rmsnorm_scale(attn.rmsnorm_convention, s)),
                    k_norm_weight: attn
                        .k_norm_scale
                        .as_ref()
                        .map(|s| raw_from_effective_rmsnorm_scale(attn.rmsnorm_convention, s)),
                    ln_gamma: Some(raw_from_effective_rmsnorm_scale(
                        attn.rmsnorm_convention,
                        &attn.input_norm_scale,
                    )),
                    rmsnorm_convention: Some(attn.rmsnorm_convention),
                    ..QkLayerVectorsSpec::default()
                });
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
                        input_layernorm_weight: raw_from_effective_rmsnorm_scale(
                            conv,
                            &dn.input_norm_scale,
                        ),
                        v_mmu: None,
                        a_log,
                        dt_bias,
                        w_z_head_means: dn.w_z_head_means.as_ref().map(state_matrix_to_rows),
                    },
                );
            }
        }

        Self {
            rmsnorm_convention: conv,
            vocab_top_k_eigvecs: ext.vocab_top_k_eigvecs.clone(),
            protected_sql_embeddings: ext.protected_sql_embeddings.clone(),
            norm_weight: ext.norm_weight.clone(),
            target_post_attention_layernorm_weight: ext
                .target_post_attention_layernorm_weight
                .clone(),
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

    /// Whether any 2D weight/subspace matrix transferable to `geometry.*` sidecar tensors is
    /// currently populated inline on `self`.
    #[must_use]
    pub fn has_inline_safetensors_matrices(&self) -> bool {
        if non_empty_2d(&self.vocab_top_k_eigvecs) || non_empty_2d(&self.protected_sql_embeddings) {
            return true;
        }
        if let Some(ref ae) = self.downstream_mlp_anti_echo {
            if non_empty_2d(&ae.w_gate) || non_empty_2d(&ae.w_up) || non_empty_2d(&ae.w_down) {
                return true;
            }
        }
        for qk in self.qk_layer_vectors.values() {
            if non_empty_opt_2d(qk.w_q.as_ref())
                || non_empty_opt_2d(qk.w_k.as_ref())
                || non_empty_opt_2d(qk.w_v.as_ref())
            {
                return true;
            }
        }
        for dn in self.deltanet_layer_weights.values() {
            if non_empty_2d(&dn.in_proj_a)
                || non_empty_2d(&dn.in_proj_b)
                || non_empty_opt_2d(dn.w_z_head_means.as_ref())
            {
                return true;
            }
        }
        false
    }

    /// Move all non-empty 2D float matrices out of `self` in $O(1)$ (`mem::take`) under canonical
    /// `geometry.*` `.safetensors` sidecar keys, leaving scalar/1D metadata in place so JSON
    /// bundles shrink from `~240 MB` to `< 350 KB` while remaining 100% lossless after hydration.
    #[must_use]
    pub fn take_safetensors_matrices(&mut self) -> BTreeMap<String, Vec<Vec<f64>>> {
        fn push_nonempty(
            out: &mut BTreeMap<String, Vec<Vec<f64>>>,
            key: String,
            mat: &mut Vec<Vec<f64>>,
        ) {
            if non_empty_2d(mat) {
                out.insert(key, std::mem::take(mat));
            }
        }
        fn push_opt(
            out: &mut BTreeMap<String, Vec<Vec<f64>>>,
            key: String,
            slot: &mut Option<Vec<Vec<f64>>>,
        ) {
            if non_empty_opt_2d(slot.as_ref()) {
                if let Some(m) = slot.take() {
                    out.insert(key, m);
                }
            }
        }

        let mut out = BTreeMap::new();
        push_nonempty(
            &mut out,
            "geometry.vocab_top_k_eigvecs".to_string(),
            &mut self.vocab_top_k_eigvecs,
        );
        push_nonempty(
            &mut out,
            "geometry.protected_sql_embeddings".to_string(),
            &mut self.protected_sql_embeddings,
        );
        if let Some(ref mut ae) = self.downstream_mlp_anti_echo {
            push_nonempty(
                &mut out,
                "geometry.downstream_mlp_anti_echo.w_gate".to_string(),
                &mut ae.w_gate,
            );
            push_nonempty(
                &mut out,
                "geometry.downstream_mlp_anti_echo.w_up".to_string(),
                &mut ae.w_up,
            );
            push_nonempty(
                &mut out,
                "geometry.downstream_mlp_anti_echo.w_down".to_string(),
                &mut ae.w_down,
            );
        }
        for (&lk, qk) in &mut self.qk_layer_vectors {
            let l = lk.get();
            push_opt(&mut out, format!("geometry.qk_layer_vectors.{l}.w_q"), &mut qk.w_q);
            push_opt(&mut out, format!("geometry.qk_layer_vectors.{l}.w_k"), &mut qk.w_k);
            push_opt(&mut out, format!("geometry.qk_layer_vectors.{l}.w_v"), &mut qk.w_v);
        }
        for (&lk, dn) in &mut self.deltanet_layer_weights {
            let l = lk.get();
            push_nonempty(
                &mut out,
                format!("geometry.deltanet_layer_weights.{l}.in_proj_a"),
                &mut dn.in_proj_a,
            );
            push_nonempty(
                &mut out,
                format!("geometry.deltanet_layer_weights.{l}.in_proj_b"),
                &mut dn.in_proj_b,
            );
            push_opt(
                &mut out,
                format!("geometry.deltanet_layer_weights.{l}.w_z_head_means"),
                &mut dn.w_z_head_means,
            );
        }
        out
    }

    /// Hydrate empty 2D matrix fields on `self` from `geometry.*` sidecar tensors, failing closed
    /// on mixed inline+sidecar 2D matrices, unrecognized keys, or non-canonical `<layer>` segments.
    pub fn restore_safetensors_matrices(
        &mut self,
        matrices: BTreeMap<String, Vec<Vec<f64>>>,
        source_desc: &str,
    ) -> Result<()> {
        use crate::wire::layer::parse_canonical_layer_key;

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
            } else if let Some(field) = name.strip_prefix("geometry.downstream_mlp_anti_echo.") {
                let ae = self.downstream_mlp_anti_echo.as_mut().ok_or_else(|| {
                    anyhow::anyhow!(
                        "sidecar {source_desc} carries `{name}` while `downstream_mlp_anti_echo` metadata is absent"
                    )
                })?;
                match field {
                    "w_gate" => {
                        if !ae.w_gate.is_empty() {
                            bail!("duplicate `{name}` in {source_desc}");
                        }
                        ae.w_gate = rows;
                    }
                    "w_up" => {
                        if !ae.w_up.is_empty() {
                            bail!("duplicate `{name}` in {source_desc}");
                        }
                        ae.w_up = rows;
                    }
                    "w_down" => {
                        if !ae.w_down.is_empty() {
                            bail!("duplicate `{name}` in {source_desc}");
                        }
                        ae.w_down = rows;
                    }
                    _ => {
                        bail!("unexpected downstream_mlp_anti_echo tensor `{name}` in {source_desc}")
                    }
                }
            } else if let Some(rest) = name.strip_prefix("geometry.qk_layer_vectors.") {
                let (raw_l, field) = rest.split_once('.').ok_or_else(|| {
                    anyhow::anyhow!("malformed qk geometry tensor key `{name}` in {source_desc}")
                })?;
                let lk = parse_canonical_layer_key(raw_l).map_err(|reason| {
                    anyhow::anyhow!("invalid layer key in `{name}` of {source_desc}: {reason}")
                })?;
                let qk = self.qk_layer_vectors.entry(lk).or_default();
                match field {
                    "w_q" => {
                        if qk.w_q.as_ref().is_some_and(|m| !m.is_empty()) {
                            bail!("duplicate `{name}` in {source_desc}");
                        }
                        qk.w_q = Some(rows);
                    }
                    "w_k" => {
                        if qk.w_k.as_ref().is_some_and(|m| !m.is_empty()) {
                            bail!("duplicate `{name}` in {source_desc}");
                        }
                        qk.w_k = Some(rows);
                    }
                    "w_v" => {
                        if qk.w_v.as_ref().is_some_and(|m| !m.is_empty()) {
                            bail!("duplicate `{name}` in {source_desc}");
                        }
                        qk.w_v = Some(rows);
                    }
                    _ => bail!("unexpected qk_layer_vectors tensor `{name}` in {source_desc}"),
                }
            } else if let Some(rest) = name.strip_prefix("geometry.deltanet_layer_weights.") {
                let (raw_l, field) = rest.split_once('.').ok_or_else(|| {
                    anyhow::anyhow!(
                        "malformed deltanet geometry tensor key `{name}` in {source_desc}"
                    )
                })?;
                let lk = parse_canonical_layer_key(raw_l).map_err(|reason| {
                    anyhow::anyhow!("invalid layer key in `{name}` of {source_desc}: {reason}")
                })?;
                let dn = self.deltanet_layer_weights.entry(lk).or_default();
                match field {
                    "in_proj_a" => {
                        if !dn.in_proj_a.is_empty() {
                            bail!("duplicate `{name}` in {source_desc}");
                        }
                        dn.in_proj_a = rows;
                    }
                    "in_proj_b" => {
                        if !dn.in_proj_b.is_empty() {
                            bail!("duplicate `{name}` in {source_desc}");
                        }
                        dn.in_proj_b = rows;
                    }
                    "w_z_head_means" => {
                        if dn.w_z_head_means.as_ref().is_some_and(|m| !m.is_empty()) {
                            bail!("duplicate `{name}` in {source_desc}");
                        }
                        dn.w_z_head_means = Some(rows);
                    }
                    _ => bail!("unexpected deltanet_layer_weights tensor `{name}` in {source_desc}"),
                }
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
            let candidates = [
                format!("{mode:?}"),
                mode.as_str().to_string(),
                format!(" {}", mode.as_str()),
            ];
            for key in candidates {
                if let Some(vec) = self.named_token_unembeddings.get(&key) {
                    ensure!(vec.len() == d, "{mode:?} unembedding dimension mismatch");
                    ordered_modes.push((mode, vec.clone()));
                    break;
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
