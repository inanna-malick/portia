//! Qwen3 (`DirectWeight`, `Plain` GQA) & Qwen3.5 (`OnePlusOffset`, `InterleavedOutputGate` + `DeltaNet`)
//! `config.json` Parser, Extraction Options, & Downstream Anti-Echo Slice Selector (`numerics::qwen_config`).

use portia_core::RmsNormWeightConvention;
use crate::discovery::DownstreamSwigluBlock;
use crate::numerics::dot_f64;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub use portia_arch::qwen_config::*;

/// Explicit layer-extraction scope for GQA and DeltaNet checkpoint weights (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerExtractionScope {
    /// Skip per-layer GQA / DeltaNet weight extraction (default for router & payload readout geometry).
    #[default]
    None,
    /// Extract strictly the listed 0-based transformer layer indices.
    Explicit(Vec<usize>),
    /// Extract every GQA / DeltaNet layer in `1..num_hidden_layers` per the checkpoint schedule.
    AllScheduleLayers,
}

/// Optional tuning knobs for `extract_compiler_weight_geometry_with_options`.
#[derive(Debug, Clone)]
pub struct CheckpointGeometryOptions<'a> {
    pub target_layer: Option<usize>,
    pub named_token_ids: &'a [u32],
    pub protected_token_ids: &'a [u32],
    pub gqa_layers: LayerExtractionScope,
    pub deltanet_layers: LayerExtractionScope,
    pub wu_top_k: usize,
    pub anti_echo_neurons_per_token: usize,
}

impl<'a> CheckpointGeometryOptions<'a> {
    #[must_use]
    pub const fn new(target_layer: Option<usize>, named_token_ids: &'a [u32]) -> Self {
        Self {
            target_layer,
            named_token_ids,
            protected_token_ids: &[],
            gqa_layers: LayerExtractionScope::None,
            deltanet_layers: LayerExtractionScope::None,
            wu_top_k: 96,
            anti_echo_neurons_per_token: 24,
        }
    }

    /// Opt in to extracting every scheduled GQA and DeltaNet layer across `1..num_hidden_layers`.
    #[must_use]
    pub fn with_all_schedule_layers(mut self) -> Self {
        self.gqa_layers = LayerExtractionScope::AllScheduleLayers;
        self.deltanet_layers = LayerExtractionScope::AllScheduleLayers;
        self
    }

    /// Opt in to extracting explicit GQA and DeltaNet layer index lists.
    #[must_use]
    pub fn with_explicit_layers(
        mut self,
        gqa_layers: impl Into<Vec<usize>>,
        deltanet_layers: impl Into<Vec<usize>>,
    ) -> Self {
        self.gqa_layers = LayerExtractionScope::Explicit(gqa_layers.into());
        self.deltanet_layers = LayerExtractionScope::Explicit(deltanet_layers.into());
        self
    }

    /// Override the GQA layer extraction scope.
    #[must_use]
    pub fn with_gqa_layers(mut self, scope: LayerExtractionScope) -> Self {
        self.gqa_layers = scope;
        self
    }

    /// Override the DeltaNet layer extraction scope.
    #[must_use]
    pub fn with_deltanet_layers(mut self, scope: LayerExtractionScope) -> Self {
        self.deltanet_layers = scope;
        self
    }
}

/// Compact suppressor-neuron slice of `router_layer + 1` matching `DownstreamMlpAntiEchoSpec`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedAntiEchoSlice {
    pub selected_neuron_indices: Vec<usize>,
    pub w_gate: Vec<Vec<f64>>,
    pub w_up: Vec<Vec<f64>>,
    /// Shape `[d_model, selected_neurons]` matching HuggingFace `down_proj[:, sel]`.
    pub w_down: Vec<Vec<f64>>,
    /// Raw `post_attention_layernorm.weight` (`w`, before `1.0 + w`).
    pub post_attn_norm_weight: Vec<f64>,
    pub top_k_anti_echo_neurons: usize,
}

pub(crate) fn select_anti_echo_slice(
    block: &DownstreamSwigluBlock,
    req_tids: &[u32],
    named_unembed: &BTreeMap<String, Vec<f64>>,
    final_norm_scale: &[f64],
    per_token_cap: usize,
    norm_convention: RmsNormWeightConvention,
) -> Option<ExtractedAntiEchoSlice> {
    if req_tids.len() < 2 || block.intermediate_size == 0 || per_token_cap == 0 {
        return None;
    }
    let d = block.hidden_dim;
    let u_scaled: Vec<Vec<f64>> = req_tids
        .iter()
        .filter_map(|tid| named_unembed.get(&tid.to_string()))
        .map(|row| row.iter().zip(final_norm_scale).map(|(&u, &s)| u * s).collect())
        .collect();
    if u_scaled.len() < 2 {
        return None;
    }
    let n_t = u_scaled.len();
    let inv_others = 1.0 / ((n_t - 1) as f64);
    let mut sum_all = vec![0.0_f64; d];
    for row in &u_scaled {
        for (acc, &v) in sum_all.iter_mut().zip(row) {
            *acc += v;
        }
    }
    let mut selected = BTreeSet::new();
    let mut diff = vec![0.0_f64; d];
    for u_promo in &u_scaled {
        for j in 0..d {
            let u_others = (sum_all[j] - u_promo[j]) * inv_others;
            diff[j] = u_others - u_promo[j];
        }
        let mut pos_scores: Vec<(usize, f64)> = (0..block.intermediate_size)
            .map(|m| (m, dot_f64(block.w_down_cols.row(m), &diff)))
            .filter(|&(_, s)| s > 0.0)
            .collect();
        pos_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(m, _) in pos_scores.iter().take(per_token_cap) {
            selected.insert(m);
        }
    }
    if selected.is_empty() {
        return None;
    }
    let sel: Vec<usize> = selected.into_iter().collect();
    let w_gate = sel.iter().map(|&m| block.w_gate.row(m).to_vec()).collect();
    let w_up = sel.iter().map(|&m| block.w_up.row(m).to_vec()).collect();
    let w_down = (0..d)
        .map(|r| sel.iter().map(|&m| block.w_down_cols.row(m)[r]).collect())
        .collect();
    let post_attn_norm_weight = block
        .post_attn_norm_scale
        .iter()
        .map(|&s| norm_convention.raw_from_effective_gain(s))
        .collect();
    Some(ExtractedAntiEchoSlice {
        selected_neuron_indices: sel,
        w_gate,
        w_up,
        w_down,
        post_attn_norm_weight,
        top_k_anti_echo_neurons: 16,
    })
}
