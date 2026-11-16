//! Qwen3.5 `config.json` Parser, Extraction Options, & Downstream Anti-Echo Slice Selector
//! (`numerics::qwen_config`).

use crate::discovery::DownstreamSwigluBlock;
use crate::error::V2CompilerError;
use crate::numerics::dot_f64;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Natural BPE vocabulary length of Qwen3.5 (`248,077` out of `248,320` padded `vocab_size`).
pub const QWEN35_NATURAL_TOKENIZER_LEN: usize = 248_077;

/// Parsed architectural metadata from a Qwen3.5 `config.json` (nested `text_config` or flat).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen35CheckpointConfig {
    pub d_model: usize,
    pub base_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: Option<usize>,
    pub num_attention_heads: Option<usize>,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: usize,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    #[serde(default = "default_qwen35_rms_norm_eps")]
    pub rms_norm_eps: f64,
    pub tie_word_embeddings: bool,
    pub layer_types: Vec<String>,
    pub model_type: Option<String>,
}

const fn default_qwen35_rms_norm_eps() -> f64 {
    1e-6
}

impl Qwen35CheckpointConfig {
    /// Parse `checkpoint_dir/config.json`, supporting both `Qwen3_5ForConditionalGeneration`
    /// (`text_config` object) and flat causal-LM `config.json` layouts.
    pub fn from_checkpoint_dir(checkpoint_dir: &Path) -> Result<Self, V2CompilerError> {
        let cfg_path = checkpoint_dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_path).map_err(|e| {
            V2CompilerError::InvalidConfig {
                context: "Qwen35CheckpointConfig::read_config",
                reason: format!("failed to read {}: {e}", cfg_path.display()),
            }
        })?;
        let root: Value =
            serde_json::from_str(&raw).map_err(|e| V2CompilerError::InvalidConfig {
                context: "Qwen35CheckpointConfig::parse_config",
                reason: format!("invalid JSON in {}: {e}", cfg_path.display()),
            })?;
        let sec = match root.get("text_config") {
            Some(tc) if tc.is_object() => tc,
            _ => &root,
        };
        let req_usize = |key: &str| -> Result<usize, V2CompilerError> {
            sec.get(key)
                .or_else(|| root.get(key))
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .filter(|&v| v > 0)
                .ok_or_else(|| V2CompilerError::InvalidConfig {
                    context: "Qwen35CheckpointConfig",
                    reason: format!("missing positive integer `{key}` in {}", cfg_path.display()),
                })
        };
        let rope_params = sec.get("rope_parameters");
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta"))
            .or_else(|| sec.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(10_000_000.0);
        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .or_else(|| sec.get("partial_rotary_factor"))
            .and_then(Value::as_f64)
            .unwrap_or(0.25);
        let layer_types = sec
            .get("layer_types")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();

        Ok(Self {
            d_model: req_usize("hidden_size")?,
            base_intermediate_size: req_usize("intermediate_size")?,
            num_hidden_layers: req_usize("num_hidden_layers")?,
            vocab_size: sec
                .get("vocab_size")
                .or_else(|| root.get("vocab_size"))
                .and_then(Value::as_u64)
                .map(|v| v as usize),
            num_attention_heads: sec
                .get("num_attention_heads")
                .and_then(Value::as_u64)
                .map(|v| v as usize),
            num_key_value_heads: sec
                .get("num_key_value_heads")
                .and_then(Value::as_u64)
                .map(|v| v as usize),
            head_dim: sec
                .get("head_dim")
                .and_then(Value::as_u64)
                .map_or(256, |v| v as usize),
            rope_theta,
            partial_rotary_factor,
            rms_norm_eps: sec
                .get("rms_norm_eps")
                .or_else(|| root.get("rms_norm_eps"))
                .and_then(Value::as_f64)
                .filter(|&v| v.is_finite() && v > 0.0)
                .unwrap_or(1e-6),
            tie_word_embeddings: sec
                .get("tie_word_embeddings")
                .or_else(|| root.get("tie_word_embeddings"))
                .and_then(Value::as_bool)
                .unwrap_or(true),
            layer_types,
            model_type: root
                .get("model_type")
                .or_else(|| sec.get("model_type"))
                .and_then(Value::as_str)
                .map(str::to_string),
        })
    }

    /// Resolve the router MLP layer (`target_layer` when given, else `num_hidden_layers - 2`).
    pub fn resolve_router_layer(&self, target_layer: Option<usize>) -> Result<usize, V2CompilerError> {
        let resolved = target_layer.unwrap_or_else(|| self.num_hidden_layers.saturating_sub(2));
        if resolved >= self.num_hidden_layers {
            return Err(V2CompilerError::InvalidConfig {
                context: "resolve_router_layer",
                reason: format!(
                    "target_layer {resolved} out of range for model with {} layers",
                    self.num_hidden_layers
                ),
            });
        }
        Ok(resolved)
    }
}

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
            wu_top_k: 64,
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
    let post_attn_norm_weight = block.post_attn_norm_scale.iter().map(|&s| s - 1.0).collect();
    Some(ExtractedAntiEchoSlice {
        selected_neuron_indices: sel,
        w_gate,
        w_up,
        w_down,
        post_attn_norm_weight,
        top_k_anti_echo_neurons: 16,
    })
}
