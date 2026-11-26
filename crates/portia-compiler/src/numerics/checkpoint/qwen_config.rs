//! Qwen3 (`DirectWeight`, `Plain` GQA) & Qwen3.5 (`OnePlusOffset`, `InterleavedOutputGate` + `DeltaNet`)
//! `config.json` Parser, Extraction Options, & Downstream Anti-Echo Slice Selector (`numerics::qwen_config`).

use crate::discovery::DownstreamSwigluBlock;
use crate::error::V2CompilerError;
use crate::numerics::dot_f64;
use portia_core::{LayerAttentionKind, QueryLayout, RmsNormWeightConvention};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Natural BPE vocabulary length of Qwen3.5 (`248,077` out of `248,320` padded `vocab_size`).
pub const QWEN35_NATURAL_TOKENIZER_LEN: usize = 248_077;

/// Canonical padded vocabulary size of published `Qwen3` (`0.6B..32B`) checkpoints (`151,936`).
pub const QWEN3_VOCAB_SIZE: usize = 151_936;

/// Natural BPE + ChatML/tool/FIM tokenizer length of `Qwen3` (`151,669` out of `151,936` padded `vocab_size`).
pub const QWEN3_NATURAL_TOKENIZER_LEN: usize = 151_669;

/// Parsed architectural metadata from a `Qwen3` or `Qwen3.5` `config.json` (nested `text_config` or flat).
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
    #[serde(default)]
    pub rmsnorm_convention: RmsNormWeightConvention,
    #[serde(default)]
    pub query_layout: QueryLayout,
    #[serde(default)]
    pub layer_schedule: Vec<LayerAttentionKind>,
}

/// Family-neutral alias for [`Qwen35CheckpointConfig`] covering both `Qwen3` and `Qwen3.5`.
pub type QwenCheckpointConfig = Qwen35CheckpointConfig;

const fn default_qwen35_rms_norm_eps() -> f64 {
    1e-6
}

#[must_use]
pub fn is_qwen3_dense_model_type(raw: &str) -> bool {
    raw.trim().eq_ignore_ascii_case("qwen3")
}

#[must_use]
pub fn is_qwen35_hybrid_model_type(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text"
    )
}

impl Qwen35CheckpointConfig {
    /// Parse `checkpoint_dir/config.json`, supporting `Qwen3ForCausalLM` (`model_type == "qwen3"`),
    /// `Qwen3_5ForConditionalGeneration` (`text_config`), and flat causal-LM `config.json` layouts.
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

        let raw_model_type = root.get("model_type").or_else(|| sec.get("model_type"));
        let Some(mt_str) = raw_model_type
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(V2CompilerError::InvalidConfig {
                context: "Qwen35CheckpointConfig::model_type",
                reason: format!(
                    "missing required string `model_type` in {}",
                    cfg_path.display()
                ),
            });
        };
        let is_qwen3 = is_qwen3_dense_model_type(mt_str);
        if !is_qwen3 && !is_qwen35_hybrid_model_type(mt_str) {
            return Err(V2CompilerError::InvalidConfig {
                context: "Qwen35CheckpointConfig::model_type",
                reason: format!(
                    "unsupported `model_type` {mt_str:?} in {} (expected `qwen3` or `qwen3_5*`)",
                    cfg_path.display()
                ),
            });
        }
        if let Some(archs) = root
            .get("architectures")
            .or_else(|| sec.get("architectures"))
            .and_then(Value::as_array)
        {
            for arch in archs.iter().filter_map(Value::as_str) {
                let lower_arch = arch.trim().to_ascii_lowercase();
                if lower_arch.starts_with("qwen3_") && is_qwen3 {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "Qwen35CheckpointConfig::architectures",
                        reason: format!(
                            "architecture {arch:?} conflicts with model_type={mt_str:?} in {}",
                            cfg_path.display()
                        ),
                    });
                }
                if lower_arch == "qwen3forcausallm" && !is_qwen3 {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "Qwen35CheckpointConfig::architectures",
                        reason: format!(
                            "architecture {arch:?} conflicts with model_type={mt_str:?} in {}",
                            cfg_path.display()
                        ),
                    });
                }
            }
        }
        let model_type = Some(mt_str.to_string());

        let d_model = req_usize("hidden_size")?;
        let base_intermediate_size = req_usize("intermediate_size")?;
        let num_hidden_layers = req_usize("num_hidden_layers")?;
        let opt_pos_usize = |key: &str| -> Result<Option<usize>, V2CompilerError> {
            match sec.get(key).or_else(|| root.get(key)) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v
                    .as_u64()
                    .map(|n| n as usize)
                    .filter(|&n| n > 0)
                    .map(Some)
                    .ok_or_else(|| V2CompilerError::InvalidConfig {
                        context: "Qwen35CheckpointConfig",
                        reason: format!(
                            "`{key}` must be a positive integer in {}",
                            cfg_path.display()
                        ),
                    }),
            }
        };
        let num_attention_heads = opt_pos_usize("num_attention_heads")?;
        let num_key_value_heads = opt_pos_usize("num_key_value_heads")?;

        let default_head_dim = if is_qwen3 { 128 } else { 256 };
        let head_dim = opt_pos_usize("head_dim")?.unwrap_or(default_head_dim);

        let rope_params = sec.get("rope_parameters").or_else(|| sec.get("rope_scaling"));
        let default_rope_theta = if is_qwen3 { 1_000_000.0 } else { 10_000_000.0 };
        let default_partial_rotary = if is_qwen3 { 1.0 } else { 0.25 };
        let rope_theta = match rope_params
            .and_then(|rp| rp.get("rope_theta"))
            .or_else(|| sec.get("rope_theta"))
            .or_else(|| root.get("rope_theta"))
        {
            None | Some(Value::Null) => default_rope_theta,
            Some(v) => v
                .as_f64()
                .filter(|&x| x.is_finite() && x > 0.0)
                .ok_or_else(|| V2CompilerError::InvalidConfig {
                    context: "Qwen35CheckpointConfig::rope_theta",
                    reason: format!(
                        "`rope_theta` must be a finite float > 0.0 in {}",
                        cfg_path.display()
                    ),
                })?,
        };
        let partial_rotary_factor = match rope_params
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .or_else(|| sec.get("partial_rotary_factor"))
            .or_else(|| root.get("partial_rotary_factor"))
        {
            None | Some(Value::Null) => default_partial_rotary,
            Some(v) => v
                .as_f64()
                .filter(|&x| x.is_finite() && x > 0.0 && x <= 1.0)
                .ok_or_else(|| V2CompilerError::InvalidConfig {
                    context: "Qwen35CheckpointConfig::partial_rotary_factor",
                    reason: format!(
                        "`partial_rotary_factor` must be in (0.0, 1.0] in {}",
                        cfg_path.display()
                    ),
                })?,
        };

        let layer_types: Vec<String> = match sec
            .get("layer_types")
            .or_else(|| root.get("layer_types"))
        {
            None | Some(Value::Null) => Vec::new(),
            Some(lt_val) => {
                let Some(arr) = lt_val.as_array() else {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "Qwen35CheckpointConfig::layer_types",
                        reason: format!(
                            "`layer_types` must be an array of strings in {}",
                            cfg_path.display()
                        ),
                    });
                };
                if arr.len() != num_hidden_layers {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "Qwen35CheckpointConfig::layer_types",
                        reason: format!(
                            "`layer_types` length ({}) != `num_hidden_layers` ({num_hidden_layers}) in {}",
                            arr.len(),
                            cfg_path.display()
                        ),
                    });
                }
                let mut out = Vec::with_capacity(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    let Some(s) = item.as_str() else {
                        return Err(V2CompilerError::InvalidConfig {
                            context: "Qwen35CheckpointConfig::layer_types",
                            reason: format!(
                                "`layer_types[{idx}]` must be a string in {}",
                                cfg_path.display()
                            ),
                        });
                    };
                    out.push(s.to_string());
                }
                out
            }
        };

        let rmsnorm_convention = if is_qwen3 {
            RmsNormWeightConvention::DirectWeight
        } else {
            RmsNormWeightConvention::OnePlusOffset
        };
        let query_layout = if is_qwen3 {
            QueryLayout::Plain
        } else {
            QueryLayout::InterleavedOutputGate
        };

        let layer_schedule = if !layer_types.is_empty() {
            let mut sched = Vec::with_capacity(num_hidden_layers);
            for (idx, raw_lt) in layer_types.iter().enumerate() {
                let Some(kind) = LayerAttentionKind::from_config_str(raw_lt) else {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "Qwen35CheckpointConfig::layer_types",
                        reason: format!(
                            "unrecognized layer_types[{idx}] = {raw_lt:?} in {}",
                            cfg_path.display()
                        ),
                    });
                };
                sched.push(kind);
            }
            sched
        } else if is_qwen3 {
            vec![LayerAttentionKind::FullGqa; num_hidden_layers]
        } else {
            Vec::new()
        };

        let rms_norm_eps = match sec
            .get("rms_norm_eps")
            .or_else(|| root.get("rms_norm_eps"))
        {
            None | Some(Value::Null) => 1e-6,
            Some(v) => v
                .as_f64()
                .filter(|&x| x.is_finite() && x > 0.0)
                .ok_or_else(|| V2CompilerError::InvalidConfig {
                    context: "Qwen35CheckpointConfig::rms_norm_eps",
                    reason: format!(
                        "`rms_norm_eps` must be a finite float > 0.0 in {}",
                        cfg_path.display()
                    ),
                })?,
        };
        let vocab_size = opt_pos_usize("vocab_size")?;
        let default_tie = !is_qwen3;
        Ok(Self {
            d_model,
            base_intermediate_size,
            num_hidden_layers,
            vocab_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rope_theta,
            partial_rotary_factor,
            rms_norm_eps,
            tie_word_embeddings: sec
                .get("tie_word_embeddings")
                .or_else(|| root.get("tie_word_embeddings"))
                .and_then(Value::as_bool)
                .unwrap_or(default_tie),
            layer_types,
            model_type,
            rmsnorm_convention,
            query_layout,
            layer_schedule,
        })
    }

    #[inline]
    #[must_use]
    pub fn is_qwen3_dense(&self) -> bool {
        self.model_type
            .as_deref()
            .is_some_and(is_qwen3_dense_model_type)
    }

    /// Expected `self_attn.q_proj.weight` row count when `num_attention_heads` is declared.
    #[inline]
    #[must_use]
    pub fn expected_q_proj_rows(&self) -> Option<usize> {
        self.num_attention_heads
            .and_then(|hq| self.query_layout.expected_q_proj_rows(hq, self.head_dim))
    }

    /// Natural tokenizer row count bound used when computing `mean_natural_token_norm`.
    #[inline]
    #[must_use]
    pub fn natural_tokenizer_len(&self, vocab_rows: usize) -> usize {
        if self.is_qwen3_dense() {
            vocab_rows.min(QWEN3_NATURAL_TOKENIZER_LEN)
        } else {
            vocab_rows.min(QWEN35_NATURAL_TOKENIZER_LEN)
        }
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
