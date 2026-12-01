//! Parsed Qwen checkpoint configuration.

use crate::error::V2CompilerError;
use portia_core::{LayerAttentionKind, QueryLayout, RmsNormWeightConvention};
use serde::{Deserialize, Serialize};
use serde_json::Value;
pub use safetensors_surgeon::{GroupedQueryHeadError, GroupedQueryHeads};
use std::path::Path;

/// Natural BPE vocabulary length of Qwen3.5 (`248,077` out of `248,320` padded `vocab_size`).
pub const QWEN35_NATURAL_TOKENIZER_LEN: usize = 248_077;

/// Canonical padded vocabulary size of published `Qwen3` (`0.6B..32B`) checkpoints (`151,936`).
pub const QWEN3_VOCAB_SIZE: usize = 151_936;

/// Natural BPE + ChatML/tool/FIM tokenizer length of `Qwen3` (`151,669` out of `151,936` padded `vocab_size`).
pub const QWEN3_NATURAL_TOKENIZER_LEN: usize = 151_669;

/// Published dense Qwen checkpoint dimensions (before cartridge widening).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QwenCheckpointGeometry {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub base_intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub tie_word_embeddings: bool,
}

impl QwenCheckpointGeometry {
    pub const QWEN3_B0_6: Self = Self {
        num_hidden_layers: 28,
        hidden_size: 1024,
        base_intermediate_size: 3072,
        num_attention_heads: 16,
        num_key_value_heads: 8,
        head_dim: 128,
        tie_word_embeddings: true,
    };
    pub const QWEN3_B1_7: Self = Self {
        num_hidden_layers: 28,
        hidden_size: 2048,
        base_intermediate_size: 6144,
        num_attention_heads: 16,
        num_key_value_heads: 8,
        head_dim: 128,
        tie_word_embeddings: true,
    };
    pub const QWEN3_B4: Self = Self {
        num_hidden_layers: 36,
        hidden_size: 2560,
        base_intermediate_size: 9728,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        tie_word_embeddings: true,
    };
    pub const QWEN3_B8: Self = Self {
        num_hidden_layers: 36,
        hidden_size: 4096,
        base_intermediate_size: 12288,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        tie_word_embeddings: false,
    };
    pub const QWEN3_B14: Self = Self {
        num_hidden_layers: 40,
        hidden_size: 5120,
        base_intermediate_size: 17408,
        num_attention_heads: 40,
        num_key_value_heads: 8,
        head_dim: 128,
        tie_word_embeddings: false,
    };
    pub const QWEN3_B32: Self = Self {
        num_hidden_layers: 64,
        hidden_size: 5120,
        base_intermediate_size: 25600,
        num_attention_heads: 64,
        num_key_value_heads: 8,
        head_dim: 128,
        tie_word_embeddings: false,
    };

    #[must_use]
    pub const fn qwen3(scale: portia_core::QwenScaleBand) -> Option<Self> {
        use portia_core::QwenScaleBand::*;
        match scale {
            B0_6 => Some(Self::QWEN3_B0_6),
            B1_7 => Some(Self::QWEN3_B1_7),
            B4 => Some(Self::QWEN3_B4),
            B8 => Some(Self::QWEN3_B8),
            B14 => Some(Self::QWEN3_B14),
            B32 => Some(Self::QWEN3_B32),
            B0_8 | B2 | B9 | B27 => None,
        }
    }
}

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

pub use crate::model_identity::provenance::{is_qwen3_dense_model_type, is_qwen35_hybrid_model_type};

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

    /// Resolve sparse checkpoint metadata only for a placement that requires grouped attention.
    pub fn grouped_query_heads(&self) -> Result<GroupedQueryHeads, GroupedQueryHeadError> {
        let (query, kv) = self.num_attention_heads.zip(self.num_key_value_heads)
            .ok_or(GroupedQueryHeadError::Missing)?;
        GroupedQueryHeads::try_new(query, kv)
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
