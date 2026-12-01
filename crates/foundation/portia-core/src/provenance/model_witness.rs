//! Cross-station transformer architecture, normalization, attention-layout, output-head tying,
//! Qwen3 tool-token, and measured worker hello witnesses (`portia_core::provenance::model_witness`).

use super::{is_valid_sha256_hex, ComputeDtype, ProvenanceError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Learned `RMSNorm` scale convention (`x * s / sqrt(mean(x^2) + eps)`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RmsNormWeightConvention {
    /// Standard direct multiplier (`Qwen3RMSNorm`): effective scale `s_i = w_i`.
    DirectWeight,
    /// Zero-centered offset multiplier (`Qwen3_5RMSNorm`): effective scale `s_i = 1.0 + w_i`.
    #[default]
    OnePlusOffset,
}

impl RmsNormWeightConvention {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DirectWeight => "direct_weight",
            Self::OnePlusOffset => "one_plus_offset",
        }
    }

    /// Map a raw checkpoint norm coordinate `w_i` to its effective multiplier `s_i`.
    #[inline]
    #[must_use]
    pub const fn effective_gain(self, raw_weight: f64) -> f64 {
        match self {
            Self::DirectWeight => raw_weight,
            Self::OnePlusOffset => 1.0 + raw_weight,
        }
    }

    /// Invert an effective multiplier `s_i` back to raw checkpoint weight `w_i`.
    #[inline]
    #[must_use]
    pub const fn raw_from_effective_gain(self, effective_scale: f64) -> f64 {
        match self {
            Self::DirectWeight => effective_scale,
            Self::OnePlusOffset => effective_scale - 1.0,
        }
    }
}

/// Self-attention `q_proj` row layout and output-gating convention.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryLayout {
    /// Standard ungated GQA (`Qwen3Attention`): `q_proj` has shape `[num_q_heads * head_dim, hidden_size]`
    /// (rectangular when `num_q_heads * head_dim != hidden_size`), `o_proj` has shape
    /// `[hidden_size, num_q_heads * head_dim]`, with per-head `q_norm`/`k_norm` before RoPE.
    Plain,
    /// Interleaved output-gated GQA (`Qwen3_5Attention`): `q_proj` has shape
    /// `[2 * num_q_heads * head_dim, hidden_size]` (`head_dim` query rows + `head_dim` sigmoid gate rows).
    #[default]
    InterleavedOutputGate,
}

impl QueryLayout {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::InterleavedOutputGate => "interleaved_output_gate",
        }
    }

    #[inline]
    #[must_use]
    pub const fn has_output_gate(self) -> bool {
        matches!(self, Self::InterleavedOutputGate)
    }

    /// Expected row count of `self_attn.q_proj.weight` (`[rows, hidden_size]`).
    #[inline]
    #[must_use]
    pub const fn expected_q_proj_rows(self, num_q_heads: usize, head_dim: usize) -> Option<usize> {
        let Some(base) = num_q_heads.checked_mul(head_dim) else {
            return None;
        };
        match self {
            Self::Plain => Some(base),
            Self::InterleavedOutputGate => base.checked_mul(2),
        }
    }

    /// Row offset of query head `head_idx`'s `head_dim` query projection rows inside `q_proj.weight`.
    #[inline]
    #[must_use]
    pub const fn head_query_row_offset(self, head_idx: usize, head_dim: usize) -> usize {
        match self {
            Self::Plain => head_idx * head_dim,
            Self::InterleavedOutputGate => head_idx * 2 * head_dim,
        }
    }

    /// Row offset of query head `head_idx`'s `head_dim` output-gate rows inside `q_proj.weight`, if present.
    #[inline]
    #[must_use]
    pub const fn head_gate_row_offset(self, head_idx: usize, head_dim: usize) -> Option<usize> {
        match self {
            Self::Plain => None,
            Self::InterleavedOutputGate => Some(head_idx * 2 * head_dim + head_dim),
        }
    }
}

/// Per-layer token-mixing block kind across pure-GQA (`Qwen3`) and hybrid (`Qwen3.5`) schedules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerAttentionKind {
    FullGqa,
    GatedDeltaNet,
}

impl LayerAttentionKind {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FullGqa => "full_gqa",
            Self::GatedDeltaNet => "gated_delta_net",
        }
    }

    /// Parse HuggingFace `config.json` `layer_types` strings (`"full_attention"`, `"linear_attention"`).
    #[must_use]
    pub fn from_config_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "full_attention" | "full_gqa" | "attention" | "gqa" => Some(Self::FullGqa),
            "linear_attention" | "gated_delta_net" | "gated_deltanet" | "deltanet" => {
                Some(Self::GatedDeltaNet)
            }
            _ => None,
        }
    }
}

/// Declared and physically verified vocabulary output-head binding (`tie_word_embeddings`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputHeadBinding {
    /// `tie_word_embeddings == true`: output unembedding resolves to physical `embed_tokens.weight`.
    TiedToEmbed,
    /// `tie_word_embeddings == false`: output unembedding requires an explicit `lm_head.weight` tensor.
    Untied,
}

impl OutputHeadBinding {
    #[inline]
    #[must_use]
    pub const fn is_tied(self) -> bool {
        matches!(self, Self::TiedToEmbed)
    }
}

/// Verified Qwen3 ChatML stop IDs, non-contiguous tool-call token IDs (`151657, 151658, 151665, 151666`),
/// physical `BF16` row equivalence classes (`1` on `0.6B/1.7B-Base`, `2` on `4B-Base`), and protected
/// intervening FIM-row baseline digest (`151659..=151664`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QwenToolTokenWitness {
    pub eos_endoftext_id: u32,
    pub im_start_id: u32,
    pub im_end_id: u32,
    pub tool_token_ids: [u32; 4],
    pub protected_fim_ids: [u32; 6],
    pub distinct_tool_row_classes: usize,
    pub tool_row_sha256_by_id: BTreeMap<u32, String>,
    pub fim_rows_sha256: String,
}

/// Measured loaded-checkpoint witness reported in `WorkerResponse::RuntimeMetadata` (`R2-19`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeasuredWorkerHello {
    pub canonical_model_family: String,
    pub config_sha256: String,
    pub tokenizer_sha256: String,
    pub compute_dtype: ComputeDtype,
    pub rmsnorm_convention: RmsNormWeightConvention,
    pub rms_norm_eps: f64,
    pub query_layout: QueryLayout,
    pub tie_word_embeddings: bool,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mounted_banks_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resident_pin_sha256: Option<String>,
    /// Release-specific proof for the resident register and its current phase drivers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recurrent_shutter_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub eos_token_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub capabilities: BTreeSet<String>,
}

impl MeasuredWorkerHello {
    /// Validate digest formats, finite positive `rms_norm_eps`, and positive divisible head geometry.
    pub fn validate(&self) -> Result<(), ProvenanceError> {
        if self.canonical_model_family.trim().is_empty() {
            return Err(ProvenanceError::EmptyModelFamily);
        }
        if !is_valid_sha256_hex(&self.config_sha256) {
            return Err(ProvenanceError::InvalidSha256Hex {
                field: "measured_hello.config_sha256",
                value: self.config_sha256.clone(),
            });
        }
        if !is_valid_sha256_hex(&self.tokenizer_sha256) {
            return Err(ProvenanceError::InvalidSha256Hex {
                field: "measured_hello.tokenizer_sha256",
                value: self.tokenizer_sha256.clone(),
            });
        }
        for (field, digest) in [
            ("measured_hello.resident_pin_sha256", &self.resident_pin_sha256),
            ("measured_hello.recurrent_shutter_sha256", &self.recurrent_shutter_sha256),
        ] {
            if let Some(value) = digest {
                if !is_valid_sha256_hex(value) {
                    return Err(ProvenanceError::InvalidSha256Hex { field, value: value.clone() });
                }
            }
        }
        if let Some(ref bank_sha) = self.mounted_banks_sha256 {
            if !is_valid_sha256_hex(bank_sha) {
                return Err(ProvenanceError::InvalidSha256Hex {
                    field: "measured_hello.mounted_banks_sha256",
                    value: bank_sha.clone(),
                });
            }
        }
        if !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.vocab_size == 0
            || !self.num_attention_heads.is_multiple_of(self.num_key_value_heads)
        {
            return Err(ProvenanceError::InvalidMeasuredHelloGeometry(format!(
                "d={}, ff={}, L={}, h_q={}, h_kv={}, hd={}, V={}, eps={}",
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.vocab_size,
                self.rms_norm_eps
            )));
        }
        Ok(())
    }

    #[inline]
    fn canonical_eps_bits(&self) -> u64 {
        (if self.rms_norm_eps == 0.0 {
            0.0_f64
        } else {
            self.rms_norm_eps
        })
        .to_bits()
    }
}

impl PartialEq for MeasuredWorkerHello {
    fn eq(&self, other: &Self) -> bool {
        self.canonical_model_family == other.canonical_model_family
            && self.config_sha256 == other.config_sha256
            && self.tokenizer_sha256 == other.tokenizer_sha256
            && self.compute_dtype == other.compute_dtype
            && self.rmsnorm_convention == other.rmsnorm_convention
            && self.canonical_eps_bits() == other.canonical_eps_bits()
            && self.query_layout == other.query_layout
            && self.tie_word_embeddings == other.tie_word_embeddings
            && self.hidden_size == other.hidden_size
            && self.intermediate_size == other.intermediate_size
            && self.num_hidden_layers == other.num_hidden_layers
            && self.num_attention_heads == other.num_attention_heads
            && self.num_key_value_heads == other.num_key_value_heads
            && self.head_dim == other.head_dim
            && self.vocab_size == other.vocab_size
            && self.resident_pin_sha256 == other.resident_pin_sha256
            && self.recurrent_shutter_sha256 == other.recurrent_shutter_sha256
            && self.mounted_banks_sha256 == other.mounted_banks_sha256
            && self.eos_token_ids == other.eos_token_ids
            && self.capabilities == other.capabilities
    }
}

impl Eq for MeasuredWorkerHello {}
