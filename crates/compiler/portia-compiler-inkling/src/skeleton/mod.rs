//! `~60 MB` `inkling_skeleton.safetensors` streaming extractor, `safetensors` `mmap` reader, and
//! `< 0.2s` `$0/hr` local CPU surgery simulator (`portia_compiler_inkling::skeleton`, `D2`).
//!
//! Extracts and hydrates:
//! - All `24` `mlp.gate.{weight, e_score_correction_bias}` router matrices and post-sigmoid biases,
//! - All `RMSNorm` & attention head/pos-bias norm scale weights,
//! - All `48` layer `ShortConv` `conv1d.weight` kernels (`24` `post_attention_convolution` + `24`
//!   `post_mlp_convolution`, plus KV `sconv` kernels),
//! - All `BlockAttnRes`, `MessageAttnRes`, and `final_input` query & norm tensors (`56` depth-wise
//!   `InklingReaderQueryBank` rows + cross-loop `message_input` queries),
//! - `lm_head.weight` and `embed_tokens.weight` header metadata (+ compact special-token ISA rows),
//!
//! while **strictly skipping** the `25 GB` 3D MoE `experts` tensors and dense attention projections.

use super::alcove::{
    dequantize_mxfp8_alcove_payload_cols, is_mxfp8_expert_layer, roundtrip_mxfp8_1x32_row_f32,
    InklingAlcovePayload, InklingDormantAlcoveSpec,
};
use super::jacobian::{
    collect_causal_downstream_queries, compute_sconv_wake_profile, site_feeds_cross_loop_messages,
    InklingReaderQueryBank, ShortConvWeights,
};
use super::router_and_diode::{
    audit_router_bias_candidate, kth_largest, simulate_inkling_topk_router, RouterBiasAudit,
};
use super::{
    InklingCheckpointConfig, InklingCompilerError,
    INKLING_ROUTED_SCALING_FACTOR, SCONV_KERNEL_SIZE,
};
use portia_numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use portia_arch::wire::WireSiteCartridgeManifestJson;
use half::{bf16, f16};
use memmap2::MmapOptions;
use portia_core::coords::{LayerIndex, LoopSiteCoord, RecurrentLoopTopology, VisitIndex};
use portia_core::exo::{ExoChannel, ExoRoleEnvelope, INKLING_UNPADDED_VOCAB_SIZE};
use safetensors::tensor::{Dtype, SafeTensors, TensorInfo, TensorView};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Chunk size (`256 KiB`) used by the 2-pass streaming skeleton `.safetensors` writer (`Q-4c`).
const SKELETON_STREAM_CHUNK_BYTES: usize = 256 * 1024;

static SKELETON_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Canonical `.safetensors` `__metadata__` schema tag shared between Rust and Python (`scripts/inkling_lab/skeleton.py`).
pub const PORTIA_INKLING_SKELETON_SCHEMA_V1: &str = "portia-inkling-skeleton-v1";

/// Default causal `BlockAttnRes` reader & outlier nullspace tolerance (`1e-12` in `fp64`).
pub const DEFAULT_SKELETON_NULLSPACE_TOL: f64 = 1e-12;

/// Maximum number of canonical lexical tint/starter rows written into `vocab.lexical_*` (`< 128`).
pub const MAX_SKELETON_LEXICAL_ROWS: usize = 96;

/// Checkpoint parameter-key namespace discovered when extracting `inkling_skeleton.safetensors`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkeletonKeyLayout {
    Hf,
    HfConditionalGen,
    #[default]
    HfCausalLm,
    TmlRaw,
    BareLayers,
    #[serde(other)]
    Unknown,
}

impl SkeletonKeyLayout {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hf => "hf",
            Self::HfConditionalGen => "hf_conditional_gen",
            Self::HfCausalLm => "hf_causal_lm",
            Self::TmlRaw => "tml_raw",
            Self::BareLayers => "bare_layers",
            Self::Unknown => "unknown",
        }
    }
}

impl std::fmt::Display for SkeletonKeyLayout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Vocabulary tensor metadata stored in `inkling_skeleton.safetensors` (`__metadata__["vocab_metadata_json"]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkeletonVocabMetadata {
    #[serde(default)]
    pub source_key_layout: SkeletonKeyLayout,
    pub embed_key: String,
    pub embed_shape: Vec<usize>,
    pub embed_dtype: String,
    pub lm_head_key: String,
    pub lm_head_shape: Vec<usize>,
    pub lm_head_dtype: String,
    pub unpadded_vocab_size: usize,
}

/// Receipt emitted by [`extract_inkling_skeleton`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkeletonExtractionReceipt {
    pub output_path: PathBuf,
    pub tensors_extracted: usize,
    pub tensors_skipped: usize,
    pub expert_tensors_skipped: usize,
    pub skeleton_bytes: u64,
    pub skipped_bytes: u64,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_router_layers: usize,
    pub num_shortconv_kernels: usize,
    pub vocab_metadata: SkeletonVocabMetadata,
}

fn skel_io_err(path: &Path, detail: impl Into<String>) -> InklingCompilerError {
    InklingCompilerError::SkeletonIo {
        path: path.to_path_buf(),
        detail: detail.into(),
    }
}

#[derive(Debug, Clone)]
struct ParsedShardHeader {
    data_start: u64,
    tensors: BTreeMap<String, TensorInfo>,
}

fn read_shard_header_only(shard_path: &Path) -> Result<ParsedShardHeader, InklingCompilerError> {
    let (data_start, st_meta) = safetensors_surgeon::read_safetensors_header(shard_path)
        .map_err(|e| skel_io_err(shard_path, e.to_string()))?;
    let tensors = st_meta
        .tensors()
        .into_iter()
        .map(|(k, v)| (k, v.clone()))
        .collect();
    Ok(ParsedShardHeader {
        data_start,
        tensors,
    })
}

fn dtype_label(dt: Dtype) -> &'static str {
    match dt {
        Dtype::BOOL => "BOOL",
        Dtype::U8 => "U8",
        Dtype::I8 => "I8",
        Dtype::F8_E5M2 => "F8_E5M2",
        Dtype::F8_E4M3 => "F8_E4M3",
        Dtype::I16 => "I16",
        Dtype::U16 => "U16",
        Dtype::F16 => "F16",
        Dtype::BF16 => "BF16",
        Dtype::I32 => "I32",
        Dtype::U32 => "U32",
        Dtype::F32 => "F32",
        Dtype::F64 => "F64",
        Dtype::I64 => "I64",
        Dtype::U64 => "U64",
        _ => "OTHER",
    }
}

fn strip_model_prefix(raw_key: &str) -> &str {
    raw_key
        .strip_prefix("model.language_model.")
        .or_else(|| raw_key.strip_prefix("model.llm."))
        .or_else(|| raw_key.strip_prefix("model."))
        .unwrap_or(raw_key)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CrossPassQueryHalf {
    Queries,
    KvQueries,
}

fn classify_cross_pass_query_key(raw_key: &str) -> Option<CrossPassQueryHalf> {
    match strip_model_prefix(raw_key) {
        "middle_cycle_cross_pass_queries" => Some(CrossPassQueryHalf::Queries),
        "middle_cycle_cross_pass_kv_queries" => Some(CrossPassQueryHalf::KvQueries),
        _ => None,
    }
}

fn canonicalize_controller_rest(rest: &str) -> Option<String> {
    for (src_pfx, dst_pfx) in [
        ("controllers.attn.", "q_message_gate."),
        ("controllers.k.", "k_message_gate."),
        ("controllers.v.", "v_message_gate."),
        ("controllers.mlp.", "mlp_message_gate."),
        ("q_message_gate.", "q_message_gate."),
        ("k_message_gate.", "k_message_gate."),
        ("v_message_gate.", "v_message_gate."),
        ("mlp_message_gate.", "mlp_message_gate."),
    ] {
        if let Some(tail) = rest.strip_prefix(src_pfx) {
            let mapped_tail = match tail {
                "down_weight" => "down_proj.weight",
                "gain_weight" => "message_gate_proj.weight",
                "forget_weight" => "forget_gate_proj.weight",
                other => other,
            };
            return Some(format!("{dst_pfx}{mapped_tail}"));
        }
    }
    None
}

/// Map a raw checkpoint tensor key to its canonical `model.*` skeleton tensor key, or `None`
/// if the tensor must be skipped (such as `25 GB` 3D MoE `experts` or dense `q/k/v/o_proj` matrices).
#[must_use]
pub fn canonicalize_skeleton_tensor_key(raw_key: &str) -> Option<String> {
    if raw_key.contains(".mlp.experts.")
        || raw_key.ends_with(".mlp.experts")
        || raw_key.starts_with("model.visual.")
        || raw_key.starts_with("model.vision_tower.")
        || raw_key.starts_with("vision_tower.")
    {
        return None;
    }

    let stripped = strip_model_prefix(raw_key);

    match stripped {
        "norm.weight" | "final_norm.weight" => return Some("model.norm.weight".to_owned()),
        "embed_tokens.embed_norm.weight" | "embed.embed_norm.weight" | "embed_norm.weight" => {
            return Some("model.embed_tokens.embed_norm.weight".to_owned());
        }
        "final_input.query" | "attn_res.output_query" => {
            return Some("model.final_input.query".to_owned());
        }
        "message_input.query" => {
            return Some("model.message_input.query".to_owned());
        }
        _ if stripped.starts_with("final_input.norm.")
            || stripped.starts_with("message_input.norm.") =>
        {
            return Some(format!("model.{stripped}"));
        }
        _ => {}
    }

    if let Some(after_out_norm) = stripped.strip_prefix("attn_res.output_norm.") {
        return Some(format!("model.final_input.norm.{after_out_norm}"));
    }
    if let Some(idx_str) = stripped.strip_prefix("attn_res.attn_queries.") {
        if !idx_str.is_empty() && idx_str.bytes().all(|b| b.is_ascii_digit()) {
            let src_idx: usize = idx_str.parse().ok()?;
            return Some(format!(
                "model.layers.{}.attention_input.query",
                src_idx + 1
            ));
        }
    }
    if let Some(idx_str) = stripped.strip_prefix("attn_res.mlp_queries.") {
        if !idx_str.is_empty() && idx_str.bytes().all(|b| b.is_ascii_digit()) {
            let src_idx: usize = idx_str.parse().ok()?;
            return Some(format!("model.layers.{src_idx}.mlp_input.query"));
        }
    }

    let after_layers = stripped.strip_prefix("layers.")?;
    let (layer_str, rest) = after_layers.split_once('.')?;
    if layer_str.is_empty() || !layer_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let layer_idx: usize = layer_str.parse().ok()?;

    let canon_rest = match rest {
        "mlp.gate.weight" => "mlp.gate.weight",
        "mlp.gate.e_score_correction_bias" | "mlp.gate.bias" => {
            "mlp.gate.e_score_correction_bias"
        }
        "input_layernorm.weight" | "attn_norm.weight" => "input_layernorm.weight",
        "post_attention_layernorm.weight" | "mlp_norm.weight" => {
            "post_attention_layernorm.weight"
        }
        "q_input_layernorm.weight" | "q_input_norm.weight" => "q_input_layernorm.weight",
        "k_input_layernorm.weight" | "k_input_norm.weight" => "k_input_layernorm.weight",
        "v_input_layernorm.weight" | "v_input_norm.weight" => "v_input_layernorm.weight",
        "self_attn.q_proj.norm.scale" | "attn.q_l2_clip.scale" | "self_attn.q_l2_clip.scale" => {
            "self_attn.q_proj.norm.scale"
        }
        "self_attn.relative_position_bias.norm.scale"
        | "attn.rel_l2_clip.scale"
        | "self_attn.rel_l2_clip.scale" => "self_attn.relative_position_bias.norm.scale",
        "self_attn.sink_proj.weight"
        | "attn.attn_sink_proj.weight"
        | "self_attn.attn_sink_proj.weight" => "self_attn.sink_proj.weight",
        "self_attn.o_proj.gate_proj.weight"
        | "attn.gate_attn.weight"
        | "self_attn.gate_attn.weight"
            if layer_idx == 23 =>
        {
            "self_attn.o_proj.gate_proj.weight"
        }
        "post_attention_convolution.conv1d.weight"
        | "post_attention_convolution.weight"
        | "attn_sconv.weight"
        | "attn_sconv.conv1d.weight" => "post_attention_convolution.conv1d.weight",
        "post_mlp_convolution.conv1d.weight"
        | "post_mlp_convolution.weight"
        | "mlp_sconv.weight"
        | "mlp_sconv.conv1d.weight" => "post_mlp_convolution.conv1d.weight",
        "self_attn.k_proj.sconv.conv1d.weight"
        | "attn.k_sconv.weight"
        | "attn.k_sconv.conv1d.weight"
        | "self_attn.k_sconv.weight"
        | "self_attn.k_sconv.conv1d.weight" => "self_attn.k_proj.sconv.conv1d.weight",
        "self_attn.v_proj.sconv.conv1d.weight"
        | "attn.v_sconv.weight"
        | "attn.v_sconv.conv1d.weight"
        | "self_attn.v_sconv.weight"
        | "self_attn.v_sconv.conv1d.weight" => "self_attn.v_proj.sconv.conv1d.weight",
        "self_attn.k_proj.sconv.static_weight"
        | "attn.k_sconv.static_w"
        | "attn.k_sconv.static_weight"
        | "self_attn.k_sconv.static_w"
        | "self_attn.k_sconv.static_weight" => "self_attn.k_proj.sconv.static_weight",
        "self_attn.v_proj.sconv.static_weight"
        | "attn.v_sconv.static_w"
        | "attn.v_sconv.static_weight"
        | "self_attn.v_sconv.static_w"
        | "self_attn.v_sconv.static_weight" => "self_attn.v_proj.sconv.static_weight",
        "attention_input.query" | "mlp_input.query" => rest,
        _ if rest.starts_with("attention_input.norm.") || rest.starts_with("mlp_input.norm.") => {
            rest
        }
        _ => {
            if let Some(ctrl) = canonicalize_controller_rest(rest) {
                return Some(format!("model.layers.{layer_idx}.{ctrl}"));
            }
            return None;
        }
    };
    Some(format!("model.layers.{layer_idx}.{canon_rest}"))
}

fn detect_vocab_layout_and_keys(
    all_keys: &BTreeSet<String>,
) -> (SkeletonKeyLayout, String, String) {
    let (layout, mut e_key, mut u_key) = if all_keys
        .iter()
        .any(|k| k.starts_with("model.language_model.layers."))
        || all_keys.contains("model.language_model.embed_tokens.weight")
    {
        (
            SkeletonKeyLayout::HfConditionalGen,
            "model.language_model.embed_tokens.weight".to_owned(),
            "lm_head.weight".to_owned(),
        )
    } else if all_keys
        .iter()
        .any(|k| k.starts_with("model.llm.layers."))
        || all_keys.contains("model.llm.embed.weight")
    {
        (
            SkeletonKeyLayout::TmlRaw,
            "model.llm.embed.weight".to_owned(),
            "model.llm.unembed.weight".to_owned(),
        )
    } else if all_keys.iter().any(|k| k.starts_with("model.layers."))
        || all_keys.contains("model.embed_tokens.weight")
    {
        (
            SkeletonKeyLayout::HfCausalLm,
            "model.embed_tokens.weight".to_owned(),
            "lm_head.weight".to_owned(),
        )
    } else {
        (
            SkeletonKeyLayout::BareLayers,
            "embed_tokens.weight".to_owned(),
            "lm_head.weight".to_owned(),
        )
    };

    if !all_keys.contains(&e_key) {
        for cand in [
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "model.llm.embed.weight",
            "embed_tokens.weight",
            "embed.weight",
        ] {
            if all_keys.contains(cand) {
                e_key = cand.to_owned();
                break;
            }
        }
    }
    if !all_keys.contains(&u_key) {
        for cand in ["lm_head.weight", "model.llm.unembed.weight", "unembed.weight"] {
            if all_keys.contains(cand) {
                u_key = cand.to_owned();
                break;
            }
        }
    }
    (layout, e_key, u_key)
}

mod stream;
use stream::{
    convert_dense_rows_to_bf16_bytes, is_expert_tensor_key, merge_tml_raw_message_queries,
    read_exact_span, read_sparse_rows_as_bf16_bytes, select_canonical_lexical_token_ids,
    stream_planned_skeleton_safetensors, validate_tensor_byte_len, PlannedSkeletonTensor,
    PlannedSkeletonTensorSource,
};

mod extract;
pub use extract::extract_inkling_skeleton;

mod hydrate;
pub use hydrate::HydratedInklingSkeleton;

mod simulate;
pub use simulate::{
    simulate_surgery_against_skeleton, simulate_surgery_from_skeleton_path,
    HydratedLabStatesBundle, SkeletonSimulationReport, SkeletonSiteAuditReport,
    SkeletonSiteAuditSpec, SkeletonSurgerySpec,
};

#[cfg(test)]
mod tests;
