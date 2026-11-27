//! `~60 MB` `inkling_skeleton.safetensors` streaming extractor, `safetensors` `mmap` reader, and
//! `< 0.2s` `$0/hr` local CPU surgery simulator (`portia_compiler::inkling::skeleton`, `D2`).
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

use super::alcove::{InklingAlcovePayload, InklingDormantAlcoveSpec};
use super::jacobian::{
    collect_causal_downstream_queries, compute_sconv_wake_profile, InklingReaderQueryBank,
    ShortConvWeights,
};
use super::router_and_diode::{
    audit_router_bias_candidate, kth_largest, simulate_inkling_topk_router, RouterBiasAudit,
};
use super::{
    InklingCheckpointConfig, InklingCompilerError, EMPIRICAL_OUTLIER_COORDS,
    INKLING_ROUTED_SCALING_FACTOR, SCONV_KERNEL_SIZE,
};
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use crate::wire::WireSiteCartridgeManifestJson;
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

fn read_exact_span(path: &Path, offset: u64, len: usize) -> Result<Vec<u8>, InklingCompilerError> {
    let mut file =
        File::open(path).map_err(|e| skel_io_err(path, format!("opening shard: {e}")))?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| skel_io_err(path, format!("seeking to {offset}: {e}")))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)
        .map_err(|e| skel_io_err(path, format!("reading {len} bytes at {offset}: {e}")))?;
    Ok(buf)
}

fn decode_raw_floats_f32(
    raw: &[u8],
    dtype: Dtype,
    path: &Path,
    name: &str,
) -> Result<Vec<f32>, InklingCompilerError> {
    match dtype {
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for ch in raw.chunks_exact(2) {
                let v = bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
                if !v.is_finite() {
                    return Err(InklingCompilerError::NonFinite {
                        context: "extract_inkling_skeleton::decode_bf16",
                    });
                }
                out.push(v);
            }
            Ok(out)
        }
        Dtype::F16 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for ch in raw.chunks_exact(2) {
                let v = f16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
                if !v.is_finite() {
                    return Err(InklingCompilerError::NonFinite {
                        context: "extract_inkling_skeleton::decode_f16",
                    });
                }
                out.push(v);
            }
            Ok(out)
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity(raw.len() / 4);
            for ch in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if !v.is_finite() {
                    return Err(InklingCompilerError::NonFinite {
                        context: "extract_inkling_skeleton::decode_f32",
                    });
                }
                out.push(v);
            }
            Ok(out)
        }
        Dtype::F8_E4M3 => {
            let mut out = Vec::with_capacity(raw.len());
            for &b in raw {
                let v = safetensors_surgeon::decode_f8_e4m3fn(b);
                if !v.is_finite() {
                    return Err(InklingCompilerError::NonFinite {
                        context: "extract_inkling_skeleton::decode_f8_e4m3",
                    });
                }
                out.push(v);
            }
            Ok(out)
        }
        other => Err(skel_io_err(
            path,
            format!("unsupported dtype {other:?} on {name}"),
        )),
    }
}

fn convert_dense_rows_to_bf16_bytes(
    raw: &[u8],
    dtype: Dtype,
    scale_raw: Option<&[u8]>,
    path: &Path,
    name: &str,
) -> Result<Vec<u8>, InklingCompilerError> {
    if dtype == Dtype::F8_E4M3 {
        if let Some(sc_bytes) = scale_raw {
            let deq = safetensors_surgeon::dequantize_mxfp8_1x32(raw, sc_bytes).map_err(|e| {
                skel_io_err(path, format!("MXFP8 vocab dequantize failed on {name}: {e}"))
            })?;
            let mut out = Vec::with_capacity(deq.len() * 2);
            for v in deq {
                if !v.is_finite() {
                    return Err(InklingCompilerError::NonFinite {
                        context: "extract_inkling_skeleton::special_vocab_mxfp8",
                    });
                }
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            return Ok(out);
        }
    }
    if dtype == Dtype::BF16 {
        for ch in raw.chunks_exact(2) {
            let v = bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
            if !v.is_finite() {
                return Err(InklingCompilerError::NonFinite {
                    context: "extract_inkling_skeleton::special_vocab_bf16",
                });
            }
        }
        return Ok(raw.to_vec());
    }
    let vals = decode_raw_floats_f32(raw, dtype, path, name)?;
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    Ok(out)
}

fn merge_tml_raw_message_queries(
    q_info: &TensorInfo,
    q_bytes: &[u8],
    kv_info: &TensorInfo,
    kv_bytes: &[u8],
    ckpt_dir: &Path,
) -> Result<(Dtype, Vec<usize>, Vec<u8>), InklingCompilerError> {
    if q_info.shape.len() != 2 || kv_info.shape != q_info.shape {
        return Err(skel_io_err(
            ckpt_dir,
            format!(
                "middle_cycle_cross_pass_{{queries,kv_queries}} shape mismatch: {:?} vs {:?}",
                q_info.shape, kv_info.shape
            ),
        ));
    }
    let two_l = q_info.shape[0];
    let d = q_info.shape[1];
    if two_l < 2 || !two_l.is_multiple_of(2) || d == 0 {
        return Err(skel_io_err(
            ckpt_dir,
            format!(
                "invalid middle_cycle_cross_pass_queries shape {:?}: expected [2 * num_loop_layers, D]",
                q_info.shape
            ),
        ));
    }
    let num_loop = two_l / 2;

    // `Inkling2LoopMergeMessageQueries`: per loop layer i, `queries` holds `[q_i, mlp_i]`
    // and `kv_queries` holds `[k_i, v_i]`; merged row order is `[q_i, k_i, v_i, mlp_i]` -> `[num_loop, 4, D]`.
    if q_info.dtype == kv_info.dtype {
        let elem_sz = q_info.dtype.bitsize() / 8;
        let row_bytes = d * elem_sz;
        if q_bytes.len() == two_l * row_bytes && kv_bytes.len() == two_l * row_bytes {
            let mut merged = Vec::with_capacity(num_loop * 4 * row_bytes);
            for i in 0..num_loop {
                let q_row = &q_bytes[(2 * i) * row_bytes..(2 * i + 1) * row_bytes];
                let mlp_row = &q_bytes[(2 * i + 1) * row_bytes..(2 * i + 2) * row_bytes];
                let k_row = &kv_bytes[(2 * i) * row_bytes..(2 * i + 1) * row_bytes];
                let v_row = &kv_bytes[(2 * i + 1) * row_bytes..(2 * i + 2) * row_bytes];
                merged.extend_from_slice(q_row);
                merged.extend_from_slice(k_row);
                merged.extend_from_slice(v_row);
                merged.extend_from_slice(mlp_row);
            }
            return Ok((q_info.dtype, vec![num_loop, 4, d], merged));
        }
    }

    let q_f32 = decode_raw_floats_f32(
        q_bytes,
        q_info.dtype,
        ckpt_dir,
        "middle_cycle_cross_pass_queries",
    )?;
    let kv_f32 = decode_raw_floats_f32(
        kv_bytes,
        kv_info.dtype,
        ckpt_dir,
        "middle_cycle_cross_pass_kv_queries",
    )?;
    let mut merged = Vec::with_capacity(num_loop * 4 * d * 4);
    for i in 0..num_loop {
        let q_row = &q_f32[(2 * i) * d..(2 * i + 1) * d];
        let mlp_row = &q_f32[(2 * i + 1) * d..(2 * i + 2) * d];
        let k_row = &kv_f32[(2 * i) * d..(2 * i + 1) * d];
        let v_row = &kv_f32[(2 * i + 1) * d..(2 * i + 2) * d];
        for v in q_row.iter().chain(k_row).chain(v_row).chain(mlp_row) {
            merged.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok((Dtype::F32, vec![num_loop, 4, d], merged))
}

fn select_canonical_lexical_token_ids(
    checkpoint_dir: &Path,
    v_rows: usize,
    special_lo: usize,
) -> Vec<u32> {
    let lex_upper = if special_lo > 0 {
        special_lo.min(v_rows)
    } else {
        v_rows
    }
    .min(INKLING_UNPADDED_VOCAB_SIZE);
    if lex_upper == 0 {
        return Vec::new();
    }
    let mut selected = BTreeSet::new();
    let tok_path = checkpoint_dir.join("tokenizer.json");
    if tok_path.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&tok_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(vocab_obj) = val
                    .get("model")
                    .and_then(|m| m.get("vocab"))
                    .and_then(serde_json::Value::as_object)
                {
                    let mut seeds: Vec<&str> =
                        ExoChannel::ALL.iter().map(|c| c.semantic_tint_word()).collect();
                    seeds.extend(ExoRoleEnvelope::ALL.iter().map(|r| r.as_str()));
                    seeds.extend([
                        "{", "{\"", "```", "---\n", "+++", "import", "def", "fn", "test",
                        "pytest", "cargo", "git", "diff",
                    ]);
                    for word in seeds {
                        for cand in [
                            word.to_owned(),
                            format!("Ġ{word}"),
                            format!(" {word}"),
                            format!("_{word}"),
                        ] {
                            if let Some(id_u64) =
                                vocab_obj.get(&cand).and_then(serde_json::Value::as_u64)
                            {
                                let id = id_u64 as usize;
                                if id < lex_upper && selected.len() < MAX_SKELETON_LEXICAL_ROWS {
                                    selected.insert(id as u32);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for tid in 0..lex_upper {
        if selected.len() >= MAX_SKELETON_LEXICAL_ROWS {
            break;
        }
        selected.insert(tid as u32);
    }
    selected.into_iter().collect()
}

#[allow(clippy::too_many_arguments)]
fn read_sparse_rows_as_bf16_bytes(
    checkpoint_dir: &Path,
    headers_by_shard: &BTreeMap<String, ParsedShardHeader>,
    owner_by_key: &BTreeMap<String, (String, TensorInfo)>,
    tensor_key: &str,
    shard_name: &str,
    info: &TensorInfo,
    d: usize,
    row_ids: &[u32],
) -> Result<Vec<u8>, InklingCompilerError> {
    let elem_sz = info.dtype.bitsize() / 8;
    let row_bytes = d * elem_sz;
    let shard_path = checkpoint_dir.join(shard_name);
    let data_base = headers_by_shard[shard_name].data_start + (info.data_offsets.0 as u64);
    let scale_key = format!("{tensor_key}_scale");
    let scale_owner = if info.dtype == Dtype::F8_E4M3 && d.is_multiple_of(32) {
        owner_by_key.get(&scale_key)
    } else {
        None
    };

    let mut raw_concat = Vec::with_capacity(row_ids.len() * row_bytes);
    let mut sc_concat = scale_owner
        .as_ref()
        .map(|_| Vec::with_capacity(row_ids.len() * (d / 32)));
    for &tid in row_ids {
        let r = tid as usize;
        let off = data_base + ((r * row_bytes) as u64);
        raw_concat.extend_from_slice(&read_exact_span(&shard_path, off, row_bytes)?);
        if let (Some((sc_shard, sc_info)), Some(sc_buf)) = (scale_owner, sc_concat.as_mut()) {
            let sc_row_bytes = d / 32;
            let sc_off = headers_by_shard[sc_shard].data_start
                + (sc_info.data_offsets.0 as u64)
                + ((r * sc_row_bytes) as u64);
            sc_buf.extend_from_slice(&read_exact_span(
                &checkpoint_dir.join(sc_shard),
                sc_off,
                sc_row_bytes,
            )?);
        }
    }
    convert_dense_rows_to_bf16_bytes(
        &raw_concat,
        info.dtype,
        sc_concat.as_deref(),
        &shard_path,
        tensor_key,
    )
}

fn is_expert_tensor_key(raw_k: &str) -> bool {
    raw_k.contains(".mlp.experts.") || raw_k.ends_with(".mlp.experts")
}

#[derive(Debug, Clone)]
enum PlannedSkeletonTensorSource {
    ShardSlice {
        shard_path: PathBuf,
        byte_offset: u64,
        byte_len: usize,
    },
    InMemory(Vec<u8>),
}

#[derive(Debug, Clone)]
struct PlannedSkeletonTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    source: PlannedSkeletonTensorSource,
}

impl PlannedSkeletonTensor {
    #[inline]
    fn byte_len(&self) -> usize {
        match &self.source {
            PlannedSkeletonTensorSource::ShardSlice { byte_len, .. } => *byte_len,
            PlannedSkeletonTensorSource::InMemory(buf) => buf.len(),
        }
    }
}

struct AtomicSkeletonTempFile {
    tmp_path: PathBuf,
    file: Option<File>,
    persisted: bool,
}

impl AtomicSkeletonTempFile {
    fn create_for(dest: &Path) -> Result<Self, InklingCompilerError> {
        let parent = dest
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)
            .map_err(|e| skel_io_err(parent, format!("creating parent dir: {e}")))?;
        let base_name = dest
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("inkling_skeleton.safetensors");
        let tid = format!("{:?}", std::thread::current().id());
        let tid_clean: String = tid.chars().filter(char::is_ascii_alphanumeric).collect();
        for _ in 0..64 {
            let seq = SKELETON_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let tmp_path = parent.join(format!(
                ".{base_name}.tmp.{}.{tid_clean}.{seq}",
                std::process::id()
            ));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
            {
                Ok(file) => {
                    return Ok(Self {
                        tmp_path,
                        file: Some(file),
                        persisted: false,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(skel_io_err(
                        &tmp_path,
                        format!("creating temp skeleton file: {e}"),
                    ));
                }
            }
        }
        Err(skel_io_err(
            dest,
            "exhausted temporary filename attempts for atomic skeleton write",
        ))
    }

    fn take_file(&mut self) -> File {
        self.file.take().expect("temp file taken once")
    }

    fn persist(mut self, file: File, dest: &Path) -> Result<(), InklingCompilerError> {
        file.sync_all()
            .map_err(|e| skel_io_err(&self.tmp_path, format!("fsync skeleton temp file: {e}")))?;
        drop(file);
        std::fs::rename(&self.tmp_path, dest).map_err(|e| {
            skel_io_err(
                dest,
                format!("renaming {} -> {}: {e}", self.tmp_path.display(), dest.display()),
            )
        })?;
        self.persisted = true;
        if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
            if let Ok(dir_f) = File::open(parent) {
                let _ = dir_f.sync_all();
            }
        }
        Ok(())
    }
}

impl Drop for AtomicSkeletonTempFile {
    fn drop(&mut self) {
        let _ = self.file.take();
        if !self.persisted {
            let _ = std::fs::remove_file(&self.tmp_path);
        }
    }
}

fn validate_tensor_byte_len(
    dtype: Dtype,
    shape: &[usize],
    actual_bytes: usize,
    path: &Path,
    name: &str,
) -> Result<(), InklingCompilerError> {
    let elem_bytes = dtype.bitsize() / 8;
    let expected = shape
        .iter()
        .try_fold(elem_bytes, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| skel_io_err(path, format!("shape byte length overflow on {name}")))?;
    if expected != actual_bytes {
        return Err(skel_io_err(
            path,
            format!(
                "byte length mismatch on {name} ({dtype:?} {shape:?}): expected {expected}, got {actual_bytes}"
            ),
        ));
    }
    Ok(())
}

fn stream_planned_skeleton_safetensors(
    planned: &BTreeMap<String, PlannedSkeletonTensor>,
    metadata: &BTreeMap<String, String>,
    output_safetensors_path: &Path,
) -> Result<(), InklingCompilerError> {
    // Sort in canonical safetensors order: descending Dtype alignment rank, then ascending key name.
    let mut ordered: Vec<(&str, &PlannedSkeletonTensor)> =
        planned.iter().map(|(k, v)| (k.as_str(), v)).collect();
    ordered.sort_by(|(lk, lt), (rk, rt)| rt.dtype.cmp(&lt.dtype).then_with(|| lk.cmp(rk)));

    // Pass 1: Build JSON header (`__metadata__` + ordered tensor descriptors) & pad to 8-byte alignment.
    let mut header_buf = Vec::with_capacity(ordered.len() * 96 + 512);
    header_buf.extend_from_slice(b"{\"__metadata\":");
    // Exact key required by safetensors format is `"__metadata__"`:
    header_buf.clear();
    header_buf.extend_from_slice(b"{\"__metadata__\":");
    serde_json::to_writer(&mut header_buf, metadata).map_err(|e| {
        skel_io_err(
            output_safetensors_path,
            format!("serializing safetensors __metadata__: {e}"),
        )
    })?;

    let mut byte_cursor: usize = 0;
    for &(name, tensor) in &ordered {
        validate_tensor_byte_len(
            tensor.dtype,
            &tensor.shape,
            tensor.byte_len(),
            output_safetensors_path,
            name,
        )?;
        let next_cursor = byte_cursor.checked_add(tensor.byte_len()).ok_or_else(|| {
            skel_io_err(
                output_safetensors_path,
                format!("safetensors cumulative offset overflow at {name}"),
            )
        })?;
        header_buf.push(b',');
        serde_json::to_writer(&mut header_buf, name).map_err(|e| {
            skel_io_err(
                output_safetensors_path,
                format!("serializing tensor key {name}: {e}"),
            )
        })?;
        header_buf.extend_from_slice(b":{\"dtype\":");
        serde_json::to_writer(&mut header_buf, dtype_label(tensor.dtype)).map_err(|e| {
            skel_io_err(
                output_safetensors_path,
                format!("serializing dtype for {name}: {e}"),
            )
        })?;
        header_buf.extend_from_slice(b",\"shape\":");
        serde_json::to_writer(&mut header_buf, &tensor.shape).map_err(|e| {
            skel_io_err(
                output_safetensors_path,
                format!("serializing shape for {name}: {e}"),
            )
        })?;
        header_buf.extend_from_slice(b",\"data_offsets\":[");
        header_buf.extend_from_slice(byte_cursor.to_string().as_bytes());
        header_buf.push(b',');
        header_buf.extend_from_slice(next_cursor.to_string().as_bytes());
        header_buf.extend_from_slice(b"]}");
        byte_cursor = next_cursor;
    }
    header_buf.push(b'}');
    let pad = (8 - (header_buf.len() % 8)) % 8;
    header_buf.resize(header_buf.len() + pad, b' ');

    let mut tmp = AtomicSkeletonTempFile::create_for(output_safetensors_path)?;
    let raw_out = tmp.take_file();
    let mut writer = BufWriter::with_capacity(SKELETON_STREAM_CHUNK_BYTES, raw_out);
    writer
        .write_all(&(header_buf.len() as u64).to_le_bytes())
        .map_err(|e| {
            skel_io_err(
                output_safetensors_path,
                format!("writing safetensors header length: {e}"),
            )
        })?;
    writer.write_all(&header_buf).map_err(|e| {
        skel_io_err(
            output_safetensors_path,
            format!("writing safetensors JSON header: {e}"),
        )
    })?;
    drop(header_buf);

    // Pass 2: Stream each tensor slice in 256 KiB chunks (`< 4 MiB` peak RSS), sync_all(), and persist.
    let mut chunk_buf = vec![0u8; SKELETON_STREAM_CHUNK_BYTES];
    let mut cached_shard: Option<(PathBuf, File)> = None;

    for &(name, tensor) in &ordered {
        match &tensor.source {
            PlannedSkeletonTensorSource::InMemory(bytes) => {
                writer.write_all(bytes).map_err(|e| {
                    skel_io_err(
                        output_safetensors_path,
                        format!("streaming derived tensor {name}: {e}"),
                    )
                })?;
            }
            PlannedSkeletonTensorSource::ShardSlice {
                shard_path,
                byte_offset,
                byte_len,
            } => {
                let reuse_open = cached_shard
                    .as_ref()
                    .is_some_and(|(open_p, _)| open_p == shard_path);
                if !reuse_open {
                    let f = File::open(shard_path).map_err(|e| {
                        skel_io_err(shard_path, format!("opening shard for {name}: {e}"))
                    })?;
                    cached_shard = Some((shard_path.clone(), f));
                }
                let (_, shard_file) = cached_shard.as_mut().expect("cached shard open");
                shard_file
                    .seek(SeekFrom::Start(*byte_offset))
                    .map_err(|e| {
                        skel_io_err(
                            shard_path,
                            format!("seeking to {byte_offset} for {name}: {e}"),
                        )
                    })?;
                let mut remaining = *byte_len;
                while remaining > 0 {
                    let n = remaining.min(SKELETON_STREAM_CHUNK_BYTES);
                    shard_file.read_exact(&mut chunk_buf[..n]).map_err(|e| {
                        skel_io_err(
                            shard_path,
                            format!("reading {n} bytes for {name} at offset {byte_offset}: {e}"),
                        )
                    })?;
                    writer.write_all(&chunk_buf[..n]).map_err(|e| {
                        skel_io_err(
                            output_safetensors_path,
                            format!("writing {n} bytes for {name}: {e}"),
                        )
                    })?;
                    remaining -= n;
                }
            }
        }
    }

    let inner_file = writer.into_inner().map_err(|e| {
        skel_io_err(
            output_safetensors_path,
            format!("flushing skeleton BufWriter: {}", e.error()),
        )
    })?;
    tmp.persist(inner_file, output_safetensors_path)
}

/// Extract a compact `~60 MB` `inkling_skeleton.safetensors` shard from `checkpoint_dir`
/// via a `< 4 MiB` 2-pass header-first streaming writer (`256 KiB` chunks + atomic `fsync` & rename),
/// streaming only router, `RMSNorm`, `ShortConv`, `BlockAttnRes`/`MessageAttnRes`/`final_input`
/// query & norm tensors (+ `lm_head`/`embed_tokens` metadata) and skipping all `25 GB` MoE `experts` shards.
pub fn extract_inkling_skeleton(
    checkpoint_dir: &Path,
    output_safetensors_path: &Path,
) -> Result<SkeletonExtractionReceipt, InklingCompilerError> {
    let mut cfg = InklingCheckpointConfig::from_checkpoint_dir(checkpoint_dir).unwrap_or_default();
    let discovered = safetensors_surgeon::discover_checkpoint_shards(checkpoint_dir)
        .map_err(|e| skel_io_err(checkpoint_dir, e.to_string()))?;

    let mut headers_by_shard: BTreeMap<String, ParsedShardHeader> = BTreeMap::new();
    let mut owner_by_key: BTreeMap<String, (String, TensorInfo)> = BTreeMap::new();
    let mut skipped_cnt = 0usize;
    let mut expert_skipped_cnt = 0usize;
    let mut skipped_bytes = 0u64;

    let (layout_name, embed_key, lm_head_key) = if discovered.index_json.is_some() {
        let weight_map = &discovered.weight_map;
        if weight_map.is_empty() {
            return Err(skel_io_err(
                &checkpoint_dir.join("model.safetensors.index.json"),
                "empty weight_map in index",
            ));
        }
        let all_keys: BTreeSet<String> = weight_map.keys().cloned().collect();
        let (lname, e_k, u_k) = detect_vocab_layout_and_keys(&all_keys);
        let e_sc_k = format!("{e_k}_scale");
        let u_sc_k = format!("{u_k}_scale");

        let mut needed_shards = BTreeSet::new();
        for (raw_k, sname) in weight_map {
            let needed = canonicalize_skeleton_tensor_key(raw_k).is_some()
                || classify_cross_pass_query_key(raw_k).is_some()
                || raw_k == &e_k
                || raw_k == &u_k
                || raw_k == &e_sc_k
                || raw_k == &u_sc_k;
            if needed {
                needed_shards.insert(sname.clone());
            }
        }

        let mut all_shards = BTreeSet::new();
        for (raw_k, sname) in weight_map {
            all_shards.insert(sname.clone());
            if !needed_shards.contains(sname) {
                skipped_cnt += 1;
                if is_expert_tensor_key(raw_k) {
                    expert_skipped_cnt += 1;
                }
            }
        }
        for sname in &all_shards {
            if !needed_shards.contains(sname) {
                if let Ok(meta) = std::fs::metadata(checkpoint_dir.join(sname)) {
                    skipped_bytes += meta.len();
                }
            }
        }
        for sname in &needed_shards {
            let spath = checkpoint_dir.join(sname);
            let hdr = read_shard_header_only(&spath)?;
            for (k, info) in &hdr.tensors {
                owner_by_key.insert(k.clone(), (sname.clone(), info.clone()));
            }
            headers_by_shard.insert(sname.clone(), hdr);
        }
        (lname, e_k, u_k)
    } else {
        let sname = "model.safetensors";
        let spath = checkpoint_dir.join(sname);
        if !spath.is_file() {
            return Err(skel_io_err(
                checkpoint_dir,
                "neither model.safetensors.index.json nor model.safetensors found",
            ));
        }
        let hdr = read_shard_header_only(&spath)?;
        let mut all_keys = BTreeSet::new();
        for (k, info) in &hdr.tensors {
            all_keys.insert(k.clone());
            owner_by_key.insert(k.clone(), (sname.to_owned(), info.clone()));
        }
        headers_by_shard.insert(sname.to_owned(), hdr);
        detect_vocab_layout_and_keys(&all_keys)
    };

    #[allow(clippy::type_complexity)]
    let mut by_shard: BTreeMap<String, Vec<(String, String, TensorInfo)>> = BTreeMap::new();
    let mut cross_q_source: Option<(String, TensorInfo)> = None;
    let mut cross_kv_source: Option<(String, TensorInfo)> = None;

    for (raw_k, (sname, info)) in &owner_by_key {
        if let Some(canon_k) = canonicalize_skeleton_tensor_key(raw_k) {
            by_shard
                .entry(sname.clone())
                .or_default()
                .push((raw_k.clone(), canon_k, info.clone()));
        } else if let Some(half) = classify_cross_pass_query_key(raw_k) {
            match half {
                CrossPassQueryHalf::Queries => {
                    cross_q_source = Some((sname.clone(), info.clone()));
                }
                CrossPassQueryHalf::KvQueries => {
                    cross_kv_source = Some((sname.clone(), info.clone()));
                }
            }
        } else {
            skipped_cnt += 1;
            if is_expert_tensor_key(raw_k) {
                expert_skipped_cnt += 1;
            }
            skipped_bytes += (info.data_offsets.1 - info.data_offsets.0) as u64;
        }
    }

    let mut planned: BTreeMap<String, PlannedSkeletonTensor> = BTreeMap::new();
    for (sname, entries) in &by_shard {
        let spath = checkpoint_dir.join(sname);
        let data_start = headers_by_shard[sname].data_start;
        for (_, canon_k, info) in entries {
            if planned.contains_key(canon_k) {
                continue;
            }
            if info.data_offsets.1 < info.data_offsets.0 {
                return Err(skel_io_err(
                    &spath,
                    format!(
                        "invalid data_offsets {:?} on {canon_k}",
                        info.data_offsets
                    ),
                ));
            }
            let byte_len = info.data_offsets.1 - info.data_offsets.0;
            let abs_off = data_start + (info.data_offsets.0 as u64);
            if canon_k.ends_with(".mlp.gate.weight") && info.shape.len() == 2 {
                cfg.n_routed_experts = info.shape[0];
                cfg.hidden_size = info.shape[1];
            }
            let out_shape = if canon_k.ends_with(".conv1d.weight") && info.shape.len() == 2 {
                vec![info.shape[0], 1, info.shape[1]]
            } else {
                info.shape.clone()
            };
            validate_tensor_byte_len(info.dtype, &out_shape, byte_len, &spath, canon_k)?;
            planned.insert(
                canon_k.clone(),
                PlannedSkeletonTensor {
                    dtype: info.dtype,
                    shape: out_shape,
                    source: PlannedSkeletonTensorSource::ShardSlice {
                        shard_path: spath.clone(),
                        byte_offset: abs_off,
                        byte_len,
                    },
                },
            );
        }
    }

    if !planned.contains_key("model.message_input.query") {
        if let (Some((q_s, q_info)), Some((kv_s, kv_info))) = (&cross_q_source, &cross_kv_source) {
            let q_off = headers_by_shard[q_s].data_start + (q_info.data_offsets.0 as u64);
            let q_len = q_info.data_offsets.1 - q_info.data_offsets.0;
            let q_bytes = read_exact_span(&checkpoint_dir.join(q_s), q_off, q_len)?;

            let kv_off = headers_by_shard[kv_s].data_start + (kv_info.data_offsets.0 as u64);
            let kv_len = kv_info.data_offsets.1 - kv_info.data_offsets.0;
            let kv_bytes = read_exact_span(&checkpoint_dir.join(kv_s), kv_off, kv_len)?;

            let (m_dt, m_shape, m_bytes) =
                merge_tml_raw_message_queries(q_info, &q_bytes, kv_info, &kv_bytes, checkpoint_dir)?;
            planned.insert(
                "model.message_input.query".to_owned(),
                PlannedSkeletonTensor {
                    dtype: m_dt,
                    shape: m_shape,
                    source: PlannedSkeletonTensorSource::InMemory(m_bytes),
                },
            );
        }
    }

    let (embed_shape, embed_dtype) = owner_by_key
        .get(&embed_key)
        .map_or((Vec::new(), String::new()), |(_, info)| {
            (info.shape.clone(), dtype_label(info.dtype).to_owned())
        });
    let (mut lm_head_shape, lm_head_dtype) = owner_by_key
        .get(&lm_head_key)
        .map_or((Vec::new(), String::new()), |(_, info)| {
            (info.shape.clone(), dtype_label(info.dtype).to_owned())
        });
    if embed_shape.len() == 2 {
        cfg.hidden_size = embed_shape[1];
    }
    if lm_head_shape.len() == 2 && lm_head_shape[0] > cfg.unpadded_vocab_size {
        lm_head_shape[0] = cfg.unpadded_vocab_size;
    }

    // Extract compact special-token ISA slice (`<= 60` rows near `unpadded_vocab_size`, `< 600 KB`):
    if let Some((e_shard, e_info)) = owner_by_key.get(&embed_key) {
        if e_info.shape.len() == 2 {
            let v_rows = e_info.shape[0];
            let d = e_info.shape[1];
            let hi = if v_rows >= cfg.unpadded_vocab_size {
                cfg.unpadded_vocab_size.min(v_rows)
            } else {
                v_rows
            };
            let lo = if hi >= INKLING_UNPADDED_VOCAB_SIZE {
                199_998usize
            } else {
                hi.saturating_sub(60.min(hi))
            };
            if hi > lo {
                let ids_bytes: Vec<u8> = (lo..hi)
                    .flat_map(|tid| (tid as i32).to_le_bytes())
                    .collect();
                planned.insert(
                    "vocab.special_token_ids".to_owned(),
                    PlannedSkeletonTensor {
                        dtype: Dtype::I32,
                        shape: vec![hi - lo],
                        source: PlannedSkeletonTensorSource::InMemory(ids_bytes),
                    },
                );
                let elem_sz = e_info.dtype.bitsize() / 8;
                let row_bytes = d * elem_sz;
                let e_start = headers_by_shard[e_shard].data_start
                    + (e_info.data_offsets.0 as u64)
                    + ((lo * row_bytes) as u64);
                let e_raw = read_exact_span(
                    &checkpoint_dir.join(e_shard),
                    e_start,
                    (hi - lo) * row_bytes,
                )?;
                let e_scale_raw = if e_info.dtype == Dtype::F8_E4M3 && d.is_multiple_of(32) {
                    let esc_key = format!("{embed_key}_scale");
                    if let Some((esc_s, esc_i)) = owner_by_key.get(&esc_key) {
                        let sc_row_bytes = d / 32;
                        let sc_off = headers_by_shard[esc_s].data_start
                            + (esc_i.data_offsets.0 as u64)
                            + ((lo * sc_row_bytes) as u64);
                        Some(read_exact_span(
                            &checkpoint_dir.join(esc_s),
                            sc_off,
                            (hi - lo) * sc_row_bytes,
                        )?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let e_bf16 = convert_dense_rows_to_bf16_bytes(
                    &e_raw,
                    e_info.dtype,
                    e_scale_raw.as_deref(),
                    &checkpoint_dir.join(e_shard),
                    &embed_key,
                )?;
                planned.insert(
                    "vocab.special_embed_rows".to_owned(),
                    PlannedSkeletonTensor {
                        dtype: Dtype::BF16,
                        shape: vec![hi - lo, d],
                        source: PlannedSkeletonTensorSource::InMemory(e_bf16),
                    },
                );

                if let Some((u_shard, u_info)) = owner_by_key.get(&lm_head_key) {
                    if u_info.shape.len() == 2 && u_info.shape[0] >= hi && u_info.shape[1] == d {
                        let u_elem_sz = u_info.dtype.bitsize() / 8;
                        let u_row_bytes = d * u_elem_sz;
                        let u_start = headers_by_shard[u_shard].data_start
                            + (u_info.data_offsets.0 as u64)
                            + ((lo * u_row_bytes) as u64);
                        let u_raw = read_exact_span(
                            &checkpoint_dir.join(u_shard),
                            u_start,
                            (hi - lo) * u_row_bytes,
                        )?;
                        let u_scale_raw = if u_info.dtype == Dtype::F8_E4M3 && d.is_multiple_of(32) {
                            let usc_key = format!("{lm_head_key}_scale");
                            if let Some((usc_s, usc_i)) = owner_by_key.get(&usc_key) {
                                let sc_row_bytes = d / 32;
                                let sc_off = headers_by_shard[usc_s].data_start
                                    + (usc_i.data_offsets.0 as u64)
                                    + ((lo * sc_row_bytes) as u64);
                                Some(read_exact_span(
                                    &checkpoint_dir.join(usc_s),
                                    sc_off,
                                    (hi - lo) * sc_row_bytes,
                                )?)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let u_bf16 = convert_dense_rows_to_bf16_bytes(
                            &u_raw,
                            u_info.dtype,
                            u_scale_raw.as_deref(),
                            &checkpoint_dir.join(u_shard),
                            &lm_head_key,
                        )?;
                        planned.insert(
                            "vocab.special_lm_head_rows".to_owned(),
                            PlannedSkeletonTensor {
                                dtype: Dtype::BF16,
                                shape: vec![hi - lo, d],
                                source: PlannedSkeletonTensorSource::InMemory(u_bf16),
                            },
                        );
                    }
                }
            }

            // Extract canonical `< 128` lexical tint/starter slice (`vocab.lexical_*`):
            let lex_ids = select_canonical_lexical_token_ids(checkpoint_dir, v_rows, lo);
            if !lex_ids.is_empty() {
                let lex_ids_bytes: Vec<u8> = lex_ids
                    .iter()
                    .flat_map(|&tid| (tid as i32).to_le_bytes())
                    .collect();
                planned.insert(
                    "vocab.lexical_token_ids".to_owned(),
                    PlannedSkeletonTensor {
                        dtype: Dtype::I32,
                        shape: vec![lex_ids.len()],
                        source: PlannedSkeletonTensorSource::InMemory(lex_ids_bytes),
                    },
                );
                let lex_e_bf16 = read_sparse_rows_as_bf16_bytes(
                    checkpoint_dir,
                    &headers_by_shard,
                    &owner_by_key,
                    &embed_key,
                    e_shard,
                    e_info,
                    d,
                    &lex_ids,
                )?;
                planned.insert(
                    "vocab.lexical_embed_rows".to_owned(),
                    PlannedSkeletonTensor {
                        dtype: Dtype::BF16,
                        shape: vec![lex_ids.len(), d],
                        source: PlannedSkeletonTensorSource::InMemory(lex_e_bf16),
                    },
                );
                if let Some((u_shard, u_info)) = owner_by_key.get(&lm_head_key) {
                    let max_lex = lex_ids.iter().copied().max().unwrap_or(0) as usize;
                    if u_info.shape.len() == 2
                        && u_info.shape[0] > max_lex
                        && u_info.shape[1] == d
                    {
                        let lex_u_bf16 = read_sparse_rows_as_bf16_bytes(
                            checkpoint_dir,
                            &headers_by_shard,
                            &owner_by_key,
                            &lm_head_key,
                            u_shard,
                            u_info,
                            d,
                            &lex_ids,
                        )?;
                        planned.insert(
                            "vocab.lexical_lm_head_rows".to_owned(),
                            PlannedSkeletonTensor {
                                dtype: Dtype::BF16,
                                shape: vec![lex_ids.len(), d],
                                source: PlannedSkeletonTensorSource::InMemory(lex_u_bf16),
                            },
                        );
                    }
                }
            }
        }
    }

    if planned.is_empty() {
        return Err(skel_io_err(
            checkpoint_dir,
            "zero Inkling2Loop skeleton tensors discovered in checkpoint",
        ));
    }
    if !planned.contains_key("model.embed_tokens.embed_norm.weight") && cfg.hidden_size > 0 {
        let unit_bf16: Vec<u8> = std::iter::repeat_n(bf16::ONE.to_le_bytes(), cfg.hidden_size)
            .flatten()
            .collect();
        planned.insert(
            "model.embed_tokens.embed_norm.weight".to_owned(),
            PlannedSkeletonTensor {
                dtype: Dtype::BF16,
                shape: vec![cfg.hidden_size],
                source: PlannedSkeletonTensorSource::InMemory(unit_bf16),
            },
        );
    }

    let vocab_metadata = SkeletonVocabMetadata {
        source_key_layout: layout_name,
        embed_key,
        embed_shape,
        embed_dtype,
        lm_head_key,
        lm_head_shape,
        lm_head_dtype,
        unpadded_vocab_size: cfg.unpadded_vocab_size,
    };

    let cfg_json = serde_json::to_string(&cfg)
        .map_err(|e| skel_io_err(output_safetensors_path, format!("serializing config: {e}")))?;
    let vocab_json = serde_json::to_string(&vocab_metadata).map_err(|e| {
        skel_io_err(
            output_safetensors_path,
            format!("serializing vocab_metadata: {e}"),
        )
    })?;

    let mut meta_map = BTreeMap::new();
    meta_map.insert(
        "schema_version".to_owned(),
        PORTIA_INKLING_SKELETON_SCHEMA_V1.to_owned(),
    );
    meta_map.insert("config_json".to_owned(), cfg_json);
    meta_map.insert("vocab_metadata_json".to_owned(), vocab_json);

    stream_planned_skeleton_safetensors(&planned, &meta_map, output_safetensors_path)?;

    let skeleton_bytes = std::fs::metadata(output_safetensors_path)
        .map_err(|e| skel_io_err(output_safetensors_path, format!("stat output: {e}")))?
        .len();
    let num_router_layers = planned
        .keys()
        .filter(|k| k.ends_with(".mlp.gate.weight"))
        .count();
    let num_shortconv_kernels = planned
        .keys()
        .filter(|k| {
            k.ends_with(".post_attention_convolution.conv1d.weight")
                || k.ends_with(".post_mlp_convolution.conv1d.weight")
        })
        .count();

    Ok(SkeletonExtractionReceipt {
        output_path: output_safetensors_path.to_path_buf(),
        tensors_extracted: planned.len(),
        tensors_skipped: skipped_cnt,
        expert_tensors_skipped: expert_skipped_cnt,
        skeleton_bytes,
        skipped_bytes,
        hidden_size: cfg.hidden_size,
        num_layers: cfg.num_hidden_layers,
        num_router_layers,
        num_shortconv_kernels,
        vocab_metadata,
    })
}

fn decode_tensor_f64(
    view: &TensorView<'_>,
    context: &'static str,
) -> Result<(Vec<usize>, Vec<f64>), InklingCompilerError> {
    let raw = view.data();
    let vals: Vec<f64> = match view.dtype() {
        Dtype::F64 => raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().expect("8B")))
            .collect(),
        Dtype::F32 => raw
            .chunks_exact(4)
            .map(|c| f64::from(f32::from_le_bytes(c.try_into().expect("4B"))))
            .collect(),
        Dtype::BF16 => raw
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f64())
            .collect(),
        Dtype::F16 => raw
            .chunks_exact(2)
            .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f64())
            .collect(),
        Dtype::F8_E4M3 => raw
            .iter()
            .map(|&b| f64::from(safetensors_surgeon::decode_f8_e4m3fn(b)))
            .collect(),
        other => {
            return Err(InklingCompilerError::InvalidSpec {
                context,
                reason: format!("unsupported floating-point dtype {other:?}"),
            });
        }
    };
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(InklingCompilerError::NonFinite { context });
    }
    Ok((view.shape().to_vec(), vals))
}

fn decode_i32_token_ids(
    view: &TensorView<'_>,
    context: &'static str,
) -> Result<Vec<u32>, InklingCompilerError> {
    if view.dtype() != Dtype::I32 || view.shape().len() != 1 {
        return Err(InklingCompilerError::InvalidSpec {
            context,
            reason: format!(
                "expected 1D I32 token_ids tensor, got {:?} {:?}",
                view.dtype(),
                view.shape()
            ),
        });
    }
    let mut out = Vec::with_capacity(view.shape()[0]);
    for chunk in view.data().chunks_exact(4) {
        let v = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if v < 0 {
            return Err(InklingCompilerError::InvalidSpec {
                context,
                reason: format!("negative token_id {v}"),
            });
        }
        out.push(v as u32);
    }
    Ok(out)
}

/// Hydrated `Inkling2Loop` skeleton loaded via zero-copy `safetensors` `mmap` for `< 0.2s` CPU surgery simulation.
#[derive(Debug, Clone)]
pub struct HydratedInklingSkeleton {
    pub config: InklingCheckpointConfig,
    pub topology: RecurrentLoopTopology,
    pub reader_query_bank: InklingReaderQueryBank,
    pub post_attn_sconv: BTreeMap<usize, ShortConvWeights>,
    pub post_mlp_sconv: BTreeMap<usize, ShortConvWeights>,
    pub routers: BTreeMap<usize, (StateMatrix, Vec<f64>)>,
    pub final_norm_weight: Vec<f64>,
    pub final_input_norm_weight: Option<Vec<f64>>,
    pub embed_norm_weight: Vec<f64>,
    pub post_attn_norm_weights: BTreeMap<usize, Vec<f64>>,
    pub vocab_metadata: SkeletonVocabMetadata,
    pub special_token_ids: Vec<u32>,
    pub special_embed_rows: Option<StateMatrix>,
    pub special_lm_head_rows: Option<StateMatrix>,
    pub lexical_token_ids: Vec<u32>,
    pub lexical_embed_rows: Option<StateMatrix>,
    pub lexical_lm_head_rows: Option<StateMatrix>,
    pub l23_sink_proj: Option<StateMatrix>,
    pub l23_o_gate_proj: Option<StateMatrix>,
}

impl HydratedInklingSkeleton {
    /// Mmap-open `inkling_skeleton.safetensors`, validate `schema_version == "portia-inkling-skeleton-v1"`,
    /// and hydrate `InklingReaderQueryBank`, all `48` `ShortConvWeights`, all `24` `TopKRouter` tables,
    /// `embed_norm.weight`, and sparse `vocab.{special,lexical}_*` rows in `fp64`.
    pub fn from_safetensors_path(skeleton_path: &Path) -> Result<Self, InklingCompilerError> {
        let file = File::open(skeleton_path)
            .map_err(|e| skel_io_err(skeleton_path, format!("opening skeleton: {e}")))?;
        // SAFETY: Read-only file mapping of an immutable `.safetensors` skeleton file; `st` borrows `mmap` strictly within this scope.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| skel_io_err(skeleton_path, format!("mmap skeleton: {e}")))?;

        let (_, hdr_meta) = SafeTensors::read_metadata(&mmap)
            .map_err(|e| skel_io_err(skeleton_path, format!("reading skeleton metadata: {e}")))?;
        let st = SafeTensors::deserialize(&mmap)
            .map_err(|e| skel_io_err(skeleton_path, format!("deserializing skeleton: {e}")))?;

        let meta_map = hdr_meta.metadata().as_ref();
        match meta_map.and_then(|m| m.get("schema_version")).map(String::as_str) {
            Some(PORTIA_INKLING_SKELETON_SCHEMA_V1) => {}
            other => {
                return Err(skel_io_err(
                    skeleton_path,
                    format!(
                        "invalid or missing skeleton schema_version {other:?} (expected {PORTIA_INKLING_SKELETON_SCHEMA_V1:?})"
                    ),
                ));
            }
        }
        let mut config = if let Some(cfg_str) = meta_map.and_then(|m| m.get("config_json")) {
            serde_json::from_str::<InklingCheckpointConfig>(cfg_str).map_err(|e| {
                skel_io_err(skeleton_path, format!("parsing skeleton config_json: {e}"))
            })?
        } else {
            InklingCheckpointConfig::default()
        };
        let vocab_metadata =
            if let Some(vm_str) = meta_map.and_then(|m| m.get("vocab_metadata_json")) {
                serde_json::from_str::<SkeletonVocabMetadata>(vm_str).map_err(|e| {
                    skel_io_err(
                        skeleton_path,
                        format!("parsing skeleton vocab_metadata_json: {e}"),
                    )
                })?
            } else {
                SkeletonVocabMetadata::default()
            };

        let mut canonical_views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        for (raw_name, view) in st.tensors() {
            if let Some(canon) = canonicalize_skeleton_tensor_key(&raw_name) {
                canonical_views.entry(canon).or_insert(view);
            }
        }

        let fin_q_view = canonical_views
            .get("model.final_input.query")
            .ok_or_else(|| skel_io_err(skeleton_path, "missing model.final_input.query"))?;
        let (fin_shape, fin_vals) =
            decode_tensor_f64(fin_q_view, "HydratedInklingSkeleton::final_input_query")?;
        let d = match fin_shape.as_slice() {
            [d_len] => *d_len,
            [1, d_len] => *d_len,
            other => {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "HydratedInklingSkeleton::final_input_query",
                    reason: format!("expected [d] or [1, d], got {other:?}"),
                });
            }
        };
        config.hidden_size = d;
        let topology = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
        let total_layers = topology.total_physical_layers();
        config.num_hidden_layers = total_layers;

        let final_input_query =
            StateMatrix::try_new("skeleton::final_input_query", 1, d, fin_vals)?;

        let mut attention_input_queries = BTreeMap::new();
        let mut mlp_input_queries = BTreeMap::new();
        let mut post_attn_sconv = BTreeMap::new();
        let mut post_mlp_sconv = BTreeMap::new();
        let mut routers = BTreeMap::new();
        let mut post_attn_norm_weights = BTreeMap::new();

        for l in 0..total_layers {
            if l > 0 {
                let aq_key = format!("model.layers.{l}.attention_input.query");
                let aq_view = canonical_views
                    .get(&aq_key)
                    .ok_or_else(|| skel_io_err(skeleton_path, format!("missing {aq_key}")))?;
                let (aq_shape, aq_vals) =
                    decode_tensor_f64(aq_view, "HydratedInklingSkeleton::attention_input_query")?;
                let q_rows = match aq_shape.as_slice() {
                    [cols] if *cols == d => 1usize,
                    [rows, cols] if *cols == d => *rows,
                    other => {
                        return Err(InklingCompilerError::InvalidSpec {
                            context: "HydratedInklingSkeleton::attention_input_query",
                            reason: format!("{aq_key} shape {other:?} incompatible with d={d}"),
                        });
                    }
                };
                attention_input_queries.insert(
                    l,
                    StateMatrix::try_new("skeleton::attention_input_query", q_rows, d, aq_vals)?,
                );
            }

            let mq_key = format!("model.layers.{l}.mlp_input.query");
            let mq_view = canonical_views
                .get(&mq_key)
                .ok_or_else(|| skel_io_err(skeleton_path, format!("missing {mq_key}")))?;
            let (mq_shape, mq_vals) =
                decode_tensor_f64(mq_view, "HydratedInklingSkeleton::mlp_input_query")?;
            match mq_shape.as_slice() {
                [cols] if *cols == d => {}
                [1, cols] if *cols == d => {}
                other => {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "HydratedInklingSkeleton::mlp_input_query",
                        reason: format!("{mq_key} shape {other:?} incompatible with d={d}"),
                    });
                }
            }
            mlp_input_queries.insert(
                l,
                StateMatrix::try_new("skeleton::mlp_input_query", 1, d, mq_vals)?,
            );

            // Hydrate both `post_attention_convolution` and `post_mlp_convolution` (`48` total):
            let pa_sc_key = format!("model.layers.{l}.post_attention_convolution.conv1d.weight");
            if let Some(pa_view) = canonical_views.get(&pa_sc_key) {
                let (sc_shape, sc_vals) =
                    decode_tensor_f64(pa_view, "HydratedInklingSkeleton::post_attn_sconv")?;
                if sc_vals.len() != d * SCONV_KERNEL_SIZE {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "HydratedInklingSkeleton::post_attn_sconv",
                        expected: d * SCONV_KERNEL_SIZE,
                        actual: sc_vals.len(),
                    });
                }
                let _ = sc_shape;
                let kmat =
                    StateMatrix::try_new("skeleton::post_attn_sconv", d, SCONV_KERNEL_SIZE, sc_vals)?;
                post_attn_sconv.insert(l, ShortConvWeights::from_kernel_d_by_4(&kmat)?);
            }

            let pm_sc_key = format!("model.layers.{l}.post_mlp_convolution.conv1d.weight");
            let pm_view = canonical_views
                .get(&pm_sc_key)
                .ok_or_else(|| skel_io_err(skeleton_path, format!("missing {pm_sc_key}")))?;
            let (_, pm_vals) =
                decode_tensor_f64(pm_view, "HydratedInklingSkeleton::post_mlp_sconv")?;
            if pm_vals.len() != d * SCONV_KERNEL_SIZE {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "HydratedInklingSkeleton::post_mlp_sconv",
                    expected: d * SCONV_KERNEL_SIZE,
                    actual: pm_vals.len(),
                });
            }
            let pm_mat =
                StateMatrix::try_new("skeleton::post_mlp_sconv", d, SCONV_KERNEL_SIZE, pm_vals)?;
            post_mlp_sconv.insert(l, ShortConvWeights::from_kernel_d_by_4(&pm_mat)?);

            // Hydrate router `(mlp.gate.weight, e_score_correction_bias)`:
            let rw_key = format!("model.layers.{l}.mlp.gate.weight");
            let rb_key = format!("model.layers.{l}.mlp.gate.e_score_correction_bias");
            let rw_view = canonical_views
                .get(&rw_key)
                .ok_or_else(|| skel_io_err(skeleton_path, format!("missing {rw_key}")))?;
            let rb_view = canonical_views
                .get(&rb_key)
                .ok_or_else(|| skel_io_err(skeleton_path, format!("missing {rb_key}")))?;
            let (rw_shape, rw_vals) =
                decode_tensor_f64(rw_view, "HydratedInklingSkeleton::router_weight")?;
            let (rb_shape, rb_vals) =
                decode_tensor_f64(rb_view, "HydratedInklingSkeleton::router_bias")?;
            let [e_cnt, rw_cols] = rw_shape.as_slice() else {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "HydratedInklingSkeleton::router_weight",
                    reason: format!("{rw_key} expected 2D [E, d], got {rw_shape:?}"),
                });
            };
            if *rw_cols != d || rb_shape.as_slice() != [*e_cnt] {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "HydratedInklingSkeleton::router",
                    expected: *e_cnt * d,
                    actual: rb_vals.len() * *rw_cols,
                });
            }
            config.n_routed_experts = *e_cnt;
            if config.top_k_experts > *e_cnt {
                config.top_k_experts = (*e_cnt).clamp(1, 2);
            }
            let rw_mat = StateMatrix::try_new("skeleton::router_weight", *e_cnt, d, rw_vals)?;
            routers.insert(l, (rw_mat, rb_vals));

            let pan_key = format!("model.layers.{l}.post_attention_layernorm.weight");
            if let Some(pan_view) = canonical_views.get(&pan_key) {
                let (_, pan_vals) =
                    decode_tensor_f64(pan_view, "HydratedInklingSkeleton::post_attn_norm")?;
                if pan_vals.len() == d {
                    post_attn_norm_weights.insert(l, pan_vals);
                }
            }
        }

        let message_input_queries =
            if let Some(mq_view) = canonical_views.get("model.message_input.query") {
                let (m_shape, m_vals) =
                    decode_tensor_f64(mq_view, "HydratedInklingSkeleton::message_input_query")?;
                if m_shape.last().copied() != Some(d) || m_vals.is_empty() {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "HydratedInklingSkeleton::message_input_query",
                        expected: d,
                        actual: m_shape.last().copied().unwrap_or(0),
                    });
                }
                let q_rows = m_vals.len() / d;
                Some(StateMatrix::try_new(
                    "skeleton::message_input_query",
                    q_rows,
                    d,
                    m_vals,
                )?)
            } else {
                None
            };

        let final_norm_weight = if let Some(fn_view) = canonical_views.get("model.norm.weight") {
            let (_, fn_vals) = decode_tensor_f64(fn_view, "HydratedInklingSkeleton::final_norm")?;
            if fn_vals.len() != d {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "HydratedInklingSkeleton::final_norm",
                    expected: d,
                    actual: fn_vals.len(),
                });
            }
            fn_vals
        } else {
            vec![1.0_f64; d]
        };

        let final_input_norm_weight =
            if let Some(fin_norm_view) = canonical_views.get("model.final_input.norm.weight") {
                let (_, fin_norm_vals) = decode_tensor_f64(
                    fin_norm_view,
                    "HydratedInklingSkeleton::final_input_norm",
                )?;
                if fin_norm_vals.len() != d {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "HydratedInklingSkeleton::final_input_norm",
                        expected: d,
                        actual: fin_norm_vals.len(),
                    });
                }
                Some(fin_norm_vals)
            } else {
                None
            };

        let embed_norm_weight =
            if let Some(en_view) = canonical_views.get("model.embed_tokens.embed_norm.weight") {
                let (_, en_vals) =
                    decode_tensor_f64(en_view, "HydratedInklingSkeleton::embed_norm")?;
                if en_vals.len() != d {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "HydratedInklingSkeleton::embed_norm",
                        expected: d,
                        actual: en_vals.len(),
                    });
                }
                en_vals
            } else {
                vec![1.0_f64; d]
            };

        type HydratedVocabSlice = (Vec<u32>, Option<StateMatrix>, Option<StateMatrix>);
        let load_vocab_slice = |ids_k: &str,
                                emb_k: &str,
                                lm_k: &str,
                                ctx: &'static str|
         -> Result<HydratedVocabSlice, InklingCompilerError> {
            let Ok(ids_view) = st.tensor(ids_k) else {
                return Ok((Vec::new(), None, None));
            };
            let ids = decode_i32_token_ids(&ids_view, ctx)?;
            let emb_mat = if let Ok(ev) = st.tensor(emb_k) {
                let (sh, vals) = decode_tensor_f64(&ev, ctx)?;
                if sh.as_slice() != [ids.len(), d] {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: ctx,
                        expected: ids.len() * d,
                        actual: vals.len(),
                    });
                }
                Some(StateMatrix::try_new(ctx, ids.len(), d, vals)?)
            } else {
                None
            };
            let lm_mat = if let Ok(uv) = st.tensor(lm_k) {
                let (sh, vals) = decode_tensor_f64(&uv, ctx)?;
                if sh.as_slice() != [ids.len(), d] {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: ctx,
                        expected: ids.len() * d,
                        actual: vals.len(),
                    });
                }
                Some(StateMatrix::try_new(ctx, ids.len(), d, vals)?)
            } else {
                None
            };
            Ok((ids, emb_mat, lm_mat))
        };

        let (special_token_ids, special_embed_rows, special_lm_head_rows) = load_vocab_slice(
            "vocab.special_token_ids",
            "vocab.special_embed_rows",
            "vocab.special_lm_head_rows",
            "HydratedInklingSkeleton::vocab_special",
        )?;
        let (lexical_token_ids, lexical_embed_rows, lexical_lm_head_rows) = load_vocab_slice(
            "vocab.lexical_token_ids",
            "vocab.lexical_embed_rows",
            "vocab.lexical_lm_head_rows",
            "HydratedInklingSkeleton::vocab_lexical",
        )?;

        let load_opt_2d =
            |canon_key: &str, ctx: &'static str| -> Result<Option<StateMatrix>, InklingCompilerError> {
                let Some(v) = canonical_views.get(canon_key) else {
                    return Ok(None);
                };
                let (sh, vals) = decode_tensor_f64(v, ctx)?;
                let [rows, cols] = sh.as_slice() else {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: ctx,
                        reason: format!("expected 2D [rows, d], got {sh:?}"),
                    });
                };
                if *cols != d {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: ctx,
                        expected: d,
                        actual: *cols,
                    });
                }
                Ok(Some(StateMatrix::try_new(ctx, *rows, d, vals)?))
            };
        let l23_sink_proj = load_opt_2d(
            "model.layers.23.self_attn.sink_proj.weight",
            "HydratedInklingSkeleton::l23_sink_proj",
        )?;
        let l23_o_gate_proj = load_opt_2d(
            "model.layers.23.self_attn.o_proj.gate_proj.weight",
            "HydratedInklingSkeleton::l23_o_gate_proj",
        )?;

        let reader_query_bank = InklingReaderQueryBank::try_new(
            topology,
            d,
            attention_input_queries,
            mlp_input_queries,
            final_input_query,
            message_input_queries,
        )?;

        Ok(Self {
            config,
            topology,
            reader_query_bank,
            post_attn_sconv,
            post_mlp_sconv,
            routers,
            final_norm_weight,
            final_input_norm_weight,
            embed_norm_weight,
            post_attn_norm_weights,
            vocab_metadata,
            special_token_ids,
            special_embed_rows,
            special_lm_head_rows,
            lexical_token_ids,
            lexical_embed_rows,
            lexical_lm_head_rows,
            l23_sink_proj,
            l23_o_gate_proj,
        })
    }

    /// Assemble sparse `embed.weight` rows (`lexical` + `special`) keyed by `token_id`.
    #[must_use]
    pub fn sparse_embed_rows(&self) -> BTreeMap<u32, Vec<f64>> {
        let mut map = BTreeMap::new();
        if let Some(ref lex) = self.lexical_embed_rows {
            for (i, &tid) in self.lexical_token_ids.iter().enumerate() {
                if i < lex.nrows() {
                    map.insert(tid, lex.row(i).to_vec());
                }
            }
        }
        if let Some(ref spec) = self.special_embed_rows {
            for (i, &tid) in self.special_token_ids.iter().enumerate() {
                if i < spec.nrows() {
                    map.insert(tid, spec.row(i).to_vec());
                }
            }
        }
        map
    }

    /// Assemble sparse `unembed.weight` / `lm_head.weight` rows (`lexical` + `special`) keyed by `token_id`.
    #[must_use]
    pub fn sparse_unembed_rows(&self) -> BTreeMap<u32, Vec<f64>> {
        let mut map = BTreeMap::new();
        if let Some(ref lex) = self.lexical_lm_head_rows {
            for (i, &tid) in self.lexical_token_ids.iter().enumerate() {
                if i < lex.nrows() {
                    map.insert(tid, lex.row(i).to_vec());
                }
            }
        }
        if let Some(ref spec) = self.special_lm_head_rows {
            for (i, &tid) in self.special_token_ids.iter().enumerate() {
                if i < spec.nrows() {
                    map.insert(tid, spec.row(i).to_vec());
                }
            }
        }
        map
    }

    /// Deterministic fallback tint token IDs per `ExoChannel` drawn from `lexical_token_ids`.
    #[must_use]
    pub fn default_tint_ids_by_channel(&self) -> BTreeMap<ExoChannel, Vec<u32>> {
        let pool: &[u32] = if !self.lexical_token_ids.is_empty() {
            &self.lexical_token_ids
        } else {
            &self.special_token_ids
        };
        let mut out = BTreeMap::new();
        if pool.is_empty() {
            return out;
        }
        for (idx, ch) in ExoChannel::ALL.into_iter().enumerate() {
            let a = pool[(2 * idx) % pool.len()];
            let b = pool[(2 * idx + 1) % pool.len()];
            out.insert(ch, if a == b { vec![a] } else { vec![a, b] });
        }
        out
    }

    /// Deterministic fallback tint token IDs per `ExoRoleEnvelope` drawn from `lexical_token_ids`.
    #[must_use]
    pub fn default_tint_ids_by_role(&self) -> BTreeMap<ExoRoleEnvelope, Vec<u32>> {
        let pool: &[u32] = if !self.lexical_token_ids.is_empty() {
            &self.lexical_token_ids
        } else {
            &self.special_token_ids
        };
        let mut out = BTreeMap::new();
        if pool.is_empty() {
            return out;
        }
        for (idx, role) in ExoRoleEnvelope::ALL.into_iter().enumerate() {
            let t = pool[(pool.len().saturating_sub(1 + idx)) % pool.len()];
            out.insert(role, vec![t]);
        }
        out
    }
}

/// Single surgical subunit / alcove input audited by [`simulate_surgery_against_skeleton`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkeletonSiteAuditSpec {
    pub label: String,
    pub site: LoopSiteCoord,
    #[serde(default)]
    pub replaced_expert_index: Option<usize>,
    #[serde(default)]
    pub router_row: Option<Vec<f64>>,
    #[serde(default)]
    pub router_bias: Option<f64>,
    pub w_gate: Vec<f64>,
    pub w_up: Vec<f64>,
    pub w_down: Vec<f64>,
    #[serde(default)]
    pub post_conv_calibrated: bool,
    #[serde(default)]
    pub include_cross_loop_messages: bool,
    #[serde(default)]
    pub x_pos_rows: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    pub x_bg_rows: Option<Vec<Vec<f64>>>,
}

const fn default_nullspace_tol() -> f64 {
    DEFAULT_SKELETON_NULLSPACE_TOL
}

const fn default_eps_bg() -> f64 {
    0.005
}

/// Complete offline CPU surgery verification input consumed by [`simulate_surgery_against_skeleton`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkeletonSurgerySpec {
    pub sites: Vec<SkeletonSiteAuditSpec>,
    #[serde(default = "default_nullspace_tol")]
    pub nullspace_tol: f64,
    #[serde(default = "default_eps_bg")]
    pub eps_bg: f64,
    #[serde(default)]
    pub top_k_override: Option<usize>,
}

impl SkeletonSurgerySpec {
    /// Lower native MoE `InklingDormantAlcoveSpec` entries into a [`SkeletonSurgerySpec`].
    pub fn from_dormant_alcoves(
        alcoves: &[InklingDormantAlcoveSpec],
        nullspace_tol: f64,
    ) -> Result<Self, InklingCompilerError> {
        let mut sites = Vec::with_capacity(alcoves.len());
        for a in alcoves {
            let site = LoopSiteCoord::new(LayerIndex::new(a.layer_index.get()), VisitIndex::new(0));
            let r_row: Vec<f64> = a.router_row.iter().map(|&v| f64::from(v)).collect();
            let r_bias = f64::from(a.router_bias);
            match &a.payload {
                InklingAlcovePayload::SingleSlot {
                    w_gate,
                    w_up,
                    w_down,
                } => {
                    sites.push(SkeletonSiteAuditSpec {
                        label: format!("L{}.e{}", a.layer_index, a.expert_index),
                        site,
                        replaced_expert_index: Some(a.expert_index.as_usize()),
                        router_row: Some(r_row),
                        router_bias: Some(r_bias),
                        w_gate: w_gate.iter().map(|&v| f64::from(v)).collect(),
                        w_up: w_up.iter().map(|&v| f64::from(v)).collect(),
                        w_down: w_down.iter().map(|&v| f64::from(v)).collect(),
                        post_conv_calibrated: false,
                        include_cross_loop_messages: false,
                        x_pos_rows: None,
                        x_bg_rows: None,
                    });
                }
                InklingAlcovePayload::MultiSlice {
                    active_slices,
                    w_gate,
                    w_up,
                    w_down,
                } => {
                    let s_cnt = active_slices.get();
                    if s_cnt == 0 || !w_gate.len().is_multiple_of(s_cnt) {
                        return Err(InklingCompilerError::InvalidSpec {
                            context: "SkeletonSurgerySpec::from_dormant_alcoves",
                            reason: "invalid MultiSlice buffer length".to_owned(),
                        });
                    }
                    let d = w_gate.len() / s_cnt;
                    for s in 0..s_cnt {
                        let wg_s: Vec<f64> = w_gate[s * d..(s + 1) * d]
                            .iter()
                            .map(|&v| f64::from(v))
                            .collect();
                        let wu_s: Vec<f64> = w_up[s * d..(s + 1) * d]
                            .iter()
                            .map(|&v| f64::from(v))
                            .collect();
                        let wd_s: Vec<f64> = (0..d)
                            .map(|r| f64::from(w_down[r * s_cnt + s]))
                            .collect();
                        sites.push(SkeletonSiteAuditSpec {
                            label: format!("L{}.e{}[{}]", a.layer_index, a.expert_index, s),
                            site,
                            replaced_expert_index: Some(a.expert_index.as_usize()),
                            router_row: Some(r_row.clone()),
                            router_bias: Some(r_bias),
                            w_gate: wg_s,
                            w_up: wu_s,
                            w_down: wd_s,
                            post_conv_calibrated: false,
                            include_cross_loop_messages: false,
                            x_pos_rows: None,
                            x_bg_rows: None,
                        });
                    }
                }
            }
        }
        Ok(Self {
            sites,
            nullspace_tol,
            eps_bg: default_eps_bg(),
            top_k_override: None,
        })
    }

    /// Lower a `WireSiteCartridgeManifestJson` into a [`SkeletonSurgerySpec`].
    pub fn from_wire_site_manifest(
        manifest: &WireSiteCartridgeManifestJson,
        nullspace_tol: f64,
    ) -> Result<Self, InklingCompilerError> {
        let mut sites = Vec::new();
        for (bank_key, smap) in &manifest.banks {
            for (&site, entries) in smap {
                for entry in entries {
                    let span = entry.w_gate.len();
                    for s in 0..span {
                        let wg_s: Vec<f64> =
                            entry.w_gate[s].iter().map(|&v| f64::from(v)).collect();
                        let wu_s: Vec<f64> =
                            entry.w_up[s].iter().map(|&v| f64::from(v)).collect();
                        let wd_s: Vec<f64> =
                            entry.w_down.iter().map(|row| f64::from(row[s])).collect();
                        let r_row = entry
                            .router_weights
                            .as_ref()
                            .map(|rw| rw[s].iter().map(|&v| f64::from(v)).collect());
                        let r_bias = entry
                            .router_biases
                            .as_ref()
                            .map(|rb| f64::from(rb[s]));
                        sites.push(SkeletonSiteAuditSpec {
                            label: format!("{}:{site}[slot={}]", bank_key.0.wire_key(), entry.slot_lo + s),
                            site,
                            replaced_expert_index: None,
                            router_row: r_row,
                            router_bias: r_bias,
                            w_gate: wg_s,
                            w_up: wu_s,
                            w_down: wd_s,
                            post_conv_calibrated: entry.post_conv_calibrated,
                            include_cross_loop_messages: false,
                            x_pos_rows: None,
                            x_bg_rows: None,
                        });
                    }
                }
            }
        }
        Ok(Self {
            sites,
            nullspace_tol,
            eps_bg: default_eps_bg(),
            top_k_override: None,
        })
    }

    /// Lower an [`super::InklingCheckpointExportPlan`] (`128 -> 128 + K` static `.safetensors` MoE slots)
    /// into a [`SkeletonSurgerySpec`].
    pub fn from_export_plan(
        plan: &super::InklingCheckpointExportPlan,
        nullspace_tol: f64,
    ) -> Result<Self, InklingCompilerError> {
        let mut sites = Vec::new();
        for exp in &plan.appended_experts {
            let site = LoopSiteCoord::new(exp.layer_idx, VisitIndex::new(0));
            let r_row: Vec<f64> = exp.router_weight.iter().map(|&v| f64::from(v)).collect();
            let r_bias = f64::from(exp.router_bias);
            for slot in &exp.slots {
                sites.push(SkeletonSiteAuditSpec {
                    label: format!("{}:{}", exp.expert_id, slot.slot_id),
                    site,
                    replaced_expert_index: None,
                    router_row: Some(r_row.clone()),
                    router_bias: Some(r_bias),
                    w_gate: slot.w_gate.iter().map(|&v| f64::from(v)).collect(),
                    w_up: slot.w_up.iter().map(|&v| f64::from(v)).collect(),
                    w_down: slot.w_down.iter().map(|&v| f64::from(v)).collect(),
                    post_conv_calibrated: slot.post_conv_calibrated,
                    include_cross_loop_messages: false,
                    x_pos_rows: None,
                    x_bg_rows: None,
                });
            }
        }
        Ok(Self {
            sites,
            nullspace_tol,
            eps_bg: default_eps_bg(),
            top_k_override: None,
        })
    }
}

/// Per-site offline CPU verification metrics emitted by [`simulate_surgery_against_skeleton`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkeletonSiteAuditReport {
    pub label: String,
    pub site: LoopSiteCoord,
    pub causal_reader_count: usize,
    pub max_causal_reader_abs_cos: f64,
    pub max_causal_reader_abs_dot: f64,
    pub max_outlier_coord_abs: f64,
    pub causal_nullspace_passed: bool,
    pub sconv_min_abs_cursor_gain: f64,
    pub sconv_effective_step_l2: f64,
    pub sconv_wake_lag_norms: [f64; 3],
    pub sconv_wake_l2_bound: f64,
    pub sconv_precomp_passed: bool,
    pub router_bias_audit: Option<RouterBiasAudit>,
    pub pos_top_k_entry_rate: Option<f64>,
    pub bg_top_k_entry_rate: Option<f64>,
    pub min_pos_top_k_margin: Option<f64>,
    pub max_bg_top_k_margin: Option<f64>,
    pub router_competition_passed: bool,
    pub passed: bool,
}

/// Full `< 0.2s` `$0/hr` local CPU surgery simulation receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkeletonSimulationReport {
    pub elapsed_micros: u64,
    pub hidden_size: usize,
    pub depthwise_reader_rows: usize,
    pub nullspace_tol: f64,
    pub max_causal_reader_abs_cos: f64,
    pub max_outlier_coord_abs: f64,
    pub min_pos_top_k_margin: Option<f64>,
    pub max_bg_top_k_margin: Option<f64>,
    pub sites: Vec<SkeletonSiteAuditReport>,
    pub passed: bool,
}

fn build_synthetic_probe_matrices(
    d: usize,
    router_row: &[f64],
    base_router_weight: &StateMatrix,
) -> Result<(StateMatrix, StateMatrix), InklingCompilerError> {
    let dir = normalize_unit_vec(router_row).ok_or(InklingCompilerError::DegenerateReadout {
        context: "simulate_surgery_against_skeleton::router_row",
        reason: "zero-norm router_row".to_owned(),
    })?;
    let r_norm = l2_norm(router_row).max(1.0);
    let pos_amp = (16.0 / r_norm).max((d as f64).sqrt());

    let mut pos_data = Vec::with_capacity(8 * d);
    for k in 0..8usize {
        let scale = pos_amp * (1.0 + 0.05 * (k as f64));
        for (j, &dj) in dir.iter().enumerate() {
            let ortho = if j == (k % d) { 0.02 } else { 0.0 };
            let dot_corr = ortho * dj;
            pos_data.push(scale * dj + (ortho - dot_corr * dj));
        }
    }

    // Background probes: anti-aligned / orthogonal to `router_row` and aligned with top native base experts:
    let mut bg_data = Vec::with_capacity(16 * d);
    let e_cnt = base_router_weight.nrows();
    for b in 0..16usize {
        let base_row = base_router_weight.row(b % e_cnt);
        let proj = dot_f64(base_row, &dir);
        let mut v: Vec<f64> = base_row
            .iter()
            .zip(&dir)
            .map(|(&br, &dr)| br - proj * dr)
            .collect();
        if l2_norm(&v) < 1e-9 {
            v = vec![0.0_f64; d];
            v[b % d] = 1.0;
            let p2 = dot_f64(&v, &dir);
            for j in 0..d {
                v[j] -= p2 * dir[j];
            }
        }
        let unit_bg = normalize_unit_vec(&v).unwrap_or_else(|| vec![0.0; d]);
        let bg_scale = (d as f64).sqrt();
        for j in 0..d {
            bg_data.push(bg_scale * unit_bg[j] - pos_amp * dir[j]);
        }
    }

    Ok((
        StateMatrix::try_new("skeleton::synth_x_pos", 8, d, pos_data)?,
        StateMatrix::try_new("skeleton::synth_x_bg", 16, d, bg_data)?,
    ))
}

/// Verify causal `BlockAttnRes` reader nullspace (`< 1e-12`), `ShortConv` `(1 + w_conv[:, 3]) / sqrt(5)`
/// cursor precompensation + 3-token wake bounds, and post-sigmoid `Inkling2LoopTopKRouter` top-`K`
/// competition margins directly against `skeleton` on CPU (`< 0.2s`, `$0/hr`).
pub fn simulate_surgery_against_skeleton(
    skeleton: &HydratedInklingSkeleton,
    spec: &SkeletonSurgerySpec,
) -> Result<SkeletonSimulationReport, InklingCompilerError> {
    let t0 = Instant::now();
    if spec.sites.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "simulate_surgery_against_skeleton::sites",
        });
    }
    if !spec.nullspace_tol.is_finite() || spec.nullspace_tol < 0.0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "simulate_surgery_against_skeleton::nullspace_tol",
            reason: format!("nullspace_tol must be finite and >= 0, got {}", spec.nullspace_tol),
        });
    }

    let d = skeleton.config.hidden_size;
    let mut site_reports = Vec::with_capacity(spec.sites.len());
    let mut global_max_cos = 0.0_f64;
    let mut global_max_outlier = 0.0_f64;
    let mut global_min_pos_margin: Option<f64> = None;
    let mut global_max_bg_margin: Option<f64> = None;

    for item in &spec.sites {
        if item.w_gate.len() != d || item.w_up.len() != d || item.w_down.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "simulate_surgery_against_skeleton::slot_weights",
                expected: d,
                actual: item.w_gate.len().min(item.w_up.len()).min(item.w_down.len()),
            });
        }
        if item
            .w_gate
            .iter()
            .chain(&item.w_up)
            .chain(&item.w_down)
            .any(|v| !v.is_finite())
        {
            return Err(InklingCompilerError::NonFinite {
                context: "simulate_surgery_against_skeleton::slot_weights",
            });
        }

        let layer_idx = item.site.layer.get();
        let sconv = skeleton.post_mlp_sconv.get(&layer_idx).ok_or_else(|| {
            InklingCompilerError::InvalidSpec {
                context: "simulate_surgery_against_skeleton::post_mlp_sconv",
                reason: format!("missing post_mlp_sconv for layer {layer_idx}"),
            }
        })?;

        // 1. ShortConv cursor precompensation & 3-token causal wake audit:
        let mut min_abs_cursor_gain = f64::INFINITY;
        let mut min_active_abs_cursor_gain = f64::INFINITY;
        let mut effective_delta = Vec::with_capacity(d);
        for i in 0..d {
            let one_plus_w0 = 1.0 + sconv.w_conv0[i];
            let cursor_gain = sconv.sconv_scale * one_plus_w0;
            min_abs_cursor_gain = min_abs_cursor_gain.min(cursor_gain.abs());
            if item.post_conv_calibrated {
                effective_delta.push(item.w_down[i]);
            } else {
                let wd_i = item.w_down[i];
                if wd_i.abs() > 1e-12 {
                    if one_plus_w0.abs() < 1e-6 {
                        return Err(InklingCompilerError::SingularShortConvTap {
                            coord: i,
                            abs_denom: one_plus_w0.abs(),
                        });
                    }
                    min_active_abs_cursor_gain =
                        min_active_abs_cursor_gain.min(cursor_gain.abs());
                    effective_delta.push(cursor_gain * wd_i);
                } else {
                    effective_delta.push(0.0);
                }
            }
        }
        let step_l2 = l2_norm(&effective_delta);
        let wd_l2 = l2_norm(&item.w_down);
        let (wake_lags, wake_l2_bound) = if item.post_conv_calibrated {
            ([0.0, 0.0, 0.0], 0.0)
        } else {
            compute_sconv_wake_profile(&item.w_down, sconv)
        };
        let sconv_precomp_passed = if item.post_conv_calibrated {
            wd_l2 <= 1e-15 || step_l2 > 1e-15
        } else {
            wd_l2 <= 1e-12 || (min_active_abs_cursor_gain >= 1e-6 && step_l2 > 1e-15)
        };

        // 2. Causal BlockAttnRes reader & empirical outlier nullspace audit:
        let causal_q = collect_causal_downstream_queries(
            &skeleton.reader_query_bank,
            item.site,
            item.include_cross_loop_messages,
        )?;
        let mut max_reader_cos = 0.0_f64;
        let mut max_reader_dot = 0.0_f64;
        let causal_reader_count = causal_q.as_ref().map_or(0, StateMatrix::nrows);

        if let Some(q_mat) = &causal_q {
            for r in 0..q_mat.nrows() {
                let q_row = q_mat.row(r);
                let raw_dot = dot_f64(&effective_delta, q_row).abs();
                max_reader_dot = max_reader_dot.max(raw_dot);
                let denom = step_l2 * l2_norm(q_row);
                if denom > 1e-15 {
                    max_reader_cos = max_reader_cos.max(raw_dot / denom);
                }
            }
        }

        let mut max_outlier_abs = 0.0_f64;
        for &c in &EMPIRICAL_OUTLIER_COORDS {
            if c < d {
                max_outlier_abs = max_outlier_abs
                    .max(effective_delta[c].abs())
                    .max(item.w_down[c].abs());
            }
        }
        let causal_nullspace_passed =
            max_reader_cos <= spec.nullspace_tol && max_outlier_abs <= spec.nullspace_tol;

        global_max_cos = global_max_cos.max(max_reader_cos);
        global_max_outlier = global_max_outlier.max(max_outlier_abs);

        // 3. Post-sigmoid TopKRouter competition margin audit:
        let (
            router_bias_audit,
            pos_entry_rate,
            bg_entry_rate,
            min_pos_margin,
            max_bg_margin,
            router_passed,
        ) = if let (Some(r_row), Some(r_bias)) = (&item.router_row, item.router_bias) {
            if r_row.len() != d {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "simulate_surgery_against_skeleton::router_row",
                    expected: d,
                    actual: r_row.len(),
                });
            }
            let (base_rw, base_rb) = skeleton.routers.get(&layer_idx).ok_or_else(|| {
                InklingCompilerError::InvalidSpec {
                    context: "simulate_surgery_against_skeleton::routers",
                    reason: format!("missing router for layer {layer_idx}"),
                }
            })?;
            let e_base = base_rw.nrows();
            let rival_indices: Vec<usize> = match item.replaced_expert_index {
                Some(rep_e) => {
                    if rep_e >= e_base {
                        return Err(InklingCompilerError::InvalidSpec {
                            context: "simulate_surgery_against_skeleton::replaced_expert_index",
                            reason: format!(
                                "replaced_expert_index {rep_e} >= n_routed_experts ({e_base})"
                            ),
                        });
                    }
                    (0..e_base).filter(|&e| e != rep_e).collect()
                }
                None => (0..e_base).collect(),
            };
            let top_k = spec
                .top_k_override
                .unwrap_or(skeleton.config.top_k_experts)
                .min(rival_indices.len())
                .max(1);

            let rival_rb: Vec<f64> = rival_indices.iter().map(|&e| base_rb[e]).collect();
            let mut rival_rw_data = Vec::with_capacity(rival_indices.len() * d);
            for &e in &rival_indices {
                rival_rw_data.extend_from_slice(base_rw.row(e));
            }
            let rival_rw = StateMatrix::try_new(
                "skeleton::rival_router_weight",
                rival_indices.len(),
                d,
                rival_rw_data,
            )?;

            let (x_pos, x_bg) = match (&item.x_pos_rows, &item.x_bg_rows) {
                (Some(pr), Some(br)) => (
                    StateMatrix::from_rows("skeleton::x_pos", pr)?,
                    StateMatrix::from_rows("skeleton::x_bg", br)?,
                ),
                (Some(pr), None) => {
                    let (_, synth_bg) = build_synthetic_probe_matrices(d, r_row, &rival_rw)?;
                    (StateMatrix::from_rows("skeleton::x_pos", pr)?, synth_bg)
                }
                (None, Some(br)) => {
                    let (synth_pos, _) = build_synthetic_probe_matrices(d, r_row, &rival_rw)?;
                    (synth_pos, StateMatrix::from_rows("skeleton::x_bg", br)?)
                }
                (None, None) => build_synthetic_probe_matrices(d, r_row, &rival_rw)?,
            };

            let sim_pos_rivals = simulate_inkling_topk_router(
                &x_pos,
                &rival_rw,
                &rival_rb,
                top_k,
                INKLING_ROUTED_SCALING_FACTOR,
            )?;
            let sim_bg_rivals = simulate_inkling_topk_router(
                &x_bg,
                &rival_rw,
                &rival_rb,
                top_k,
                INKLING_ROUTED_SCALING_FACTOR,
            )?;

            let tau_pos: Vec<f64> = (0..x_pos.nrows())
                .map(|r| kth_largest(sim_pos_rivals.selection_scores.row(r), top_k))
                .collect();
            let tau_bg: Vec<f64> = (0..x_bg.nrows())
                .map(|r| kth_largest(sim_bg_rivals.selection_scores.row(r), top_k))
                .collect();
            let tau_pos_max = tau_pos.iter().copied().fold(f64::NEG_INFINITY, f64::max);

            let bias_audit = audit_router_bias_candidate(
                r_bias,
                &rival_rb,
                Some(tau_pos_max),
                top_k,
                spec.eps_bg,
            )?;

            let mut pos_wins = 0usize;
            let mut min_p_m = f64::INFINITY;
            for (r, &tau_r) in tau_pos.iter().enumerate() {
                let z = dot_f64(x_pos.row(r), r_row);
                let sel = super::jacobian::sigmoid_f64(z) + r_bias;
                let margin = sel - tau_r;
                if margin > 0.0 {
                    pos_wins += 1;
                }
                min_p_m = min_p_m.min(margin);
            }

            let mut bg_wins = 0usize;
            let mut max_b_m = f64::NEG_INFINITY;
            for (r, &tau_r) in tau_bg.iter().enumerate() {
                let z = dot_f64(x_bg.row(r), r_row);
                let sel = super::jacobian::sigmoid_f64(z) + r_bias;
                let margin = sel - tau_r;
                if margin > 0.0 {
                    bg_wins += 1;
                }
                max_b_m = max_b_m.max(margin);
            }

            let p_rate = (pos_wins as f64) / (x_pos.nrows() as f64);
            let b_rate = (bg_wins as f64) / (x_bg.nrows() as f64);
            let r_ok = !bias_audit.is_deadlocked
                && !bias_audit.exceeds_bg_ceiling
                && bg_wins == 0
                && pos_wins > 0;

            global_min_pos_margin =
                Some(global_min_pos_margin.map_or(min_p_m, |cur| cur.min(min_p_m)));
            global_max_bg_margin =
                Some(global_max_bg_margin.map_or(max_b_m, |cur| cur.max(max_b_m)));

            (
                Some(bias_audit),
                Some(p_rate),
                Some(b_rate),
                Some(min_p_m),
                Some(max_b_m),
                r_ok,
            )
        } else {
            (None, None, None, None, None, true)
        };

        let site_ok = causal_nullspace_passed && sconv_precomp_passed && router_passed;
        site_reports.push(SkeletonSiteAuditReport {
            label: item.label.clone(),
            site: item.site,
            causal_reader_count,
            max_causal_reader_abs_cos: max_reader_cos,
            max_causal_reader_abs_dot: max_reader_dot,
            max_outlier_coord_abs: max_outlier_abs,
            causal_nullspace_passed,
            sconv_min_abs_cursor_gain: min_abs_cursor_gain,
            sconv_effective_step_l2: step_l2,
            sconv_wake_lag_norms: wake_lags,
            sconv_wake_l2_bound: wake_l2_bound,
            sconv_precomp_passed,
            router_bias_audit,
            pos_top_k_entry_rate: pos_entry_rate,
            bg_top_k_entry_rate: bg_entry_rate,
            min_pos_top_k_margin: min_pos_margin,
            max_bg_top_k_margin: max_bg_margin,
            router_competition_passed: router_passed,
            passed: site_ok,
        });
    }

    let elapsed_micros = t0.elapsed().as_micros() as u64;
    let passed = site_reports.iter().all(|s| s.passed);
    Ok(SkeletonSimulationReport {
        elapsed_micros,
        hidden_size: d,
        depthwise_reader_rows: skeleton.reader_query_bank.total_depthwise_reader_count(),
        nullspace_tol: spec.nullspace_tol,
        max_causal_reader_abs_cos: global_max_cos,
        max_outlier_coord_abs: global_max_outlier,
        min_pos_top_k_margin: global_min_pos_margin,
        max_bg_top_k_margin: global_max_bg_margin,
        sites: site_reports,
        passed,
    })
}

/// Convenience helper loading [`HydratedInklingSkeleton`] from `skeleton_path` and running
/// [`simulate_surgery_against_skeleton`] in a single call.
pub fn simulate_surgery_from_skeleton_path(
    skeleton_path: &Path,
    spec: &SkeletonSurgerySpec,
) -> Result<SkeletonSimulationReport, InklingCompilerError> {
    let skeleton = HydratedInklingSkeleton::from_safetensors_path(skeleton_path)?;
    simulate_surgery_against_skeleton(&skeleton, spec)
}

/// Memory-mapped `states.safetensors` payload from a Unified `lab-capture` / `lab-eval-patch` bundle
/// (`mlp_in: [N_anchors, n_sites, D]`, `resid_post: [N_anchors, n_sites, D]`, `site_visits: [n_sites] I16`).
#[derive(Debug, Clone)]
pub struct HydratedLabStatesBundle {
    pub n_anchors: usize,
    pub n_sites: usize,
    pub hidden_size: usize,
    pub site_visits: Vec<usize>,
    pub mlp_in_flat: Vec<f64>,
    pub resid_post_flat: Vec<f64>,
    pub h_final_flat: Option<Vec<f64>>,
    pub h_final_present: Option<Vec<bool>>,
    pub final_input_alpha_flat: Option<Vec<f64>>,
    pub final_input_alpha_cols: usize,
    pub final_input_alpha_present: Option<Vec<bool>>,
}

impl HydratedLabStatesBundle {
    /// Mmap `states.safetensors` directly into `fp64` calibration buffers (`0` JSON float ferry).
    pub fn from_safetensors_path(states_path: &Path) -> Result<Self, InklingCompilerError> {
        let file = File::open(states_path).map_err(|e| skel_io_err(states_path, e.to_string()))?;
        let meta = file
            .metadata()
            .map_err(|e| skel_io_err(states_path, e.to_string()))?;
        if meta.len() == 0 {
            return Err(skel_io_err(states_path, "empty states.safetensors file"));
        }
        // SAFETY: read-only mapping of an existing non-empty states.safetensors artifact.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| skel_io_err(states_path, e.to_string()))?;
        let (_, header) = SafeTensors::read_metadata(&mmap)
            .map_err(|e| skel_io_err(states_path, format!("reading states metadata: {e}")))?;
        let st = SafeTensors::deserialize(&mmap)
            .map_err(|e| skel_io_err(states_path, format!("deserializing states.safetensors: {e}")))?;
        let st_meta = header.metadata().clone().unwrap_or_default();

        let parse_meta_visits = |key: &str| -> Result<Option<Vec<i16>>, InklingCompilerError> {
            st_meta
                .get(key)
                .map(|raw| {
                    serde_json::from_str::<Vec<i16>>(raw).map_err(|e| {
                        skel_io_err(states_path, format!("invalid {key} metadata: {e}"))
                    })
                })
                .transpose()
        };
        let meta_sv = parse_meta_visits("site_visits")?;
        let meta_vs_json = parse_meta_visits("visit_steps_json")?;
        if let (Some(ref a), Some(ref b)) = (&meta_sv, &meta_vs_json) {
            if a != b {
                return Err(skel_io_err(
                    states_path,
                    "metadata site_visits and visit_steps_json disagree",
                ));
            }
        }
        let legacy_visits = meta_sv.or(meta_vs_json);

        let max_visits = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps();
        let site_visits_i16: Vec<i16> = if let Ok(sv_view) = st.tensor("site_visits") {
            if sv_view.dtype() != Dtype::I16 || sv_view.shape().len() != 1 {
                return Err(skel_io_err(
                    states_path,
                    format!(
                        "expected 1D I16 `site_visits`, got {:?} {:?}",
                        sv_view.dtype(),
                        sv_view.shape()
                    ),
                ));
            }
            let n_sv = sv_view.shape()[0];
            if sv_view.data().len() != n_sv * 2 {
                return Err(skel_io_err(states_path, "corrupt `site_visits` byte length"));
            }
            let ids: Vec<i16> = sv_view
                .data()
                .chunks_exact(2)
                .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
                .collect();
            if legacy_visits.as_ref().is_some_and(|legacy| *legacy != ids) {
                return Err(skel_io_err(
                    states_path,
                    "tensor and metadata site_visits disagree",
                ));
            }
            ids
        } else {
            legacy_visits
                .ok_or_else(|| skel_io_err(states_path, "missing ordered `site_visits`"))?
        };
        let n_sites = site_visits_i16.len();
        let mut site_visits = Vec::with_capacity(n_sites);
        for v in site_visits_i16 {
            if v < 0 || (v as usize) >= max_visits {
                return Err(skel_io_err(
                    states_path,
                    format!("site_visits entry {v} out of range 0..{max_visits}"),
                ));
            }
            site_visits.push(v as usize);
        }

        let mlp_view = st
            .tensor("mlp_in")
            .map_err(|e| skel_io_err(states_path, format!("missing `mlp_in`: {e}")))?;
        let res_view = st
            .tensor("resid_post")
            .map_err(|e| skel_io_err(states_path, format!("missing `resid_post`: {e}")))?;
        if mlp_view.shape().len() != 3 || mlp_view.shape() != res_view.shape() {
            return Err(skel_io_err(
                states_path,
                format!(
                    "mismatched 3D shapes: mlp_in={:?}, resid_post={:?}",
                    mlp_view.shape(),
                    res_view.shape()
                ),
            ));
        }
        let n_anchors = mlp_view.shape()[0];
        if mlp_view.shape()[1] != n_sites {
            return Err(skel_io_err(
                states_path,
                format!(
                    "mlp_in n_sites={} != site_visits len={n_sites}",
                    mlp_view.shape()[1]
                ),
            ));
        }
        let hidden_size = mlp_view.shape()[2];
        if hidden_size == 0 {
            return Err(skel_io_err(states_path, "hidden_size must be > 0"));
        }
        let (_, mlp_in_flat) = decode_tensor_f64(&mlp_view, "HydratedLabStatesBundle::mlp_in")?;
        let (_, resid_post_flat) =
            decode_tensor_f64(&res_view, "HydratedLabStatesBundle::resid_post")?;

        let decode_bool_mask =
            |name: &str, expected_len: usize| -> Result<Option<Vec<bool>>, InklingCompilerError> {
                let Ok(mask_view) = st.tensor(name) else {
                    return Ok(None);
                };
                if mask_view.dtype() != Dtype::BOOL || mask_view.shape() != [expected_len] {
                    return Err(skel_io_err(
                        states_path,
                        format!(
                            "expected BOOL `{name}` [{expected_len}], got {:?} {:?}",
                            mask_view.dtype(),
                            mask_view.shape()
                        ),
                    ));
                }
                let mut mask = Vec::with_capacity(expected_len);
                for &b in mask_view.data() {
                    match b {
                        0 => mask.push(false),
                        1 => mask.push(true),
                        other => {
                            return Err(skel_io_err(
                                states_path,
                                format!("corrupt BOOL byte {other} in `{name}`"),
                            ));
                        }
                    }
                }
                Ok(Some(mask))
            };

        let h_final_flat = if let Ok(hf_view) = st.tensor("h_final") {
            if hf_view.shape() != [n_anchors, hidden_size] {
                return Err(skel_io_err(
                    states_path,
                    format!(
                        "expected `h_final` shape [{n_anchors}, {hidden_size}], got {:?}",
                        hf_view.shape()
                    ),
                ));
            }
            Some(decode_tensor_f64(&hf_view, "HydratedLabStatesBundle::h_final")?.1)
        } else {
            None
        };
        let raw_hf_mask = decode_bool_mask("h_final_present", n_anchors)?;
        if raw_hf_mask.is_some() && h_final_flat.is_none() {
            return Err(skel_io_err(
                states_path,
                "`h_final_present` tensor exists without `h_final`",
            ));
        }
        let h_final_present = match (&h_final_flat, raw_hf_mask) {
            (Some(_), Some(mask)) => Some(mask),
            (Some(_), None) => Some(vec![true; n_anchors]),
            (None, None) => None,
            (None, Some(_)) => unreachable!(),
        };

        let (final_input_alpha_flat, final_input_alpha_cols) =
            if let Ok(alpha_view) = st.tensor("final_input_alpha") {
                let cols = match alpha_view.shape() {
                    [rows] if *rows == n_anchors => 1usize,
                    [rows, c] if *rows == n_anchors && *c >= 1 => *c,
                    other => {
                        return Err(skel_io_err(
                            states_path,
                            format!(
                                "expected `final_input_alpha` shape [{n_anchors}] or [{n_anchors}, C], got {other:?}"
                            ),
                        ));
                    }
                };
                (
                    Some(
                        decode_tensor_f64(
                            &alpha_view,
                            "HydratedLabStatesBundle::final_input_alpha",
                        )?
                        .1,
                    ),
                    cols,
                )
            } else {
                (None, 0usize)
            };
        let raw_alpha_mask = decode_bool_mask("final_input_alpha_present", n_anchors)?;
        if raw_alpha_mask.is_some() && final_input_alpha_flat.is_none() {
            return Err(skel_io_err(
                states_path,
                "`final_input_alpha_present` tensor exists without `final_input_alpha`",
            ));
        }
        let final_input_alpha_present = match (&final_input_alpha_flat, raw_alpha_mask) {
            (Some(_), Some(mask)) => Some(mask),
            (Some(_), None) => Some(vec![true; n_anchors]),
            (None, None) => None,
            (None, Some(_)) => unreachable!(),
        };

        Ok(Self {
            n_anchors,
            n_sites,
            hidden_size,
            site_visits,
            mlp_in_flat,
            resid_post_flat,
            h_final_flat,
            h_final_present,
            final_input_alpha_flat,
            final_input_alpha_cols,
            final_input_alpha_present,
        })
    }

    pub fn h_final_row(
        &self,
        anchor_id: usize,
    ) -> Result<Option<&[f64]>, InklingCompilerError> {
        if anchor_id >= self.n_anchors {
            return Err(InklingCompilerError::InvalidSpec {
                context: "HydratedLabStatesBundle::h_final_row",
                reason: format!(
                    "anchor_id={anchor_id} out of bounds ({})",
                    self.n_anchors
                ),
            });
        }
        if let Some(ref mask) = self.h_final_present {
            if mask.len() != self.n_anchors {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "HydratedLabStatesBundle::h_final_present",
                    expected: self.n_anchors,
                    actual: mask.len(),
                });
            }
            if !mask[anchor_id] {
                return Ok(None);
            }
        }
        let Some(ref hf) = self.h_final_flat else {
            return Ok(None);
        };
        if hf.len() != self.n_anchors * self.hidden_size {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "HydratedLabStatesBundle::h_final_flat",
                expected: self.n_anchors * self.hidden_size,
                actual: hf.len(),
            });
        }
        let base = anchor_id * self.hidden_size;
        Ok(Some(&hf[base..base + self.hidden_size]))
    }

    pub fn final_input_alpha_row(
        &self,
        anchor_id: usize,
    ) -> Result<Option<&[f64]>, InklingCompilerError> {
        if anchor_id >= self.n_anchors {
            return Err(InklingCompilerError::InvalidSpec {
                context: "HydratedLabStatesBundle::final_input_alpha_row",
                reason: format!(
                    "anchor_id={anchor_id} out of bounds ({})",
                    self.n_anchors
                ),
            });
        }
        if let Some(ref mask) = self.final_input_alpha_present {
            if mask.len() != self.n_anchors {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "HydratedLabStatesBundle::final_input_alpha_present",
                    expected: self.n_anchors,
                    actual: mask.len(),
                });
            }
            if !mask[anchor_id] {
                return Ok(None);
            }
        }
        let Some(ref flat) = self.final_input_alpha_flat else {
            return Ok(None);
        };
        let cols = self.final_input_alpha_cols;
        if cols == 0 || flat.len() != self.n_anchors * cols {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "HydratedLabStatesBundle::final_input_alpha_flat",
                expected: self.n_anchors * cols.max(1),
                actual: flat.len(),
            });
        }
        let base = anchor_id * cols;
        Ok(Some(&flat[base..base + cols]))
    }

    #[must_use]
    pub fn visit_slot(&self, visit_step: usize) -> Option<usize> {
        self.site_visits.iter().position(|&v| v == visit_step)
    }

    pub fn mlp_in_row(
        &self,
        anchor_id: usize,
        site_slot: usize,
    ) -> Result<&[f64], InklingCompilerError> {
        if anchor_id >= self.n_anchors || site_slot >= self.n_sites {
            return Err(InklingCompilerError::InvalidSpec {
                context: "HydratedLabStatesBundle::mlp_in_row",
                reason: format!(
                    "index (anchor_id={anchor_id}, site_slot={site_slot}) out of bounds ({}, {})",
                    self.n_anchors, self.n_sites
                ),
            });
        }
        let base = (anchor_id * self.n_sites + site_slot) * self.hidden_size;
        Ok(&self.mlp_in_flat[base..base + self.hidden_size])
    }

    pub fn resid_post_row(
        &self,
        anchor_id: usize,
        site_slot: usize,
    ) -> Result<&[f64], InklingCompilerError> {
        if anchor_id >= self.n_anchors || site_slot >= self.n_sites {
            return Err(InklingCompilerError::InvalidSpec {
                context: "HydratedLabStatesBundle::resid_post_row",
                reason: format!(
                    "index (anchor_id={anchor_id}, site_slot={site_slot}) out of bounds ({}, {})",
                    self.n_anchors, self.n_sites
                ),
            });
        }
        let base = (anchor_id * self.n_sites + site_slot) * self.hidden_size;
        Ok(&self.resid_post_flat[base..base + self.hidden_size])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::serialize;
    use std::collections::HashMap;

    #[test]
    fn streaming_skeleton_extractor_matches_in_memory_safetensors_byte_for_byte_across_256kib_chunks() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let ckpt_dir = tmp.path().join("ckpt");
        std::fs::create_dir_all(&ckpt_dir).expect("mkdir");

        // Choose dimensions so router gate weight (`128 * 1536 * 2 = 393,216 B > 256 KiB`) spans multiple chunks!
        let d = 1536usize;
        let n_exp = 128usize;
        let vocab_sz = 128usize;

        std::fs::write(
            ckpt_dir.join("config.json"),
            serde_json::json!({
                "model_type": "inkling2_loop",
                "hidden_size": d,
                "num_hidden_layers": 2,
                "n_routed_experts": n_exp,
                "moe_intermediate_size": 768,
                "vocab_size": vocab_sz,
                "unpadded_vocab_size": vocab_sz
            })
            .to_string(),
        )
        .expect("write config");

        let mk_bf16 = |len: usize, seed: u64| -> Vec<u8> {
            let mut out = Vec::with_capacity(len * 2);
            for i in 0..len {
                let v = (((i as u64).wrapping_mul(6364136223846793005).wrapping_add(seed) >> 40)
                    as f32)
                    * 1e-8
                    - 0.05;
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            out
        };
        let mk_f32 = |len: usize, seed: u64| -> Vec<u8> {
            let mut out = Vec::with_capacity(len * 4);
            for i in 0..len {
                let v = (((i as u64).wrapping_mul(2862933555777941757).wrapping_add(seed) >> 40)
                    as f32)
                    * 1e-8
                    - 0.02;
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };

        let mut raw_tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        raw_tensors.insert(
            "model.embed_tokens.weight".to_owned(),
            (Dtype::BF16, vec![vocab_sz, d], mk_bf16(vocab_sz * d, 1)),
        );
        raw_tensors.insert(
            "lm_head.weight".to_owned(),
            (Dtype::BF16, vec![vocab_sz, d], mk_bf16(vocab_sz * d, 2)),
        );
        raw_tensors.insert(
            "model.norm.weight".to_owned(),
            (Dtype::BF16, vec![d], mk_bf16(d, 3)),
        );
        raw_tensors.insert(
            "model.final_input.query".to_owned(),
            (Dtype::F32, vec![d], mk_f32(d, 4)),
        );
        raw_tensors.insert(
            "model.middle_cycle_cross_pass_queries".to_owned(),
            (Dtype::F32, vec![4, d], mk_f32(4 * d, 5)),
        );
        raw_tensors.insert(
            "model.middle_cycle_cross_pass_kv_queries".to_owned(),
            (Dtype::F32, vec![4, d], mk_f32(4 * d, 6)),
        );
        for l in 0..2 {
            raw_tensors.insert(
                format!("model.layers.{l}.mlp.gate.weight"),
                (Dtype::BF16, vec![n_exp, d], mk_bf16(n_exp * d, 10 + l as u64)),
            );
            raw_tensors.insert(
                format!("model.layers.{l}.mlp.gate.e_score_correction_bias"),
                (Dtype::F32, vec![n_exp], mk_f32(n_exp, 20 + l as u64)),
            );
            raw_tensors.insert(
                format!("model.layers.{l}.post_attention_convolution.weight"),
                (Dtype::BF16, vec![d, 4], mk_bf16(d * 4, 30 + l as u64)),
            );
            raw_tensors.insert(
                format!("model.layers.{l}.post_mlp_convolution.weight"),
                (Dtype::BF16, vec![d, 4], mk_bf16(d * 4, 40 + l as u64)),
            );
            raw_tensors.insert(
                format!("model.layers.{l}.mlp_input.query"),
                (Dtype::F32, vec![d], mk_f32(d, 50 + l as u64)),
            );
            raw_tensors.insert(
                format!("model.layers.{l}.post_attention_layernorm.weight"),
                (Dtype::BF16, vec![d], mk_bf16(d, 60 + l as u64)),
            );
            if l > 0 {
                raw_tensors.insert(
                    format!("model.layers.{l}.attention_input.query"),
                    (Dtype::F32, vec![d], mk_f32(d, 70 + l as u64)),
                );
            }
            // Skipped 3D MoE experts tensor:
            raw_tensors.insert(
                format!("model.layers.{l}.mlp.experts.gate_up_proj"),
                (Dtype::BF16, vec![4, 16, d], mk_bf16(4 * 16 * d, 80 + l as u64)),
            );
        }

        let shard_views: Vec<(&str, TensorView<'_>)> = raw_tensors
            .iter()
            .map(|(k, (dt, shp, b))| (k.as_str(), TensorView::new(*dt, shp.clone(), b).unwrap()))
            .collect();
        let shard_bytes = serialize(shard_views, None).expect("serialize shard");
        std::fs::write(ckpt_dir.join("model.safetensors"), &shard_bytes).expect("write shard");

        let out_dir = tmp.path().join("out");
        let skel_path = out_dir.join("inkling_skeleton.safetensors");
        let receipt = extract_inkling_skeleton(&ckpt_dir, &skel_path).expect("extract skeleton");
        assert!(receipt.skeleton_bytes > (SKELETON_STREAM_CHUNK_BYTES as u64) * 2);
        assert_eq!(receipt.expert_tensors_skipped, 2);

        // Ensure zero residual `.tmp` files remain in `out_dir`:
        let entries: Vec<_> = std::fs::read_dir(&out_dir)
            .expect("read out_dir")
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["inkling_skeleton.safetensors".to_string()]);

        // Re-serialize decoded tensors via stock `safetensors::serialize` and assert exact byte-for-byte payload & offset parity:
        let streamed_bytes = std::fs::read(&skel_path).expect("read streamed skeleton");
        let (_, streamed_hdr) = SafeTensors::read_metadata(&streamed_bytes).expect("read metadata");
        let streamed_st = SafeTensors::deserialize(&streamed_bytes).expect("deserialize streamed");

        let mut ref_meta = HashMap::new();
        for (k, v) in streamed_hdr.metadata().as_ref().expect("metadata present") {
            ref_meta.insert(k.clone(), v.clone());
        }
        let streamed_tensors = streamed_st.tensors();
        let ref_views: Vec<(&str, TensorView<'_>)> = streamed_tensors
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        let ref_bytes = serialize(ref_views, Some(ref_meta)).expect("reference serialize");
        let (_, ref_hdr) = SafeTensors::read_metadata(&ref_bytes).expect("read ref metadata");
        let ref_st = SafeTensors::deserialize(&ref_bytes).expect("deserialize ref");

        // Header byte length, 8-byte alignment, data payload section, and every tensor's data_offsets & bytes match 100%:
        let streamed_hlen = u64::from_le_bytes(streamed_bytes[..8].try_into().unwrap()) as usize;
        let ref_hlen = u64::from_le_bytes(ref_bytes[..8].try_into().unwrap()) as usize;
        assert!(streamed_hlen.is_multiple_of(8));
        assert_eq!(streamed_hlen, ref_hlen);
        assert_eq!(
            &streamed_bytes[8 + streamed_hlen..],
            &ref_bytes[8 + ref_hlen..],
            "2-pass streamed binary tensor payload must match safetensors::serialize byte-for-byte"
        );
        let s_meta_map: BTreeMap<_, _> = streamed_hdr
            .tensors()
            .into_iter()
            .map(|(k, v)| (k, (v.dtype, v.shape.clone(), v.data_offsets)))
            .collect();
        let r_meta_map: BTreeMap<_, _> = ref_hdr
            .tensors()
            .into_iter()
            .map(|(k, v)| (k, (v.dtype, v.shape.clone(), v.data_offsets)))
            .collect();
        assert_eq!(s_meta_map, r_meta_map);
        for (name, s_view) in streamed_st.tensors() {
            let r_view = ref_st.tensor(&name).expect("ref tensor");
            assert_eq!(s_view.dtype(), r_view.dtype());
            assert_eq!(s_view.shape(), r_view.shape());
            assert_eq!(s_view.data(), r_view.data());
        }
    }
}
