//! Pure-Rust zero-Python `.safetensors` tensor loader (`safetensors_io`).
//!
//! Reads `BF16`, `F16`, and `F32` tensors directly from single-file or sharded HuggingFace
//! `.safetensors` checkpoints straight into `portia-compiler`'s [`StateMatrix`] and
//! [`OrthonormalSubspace`](crate::numerics::subspace::OrthonormalSubspace), applying Qwen3.5's `(1.0 + norm_weight)` RMSNorm convention in one place.

use crate::error::V2CompilerError;
pub use crate::numerics::checkpoint::hf_cache::{
    find_latest_hf_snapshot, is_valid_hf_snapshot_dir, resolve_hf_hub_cache_root,
    resolve_hf_snapshot_in_cache_root,
};
use crate::numerics::checkpoint::qwen_config::Qwen35CheckpointConfig;
pub use crate::numerics::checkpoint::rows::{
    inspect_exact_safetensor_matrix_2d_shape, inspect_safetensor_matrix_2d_shape,
    load_exact_selective_bf16_rows, load_exact_selective_raw_rows, load_selective_bf16_rows,
    stream_exact_safetensor_2d_chunks_f64, stream_safetensor_2d_chunks_f64,
};
pub use crate::numerics::checkpoint::wu_svd::{
    load_w_u_top_singular_subspace, load_w_u_top_singular_subspace_with_layout,
};
use crate::numerics::{effective_rmsnorm_scale, qwen35_rmsnorm_1p_scale, StateMatrix};
use half::{bf16, f16};
pub use portia_core::{OutputHeadBinding, QueryLayout, RmsNormWeightConvention};
use safetensors::Dtype;
use safetensors_surgeon::{
    load_checkpoint_headers, read_checkpoint_tensor_f64, resolve_checkpoint_tensor_shard,
    SurgeonError,
};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub(crate) const EMBED_TENSOR_CANDIDATES: [&str; 3] = [
    "model.language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
    "embed_tokens.weight",
];

pub(crate) const LM_HEAD_TENSOR_CANDIDATES: [&str; 3] = [
    "lm_head.weight",
    "model.language_model.lm_head.weight",
    "model.lm_head.weight",
];

pub(crate) fn is_vocab_or_head_tensor_name(tensor_name: &str) -> bool {
    tensor_name == "lm_head.weight"
        || tensor_name.ends_with(".lm_head.weight")
        || tensor_name == "embed_tokens.weight"
        || tensor_name.ends_with(".embed_tokens.weight")
}

fn ensure_chunk_elements_finite(dtype: Dtype, bytes: &[u8]) -> Result<(), V2CompilerError> {
    match dtype {
        Dtype::BF16 => {
            for chunk in bytes.chunks_exact(2) {
                let v = bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f64();
                if !v.is_finite() {
                    return Err(V2CompilerError::NonFiniteValue {
                        context: "verify_tied_vocab_tensors_equal(BF16)",
                    });
                }
            }
        }
        Dtype::F16 => {
            for chunk in bytes.chunks_exact(2) {
                let v = f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f64();
                if !v.is_finite() {
                    return Err(V2CompilerError::NonFiniteValue {
                        context: "verify_tied_vocab_tensors_equal(F16)",
                    });
                }
            }
        }
        Dtype::F32 => {
            for chunk in bytes.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !v.is_finite() {
                    return Err(V2CompilerError::NonFiniteValue {
                        context: "verify_tied_vocab_tensors_equal(F32)",
                    });
                }
            }
        }
        other => {
            return Err(V2CompilerError::WireIntegrity(format!(
                "unsupported dtype {other:?} on tied vocabulary tensor"
            )));
        }
    }
    Ok(())
}

/// Verify that when `tie_word_embeddings == true` and multiple vocabulary/output-head tensors
/// (e.g. both `model.embed_tokens.weight` and `lm_head.weight`) exist in `snapshot_dir`, their
/// shapes, dtypes, raw bytes, and finite elements match identically (`Astra B2`).
pub fn verify_tied_vocab_tensors_equal(snapshot_dir: &Path) -> Result<(), V2CompilerError> {
    let headers = load_checkpoint_headers(snapshot_dir)
        .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
    let present: Vec<&str> = EMBED_TENSOR_CANDIDATES
        .into_iter()
        .chain(LM_HEAD_TENSOR_CANDIDATES)
        .filter(|&k| headers.contains_key(k))
        .collect();
    if present.len() <= 1 {
        return Ok(());
    }

    let primary_key = present[0];
    let (shard_a, _, data_start_a, info_a) =
        resolve_checkpoint_tensor_shard(snapshot_dir, &[primary_key])
            .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
    let elem_w = match info_a.dtype {
        Dtype::BF16 | Dtype::F16 => 2usize,
        Dtype::F32 => 4usize,
        other => {
            return Err(V2CompilerError::WireIntegrity(format!(
                "unsupported safetensors dtype {other:?} on `{primary_key}`"
            )));
        }
    };
    let byte_len_a = info_a
        .data_offsets
        .1
        .checked_sub(info_a.data_offsets.0)
        .ok_or_else(|| {
            V2CompilerError::WireIntegrity(format!("inverted data_offsets on `{primary_key}`"))
        })?;
    let abs_off_a = data_start_a
        .checked_add(info_a.data_offsets.0 as u64)
        .ok_or_else(|| {
            V2CompilerError::WireIntegrity(format!("offset overflow on `{primary_key}`"))
        })?;

    for &dup_key in &present[1..] {
        let (shard_b, _, data_start_b, info_b) =
            resolve_checkpoint_tensor_shard(snapshot_dir, &[dup_key])
                .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
        if info_b.shape != info_a.shape {
            return Err(V2CompilerError::InvalidConfig {
                context: "verify_tied_vocab_tensors_equal",
                reason: format!(
                    "duplicate `{dup_key}` shape {:?} mismatches tied `{primary_key}` {:?}",
                    info_b.shape, info_a.shape
                ),
            });
        }
        if info_b.dtype != info_a.dtype {
            return Err(V2CompilerError::InvalidConfig {
                context: "verify_tied_vocab_tensors_equal",
                reason: format!(
                    "duplicate `{dup_key}` dtype {:?} mismatches tied `{primary_key}` {:?}",
                    info_b.dtype, info_a.dtype
                ),
            });
        }
        let byte_len_b = info_b
            .data_offsets
            .1
            .checked_sub(info_b.data_offsets.0)
            .ok_or_else(|| {
                V2CompilerError::WireIntegrity(format!("inverted data_offsets on `{dup_key}`"))
            })?;
        if byte_len_b != byte_len_a || byte_len_a % elem_w != 0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "verify_tied_vocab_tensors_equal",
                reason: format!(
                    "duplicate `{dup_key}` byte length ({byte_len_b}) mismatches tied `{primary_key}` ({byte_len_a})"
                ),
            });
        }
        let abs_off_b = data_start_b
            .checked_add(info_b.data_offsets.0 as u64)
            .ok_or_else(|| {
                V2CompilerError::WireIntegrity(format!("offset overflow on `{dup_key}`"))
            })?;

        let mut file_a = File::open(&shard_a).map_err(|e| {
            V2CompilerError::WireIntegrity(format!("open {}: {e}", shard_a.display()))
        })?;
        let mut file_b = File::open(&shard_b).map_err(|e| {
            V2CompilerError::WireIntegrity(format!("open {}: {e}", shard_b.display()))
        })?;
        file_a.seek(SeekFrom::Start(abs_off_a)).map_err(|e| {
            V2CompilerError::WireIntegrity(format!("seek {}: {e}", shard_a.display()))
        })?;
        file_b.seek(SeekFrom::Start(abs_off_b)).map_err(|e| {
            V2CompilerError::WireIntegrity(format!("seek {}: {e}", shard_b.display()))
        })?;

        let mut buf_a = vec![0u8; 65_536];
        let mut buf_b = vec![0u8; 65_536];
        let mut compared = 0usize;
        while compared < byte_len_a {
            let take = (byte_len_a - compared).min(buf_a.len());
            file_a.read_exact(&mut buf_a[..take]).map_err(|e| {
                V2CompilerError::WireIntegrity(format!("read {}: {e}", shard_a.display()))
            })?;
            file_b.read_exact(&mut buf_b[..take]).map_err(|e| {
                V2CompilerError::WireIntegrity(format!("read {}: {e}", shard_b.display()))
            })?;
            ensure_chunk_elements_finite(info_a.dtype, &buf_a[..take])?;
            ensure_chunk_elements_finite(info_b.dtype, &buf_b[..take])?;
            if let Some(rel_diff) = buf_a[..take]
                .iter()
                .zip(&buf_b[..take])
                .position(|(ba, bb)| ba != bb)
            {
                let byte_idx = compared + rel_diff;
                let elem_idx = byte_idx / elem_w;
                return Err(V2CompilerError::InvalidConfig {
                    context: "verify_tied_vocab_tensors_equal",
                    reason: format!(
                        "tie_word_embeddings is true in {}, but duplicate `{dup_key}` diverges from `{primary_key}` at byte {byte_idx} (element {elem_idx})",
                        snapshot_dir.display()
                    ),
                });
            }
            compared += take;
        }
    }
    Ok(())
}

/// Physically verified tensor-key layout and vocabulary head binding for a `.safetensors` checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedCheckpointLayout {
    pub layer_prefix: String,
    pub embed_tensor_key: String,
    pub output_head_tensor_key: String,
    pub final_norm_tensor_key: String,
    pub output_head_binding: OutputHeadBinding,
}

impl ResolvedCheckpointLayout {
    #[inline]
    #[must_use]
    pub fn output_head_tensor_key(&self) -> &str {
        &self.output_head_tensor_key
    }
}

/// Declared `tie_word_embeddings` check on `snapshot_dir/config.json` when present.
pub(crate) fn checkpoint_declares_untied_embeddings(snapshot_dir: &Path) -> bool {
    let cfg_path = snapshot_dir.join("config.json");
    let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    let sec = val
        .get("text_config")
        .filter(|tc| tc.is_object())
        .unwrap_or(&val);
    if let Some(tie) = sec
        .get("tie_word_embeddings")
        .or_else(|| val.get("tie_word_embeddings"))
        .and_then(serde_json::Value::as_bool)
    {
        return !tie;
    }
    val.get("model_type")
        .or_else(|| sec.get("model_type"))
        .and_then(serde_json::Value::as_str)
        .is_some_and(|mt| mt.trim().eq_ignore_ascii_case("qwen3"))
}

pub(crate) fn candidate_tensor_names(tensor_name: &str) -> Vec<String> {
    candidate_tensor_names_with_tie_policy(tensor_name, true)
}

pub(crate) fn candidate_tensor_names_for_dir(snapshot_dir: &Path, tensor_name: &str) -> Vec<String> {
    let allow_embed_fallback = !checkpoint_declares_untied_embeddings(snapshot_dir);
    candidate_tensor_names_with_tie_policy(tensor_name, allow_embed_fallback)
}

fn candidate_tensor_names_with_tie_policy(
    tensor_name: &str,
    allow_lm_head_embed_fallback: bool,
) -> Vec<String> {
    let mut out = vec![tensor_name.to_string()];
    if let Some(rest) = tensor_name.strip_prefix("model.language_model.") {
        out.push(format!("model.{rest}"));
    } else if let Some(rest) = tensor_name.strip_prefix("model.") {
        out.push(format!("model.language_model.{rest}"));
    }
    if tensor_name == "lm_head.weight" {
        out.push("model.language_model.lm_head.weight".to_string());
        out.push("model.lm_head.weight".to_string());
        if allow_lm_head_embed_fallback {
            out.push("model.embed_tokens.weight".to_string());
            out.push("model.language_model.embed_tokens.weight".to_string());
        }
    } else if tensor_name.ends_with("embed_tokens.weight") {
        let mut cands = vec![
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
            "embed_tokens.weight",
        ];
        if allow_lm_head_embed_fallback {
            cands.push("lm_head.weight");
        }
        for cand in cands {
            if !out.iter().any(|existing| existing == cand) {
                out.push(cand.to_string());
            }
        }
    }
    out
}

/// Resolve physical tensor names and verify `tie_word_embeddings` against `.safetensors` headers.
///
/// Fails closed when `config.tie_word_embeddings == false` (`Qwen3-8B/14B/32B`) and an explicit
/// `lm_head.weight` tensor is absent, rather than silently falling back to `embed_tokens.weight`.
pub fn resolve_checkpoint_layout(
    snapshot_dir: &Path,
    config: &Qwen35CheckpointConfig,
) -> Result<ResolvedCheckpointLayout, V2CompilerError> {
    let headers = load_checkpoint_headers(snapshot_dir)
        .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;

    let layer_prefix = ["model.language_model.layers", "model.layers", "model.llm.layers"]
        .into_iter()
        .find(|pfx| {
            let needle = format!("{pfx}.");
            headers.keys().any(|k| k.starts_with(&needle))
        })
        .unwrap_or(if config.is_qwen3_dense() {
            "model.layers"
        } else {
            "model.language_model.layers"
        })
        .to_string();

    let final_norm_tensor_key = [
        "model.language_model.norm.weight",
        "model.norm.weight",
        "norm.weight",
    ]
    .into_iter()
    .find(|&k| headers.contains_key(k))
    .ok_or_else(|| V2CompilerError::InvalidConfig {
        context: "resolve_checkpoint_layout",
        reason: format!(
            "missing final RMSNorm weight tensor in {}",
            snapshot_dir.display()
        ),
    })?
    .to_string();

    let embed_tensor_key = [
        "model.language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "embed_tokens.weight",
    ]
    .into_iter()
    .find(|&k| headers.contains_key(k))
    .ok_or_else(|| V2CompilerError::InvalidConfig {
        context: "resolve_checkpoint_layout",
        reason: format!(
            "missing embed_tokens.weight tensor in {}",
            snapshot_dir.display()
        ),
    })?
    .to_string();

    let embed_info = &headers[&embed_tensor_key];
    if embed_info.shape.len() != 2 || embed_info.shape[1] != config.d_model {
        return Err(V2CompilerError::InvalidConfig {
            context: "resolve_checkpoint_layout",
            reason: format!(
                "expected 2D `{embed_tensor_key}` [vocab, {}], got {:?}",
                config.d_model, embed_info.shape
            ),
        });
    }
    let vocab_rows = embed_info.shape[0];
    if let Some(cfg_vocab) = config.vocab_size {
        if vocab_rows != cfg_vocab {
            return Err(V2CompilerError::InvalidConfig {
                context: "resolve_checkpoint_layout",
                reason: format!(
                    "`{embed_tensor_key}` row count ({vocab_rows}) != config vocab_size ({cfg_vocab})"
                ),
            });
        }
    }

    let explicit_lm_head = LM_HEAD_TENSOR_CANDIDATES
        .into_iter()
        .find(|&k| headers.contains_key(k))
        .map(str::to_string);

    let (output_head_binding, output_head_tensor_key) = if config.tie_word_embeddings {
        if let Some(ref lm_key) = explicit_lm_head {
            let lm_info = &headers[lm_key];
            if lm_info.shape != [vocab_rows, config.d_model] {
                return Err(V2CompilerError::InvalidConfig {
                    context: "resolve_checkpoint_layout",
                    reason: format!(
                        "duplicate `{lm_key}` shape {:?} mismatches tied `{embed_tensor_key}` [{vocab_rows}, {}]",
                        lm_info.shape, config.d_model
                    ),
                });
            }
        }
        verify_tied_vocab_tensors_equal(snapshot_dir)?;
        (OutputHeadBinding::TiedToEmbed, embed_tensor_key.clone())
    } else {
        let Some(lm_key) = explicit_lm_head else {
            return Err(V2CompilerError::InvalidConfig {
                context: "resolve_checkpoint_layout",
                reason: format!(
                    "tie_word_embeddings is false in {}, but explicit lm_head.weight tensor is missing",
                    snapshot_dir.display()
                ),
            });
        };
        let lm_info = &headers[&lm_key];
        if lm_info.shape != [vocab_rows, config.d_model] {
            return Err(V2CompilerError::InvalidConfig {
                context: "resolve_checkpoint_layout",
                reason: format!(
                    "untied `{lm_key}` shape {:?} mismatches [{vocab_rows}, {}]",
                    lm_info.shape, config.d_model
                ),
            });
        }
        (OutputHeadBinding::Untied, lm_key)
    };

    Ok(ResolvedCheckpointLayout {
        layer_prefix,
        embed_tensor_key,
        output_head_tensor_key,
        final_norm_tensor_key,
        output_head_binding,
    })
}

/// Raw `(shape, data_f64)` tuple returned by `.safetensors` checkpoint loaders.
pub type LoadedSafetensorF64 = (Vec<usize>, Vec<f64>);

/// Load an optional tensor (`BF16`, `F16`, or `F32`) by name from a HuggingFace snapshot directory,
/// returning `Ok(None)` strictly on [`SurgeonError::MissingTensor`] and propagating corrupt headers,
/// unsupported dtypes, I/O errors, or non-finite (`NaN`/`Inf`) elements.
pub fn load_optional_safetensor_f64(
    snapshot_dir: &Path,
    tensor_name: &str,
) -> Result<Option<LoadedSafetensorF64>, V2CompilerError> {
    if is_vocab_or_head_tensor_name(tensor_name)
        && snapshot_dir.join("config.json").is_file()
        && !checkpoint_declares_untied_embeddings(snapshot_dir)
    {
        verify_tied_vocab_tensors_equal(snapshot_dir)?;
    }
    let candidates = candidate_tensor_names_for_dir(snapshot_dir, tensor_name);
    match read_checkpoint_tensor_f64(snapshot_dir, &candidates) {
        Ok(pair) => Ok(Some(pair)),
        Err(SurgeonError::MissingTensor { .. }) => Ok(None),
        Err(SurgeonError::NonFiniteResult { .. }) => Err(V2CompilerError::NonFiniteValue {
            context: "load_optional_safetensor_f64",
        }),
        Err(other) => Err(V2CompilerError::WireIntegrity(other.to_string())),
    }
}

/// Load an exact un-aliased tensor key (`BF16`, `F16`, or `F32`) from `snapshot_dir`.
pub fn load_exact_safetensor_f64(
    snapshot_dir: &Path,
    exact_tensor_name: &str,
) -> Result<LoadedSafetensorF64, V2CompilerError> {
    match read_checkpoint_tensor_f64(snapshot_dir, &[exact_tensor_name]) {
        Ok(pair) => Ok(pair),
        Err(SurgeonError::NonFiniteResult { .. }) => Err(V2CompilerError::NonFiniteValue {
            context: "load_exact_safetensor_f64",
        }),
        Err(other) => Err(V2CompilerError::WireIntegrity(other.to_string())),
    }
}

/// Load an exact un-aliased 2D tensor key from `snapshot_dir` into a [`StateMatrix`].
pub fn load_exact_safetensor_matrix_2d(
    snapshot_dir: &Path,
    exact_tensor_name: &str,
) -> Result<StateMatrix, V2CompilerError> {
    let (shape, data) = load_exact_safetensor_f64(snapshot_dir, exact_tensor_name)?;
    if shape.len() != 2 {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_exact_safetensor_matrix_2d",
            reason: format!("expected 2D tensor for `{exact_tensor_name}`, got shape {shape:?}"),
        });
    }
    StateMatrix::try_new("safetensors_exact_2d", shape[0], shape[1], data)
}

/// Load any required tensor (`BF16`, `F16`, or `F32`) by name from a HuggingFace snapshot directory.
pub fn load_safetensor_f64(
    snapshot_dir: &Path,
    tensor_name: &str,
) -> Result<LoadedSafetensorF64, V2CompilerError> {
    load_optional_safetensor_f64(snapshot_dir, tensor_name)?.ok_or_else(|| {
        V2CompilerError::WireIntegrity(format!("tensor {tensor_name:?} not found in checkpoint"))
    })
}

/// Load a 2D weight matrix from `.safetensors` straight into a validated [`StateMatrix`].
pub fn load_safetensor_matrix_2d(
    snapshot_dir: &Path,
    tensor_name: &str,
) -> Result<StateMatrix, V2CompilerError> {
    let (shape, data) = load_safetensor_f64(snapshot_dir, tensor_name)?;
    if shape.len() != 2 {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_safetensor_matrix_2d",
            reason: format!("expected 2D tensor for `{tensor_name}`, got shape {shape:?}"),
        });
    }
    StateMatrix::try_new("safetensors_2d", shape[0], shape[1], data)
}

/// Load a 1D `RMSNorm` weight vector `w` and map it to effective multipliers under `convention`.
pub fn load_rmsnorm_scale_with_convention(
    snapshot_dir: &Path,
    tensor_name: &str,
    convention: RmsNormWeightConvention,
) -> Result<Vec<f64>, V2CompilerError> {
    let (shape, data) = load_safetensor_f64(snapshot_dir, tensor_name)?;
    if shape.len() != 1 {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_rmsnorm_scale_with_convention",
            reason: format!("expected 1D norm tensor `{tensor_name}`, got shape {shape:?}"),
        });
    }
    Ok(effective_rmsnorm_scale(convention, &data))
}

/// Load a 1D `RMSNorm` weight vector `w` from `.safetensors` and convert to Qwen3.5's `(1.0 + w)` scale.
pub fn load_qwen35_rmsnorm_scale_1p(
    snapshot_dir: &Path,
    tensor_name: &str,
) -> Result<Vec<f64>, V2CompilerError> {
    let (shape, data) = load_safetensor_f64(snapshot_dir, tensor_name)?;
    if shape.len() != 1 {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_qwen35_rmsnorm_scale_1p",
            reason: format!("expected 1D norm tensor `{tensor_name}`, got shape {shape:?}"),
        });
    }
    Ok(qwen35_rmsnorm_1p_scale(&data))
}

/// Average `in_proj_z.weight` (`[num_heads * head_v_dim, hidden_dim]`) into per-head `(num_heads, hidden_dim)` guard rows.
pub fn compute_deltanet_wz_head_means(
    in_proj_z: &StateMatrix,
    num_heads: usize,
) -> Result<StateMatrix, V2CompilerError> {
    let hidden_dim = in_proj_z.hidden_dim();
    if num_heads == 0 || in_proj_z.nrows() == 0 || !in_proj_z.nrows().is_multiple_of(num_heads) {
        return Err(V2CompilerError::InvalidConfig {
            context: "compute_deltanet_wz_head_means",
            reason: format!(
                "expected 2D in_proj_z.weight (k*{num_heads}, {hidden_dim}), got ({}, {hidden_dim})",
                in_proj_z.nrows()
            ),
        });
    }
    let hd_v = in_proj_z.nrows() / num_heads;
    let inv = 1.0 / (hd_v as f64);
    let mut flat = vec![0.0_f64; num_heads * hidden_dim];
    for h in 0..num_heads {
        let dst = &mut flat[h * hidden_dim..(h + 1) * hidden_dim];
        for i in 0..hd_v {
            for (d_j, &v) in dst.iter_mut().zip(in_proj_z.row(h * hd_v + i)) {
                *d_j += v * inv;
            }
        }
    }
    StateMatrix::try_new("deltanet_wz_means", num_heads, hidden_dim, flat)
}

/// Load a `Qwen3_5Attention` GQA sublayer (`layer_idx`, e.g. `3, 7, 11, 15, 19, 23` on `0.8B`).
pub fn load_qwen35_gqa_pointer_layer(
    snapshot_dir: &Path,
    layer_idx: usize,
    partial_rotary_factor: f64,
) -> Result<crate::discovery::gqa_bus::GqaPointerLayer, V2CompilerError> {
    let pfx = format!("model.language_model.layers.{layer_idx}");
    let input_norm_scale =
        load_qwen35_rmsnorm_scale_1p(snapshot_dir, &format!("{pfx}.input_layernorm.weight"))?;
    let q_norm_scale =
        load_qwen35_rmsnorm_scale_1p(snapshot_dir, &format!("{pfx}.self_attn.q_norm.weight"))?;
    let k_norm_scale =
        load_qwen35_rmsnorm_scale_1p(snapshot_dir, &format!("{pfx}.self_attn.k_norm.weight"))?;
    let w_q_proj =
        load_safetensor_matrix_2d(snapshot_dir, &format!("{pfx}.self_attn.q_proj.weight"))?;
    let w_k_proj =
        load_safetensor_matrix_2d(snapshot_dir, &format!("{pfx}.self_attn.k_proj.weight"))?;
    let w_v_proj =
        load_safetensor_matrix_2d(snapshot_dir, &format!("{pfx}.self_attn.v_proj.weight"))?;

    let hidden_dim = input_norm_scale.len();
    let head_dim = q_norm_scale.len();
    if head_dim == 0 || k_norm_scale.len() != head_dim {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_qwen35_gqa_pointer_layer",
            reason: format!(
                "invalid head_dim ({head_dim}) vs k_norm ({}) at layer {layer_idx}",
                k_norm_scale.len()
            ),
        });
    }
    if !w_q_proj.nrows().is_multiple_of(2 * head_dim) || !w_k_proj.nrows().is_multiple_of(head_dim) {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_qwen35_gqa_pointer_layer",
            reason: format!(
                "projection row count not divisible by head_dim ({head_dim}) at layer {layer_idx}: q={}, k={}",
                w_q_proj.nrows(),
                w_k_proj.nrows()
            ),
        });
    }
    let num_q_heads = w_q_proj.nrows() / (2 * head_dim);
    let num_kv_heads = w_k_proj.nrows() / head_dim;
    let rotary_dim = ((head_dim as f64) * partial_rotary_factor.clamp(0.0, 1.0)).round() as usize;

    crate::discovery::gqa_bus::GqaPointerLayer::try_new(
        layer_idx,
        hidden_dim,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        input_norm_scale,
        q_norm_scale,
        k_norm_scale,
        w_q_proj,
        w_k_proj,
        w_v_proj,
    )
}

/// Load a `Qwen3_5GatedDeltaNet` linear-attention sublayer (`layer_idx`) including `A_log`,
/// `dt_bias`, and head-averaged `in_proj_z.weight` guard rows when present.
pub fn load_qwen35_deltanet_layer(
    snapshot_dir: &Path,
    layer_idx: usize,
) -> Result<crate::solvers::deltanet::scrub::DeltaNetGateLayer, V2CompilerError> {
    let pfx = format!("model.language_model.layers.{layer_idx}");
    let input_norm_scale =
        load_qwen35_rmsnorm_scale_1p(snapshot_dir, &format!("{pfx}.input_layernorm.weight"))?;
    let w_a_proj =
        load_safetensor_matrix_2d(snapshot_dir, &format!("{pfx}.linear_attn.in_proj_a.weight"))?;
    let w_b_proj =
        load_safetensor_matrix_2d(snapshot_dir, &format!("{pfx}.linear_attn.in_proj_b.weight"))?;
    let hidden_dim = input_norm_scale.len();
    let num_heads = w_a_proj.nrows();
    if num_heads == 0
        || w_a_proj.hidden_dim() != hidden_dim
        || w_b_proj.nrows() != num_heads
        || w_b_proj.hidden_dim() != hidden_dim
    {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_qwen35_deltanet_layer",
            reason: format!(
                "DeltaNet shape mismatch at layer {layer_idx}: d={hidden_dim}, a=({},{}), b=({},{})",
                w_a_proj.nrows(),
                w_a_proj.hidden_dim(),
                w_b_proj.nrows(),
                w_b_proj.hidden_dim()
            ),
        });
    }
    let a_log = match load_optional_safetensor_f64(snapshot_dir, &format!("{pfx}.linear_attn.A_log"))? {
        Some((s, v)) if s == [num_heads] => Some(v),
        Some((s, _)) => {
            return Err(V2CompilerError::InvalidConfig {
                context: "load_qwen35_deltanet_layer",
                reason: format!("expected A_log shape [{num_heads}], got {s:?}"),
            });
        }
        None => None,
    };
    let dt_bias =
        match load_optional_safetensor_f64(snapshot_dir, &format!("{pfx}.linear_attn.dt_bias"))? {
            Some((s, v)) if s == [num_heads] => Some(v),
            Some((s, _)) => {
                return Err(V2CompilerError::InvalidConfig {
                    context: "load_qwen35_deltanet_layer",
                    reason: format!("expected dt_bias shape [{num_heads}], got {s:?}"),
                });
            }
            None => None,
        };
    let w_z_head_means = match load_optional_safetensor_f64(
        snapshot_dir,
        &format!("{pfx}.linear_attn.in_proj_z.weight"),
    )? {
        Some((s, data)) => {
            if s.len() != 2 || s[1] != hidden_dim {
                return Err(V2CompilerError::InvalidConfig {
                    context: "load_qwen35_deltanet_layer",
                    reason: format!(
                        "expected 2D in_proj_z.weight (k*{num_heads}, {hidden_dim}), got {s:?}"
                    ),
                });
            }
            let wz = StateMatrix::try_new("safetensors_wz", s[0], s[1], data)?;
            Some(compute_deltanet_wz_head_means(&wz, num_heads)?)
        }
        None => None,
    };

    let retention = crate::solvers::deltanet::scrub::RetentionSchedule::from_optional_pair(
        a_log, dt_bias, num_heads,
    )?;
    crate::solvers::deltanet::scrub::DeltaNetGateLayer::try_new(
        layer_idx,
        hidden_dim,
        num_heads,
        input_norm_scale,
        w_a_proj,
        w_b_proj,
        retention,
        w_z_head_means,
    )
}

/// Full-GQA attention sublayer weights supporting both `QueryLayout::Plain` (`Qwen3`, including
/// rectangular `q_proj` `[num_q_heads * head_dim, hidden_dim]` on `0.6B`/`4B`/`32B`, per-head
/// `q_norm`/`k_norm`, and full RoPE from layer `0`) and `QueryLayout::InterleavedOutputGate` (`Qwen3.5`).
#[derive(Debug, Clone)]
pub struct QwenAttentionLayerWeights {
    pub layer_idx: usize,
    pub hidden_dim: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub query_layout: QueryLayout,
    pub rmsnorm_convention: RmsNormWeightConvention,
    pub rms_norm_eps: f64,
    pub input_norm_scale: Vec<f64>,
    pub q_norm_scale: Option<Vec<f64>>,
    pub k_norm_scale: Option<Vec<f64>>,
    pub w_q_proj: StateMatrix,
    pub w_k_proj: StateMatrix,
    pub w_v_proj: StateMatrix,
    pub w_o_proj: StateMatrix,
}

impl QwenAttentionLayerWeights {
    #[inline]
    #[must_use]
    pub const fn kv_group_size(&self) -> usize {
        self.num_q_heads / self.num_kv_heads
    }
}

/// Load a `Qwen3Attention` (`Plain`) or `Qwen3_5Attention` (`InterleavedOutputGate`) sublayer.
pub fn load_qwen_attention_layer(
    snapshot_dir: &Path,
    layer_idx: usize,
    config: &Qwen35CheckpointConfig,
    layout: &ResolvedCheckpointLayout,
) -> Result<QwenAttentionLayerWeights, V2CompilerError> {
    let pfx = format!("{}.{layer_idx}", layout.layer_prefix);
    let conv = config.rmsnorm_convention;
    let input_norm_scale = load_rmsnorm_scale_with_convention(
        snapshot_dir,
        &format!("{pfx}.input_layernorm.weight"),
        conv,
    )?;
    let hidden_dim = input_norm_scale.len();
    if hidden_dim != config.d_model {
        return Err(V2CompilerError::DimensionMismatch {
            context: "load_qwen_attention_layer(hidden_dim)",
            expected: config.d_model,
            actual: hidden_dim,
        });
    }

    let w_q_proj = load_exact_safetensor_matrix_2d(
        snapshot_dir,
        &format!("{pfx}.self_attn.q_proj.weight"),
    )?;
    let w_k_proj = load_exact_safetensor_matrix_2d(
        snapshot_dir,
        &format!("{pfx}.self_attn.k_proj.weight"),
    )?;
    let w_v_proj = load_exact_safetensor_matrix_2d(
        snapshot_dir,
        &format!("{pfx}.self_attn.v_proj.weight"),
    )?;
    let w_o_proj = load_exact_safetensor_matrix_2d(
        snapshot_dir,
        &format!("{pfx}.self_attn.o_proj.weight"),
    )?;

    let q_norm_key = format!("{pfx}.self_attn.q_norm.weight");
    let k_norm_key = format!("{pfx}.self_attn.k_norm.weight");
    let q_norm_scale = match load_optional_safetensor_f64(snapshot_dir, &q_norm_key)? {
        Some((s, raw)) if s.len() == 1 => Some(effective_rmsnorm_scale(conv, &raw)),
        Some((s, _)) => {
            return Err(V2CompilerError::InvalidConfig {
                context: "load_qwen_attention_layer(q_norm)",
                reason: format!("expected 1D `{q_norm_key}`, got shape {s:?}"),
            });
        }
        None => None,
    };
    let k_norm_scale = match load_optional_safetensor_f64(snapshot_dir, &k_norm_key)? {
        Some((s, raw)) if s.len() == 1 => Some(effective_rmsnorm_scale(conv, &raw)),
        Some((s, _)) => {
            return Err(V2CompilerError::InvalidConfig {
                context: "load_qwen_attention_layer(k_norm)",
                reason: format!("expected 1D `{k_norm_key}`, got shape {s:?}"),
            });
        }
        None => None,
    };

    let head_dim = q_norm_scale
        .as_ref()
        .map_or(config.head_dim, Vec::len);
    if head_dim == 0
        || head_dim != config.head_dim
        || k_norm_scale.as_ref().is_some_and(|kn| kn.len() != head_dim)
    {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_qwen_attention_layer(head_dim)",
            reason: format!(
                "head_dim mismatch at layer {layer_idx}: config={}, q_norm={:?}, k_norm={:?}",
                config.head_dim,
                q_norm_scale.as_ref().map(Vec::len),
                k_norm_scale.as_ref().map(Vec::len)
            ),
        });
    }
    if config.is_qwen3_dense() && (q_norm_scale.is_none() || k_norm_scale.is_none()) {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_qwen_attention_layer(qk_norm)",
            reason: format!("Qwen3 layer {layer_idx} requires per-head q_norm.weight and k_norm.weight"),
        });
    }

    let q_mult = match config.query_layout {
        QueryLayout::Plain => 1usize,
        QueryLayout::InterleavedOutputGate => 2usize,
    };
    let q_unit = q_mult * head_dim;
    if !w_q_proj.nrows().is_multiple_of(q_unit)
        || w_q_proj.hidden_dim() != hidden_dim
        || !w_k_proj.nrows().is_multiple_of(head_dim)
        || w_k_proj.hidden_dim() != hidden_dim
        || w_v_proj.nrows() != w_k_proj.nrows()
        || w_v_proj.hidden_dim() != hidden_dim
    {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_qwen_attention_layer(proj_shapes)",
            reason: format!(
                "invalid QKV shapes at layer {layer_idx} (layout={:?}, d={hidden_dim}, hd={head_dim}): q=({},{}), k=({},{}), v=({},{})",
                config.query_layout,
                w_q_proj.nrows(),
                w_q_proj.hidden_dim(),
                w_k_proj.nrows(),
                w_k_proj.hidden_dim(),
                w_v_proj.nrows(),
                w_v_proj.hidden_dim(),
            ),
        });
    }
    let num_q_heads = w_q_proj.nrows() / q_unit;
    let num_kv_heads = w_k_proj.nrows() / head_dim;
    if num_q_heads == 0 || num_kv_heads == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_qwen_attention_layer(heads)",
            reason: format!(
                "invalid head counts at layer {layer_idx}: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"
            ),
        });
    }
    if let Some(cfg_hq) = config.num_attention_heads {
        if num_q_heads != cfg_hq {
            return Err(V2CompilerError::InvalidConfig {
                context: "load_qwen_attention_layer(num_attention_heads)",
                reason: format!(
                    "layer {layer_idx} q_proj implies {num_q_heads} heads, config declares {cfg_hq}"
                ),
            });
        }
    }
    if let Some(cfg_hkv) = config.num_key_value_heads {
        if num_kv_heads != cfg_hkv {
            return Err(V2CompilerError::InvalidConfig {
                context: "load_qwen_attention_layer(num_key_value_heads)",
                reason: format!(
                    "layer {layer_idx} k_proj implies {num_kv_heads} kv heads, config declares {cfg_hkv}"
                ),
            });
        }
    }
    let expected_o_cols = num_q_heads * head_dim;
    if w_o_proj.nrows() != hidden_dim || w_o_proj.hidden_dim() != expected_o_cols {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_qwen_attention_layer(o_proj)",
            reason: format!(
                "expected o_proj [{hidden_dim}, {expected_o_cols}] at layer {layer_idx}, got [{}, {}]",
                w_o_proj.nrows(),
                w_o_proj.hidden_dim()
            ),
        });
    }

    let rotary_dim = ((head_dim as f64) * config.partial_rotary_factor.clamp(0.0, 1.0)).round()
        as usize;

    Ok(QwenAttentionLayerWeights {
        layer_idx,
        hidden_dim,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        query_layout: config.query_layout,
        rmsnorm_convention: conv,
        rms_norm_eps: config.rms_norm_eps,
        input_norm_scale,
        q_norm_scale,
        k_norm_scale,
        w_q_proj,
        w_k_proj,
        w_v_proj,
        w_o_proj,
    })
}

/// Load a downstream `SwiGLU` block (`layer_idx`) using an explicit `layer_prefix` and `RmsNormWeightConvention`.
pub fn load_downstream_swiglu_block_with_convention(
    snapshot_dir: &Path,
    layer_prefix: &str,
    layer_idx: usize,
    convention: RmsNormWeightConvention,
) -> Result<crate::discovery::DownstreamSwigluBlock, V2CompilerError> {
    let pfx = format!("{layer_prefix}.{layer_idx}");
    let post_attn_norm_scale = load_rmsnorm_scale_with_convention(
        snapshot_dir,
        &format!("{pfx}.post_attention_layernorm.weight"),
        convention,
    )?;
    let w_gate =
        load_safetensor_matrix_2d(snapshot_dir, &format!("{pfx}.mlp.gate_proj.weight"))?;
    let w_up = load_safetensor_matrix_2d(snapshot_dir, &format!("{pfx}.mlp.up_proj.weight"))?;
    let w_down_raw =
        load_safetensor_matrix_2d(snapshot_dir, &format!("{pfx}.mlp.down_proj.weight"))?;
    crate::discovery::DownstreamSwigluBlock::from_raw_weights(
        layer_idx,
        post_attn_norm_scale,
        w_gate,
        w_up,
        &w_down_raw,
    )
}

/// Load a downstream `Qwen3_5MLP` `SwiGLU` block (`layer_idx`), transposing `mlp.down_proj.weight`.
pub fn load_qwen35_downstream_swiglu_block(
    snapshot_dir: &Path,
    layer_idx: usize,
) -> Result<crate::discovery::DownstreamSwigluBlock, V2CompilerError> {
    load_downstream_swiglu_block_with_convention(
        snapshot_dir,
        "model.language_model.layers",
        layer_idx,
        RmsNormWeightConvention::OnePlusOffset,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{serialize_to_file, TensorView};
    use serde_json::json;

    fn write_tied_or_untied_vocab_ckpt(
        dir: &Path,
        tie: bool,
        embed_vals: &[f32],
        lm_head_vals: Option<&[f32]>,
    ) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&json!({
                "model_type": "qwen3",
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "vocab_size": 4,
                "tie_word_embeddings": tie
            }))
            .unwrap(),
        )
        .unwrap();

        let enc = |xs: &[f32]| -> Vec<u8> {
            xs.iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
                .collect()
        };
        let embed_bytes = enc(embed_vals);
        let norm_bytes = enc(&[1.0; 4]);
        let head_bytes_opt = lm_head_vals.map(enc);

        let mut views = vec![
            (
                "model.embed_tokens.weight",
                TensorView::new(Dtype::BF16, vec![4, 4], &embed_bytes).unwrap(),
            ),
            (
                "model.norm.weight",
                TensorView::new(Dtype::BF16, vec![4], &norm_bytes).unwrap(),
            ),
        ];
        if let Some(ref hb) = head_bytes_opt {
            views.push((
                "lm_head.weight",
                TensorView::new(Dtype::BF16, vec![4, 4], hb).unwrap(),
            ));
        }
        serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
    }

    #[test]
    fn tied_duplicate_lm_head_verifies_exact_byte_equality_and_rejects_divergence() {
        let tmp = tempfile::tempdir().unwrap();
        let base_vals: Vec<f32> = (0..16).map(|i| (i as f32) * 0.125).collect();

        // 1. `[control]` Tied checkpoint with identical `model.embed_tokens.weight` & `lm_head.weight` passes.
        let ok_dir = tmp.path().join("tied_equal");
        write_tied_or_untied_vocab_ckpt(&ok_dir, true, &base_vals, Some(&base_vals));
        let ok_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(&ok_dir).unwrap();
        let ok_layout = resolve_checkpoint_layout(&ok_dir, &ok_cfg).unwrap();
        assert_eq!(ok_layout.output_head_binding, OutputHeadBinding::TiedToEmbed);
        assert!(load_safetensor_f64(&ok_dir, "lm_head.weight").is_ok());

        // 2. `[witness B2]` Tied checkpoint with 1-element / 1-byte divergence on `lm_head.weight` MUST fail closed.
        let mut div_vals = base_vals.clone();
        div_vals[9] += 0.25;
        let bad_dir = tmp.path().join("tied_divergent");
        write_tied_or_untied_vocab_ckpt(&bad_dir, true, &base_vals, Some(&div_vals));
        let bad_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(&bad_dir).unwrap();
        let err = resolve_checkpoint_layout(&bad_dir, &bad_cfg).unwrap_err();
        assert!(err.to_string().contains("diverges"), "{err}");
        assert!(load_safetensor_f64(&bad_dir, "lm_head.weight").is_err());
        assert!(load_safetensor_f64(&bad_dir, "model.embed_tokens.weight").is_err());

        // 3. `[untied control]` Untied (`tie_word_embeddings: false`) allows distinct `embed_tokens` vs `lm_head`.
        let untied_dir = tmp.path().join("untied_distinct");
        write_tied_or_untied_vocab_ckpt(&untied_dir, false, &base_vals, Some(&div_vals));
        let untied_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(&untied_dir).unwrap();
        let untied_layout = resolve_checkpoint_layout(&untied_dir, &untied_cfg).unwrap();
        assert_eq!(untied_layout.output_head_binding, OutputHeadBinding::Untied);
        assert_eq!(untied_layout.output_head_tensor_key, "lm_head.weight");
        let (_, loaded_head) = load_safetensor_f64(&untied_dir, "lm_head.weight").unwrap();
        let (_, loaded_emb) =
            load_safetensor_f64(&untied_dir, "model.embed_tokens.weight").unwrap();
        assert_ne!(loaded_head[9], loaded_emb[9]);
    }
}
