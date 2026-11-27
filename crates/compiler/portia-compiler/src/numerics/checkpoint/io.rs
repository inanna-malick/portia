//! Pure-Rust zero-Python `.safetensors` tensor loader (`safetensors_io`).
//!
//! Reads `BF16`, `F16`, and `F32` tensors directly from single-file or sharded HuggingFace
//! `.safetensors` checkpoints straight into `portia-compiler`'s [`StateMatrix`] and
//! [`OrthonormalSubspace`](crate::numerics::subspace::OrthonormalSubspace), applying Qwen3.5's `(1.0 + norm_weight)` RMSNorm convention in one place.

mod layer_weights;
pub use layer_weights::{
    compute_deltanet_wz_head_means, load_downstream_swiglu_block_with_convention,
    load_qwen35_deltanet_layer, load_qwen35_downstream_swiglu_block, load_qwen35_gqa_pointer_layer,
    load_qwen35_rmsnorm_scale_1p, load_qwen_attention_layer, load_rmsnorm_scale_with_convention,
    QwenAttentionLayerWeights,
};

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

pub(crate) fn candidate_tensor_names_for_dir(
    snapshot_dir: &Path,
    tensor_name: &str,
) -> Vec<String> {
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

    let layer_prefix = [
        "model.language_model.layers",
        "model.layers",
        "model.llm.layers",
    ]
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

#[cfg(test)]
mod tests;
