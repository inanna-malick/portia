//! Pure-Rust zero-Python `.safetensors` tensor loader (`safetensors_io`).
//!
//! Reads `BF16`, `F16`, and `F32` tensors directly from single-file or sharded HuggingFace
//! `.safetensors` checkpoints straight into `portia-compiler`'s [`StateMatrix`] and
//! [`OrthonormalSubspace`], applying Qwen3.5's `(1.0 + norm_weight)` RMSNorm convention in one place.

use crate::error::V2CompilerError;
pub use crate::numerics::safetensors_rows::{
    inspect_safetensor_matrix_2d_shape, load_selective_bf16_rows, stream_safetensor_2d_chunks_f64,
};
pub use crate::numerics::wu_svd::load_w_u_top_singular_subspace;
use crate::numerics::{qwen35_rmsnorm_1p_scale, StateMatrix};
use safetensors_surgeon::{read_checkpoint_tensor_f64, SurgeonError};
use std::path::{Path, PathBuf};

/// Locate the latest cached HuggingFace snapshot directory under `~/.cache/huggingface/hub/<repo_dir_name>/snapshots`.
///
/// Accepts either HuggingFace cache directory names (`"models--Qwen--Qwen3.5-0.8B-Base"`) or
/// canonical repository IDs (`"Qwen/Qwen3.5-0.8B-Base"`).
#[must_use]
pub fn find_latest_hf_snapshot(repo_dir_name: &str) -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let hub_dir = if repo_dir_name.starts_with("models--") {
        repo_dir_name.to_string()
    } else if let Some((org, repo)) = repo_dir_name.split_once('/') {
        format!("models--{org}--{repo}")
    } else {
        repo_dir_name.to_string()
    };
    let snaps = PathBuf::from(home)
        .join(".cache/huggingface/hub")
        .join(hub_dir)
        .join("snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(snaps)
        .ok()?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    dirs.sort();
    dirs.pop()
}

pub(crate) fn candidate_tensor_names(tensor_name: &str) -> Vec<String> {
    let mut out = vec![tensor_name.to_string()];
    if let Some(rest) = tensor_name.strip_prefix("model.language_model.") {
        out.push(format!("model.{rest}"));
    } else if let Some(rest) = tensor_name.strip_prefix("model.") {
        out.push(format!("model.language_model.{rest}"));
    }
    if tensor_name == "lm_head.weight" {
        out.push("model.language_model.lm_head.weight".to_string());
        out.push("model.lm_head.weight".to_string());
        out.push("model.embed_tokens.weight".to_string());
        out.push("model.language_model.embed_tokens.weight".to_string());
    } else if tensor_name.ends_with("embed_tokens.weight") {
        for cand in [
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
            "embed_tokens.weight",
            "lm_head.weight",
        ] {
            if !out.iter().any(|existing| existing == cand) {
                out.push(cand.to_string());
            }
        }
    }
    out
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
    let candidates = candidate_tensor_names(tensor_name);
    match read_checkpoint_tensor_f64(snapshot_dir, &candidates) {
        Ok(pair) => Ok(Some(pair)),
        Err(SurgeonError::MissingTensor { .. }) => Ok(None),
        Err(SurgeonError::NonFiniteResult { .. }) => Err(V2CompilerError::NonFiniteValue {
            context: "load_optional_safetensor_f64",
        }),
        Err(other) => Err(V2CompilerError::WireIntegrity(other.to_string())),
    }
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
) -> Result<crate::solvers::deltanet_scrub::DeltaNetGateLayer, V2CompilerError> {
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

    let retention = crate::solvers::deltanet_scrub::RetentionSchedule::from_optional_pair(
        a_log, dt_bias, num_heads,
    )?;
    crate::solvers::deltanet_scrub::DeltaNetGateLayer::try_new(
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

/// Load a downstream `Qwen3_5MLP` `SwiGLU` block (`layer_idx`), transposing `mlp.down_proj.weight`.
pub fn load_qwen35_downstream_swiglu_block(
    snapshot_dir: &Path,
    layer_idx: usize,
) -> Result<crate::discovery::DownstreamSwigluBlock, V2CompilerError> {
    let pfx = format!("model.language_model.layers.{layer_idx}");
    let post_attn_norm_scale = load_qwen35_rmsnorm_scale_1p(
        snapshot_dir,
        &format!("{pfx}.post_attention_layernorm.weight"),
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
