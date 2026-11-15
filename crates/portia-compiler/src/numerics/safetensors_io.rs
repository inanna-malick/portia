//! Pure-Rust zero-Python `.safetensors` tensor loader (`safetensors_io`).
//!
//! Reads `BF16`, `F16`, and `F32` tensors directly from single-file or sharded HuggingFace
//! `.safetensors` checkpoints (`[u64 LE header_len][JSON header][raw tensor bytes]`) straight into
//! `portia-compiler`'s [`StateMatrix`] and [`OrthonormalSubspace`], extracting `final_norm * W_U`
//! top right singular subspaces, `GqaPointerLayer`, `DownstreamSwigluBlock`, and `DeltaNetGateLayer`.

use crate::error::V2CompilerError;
use crate::numerics::StateMatrix;
pub use crate::numerics::wu_svd::load_w_u_top_singular_subspace;
use safetensors_surgeon::{read_checkpoint_tensor_f64, SurgeonError};
use std::path::Path;

fn candidate_tensor_names(tensor_name: &str) -> Vec<String> {
    let mut out = vec![tensor_name.to_string()];
    if let Some(rest) = tensor_name.strip_prefix("model.language_model.") {
        out.push(format!("model.{rest}"));
    } else if let Some(rest) = tensor_name.strip_prefix("model.") {
        out.push(format!("model.language_model.{rest}"));
    }
    if tensor_name == "lm_head.weight" {
        out.push("model.language_model.lm_head.weight".to_string());
        out.push("model.embed_tokens.weight".to_string());
        out.push("model.language_model.embed_tokens.weight".to_string());
    }
    out
}

/// Raw `(shape, data_f64)` tuple returned by `.safetensors` checkpoint loaders.
pub type LoadedSafetensorF64 = (Vec<usize>, Vec<f64>);

/// Load an optional 1D or 2D (`BF16`, `F16`, or `F32`) tensor by name from a HuggingFace snapshot
/// directory, returning `Ok(None)` strictly on [`SurgeonError::MissingTensor`] and propagating any
/// corrupt header/offset, unsupported dtype, I/O failure, or non-finite (`NaN`/`Inf`) element.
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

/// Load any required 1D or 2D (`BF16`, `F16`, or `F32`) tensor by name from a HuggingFace snapshot
/// directory, delegating header/offset bounds and finiteness checks to [`load_optional_safetensor_f64`].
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
    Ok(data.into_iter().map(|w| 1.0 + w).collect())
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
    if w_q_proj.hidden_dim() != hidden_dim
        || w_k_proj.hidden_dim() != hidden_dim
        || w_v_proj.hidden_dim() != hidden_dim
        || w_q_proj.nrows() % (2 * head_dim) != 0
        || w_k_proj.nrows() % head_dim != 0
        || w_v_proj.nrows() != w_k_proj.nrows()
    {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_qwen35_gqa_pointer_layer",
            reason: format!(
                "projection shape mismatch at layer {layer_idx}: q=({},{}), k=({},{}), v=({},{})",
                w_q_proj.nrows(),
                w_q_proj.hidden_dim(),
                w_k_proj.nrows(),
                w_k_proj.hidden_dim(),
                w_v_proj.nrows(),
                w_v_proj.hidden_dim()
            ),
        });
    }
    let num_q_heads = w_q_proj.nrows() / (2 * head_dim);
    let num_kv_heads = w_k_proj.nrows() / head_dim;
    let rotary_dim = ((head_dim as f64) * partial_rotary_factor.clamp(0.0, 1.0)).round() as usize;

    Ok(crate::discovery::gqa_bus::GqaPointerLayer {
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
    })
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
            if s.len() != 2 || s[1] != hidden_dim || s[0] == 0 || s[0] % num_heads != 0 {
                return Err(V2CompilerError::InvalidConfig {
                    context: "load_qwen35_deltanet_layer",
                    reason: format!(
                        "expected 2D in_proj_z.weight (k*{num_heads}, {hidden_dim}), got {s:?}"
                    ),
                });
            }
            let wz = StateMatrix::try_new("safetensors_wz", s[0], s[1], data)?;
            let hd_v = wz.nrows() / num_heads;
            let inv = 1.0 / (hd_v as f64);
            let mut flat = vec![0.0_f64; num_heads * hidden_dim];
            for h in 0..num_heads {
                let dst = &mut flat[h * hidden_dim..(h + 1) * hidden_dim];
                for i in 0..hd_v {
                    for (d_j, &v) in dst.iter_mut().zip(wz.row(h * hd_v + i)) {
                        *d_j += v * inv;
                    }
                }
            }
            Some(StateMatrix::try_new("deltanet_wz_means", num_heads, hidden_dim, flat)?)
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
    let (d, m) = (w_down_raw.nrows(), w_down_raw.hidden_dim());
    let mut w_down_cols_flat = vec![0.0_f64; m * d];
    for r_d in 0..d {
        let row = w_down_raw.row(r_d);
        for c_m in 0..m {
            w_down_cols_flat[c_m * d + r_d] = row[c_m];
        }
    }
    let w_down_cols = StateMatrix::try_new("down_proj_cols", m, d, w_down_cols_flat)?;
    crate::discovery::DownstreamSwigluBlock::try_new(
        layer_idx,
        post_attn_norm_scale,
        w_gate,
        w_up,
        w_down_cols,
    )
}
