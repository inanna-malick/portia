use super::*;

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
    if !w_q_proj.nrows().is_multiple_of(2 * head_dim) || !w_k_proj.nrows().is_multiple_of(head_dim)
    {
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
    let a_log =
        match load_optional_safetensor_f64(snapshot_dir, &format!("{pfx}.linear_attn.A_log"))? {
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

    let w_q_proj =
        load_exact_safetensor_matrix_2d(snapshot_dir, &format!("{pfx}.self_attn.q_proj.weight"))?;
    let w_k_proj =
        load_exact_safetensor_matrix_2d(snapshot_dir, &format!("{pfx}.self_attn.k_proj.weight"))?;
    let w_v_proj =
        load_exact_safetensor_matrix_2d(snapshot_dir, &format!("{pfx}.self_attn.v_proj.weight"))?;
    let w_o_proj =
        load_exact_safetensor_matrix_2d(snapshot_dir, &format!("{pfx}.self_attn.o_proj.weight"))?;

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

    let head_dim = q_norm_scale.as_ref().map_or(config.head_dim, Vec::len);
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
            reason: format!(
                "Qwen3 layer {layer_idx} requires per-head q_norm.weight and k_norm.weight"
            ),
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

    let rotary_dim =
        ((head_dim as f64) * config.partial_rotary_factor.clamp(0.0, 1.0)).round() as usize;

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
    let w_gate = load_safetensor_matrix_2d(snapshot_dir, &format!("{pfx}.mlp.gate_proj.weight"))?;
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
