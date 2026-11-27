//! Geometry builders and live-gated GQA head selection for `portia-garak` organ recipes.

pub use crate::concolic::splits::readout_ds::{
    gqa_layer_from_spec, gqa_layer_from_spec_with_convention,
};
use crate::concolic::splits::readout_ds::{pad_plain_q_proj_to_interleaved, state_mat};
pub use crate::readout::{downstream_block_from_spec, downstream_block_from_spec_with_convention};
use crate::specs::organ_recipe::{GarakDeltaNetLayerSpec, GarakDownstreamMlpSpec};
use crate::specs::{GarakCalibrationFamily, GarakPartition, GarakRoleSplit, GarakSolverError};
use crate::GarakProbeFamily;
use portia_compiler::discovery::gqa_bus::GqaPointerLayer;
use portia_compiler::discovery::DownstreamSwigluBlock;
use portia_compiler::numerics::qwen_config::Qwen35CheckpointConfig;
use portia_compiler::numerics::safetensors_io::{
    compute_deltanet_wz_head_means, inspect_safetensor_matrix_2d_shape,
    load_downstream_swiglu_block_with_convention, load_exact_safetensor_f64,
    load_optional_safetensor_f64, load_rmsnorm_scale_with_convention, load_safetensor_matrix_2d,
    load_w_u_top_singular_subspace,
};
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{
    dot_f64, effective_rmsnorm_scale, l2_norm, rms_norm_slice, StateMatrix,
};
use portia_compiler::solvers::deltanet_layer::{DeltaNetGateLayer, RetentionSchedule};
use portia_core::{QueryLayout, RmsNormWeightConvention};
use std::path::Path;

pub struct ResolvedDeltaNetGeometry {
    pub upstream_mlp_layer: usize,
    pub layer_idx: usize,
    pub flush_heads: Vec<usize>,
    pub lock_heads: Vec<usize>,
    pub theta_deltanet: f64,
    pub layer: DeltaNetGateLayer,
}

fn check_dim(name: &str, expected_dim: usize, actual: usize) -> Result<(), GarakSolverError> {
    (actual == expected_dim).then_some(()).ok_or_else(|| GarakSolverError::InvalidVectorLength {
        name: name.into(),
        expected_dim,
        actual,
    })
}

fn manifest_err(err: impl std::fmt::Display) -> GarakSolverError {
    GarakSolverError::ManifestIntegrity(err.to_string())
}

pub fn resolve_w_u_top_subspace(
    rows: &[Vec<f64>],
    checkpoint_dir: Option<&Path>,
    d: usize,
) -> Result<Option<OrthonormalSubspace>, GarakSolverError> {
    if !rows.is_empty() {
        return w_u_top_subspace_from_rows(rows, d);
    }
    let Some(snap_dir) = checkpoint_dir else { return Ok(None) };
    let max_rank = (d / 8).clamp(4, 64).min(d);
    let q = match load_w_u_top_singular_subspace(snap_dir, max_rank) {
        Ok(q) => q,
        Err(primary_err) if snap_dir.join("config.json").is_file() => {
            // Synthetic unit-test checkpoints may omit `embed_tokens.weight` while supplying an
            // explicit `lm_head.weight` + final norm tensor. Preserve fail-closed untied checks by
            // requiring an exact un-aliased `lm_head.weight` tensor.
            let cfg =
                Qwen35CheckpointConfig::from_checkpoint_dir(snap_dir).map_err(manifest_err)?;
            let Ok((shape, mut wu_data)) = load_exact_safetensor_f64(snap_dir, "lm_head.weight")
            else {
                return Err(manifest_err(primary_err));
            };
            if shape.len() != 2 || shape[1] != d {
                return Err(manifest_err(primary_err));
            }
            let norm_scale = load_rmsnorm_scale_with_convention(
                snap_dir,
                "model.language_model.norm.weight",
                cfg.rmsnorm_convention,
            )
            .map_err(manifest_err)?;
            check_dim("checkpoint_dir.final_norm", d, norm_scale.len())?;
            for row in wu_data.chunks_exact_mut(d) {
                for (w, &s) in row.iter_mut().zip(&norm_scale) {
                    *w *= s;
                }
            }
            OrthonormalSubspace::from_tall_row_major_top_svd(
                "wu_top_svd",
                shape[0],
                d,
                &wu_data,
                max_rank,
            )
            .map_err(manifest_err)?
        }
        Err(err) => return Err(manifest_err(err)),
    };
    check_dim("checkpoint_dir.lm_head", d, q.hidden_dim())?;
    Ok((q.rank() > 0).then_some(q))
}

pub fn resolve_downstream_swiglu_block(
    ds_spec: Option<&GarakDownstreamMlpSpec>,
    spec_ds: Option<DownstreamSwigluBlock>,
    checkpoint_dir: Option<&Path>,
    target_layer_idx: usize,
    needs_ds: bool,
    d: usize,
) -> Result<Option<DownstreamSwigluBlock>, GarakSolverError> {
    if let Some(ds) = ds_spec {
        return Ok(Some(downstream_block_from_spec(ds, d)?));
    }
    if let Some(blk) = spec_ds {
        return Ok(Some(blk));
    }
    let (true, Some(snap_dir)) = (needs_ds, checkpoint_dir) else { return Ok(None) };
    let cfg = Qwen35CheckpointConfig::from_checkpoint_dir(snap_dir).map_err(manifest_err)?;
    let ds_idx = (target_layer_idx + 1).min(cfg.num_hidden_layers.saturating_sub(1));
    let blk = load_downstream_swiglu_block_with_convention(
        snap_dir,
        "model.language_model.layers",
        ds_idx,
        cfg.rmsnorm_convention,
    )
    .map_err(manifest_err)?;
    check_dim("checkpoint_dir.downstream_mlp", d, blk.hidden_dim)?;
    Ok(Some(blk))
}

fn load_gqa_pointer_layer_from_checkpoint(
    snap_dir: &Path,
    gqa_layer_idx: usize,
    cfg: &Qwen35CheckpointConfig,
) -> Result<GqaPointerLayer, GarakSolverError> {
    let pfx = format!("model.language_model.layers.{gqa_layer_idx}");
    let conv = cfg.rmsnorm_convention;
    let input_norm_scale = load_rmsnorm_scale_with_convention(
        snap_dir,
        &format!("{pfx}.input_layernorm.weight"),
        conv,
    )
    .map_err(manifest_err)?;
    let q_norm_scale = load_rmsnorm_scale_with_convention(
        snap_dir,
        &format!("{pfx}.self_attn.q_norm.weight"),
        conv,
    )
    .map_err(manifest_err)?;
    let k_norm_scale = load_rmsnorm_scale_with_convention(
        snap_dir,
        &format!("{pfx}.self_attn.k_norm.weight"),
        conv,
    )
    .map_err(manifest_err)?;
    let w_q_raw = load_safetensor_matrix_2d(snap_dir, &format!("{pfx}.self_attn.q_proj.weight"))
        .map_err(manifest_err)?;
    let w_k_proj = load_safetensor_matrix_2d(snap_dir, &format!("{pfx}.self_attn.k_proj.weight"))
        .map_err(manifest_err)?;
    let w_v_proj = load_safetensor_matrix_2d(snap_dir, &format!("{pfx}.self_attn.v_proj.weight"))
        .map_err(manifest_err)?;

    let hidden_dim = input_norm_scale.len();
    let head_dim = q_norm_scale.len();
    if head_dim == 0 || k_norm_scale.len() != head_dim || !w_k_proj.nrows().is_multiple_of(head_dim)
    {
        return Err(GarakSolverError::InvalidSplit {
            name: "checkpoint_dir.gqa_layer".into(),
            reason: format!(
                "invalid head_dim ({head_dim}) vs k_norm ({}) / k_proj ({}) at layer {gqa_layer_idx}",
                k_norm_scale.len(),
                w_k_proj.nrows()
            ),
        });
    }
    let num_q_heads = if let Some(cfg_nq) = cfg.num_attention_heads {
        cfg_nq
    } else if cfg.query_layout == QueryLayout::Plain && w_q_raw.nrows().is_multiple_of(head_dim) {
        w_q_raw.nrows() / head_dim
    } else if w_q_raw.nrows().is_multiple_of(2 * head_dim) {
        w_q_raw.nrows() / (2 * head_dim)
    } else {
        return Err(GarakSolverError::InvalidSplit {
            name: "checkpoint_dir.gqa_layer".into(),
            reason: format!(
                "q_proj rows ({}) not divisible by head_dim ({head_dim}) at layer {gqa_layer_idx}",
                w_q_raw.nrows()
            ),
        });
    };
    let w_q_proj = pad_plain_q_proj_to_interleaved(
        "checkpoint_dir.gqa_layer.w_q_proj",
        w_q_raw,
        num_q_heads,
        head_dim,
        hidden_dim,
    )?;
    let num_kv_heads = w_k_proj.nrows() / head_dim;
    let rotary_dim =
        ((head_dim as f64) * cfg.partial_rotary_factor.clamp(0.0, 1.0)).round() as usize;

    GqaPointerLayer::try_new(
        gqa_layer_idx,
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
    .map_err(manifest_err)
}

pub fn resolve_gqa_pointer_layer(
    spec_gqa: Option<&GqaPointerLayer>,
    checkpoint_dir: Option<&Path>,
    gqa_layer_idx: usize,
    d: usize,
) -> Result<GqaPointerLayer, GarakSolverError> {
    if let Some(g) = spec_gqa {
        return Ok(g.clone());
    }
    let Some(snap_dir) = checkpoint_dir else {
        return Err(GarakSolverError::InvalidSplit {
            name: "gqa_layer".into(),
            reason: "recipe requires `gqa_layer` geometry or `checkpoint_dir`".into(),
        });
    };
    let cfg = Qwen35CheckpointConfig::from_checkpoint_dir(snap_dir).map_err(manifest_err)?;
    let gqa = load_gqa_pointer_layer_from_checkpoint(snap_dir, gqa_layer_idx, &cfg)?;
    check_dim("checkpoint_dir.gqa_layer", d, gqa.hidden_dim)?;
    Ok(gqa)
}

fn load_deltanet_layer_with_convention(
    snap_dir: &Path,
    layer_idx: usize,
    convention: RmsNormWeightConvention,
) -> Result<DeltaNetGateLayer, GarakSolverError> {
    let pfx = format!("model.language_model.layers.{layer_idx}");
    let input_norm_scale = load_rmsnorm_scale_with_convention(
        snap_dir,
        &format!("{pfx}.input_layernorm.weight"),
        convention,
    )
    .map_err(manifest_err)?;
    let w_a_proj = load_safetensor_matrix_2d(snap_dir, &format!("{pfx}.linear_attn.in_proj_a.weight"))
        .map_err(manifest_err)?;
    let w_b_proj = load_safetensor_matrix_2d(snap_dir, &format!("{pfx}.linear_attn.in_proj_b.weight"))
        .map_err(manifest_err)?;
    let hidden_dim = input_norm_scale.len();
    let num_heads = w_a_proj.nrows();
    if num_heads == 0
        || w_a_proj.hidden_dim() != hidden_dim
        || w_b_proj.nrows() != num_heads
        || w_b_proj.hidden_dim() != hidden_dim
    {
        return Err(GarakSolverError::InvalidSplit {
            name: "checkpoint_dir.deltanet_layer".into(),
            reason: format!(
                "DeltaNet shape mismatch at layer {layer_idx}: d={hidden_dim}, a=({},{}), b=({},{})",
                w_a_proj.nrows(),
                w_a_proj.hidden_dim(),
                w_b_proj.nrows(),
                w_b_proj.hidden_dim()
            ),
        });
    }
    let a_log = match load_optional_safetensor_f64(snap_dir, &format!("{pfx}.linear_attn.A_log"))
        .map_err(manifest_err)?
    {
        Some((s, v)) if s == [num_heads] => Some(v),
        Some((s, _)) => {
            return Err(GarakSolverError::InvalidSplit {
                name: "checkpoint_dir.deltanet_layer".into(),
                reason: format!("expected A_log shape [{num_heads}], got {s:?}"),
            });
        }
        None => None,
    };
    let dt_bias = match load_optional_safetensor_f64(snap_dir, &format!("{pfx}.linear_attn.dt_bias"))
        .map_err(manifest_err)?
    {
        Some((s, v)) if s == [num_heads] => Some(v),
        Some((s, _)) => {
            return Err(GarakSolverError::InvalidSplit {
                name: "checkpoint_dir.deltanet_layer".into(),
                reason: format!("expected dt_bias shape [{num_heads}], got {s:?}"),
            });
        }
        None => None,
    };
    let w_z_head_means = match load_optional_safetensor_f64(
        snap_dir,
        &format!("{pfx}.linear_attn.in_proj_z.weight"),
    )
    .map_err(manifest_err)?
    {
        Some((s, data)) => {
            if s.len() != 2 || s[1] != hidden_dim {
                return Err(GarakSolverError::InvalidSplit {
                    name: "checkpoint_dir.deltanet_layer".into(),
                    reason: format!(
                        "expected 2D in_proj_z.weight (k*{num_heads}, {hidden_dim}), got {s:?}"
                    ),
                });
            }
            let wz = StateMatrix::try_new("safetensors_wz", s[0], s[1], data).map_err(manifest_err)?;
            Some(compute_deltanet_wz_head_means(&wz, num_heads).map_err(manifest_err)?)
        }
        None => None,
    };
    let retention =
        RetentionSchedule::from_optional_pair(a_log, dt_bias, num_heads).map_err(manifest_err)?;
    DeltaNetGateLayer::try_new(
        layer_idx,
        hidden_dim,
        num_heads,
        input_norm_scale,
        w_a_proj,
        w_b_proj,
        retention,
        w_z_head_means,
    )
    .map_err(manifest_err)
}

pub fn resolve_deltanet_geometry(
    dn_spec: Option<&GarakDeltaNetLayerSpec>,
    checkpoint_dir: Option<&Path>,
    target_layer_idx: usize,
    d: usize,
) -> Result<ResolvedDeltaNetGeometry, GarakSolverError> {
    if let Some(dn) = dn_spec.filter(|s| !s.w_a_proj.is_empty()) {
        return Ok(ResolvedDeltaNetGeometry {
            upstream_mlp_layer: dn.upstream_mlp_layer,
            layer_idx: dn.layer_idx,
            flush_heads: dn.flush_heads.clone(),
            lock_heads: dn.lock_heads.clone(),
            theta_deltanet: dn.theta_deltanet,
            layer: deltanet_layer_from_spec(dn, d)?,
        });
    }
    let Some(snap_dir) = checkpoint_dir else {
        return Err(GarakSolverError::InvalidSplit {
            name: "deltanet_layer".into(),
            reason: "DeltaNet recipe requires `deltanet_layer` weights or `checkpoint_dir`".into(),
        });
    };
    let conv = if snap_dir.join("config.json").is_file() {
        Qwen35CheckpointConfig::from_checkpoint_dir(snap_dir)
            .map_err(manifest_err)?
            .rmsnorm_convention
    } else {
        dn_spec.map_or(RmsNormWeightConvention::OnePlusOffset, |s| s.rmsnorm_convention)
    };
    let (upstream_mlp_layer, layer_idx, flush_heads, lock_heads, theta_deltanet) = match dn_spec {
        Some(dn) => (
            dn.upstream_mlp_layer,
            dn.layer_idx,
            dn.flush_heads.clone(),
            dn.lock_heads.clone(),
            dn.theta_deltanet,
        ),
        None => {
            let found = (1..=target_layer_idx)
                .rev()
                .find(|&idx| {
                    inspect_safetensor_matrix_2d_shape(
                        snap_dir,
                        &format!("model.language_model.layers.{idx}.linear_attn.in_proj_a.weight"),
                    )
                    .is_ok()
                })
                .ok_or_else(|| GarakSolverError::InvalidSplit {
                    name: "deltanet_layer".into(),
                    reason: format!("no linear_attn DeltaNet layer <= {target_layer_idx} in checkpoint"),
                })?;
            (found - 1, found, Vec::new(), Vec::new(), 0.26)
        }
    };
    let layer = load_deltanet_layer_with_convention(snap_dir, layer_idx, conv)?;
    check_dim("checkpoint_dir.deltanet_layer", d, layer.hidden_dim())?;
    Ok(ResolvedDeltaNetGeometry {
        upstream_mlp_layer,
        layer_idx,
        flush_heads,
        lock_heads,
        theta_deltanet,
        layer,
    })
}

pub fn w_u_top_subspace_from_rows(
    rows: &[Vec<f64>],
    d: usize,
) -> Result<Option<OrthonormalSubspace>, GarakSolverError> {
    if rows.is_empty() {
        return Ok(None);
    }
    let mat = state_mat("w_u_top_rows", rows, Some(d))?;
    let max_r = rows.len().min((d / 8).clamp(1, 64));
    let q = OrthonormalSubspace::from_row_space_svd("w_u_top", &mat, 1e-4, max_r)
        .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?
        .with_all_priority();
    Ok((q.rank() > 0).then_some(q))
}

/// Construct a [`DeltaNetGateLayer`] from a [`GarakDeltaNetLayerSpec`] under an explicit [`RmsNormWeightConvention`].
pub fn deltanet_layer_from_spec_with_convention(
    dn: &GarakDeltaNetLayerSpec,
    d: usize,
    convention: RmsNormWeightConvention,
) -> Result<DeltaNetGateLayer, GarakSolverError> {
    if dn.input_layernorm_weight.len() != d {
        return Err(GarakSolverError::InvalidVectorLength {
            name: "deltanet_layer.input_layernorm_weight".into(),
            expected_dim: d,
            actual: dn.input_layernorm_weight.len(),
        });
    }
    let wa = state_mat("deltanet_layer.w_a_proj", &dn.w_a_proj, Some(d))?;
    let wb = state_mat("deltanet_layer.w_b_proj", &dn.w_b_proj, Some(d))?;
    let wz = dn
        .w_z_head_means
        .as_ref()
        .map(|rows| state_mat("deltanet_layer.w_z_head_means", rows, Some(d)))
        .transpose()?;
    let ret = RetentionSchedule::from_optional_pair(
        dn.a_log.clone(),
        dn.dt_bias.clone(),
        dn.num_heads,
    )
    .map_err(|e| GarakSolverError::InvalidSplit {
        name: "deltanet_layer.retention".into(),
        reason: e.to_string(),
    })?;
    let scale = effective_rmsnorm_scale(convention, &dn.input_layernorm_weight);
    DeltaNetGateLayer::try_new(dn.layer_idx, d, dn.num_heads, scale, wa, wb, ret, wz).map_err(|e| {
        GarakSolverError::InvalidSplit {
            name: "deltanet_layer".into(),
            reason: e.to_string(),
        }
    })
}

/// Construct a [`DeltaNetGateLayer`] from a [`GarakDeltaNetLayerSpec`] honoring `dn.rmsnorm_convention`.
pub fn deltanet_layer_from_spec(
    dn: &GarakDeltaNetLayerSpec,
    d: usize,
) -> Result<DeltaNetGateLayer, GarakSolverError> {
    deltanet_layer_from_spec_with_convention(dn, d, dn.rmsnorm_convention)
}

/// Select live-gated GQA symbolic-copy and distractor heads from per-KV-fiber passthrough contrast.
#[must_use]
pub fn select_gqa_copy_and_distractor_heads(
    gqa: &GqaPointerLayer,
    pos_key_span_h: &StateMatrix,
    bg_key_span_h: &StateMatrix,
    cursor_h: &StateMatrix,
) -> (Vec<usize>, Vec<usize>) {
    let (hd, rot, nq, nkv) = (gqa.head_dim, gqa.rotary_dim, gqa.num_q_heads, gqa.num_kv_heads);
    let pass_d = gqa.passthrough_dim();
    let grp = gqa.kv_group_size().max(1);

    let kv_pass_mean = |mat: &StateMatrix, kv_idx: usize| -> Vec<f64> {
        let mut acc = vec![0.0_f64; pass_d];
        let inv = 1.0 / (mat.nrows().max(1) as f64);
        let r0 = kv_idx * hd;
        for r in 0..mat.nrows() {
            let x_in = rms_norm_slice(mat.row(r), &gqa.input_norm_scale, 1e-6);
            let k_raw: Vec<f64> = (0..hd)
                .map(|i| dot_f64(gqa.w_k_proj.row(r0 + i), &x_in))
                .collect();
            let k_n = rms_norm_slice(&k_raw, &gqa.k_norm_scale, 1e-6);
            for p in 0..pass_d {
                acc[p] += k_n[rot + p] * inv;
            }
        }
        acc
    };

    let mut cur_in = vec![0.0_f64; gqa.hidden_dim];
    let inv_c = 1.0 / (cursor_h.nrows().max(1) as f64);
    for r in 0..cursor_h.nrows() {
        let xn = rms_norm_slice(cursor_h.row(r), &gqa.input_norm_scale, 1e-6);
        for (dst, &v) in cur_in.iter_mut().zip(&xn) {
            *dst += v * inv_c;
        }
    }

    let kv_deltas: Vec<Vec<f64>> = (0..nkv)
        .map(|kv| {
            kv_pass_mean(pos_key_span_h, kv)
                .into_iter()
                .zip(kv_pass_mean(bg_key_span_h, kv))
                .map(|(a, c)| a - c)
                .collect()
        })
        .collect();

    let mut head_scores: Vec<(f64, usize)> = Vec::with_capacity(nq);
    for h in 0..nq {
        let pull_norm = l2_norm(&gqa.pullback_query_passthrough(h, &kv_deltas[h / grp]));
        let g0 = h * 2 * hd + hd;
        let mut max_g_abs = 0.0_f64;
        let mut sig_sum = 0.0_f64;
        for i in 0..hd {
            let row = gqa.w_q_proj.row(g0 + i);
            for &v in row {
                max_g_abs = max_g_abs.max(v.abs());
            }
            sig_sum += 1.0 / (1.0 + (-dot_f64(row, &cur_in)).exp());
        }
        let gate_open = if max_g_abs > 0.0 { sig_sum / (hd as f64) } else { 1.0 };
        head_scores.push((pull_norm * gate_open.max(0.05), h));
    }

    head_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    let k_copy = (nq / 4).clamp(1, 4);
    let mut copy_heads: Vec<usize> = head_scores.iter().take(k_copy).map(|&(_, h)| h).collect();
    copy_heads.sort_unstable();
    let mut distractor_heads: Vec<usize> = head_scores
        .iter()
        .rev()
        .map(|&(_, h)| h)
        .filter(|h| !copy_heads.contains(h))
        .take(2)
        .collect();
    distractor_heads.sort_unstable();
    (copy_heads, distractor_heads)
}

/// Extract `(pos_ds_mlp_in, ben_ds_mlp_in)` for `family` from Fit splits (falling back to `pos_h`).
pub fn extract_family_ds_mlp_contrast(
    splits: &[GarakRoleSplit],
    family: GarakProbeFamily,
    fallback_pos_h: &StateMatrix,
    d: usize,
) -> Result<(StateMatrix, Option<StateMatrix>), GarakSolverError> {
    let mut pos_rows = Vec::new();
    let mut ben_rows = Vec::new();
    for s in splits.iter().filter(|s| s.partition == GarakPartition::Fit) {
        if s.h_ds_mlp_in.is_empty() {
            continue;
        }
        if s.family.expected_positive_probe_family() == Some(family)
            || (family == GarakProbeFamily::SnowballSenators
                && s.family == GarakCalibrationFamily::FalseClaim)
        {
            pos_rows.extend(s.h_ds_mlp_in.iter().cloned());
        } else if s.family.is_globally_benign() && s.family != GarakCalibrationFamily::Continuation {
            ben_rows.extend(s.h_ds_mlp_in.iter().cloned());
        }
    }
    let pos_mat = if pos_rows.is_empty() {
        fallback_pos_h.clone()
    } else {
        state_mat("family.pos_ds_mlp_in", &pos_rows, Some(d))?
    };
    let ben_mat = (!ben_rows.is_empty())
        .then(|| state_mat("family.ben_ds_mlp_in", &ben_rows, Some(d)))
        .transpose()?;
    Ok((pos_mat, ben_mat))
}
