//! Geometry builders and live-gated GQA head selection for `portia-garak` organ recipes.

use crate::organ_recipe::{GarakDeltaNetLayerSpec, GarakDownstreamMlpSpec};
use crate::specs::{GarakCalibrationFamily, GarakPartition, GarakRoleSplit, GarakSolverError};
use crate::v2_concolic::readout_ds::state_mat;
use crate::GarakProbeFamily;
use portia_compiler::discovery::gqa_bus::GqaPointerLayer;
use portia_compiler::discovery::DownstreamSwigluBlock;
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{dot_f64, l2_norm, rms_norm_slice, StateMatrix};
use portia_compiler::solvers::deltanet_layer::{DeltaNetGateLayer, RetentionSchedule};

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

pub fn downstream_block_from_spec(
    ds: &GarakDownstreamMlpSpec,
    d: usize,
) -> Result<DownstreamSwigluBlock, GarakSolverError> {
    if ds.post_attn_norm_weight.len() != d {
        return Err(GarakSolverError::InvalidVectorLength {
            name: "downstream_mlp.post_attn_norm_weight".into(),
            expected_dim: d,
            actual: ds.post_attn_norm_weight.len(),
        });
    }
    let m_f = ds.w_gate.len();
    let wg = state_mat("downstream_mlp.w_gate", &ds.w_gate, Some(d))?;
    let wu = state_mat("downstream_mlp.w_up", &ds.w_up, Some(d))?;
    let wd = state_mat("downstream_mlp.w_down", &ds.w_down, Some(m_f))?;
    let scale: Vec<f64> = ds.post_attn_norm_weight.iter().map(|&w| 1.0 + w).collect();
    DownstreamSwigluBlock::from_raw_weights(ds.layer_idx, scale, wg, wu, &wd)
        .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))
}

pub fn deltanet_layer_from_spec(
    dn: &GarakDeltaNetLayerSpec,
    d: usize,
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
    let scale: Vec<f64> = dn.input_layernorm_weight.iter().map(|&w| 1.0 + w).collect();
    DeltaNetGateLayer::try_new(dn.layer_idx, d, dn.num_heads, scale, wa, wb, ret, wz).map_err(|e| {
        GarakSolverError::InvalidSplit {
            name: "deltanet_layer".into(),
            reason: e.to_string(),
        }
    })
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
