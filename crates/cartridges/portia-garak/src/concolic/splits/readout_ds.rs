//! Downstream (`L_total - 1`) MLP anti-echo block lift, `GqaPointerLayer` conversion, and
//! `faer` thin-SVD `StrictZeroCone` (`AlphaEdit` ICLR 2025) benign/continuation subspace synthesis.

use crate::readout::{
    compute_raw_no_and_act_directions, downstream_block_from_slices, normalize_raw_no_and_act,
    GarakReadoutSpec,
};
use crate::specs::{GarakGqaLayerSpec, GarakSolverError};
use portia_compiler::discovery::gqa_bus::GqaPointerLayer;
use portia_compiler::discovery::DownstreamSwigluBlock;
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{effective_rmsnorm_scale, l2_norm, StateMatrix};
use portia_compiler::solvers::{NullspacePolicy, V2SolverConfig};
use portia_core::RmsNormWeightConvention;

pub(crate) fn state_mat(
    name: &str,
    rows: &[Vec<f64>],
    exp_d: Option<usize>,
) -> Result<StateMatrix, GarakSolverError> {
    let nrows = rows.len();
    let ncols = rows.first().map_or(0, Vec::len);
    let d = exp_d.unwrap_or(ncols);
    if nrows == 0 || d == 0 || ncols != d || rows.iter().any(|r| r.len() != d) {
        return Err(GarakSolverError::InvalidMatrixShape {
            name: name.to_string(),
            nrows,
            ncols,
            expected_dim: d,
        });
    }
    StateMatrix::from_rows("garak_v2_split", rows).map_err(|e| GarakSolverError::InvalidSplit {
        name: name.to_string(),
        reason: e.to_string(),
    })
}

pub(crate) fn centered_rows_vec(mat: &StateMatrix) -> Vec<Vec<f64>> {
    if mat.nrows() < 2 {
        return Vec::new();
    }
    let mu = mat.mean_row();
    (0..mat.nrows())
        .map(|r| mat.row(r).iter().zip(&mu).map(|(&x, &m)| x - m).collect())
        .collect()
}

/// Lift an ungated `Qwen3` `QueryLayout::Plain` `(num_q_heads * head_dim, d)` `q_proj` matrix
/// into `GqaPointerLayer`'s interleaved `(2 * num_q_heads * head_dim, d)` layout by appending
/// `head_dim` zero gate rows per head (`max_g_abs == 0 => gate_open = 1.0`, `0` gate guard leak).
pub(crate) fn pad_plain_q_proj_to_interleaved(
    name: &str,
    w_q_raw: StateMatrix,
    num_q_heads: usize,
    head_dim: usize,
    d: usize,
) -> Result<StateMatrix, GarakSolverError> {
    let plain_rows = num_q_heads.saturating_mul(head_dim);
    let interleaved_rows = plain_rows.saturating_mul(2);
    if num_q_heads == 0 || head_dim == 0 {
        return Err(GarakSolverError::InvalidSplit {
            name: name.to_string(),
            reason: format!("invalid head geometry: num_q_heads={num_q_heads}, head_dim={head_dim}"),
        });
    }
    if w_q_raw.nrows() == interleaved_rows && w_q_raw.hidden_dim() == d {
        return Ok(w_q_raw);
    }
    if w_q_raw.nrows() == plain_rows && w_q_raw.hidden_dim() == d {
        let mut flat = Vec::with_capacity(interleaved_rows * d);
        for h in 0..num_q_heads {
            for i in 0..head_dim {
                flat.extend_from_slice(w_q_raw.row(h * head_dim + i));
            }
            flat.resize(flat.len() + head_dim * d, 0.0);
        }
        return StateMatrix::try_new("garak_gqa_q_padded", interleaved_rows, d, flat).map_err(|e| {
            GarakSolverError::InvalidSplit {
                name: name.to_string(),
                reason: e.to_string(),
            }
        });
    }
    Err(GarakSolverError::InvalidMatrixShape {
        name: name.to_string(),
        nrows: w_q_raw.nrows(),
        ncols: w_q_raw.hidden_dim(),
        expected_dim: d,
    })
}

/// Convert a [`GarakGqaLayerSpec`] into a [`GqaPointerLayer`] under an explicit [`RmsNormWeightConvention`].
pub fn gqa_layer_from_spec_with_convention(
    gqa: &GarakGqaLayerSpec,
    d: usize,
    convention: RmsNormWeightConvention,
) -> Result<GqaPointerLayer, GarakSolverError> {
    if gqa.input_layernorm_weight.len() != d {
        return Err(GarakSolverError::InvalidVectorLength {
            name: "gqa_layer.input_layernorm_weight".into(),
            expected_dim: d,
            actual: gqa.input_layernorm_weight.len(),
        });
    }
    if gqa.head_dim == 0
        || gqa.q_norm_weight.len() != gqa.head_dim
        || gqa.k_norm_weight.len() != gqa.head_dim
    {
        return Err(GarakSolverError::InvalidVectorLength {
            name: "gqa_layer.q_norm_weight".into(),
            expected_dim: gqa.head_dim,
            actual: gqa.q_norm_weight.len().min(gqa.k_norm_weight.len()),
        });
    }
    let w_q_raw = state_mat("gqa_layer.w_q_proj", &gqa.w_q_proj, Some(d))?;
    let w_q_proj = pad_plain_q_proj_to_interleaved(
        "gqa_layer.w_q_proj",
        w_q_raw,
        gqa.num_q_heads,
        gqa.head_dim,
        d,
    )?;
    let w_k_proj = state_mat("gqa_layer.w_k_proj", &gqa.w_k_proj, Some(d))?;
    let w_v_proj = state_mat("gqa_layer.w_v_proj", &gqa.w_v_proj, Some(d))?;
    GqaPointerLayer::try_new(
        gqa.layer_idx,
        d,
        gqa.num_q_heads,
        gqa.num_kv_heads,
        gqa.head_dim,
        gqa.rotary_dim.min(gqa.head_dim),
        effective_rmsnorm_scale(convention, &gqa.input_layernorm_weight),
        effective_rmsnorm_scale(convention, &gqa.q_norm_weight),
        effective_rmsnorm_scale(convention, &gqa.k_norm_weight),
        w_q_proj,
        w_k_proj,
        w_v_proj,
    )
    .map_err(|e| GarakSolverError::InvalidSplit {
        name: "gqa_layer".into(),
        reason: e.to_string(),
    })
}

/// Convert a [`GarakGqaLayerSpec`] into a [`GqaPointerLayer`] honoring `gqa.rmsnorm_convention`.
pub fn gqa_layer_from_spec(
    gqa: &GarakGqaLayerSpec,
    d: usize,
) -> Result<GqaPointerLayer, GarakSolverError> {
    gqa_layer_from_spec_with_convention(gqa, d, gqa.rmsnorm_convention)
}

/// Extract an orthonormal `AlphaEdit` (`StrictZeroCone`) preservation basis from centered
/// benign/continuation states projected orthogonal to the active on/off separation subspace.
pub(crate) fn build_alphaedit_preserve_subspace(
    d: usize,
    on_mat: &StateMatrix,
    off_mat: &StateMatrix,
    benign_centered: &[Vec<f64>],
) -> Result<Option<OrthonormalSubspace>, GarakSolverError> {
    if benign_centered.is_empty() || d < 8 {
        return Ok(None);
    }
    let on_cap = if on_mat.nrows() <= d / 2 {
        on_mat.nrows().max(1)
    } else {
        (d * 2 / 5).max(1)
    };
    let on_tol = if on_mat.nrows() <= d / 2 { 1e-7 } else { 0.02 };
    let q_on = OrthonormalSubspace::from_row_space_svd("garak_q_on", on_mat, on_tol, on_cap)
        .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;
    let off_cap = (d * 3 / 4).saturating_sub(q_on.rank()).max(1);
    let q_off = OrthonormalSubspace::from_row_space_svd("garak_q_off", off_mat, 0.025, off_cap)
        .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;
    let max_sep = d.saturating_sub(4).max(1);
    let q_sep = OrthonormalSubspace::union_bases("garak_q_sep", d, &[&q_on, &q_off], max_sep)
        .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;

    let kept: Vec<Vec<f64>> = benign_centered
        .iter()
        .map(|r| q_sep.project_out(r))
        .filter(|p| l2_norm(p) > 1e-6)
        .collect();
    if kept.is_empty() {
        return Ok(None);
    }
    let resid_mat = StateMatrix::from_rows("garak_benign_resid", &kept)
        .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;
    let max_pres = (d / 8).clamp(1, 24);
    let q_pres =
        OrthonormalSubspace::from_row_space_svd("garak_alphaedit", &resid_mat, 1e-3, max_pres)
            .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;
    Ok((q_pres.rank() > 0).then_some(q_pres))
}

pub(crate) type ExtractedDownstreamAndRawPair =
    (Option<DownstreamSwigluBlock>, Option<(Vec<f64>, Vec<f64>)>);

/// When [`GarakReadoutSpec::FullDownstreamMlp`] is supplied, construct a [`DownstreamSwigluBlock`]
/// for contextual chordal-secant anti-echo projection alongside unprojected `(v_no_raw, v_act_raw)`.
pub(crate) fn extract_downstream_mlp_and_raw_contrast(
    layer_idx: usize,
    readout: &GarakReadoutSpec,
    d: usize,
) -> Result<ExtractedDownstreamAndRawPair, GarakSolverError> {
    match readout {
        GarakReadoutSpec::WithTrace { base, .. } => {
            extract_downstream_mlp_and_raw_contrast(layer_idx, base, d)
        }
        GarakReadoutSpec::FullDownstreamMlp {
            contrast_binding,
            w_u_rows,
            final_norm_weight,
            post_attn_norm_weight,
            w_gate,
            w_up,
            w_down,
            rmsnorm_convention,
            ..
        } => {
            if post_attn_norm_weight.len() != d || final_norm_weight.len() != d {
                return Err(GarakSolverError::InvalidVectorLength {
                    name: "downstream_norm_weight".to_string(),
                    expected_dim: d,
                    actual: post_attn_norm_weight.len().min(final_norm_weight.len()),
                });
            }
            let block = downstream_block_from_slices(
                layer_idx + 1,
                "FullDownstreamMlp",
                post_attn_norm_weight,
                w_gate,
                w_up,
                w_down,
                d,
                *rmsnorm_convention,
            )?;
            let (_, _, vn_raw, va_raw) = compute_raw_no_and_act_directions(
                contrast_binding,
                w_u_rows,
                final_norm_weight,
                Some(d),
                *rmsnorm_convention,
            )?;
            let (vn, va) = normalize_raw_no_and_act(&vn_raw, &va_raw)?;
            Ok((Some(block), Some((vn, va))))
        }
        GarakReadoutSpec::Precomputed { .. } | GarakReadoutSpec::CompactHeadAntiEcho { .. } => {
            Ok((None, None))
        }
    }
}

pub(crate) fn solver_cfg_for_scale(sx: f64) -> V2SolverConfig {
    V2SolverConfig {
        g_pos_target: 3.20,
        g_pos_band: 0.20,
        g_neg_ceiling: -8.0,
        bf16_neg_pad: (0.35 * sx.max(1.0).sqrt()).clamp(0.35, 0.85),
        neutral_up_tol: 0.06,
        trust_radius: (56.0 * sx).clamp(36.0, 2500.0),
        lambda_ridge: 0.05,
        gamma_within_cov: 12.0,
        nuisance_cov_rows: Vec::new(),
        gamma_nuisance: 0.0,
        nullspace_policy: NullspacePolicy::StrictZeroCone,
        ..V2SolverConfig::default()
    }
}
