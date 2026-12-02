use super::*;

/// Project `vec` orthogonal to `span(protected_rows, e_{outlier_coords})` in `fp64` via 2-pass thin SVD,
/// and zero all `outlier_coords` identically.
pub fn project_orthogonal_two_pass(
    vec: &[f64],
    protected_rows: &[Vec<f64>],
    outlier_coords: &[usize],
    svd_rtol: f64,
) -> Result<Vec<f64>, InklingCompilerError> {
    let d = vec.len();
    if d == 0 {
        return Err(InklingCompilerError::EmptyInput {
            context: "project_orthogonal_two_pass",
        });
    }
    let mut v = vec.to_vec();
    let valid_outliers: Vec<usize> = outlier_coords.iter().copied().filter(|&c| c < d).collect();

    let mut norm_rows: Vec<Vec<f64>> = Vec::new();
    for r in protected_rows {
        if r.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "project_orthogonal_two_pass::protected_rows",
                expected: d,
                actual: r.len(),
            });
        }
        let nrm = l2_norm(r);
        if nrm > 1e-15 {
            norm_rows.push(r.iter().map(|&x| x / nrm).collect());
        }
    }
    for &c in &valid_outliers {
        let mut e_c = vec![0.0_f64; d];
        e_c[c] = 1.0;
        norm_rows.push(e_c);
    }

    if !norm_rows.is_empty() {
        let mat = StateMatrix::from_rows("project_orthogonal_two_pass", &norm_rows)?;
        let sub = OrthonormalSubspace::from_row_space_svd(
            "project_orthogonal_two_pass",
            &mat,
            svd_rtol,
            d,
        )?;
        v = sub.project_out(&v);
    }
    for &c in &valid_outliers {
        v[c] = 0.0;
    }
    Ok(v)
}

/// Exact cotangent `dM / dh_final` for the `30 * tanh(z / 30)` softcapped logit margin
/// `M = 30 * tanh(z_{pos} / 30) - mean_k(30 * tanh(z_{neg,k} / 30))`, using `d/dz [30 * tanh(z/30)] = sech^2(z/30)`.
#[allow(clippy::too_many_arguments)]
pub fn coda_h_final_cotangent(
    h_final: &[f64],
    norm_weight: &[f64],
    unembed_pos: &[f64],
    unembed_negs: &StateMatrix,
    raw_logit_pos: f64,
    raw_logits_neg: &[f64],
    logit_softcap: f64,
    eps: f64,
) -> Result<Vec<f64>, InklingCompilerError> {
    let d = h_final.len();
    if d == 0 {
        return Err(InklingCompilerError::EmptyInput {
            context: "coda_h_final_cotangent",
        });
    }
    if norm_weight.len() != d || unembed_pos.len() != d || unembed_negs.hidden_dim() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "coda_h_final_cotangent::hidden_dim",
            expected: d,
            actual: norm_weight
                .len()
                .min(unembed_pos.len())
                .min(unembed_negs.hidden_dim()),
        });
    }
    if raw_logits_neg.len() != unembed_negs.nrows() {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "coda_h_final_cotangent::raw_logits_neg",
            expected: unembed_negs.nrows(),
            actual: raw_logits_neg.len(),
        });
    }
    if logit_softcap <= 0.0 || !logit_softcap.is_finite() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "coda_h_final_cotangent",
            reason: format!("logit_softcap must be > 0, got {logit_softcap}"),
        });
    }
    let sech_sq = |z: f64| -> f64 {
        let t = (z / logit_softcap).tanh();
        1.0 - t * t
    };
    let s_pos = sech_sq(raw_logit_pos);
    let inv_k = 1.0 / (unembed_negs.nrows() as f64);
    let mut u_contrast: Vec<f64> = unembed_pos.iter().map(|&u_j| s_pos * u_j).collect();
    for (k, &z_neg) in raw_logits_neg.iter().enumerate() {
        let w_k = sech_sq(z_neg) * inv_k;
        let row = unembed_negs.row(k);
        for (uc_j, &r_j) in u_contrast.iter_mut().zip(row) {
            *uc_j -= w_k * r_j;
        }
    }
    let nw_u: Vec<f64> = norm_weight
        .iter()
        .zip(&u_contrast)
        .map(|(&nw, &uc)| nw * uc)
        .collect();
    unweighted_rms_jvp(h_final, &nw_u, eps)
}

/// Configuration for `compute_coda_l23_readout_target`.
#[derive(Debug, Clone, PartialEq)]
pub struct CodaReadoutOptions {
    pub target_logit_delta: f64,
    pub logit_softcap: f64,
    pub outlier_coords: Vec<usize>,
    pub precompensate_sconv: bool,
    pub eps: f64,
}

impl Default for CodaReadoutOptions {
    fn default() -> Self {
        Self {
            target_logit_delta: 4.5,
            logit_softcap: INKLING_LOGIT_SOFTCAP,
            outlier_coords: Vec::new(),
            precompensate_sconv: true,
            eps: INKLING_RMS_EPS,
        }
    }
}

/// Compiled `layers.23` (`Block-4`) `w_down` readout vector with protected-query nullspace and 3-token wake telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct CodaReadoutTarget {
    pub w_down: Vec<f64>,
    pub delta_v4: Vec<f64>,
    pub post_conv_calibrated: bool,
    pub h_final_cotangent: Vec<f64>,
    pub projected_unit_dir: Vec<f64>,
    pub retained_grad_fraction: f64,
    pub effective_block4_gain: f64,
    pub wake_lag_norms: [f64; 3],
    pub wake_l2_bound: f64,
}

/// Compute routing-invariant `layers.23` `w_down` readout vector:
/// - When `options.precompensate_sconv == false` (`post_conv_calibrated == true`, dynamic sidecars),
///   `w_down` stores the post-conv residual delta $\Delta h \in \ker(Q_{\text{causal}})$ directly
///   (`0` `/ g_i` division).
/// - When `options.precompensate_sconv == true` (`post_conv_calibrated == false`, static `.safetensors`
///   MoE slots), coordinates with `|g_i| < 1e-3` are guarded/zeroed **before** nullspace projection
///   so singular `ShortConv` taps never blow up while `g_i * w_down[i] == delta_v4[i]` stays exact in
///   $\ker(Q_{\text{causal}})$.
#[allow(clippy::too_many_arguments)]
pub fn compute_coda_l23_readout_target(
    v4: &[f64],
    h_final: &[f64],
    alpha4_fin: f64,
    norm_weight: &[f64],
    unembed_pos: &[f64],
    unembed_negs: &StateMatrix,
    raw_logit_pos: f64,
    raw_logits_neg: &[f64],
    sconv: &ShortConvWeights,
    protected_queries: Option<&StateMatrix>,
    options: &CodaReadoutOptions,
) -> Result<CodaReadoutTarget, InklingCompilerError> {
    let d = v4.len();
    if d == 0 {
        return Err(InklingCompilerError::EmptyInput {
            context: "compute_coda_l23_readout_target",
        });
    }
    if h_final.len() != d || sconv.w_conv0.len() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compute_coda_l23_readout_target",
            expected: d,
            actual: h_final.len().min(sconv.w_conv0.len()),
        });
    }
    if !alpha4_fin.is_finite() || alpha4_fin <= 0.0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compute_coda_l23_readout_target",
            reason: format!("alpha4_fin must be finite and > 0, got {alpha4_fin}"),
        });
    }
    if !options.target_logit_delta.is_finite() || options.target_logit_delta <= 0.0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compute_coda_l23_readout_target",
            reason: format!(
                "target_logit_delta must be finite and > 0, got {}",
                options.target_logit_delta
            ),
        });
    }

    let g_fin = coda_h_final_cotangent(
        h_final,
        norm_weight,
        unembed_pos,
        unembed_negs,
        raw_logit_pos,
        raw_logits_neg,
        options.logit_softcap,
        options.eps,
    )?;
    let g_norm = l2_norm(&g_fin);
    if g_norm <= 1e-15 {
        return Err(InklingCompilerError::DegenerateReadout {
            context: "compute_coda_l23_readout_target",
            reason: "zero h_final cotangent".to_string(),
        });
    }

    let mut prot_rows: Vec<Vec<f64>> = vec![unweighted_rms_norm(v4, options.eps)];
    if let Some(pq) = protected_queries {
        if pq.hidden_dim() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compute_coda_l23_readout_target::protected_queries",
                expected: d,
                actual: pq.hidden_dim(),
            });
        }
        for r in 0..pq.nrows() {
            prot_rows.push(pq.row(r).to_vec());
        }
    }

    let mut outlier_set: BTreeSet<usize> = options
        .outlier_coords
        .iter()
        .copied()
        .filter(|&c| c < d)
        .collect();
    outlier_set.extend(crate::empirical_outlier_coords_for_dim(d));
    if options.precompensate_sconv {
        for c in sconv.near_singular_coords(MIN_STATIC_SCONV_CURSOR_GAIN) {
            outlier_set.insert(c);
        }
    }
    let effective_outliers: Vec<usize> = outlier_set.into_iter().collect();

    let d_perp = project_orthogonal_two_pass(&g_fin, &prot_rows, &effective_outliers, 1e-12)?;
    let d_perp_norm = l2_norm(&d_perp);
    if d_perp_norm <= 1e-12 {
        return Err(InklingCompilerError::DegenerateReadout {
            context: "compute_coda_l23_readout_target",
            reason: "cotangent vanished after protected-query and outlier nullspace projection"
                .to_string(),
        });
    }

    let eff_gain = alpha4_fin * unweighted_rms_scale(v4, options.eps);
    let dv_scale = options.target_logit_delta / (eff_gain * d_perp_norm * d_perp_norm);
    let mut delta_v4: Vec<f64> = d_perp.iter().map(|&x| dv_scale * x).collect();
    for &c in &effective_outliers {
        delta_v4[c] = 0.0;
    }

    let post_conv_calibrated = !options.precompensate_sconv;
    let (w_down, (wake_lag_norms, wake_l2_bound)) = if options.precompensate_sconv {
        let mut out = Vec::with_capacity(d);
        for (i, &dv) in delta_v4.iter().enumerate() {
            let cursor_gain = sconv.cursor_gain_at(i);
            if cursor_gain.abs() < MIN_STATIC_SCONV_CURSOR_GAIN {
                out.push(0.0);
            } else {
                out.push(dv / cursor_gain);
            }
        }
        let wake = compute_sconv_wake_profile(&out, sconv);
        (out, wake)
    } else {
        (delta_v4.clone(), ([0.0, 0.0, 0.0], 0.0))
    };

    let projected_unit_dir = d_perp.iter().map(|&x| x / d_perp_norm).collect();

    Ok(CodaReadoutTarget {
        w_down,
        delta_v4,
        post_conv_calibrated,
        h_final_cotangent: g_fin,
        projected_unit_dir,
        retained_grad_fraction: d_perp_norm / g_norm,
        effective_block4_gain: eff_gain,
        wake_lag_norms,
        wake_l2_bound,
    })
}

/// Exact Block-4 forward readout `(margin, alpha_fin)` for finite-difference verification of `w_down`.
#[allow(clippy::too_many_arguments)]
pub fn coda_direct_readout_forward(
    moe_delta: &[f64],
    prior_blocks: &StateMatrix,
    v4_base: &[f64],
    final_query: &[f64],
    norm_weight: &[f64],
    unembed_pos: &[f64],
    unembed_negs: &StateMatrix,
    sconv: &ShortConvWeights,
    logit_softcap: f64,
    eps: f64,
) -> Result<(f64, Vec<f64>), InklingCompilerError> {
    let d = v4_base.len();
    if moe_delta.len() != d || prior_blocks.hidden_dim() != d || sconv.w_conv0.len() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "coda_direct_readout_forward",
            expected: d,
            actual: moe_delta
                .len()
                .min(prior_blocks.hidden_dim())
                .min(sconv.w_conv0.len()),
        });
    }
    let v4: Vec<f64> = (0..d)
        .map(|i| v4_base[i] + sconv.sconv_scale * (1.0 + sconv.w_conv0[i]) * moe_delta[i])
        .collect();
    let s_tot = prior_blocks.nrows() + 1;
    let mut stacked_data = Vec::with_capacity(s_tot * d);
    stacked_data.extend_from_slice(prior_blocks.as_slice());
    stacked_data.extend_from_slice(&v4);
    let stacked = StateMatrix::try_new(
        "coda_direct_readout_forward::stacked",
        s_tot,
        d,
        stacked_data,
    )?;

    let fwd = block_attn_res_forward(&stacked, final_query, eps)?;
    let y_norm = weighted_rms_norm(&fwd.output, norm_weight, eps)?;
    let z_pos = dot_f64(&y_norm, unembed_pos);
    let mut neg_soft_sum = 0.0_f64;
    for k in 0..unembed_negs.nrows() {
        let z_k = dot_f64(&y_norm, unembed_negs.row(k));
        neg_soft_sum += logit_softcap * (z_k / logit_softcap).tanh();
    }
    let margin = logit_softcap * (z_pos / logit_softcap).tanh()
        - neg_soft_sum / (unembed_negs.nrows() as f64);
    let _ = INKLING_GATE_SOFTCAP;
    let _ = INKLING_UP_SOFTCAP;
    Ok((margin, fwd.alpha))
}
