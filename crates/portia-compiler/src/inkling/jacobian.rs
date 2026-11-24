//! Exact `BlockAttnRes`, `UnweightedRMSNorm` / `WeightedRMSNorm`, `SoftcappedSwiGLU`,
//! 4-tap `post_mlp_convolution` (`ShortConv`), and `Coda` `layers.23` readout calculus in `fp64`.

use super::{
    InklingCompilerError, EMPIRICAL_OUTLIER_COORDS, INKLING_GATE_SOFTCAP, INKLING_LOGIT_SOFTCAP,
    INKLING_RMS_EPS, INKLING_UP_SOFTCAP, SCONV_KERNEL_SIZE,
};
use crate::numerics::{dot_f64, l2_norm, StateMatrix};
use faer::Mat;

#[inline]
#[must_use]
pub(crate) fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// `Inkling2Loop` gated activation factor `(gate_cap * tanh(gate / gate_cap)) * sigmoid(gate)`
/// (`gate_cap = 4.0` on `Inkling-2-Mini`).
#[inline]
#[must_use]
pub fn softcapped_gate_fn(gate: f64, gate_cap: f64) -> f64 {
    debug_assert!(gate_cap > 0.0);
    (gate_cap * (gate / gate_cap).tanh()) * sigmoid_f64(gate)
}

/// `Inkling2Loop` up-projection softcap `up_cap * tanh(up / up_cap)` (`up_cap = 25.0` on `Inkling-2-Mini`).
#[inline]
#[must_use]
pub fn softcapped_up_fn(up: f64, up_cap: f64) -> f64 {
    debug_assert!(up_cap > 0.0);
    up_cap * (up / up_cap).tanh()
}

/// Exact `Inkling2LoopSoftcappedSwiGLU` scalar activation `(4 * tanh(g / 4)) * sigmoid(g) * (25 * tanh(u / 25))`.
#[inline]
#[must_use]
pub fn softcapped_swiglu(gate: f64, up: f64, gate_cap: f64, up_cap: f64) -> f64 {
    softcapped_gate_fn(gate, gate_cap) * softcapped_up_fn(up, up_cap)
}

/// Reciprocal RMS factor `r(v) = (mean(v^2) + eps)^{-1/2}`.
#[inline]
#[must_use]
pub fn unweighted_rms_scale(v: &[f64], eps: f64) -> f64 {
    let d = v.len().max(1) as f64;
    let mean_sq = dot_f64(v, v) / d;
    1.0 / (mean_sq + eps).sqrt()
}

/// Exact `Inkling2LoopUnweightedRMSNorm`: `y = r(v) * v`.
#[must_use]
pub fn unweighted_rms_norm(v: &[f64], eps: f64) -> Vec<f64> {
    if v.is_empty() {
        return Vec::new();
    }
    let r = unweighted_rms_scale(v, eps);
    v.iter().map(|&vi| r * vi).collect()
}

/// Symmetric `O(d)` Jacobian-vector product `J_rms(v) * delta_v = r(v) * (delta_v - (1/d) (y . delta_v) y)`.
pub fn unweighted_rms_jvp(
    v: &[f64],
    delta_v: &[f64],
    eps: f64,
) -> Result<Vec<f64>, InklingCompilerError> {
    if v.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "unweighted_rms_jvp",
        });
    }
    if v.len() != delta_v.len() {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "unweighted_rms_jvp",
            expected: v.len(),
            actual: delta_v.len(),
        });
    }
    let d_inv = 1.0 / (v.len() as f64);
    let r = unweighted_rms_scale(v, eps);
    let y: Vec<f64> = v.iter().map(|&vi| r * vi).collect();
    let coeff = d_inv * dot_f64(&y, delta_v);
    Ok(delta_v
        .iter()
        .zip(&y)
        .map(|(&dv, &yi)| r * (dv - coeff * yi))
        .collect())
}

/// Closed-form `J_rms(v) = r(v) * (I_d - (1/d) y y^T)` of shape `(d, d)` where `y = unweighted_rms_norm(v, eps)`.
pub fn unweighted_rms_jacobian(v: &[f64], eps: f64) -> Result<Mat<f64>, InklingCompilerError> {
    let d = v.len();
    if d == 0 {
        return Err(InklingCompilerError::EmptyInput {
            context: "unweighted_rms_jacobian",
        });
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(InklingCompilerError::NonFinite {
            context: "unweighted_rms_jacobian",
        });
    }
    let r = unweighted_rms_scale(v, eps);
    let y: Vec<f64> = v.iter().map(|&vi| r * vi).collect();
    let inv_d = 1.0 / (d as f64);
    Ok(Mat::from_fn(d, d, |i, j| {
        let diag = if i == j { 1.0 } else { 0.0 };
        r * (diag - inv_d * y[i] * y[j])
    }))
}

/// Exact `Inkling2LoopRMSNorm`: `weight * unweighted_rms_norm(v, eps)` (note: Inkling uses direct `weight`, not `1 + weight`).
pub fn weighted_rms_norm(
    v: &[f64],
    weight: &[f64],
    eps: f64,
) -> Result<Vec<f64>, InklingCompilerError> {
    if v.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "weighted_rms_norm",
        });
    }
    if v.len() != weight.len() {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "weighted_rms_norm",
            expected: v.len(),
            actual: weight.len(),
        });
    }
    let r = unweighted_rms_scale(v, eps);
    Ok(v.iter()
        .zip(weight.iter())
        .map(|(&vi, &wi)| wi * (vi * r))
        .collect())
}

/// Forward outputs `(output [d], alpha [S], normed_blocks [S, d])` of `Inkling2LoopBlockAttentionResidual`.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockAttnResForwardResult {
    pub output: Vec<f64>,
    pub alpha: Vec<f64>,
    pub normed_blocks: StateMatrix,
}

/// Exact `Inkling2LoopBlockAttentionResidual` forward pass over `S` stacked block residuals `[S, d]`.
pub fn block_attn_res_forward(
    block_states: &StateMatrix,
    query: &[f64],
    eps: f64,
) -> Result<BlockAttnResForwardResult, InklingCompilerError> {
    let s_cnt = block_states.nrows();
    let d = block_states.hidden_dim();
    if query.len() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "block_attn_res_forward::query",
            expected: d,
            actual: query.len(),
        });
    }
    if query.iter().any(|x| !x.is_finite()) {
        return Err(InklingCompilerError::NonFinite {
            context: "block_attn_res_forward::query",
        });
    }
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();
    let mut normed_data = Vec::with_capacity(s_cnt * d);
    let mut logits = Vec::with_capacity(s_cnt);
    for s in 0..s_cnt {
        let hat_v = unweighted_rms_norm(block_states.row(s), eps);
        logits.push(dot_f64(&hat_v, query) * inv_sqrt_d);
        normed_data.extend_from_slice(&hat_v);
    }
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
    let sum_exp: f64 = exps.iter().sum();
    let alpha: Vec<f64> = exps.iter().map(|&e| e / sum_exp).collect();

    let mut output = vec![0.0_f64; d];
    for s in 0..s_cnt {
        let a_s = alpha[s];
        let row = &normed_data[s * d..(s + 1) * d];
        for j in 0..d {
            output[j] += a_s * row[j];
        }
    }
    let normed_blocks =
        StateMatrix::try_new("block_attn_res_forward::normed", s_cnt, d, normed_data)?;
    Ok(BlockAttnResForwardResult {
        output,
        alpha,
        normed_blocks,
    })
}

/// Two-channel `BlockAttentionResidual` Jacobian (`J_total = J_value + J_routing_tag`) and `AtP*` pullback decomposition.
#[derive(Debug, Clone)]
pub struct BlockAttnResJacobianResult {
    pub output: Vec<f64>,
    pub alpha: Vec<f64>,
    pub normed_blocks: StateMatrix,
    pub jacobian_total: Option<Vec<Mat<f64>>>,
    pub jacobian_value: Option<Vec<Mat<f64>>>,
    pub jacobian_routing_tag: Option<Vec<Mat<f64>>>,
    pub pullback_total: Option<StateMatrix>,
    pub pullback_value: Option<StateMatrix>,
    pub pullback_routing_tag: Option<StateMatrix>,
    pub value_attr: Vec<f64>,
    pub routing_tag_attr: Vec<f64>,
    pub total_attr: Vec<f64>,
}

/// Compute exact two-channel `BlockAttnRes` Jacobian:
/// `J_value[i] = alpha_i * J_rms(v_i)` and
/// `J_routing_tag[i] = (1/sqrt(d)) * (sum_j alpha_j (delta_{ij} - alpha_i) hat_v_j) * q^T * J_rms(v_i)`
/// `= (alpha_i / sqrt(d)) * (hat_v_i - output) * (J_rms(v_i) q)^T`, with `J_total[i] = J_value[i] + J_routing_tag[i]`.
pub fn block_attn_res_jacobian(
    block_states: &StateMatrix,
    query: &[f64],
    cotangent: Option<&[f64]>,
    delta_block_states: Option<&StateMatrix>,
    eps: f64,
    materialize_matrix: bool,
) -> Result<BlockAttnResJacobianResult, InklingCompilerError> {
    let s_cnt = block_states.nrows();
    let d = block_states.hidden_dim();
    if let Some(g_x) = cotangent {
        if g_x.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "block_attn_res_jacobian::cotangent",
                expected: d,
                actual: g_x.len(),
            });
        }
        if g_x.iter().any(|x| !x.is_finite()) {
            return Err(InklingCompilerError::NonFinite {
                context: "block_attn_res_jacobian::cotangent",
            });
        }
    }
    if let Some(dbs) = delta_block_states {
        if dbs.nrows() != s_cnt || dbs.hidden_dim() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "block_attn_res_jacobian::delta_block_states",
                expected: s_cnt * d,
                actual: dbs.nrows() * dbs.hidden_dim(),
            });
        }
    }
    if !materialize_matrix && cotangent.is_none() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "block_attn_res_jacobian",
            reason: "either materialize_matrix must be true or cotangent must be Some".to_string(),
        });
    }

    let fwd = block_attn_res_forward(block_states, query, eps)?;
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();

    let mut diffs: Vec<Vec<f64>> = Vec::with_capacity(s_cnt);
    let mut jrms_q: Vec<Vec<f64>> = Vec::with_capacity(s_cnt);
    for i in 0..s_cnt {
        // sum_j alpha_j (delta_{ij} - alpha_i) hat_v_j == alpha_i * (hat_v_i - output)
        let hat_vi = fwd.normed_blocks.row(i);
        diffs.push(
            hat_vi
                .iter()
                .zip(&fwd.output)
                .map(|(&h, &o)| h - o)
                .collect(),
        );
        jrms_q.push(unweighted_rms_jvp(block_states.row(i), query, eps)?);
    }

    let (mut j_val_opt, mut j_tag_opt, mut j_tot_opt) = (None, None, None);
    if materialize_matrix {
        let mut j_vals = Vec::with_capacity(s_cnt);
        let mut j_tags = Vec::with_capacity(s_cnt);
        let mut j_tots = Vec::with_capacity(s_cnt);
        for i in 0..s_cnt {
            let j_rms = unweighted_rms_jacobian(block_states.row(i), eps)?;
            let a_i = fwd.alpha[i];
            let scale_tag = a_i * inv_sqrt_d;
            let diff_i = &diffs[i];
            let jq_i = &jrms_q[i];
            let jv = Mat::from_fn(d, d, |r, c| a_i * j_rms[(r, c)]);
            let jt = Mat::from_fn(d, d, |r, c| scale_tag * diff_i[r] * jq_i[c]);
            let jtot = Mat::from_fn(d, d, |r, c| jv[(r, c)] + jt[(r, c)]);
            j_vals.push(jv);
            j_tags.push(jt);
            j_tots.push(jtot);
        }
        j_val_opt = Some(j_vals);
        j_tag_opt = Some(j_tags);
        j_tot_opt = Some(j_tots);
    }

    let (pb_val, pb_tag, pb_tot, val_attr, tag_attr) = if let Some(g_x) = cotangent {
        let mut pv_data = Vec::with_capacity(s_cnt * d);
        let mut pt_data = Vec::with_capacity(s_cnt * d);
        let mut ptot_data = Vec::with_capacity(s_cnt * d);
        let mut v_attr = Vec::with_capacity(s_cnt);
        let mut t_attr = Vec::with_capacity(s_cnt);
        let delta_src = delta_block_states.unwrap_or(block_states);

        for i in 0..s_cnt {
            let a_i = fwd.alpha[i];
            let jrms_gx = unweighted_rms_jvp(block_states.row(i), g_x, eps)?;
            let dot_diff = dot_f64(&diffs[i], g_x);
            let tag_scale = a_i * inv_sqrt_d * dot_diff;
            let pv_row: Vec<f64> = jrms_gx.iter().map(|&v| a_i * v).collect();
            let pt_row: Vec<f64> = jrms_q[i].iter().map(|&v| tag_scale * v).collect();
            let delta_row = delta_src.row(i);
            v_attr.push(dot_f64(&pv_row, delta_row));
            t_attr.push(dot_f64(&pt_row, delta_row));
            for j in 0..d {
                ptot_data.push(pv_row[j] + pt_row[j]);
            }
            pv_data.extend_from_slice(&pv_row);
            pt_data.extend_from_slice(&pt_row);
        }
        (
            Some(StateMatrix::try_new("pb_value", s_cnt, d, pv_data)?),
            Some(StateMatrix::try_new("pb_routing_tag", s_cnt, d, pt_data)?),
            Some(StateMatrix::try_new("pb_total", s_cnt, d, ptot_data)?),
            v_attr,
            t_attr,
        )
    } else {
        let j_vals = j_val_opt.as_ref().expect("materialized j_val");
        let j_tags = j_tag_opt.as_ref().expect("materialized j_tag");
        let frob = |m: &Mat<f64>| -> f64 {
            let mut sq = 0.0_f64;
            for r in 0..m.nrows() {
                for c in 0..m.ncols() {
                    sq += m[(r, c)] * m[(r, c)];
                }
            }
            sq.sqrt()
        };
        (
            None,
            None,
            None,
            j_vals.iter().map(frob).collect(),
            j_tags.iter().map(frob).collect(),
        )
    };

    let total_attr = val_attr
        .iter()
        .zip(&tag_attr)
        .map(|(&va, &ta)| va + ta)
        .collect();

    Ok(BlockAttnResJacobianResult {
        output: fwd.output,
        alpha: fwd.alpha,
        normed_blocks: fwd.normed_blocks,
        jacobian_total: j_tot_opt,
        jacobian_value: j_val_opt,
        jacobian_routing_tag: j_tag_opt,
        pullback_total: pb_tot,
        pullback_value: pb_val,
        pullback_routing_tag: pb_tag,
        value_attr: val_attr,
        routing_tag_attr: tag_attr,
        total_attr,
    })
}

/// Normalized `post_mlp_convolution` (`Inkling2LoopShortConvolution`) tap weights for `layers.L`:
/// forward pass is `((conv1d(x) + x) * sconv_scale)` with `sconv_scale = 1 / sqrt(kernel_size + 1)`
/// (`1 / sqrt(5)` for `kernel_size = 4`), so cursor gain at lag `0` is `sconv_scale * (1 + w_conv[:, 3])`.
#[derive(Debug, Clone, PartialEq)]
pub struct ShortConvWeights {
    pub w_conv0: Vec<f64>,
    pub wake_taps: Option<[Vec<f64>; 3]>,
    pub sconv_scale: f64,
}

impl ShortConvWeights {
    #[must_use]
    pub fn default_scale_for_kernel(kernel_size: usize) -> f64 {
        1.0 / ((kernel_size + 1) as f64).sqrt()
    }

    /// Construct from a `(d, 4)` depthwise `conv1d.weight` matrix (`col 3` = cursor tap `t`,
    /// `cols 2, 1, 0` = causal lag-1, lag-2, lag-3 wake taps).
    pub fn from_kernel_d_by_4(kernel: &StateMatrix) -> Result<Self, InklingCompilerError> {
        if kernel.hidden_dim() != SCONV_KERNEL_SIZE {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "ShortConvWeights::from_kernel_d_by_4",
                expected: SCONV_KERNEL_SIZE,
                actual: kernel.hidden_dim(),
            });
        }
        let d = kernel.nrows();
        let mut w0 = Vec::with_capacity(d);
        let (mut lag1, mut lag2, mut lag3) = (
            Vec::with_capacity(d),
            Vec::with_capacity(d),
            Vec::with_capacity(d),
        );
        for r in 0..d {
            let row = kernel.row(r);
            lag3.push(row[0]);
            lag2.push(row[1]);
            lag1.push(row[2]);
            w0.push(row[3]);
        }
        Ok(Self {
            w_conv0: w0,
            wake_taps: Some([lag1, lag2, lag3]),
            sconv_scale: Self::default_scale_for_kernel(SCONV_KERNEL_SIZE),
        })
    }

    /// Construct directly from cursor tap `w_conv0` (`[d]`) and optional `[lag1, lag2, lag3]` wake taps.
    pub fn from_cursor_tap(
        w_conv0: Vec<f64>,
        wake_taps: Option<[Vec<f64>; 3]>,
        kernel_size: usize,
    ) -> Result<Self, InklingCompilerError> {
        if w_conv0.is_empty() || kernel_size == 0 {
            return Err(InklingCompilerError::EmptyInput {
                context: "ShortConvWeights::from_cursor_tap",
            });
        }
        if w_conv0.iter().any(|v| !v.is_finite()) {
            return Err(InklingCompilerError::NonFinite {
                context: "ShortConvWeights::w_conv0",
            });
        }
        let d = w_conv0.len();
        if let Some(wt) = &wake_taps {
            for lag in wt {
                if lag.len() != d {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "ShortConvWeights::wake_taps",
                        expected: d,
                        actual: lag.len(),
                    });
                }
                if lag.iter().any(|v| !v.is_finite()) {
                    return Err(InklingCompilerError::NonFinite {
                        context: "ShortConvWeights::wake_taps",
                    });
                }
            }
        }
        Ok(Self {
            w_conv0,
            wake_taps,
            sconv_scale: Self::default_scale_for_kernel(kernel_size),
        })
    }

    /// Override `sconv_scale` explicitly (defaults to `1 / sqrt(conv_kernel_size + 1)`).
    pub fn with_sconv_scale(mut self, sconv_scale: f64) -> Result<Self, InklingCompilerError> {
        if !sconv_scale.is_finite() || sconv_scale <= 0.0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "ShortConvWeights::with_sconv_scale",
                reason: format!("sconv_scale must be finite and > 0, got {sconv_scale}"),
            });
        }
        self.sconv_scale = sconv_scale;
        Ok(self)
    }
}

/// Compute 3-token causal ShortConv wake norms `||sconv_scale * (w_{conv,1..3} .* w_down)||_2` and total L2 bound.
#[must_use]
pub fn compute_sconv_wake_profile(w_down: &[f64], sconv: &ShortConvWeights) -> ([f64; 3], f64) {
    let Some(taps) = &sconv.wake_taps else {
        return ([0.0, 0.0, 0.0], 0.0);
    };
    let mut lag_norms = [0.0_f64; 3];
    for k in 0..3 {
        let scaled: Vec<f64> = taps[k]
            .iter()
            .zip(w_down)
            .map(|(&wt, &wd)| sconv.sconv_scale * wt * wd)
            .collect();
        lag_norms[k] = l2_norm(&scaled);
    }
    let l2_bound = l2_norm(&lag_norms);
    (lag_norms, l2_bound)
}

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
        let m = norm_rows.len();
        let mat = Mat::from_fn(m, d, |i, j| norm_rows[i][j]);
        let svd = mat
            .thin_svd()
            .map_err(|_| InklingCompilerError::LinearSolveFailed {
                context: "project_orthogonal_two_pass::thin_svd",
            })?;
        let s_diag = svd.S().column_vector();
        let v_mat = svd.V();
        if s_diag.nrows() > 0 && s_diag[0] > 1e-15 {
            let cutoff = svd_rtol.max(0.0) * s_diag[0];
            let kept: Vec<usize> = (0..s_diag.nrows())
                .filter(|&k| s_diag[k] > cutoff)
                .collect();
            for _pass in 0..2 {
                let mut coeffs = vec![0.0_f64; kept.len()];
                for (bi, &col_k) in kept.iter().enumerate() {
                    let mut dot = 0.0_f64;
                    for j in 0..d {
                        dot += v_mat[(j, col_k)] * v[j];
                    }
                    coeffs[bi] = dot;
                }
                for (bi, &col_k) in kept.iter().enumerate() {
                    let c_val = coeffs[bi];
                    for j in 0..d {
                        v[j] -= c_val * v_mat[(j, col_k)];
                    }
                }
            }
        }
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
    let mut u_contrast = vec![0.0_f64; d];
    for j in 0..d {
        u_contrast[j] = s_pos * unembed_pos[j];
    }
    for (k, &z_neg) in raw_logits_neg.iter().enumerate() {
        let w_k = sech_sq(z_neg) * inv_k;
        let row = unembed_negs.row(k);
        for j in 0..d {
            u_contrast[j] -= w_k * row[j];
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
            outlier_coords: EMPIRICAL_OUTLIER_COORDS.to_vec(),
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
    pub h_final_cotangent: Vec<f64>,
    pub projected_unit_dir: Vec<f64>,
    pub retained_grad_fraction: f64,
    pub effective_block4_gain: f64,
    pub wake_lag_norms: [f64; 3],
    pub wake_l2_bound: f64,
}

/// Compute routing-invariant, `ShortConv`-precompensated `layers.23` `w_down` readout vector:
/// projects `h_final` cotangent into the joint nullspace of `unweighted_rms_norm(v4)`,
/// `protected_queries` (`final_input.query` `[1, d]` at `layers.23` or arbitrary downstream readers),
/// and `options.outlier_coords` (defaulting to all 8 `EMPIRICAL_OUTLIER_COORDS`), then divides
/// coordinate-wise by the 4-tap `post_mlp_convolution` cursor gain `(1 + w_conv[:, 3]) / sqrt(5)`.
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

    let d_perp = project_orthogonal_two_pass(&g_fin, &prot_rows, &options.outlier_coords, 1e-12)?;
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

    let mut w_down = if options.precompensate_sconv {
        let mut out = Vec::with_capacity(d);
        for (i, (&dv, &w0)) in delta_v4.iter().zip(&sconv.w_conv0).enumerate() {
            let one_plus_w0 = 1.0 + w0;
            if one_plus_w0.abs() < 1e-6 {
                return Err(InklingCompilerError::SingularShortConvTap {
                    coord: i,
                    abs_denom: one_plus_w0.abs(),
                });
            }
            let cursor_gain = sconv.sconv_scale * one_plus_w0;
            out.push(dv / cursor_gain);
        }
        out
    } else {
        delta_v4.clone()
    };

    for &c in &options.outlier_coords {
        if c < d {
            delta_v4[c] = 0.0;
            w_down[c] = 0.0;
        }
    }
    let (wake_lag_norms, wake_l2_bound) = compute_sconv_wake_profile(&w_down, sconv);
    let projected_unit_dir = d_perp.iter().map(|&x| x / d_perp_norm).collect();

    Ok(CodaReadoutTarget {
        w_down,
        delta_v4,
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
