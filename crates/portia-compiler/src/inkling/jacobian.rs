//! Exact `BlockAttnRes`, `UnweightedRMSNorm` / `WeightedRMSNorm`, `SoftcappedSwiGLU`,
//! 4-tap `post_mlp_convolution` (`ShortConv`), and `Coda` `layers.23` readout calculus in `fp64`.

use super::{
    InklingCompilerError, EMPIRICAL_OUTLIER_COORDS, INKLING_GATE_SOFTCAP, INKLING_LOGIT_SOFTCAP,
    INKLING_RMS_EPS, INKLING_UP_SOFTCAP, SCONV_KERNEL_SIZE,
};
use crate::numerics::{dot_f64, l2_norm, StateMatrix};
use faer::Mat;
use portia_core::{LoopSiteCoord, RecurrentLoopTopology};
use std::collections::{BTreeMap, BTreeSet};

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

    /// Exact cursor-tap gain `g_i = sconv_scale * (1 + w_conv0[coord])` at lag `0`.
    #[inline]
    #[must_use]
    pub fn cursor_gain_at(&self, coord: usize) -> f64 {
        self.sconv_scale * (1.0 + self.w_conv0[coord])
    }

    /// Return all coordinate indices `i` where `|g_i| < min_abs_gain` (`g_i = sconv_scale * (1 + w_conv0[i])`).
    #[must_use]
    pub fn near_singular_coords(&self, min_abs_gain: f64) -> Vec<usize> {
        (0..self.w_conv0.len())
            .filter(|&i| self.cursor_gain_at(i).abs() < min_abs_gain)
            .collect()
    }
}

/// Minimum `|g_i|` (`g_i = (1 + w_conv[:, 3]) / sqrt(5)`) permitted for `/ g_i` static MoE precompensation;
/// coordinates with `|g_i| < MIN_STATIC_SCONV_CURSOR_GAIN` (`1e-3`) are guarded/zeroed before nullspace projection.
pub const MIN_STATIC_SCONV_CURSOR_GAIN: f64 = 1e-3;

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
                let coeffs: Vec<f64> = kept
                    .iter()
                    .map(|&col_k| {
                        let col = v_mat.col(col_k);
                        match col.try_as_col_major() {
                            Some(contig) => contig
                                .as_slice()
                                .iter()
                                .zip(&v)
                                .map(|(&q_j, &v_j)| q_j * v_j)
                                .sum(),
                            None => col.iter().zip(&v).map(|(&q_j, &v_j)| q_j * v_j).sum(),
                        }
                    })
                    .collect();
                for (&col_k, &c_val) in kept.iter().zip(&coeffs) {
                    let col = v_mat.col(col_k);
                    match col.try_as_col_major() {
                        Some(contig) => {
                            for (v_j, &q_j) in v.iter_mut().zip(contig.as_slice()) {
                                *v_j -= c_val * q_j;
                            }
                        }
                        None => {
                            for (v_j, &q_j) in v.iter_mut().zip(col.iter()) {
                                *v_j -= c_val * q_j;
                            }
                        }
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

/// Evaluate `Inkling2LoopBlockAttentionResidual` across a multi-query `[Q, d]` reader matrix
/// (such as `num_queries = 3` `[Q, K, V]` on Global layers `5, 11, 17, 23`).
pub fn block_attn_res_multi_query_forward(
    block_states: &StateMatrix,
    queries: &StateMatrix,
    eps: f64,
) -> Result<Vec<BlockAttnResForwardResult>, InklingCompilerError> {
    if queries.hidden_dim() != block_states.hidden_dim() {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "block_attn_res_multi_query_forward::queries",
            expected: block_states.hidden_dim(),
            actual: queries.hidden_dim(),
        });
    }
    (0..queries.nrows())
        .map(|q_idx| block_attn_res_forward(block_states, queries.row(q_idx), eps))
        .collect()
}

/// Evaluate exact two-channel `BlockAttnRes` Jacobians across a `[Q, d]` multi-query reader matrix
/// (`num_queries = 3` on Global layers `5, 11, 17, 23`), with optional per-query cotangents `[Q, d]`.
pub fn block_attn_res_multi_query_jacobian(
    block_states: &StateMatrix,
    queries: &StateMatrix,
    cotangents: Option<&StateMatrix>,
    delta_block_states: Option<&StateMatrix>,
    eps: f64,
    materialize_matrix: bool,
) -> Result<Vec<BlockAttnResJacobianResult>, InklingCompilerError> {
    let q_cnt = queries.nrows();
    let d = block_states.hidden_dim();
    if queries.hidden_dim() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "block_attn_res_multi_query_jacobian::queries",
            expected: d,
            actual: queries.hidden_dim(),
        });
    }
    if let Some(cots) = cotangents {
        if cots.nrows() != q_cnt || cots.hidden_dim() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "block_attn_res_multi_query_jacobian::cotangents",
                expected: q_cnt * d,
                actual: cots.nrows() * cots.hidden_dim(),
            });
        }
    }
    (0..q_cnt)
        .map(|q_idx| {
            let cot_row = cotangents.map(|c| c.row(q_idx));
            block_attn_res_jacobian(
                block_states,
                queries.row(q_idx),
                cot_row,
                delta_block_states,
                eps,
                materialize_matrix,
            )
        })
        .collect()
}

/// Complete `BlockAttnRes` (and optional cross-loop `message_input`) reader query table for an
/// `Inkling2Loop` checkpoint (`56` depth-wise reader rows on `Inkling-2-Mini`: `layers.0` has
/// `attention_input = None`, `19` sliding layers have `[1, d]`, Global layers `5, 11, 17, 23`
/// have `num_queries = 3` `[3, d]`, all `24` layers have `[1, d]` `mlp_input`, plus `[1, d]` `final_input`).
#[derive(Debug, Clone, PartialEq)]
pub struct InklingReaderQueryBank {
    pub topology: RecurrentLoopTopology,
    pub hidden_size: usize,
    pub attention_input_queries: BTreeMap<usize, StateMatrix>,
    pub mlp_input_queries: BTreeMap<usize, StateMatrix>,
    pub final_input_query: StateMatrix,
    pub message_input_queries: Option<StateMatrix>,
}

impl InklingReaderQueryBank {
    /// Validate shapes across all depth-wise `BlockAttnRes` and optional `message_input` reader queries.
    ///
    /// Enforces `layers.0` `attention_input == None`, `[3, d]` (`num_queries = 3`) on Global layers
    /// (`l % 6 == 5` when `total_physical_layers == 24`), `[1, d]` on sliding `attention_input`,
    /// `[1, d]` on all `mlp_input` and `final_input` queries.
    pub fn try_new(
        topology: RecurrentLoopTopology,
        hidden_size: usize,
        attention_input_queries: BTreeMap<usize, StateMatrix>,
        mlp_input_queries: BTreeMap<usize, StateMatrix>,
        final_input_query: StateMatrix,
        message_input_queries: Option<StateMatrix>,
    ) -> Result<Self, InklingCompilerError> {
        let total_layers = topology.total_physical_layers();
        if hidden_size == 0 || total_layers == 0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "InklingReaderQueryBank::try_new",
                reason: "hidden_size and total_physical_layers must be > 0".to_string(),
            });
        }
        if final_input_query.nrows() != 1 || final_input_query.hidden_dim() != hidden_size {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "InklingReaderQueryBank::final_input_query",
                expected: hidden_size,
                actual: final_input_query.nrows() * final_input_query.hidden_dim(),
            });
        }
        if attention_input_queries.contains_key(&0) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "InklingReaderQueryBank::attention_input_queries",
                reason: "layers.0 has attention_input = None in Inkling2Loop".to_string(),
            });
        }
        for (&l, q_mat) in &attention_input_queries {
            if l >= total_layers {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "InklingReaderQueryBank::attention_input_queries",
                    reason: format!("layer index {l} >= total_physical_layers ({total_layers})"),
                });
            }
            if q_mat.hidden_dim() != hidden_size {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingReaderQueryBank::attention_input_queries",
                    expected: hidden_size,
                    actual: q_mat.hidden_dim(),
                });
            }
            let expected_q = if l % 6 == 5 { 3usize } else { 1usize };
            if q_mat.nrows() != expected_q {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingReaderQueryBank::attention_input_num_queries",
                    expected: expected_q,
                    actual: q_mat.nrows(),
                });
            }
        }
        for l in 0..total_layers {
            let Some(mq) = mlp_input_queries.get(&l) else {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "InklingReaderQueryBank::mlp_input_queries",
                    reason: format!("missing mlp_input.query for layer {l}"),
                });
            };
            if mq.nrows() != 1 || mq.hidden_dim() != hidden_size {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingReaderQueryBank::mlp_input_queries",
                    expected: hidden_size,
                    actual: mq.nrows() * mq.hidden_dim(),
                });
            }
        }
        if let Some(msg_q) = &message_input_queries {
            if msg_q.hidden_dim() != hidden_size {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingReaderQueryBank::message_input_queries",
                    expected: hidden_size,
                    actual: msg_q.hidden_dim(),
                });
            }
        }
        Ok(Self {
            topology,
            hidden_size,
            attention_input_queries,
            mlp_input_queries,
            final_input_query,
            message_input_queries,
        })
    }

    /// Total depth-wise `BlockAttnRes` query count across all layers + `final_input` (`56` on `Inkling-2-Mini`).
    #[must_use]
    pub fn total_depthwise_reader_count(&self) -> usize {
        let attn_cnt: usize = self
            .attention_input_queries
            .values()
            .map(StateMatrix::nrows)
            .sum();
        let mlp_cnt: usize = self
            .mlp_input_queries
            .values()
            .map(StateMatrix::nrows)
            .sum();
        attn_cnt + mlp_cnt + self.final_input_query.nrows()
    }
}

/// Collect strictly the `BlockAttnRes` (and optional cross-loop `message_input`) query rows
/// causally downstream of an MoE write at `site = (layer, visit)` (`Spec 02 §5.2`):
/// - Coda `L23` (`"23"`): `1` reader (`final_input`).
/// - Coda `L22` (`"22"`): `5` readers (`L23.attention_input` `[3, d]` + `L23.mlp_input` `[1, d]` + `final_input` `[1, d]`).
/// - Final-pass Core `17@2`: `15` readers (`L18..23` Coda `[14, d]` + `final_input` `[1, d]`).
/// - Earlier-pass Core (`visit < loop_passes - 1`, e.g. `17@0`, `17@1`): only same-pass `layers.(layer+1 .. loop_end)`
///   `BlockAttnRes` readers (because `b_states` resets before Coda!), plus `message_input_queries`
///   when `include_cross_loop_messages == true`.
pub fn collect_causal_downstream_queries(
    bank: &InklingReaderQueryBank,
    site: LoopSiteCoord,
    include_cross_loop_messages: bool,
) -> Result<Option<StateMatrix>, InklingCompilerError> {
    if bank.topology.site_to_step(site).is_none() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "collect_causal_downstream_queries",
            reason: format!("site {site} is invalid for topology {:?}", bank.topology),
        });
    }
    if include_cross_loop_messages && bank.message_input_queries.is_none() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "collect_causal_downstream_queries",
            reason:
                "include_cross_loop_messages=true requires message_input_queries in InklingReaderQueryBank"
                    .to_string(),
        });
    }
    let l = site.layer.get();
    let v = site.visit.get();
    let prelude_end = bank.topology.prelude_layers;
    let loop_end = prelude_end + bank.topology.loop_layers;
    let total_layers = bank.topology.total_physical_layers();

    let mut blocks: Vec<&StateMatrix> = Vec::new();
    let is_non_final_loop_pass =
        l >= prelude_end && l < loop_end && v + 1 < bank.topology.loop_passes;

    if is_non_final_loop_pass {
        // `b_states` resets at the start of the next loop pass (`hidden, b_states = pre_h, pre_b`),
        // so only same-pass Core layers `(l + 1)..loop_end` read `b_states` / `partial_state` directly.
        for dl in (l + 1)..loop_end {
            if let Some(aq) = bank.attention_input_queries.get(&dl) {
                blocks.push(aq);
            }
            if let Some(mq) = bank.mlp_input_queries.get(&dl) {
                blocks.push(mq);
            }
        }
        if include_cross_loop_messages {
            let msg_q = bank
                .message_input_queries
                .as_ref()
                .expect("checked message_input_queries is Some");
            blocks.push(msg_q);
        }
    } else {
        for dl in (l + 1)..total_layers {
            if let Some(aq) = bank.attention_input_queries.get(&dl) {
                blocks.push(aq);
            }
            if let Some(mq) = bank.mlp_input_queries.get(&dl) {
                blocks.push(mq);
            }
        }
        blocks.push(&bank.final_input_query);
    }

    if blocks.is_empty() {
        Ok(None)
    } else {
        Ok(Some(StateMatrix::vstack(
            "causal_downstream_queries",
            &blocks,
        )?))
    }
}

/// Empirically discover the top-$K$ (`K = 8..16`) RMS-normalized carrier outlier coordinates
/// from calibration `states` (`Spec 02 §5.2`).
pub fn discover_top_k_rms_outlier_coords(
    states: &StateMatrix,
    k: usize,
) -> Result<Vec<usize>, InklingCompilerError> {
    discover_top_k_rms_outlier_coords_with_eps(states, k, INKLING_RMS_EPS)
}

/// Empirically discover the top-$K$ RMS-normalized carrier outlier coordinates with explicit `eps`.
pub fn discover_top_k_rms_outlier_coords_with_eps(
    states: &StateMatrix,
    k: usize,
    eps: f64,
) -> Result<Vec<usize>, InklingCompilerError> {
    let n = states.nrows();
    let d = states.hidden_dim();
    if k == 0 || k > d {
        return Err(InklingCompilerError::InvalidSpec {
            context: "discover_top_k_rms_outlier_coords",
            reason: format!("k={k} must lie in 1..={d}"),
        });
    }
    let mut sq_accum = vec![0.0_f64; d];
    for r in 0..n {
        let hat = unweighted_rms_norm(states.row(r), eps);
        for (j, &hj) in hat.iter().enumerate() {
            sq_accum[j] += hj * hj;
        }
    }
    let inv_n = 1.0 / (n as f64);
    let mut ranked: Vec<(usize, f64)> = sq_accum
        .into_iter()
        .enumerate()
        .map(|(j, sq)| (j, (sq * inv_n).sqrt()))
        .collect();
    ranked.sort_by(|(ia, va), (ib, vb)| vb.total_cmp(va).then_with(|| ia.cmp(ib)));
    Ok(ranked.into_iter().take(k).map(|(idx, _)| idx).collect())
}

/// Discover the top-$K$ (`K = 8..16`) empirical RMS outlier coordinates from `states` and union
/// them in sorted order with [`EMPIRICAL_OUTLIER_COORDS`] (`< hidden_dim`).
pub fn merge_outlier_coords_with_empirical(
    states: &StateMatrix,
    k: usize,
) -> Result<Vec<usize>, InklingCompilerError> {
    let d = states.hidden_dim();
    let k_clamped = k.min(d).max(1);
    let dynamic = discover_top_k_rms_outlier_coords(states, k_clamped)?;
    let mut union_set: BTreeSet<usize> = dynamic.into_iter().collect();
    for &c in &EMPIRICAL_OUTLIER_COORDS {
        if c < d {
            union_set.insert(c);
        }
    }
    Ok(union_set.into_iter().collect())
}

/// Compute a causally-scoped readout target at `site` using [`collect_causal_downstream_queries`],
/// dynamic top-$K$ (`K = 8..16`) RMS outlier discovery unioned with [`EMPIRICAL_OUTLIER_COORDS`],
/// and 4-tap `ShortConv` `(1 + w_conv[:, 3]) / sqrt(5)` cursor precompensation.
#[allow(clippy::too_many_arguments)]
pub fn compute_causal_site_readout_target(
    site: LoopSiteCoord,
    reader_bank: &InklingReaderQueryBank,
    calibration_states: &StateMatrix,
    dynamic_outlier_k: usize,
    block_state_v: &[f64],
    h_final: &[f64],
    alpha_block_fin: f64,
    norm_weight: &[f64],
    unembed_pos: &[f64],
    unembed_negs: &StateMatrix,
    raw_logit_pos: f64,
    raw_logits_neg: &[f64],
    sconv: &ShortConvWeights,
    target_logit_delta: f64,
) -> Result<CodaReadoutTarget, InklingCompilerError> {
    let causal_queries = collect_causal_downstream_queries(reader_bank, site, false)?;
    let outlier_coords = merge_outlier_coords_with_empirical(calibration_states, dynamic_outlier_k)?;
    let opts = CodaReadoutOptions {
        target_logit_delta,
        outlier_coords,
        ..CodaReadoutOptions::default()
    };
    compute_coda_l23_readout_target(
        block_state_v,
        h_final,
        alpha_block_fin,
        norm_weight,
        unembed_pos,
        unembed_negs,
        raw_logit_pos,
        raw_logits_neg,
        sconv,
        causal_queries.as_ref(),
        &opts,
    )
}
