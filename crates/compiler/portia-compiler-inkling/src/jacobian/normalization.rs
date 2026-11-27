use super::*;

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
