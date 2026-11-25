//! Math-library-agnostic contiguous state matrices (`RowMajorStates`), canonical Qwen3.5
//! `1.0 + norm_weight` RMSNorm helpers, submerged `SO(d)` chordal rotators, and `half::bf16` helpers.
//!
//! Zero `nalgebra` or `faer` types appear in public fields—domain callers pass plain `&[f64]`,
//! `&[f32]`, or `&[bf16]` slices, keeping internal numerical backends 100% swappable.

pub mod activation_sidecar;
pub mod checkpoint;
pub mod eval;
pub mod sod;
pub mod stratify;
pub mod subspace;

pub use checkpoint::{hf_cache, io as safetensors_io, qwen_config};
pub use eval::deltanet as deltanet_eval;

use crate::error::V2CompilerError;
pub use crate::numerics::activation_sidecar::{
    canonicalize_zero_f64, read_activation_sidecar, write_f64_row_matrices_sidecar,
};
pub use crate::numerics::subspace::OrthonormalSubspace;
use faer::Mat;
use half::bf16;
use serde::{Deserialize, Serialize};

/// Validated non-empty `(n_samples, hidden_dim)` row-major matrix of Transformer activations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateMatrix {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

impl StateMatrix {
    /// Construct a validated `(nrows, ncols)` row-major activation matrix.
    pub fn try_new(
        context: &'static str,
        nrows: usize,
        ncols: usize,
        data: Vec<f64>,
    ) -> Result<Self, V2CompilerError> {
        if nrows == 0 || ncols == 0 {
            return Err(V2CompilerError::EmptyMatrix {
                context,
                nrows,
                ncols,
            });
        }
        if data.len() != nrows.saturating_mul(ncols) {
            return Err(V2CompilerError::DimensionMismatch {
                context,
                expected: nrows * ncols,
                actual: data.len(),
            });
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err(V2CompilerError::NonFiniteValue { context });
        }
        Ok(Self { nrows, ncols, data })
    }

    /// Construct from nested row vectors `Vec<Vec<f64>>` (e.g. stdio JSON capture responses).
    pub fn from_rows(context: &'static str, rows: &[Vec<f64>]) -> Result<Self, V2CompilerError> {
        let Some(first) = rows.first() else {
            return Err(V2CompilerError::EmptyMatrix {
                context,
                nrows: 0,
                ncols: 0,
            });
        };
        let ncols = first.len();
        if ncols == 0 {
            return Err(V2CompilerError::EmptyMatrix {
                context,
                nrows: rows.len(),
                ncols: 0,
            });
        }
        let mut data = Vec::with_capacity(rows.len() * ncols);
        for row in rows {
            if row.len() != ncols {
                return Err(V2CompilerError::DimensionMismatch {
                    context,
                    expected: ncols,
                    actual: row.len(),
                });
            }
            data.extend_from_slice(row);
        }
        Self::try_new(context, rows.len(), ncols, data)
    }

    /// Vertically concatenate multiple `StateMatrix` blocks sharing the same `ncols`.
    pub fn vstack(context: &'static str, blocks: &[&StateMatrix]) -> Result<Self, V2CompilerError> {
        let Some(first) = blocks.first() else {
            return Err(V2CompilerError::EmptyMatrix {
                context,
                nrows: 0,
                ncols: 0,
            });
        };
        let d = first.ncols;
        let total_rows: usize = blocks.iter().map(|b| b.nrows).sum();
        let mut data = Vec::with_capacity(total_rows * d);
        for b in blocks {
            if b.ncols != d {
                return Err(V2CompilerError::DimensionMismatch {
                    context,
                    expected: d,
                    actual: b.ncols,
                });
            }
            data.extend_from_slice(&b.data);
        }
        Self::try_new(context, total_rows, d, data)
    }

    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    #[must_use]
    pub const fn hidden_dim(&self) -> usize {
        self.ncols
    }

    #[inline]
    #[must_use]
    pub fn row(&self, r: usize) -> &[f64] {
        let start = r * self.ncols;
        &self.data[start..start + self.ncols]
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Convert to a `faer::Mat<f64>` of shape `(nrows, ncols)`.
    #[must_use]
    pub fn to_faer(&self) -> Mat<f64> {
        Mat::from_fn(self.nrows, self.ncols, |i, j| self.data[i * self.ncols + j])
    }

    /// Quantize every coordinate to `half::bf16` and convert back to `f64` (matching GPU `bf16` grid).
    #[must_use]
    pub fn quantize_bf16(&self) -> Self {
        let data = self
            .data
            .iter()
            .map(|&v| bf16::from_f64(v).to_f64())
            .collect();
        Self {
            nrows: self.nrows,
            ncols: self.ncols,
            data,
        }
    }

    /// Mean row centroid $\bar{\mathbf{x}} \in \mathbb{R}^d$.
    #[must_use]
    pub fn mean_row(&self) -> Vec<f64> {
        let mut mu = vec![0.0; self.ncols];
        let inv_n = 1.0 / (self.nrows as f64);
        for r in 0..self.nrows {
            let row = self.row(r);
            for j in 0..self.ncols {
                mu[j] += row[j] * inv_n;
            }
        }
        mu
    }

    /// Matrix-vector product $\mathbf{X} \mathbf{w} \in \mathbb{R}^{\text{nrows}}$.
    pub fn matvec(&self, w: &[f64]) -> Result<Vec<f64>, V2CompilerError> {
        if w.len() != self.ncols {
            return Err(V2CompilerError::DimensionMismatch {
                context: "StateMatrix::matvec",
                expected: self.ncols,
                actual: w.len(),
            });
        }
        let mut out = Vec::with_capacity(self.nrows);
        for r in 0..self.nrows {
            out.push(dot_f64(self.row(r), w));
        }
        Ok(out)
    }
}

#[inline]
#[must_use]
pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
#[must_use]
pub fn l2_norm(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        faer::ColRef::from_slice(v).norm_l2()
    }
}

#[must_use]
pub fn normalize_unit_vec(v: &[f64]) -> Option<Vec<f64>> {
    let n = l2_norm(v);
    if !n.is_finite() || n <= 1e-12 {
        None
    } else {
        Some(v.iter().map(|&x| x / n).collect())
    }
}

#[inline]
#[must_use]
pub fn quantize_slice_bf16_f64(v: &[f64]) -> Vec<f64> {
    v.iter().map(|&x| bf16::from_f64(x).to_f64()).collect()
}

#[inline]
#[must_use]
pub fn slice_to_bf16_vec(v: &[f64]) -> Vec<bf16> {
    v.iter().map(|&x| bf16::from_f64(x)).collect()
}

#[inline]
#[must_use]
pub fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// Canonical Qwen3.5 `Qwen3_5RMSNorm` effective gain scale $\gamma_i = 1.0 + w_i$.
#[inline]
#[must_use]
pub fn qwen35_rmsnorm_1p_scale(raw_norm_weight: &[f64]) -> Vec<f64> {
    raw_norm_weight.iter().map(|&w| 1.0 + w).collect()
}

/// Multiply vector `vec` coordinate-wise by Qwen3.5's effective RMSNorm gain $(1.0 + w_i)$.
#[inline]
#[must_use]
pub fn apply_qwen35_rmsnorm_1p_weight(vec: &[f64], raw_norm_weight: &[f64]) -> Vec<f64> {
    debug_assert_eq!(vec.len(), raw_norm_weight.len());
    vec.iter()
        .zip(raw_norm_weight.iter())
        .map(|(&v, &w)| v * (1.0 + w))
        .collect()
}

#[must_use]
pub fn rms_norm_slice(x: &[f64], scale: &[f64], eps: f64) -> Vec<f64> {
    debug_assert_eq!(x.len(), scale.len());
    let d = x.len().max(1) as f64;
    let inv_rms = 1.0 / (dot_f64(x, x) / d + eps).sqrt();
    x.iter()
        .zip(scale.iter())
        .map(|(&xi, &si)| xi * inv_rms * si)
        .collect()
}

/// Evaluate Qwen3.5 `Qwen3_5RMSNorm` directly from raw checkpoint weights `w` (`scale = 1.0 + w`).
#[must_use]
pub fn rms_norm_qwen35_1p(x: &[f64], raw_norm_weight: &[f64], eps: f64) -> Vec<f64> {
    let scale = qwen35_rmsnorm_1p_scale(raw_norm_weight);
    rms_norm_slice(x, &scale, eps)
}

/// Exact norm-preserving `SO(d)` chordal rotation `h' = cos(theta)*h + ||h||*sin(theta)*v_perp`
/// where `v_perp` is orthogonal to BOTH `h` AND `q_forbidden` via 1-step joint Gram-Schmidt (`O(k*d)`).
#[must_use]
pub fn rotate_chordal_submerged(
    h: &[f64],
    raw_dir: &[f64],
    theta_rad: f64,
    q_forbidden: Option<&OrthonormalSubspace>,
) -> (Vec<f64>, Vec<f64>) {
    let r = l2_norm(h);
    let Some(h_hat) = normalize_unit_vec(h) else {
        return (h.to_vec(), vec![0.0; h.len()]);
    };
    let mut v = match q_forbidden {
        Some(q) => q.project_out(raw_dir),
        None => raw_dir.to_vec(),
    };
    let h_residual_dir = match q_forbidden {
        Some(q) => normalize_unit_vec(&q.project_out(&h_hat)),
        None => Some(h_hat),
    };
    if let Some(u_h) = h_residual_dir {
        let alpha = dot_f64(&u_h, &v);
        for (vi, &ui) in v.iter_mut().zip(&u_h) {
            *vi -= alpha * ui;
        }
    }
    if let Some(q) = q_forbidden {
        v = q.project_out(&v);
    }
    let v_perp = normalize_unit_vec(&v).unwrap_or_else(|| vec![0.0; h.len()]);
    let (s, c) = theta_rad.sin_cos();
    let mut h_new = vec![0.0; h.len()];
    let mut delta_tan = vec![0.0; h.len()];
    for i in 0..h.len() {
        delta_tan[i] = r * s * v_perp[i];
        h_new[i] = c * h[i] + delta_tan[i];
    }
    (h_new, delta_tan)
}

/// Deterministic zero-dependency 64-bit `SplitMix64` PRNG shared across `sham_c1` nullspace
/// controls and `MAP-Elites` boundary explorers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut z = self.state;
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() % (bound as u64)) as usize
        }
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    #[inline]
    pub fn next_open_unit(&mut self) -> f64 {
        self.next_f64().clamp(1e-15, 1.0 - 1e-15)
    }

    /// Sample `len` independent standard normal $\mathcal{N}(0, 1)$ variates via Box-Muller.
    pub fn randn_vec(&mut self, len: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let r = (-2.0 * self.next_open_unit().ln()).sqrt();
            let phi = std::f64::consts::TAU * self.next_open_unit();
            out.push(r * phi.cos());
            if out.len() < len {
                out.push(r * phi.sin());
            }
        }
        out
    }
}
