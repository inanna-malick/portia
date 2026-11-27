//! `faer`-accelerated SIMD/Rayon Orthonormal Subspaces, Nullspace Projections (`AlphaEdit`),
//! Tiered Priority Unions, & Streaming Top-SVD (`numerics::subspace`).

use crate::error::V2CompilerError;
use crate::numerics::{dot_f64, l2_norm, StateMatrix};
use faer::Mat;
use serde::{Deserialize, Serialize};

const ORTHONORMAL_DESERIALIZE_FROB_TOL: f64 = 1e-5;

#[derive(Deserialize)]
struct RawOrthonormalSubspace {
    hidden_dim: usize,
    rank: usize,
    col_major: Vec<f64>,
    singular_values: Vec<f64>,
    #[serde(default)]
    priority_cols: usize,
}

/// Orthonormal column basis $\mathbf{Q} \in \mathbb{R}^{d \times r}$ ($\mathbf{Q}^\top \mathbf{Q} = \mathbf{I}_r$)
/// stored in column-major layout (`col_major.len() == r * d`) for cache-local dot-product projections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawOrthonormalSubspace")]
pub struct OrthonormalSubspace {
    hidden_dim: usize,
    rank: usize,
    col_major: Vec<f64>,
    singular_values: Vec<f64>,
    /// Number of leading basis columns carrying `10×` priority weight during 1-ULP `bf16` lattice polish.
    #[serde(default)]
    priority_cols: usize,
}

impl TryFrom<RawOrthonormalSubspace> for OrthonormalSubspace {
    type Error = String;

    fn try_from(raw: RawOrthonormalSubspace) -> Result<Self, Self::Error> {
        if raw.rank > raw.hidden_dim {
            return Err(format!(
                "OrthonormalSubspace rank ({}) exceeds hidden_dim ({})",
                raw.rank, raw.hidden_dim
            ));
        }
        let expected_len = raw
            .rank
            .checked_mul(raw.hidden_dim)
            .ok_or_else(|| "OrthonormalSubspace rank * hidden_dim overflow".to_string())?;
        if raw.col_major.len() != expected_len {
            return Err(format!(
                "OrthonormalSubspace col_major length ({}) != rank * hidden_dim ({expected_len})",
                raw.col_major.len()
            ));
        }
        if raw.singular_values.len() != raw.rank {
            return Err(format!(
                "OrthonormalSubspace singular_values length ({}) != rank ({})",
                raw.singular_values.len(),
                raw.rank
            ));
        }
        if raw.priority_cols > raw.rank {
            return Err(format!(
                "OrthonormalSubspace priority_cols ({}) exceeds rank ({})",
                raw.priority_cols, raw.rank
            ));
        }
        if raw.col_major.iter().any(|v| !v.is_finite()) {
            return Err("OrthonormalSubspace col_major contains non-finite element".to_string());
        }
        if raw
            .singular_values
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(
                "OrthonormalSubspace singular_values must be finite and >= 0.0".to_string(),
            );
        }
        if raw.rank > 0 && raw.hidden_dim > 0 {
            let d = raw.hidden_dim;
            let mut err_sq = 0.0_f64;
            for i in 0..raw.rank {
                let qi = &raw.col_major[i * d..(i + 1) * d];
                for j in 0..raw.rank {
                    let qj = &raw.col_major[j * d..(j + 1) * d];
                    let target = if i == j { 1.0 } else { 0.0 };
                    let delta = dot_f64(qi, qj) - target;
                    err_sq += delta * delta;
                }
            }
            let frob = err_sq.sqrt();
            if !frob.is_finite() || frob > ORTHONORMAL_DESERIALIZE_FROB_TOL {
                return Err(format!(
                    "OrthonormalSubspace basis is not orthonormal: ||Q^T Q - I||_F = {frob:.3e} > {ORTHONORMAL_DESERIALIZE_FROB_TOL:.1e}"
                ));
            }
        }
        Ok(Self {
            hidden_dim: raw.hidden_dim,
            rank: raw.rank,
            col_major: raw.col_major,
            singular_values: raw.singular_values,
            priority_cols: raw.priority_cols,
        })
    }
}

impl OrthonormalSubspace {
    /// Empty zero-rank subspace in $\mathbb{R}^d$ (identity `project_out`).
    #[must_use]
    pub const fn empty(hidden_dim: usize) -> Self {
        Self {
            hidden_dim,
            rank: 0,
            col_major: Vec::new(),
            singular_values: Vec::new(),
            priority_cols: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    #[inline]
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    #[must_use]
    pub const fn priority_cols(&self) -> usize {
        self.priority_cols
    }

    #[inline]
    #[must_use]
    pub fn with_all_priority(mut self) -> Self {
        self.priority_cols = self.rank;
        self
    }

    #[inline]
    #[must_use]
    pub fn singular_values(&self) -> &[f64] {
        &self.singular_values
    }

    #[inline]
    #[must_use]
    pub fn basis_col(&self, col_idx: usize) -> &[f64] {
        let s = col_idx * self.hidden_dim;
        &self.col_major[s..s + self.hidden_dim]
    }

    /// Extract the top-rank row-space basis of an `(m, d)` matrix via `faer` thin SVD:
    /// retains singular directions with $\sigma_i \ge \text{rel\_sv\_tol} \cdot \sigma_0$, capped at `max_rank`.
    pub fn from_row_space_svd(
        context: &'static str,
        rows_mat: &StateMatrix,
        rel_sv_tol: f64,
        max_rank: usize,
    ) -> Result<Self, V2CompilerError> {
        let d = rows_mat.hidden_dim();
        if max_rank == 0 || rows_mat.nrows() == 0 {
            return Ok(Self::empty(d));
        }
        let mat = rows_mat.to_faer();
        let svd = mat
            .thin_svd()
            .map_err(|_| V2CompilerError::SvdConvergence { context })?;
        let s_diag = svd.S().column_vector();
        let v_mat = svd.V();
        let n_sv = s_diag.nrows();
        if n_sv == 0 {
            return Ok(Self::empty(d));
        }
        let s0 = s_diag[0];
        if !s0.is_finite() || s0 <= 1e-12 {
            return Ok(Self::empty(d));
        }
        let cutoff = (rel_sv_tol.max(1e-12)) * s0;
        let mut col_major = Vec::new();
        let mut kept_svs = Vec::new();
        for k in 0..n_sv.min(max_rank) {
            let sv = s_diag[k];
            if sv >= cutoff {
                kept_svs.push(sv);
                for i in 0..d {
                    col_major.push(v_mat[(i, k)]);
                }
            }
        }
        let rank = kept_svs.len();
        Ok(Self {
            hidden_dim: d,
            rank,
            col_major,
            singular_values: kept_svs,
            priority_cols: 0,
        })
    }

    /// Combine multiple forbidden subspaces into a single orthonormal basis spanning their sum.
    pub fn union_bases(
        context: &'static str,
        hidden_dim: usize,
        bases: &[&OrthonormalSubspace],
        max_rank: usize,
    ) -> Result<Self, V2CompilerError> {
        let total_cols: usize = bases.iter().map(|b| b.rank).sum();
        if total_cols == 0 || max_rank == 0 {
            return Ok(Self::empty(hidden_dim));
        }
        let mut rows_data = Vec::with_capacity(total_cols * hidden_dim);
        for b in bases {
            if b.hidden_dim != hidden_dim {
                return Err(V2CompilerError::DimensionMismatch {
                    context,
                    expected: hidden_dim,
                    actual: b.hidden_dim,
                });
            }
            for c in 0..b.rank {
                rows_data.extend_from_slice(b.basis_col(c));
            }
        }
        let stacked = StateMatrix::try_new(context, total_cols, hidden_dim, rows_data)?;
        let mut out = Self::from_row_space_svd(context, &stacked, 1e-6, max_rank)?;
        if bases.iter().all(|b| b.rank == 0 || b.priority_cols == b.rank) {
            out.priority_cols = out.rank;
        }
        Ok(out)
    }

    /// Tiered orthonormal union keeping `high_priority` columns first (marked `priority_cols` for `10×`
    /// `bf16` lattice polish), followed by orthogonalized `mid_priority` (`W_V`) and `tail_priority`
    /// (`W_rot`), strictly capped at `max_rank` without ever truncating higher-priority tiers.
    pub fn tiered_union(
        context: &'static str,
        hidden_dim: usize,
        high_priority: &[&OrthonormalSubspace],
        mid_priority: &[&OrthonormalSubspace],
        tail_priority: &[&OrthonormalSubspace],
        max_rank: usize,
    ) -> Result<Self, V2CompilerError> {
        let q_hi = Self::union_bases(context, hidden_dim, high_priority, hidden_dim)?;
        if q_hi.rank > max_rank {
            return Err(V2CompilerError::MandatoryForbiddenRankExceeded {
                rule: context.to_string(),
                mandatory_rank: q_hi.rank,
                max_rank,
            });
        }
        if max_rank == 0 {
            return Ok(Self::empty(hidden_dim));
        }
        let priority_cols = q_hi.rank;
        let mut col_major = q_hi.col_major.clone();
        let mut svs = q_hi.singular_values.clone();
        let mut cur = q_hi;

        for tier in [mid_priority, tail_priority] {
            let rem = max_rank.saturating_sub(cur.rank);
            if rem == 0 {
                break;
            }
            let n_tier: usize = tier.iter().map(|b| b.rank).sum();
            if n_tier == 0 {
                continue;
            }
            let mut perp_rows = Vec::with_capacity(n_tier * hidden_dim);
            let mut kept = 0usize;
            for b in tier {
                if b.hidden_dim != hidden_dim {
                    return Err(V2CompilerError::DimensionMismatch {
                        context,
                        expected: hidden_dim,
                        actual: b.hidden_dim,
                    });
                }
                for c in 0..b.rank {
                    let p = cur.project_out(b.basis_col(c));
                    if l2_norm(&p) > 1e-6 {
                        perp_rows.extend_from_slice(&p);
                        kept += 1;
                    }
                }
            }
            if kept > 0 {
                let mat = StateMatrix::try_new(context, kept, hidden_dim, perp_rows)?;
                let q_add = Self::from_row_space_svd(context, &mat, 1e-5, rem)?;
                for c in 0..q_add.rank {
                    // Re-orthogonalize against `cur` for `< 1e-15` cross-tier orthogonality:
                    let clean = cur.project_out(q_add.basis_col(c));
                    let nrm = l2_norm(&clean);
                    if nrm > 1e-7 {
                        for &v in &clean {
                            col_major.push(v / nrm);
                        }
                        svs.push(q_add.singular_values[c]);
                        cur.rank += 1;
                        cur.col_major.clone_from(&col_major);
                    }
                }
            }
        }
        Ok(Self {
            hidden_dim,
            rank: svs.len(),
            col_major,
            singular_values: svs,
            priority_cols,
        })
    }

    pub(crate) fn from_orthonormal_parts(
        hidden_dim: usize,
        col_major: Vec<f64>,
        singular_values: Vec<f64>,
        all_priority: bool,
    ) -> Self {
        let rank = singular_values.len();
        Self {
            hidden_dim,
            rank,
            col_major,
            singular_values,
            priority_cols: if all_priority { rank } else { 0 },
        }
    }

    #[must_use]
    pub fn coords(&self, v: &[f64]) -> Vec<f64> {
        debug_assert_eq!(v.len(), self.hidden_dim);
        (0..self.rank)
            .map(|c| dot_f64(self.basis_col(c), v))
            .collect()
    }

    #[must_use]
    pub fn leakage_norm(&self, v: &[f64]) -> f64 {
        l2_norm(&self.coords(v))
    }

    #[must_use]
    pub fn retained_energy_fraction(&self, v: &[f64]) -> f64 {
        let full_sq = dot_f64(v, v);
        if full_sq <= 1e-24 {
            return 0.0;
        }
        let proj = self.project_out(v);
        (dot_f64(&proj, &proj) / full_sq).clamp(0.0, 1.0)
    }

    #[must_use]
    pub fn project_out(&self, v: &[f64]) -> Vec<f64> {
        debug_assert_eq!(v.len(), self.hidden_dim);
        let mut out = v.to_vec();
        if self.rank == 0 {
            return out;
        }
        for _pass in 0..2 {
            for c in 0..self.rank {
                let q = self.basis_col(c);
                let alpha = dot_f64(q, &out);
                for (oi, &qi) in out.iter_mut().zip(q.iter()) {
                    *oi -= alpha * qi;
                }
            }
        }
        out
    }

    #[must_use]
    pub fn project_onto(&self, v: &[f64]) -> Vec<f64> {
        let perp = self.project_out(v);
        v.iter().zip(&perp).map(|(&vi, &pi)| vi - pi).collect()
    }

    /// Lift `r`-dimensional subspace coordinates $\mathbf{z} \in \mathbb{R}^r$ back to ambient
    /// space $\mathbf{Q} \mathbf{z} = \sum_{k=0}^{r-1} z_k \mathbf{q}_k \in \mathbb{R}^d$.
    #[must_use]
    pub fn lift(&self, coords: &[f64]) -> Vec<f64> {
        debug_assert_eq!(coords.len(), self.rank);
        let mut out = vec![0.0_f64; self.hidden_dim];
        for (c, &z_c) in coords.iter().enumerate().take(self.rank) {
            if z_c != 0.0 {
                let col = self.basis_col(c);
                for (oi, &qi) in out.iter_mut().zip(col.iter()) {
                    *oi += z_c * qi;
                }
            }
        }
        out
    }

    #[must_use]
    pub fn to_faer_tall(&self) -> Mat<f64> {
        Mat::from_fn(self.hidden_dim, self.rank, |i, j| {
            self.col_major[j * self.hidden_dim + i]
        })
    }
}
