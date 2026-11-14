//! Streaming Randomized Subspace SVD for Tall Vocabulary Matrices (`lm_head * final_norm`) (`numerics::wu_svd`).

use crate::error::V2CompilerError;
use crate::numerics::safetensors_io::{load_optional_safetensor_f64, load_safetensor_f64};
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::StateMatrix;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};
use std::path::Path;

impl OrthonormalSubspace {
    /// Deterministic 2-pass randomized subspace iteration extracting the top-`max_rank` right singular
    /// subspace of a tall `(nrows, d)` row-major matrix in `< 768 KB` scratch memory.
    pub fn from_tall_row_major_top_svd(
        context: &'static str,
        nrows: usize,
        d: usize,
        row_major: &[f64],
        max_rank: usize,
    ) -> Result<Self, V2CompilerError> {
        if row_major.len() != nrows * d {
            return Err(V2CompilerError::DimensionMismatch {
                context,
                expected: nrows * d,
                actual: row_major.len(),
            });
        }
        if max_rank == 0 || nrows == 0 || d == 0 {
            return Ok(Self::empty(d));
        }
        if nrows <= 4 * d {
            let sm = StateMatrix::try_new(context, nrows, d, row_major.to_vec())?;
            return Ok(Self::from_row_space_svd(context, &sm, 1e-6, max_rank)?.with_all_priority());
        }
        let oversampled = (max_rank + 16).min(d);
        let mut q_cur = Mat::<f64>::from_fn(d, oversampled, |i, j| {
            let mut z = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_add((j as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                .wrapping_add(0x94D0_49BB_1331_11EB);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z as f64) / (u64::MAX as f64)) * 2.0 - 1.0
        });
        let chunk_rows = 2048usize;
        let mut y_buf = vec![0.0_f64; chunk_rows * oversampled];
        let mut z_mat = Mat::<f64>::zeros(d, oversampled);

        for _iter in 0..2 {
            z_mat.fill(0.0);
            let ncols = q_cur.ncols();
            for start in (0..nrows).step_by(chunk_rows) {
                let m = (nrows - start).min(chunk_rows);
                let a_sub =
                    MatRef::from_row_major_slice(&row_major[start * d..(start + m) * d], m, d);
                let mut y_sub = MatMut::from_row_major_slice_mut(&mut y_buf[..m * ncols], m, ncols);
                matmul(
                    y_sub.as_mut(),
                    Accum::Replace,
                    a_sub,
                    q_cur.as_ref(),
                    1.0,
                    Par::rayon(0),
                );
                matmul(
                    z_mat.as_mut(),
                    Accum::Add,
                    a_sub.transpose(),
                    y_sub.as_ref(),
                    1.0,
                    Par::rayon(0),
                );
            }
            let svd_z = z_mat
                .thin_svd()
                .map_err(|_| V2CompilerError::SvdConvergence { context })?;
            q_cur = svd_z.U().to_owned();
        }

        let l = q_cur.ncols();
        let mut gram = Mat::<f64>::zeros(l, l);
        for start in (0..nrows).step_by(chunk_rows) {
            let m = (nrows - start).min(chunk_rows);
            let a_sub = MatRef::from_row_major_slice(&row_major[start * d..(start + m) * d], m, d);
            let mut y_sub = MatMut::from_row_major_slice_mut(&mut y_buf[..m * l], m, l);
            matmul(
                y_sub.as_mut(),
                Accum::Replace,
                a_sub,
                q_cur.as_ref(),
                1.0,
                Par::rayon(0),
            );
            matmul(
                gram.as_mut(),
                Accum::Add,
                y_sub.as_ref().transpose(),
                y_sub.as_ref(),
                1.0,
                Par::rayon(0),
            );
        }
        let svd_g = gram
            .thin_svd()
            .map_err(|_| V2CompilerError::SvdConvergence { context })?;
        let mut v_top = Mat::<f64>::zeros(d, l);
        matmul(
            v_top.as_mut(),
            Accum::Replace,
            q_cur.as_ref(),
            svd_g.U(),
            1.0,
            Par::rayon(0),
        );

        let s_diag = svd_g.S().column_vector();
        let rank = max_rank.min(l);
        let mut col_major = Vec::with_capacity(rank * d);
        let mut kept_svs = Vec::with_capacity(rank);
        for k in 0..rank {
            let sv = s_diag[k].max(0.0).sqrt();
            if sv <= 1e-12 {
                break;
            }
            kept_svs.push(sv);
            for i in 0..d {
                col_major.push(v_top[(i, k)]);
            }
        }
        Ok(Self::from_orthonormal_parts(d, col_major, kept_svs, true))
    }
}

/// Extract the exact top-`max_rank` right singular subspace of `lm_head.weight * diag(1 + final_norm.weight)`.
pub fn load_w_u_top_singular_subspace(
    snapshot_dir: &Path,
    max_rank: usize,
) -> Result<OrthonormalSubspace, V2CompilerError> {
    let (shape, mut wu_data) = load_safetensor_f64(snapshot_dir, "lm_head.weight")?;
    if shape.len() != 2 {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_w_u_top_singular_subspace",
            reason: format!("expected 2D lm_head.weight, got shape {shape:?}"),
        });
    }
    let (vocab_rows, d) = (shape[0], shape[1]);
    if let Some((norm_shape, norm_raw)) =
        load_optional_safetensor_f64(snapshot_dir, "model.language_model.norm.weight")?
    {
        if norm_shape != [d] {
            return Err(V2CompilerError::InvalidConfig {
                context: "load_w_u_top_singular_subspace",
                reason: format!("expected final norm shape [{d}], got {norm_shape:?}"),
            });
        }
        let norm_scale: Vec<f64> = norm_raw.into_iter().map(|w| 1.0 + w).collect();
        for row in wu_data.chunks_exact_mut(d) {
            for (w, &s) in row.iter_mut().zip(&norm_scale) {
                *w *= s;
            }
        }
    }
    OrthonormalSubspace::from_tall_row_major_top_svd("wu_top_svd", vocab_rows, d, &wu_data, max_rank)
}
