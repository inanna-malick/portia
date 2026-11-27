use crate::{OrthonormalSubspace, StateMatrix};
use portia_arch::error::V2CompilerError;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};
pub const SVD_STREAM_CHUNK_ROWS: usize = 2048;

impl OrthonormalSubspace {
    /// Deterministic 2-pass randomized subspace iteration over a chunked row provider `for_each_chunk`,
    /// keeping scratch memory bounded to `< 16 MiB` even on `248k x 5120` vocabularies.
    pub fn from_chunked_tall_top_svd<P>(
        context: &'static str,
        nrows: usize,
        d: usize,
        max_rank: usize,
        mut run_pass: P,
    ) -> Result<Self, V2CompilerError>
    where
        P: FnMut(
            &mut dyn FnMut(&[f64], usize) -> Result<(), V2CompilerError>,
        ) -> Result<(), V2CompilerError>,
    {
        if max_rank == 0 || nrows == 0 || d == 0 {
            return Ok(Self::empty(d));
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
        let mut y_buf = vec![0.0_f64; SVD_STREAM_CHUNK_ROWS * oversampled];
        let mut z_mat = Mat::<f64>::zeros(d, oversampled);

        for _iter in 0..2 {
            z_mat.fill(0.0);
            let ncols = q_cur.ncols();
            run_pass(&mut |chunk_flat, m| {
                let a_sub = MatRef::from_row_major_slice(chunk_flat, m, d);
                let mut y_sub =
                    MatMut::from_row_major_slice_mut(&mut y_buf[..m * ncols], m, ncols);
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
                Ok(())
            })?;
            let svd_z = z_mat
                .thin_svd()
                .map_err(|_| V2CompilerError::SvdConvergence { context })?;
            q_cur = svd_z.U().to_owned();
        }

        let l = q_cur.ncols();
        let mut gram = Mat::<f64>::zeros(l, l);
        run_pass(&mut |chunk_flat, m| {
            let a_sub = MatRef::from_row_major_slice(chunk_flat, m, d);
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
            Ok(())
        })?;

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
        Self::from_chunked_tall_top_svd(context, nrows, d, max_rank, |sink| {
            for start in (0..nrows).step_by(SVD_STREAM_CHUNK_ROWS) {
                let m = (nrows - start).min(SVD_STREAM_CHUNK_ROWS);
                sink(&row_major[start * d..(start + m) * d], m)?;
            }
            Ok(())
        })
    }
}
