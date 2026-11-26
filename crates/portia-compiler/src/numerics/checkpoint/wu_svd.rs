//! Streaming Randomized Subspace SVD for Tall Vocabulary Matrices (`lm_head * final_norm`) (`numerics::wu_svd`).

use crate::error::V2CompilerError;
use crate::numerics::checkpoint::io::{
    inspect_exact_safetensor_matrix_2d_shape, inspect_safetensor_matrix_2d_shape,
    load_exact_safetensor_f64, load_optional_safetensor_f64, load_safetensor_f64,
    resolve_checkpoint_layout, stream_exact_safetensor_2d_chunks_f64,
    stream_safetensor_2d_chunks_f64, ResolvedCheckpointLayout,
};
use crate::numerics::checkpoint::qwen_config::Qwen35CheckpointConfig;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{effective_rmsnorm_scale, qwen35_rmsnorm_1p_scale, StateMatrix};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};
use portia_core::RmsNormWeightConvention;
use std::path::Path;

const SVD_STREAM_CHUNK_ROWS: usize = 2048;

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

/// Extract the exact top-`max_rank` right singular subspace of `W_U * diag(effective_norm_scale)`
/// using an explicit [`ResolvedCheckpointLayout`] and [`RmsNormWeightConvention`].
pub fn load_w_u_top_singular_subspace_with_layout(
    snapshot_dir: &Path,
    max_rank: usize,
    layout: &ResolvedCheckpointLayout,
    norm_convention: RmsNormWeightConvention,
) -> Result<OrthonormalSubspace, V2CompilerError> {
    let (vocab_rows, d) =
        inspect_exact_safetensor_matrix_2d_shape(snapshot_dir, &layout.output_head_tensor_key)?;
    let (norm_shape, norm_raw) =
        load_exact_safetensor_f64(snapshot_dir, &layout.final_norm_tensor_key)?;
    if norm_shape != [d] {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_w_u_top_singular_subspace_with_layout",
            reason: format!("expected final norm shape [{d}], got {norm_shape:?}"),
        });
    }
    let norm_scale = effective_rmsnorm_scale(norm_convention, &norm_raw);

    if vocab_rows <= 4 * d {
        let (_, mut wu_data) =
            load_exact_safetensor_f64(snapshot_dir, &layout.output_head_tensor_key)?;
        for row in wu_data.chunks_exact_mut(d) {
            for (w, &s) in row.iter_mut().zip(&norm_scale) {
                *w *= s;
            }
        }
        return OrthonormalSubspace::from_tall_row_major_top_svd(
            "wu_top_svd",
            vocab_rows,
            d,
            &wu_data,
            max_rank,
        );
    }

    let mut scaled_chunk = vec![0.0_f64; SVD_STREAM_CHUNK_ROWS * d];
    OrthonormalSubspace::from_chunked_tall_top_svd("wu_top_svd", vocab_rows, d, max_rank, |sink| {
        stream_exact_safetensor_2d_chunks_f64(
            snapshot_dir,
            &layout.output_head_tensor_key,
            None,
            SVD_STREAM_CHUNK_ROWS,
            |_start, m, ncols, raw_chunk| {
                let dst = &mut scaled_chunk[..m * ncols];
                dst.copy_from_slice(raw_chunk);
                for row in dst.chunks_exact_mut(ncols) {
                    for (w, &s) in row.iter_mut().zip(&norm_scale) {
                        *w *= s;
                    }
                }
                sink(dst, m)
            },
        )?;
        Ok(())
    })
}

/// Extract the exact top-`max_rank` right singular subspace of `W_U * diag(final_norm)`
/// using bounded-memory `2048`-row `.safetensors` streaming (`< 16 MiB` scratch RAM on `0.8B`).
///
/// Automatically honors `config.json` (`DirectWeight` vs `OnePlusOffset` and `tie_word_embeddings`)
/// when `snapshot_dir/config.json` is present.
pub fn load_w_u_top_singular_subspace(
    snapshot_dir: &Path,
    max_rank: usize,
) -> Result<OrthonormalSubspace, V2CompilerError> {
    if snapshot_dir.join("config.json").is_file() {
        if let Ok(cfg) = Qwen35CheckpointConfig::from_checkpoint_dir(snapshot_dir) {
            let layout = resolve_checkpoint_layout(snapshot_dir, &cfg)?;
            return load_w_u_top_singular_subspace_with_layout(
                snapshot_dir,
                max_rank,
                &layout,
                cfg.rmsnorm_convention,
            );
        }
    }
    let Ok((vocab_rows, d)) = inspect_safetensor_matrix_2d_shape(snapshot_dir, "lm_head.weight")
    else {
        let (shape, _) = load_safetensor_f64(snapshot_dir, "lm_head.weight")?;
        return Err(V2CompilerError::InvalidConfig {
            context: "load_w_u_top_singular_subspace",
            reason: format!("expected 2D lm_head.weight, got shape {shape:?}"),
        });
    };
    let norm_scale = match load_optional_safetensor_f64(
        snapshot_dir,
        "model.language_model.norm.weight",
    )? {
        Some((norm_shape, norm_raw)) => {
            if norm_shape != [d] {
                return Err(V2CompilerError::InvalidConfig {
                    context: "load_w_u_top_singular_subspace",
                    reason: format!("expected final norm shape [{d}], got {norm_shape:?}"),
                });
            }
            Some(qwen35_rmsnorm_1p_scale(&norm_raw))
        }
        None => None,
    };

    if vocab_rows <= 4 * d {
        let (_, mut wu_data) = load_safetensor_f64(snapshot_dir, "lm_head.weight")?;
        if let Some(ref scale) = norm_scale {
            for row in wu_data.chunks_exact_mut(d) {
                for (w, &s) in row.iter_mut().zip(scale) {
                    *w *= s;
                }
            }
        }
        return OrthonormalSubspace::from_tall_row_major_top_svd(
            "wu_top_svd",
            vocab_rows,
            d,
            &wu_data,
            max_rank,
        );
    }

    let mut scaled_chunk = vec![0.0_f64; SVD_STREAM_CHUNK_ROWS * d];
    OrthonormalSubspace::from_chunked_tall_top_svd("wu_top_svd", vocab_rows, d, max_rank, |sink| {
        stream_safetensor_2d_chunks_f64(
            snapshot_dir,
            "lm_head.weight",
            None,
            SVD_STREAM_CHUNK_ROWS,
            |_start, m, ncols, raw_chunk| {
                if let Some(ref scale) = norm_scale {
                    let dst = &mut scaled_chunk[..m * ncols];
                    dst.copy_from_slice(raw_chunk);
                    for row in dst.chunks_exact_mut(ncols) {
                        for (w, &s) in row.iter_mut().zip(scale) {
                            *w *= s;
                        }
                    }
                    sink(dst, m)
                } else {
                    sink(raw_chunk, m)
                }
            },
        )?;
        Ok(())
    })
}
