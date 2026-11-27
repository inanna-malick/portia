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
use crate::numerics::{effective_rmsnorm_scale, qwen35_rmsnorm_1p_scale};
use portia_core::RmsNormWeightConvention;
use std::path::Path;

use portia_numerics::SVD_STREAM_CHUNK_ROWS;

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
        let cfg = Qwen35CheckpointConfig::from_checkpoint_dir(snapshot_dir)?;
        let layout = resolve_checkpoint_layout(snapshot_dir, &cfg)?;
        return load_w_u_top_singular_subspace_with_layout(
            snapshot_dir,
            max_rank,
            &layout,
            cfg.rmsnorm_convention,
        );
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
