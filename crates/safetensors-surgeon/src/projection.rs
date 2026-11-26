//! Right-orthogonal protected-input-subspace projection (`Delta = Delta_raw - (Delta_raw Q) Q^T`)
//! and bounded-memory post-quantization leakage auditing (`||(round(W + Delta) - W) Q||_F`).

use crate::mmap::Reader;
use crate::{resolve_checkpoint_tensor_shard, DenseDeltaSource2D, SurgeonError};
use half::{bf16, f16};
use safetensors::Dtype;
use std::fs::File;
use std::path::Path;

const ORTHONORMAL_FROB_TOL: f64 = 1e-5;

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Verify that `q_rows` encodes `q_rank` orthonormal vectors in `R^cols` (`||Q^T Q - I||_F <= 1e-5`).
pub(crate) fn validate_orthonormal_basis_rows(
    name: &str,
    cols: usize,
    q_rank: usize,
    q_rows: &[f64],
) -> Result<(), SurgeonError> {
    if q_rank > cols {
        return Err(SurgeonError::InvalidSubspaceBasis {
            name: name.to_owned(),
            detail: format!("q_rank ({q_rank}) exceeds input column width ({cols})"),
        });
    }
    let expected = q_rank.checked_mul(cols).ok_or_else(|| SurgeonError::InvalidSubspaceBasis {
        name: name.to_owned(),
        detail: "q_rank * cols overflow".to_owned(),
    })?;
    if q_rows.len() != expected {
        return Err(SurgeonError::BufferLengthMismatch {
            name: name.to_owned(),
            expected,
            actual: q_rows.len(),
        });
    }
    if let Some(idx) = q_rows.iter().position(|v| !v.is_finite()) {
        let row = idx.checked_div(cols).unwrap_or(idx);
        let col = idx.checked_rem(cols).unwrap_or(0);
        return Err(SurgeonError::NonFiniteResult {
            name: name.to_owned(),
            row,
            col,
        });
    }
    if q_rank == 0 || cols == 0 {
        return Ok(());
    }
    let mut err_sq = 0.0_f64;
    for i in 0..q_rank {
        let qi = &q_rows[i * cols..(i + 1) * cols];
        for j in 0..q_rank {
            let qj = &q_rows[j * cols..(j + 1) * cols];
            let target = if i == j { 1.0 } else { 0.0 };
            let d = dot_f64(qi, qj) - target;
            err_sq += d * d;
        }
    }
    let frob = err_sq.sqrt();
    if !frob.is_finite() || frob > ORTHONORMAL_FROB_TOL {
        return Err(SurgeonError::InvalidSubspaceBasis {
            name: name.to_owned(),
            detail: format!(
                "protected input basis is not orthonormal: ||Q^T Q - I||_F = {frob:.3e} > {ORTHONORMAL_FROB_TOL:.1e}"
            ),
        });
    }
    Ok(())
}

/// Apply two-pass DGKS Gram-Schmidt `row <- row - (row * Q) Q^T` in place.
pub(crate) fn project_row_orthogonal_in_place(
    row: &mut [f64],
    cols: usize,
    q_rank: usize,
    q_rows: &[f64],
) {
    debug_assert_eq!(row.len(), cols);
    if q_rank == 0 || cols == 0 {
        return;
    }
    for _pass in 0..2 {
        for k in 0..q_rank {
            let qk = &q_rows[k * cols..(k + 1) * cols];
            let alpha = dot_f64(row, qk);
            for (r_c, &q_c) in row.iter_mut().zip(qk.iter()) {
                *r_c -= alpha * q_c;
            }
        }
    }
}

/// Validate a [`DenseDeltaSource2D`] payload against `(rows, cols)`.
pub(crate) fn validate_dense_source(
    name: &str,
    rows: usize,
    cols: usize,
    source: &DenseDeltaSource2D,
) -> Result<(), SurgeonError> {
    let overflow = || SurgeonError::SafetensorsFormat {
        path: "<projected-dense>".into(),
        message: format!("tensor {name:?}: dimension overflow"),
    };
    match source {
        DenseDeltaSource2D::MaterializedRowMajor(buf) => {
            let expected = rows.checked_mul(cols).ok_or_else(overflow)?;
            if buf.len() != expected {
                return Err(SurgeonError::BufferLengthMismatch {
                    name: name.to_owned(),
                    expected,
                    actual: buf.len(),
                });
            }
            for (idx, &v) in buf.iter().enumerate() {
                if !v.is_finite() {
                    let r = idx.checked_div(cols).unwrap_or(idx);
                    let c = idx.checked_rem(cols).unwrap_or(0);
                    return Err(SurgeonError::NonFiniteResult {
                        name: name.to_owned(),
                        row: r,
                        col: c,
                    });
                }
            }
        }
        DenseDeltaSource2D::LowRankFactors {
            rank,
            left_rows_by_rank,
            right_rank_by_cols,
        } => {
            let r = rank.get();
            let exp_left = rows.checked_mul(r).ok_or_else(overflow)?;
            let exp_right = r.checked_mul(cols).ok_or_else(overflow)?;
            if left_rows_by_rank.len() != exp_left {
                return Err(SurgeonError::BufferLengthMismatch {
                    name: name.to_owned(),
                    expected: exp_left,
                    actual: left_rows_by_rank.len(),
                });
            }
            if right_rank_by_cols.len() != exp_right {
                return Err(SurgeonError::BufferLengthMismatch {
                    name: name.to_owned(),
                    expected: exp_right,
                    actual: right_rank_by_cols.len(),
                });
            }
            if let Some(idx) = left_rows_by_rank.iter().position(|v| !v.is_finite()) {
                return Err(SurgeonError::NonFiniteResult {
                    name: name.to_owned(),
                    row: idx / r,
                    col: idx % r,
                });
            }
            if let Some(idx) = right_rank_by_cols.iter().position(|v| !v.is_finite()) {
                return Err(SurgeonError::NonFiniteResult {
                    name: name.to_owned(),
                    row: idx.checked_div(cols).unwrap_or(idx),
                    col: idx.checked_rem(cols).unwrap_or(0),
                });
            }
        }
    }
    Ok(())
}

/// Pre-project the `[rank, cols]` right factor of a `LowRankFactors` delta against `Q` in `f64`.
pub(crate) fn preproject_low_rank_right_rows(
    cols: usize,
    rank: usize,
    right_rank_by_cols: &[f32],
    q_rows: &[f64],
    q_rank: usize,
) -> Vec<f64> {
    let mut out: Vec<f64> = right_rank_by_cols.iter().map(|&v| f64::from(v)).collect();
    for r in 0..rank {
        project_row_orthogonal_in_place(&mut out[r * cols..(r + 1) * cols], cols, q_rank, q_rows);
    }
    out
}

/// Materialize `Delta = Delta_raw - (Delta_raw Q) Q^T` in `f64` for a `[rows, cols]` row-major matrix.
pub fn project_dense_delta_right_orthogonal_f64(
    name: &str,
    rows: usize,
    cols: usize,
    delta_raw: &[f64],
    q_rows: &[f64],
    q_rank: usize,
) -> Result<Vec<f64>, SurgeonError> {
    validate_orthonormal_basis_rows(name, cols, q_rank, q_rows)?;
    let expected = rows.checked_mul(cols).ok_or_else(|| SurgeonError::InvalidSubspaceBasis {
        name: name.to_owned(),
        detail: "rows * cols overflow".to_owned(),
    })?;
    if delta_raw.len() != expected {
        return Err(SurgeonError::BufferLengthMismatch {
            name: name.to_owned(),
            expected,
            actual: delta_raw.len(),
        });
    }
    if let Some(idx) = delta_raw.iter().position(|v| !v.is_finite()) {
        return Err(SurgeonError::NonFiniteResult {
            name: name.to_owned(),
            row: idx.checked_div(cols).unwrap_or(idx),
            col: idx.checked_rem(cols).unwrap_or(0),
        });
    }
    let mut out = delta_raw.to_vec();
    for r in 0..rows {
        project_row_orthogonal_in_place(&mut out[r * cols..(r + 1) * cols], cols, q_rank, q_rows);
    }
    Ok(out)
}

fn decode_elem_f64(
    tensor_name: &str,
    row: usize,
    col: usize,
    dtype: Dtype,
    bytes: &[u8],
) -> Result<f64, SurgeonError> {
    let v = match dtype {
        Dtype::BF16 => bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f64(),
        Dtype::F16 => f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f64(),
        Dtype::F32 => f64::from(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        other => {
            return Err(SurgeonError::UnsupportedDtype {
                name: tensor_name.to_owned(),
                dtype: other,
            })
        }
    };
    if !v.is_finite() {
        return Err(SurgeonError::NonFiniteResult {
            name: tensor_name.to_owned(),
            row,
            col,
        });
    }
    Ok(v)
}

/// Stream both `input_dir` and `output_dir` shards for `tensor_name` and compute the exact
/// post-quantization Frobenius leakage `||(W_out - W_in) Q||_F` on protected input columns `Q`.
pub fn compute_post_quant_input_subspace_leak_frob(
    input_dir: &Path,
    output_dir: &Path,
    tensor_name: &str,
    q_rows: &[f64],
    q_rank: usize,
) -> Result<f64, SurgeonError> {
    let (in_path, _, in_start, in_info) =
        resolve_checkpoint_tensor_shard(input_dir, &[tensor_name])?;
    let (out_path, _, out_start, out_info) =
        resolve_checkpoint_tensor_shard(output_dir, &[tensor_name])?;

    let [rows, cols] = in_info.shape.as_slice() else {
        return Err(SurgeonError::NotMatrix2D {
            name: tensor_name.to_owned(),
            actual: in_info.shape.clone(),
        });
    };
    let (rows, cols) = (*rows, *cols);
    if out_info.shape.as_slice() != [rows, cols] {
        return Err(SurgeonError::DimensionMismatch {
            name: tensor_name.to_owned(),
            expected: (rows, cols),
            actual: (
                out_info.shape.first().copied().unwrap_or(0),
                out_info.shape.get(1).copied().unwrap_or(0),
            ),
        });
    }
    validate_orthonormal_basis_rows(tensor_name, cols, q_rank, q_rows)?;
    if rows == 0 || cols == 0 {
        return Ok(0.0);
    }

    let in_file = File::open(&in_path).map_err(|source| SurgeonError::Io {
        path: in_path.clone(),
        source,
    })?;
    let out_file = File::open(&out_path).map_err(|source| SurgeonError::Io {
        path: out_path.clone(),
        source,
    })?;
    let mut in_reader = Reader::new(&in_file, &in_path)?;
    let mut out_reader = Reader::new(&out_file, &out_path)?;

    let in_size = in_info.dtype.bitsize() / 8;
    let out_size = out_info.dtype.bitsize() / 8;
    let in_base = in_start + in_info.data_offsets.0 as u64;
    let out_base = out_start + out_info.data_offsets.0 as u64;
    let mut in_buf = vec![0u8; cols * in_size];
    let mut out_buf = vec![0u8; cols * out_size];
    let mut row_diff = vec![0.0_f64; cols];
    let mut total_sq = 0.0_f64;

    for r in 0..rows {
        in_reader.read_exact(in_base + (r * cols * in_size) as u64, &mut in_buf)?;
        out_reader.read_exact(out_base + (r * cols * out_size) as u64, &mut out_buf)?;
        for c in 0..cols {
            let w0 = decode_elem_f64(
                tensor_name,
                r,
                c,
                in_info.dtype,
                &in_buf[c * in_size..(c + 1) * in_size],
            )?;
            let w1 = decode_elem_f64(
                tensor_name,
                r,
                c,
                out_info.dtype,
                &out_buf[c * out_size..(c + 1) * out_size],
            )?;
            row_diff[c] = w1 - w0;
        }
        for k in 0..q_rank {
            let qk = &q_rows[k * cols..(k + 1) * cols];
            let leak = dot_f64(&row_diff, qk);
            total_sq += leak * leak;
        }
    }
    let frob = total_sq.sqrt();
    if !frob.is_finite() {
        return Err(SurgeonError::NonFiniteResult {
            name: tensor_name.to_owned(),
            row: 0,
            col: 0,
        });
    }
    Ok(frob)
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    #[test]
    fn post_quant_leak_audit_rejects_nan_and_inf_shard_cells_instead_of_failing_open() {
        let in_dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let finite_bytes: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let nan_bytes: Vec<u8> = [1.0_f32, f32::NAN, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        std::fs::write(
            in_dir.path().join("model.safetensors"),
            safetensors::serialize(
                [("w", TensorView::new(Dtype::F32, vec![2, 2], &finite_bytes).unwrap())],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            out_dir.path().join("model.safetensors"),
            safetensors::serialize(
                [("w", TensorView::new(Dtype::F32, vec![2, 2], &nan_bytes).unwrap())],
                None,
            )
            .unwrap(),
        )
        .unwrap();

        assert!(matches!(
            compute_post_quant_input_subspace_leak_frob(
                in_dir.path(),
                out_dir.path(),
                "w",
                &[1.0, 0.0],
                1,
            ),
            Err(SurgeonError::NonFiniteResult { row: 0, col: 1, .. })
        ));
        assert!(matches!(
            compute_post_quant_input_subspace_leak_frob(in_dir.path(), out_dir.path(), "w", &[], 0),
            Err(SurgeonError::NonFiniteResult { row: 0, col: 1, .. })
        ));
    }
}
