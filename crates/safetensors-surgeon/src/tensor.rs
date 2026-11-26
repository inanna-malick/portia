//! Validated 1D, 2D, and 3D edits with bounded conversion buffers and verbatim prefix copies.

use crate::mmap::Reader;
use crate::{ColFill, RawSliceFill, RowFill, SurgeonError, TensorEdit};
use half::{bf16, f16};
use safetensors::{tensor::TensorInfo, Dtype};
use std::io::Write;
use std::num::NonZeroUsize;
use std::path::Path;

pub(crate) const BUFFER_BYTES: usize = 64 * 1024;
static ZEROES: [u8; BUFFER_BYTES] = [0; BUFFER_BYTES];

/// Map a row-major flat element index into `(row, col)` coordinates for `shape`.
///
/// For 2D (or higher-rank) tensors `[.., cols]` with `cols > 0`, returns `(flat_idx / cols, flat_idx % cols)`;
/// for 1D / 0-column shapes, returns `(flat_idx, 0)`.
#[inline]
#[must_use]
pub(crate) const fn flat_index_to_row_col(shape: &[usize], flat_idx: usize) -> (usize, usize) {
    match shape {
        [.., cols] if shape.len() >= 2 && *cols > 0 => (flat_idx / *cols, flat_idx % *cols),
        _ => (flat_idx, 0),
    }
}

fn invalid(path: &Path, name: &str, message: &str) -> SurgeonError {
    SurgeonError::SafetensorsFormat {
        path: path.to_owned(),
        message: format!("tensor {name:?}: {message}"),
    }
}

fn nonfinite(name: &str, row: usize, col: usize) -> SurgeonError {
    SurgeonError::NonFiniteResult {
        name: name.to_owned(),
        row,
        col,
    }
}

fn encode(dtype: Dtype, value: f32) -> ([u8; 4], f32) {
    let bits = match dtype {
        Dtype::BF16 => u32::from(bf16::from_f32(value).to_bits()),
        Dtype::F16 => u32::from(f16::from_f32(value).to_bits()),
        Dtype::F32 => value.to_bits(),
        _ => unreachable!("only validated float dtypes are encoded"),
    };
    let bytes = bits.to_le_bytes();
    (bytes, decode(dtype, &bytes))
}

fn encoded_finite(
    name: &str,
    dtype: Dtype,
    value: f32,
    row: usize,
    col: usize,
) -> Result<[u8; 4], SurgeonError> {
    let (bytes, converted) = encode(dtype, value);
    if !value.is_finite() || !converted.is_finite() {
        return Err(nonfinite(name, row, col));
    }
    Ok(bytes)
}

fn buffer_length(name: &str, expected: usize, actual: usize) -> Result<(), SurgeonError> {
    if expected != actual {
        return Err(SurgeonError::BufferLengthMismatch {
            name: name.to_owned(),
            expected,
            actual,
        });
    }
    Ok(())
}

fn validate_append(
    name: &str,
    info: &TensorInfo,
    path: &Path,
    axis: usize,
    added: NonZeroUsize,
    values: Option<&[f32]>,
) -> Result<(usize, usize), SurgeonError> {
    let added = added.get();
    let mut shape = [info.shape[0], info.shape[1]];
    let overflow = || invalid(path, name, "dimension or byte-length arithmetic overflow");
    shape[axis] = shape[axis].checked_add(added).ok_or_else(overflow)?;
    if let Some(values) = values {
        let expected = added.checked_mul(shape[1 - axis]).ok_or_else(overflow)?;
        buffer_length(name, expected, values.len())?;
        let (stride, row_offset, col_offset) = if axis == 0 {
            (shape[1], info.shape[0], 0)
        } else {
            (added, 0, info.shape[1])
        };
        for (index, &value) in values.iter().enumerate() {
            let (rel_row, rel_col) = flat_index_to_row_col(&[0, stride], index);
            let row = row_offset + rel_row;
            let col = col_offset + rel_col;
            encoded_finite(name, info.dtype, value, row, col)?;
        }
    }
    Ok((shape[0], shape[1]))
}

#[inline]
const fn is_float_dtype(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32)
}

#[inline]
const fn is_f8_e4m3_nan(byte: u8) -> bool {
    (byte & 0x7f) == 0x7f
}

fn require_float_dtype(name: &str, dtype: Dtype) -> Result<(), SurgeonError> {
    if !is_float_dtype(dtype) {
        return Err(SurgeonError::UnsupportedDtype {
            name: name.into(),
            dtype,
        });
    }
    Ok(())
}

/// Return the output shape and its byte length as offsets `(0, length)`.
pub(crate) fn validate(
    name: &str,
    info: &TensorInfo,
    edit: &TensorEdit,
    path: &Path,
) -> Result<TensorInfo, SurgeonError> {
    let overflow = || invalid(path, name, "dimension or byte-length arithmetic overflow");
    match edit {
        TensorEdit::AddDense2D { .. }
        | TensorEdit::AddProjectedDense2D { .. }
        | TensorEdit::ReplaceRows2D { .. }
        | TensorEdit::ReplaceCols2D { .. }
        | TensorEdit::AppendRows2D { .. }
        | TensorEdit::AppendCols2D { .. } => {
            let [rows, cols] = info.shape.as_slice() else {
                return Err(SurgeonError::NotMatrix2D {
                    name: name.to_owned(),
                    actual: info.shape.clone(),
                });
            };
            let (rows, cols) = (*rows, *cols);
            require_float_dtype(name, info.dtype)?;
            let (new_rows, new_cols) = match edit {
                TensorEdit::AddDense2D {
                    rows: expected_rows,
                    cols: expected_cols,
                    delta_row_major,
                } => {
                    if (rows, cols) != (*expected_rows, *expected_cols) {
                        return Err(SurgeonError::DimensionMismatch {
                            name: name.to_owned(),
                            expected: (*expected_rows, *expected_cols),
                            actual: (rows, cols),
                        });
                    }
                    buffer_length(
                        name,
                        rows.checked_mul(cols).ok_or_else(overflow)?,
                        delta_row_major.len(),
                    )?;
                    for (index, value) in delta_row_major.iter().enumerate() {
                        if !value.is_finite() {
                            let (row, col) = flat_index_to_row_col(&[rows, cols], index);
                            return Err(nonfinite(name, row, col));
                        }
                    }
                    (rows, cols)
                }
                TensorEdit::AddProjectedDense2D {
                    rows: expected_rows,
                    cols: expected_cols,
                    source,
                    protected_input_basis_rows,
                    q_rank,
                } => {
                    if (rows, cols) != (*expected_rows, *expected_cols) {
                        return Err(SurgeonError::DimensionMismatch {
                            name: name.to_owned(),
                            expected: (*expected_rows, *expected_cols),
                            actual: (rows, cols),
                        });
                    }
                    crate::projection::validate_dense_source(name, rows, cols, source)?;
                    crate::projection::validate_orthonormal_basis_rows(
                        name,
                        cols,
                        *q_rank,
                        protected_input_basis_rows,
                    )?;
                    (rows, cols)
                }
                TensorEdit::ReplaceRows2D { rows_by_index } => {
                    for (&row_index, row_values) in rows_by_index {
                        if row_index >= rows {
                            return Err(SurgeonError::RowIndexOutOfBounds {
                                name: name.to_owned(),
                                row_index,
                                num_rows: rows,
                            });
                        }
                        buffer_length(name, cols, row_values.len())?;
                        for (col, &value) in row_values.iter().enumerate() {
                            encoded_finite(name, info.dtype, value, row_index, col)?;
                        }
                    }
                    (rows, cols)
                }
                TensorEdit::ReplaceCols2D { cols_by_index } => {
                    for (&col_index, col_values) in cols_by_index {
                        if col_index >= cols {
                            return Err(SurgeonError::ColIndexOutOfBounds {
                                name: name.to_owned(),
                                col_index,
                                num_cols: cols,
                            });
                        }
                        buffer_length(name, rows, col_values.len())?;
                        for (row, &value) in col_values.iter().enumerate() {
                            encoded_finite(name, info.dtype, value, row, col_index)?;
                        }
                    }
                    (rows, cols)
                }
                TensorEdit::AppendRows2D { fill } => {
                    let (added, values) = match fill {
                        RowFill::Zeros { added_rows } => (*added_rows, None),
                        RowFill::Values { added_rows, data } => {
                            (*added_rows, Some(data.as_slice()))
                        }
                    };
                    validate_append(name, info, path, 0, added, values)?
                }
                TensorEdit::AppendCols2D { fill } => {
                    let (added, values) = match fill {
                        ColFill::Zeros { added_cols } => (*added_cols, None),
                        ColFill::Values { added_cols, data } => {
                            (*added_cols, Some(data.as_slice()))
                        }
                    };
                    validate_append(name, info, path, 1, added, values)?
                }
                TensorEdit::ReplaceMatrix2D { .. }
                | TensorEdit::ReplaceVec1D { .. }
                | TensorEdit::ReplaceExperts3D { .. }
                | TensorEdit::AppendVec1D { .. }
                | TensorEdit::AppendExperts3D { .. } => {
                    unreachable!("outer match restricts to float 2D variants")
                }
            };
            let length = new_rows
                .checked_mul(new_cols)
                .and_then(|n| n.checked_mul(info.dtype.bitsize()))
                .map(|bits| bits / 8)
                .ok_or_else(overflow)?;
            Ok(TensorInfo {
                dtype: info.dtype,
                shape: vec![new_rows, new_cols],
                data_offsets: (0, length),
            })
        }
        TensorEdit::ReplaceMatrix2D {
            rows: expected_rows,
            cols: expected_cols,
            data_bytes,
        } => {
            let [rows, cols] = info.shape.as_slice() else {
                return Err(SurgeonError::NotMatrix2D {
                    name: name.to_owned(),
                    actual: info.shape.clone(),
                });
            };
            let (rows, cols) = (*rows, *cols);
            if (rows, cols) != (*expected_rows, *expected_cols) {
                return Err(SurgeonError::DimensionMismatch {
                    name: name.to_owned(),
                    expected: (*expected_rows, *expected_cols),
                    actual: (rows, cols),
                });
            }
            if !matches!(
                info.dtype,
                Dtype::BF16 | Dtype::F16 | Dtype::F32 | Dtype::F8_E4M3 | Dtype::U8
            ) {
                return Err(SurgeonError::UnsupportedDtype {
                    name: name.into(),
                    dtype: info.dtype,
                });
            }
            let elem_size = info.dtype.bitsize() / 8;
            let total_elems = rows.checked_mul(cols).ok_or_else(overflow)?;
            let expected_bytes = total_elems.checked_mul(elem_size).ok_or_else(overflow)?;
            if data_bytes.len() != expected_bytes {
                return Err(SurgeonError::BufferLengthMismatch {
                    name: name.to_owned(),
                    expected: expected_bytes,
                    actual: data_bytes.len(),
                });
            }
            match info.dtype {
                Dtype::BF16 | Dtype::F16 | Dtype::F32 => {
                    for (elem_idx, chunk) in data_bytes.chunks_exact(elem_size).enumerate() {
                        if !decode(info.dtype, chunk).is_finite() {
                            let (r, c) = flat_index_to_row_col(&[rows, cols], elem_idx);
                            return Err(nonfinite(name, r, c));
                        }
                    }
                }
                Dtype::F8_E4M3 => {
                    for (elem_idx, &b) in data_bytes.iter().enumerate() {
                        if is_f8_e4m3_nan(b) {
                            let (r, c) = flat_index_to_row_col(&[rows, cols], elem_idx);
                            return Err(nonfinite(name, r, c));
                        }
                    }
                }
                Dtype::U8 => {}
                _ => unreachable!("validated 2D raw dtype"),
            }
            Ok(TensorInfo {
                dtype: info.dtype,
                shape: vec![rows, cols],
                data_offsets: (0, expected_bytes),
            })
        }
        TensorEdit::ReplaceVec1D { values_by_index } => {
            let [len] = info.shape.as_slice() else {
                return Err(SurgeonError::UnexpectedRank {
                    name: name.to_owned(),
                    expected_rank: 1,
                    actual: info.shape.clone(),
                });
            };
            let len = *len;
            require_float_dtype(name, info.dtype)?;
            for (&idx, &val) in values_by_index {
                if idx >= len {
                    return Err(SurgeonError::RowIndexOutOfBounds {
                        name: name.to_owned(),
                        row_index: idx,
                        num_rows: len,
                    });
                }
                encoded_finite(name, info.dtype, val, idx, 0)?;
            }
            let length = len
                .checked_mul(info.dtype.bitsize())
                .map(|bits| bits / 8)
                .ok_or_else(overflow)?;
            Ok(TensorInfo {
                dtype: info.dtype,
                shape: vec![len],
                data_offsets: (0, length),
            })
        }
        TensorEdit::ReplaceExperts3D { slices_by_index } => {
            let [experts, d1, d2] = info.shape.as_slice() else {
                return Err(SurgeonError::UnexpectedRank {
                    name: name.to_owned(),
                    expected_rank: 3,
                    actual: info.shape.clone(),
                });
            };
            let (experts, d1, d2) = (*experts, *d1, *d2);
            if !matches!(
                info.dtype,
                Dtype::BF16 | Dtype::F16 | Dtype::F32 | Dtype::F8_E4M3 | Dtype::U8
            ) {
                return Err(SurgeonError::UnsupportedDtype {
                    name: name.into(),
                    dtype: info.dtype,
                });
            }
            let elem_size = info.dtype.bitsize() / 8;
            let slice_elems = d1.checked_mul(d2).ok_or_else(overflow)?;
            let slice_bytes = slice_elems.checked_mul(elem_size).ok_or_else(overflow)?;
            let total_bytes = experts.checked_mul(slice_bytes).ok_or_else(overflow)?;
            for (&expert_idx, bytes) in slices_by_index {
                if expert_idx >= experts {
                    return Err(SurgeonError::RowIndexOutOfBounds {
                        name: name.to_owned(),
                        row_index: expert_idx,
                        num_rows: experts,
                    });
                }
                if bytes.len() != slice_bytes {
                    return Err(SurgeonError::BufferLengthMismatch {
                        name: name.to_owned(),
                        expected: slice_bytes,
                        actual: bytes.len(),
                    });
                }
                let row_offset = expert_idx.checked_mul(d1).ok_or_else(overflow)?;
                match info.dtype {
                    Dtype::BF16 | Dtype::F16 | Dtype::F32 => {
                        for (elem_idx, chunk) in bytes.chunks_exact(elem_size).enumerate() {
                            if !decode(info.dtype, chunk).is_finite() {
                                let (rel_r, c) = flat_index_to_row_col(&[1, d1, d2], elem_idx);
                                return Err(nonfinite(name, row_offset + rel_r, c));
                            }
                        }
                    }
                    Dtype::F8_E4M3 => {
                        for (elem_idx, &b) in bytes.iter().enumerate() {
                            if is_f8_e4m3_nan(b) {
                                let (rel_r, c) = flat_index_to_row_col(&[1, d1, d2], elem_idx);
                                return Err(nonfinite(name, row_offset + rel_r, c));
                            }
                        }
                    }
                    Dtype::U8 => {}
                    _ => unreachable!("validated 3D dtype"),
                }
            }
            Ok(TensorInfo {
                dtype: info.dtype,
                shape: vec![experts, d1, d2],
                data_offsets: (0, total_bytes),
            })
        }
        TensorEdit::AppendVec1D { fill } => {
            let [len] = info.shape.as_slice() else {
                return Err(SurgeonError::UnexpectedRank {
                    name: name.to_owned(),
                    expected_rank: 1,
                    actual: info.shape.clone(),
                });
            };
            let len = *len;
            require_float_dtype(name, info.dtype)?;
            let added = fill.added_rows().get();
            let new_len = len.checked_add(added).ok_or_else(overflow)?;
            if let RowFill::Values { data, .. } = fill {
                buffer_length(name, added, data.len())?;
                for (idx, &value) in data.iter().enumerate() {
                    encoded_finite(name, info.dtype, value, len + idx, 0)?;
                }
            }
            let length = new_len
                .checked_mul(info.dtype.bitsize())
                .map(|bits| bits / 8)
                .ok_or_else(overflow)?;
            Ok(TensorInfo {
                dtype: info.dtype,
                shape: vec![new_len],
                data_offsets: (0, length),
            })
        }
        TensorEdit::AppendExperts3D { fill } => {
            let [experts, d1, d2] = info.shape.as_slice() else {
                return Err(SurgeonError::UnexpectedRank {
                    name: name.to_owned(),
                    expected_rank: 3,
                    actual: info.shape.clone(),
                });
            };
            let (experts, d1, d2) = (*experts, *d1, *d2);
            if !matches!(
                info.dtype,
                Dtype::BF16 | Dtype::F16 | Dtype::F32 | Dtype::F8_E4M3 | Dtype::U8
            ) {
                return Err(SurgeonError::UnsupportedDtype {
                    name: name.into(),
                    dtype: info.dtype,
                });
            }
            let elem_size = info.dtype.bitsize() / 8;
            let added = fill.added_experts().get();
            let new_experts = experts.checked_add(added).ok_or_else(overflow)?;
            let slice_elems = d1.checked_mul(d2).ok_or_else(overflow)?;
            let added_elems = added.checked_mul(slice_elems).ok_or_else(overflow)?;
            let added_bytes = added_elems.checked_mul(elem_size).ok_or_else(overflow)?;
            let length = new_experts
                .checked_mul(slice_elems)
                .and_then(|n| n.checked_mul(info.dtype.bitsize()))
                .map(|bits| bits / 8)
                .ok_or_else(overflow)?;
            let base_row_offset = experts.checked_mul(d1).ok_or_else(overflow)?;
            match fill {
                RawSliceFill::Zeros { .. } => {}
                RawSliceFill::RepeatedByte { byte, .. } => {
                    if added_elems > 0 {
                        let sample = [*byte; 4];
                        let bad = match info.dtype {
                            Dtype::BF16 | Dtype::F16 | Dtype::F32 => {
                                !decode(info.dtype, &sample[..elem_size]).is_finite()
                            }
                            Dtype::F8_E4M3 => is_f8_e4m3_nan(*byte),
                            Dtype::U8 => false,
                            _ => unreachable!("validated 3D dtype"),
                        };
                        if bad {
                            return Err(nonfinite(name, base_row_offset, 0));
                        }
                    }
                }
                RawSliceFill::Bytes { data_bytes, .. } => {
                    if data_bytes.len() != added_bytes {
                        return Err(SurgeonError::BufferLengthMismatch {
                            name: name.to_owned(),
                            expected: added_bytes,
                            actual: data_bytes.len(),
                        });
                    }
                    match info.dtype {
                        Dtype::BF16 | Dtype::F16 | Dtype::F32 => {
                            for (elem_idx, chunk) in data_bytes.chunks_exact(elem_size).enumerate()
                            {
                                if !decode(info.dtype, chunk).is_finite() {
                                    let (rel_row, col) =
                                        flat_index_to_row_col(&[added, d1, d2], elem_idx);
                                    return Err(nonfinite(name, base_row_offset + rel_row, col));
                                }
                            }
                        }
                        Dtype::F8_E4M3 => {
                            for (elem_idx, &b) in data_bytes.iter().enumerate() {
                                if is_f8_e4m3_nan(b) {
                                    let (rel_row, col) =
                                        flat_index_to_row_col(&[added, d1, d2], elem_idx);
                                    return Err(nonfinite(name, base_row_offset + rel_row, col));
                                }
                            }
                        }
                        Dtype::U8 => {}
                        _ => unreachable!("validated 3D dtype"),
                    }
                }
            }
            Ok(TensorInfo {
                dtype: info.dtype,
                shape: vec![new_experts, d1, d2],
                data_offsets: (0, length),
            })
        }
    }
}

fn output(writer: &mut dyn Write, bytes: &[u8], path: &Path) -> Result<(), SurgeonError> {
    writer.write_all(bytes).map_err(|source| SurgeonError::Io {
        path: path.to_owned(),
        source,
    })
}

fn zeros(mut length: usize, writer: &mut dyn Write, path: &Path) -> Result<(), SurgeonError> {
    while length != 0 {
        let count = length.min(ZEROES.len());
        output(writer, &ZEROES[..count], path)?;
        length -= count;
    }
    Ok(())
}

fn repeated_byte(
    byte: u8,
    mut length: usize,
    buffer: &mut [u8],
    writer: &mut dyn Write,
    path: &Path,
) -> Result<(), SurgeonError> {
    if byte == 0 {
        return zeros(length, writer, path);
    }
    let fill_cap = length.min(buffer.len());
    buffer[..fill_cap].fill(byte);
    while length != 0 {
        let count = length.min(fill_cap);
        output(writer, &buffer[..count], path)?;
        length -= count;
    }
    Ok(())
}

fn values(
    dtype: Dtype,
    data: &[f32],
    buffer: &mut [u8],
    writer: &mut dyn Write,
    path: &Path,
) -> Result<(), SurgeonError> {
    let size = if dtype == Dtype::F32 { 4 } else { 2 };
    for chunk in data.chunks(buffer.len() / size) {
        for (bytes, &value) in buffer.chunks_exact_mut(size).zip(chunk) {
            bytes.copy_from_slice(&encode(dtype, value).0[..size]);
        }
        output(writer, &buffer[..chunk.len() * size], path)?;
    }
    Ok(())
}

fn decode(dtype: Dtype, bytes: &[u8]) -> f32 {
    match dtype {
        Dtype::BF16 => bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32(),
        Dtype::F16 => f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32(),
        Dtype::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        _ => unreachable!("only validated float dtypes are decoded"),
    }
}

/// Stream an edit after `validate`; no buffer grows with a tensor or row size.
pub(crate) fn write(
    name: &str,
    info: &TensorInfo,
    reader: &mut Reader<'_>,
    data_start: u64,
    edit: &TensorEdit,
    buffer: &mut [u8],
    writer: &mut dyn Write,
) -> Result<(), SurgeonError> {
    let path = reader.path();
    let size = info.dtype.bitsize() / 8;
    let start = data_start
        .checked_add(info.data_offsets.0 as u64)
        .ok_or_else(|| invalid(path, name, "input data offset overflow"))?;
    match edit {
                TensorEdit::AddDense2D {
                    delta_row_major, ..
                } => {
                    let (rows, cols) = (info.shape[0], info.shape[1]);
                    if rows == 0 || cols == 0 {
                        return Ok(());
                    }
                    for row in 0..rows {
                        let mut col = 0;
                        while col < cols {
                            let count = (cols - col).min(buffer.len() / size);
                            let index = row * cols + col;
                            reader
                                .read_exact(start + (index * size) as u64, &mut buffer[..count * size])?;
                            for (index_in_chunk, bytes) in
                                buffer[..count * size].chunks_exact_mut(size).enumerate()
                            {
                                let value =
                                    decode(info.dtype, bytes) + delta_row_major[index + index_in_chunk];
                                let encoded =
                                    encoded_finite(name, info.dtype, value, row, col + index_in_chunk)?;
                                bytes.copy_from_slice(&encoded[..size]);
                            }
                            output(writer, &buffer[..count * size], path)?;
                            col += count;
                        }
                    }
                }
                TensorEdit::AddProjectedDense2D {
                    source,
                    protected_input_basis_rows,
                    q_rank,
                    ..
                } => {
                    let (rows, cols) = (info.shape[0], info.shape[1]);
                    if rows == 0 || cols == 0 {
                        return Ok(());
                    }
                    let preprojected_right = match source {
                        crate::DenseDeltaSource2D::MaterializedRowMajor(_) => None,
                        crate::DenseDeltaSource2D::LowRankFactors {
                            rank,
                            right_rank_by_cols,
                            ..
                        } => Some(crate::projection::preproject_low_rank_right_rows(
                            cols,
                            rank.get(),
                            right_rank_by_cols,
                            protected_input_basis_rows,
                            *q_rank,
                        )),
                    };
                    let mut delta_row = vec![0.0_f64; cols];
                    for row in 0..rows {
                        match (source, &preprojected_right) {
                            (crate::DenseDeltaSource2D::MaterializedRowMajor(raw), _) => {
                                for (c, &v) in raw[row * cols..(row + 1) * cols].iter().enumerate() {
                                    delta_row[c] = f64::from(v);
                                }
                                crate::projection::project_row_orthogonal_in_place(
                                    &mut delta_row,
                                    cols,
                                    *q_rank,
                                    protected_input_basis_rows,
                                );
                            }
                            (
                                crate::DenseDeltaSource2D::LowRankFactors {
                                    rank,
                                    left_rows_by_rank,
                                    ..
                                },
                                Some(r_perp),
                            ) => {
                                delta_row.fill(0.0);
                                let r_dim = rank.get();
                                for r_idx in 0..r_dim {
                                    let l_val = f64::from(left_rows_by_rank[row * r_dim + r_idx]);
                                    if l_val == 0.0 {
                                        continue;
                                    }
                                    let right_slice = &r_perp[r_idx * cols..(r_idx + 1) * cols];
                                    for (d_c, &r_c) in delta_row.iter_mut().zip(right_slice) {
                                        *d_c += l_val * r_c;
                                    }
                                }
                            }
                            _ => unreachable!("preprojected_right matches LowRankFactors"),
                        }
                        let mut col = 0;
                        while col < cols {
                            let count = (cols - col).min(buffer.len() / size);
                            let index = row * cols + col;
                            reader
                                .read_exact(start + (index * size) as u64, &mut buffer[..count * size])?;
                            for (index_in_chunk, bytes) in
                                buffer[..count * size].chunks_exact_mut(size).enumerate()
                            {
                                let value = (f64::from(decode(info.dtype, bytes))
                                    + delta_row[col + index_in_chunk])
                                    as f32;
                                let encoded =
                                    encoded_finite(name, info.dtype, value, row, col + index_in_chunk)?;
                                bytes.copy_from_slice(&encoded[..size]);
                            }
                            output(writer, &buffer[..count * size], path)?;
                            col += count;
                        }
                    }
                }
                TensorEdit::ReplaceRows2D { rows_by_index } => {
                    let (rows, cols) = (info.shape[0], info.shape[1]);
                    if rows == 0 || cols == 0 {
                        return Ok(());
                    }
                    let row_bytes = cols * size;
                    let mut cursor_row = 0usize;
                    for (&row_index, row_values) in rows_by_index {
                        if row_index > cursor_row {
                            reader.copy_range(
                                start + (cursor_row * row_bytes) as u64,
                                (row_index - cursor_row) * row_bytes,
                                writer,
                            )?;
                        }
                        values(info.dtype, row_values, buffer, writer, path)?;
                        cursor_row = row_index + 1;
                    }
                    if cursor_row < rows {
                        reader.copy_range(
                            start + (cursor_row * row_bytes) as u64,
                            (rows - cursor_row) * row_bytes,
                            writer,
                        )?;
                    }
                }
                TensorEdit::ReplaceCols2D { cols_by_index } => {
                    let (rows, cols) = (info.shape[0], info.shape[1]);
                    if rows == 0 || cols == 0 {
                        return Ok(());
                    }
                    if cols_by_index.is_empty() {
                        reader.copy_range(
                            start,
                            info.data_offsets.1 - info.data_offsets.0,
                            writer,
                        )?;
                        return Ok(());
                    }
                    let row_bytes = cols * size;
                    for row in 0..rows {
                        let row_start = start + (row * row_bytes) as u64;
                        let mut cursor_col = 0usize;
                        for (&col_index, col_values) in cols_by_index {
                            if col_index > cursor_col {
                                reader.copy_range(
                                    row_start + (cursor_col * size) as u64,
                                    (col_index - cursor_col) * size,
                                    writer,
                                )?;
                            }
                            values(info.dtype, &[col_values[row]], buffer, writer, path)?;
                            cursor_col = col_index + 1;
                        }
                        if cursor_col < cols {
                            reader.copy_range(
                                row_start + (cursor_col * size) as u64,
                                (cols - cursor_col) * size,
                                writer,
                            )?;
                        }
                    }
                }
        TensorEdit::ReplaceMatrix2D { data_bytes, .. } => {
            output(writer, data_bytes, path)?;
        }
        TensorEdit::ReplaceVec1D { values_by_index } => {
            let len = info.shape[0];
            if len == 0 {
                return Ok(());
            }
            let mut cursor_idx = 0usize;
            for (&idx, &val) in values_by_index {
                if idx > cursor_idx {
                    reader.copy_range(
                        start + (cursor_idx * size) as u64,
                        (idx - cursor_idx) * size,
                        writer,
                    )?;
                }
                values(info.dtype, &[val], buffer, writer, path)?;
                cursor_idx = idx + 1;
            }
            if cursor_idx < len {
                reader.copy_range(
                    start + (cursor_idx * size) as u64,
                    (len - cursor_idx) * size,
                    writer,
                )?;
            }
        }
        TensorEdit::ReplaceExperts3D { slices_by_index } => {
            let (experts, d1, d2) = (info.shape[0], info.shape[1], info.shape[2]);
            let slice_bytes = d1 * d2 * size;
            if experts == 0 || slice_bytes == 0 {
                return Ok(());
            }
            let mut cursor_e = 0usize;
            for (&expert_idx, bytes) in slices_by_index {
                if expert_idx > cursor_e {
                    reader.copy_range(
                        start + (cursor_e * slice_bytes) as u64,
                        (expert_idx - cursor_e) * slice_bytes,
                        writer,
                    )?;
                }
                output(writer, bytes, path)?;
                cursor_e = expert_idx + 1;
            }
            if cursor_e < experts {
                reader.copy_range(
                    start + (cursor_e * slice_bytes) as u64,
                    (experts - cursor_e) * slice_bytes,
                    writer,
                )?;
            }
        }
        TensorEdit::AppendRows2D { fill } => {
            let cols = info.shape[1];
            reader.copy_range(start, info.data_offsets.1 - info.data_offsets.0, writer)?;
            match fill {
                RowFill::Zeros { added_rows } => {
                    zeros(added_rows.get() * cols * size, writer, path)?
                }
                RowFill::Values { data, .. } => values(info.dtype, data, buffer, writer, path)?,
            }
        }
        TensorEdit::AppendCols2D { fill } => {
            let (rows, cols) = (info.shape[0], info.shape[1]);
            for row in 0..rows {
                reader.copy_range(start + (row * cols * size) as u64, cols * size, writer)?;
                match fill {
                    ColFill::Zeros { added_cols } => zeros(added_cols.get() * size, writer, path)?,
                    ColFill::Values { added_cols, data } => {
                        let added = added_cols.get();
                        let appended = &data[row * added..(row + 1) * added];
                        values(info.dtype, appended, buffer, writer, path)?;
                    }
                }
            }
        }
        TensorEdit::AppendVec1D { fill } => {
            reader.copy_range(start, info.data_offsets.1 - info.data_offsets.0, writer)?;
            match fill {
                RowFill::Zeros { added_rows } => zeros(added_rows.get() * size, writer, path)?,
                RowFill::Values { data, .. } => values(info.dtype, data, buffer, writer, path)?,
            }
        }
        TensorEdit::AppendExperts3D { fill } => {
            let (d1, d2) = (info.shape[1], info.shape[2]);
            reader.copy_range(start, info.data_offsets.1 - info.data_offsets.0, writer)?;
            let appended_bytes = fill.added_experts().get() * d1 * d2 * size;
            match fill {
                RawSliceFill::Zeros { .. } => zeros(appended_bytes, writer, path)?,
                RawSliceFill::RepeatedByte { byte, .. } => {
                    repeated_byte(*byte, appended_bytes, buffer, writer, path)?
                }
                RawSliceFill::Bytes { data_bytes, .. } => output(writer, data_bytes, path)?,
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoded(dtype: Dtype, values: &[f32]) -> Vec<u8> {
        let size = dtype.bitsize() / 8;
        values
            .iter()
            .flat_map(|&v| encode(dtype, v).0[..size].to_vec())
            .collect()
    }

    fn info(dtype: Dtype, rows: usize, cols: usize) -> TensorInfo {
        TensorInfo {
            dtype,
            shape: vec![rows, cols],
            data_offsets: (0, rows * cols * dtype.bitsize() / 8),
        }
    }

    fn run(
        info: &TensorInfo,
        input: &[u8],
        edit: &TensorEdit,
    ) -> Result<(TensorInfo, Vec<u8>), SurgeonError> {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(input).unwrap();
        let updated = validate("w", info, edit, file.path())?;
        let mut output = Vec::new();
        let mut reader = Reader::new(file.as_file(), file.path())?;
        let mut buffer = vec![0; BUFFER_BYTES];
        write("w", info, &mut reader, 0, edit, &mut buffer, &mut output)?;
        Ok((updated, output))
    }

    #[test]
    fn all_float_edits_preserve_raw_prefixes() {
        for dtype in [Dtype::BF16, Dtype::F16, Dtype::F32] {
            let info = info(dtype, 2, 2);
            let input = encoded(dtype, &[1.0, -2.0, 3.5, 4.0]);
            let edit = TensorEdit::AddDense2D {
                rows: 2,
                cols: 2,
                delta_row_major: vec![1.0; 4],
            };
            assert_eq!(
                run(&info, &input, &edit).unwrap().1,
                encoded(dtype, &[2.0, -1.0, 4.5, 5.0])
            );
            let one = NonZeroUsize::new(1).unwrap();
            let input = encoded(dtype, &[f32::NAN, -0.0, f32::INFINITY, -0.0]);
            let edit = TensorEdit::AppendRows2D {
                fill: RowFill::Values {
                    added_rows: one,
                    data: vec![7.0, 8.0],
                },
            };
            let (updated, output) = run(&info, &input, &edit).unwrap();
            assert_eq!(updated.shape, [3, 2]);
            assert_eq!(&output[..input.len()], input);
            assert_eq!(&output[input.len()..], encoded(dtype, &[7.0, 8.0]));
            let edit = TensorEdit::AppendCols2D {
                fill: ColFill::Values {
                    added_cols: one,
                    data: vec![7.0, 8.0],
                },
            };
            let (updated, output) = run(&info, &input, &edit).unwrap();
            assert_eq!(updated.shape, [2, 3]);
            assert_eq!(
                output,
                encoded(dtype, &[f32::NAN, -0.0, 7.0, f32::INFINITY, -0.0, 8.0])
            );
        }
    }

    #[test]
    fn zero_matrix_dimensions_with_positive_growth_are_checked() {
        let three = NonZeroUsize::new(3).unwrap();
        let zero_rows = info(Dtype::F32, 0, 2);
        let edit = TensorEdit::AppendCols2D {
            fill: ColFill::Zeros { added_cols: three },
        };
        let (updated, output) = run(&zero_rows, &[], &edit).unwrap();
        assert_eq!(updated.shape, [0, 5]);
        assert!(output.is_empty());
        let zero_cols = info(Dtype::F32, 2, 0);
        let (updated, output) = run(&zero_cols, &[], &edit).unwrap();
        assert_eq!(updated.shape, [2, 3]);
        assert_eq!(output, vec![0; 24]);
    }

    #[test]
    fn input_and_result_overflow_report_coordinates() {
        let one = NonZeroUsize::new(1).unwrap();
        for dtype in [Dtype::BF16, Dtype::F16, Dtype::F32] {
            let info = info(dtype, 1, 1);
            let max = match dtype {
                Dtype::BF16 => bf16::MAX.to_f32(),
                Dtype::F16 => f16::MAX.to_f32(),
                _ => f32::MAX,
            };
            let edit = TensorEdit::AddDense2D {
                rows: 1,
                cols: 1,
                delta_row_major: vec![max],
            };
            assert!(matches!(
                run(&info, &encoded(dtype, &[max]), &edit),
                Err(SurgeonError::NonFiniteResult { row: 0, col: 0, .. })
            ));
            let edit = TensorEdit::AppendCols2D {
                fill: ColFill::Values {
                    added_cols: one,
                    data: vec![f32::NAN],
                },
            };
            assert!(matches!(
                validate("w", &info, &edit, Path::new("w")),
                Err(SurgeonError::NonFiniteResult { row: 0, col: 1, .. })
            ));
        }
    }
}
