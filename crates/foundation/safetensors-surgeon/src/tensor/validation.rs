use super::*;

fn validate_row_append(
    name: &str,
    info: &TensorInfo,
    path: &Path,
    fill: &RowFill,
) -> Result<(usize, usize), SurgeonError> {
    let (added, values) = match fill {
        RowFill::Zeros { added_rows } => (*added_rows, None),
        RowFill::Values { added_rows, data } => (*added_rows, Some(data.as_slice())),
    };
    validate_append(name, info, path, 0, added, values)
}
fn validate_col_append(
    name: &str,
    info: &TensorInfo,
    path: &Path,
    fill: &ColFill,
) -> Result<(usize, usize), SurgeonError> {
    let (added, values) = match fill {
        ColFill::Zeros { added_cols } => (*added_cols, None),
        ColFill::Values { added_cols, data } => (*added_cols, Some(data.as_slice())),
    };
    validate_append(name, info, path, 1, added, values)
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
                TensorEdit::ReplaceRows2D {
                    rows_by_index,
                    append,
                } => {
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
                    if let Some(fill) = append {
                        validate_row_append(name, info, path, fill)?
                    } else {
                        (rows, cols)
                    }
                }
                TensorEdit::ReplaceCols2D {
                    cols_by_index,
                    append,
                } => {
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
                    if let Some(fill) = append {
                        validate_col_append(name, info, path, fill)?
                    } else {
                        (rows, cols)
                    }
                }
                TensorEdit::AppendRows2D { fill } => validate_row_append(name, info, path, fill)?,
                TensorEdit::AppendCols2D { fill } => validate_col_append(name, info, path, fill)?,
                TensorEdit::SpliceAxis0Bands { .. }
                | TensorEdit::ReplaceMatrix2D { .. }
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
        TensorEdit::SpliceAxis0Bands {
            bands,
            trailing_copy_rows,
        } => {
            require_float_dtype(name, info.dtype)?;
            let Some((&base_rows, trailing)) = info.shape.split_first() else {
                return Err(invalid(
                    path,
                    name,
                    "axis-zero splicing requires a non-scalar tensor",
                ));
            };
            let stride = trailing
                .iter()
                .try_fold(1usize, |n, dim| n.checked_mul(*dim))
                .ok_or_else(overflow)?;
            stride
                .checked_mul(info.dtype.bitsize() / 8)
                .ok_or_else(overflow)?;
            let mut input_rows = 0usize;
            let mut output_rows = 0usize;
            for band in bands {
                let fill = &band.insert;
                input_rows = input_rows
                    .checked_add(band.copy_rows_before)
                    .ok_or_else(overflow)?;
                let start = output_rows
                    .checked_add(band.copy_rows_before)
                    .ok_or_else(overflow)?;
                output_rows = start
                    .checked_add(fill.added_rows().get())
                    .ok_or_else(overflow)?;
                if let RowFill::Values { data, added_rows } = fill {
                    buffer_length(
                        name,
                        added_rows.get().checked_mul(stride).ok_or_else(overflow)?,
                        data.len(),
                    )?;
                    for (index, &value) in data.iter().enumerate() {
                        encoded_finite(
                            name,
                            info.dtype,
                            value,
                            start + index / stride,
                            index % stride,
                        )?;
                    }
                }
            }
            if bands.is_empty() || input_rows.checked_add(*trailing_copy_rows) != Some(base_rows) {
                return Err(invalid(
                    path,
                    name,
                    "bands and trailing copy must partition the entire input axis",
                ));
            }
            let output_rows = output_rows
                .checked_add(*trailing_copy_rows)
                .ok_or_else(overflow)?;
            let length = output_rows
                .checked_mul(stride)
                .and_then(|n| n.checked_mul(info.dtype.bitsize() / 8))
                .ok_or_else(overflow)?;
            let mut shape = info.shape.clone();
            shape[0] = output_rows;
            Ok(TensorInfo {
                dtype: info.dtype,
                shape,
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
