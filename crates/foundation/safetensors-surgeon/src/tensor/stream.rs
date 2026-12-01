use super::*;

fn append_rows(
    fill: &RowFill,
    cols: usize,
    dtype: Dtype,
    size: usize,
    buffer: &mut [u8],
    writer: &mut dyn Write,
    path: &Path,
) -> Result<(), SurgeonError> {
    match fill {
        RowFill::Zeros { added_rows } => zeros(added_rows.get() * cols * size, writer, path)?,
        RowFill::Values { data, .. } => values(dtype, data, buffer, writer, path)?,
    }
    Ok(())
}
fn append_cols(
    fill: &ColFill,
    row: usize,
    dtype: Dtype,
    size: usize,
    buffer: &mut [u8],
    writer: &mut dyn Write,
    path: &Path,
) -> Result<(), SurgeonError> {
    match fill {
        ColFill::Zeros { added_cols } => zeros(added_cols.get() * size, writer, path)?,
        ColFill::Values { added_cols, data } => {
            let added = added_cols.get();
            let appended = &data[row * added..(row + 1) * added];
            values(dtype, appended, buffer, writer, path)?;
        }
    }
    Ok(())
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
        TensorEdit::ReplaceRows2D {
            rows_by_index,
            append,
        } => {
            let (rows, cols) = (info.shape[0], info.shape[1]);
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
            if let Some(fill) = append {
                append_rows(fill, cols, info.dtype, size, buffer, writer, path)?;
            }
        }
        TensorEdit::ReplaceCols2D {
            cols_by_index,
            append,
        } => {
            let (rows, cols) = (info.shape[0], info.shape[1]);
            if cols_by_index.is_empty() && append.is_none() {
                reader.copy_range(start, info.data_offsets.1 - info.data_offsets.0, writer)?;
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
                if let Some(fill) = append {
                    append_cols(fill, row, info.dtype, size, buffer, writer, path)?;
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
        TensorEdit::SpliceAxis0Bands {
            bands,
            trailing_copy_rows,
        } => {
            let row_bytes = info.shape[1..].iter().product::<usize>() * size;
            let mut offset = start;
            for band in bands {
                let bytes = band.copy_rows_before * row_bytes;
                reader.copy_range(offset, bytes, writer)?;
                offset += bytes as u64;
                match &band.insert {
                    RowFill::Zeros { added_rows } => {
                        zeros(added_rows.get() * row_bytes, writer, path)?
                    }
                    RowFill::Values { data, .. } => values(info.dtype, data, buffer, writer, path)?,
                }
            }
            reader.copy_range(offset, trailing_copy_rows * row_bytes, writer)?;
        }
        TensorEdit::AppendRows2D { fill } => {
            let cols = info.shape[1];
            reader.copy_range(start, info.data_offsets.1 - info.data_offsets.0, writer)?;
            append_rows(fill, cols, info.dtype, size, buffer, writer, path)?;
        }
        TensorEdit::AppendCols2D { fill } => {
            let (rows, cols) = (info.shape[0], info.shape[1]);
            for row in 0..rows {
                reader.copy_range(start + (row * cols * size) as u64, cols * size, writer)?;
                append_cols(fill, row, info.dtype, size, buffer, writer, path)?;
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
