//! Validated 1D, 2D, and 3D edits with bounded conversion buffers and verbatim prefix copies.

mod validation;
pub(crate) use validation::validate;
mod stream;
pub(crate) use stream::write;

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

fn decode(dtype: Dtype, bytes: &[u8]) -> f32 {
    match dtype {
        Dtype::BF16 => bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32(),
        Dtype::F16 => f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32(),
        Dtype::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        _ => unreachable!("only validated float dtypes are decoded"),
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
    fn sparse_replacements_and_appends_compose_in_single_stream() {
        let one = NonZeroUsize::new(1).unwrap();
        for dtype in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let info = info(dtype, 2, 2);
            let input = encoded(dtype, &[1., 2., 3., 4.]);
            let cases = [
                (
                    TensorEdit::ReplaceRows2D {
                        rows_by_index: std::collections::BTreeMap::from([(1, vec![5., 6.])]),
                        append: Some(RowFill::Values {
                            added_rows: one,
                            data: vec![7., 8.],
                        }),
                    },
                    vec![1., 2., 5., 6., 7., 8.],
                    vec![3, 2],
                ),
                (
                    TensorEdit::ReplaceCols2D {
                        cols_by_index: std::collections::BTreeMap::from([(1, vec![5., 6.])]),
                        append: Some(ColFill::Values {
                            added_cols: one,
                            data: vec![7., 8.],
                        }),
                    },
                    vec![1., 5., 7., 3., 6., 8.],
                    vec![2, 3],
                ),
            ];
            for (edit, expected, shape) in cases {
                let (actual, bytes) = run(&info, &input, &edit).unwrap();
                assert_eq!(actual.shape, shape);
                assert_eq!(bytes, encoded(dtype, &expected));
            }
        }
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
    fn band_splices_require_a_partition_and_preserve_source_bits() {
        let info = info(Dtype::F32, 3, 1);
        let input = [0x7fc0_beef_u32, 0x8000_0000, 0xff80_0000]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let zero = RowFill::Zeros {
            added_rows: NonZeroUsize::MIN,
        };
        let splice = |counts: &[usize], trailing_copy_rows| TensorEdit::SpliceAxis0Bands {
            bands: counts
                .iter()
                .map(|&copy_rows_before| crate::Axis0SpliceBand {
                    copy_rows_before,
                    insert: zero.clone(),
                })
                .collect(),
            trailing_copy_rows,
        };
        for (counts, tail) in [
            (&[][..], 3),
            (&[2], 0),
            (&[4], 0),
            (&[1], 1),
            (&[2], 2),
            (&[1], usize::MAX),
            (&[usize::MAX, 1], 0),
        ] {
            assert!(validate("qkv", &info, &splice(counts, tail), Path::new("model")).is_err());
        }
        let (wide, bytes) = run(&info, &input, &splice(&[1, 1, 1], 0)).unwrap();
        assert_eq!(wide.shape, [6, 1]);
        for (old, band) in input.chunks_exact(4).zip(bytes.chunks_exact(8)) {
            assert_eq!(&band[..4], old);
            assert_eq!(&band[4..], &[0; 4]);
        }
        let (wide, bytes) = run(&info, &input, &splice(&[1, 1], 1)).unwrap();
        assert_eq!(wide.shape, [5, 1]);
        assert_eq!(
            bytes,
            [&input[..4], &[0; 4], &input[4..8], &[0; 4], &input[8..]].concat()
        );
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
