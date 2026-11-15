//! Bounded-memory selective row and chunked 2D `.safetensors` readers (`numerics::safetensors_rows`).
//!
//! Resolves single-file (`model.safetensors`) and sharded (`model.safetensors.index.json`)
//! HuggingFace checkpoints with shard-basename path-traversal protection, exact header/offset
//! validation, `BF16` / `F16` / `F32` decoding, and closed-world `NaN`/`Inf` rejection.

use crate::error::V2CompilerError;
use crate::numerics::safetensors_io::candidate_tensor_names;
use half::{bf16, f16};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FloatWireDtype {
    Bf16,
    F16,
    F32,
}

impl FloatWireDtype {
    const fn byte_width(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    fn parse(tensor_name: &str, raw: &str) -> Result<Self, V2CompilerError> {
        match raw {
            "BF16" => Ok(Self::Bf16),
            "F16" => Ok(Self::F16),
            "F32" => Ok(Self::F32),
            other => Err(V2CompilerError::WireIntegrity(format!(
                "unsupported safetensors dtype {other:?} on tensor {tensor_name:?} (expected BF16, F16, or F32)"
            ))),
        }
    }

    fn decode_row_into(self, bytes: &[u8], dst: &mut [f64]) -> Result<(), V2CompilerError> {
        match self {
            Self::Bf16 => {
                for (out, chunk) in dst.iter_mut().zip(bytes.chunks_exact(2)) {
                    let val = bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f64();
                    if !val.is_finite() {
                        return Err(V2CompilerError::NonFiniteValue {
                            context: "safetensors_rows::decode(BF16)",
                        });
                    }
                    *out = val;
                }
            }
            Self::F16 => {
                for (out, chunk) in dst.iter_mut().zip(bytes.chunks_exact(2)) {
                    let val = f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f64();
                    if !val.is_finite() {
                        return Err(V2CompilerError::NonFiniteValue {
                            context: "safetensors_rows::decode(F16)",
                        });
                    }
                    *out = val;
                }
            }
            Self::F32 => {
                for (out, chunk) in dst.iter_mut().zip(bytes.chunks_exact(4)) {
                    let val =
                        f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                    if !val.is_finite() {
                        return Err(V2CompilerError::NonFiniteValue {
                            context: "safetensors_rows::decode(F32)",
                        });
                    }
                    *out = val;
                }
            }
        }
        Ok(())
    }
}

struct ResolvedMatrix2D {
    file: File,
    base_offset: u64,
    nrows: usize,
    ncols: usize,
    dtype: FloatWireDtype,
}

fn validate_shard_basename(name: &str) -> Result<(), V2CompilerError> {
    let mut comps = Path::new(name).components();
    let single_normal =
        matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none();
    if !single_normal
        || name.contains(['/', '\\', '\0', ':'])
        || name.contains("..")
        || name == "model.safetensors.index.json"
        || name == "config.json"
    {
        return Err(V2CompilerError::WireIntegrity(format!(
            "unsafe shard filename in weight_map: {name:?}"
        )));
    }
    Ok(())
}

fn open_safetensor_matrix_2d(
    snapshot_dir: &Path,
    tensor_name: &str,
) -> Result<ResolvedMatrix2D, V2CompilerError> {
    let candidates = candidate_tensor_names(tensor_name);
    let idx_path = snapshot_dir.join("model.safetensors.index.json");
    let (shard_path, search_names): (PathBuf, Vec<String>) = if idx_path.exists() {
        let raw = std::fs::read_to_string(&idx_path).map_err(|e| {
            V2CompilerError::WireIntegrity(format!("read {}: {e}", idx_path.display()))
        })?;
        let val: Value = serde_json::from_str(&raw).map_err(|e| {
            V2CompilerError::WireIntegrity(format!("parse {}: {e}", idx_path.display()))
        })?;
        let wmap = val
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                V2CompilerError::WireIntegrity("index.json missing weight_map object".into())
            })?;
        let (matched, shard_val) = candidates
            .iter()
            .find_map(|c| wmap.get(c).map(|s| (c.clone(), s)))
            .ok_or_else(|| {
                V2CompilerError::WireIntegrity(format!(
                    "tensor {tensor_name:?} not found in checkpoint"
                ))
            })?;
        let shard_name = shard_val.as_str().ok_or_else(|| {
            V2CompilerError::WireIntegrity("weight_map shard value must be string".into())
        })?;
        validate_shard_basename(shard_name)?;
        (snapshot_dir.join(shard_name), vec![matched])
    } else {
        (snapshot_dir.join("model.safetensors"), candidates)
    };

    let mut file = File::open(&shard_path).map_err(|e| {
        V2CompilerError::WireIntegrity(format!("open {}: {e}", shard_path.display()))
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| V2CompilerError::WireIntegrity(format!("stat shard: {e}")))?
        .len();
    if file_len < 8 {
        return Err(V2CompilerError::WireIntegrity(
            "safetensors file shorter than 8-byte header prefix".into(),
        ));
    }
    let mut len_b = [0u8; 8];
    file.read_exact(&mut len_b)
        .map_err(|e| V2CompilerError::WireIntegrity(format!("read hdr len: {e}")))?;
    let hlen = u64::from_le_bytes(len_b);
    if hlen > MAX_SAFETENSORS_HEADER_BYTES || 8 + hlen > file_len {
        return Err(V2CompilerError::WireIntegrity(
            "safetensors header length out of bounds".into(),
        ));
    }
    let mut hdr_b = vec![0u8; hlen as usize];
    file.read_exact(&mut hdr_b)
        .map_err(|e| V2CompilerError::WireIntegrity(format!("read hdr: {e}")))?;
    let hdr: Value = serde_json::from_slice(&hdr_b)
        .map_err(|e| V2CompilerError::WireIntegrity(format!("parse hdr: {e}")))?;
    let hdr_obj = hdr
        .as_object()
        .ok_or_else(|| V2CompilerError::WireIntegrity("header must be JSON object".into()))?;

    let (resolved_name, meta) = search_names
        .iter()
        .find_map(|n| hdr_obj.get(n).map(|m| (n.as_str(), m)))
        .ok_or_else(|| {
            V2CompilerError::WireIntegrity(format!(
                "tensor {tensor_name:?} not found in {}",
                shard_path.display()
            ))
        })?;

    let dtype_str = meta
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| V2CompilerError::WireIntegrity("missing tensor dtype".into()))?;
    let dtype = FloatWireDtype::parse(resolved_name, dtype_str)?;

    let shape = meta
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| V2CompilerError::WireIntegrity("missing tensor shape".into()))?;
    if shape.len() != 2 {
        return Err(V2CompilerError::InvalidConfig {
            context: "open_safetensor_matrix_2d",
            reason: format!("expected 2D tensor for {resolved_name:?}, got {shape:?}"),
        });
    }
    let nrows = shape[0].as_u64().unwrap_or(0) as usize;
    let ncols = shape[1].as_u64().unwrap_or(0) as usize;
    if nrows == 0 || ncols == 0 {
        return Err(V2CompilerError::EmptyMatrix {
            context: "open_safetensor_matrix_2d",
            nrows,
            ncols,
        });
    }

    let offs = meta
        .get("data_offsets")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 2)
        .ok_or_else(|| V2CompilerError::WireIntegrity("invalid data_offsets".into()))?;
    let off0 = offs[0].as_u64().ok_or_else(|| {
        V2CompilerError::WireIntegrity("non-integer data_offsets[0]".into())
    })?;
    let off1 = offs[1].as_u64().ok_or_else(|| {
        V2CompilerError::WireIntegrity("non-integer data_offsets[1]".into())
    })?;
    let expected_bytes = (nrows as u64)
        .checked_mul(ncols as u64)
        .and_then(|n| n.checked_mul(dtype.byte_width() as u64))
        .ok_or_else(|| V2CompilerError::WireIntegrity("tensor byte size overflow".into()))?;
    let base_offset = (8 + hlen)
        .checked_add(off0)
        .ok_or_else(|| V2CompilerError::WireIntegrity("tensor offset overflow".into()))?;
    if off1.checked_sub(off0) != Some(expected_bytes)
        || base_offset
            .checked_add(expected_bytes)
            .is_none_or(|end| end > file_len)
    {
        return Err(V2CompilerError::WireIntegrity(format!(
            "tensor {resolved_name:?} data_offsets [{off0}, {off1}] out of file bounds"
        )));
    }

    Ok(ResolvedMatrix2D {
        file,
        base_offset,
        nrows,
        ncols,
        dtype,
    })
}

/// Inspect `(nrows, ncols)` of a 2D `.safetensors` matrix without reading its float payload.
pub fn inspect_safetensor_matrix_2d_shape(
    snapshot_dir: &Path,
    tensor_name: &str,
) -> Result<(usize, usize), V2CompilerError> {
    let resolved = open_safetensor_matrix_2d(snapshot_dir, tensor_name)?;
    Ok((resolved.nrows, resolved.ncols))
}

/// Selective row reader for large 2D `.safetensors` tables (`BF16`, `F16`, or `F32`), seeking
/// strictly to `row_indices` (`< 64 KiB` scratch memory even on `27B` vocabularies).
pub fn load_selective_bf16_rows(
    snap: &Path,
    tensor_name: &str,
    row_indices: &[usize],
) -> Result<BTreeMap<usize, Vec<f64>>, V2CompilerError> {
    let mut mat = open_safetensor_matrix_2d(snap, tensor_name)?;
    let row_byte_len = mat.ncols * mat.dtype.byte_width();
    let mut raw_row = vec![0u8; row_byte_len];
    let mut out = BTreeMap::new();
    for &r in row_indices {
        if out.contains_key(&r) {
            continue;
        }
        if r >= mat.nrows {
            return Err(V2CompilerError::InvalidConfig {
                context: "load_selective_bf16_rows",
                reason: format!(
                    "row index {r} out of bounds for `{tensor_name}` with {} rows",
                    mat.nrows
                ),
            });
        }
        let offset = mat.base_offset + (r as u64) * (row_byte_len as u64);
        mat.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| V2CompilerError::WireIntegrity(format!("seek row {r}: {e}")))?;
        mat.file
            .read_exact(&mut raw_row)
            .map_err(|e| V2CompilerError::WireIntegrity(format!("read row {r}: {e}")))?;
        let mut decoded = vec![0.0_f64; mat.ncols];
        mat.dtype.decode_row_into(&raw_row, &mut decoded)?;
        out.insert(r, decoded);
    }
    Ok(out)
}

/// Stream contiguous `chunk_rows` batches of a 2D `.safetensors` matrix (`[0 .. row_limit)`) in
/// bounded memory, invoking `on_chunk(row_start, batch_rows, ncols, flat_f64)`.
pub fn stream_safetensor_2d_chunks_f64<F>(
    snapshot_dir: &Path,
    tensor_name: &str,
    max_rows: Option<usize>,
    chunk_rows: usize,
    mut on_chunk: F,
) -> Result<(usize, usize), V2CompilerError>
where
    F: FnMut(usize, usize, usize, &[f64]) -> Result<(), V2CompilerError>,
{
    let mut mat = open_safetensor_matrix_2d(snapshot_dir, tensor_name)?;
    let eff_rows = max_rows.map_or(mat.nrows, |cap| cap.min(mat.nrows));
    let batch_cap = chunk_rows.max(1).min(eff_rows.max(1));
    mat.file
        .seek(SeekFrom::Start(mat.base_offset))
        .map_err(|e| V2CompilerError::WireIntegrity(format!("seek matrix start: {e}")))?;
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, mat.file);
    let elem_w = mat.dtype.byte_width();
    let mut raw_buf = vec![0u8; batch_cap * mat.ncols * elem_w];
    let mut f64_buf = vec![0.0_f64; batch_cap * mat.ncols];

    let mut start = 0usize;
    while start < eff_rows {
        let m = (eff_rows - start).min(batch_cap);
        let byte_slice = &mut raw_buf[..m * mat.ncols * elem_w];
        reader
            .read_exact(byte_slice)
            .map_err(|e| V2CompilerError::WireIntegrity(format!("stream chunk at {start}: {e}")))?;
        let dst_slice = &mut f64_buf[..m * mat.ncols];
        mat.dtype.decode_row_into(byte_slice, dst_slice)?;
        on_chunk(start, m, mat.ncols, dst_slice)?;
        start += m;
    }
    Ok((eff_rows, mat.ncols))
}
