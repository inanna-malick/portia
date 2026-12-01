//! Lossless `F64` writer and multi-dtype (`F64` / `F32` / `BF16` / `F16`) `mmap`-backed reader
//! for `.safetensors` activation sidecar files (`numerics::activation_sidecar`).

mod rows;
pub use rows::{CaptureRow, CaptureRows};

use portia_arch::error::V2CompilerError;
use half::{bf16, f16};
use memmap2::MmapOptions;
use safetensors::tensor::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

fn wire_err(msg: impl Into<String>) -> V2CompilerError {
    V2CompilerError::WireIntegrity(msg.into())
}

fn non_finite_err(path: &Path, name: &str, row: usize, col: usize) -> V2CompilerError {
    wire_err(format!(
        "non-finite activation value at ({row}, {col}) in tensor `{name}` of {}",
        path.display()
    ))
}

/// Canonicalize IEEE-754 signed zero (`-0.0 -> +0.0`) so `to_le_bytes()` / `to_bits()` agree
/// across inline JSON, `bf16` conversions, and `.safetensors` sidecars.
#[inline]
#[must_use]
pub fn canonicalize_zero_f64(v: f64) -> f64 {
    if v == 0.0 {
        0.0_f64
    } else {
        v
    }
}

fn decode_row_f64(
    path: &Path,
    name: &str,
    dtype: Dtype,
    row_idx: usize,
    row_bytes: &[u8],
    ncols: usize,
) -> Result<Vec<f64>, V2CompilerError> {
    let mut row = Vec::with_capacity(ncols);
    match dtype {
        Dtype::F64 => {
            for (c, ch) in row_bytes.chunks_exact(8).enumerate() {
                let v = f64::from_le_bytes(ch.try_into().expect("8-byte F64"));
                if !v.is_finite() {
                    return Err(non_finite_err(path, name, row_idx, c));
                }
                row.push(canonicalize_zero_f64(v));
            }
        }
        Dtype::F32 => {
            for (c, ch) in row_bytes.chunks_exact(4).enumerate() {
                let v = f64::from(f32::from_le_bytes(ch.try_into().expect("4-byte F32")));
                if !v.is_finite() {
                    return Err(non_finite_err(path, name, row_idx, c));
                }
                row.push(canonicalize_zero_f64(v));
            }
        }
        Dtype::BF16 => {
            for (c, ch) in row_bytes.chunks_exact(2).enumerate() {
                let v = bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f64();
                if !v.is_finite() {
                    return Err(non_finite_err(path, name, row_idx, c));
                }
                row.push(canonicalize_zero_f64(v));
            }
        }
        Dtype::F16 => {
            for (c, ch) in row_bytes.chunks_exact(2).enumerate() {
                let v = f16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f64();
                if !v.is_finite() {
                    return Err(non_finite_err(path, name, row_idx, c));
                }
                row.push(canonicalize_zero_f64(v));
            }
        }
        other => {
            return Err(wire_err(format!(
                "unsupported dtype {other:?} on `{name}` in {} (expected F64, F32, BF16, or F16)",
                path.display()
            )));
        }
    }
    Ok(row)
}

/// Decoded 2D `f64` activation sidecar map (`tensor_name -> [rows][cols]`).
pub type ActivationSidecarMatrices = BTreeMap<String, Vec<Vec<f64>>>;

/// Memory-map a `.safetensors` activation sidecar from a single opened `File` descriptor,
/// compute its lowercase hex SHA-256 digest over that exact mapping (`R2-23`, zero TOCTOU race),
/// and decode every 2D tensor (`F64`, `F32`, `BF16`, or `F16`) into `Vec<Vec<f64>>`.
pub fn read_activation_sidecar_with_sha256(
    path: &Path,
) -> Result<(String, ActivationSidecarMatrices), V2CompilerError> {
    let file = File::open(path)
        .map_err(|e| wire_err(format!("failed to open activation sidecar {}: {e}", path.display())))?;
    let len = file
        .metadata()
        .map_err(|e| wire_err(format!("failed to stat activation sidecar {}: {e}", path.display())))?
        .len();
    if len == 0 {
        return Err(wire_err(format!("activation sidecar {} is empty", path.display())));
    }
    // SAFETY: `file` is a non-empty read-only `.safetensors` sidecar artifact on local storage;
    // both the SHA-256 digest and `SafeTensors::deserialize` borrow `mmap` strictly within this stack frame.
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .map_err(|e| wire_err(format!("failed to mmap activation sidecar {}: {e}", path.display())))?;
    let sha256_hex = format!("{:x}", Sha256::digest(&mmap[..]));
    let archive = SafeTensors::deserialize(&mmap)
        .map_err(|e| wire_err(format!("corrupt `.safetensors` in {}: {e}", path.display())))?;

    let mut out = BTreeMap::new();
    for (name, view) in archive.tensors() {
        let &[nrows, ncols] = view.shape() else {
            return Err(wire_err(format!(
                "activation sidecar tensor `{name}` in {} must be 2D [rows, cols], got {:?}",
                path.display(),
                view.shape()
            )));
        };
        if nrows == 0 || ncols == 0 {
            return Err(wire_err(format!(
                "activation sidecar tensor `{name}` in {} has empty 2D shape [{nrows}, {ncols}]",
                path.display()
            )));
        }
        let dtype = view.dtype();
        let elem_bytes = match dtype {
            Dtype::F64 => 8usize,
            Dtype::F32 => 4usize,
            Dtype::BF16 | Dtype::F16 => 2usize,
            other => {
                return Err(wire_err(format!(
                    "unsupported dtype {other:?} on `{name}` in {} (expected F64, F32, BF16, or F16)",
                    path.display()
                )));
            }
        };
        let row_stride = ncols
            .checked_mul(elem_bytes)
            .ok_or_else(|| wire_err(format!("row byte stride overflow on `{name}`")))?;
        let raw = view.data();
        if raw.len() != nrows.saturating_mul(row_stride) {
            return Err(wire_err(format!("byte length mismatch on `{name}` in {}", path.display())));
        }
        let mut rows = Vec::with_capacity(nrows);
        for (r_idx, row_bytes) in raw.chunks_exact(row_stride).enumerate() {
            rows.push(decode_row_f64(path, &name, dtype, r_idx, row_bytes, ncols)?);
        }
        out.insert(name, rows);
    }
    Ok((sha256_hex, out))
}

/// Memory-map a `.safetensors` activation sidecar and decode every 2D tensor (`F64`, `F32`,
/// `BF16`, or `F16`) into `Vec<Vec<f64>>`, failing closed on missing/corrupt files, non-2D
/// shapes, zero dimensions, unsupported dtypes, or non-finite (`NaN`/`Inf`) elements.
pub fn read_activation_sidecar(
    path: &Path,
) -> Result<BTreeMap<String, Vec<Vec<f64>>>, V2CompilerError> {
    read_activation_sidecar_with_sha256(path).map(|(_, map)| map)
}

/// Borrow rectangular rows in checkpoint geometry or in an ordered collection of capture shards.
#[derive(Clone, Copy)]
pub enum SidecarRows<'a> {
    Geometry(&'a [Vec<f64>]),
    Capture(&'a CaptureRows),
    Selected {
        rows: &'a CaptureRows,
        indices: &'a [usize],
    },
}

impl SidecarRows<'_> {
    fn len(self) -> usize {
        match self {
            Self::Geometry(rows) => rows.len(),
            Self::Capture(rows) => rows.len(),
            Self::Selected { indices, .. } => indices.len(),
        }
    }
}

impl<'a> SidecarRows<'a> {
    fn row(self, index: usize) -> Result<CaptureRow<'a>, V2CompilerError> {
        match self {
            Self::Geometry(rows) => Ok(CaptureRow::from(rows[index].as_slice())),
            Self::Capture(rows) => rows.row(index),
            Self::Selected { rows, indices } => rows.row(indices[index]),
        }
    }
}

/// Stream rectangular `&[Vec<f64>]` row matrices directly to `path` as lossless `Dtype::F64`
/// `.safetensors` via a `256 KiB` `BufWriter<File>`, avoiding intermediate `O(N * d)` flat `Vec`
/// or byte-buffer copies on `150k..250k`-row `9B` (`d = 4096`) harvests.
pub fn write_f64_row_matrices_sidecar(
    path: &Path,
    matrices: &BTreeMap<String, &[Vec<f64>]>,
) -> Result<(), V2CompilerError> {
    let views = matrices
        .iter()
        .map(|(name, rows)| (name.clone(), SidecarRows::Geometry(rows)))
        .collect();
    write_f64_sidecar_views(path, &views)
}

/// Emit a single canonical archive from borrowed geometry and sealed activation shards.
pub fn write_f64_sidecar_views(
    path: &Path,
    matrices: &BTreeMap<String, SidecarRows<'_>>,
) -> Result<(), V2CompilerError> {
    use std::io::{BufWriter, Write};

    let mut header_map = serde_json::Map::with_capacity(matrices.len());
    let mut byte_cursor: usize = 0;

    for (name, &rows) in matrices {
        let ncols = if rows.len() > 0 { rows.row(0)?.len() } else { 0 };
        if ncols == 0 {
            return Err(wire_err(format!(
                "cannot write empty matrix `{name}` to {}",
                path.display()
            )));
        }
        for r_idx in 0..rows.len() {
            let r = rows.row(r_idx)?;
            if r.len() != ncols {
                return Err(wire_err(format!(
                    "ragged row {r_idx} in `{name}`: expected {ncols}, got {}",
                    r.len()
                )));
            }
            for (c_idx, &v) in r.iter().enumerate() {
                if !v.is_finite() {
                    return Err(non_finite_err(path, name, r_idx, c_idx));
                }
            }
        }
        let elem_count = rows
            .len()
            .checked_mul(ncols)
            .ok_or_else(|| wire_err(format!("shape [{}, {ncols}] overflows on `{name}`", rows.len())))?;
        let byte_len = elem_count
            .checked_mul(8)
            .ok_or_else(|| wire_err(format!("byte length overflows on `{name}`")))?;
        let next_cursor = byte_cursor
            .checked_add(byte_len)
            .ok_or_else(|| wire_err(format!("cumulative sidecar offset overflows on `{name}`")))?;
        header_map.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F64",
                "shape": [rows.len(), ncols],
                "data_offsets": [byte_cursor, next_cursor],
            }),
        );
        byte_cursor = next_cursor;
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))
        .map_err(|e| wire_err(format!("failed serializing safetensors header: {e}")))?;
    let pad = (8 - (header_bytes.len() % 8)) % 8;
    header_bytes.resize(header_bytes.len() + pad, b' ');

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| wire_err(format!("failed creating {}: {e}", parent.display())))?;
    }
    let file = File::create(path)
        .map_err(|e| wire_err(format!("failed creating sidecar {}: {e}", path.display())))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    writer
        .write_all(&(header_bytes.len() as u64).to_le_bytes())
        .map_err(|e| wire_err(format!("failed writing header length to {}: {e}", path.display())))?;
    writer
        .write_all(&header_bytes)
        .map_err(|e| wire_err(format!("failed writing header JSON to {}: {e}", path.display())))?;

    for &rows in matrices.values() {
        for i in 0..rows.len() {
            for &v in rows.row(i)?.iter() {
                writer
                    .write_all(&canonicalize_zero_f64(v).to_le_bytes())
                    .map_err(|e| {
                        wire_err(format!("failed streaming f64 row to {}: {e}", path.display()))
                    })?;
            }
        }
    }
    writer
        .flush()
        .map_err(|e| wire_err(format!("failed flushing sidecar {}: {e}", path.display())))
}
