//! Lossless `F64` writer and multi-dtype (`F64` / `F32` / `BF16` / `F16`) `mmap`-backed reader
//! for `.safetensors` activation sidecar files (`numerics::activation_sidecar`).

use crate::error::V2CompilerError;
use half::{bf16, f16};
use memmap2::MmapOptions;
use safetensors::tensor::{serialize_to_file, Dtype, SafeTensors, TensorView};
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

/// Memory-map a `.safetensors` activation sidecar and decode every 2D tensor (`F64`, `F32`,
/// `BF16`, or `F16`) into `Vec<Vec<f64>>`, failing closed on missing/corrupt files, non-2D
/// shapes, zero dimensions, unsupported dtypes, or non-finite (`NaN`/`Inf`) elements.
pub fn read_activation_sidecar(
    path: &Path,
) -> Result<BTreeMap<String, Vec<Vec<f64>>>, V2CompilerError> {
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
    // `SafeTensors::deserialize` borrows `mmap` strictly within this stack frame before copying rows.
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .map_err(|e| wire_err(format!("failed to mmap activation sidecar {}: {e}", path.display())))?;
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
    Ok(out)
}

/// Losslessly write contiguous `(nrows, ncols, &[f64])` matrices to `path` as `Dtype::F64`
/// `.safetensors`, canonicalizing `-0.0 -> +0.0`, preserving all non-zero IEEE-754 `f64::to_bits()`
/// patterns, and rejecting non-finite values fail-closed.
pub fn write_f64_activation_sidecar(
    path: &Path,
    tensors: &BTreeMap<String, (usize, usize, &[f64])>,
) -> Result<(), V2CompilerError> {
    let mut encoded: Vec<(String, usize, usize, Vec<u8>)> = Vec::with_capacity(tensors.len());
    for (name, &(nrows, ncols, slice)) in tensors {
        if nrows == 0 || ncols == 0 {
            return Err(wire_err(format!(
                "cannot write empty 2D activation tensor `{name}` of shape [{nrows}, {ncols}]"
            )));
        }
        let expected = nrows
            .checked_mul(ncols)
            .ok_or_else(|| wire_err(format!("shape [{nrows}, {ncols}] overflows on `{name}`")))?;
        if slice.len() != expected {
            return Err(V2CompilerError::DimensionMismatch {
                context: "write_f64_activation_sidecar",
                expected,
                actual: slice.len(),
            });
        }
        let mut bytes = Vec::with_capacity(expected * 8);
        for (idx, &v) in slice.iter().enumerate() {
            if !v.is_finite() {
                return Err(non_finite_err(path, name, idx / ncols, idx % ncols));
            }
            bytes.extend_from_slice(&canonicalize_zero_f64(v).to_le_bytes());
        }
        encoded.push((name.clone(), nrows, ncols, bytes));
    }

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| wire_err(format!("failed creating {}: {e}", parent.display())))?;
    }
    let views: Vec<(&str, TensorView<'_>)> = encoded
        .iter()
        .map(|(name, nr, nc, bytes)| {
            let tv = TensorView::new(Dtype::F64, vec![*nr, *nc], bytes)
                .map_err(|e| wire_err(format!("invalid TensorView `{name}`: {e}")))?;
            Ok((name.as_str(), tv))
        })
        .collect::<Result<Vec<_>, _>>()?;

    serialize_to_file(views, None, path)
        .map_err(|e| wire_err(format!("failed writing sidecar {}: {e}", path.display())))
}

/// Convenience wrapper writing rectangular `&[Vec<f64>]` row matrices as lossless `Dtype::F64`.
pub fn write_f64_row_matrices_sidecar(
    path: &Path,
    matrices: &BTreeMap<String, &[Vec<f64>]>,
) -> Result<(), V2CompilerError> {
    let mut owned: BTreeMap<String, (usize, usize, Vec<f64>)> = BTreeMap::new();
    for (name, &rows) in matrices {
        let ncols = rows.first().map_or(0, Vec::len);
        if rows.is_empty() || ncols == 0 {
            return Err(wire_err(format!("cannot write empty matrix `{name}` to {}", path.display())));
        }
        let mut flat = Vec::with_capacity(rows.len() * ncols);
        for (r_idx, r) in rows.iter().enumerate() {
            if r.len() != ncols {
                return Err(wire_err(format!(
                    "ragged row {r_idx} in `{name}`: expected {ncols}, got {}",
                    r.len()
                )));
            }
            flat.extend_from_slice(r);
        }
        owned.insert(name.clone(), (rows.len(), ncols, flat));
    }
    let refs: BTreeMap<String, (usize, usize, &[f64])> = owned
        .iter()
        .map(|(k, (nr, nc, v))| (k.clone(), (*nr, *nc, v.as_slice())))
        .collect();
    write_f64_activation_sidecar(path, &refs)
}
