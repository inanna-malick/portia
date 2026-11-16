//! Bounded-memory selective row and chunked 2D `.safetensors` readers (`numerics::checkpoint::rows`).
//!
//! Resolves single-file (`model.safetensors`) and sharded (`model.safetensors.index.json`)
//! HuggingFace checkpoints via [`memmap2`] + [`safetensors::SafeTensors`] with shard-basename
//! path-traversal protection, `BF16` / `F16` / `F32` decoding, and closed-world `NaN`/`Inf` rejection.

use crate::error::V2CompilerError;
use crate::numerics::checkpoint::io::candidate_tensor_names;
use half::{bf16, f16};
use memmap2::{Mmap, MmapOptions};
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Component, Path, PathBuf};

fn dtype_byte_width(tensor_name: &str, dtype: Dtype) -> Result<usize, V2CompilerError> {
    match dtype {
        Dtype::BF16 | Dtype::F16 => Ok(2),
        Dtype::F32 => Ok(4),
        other => Err(V2CompilerError::WireIntegrity(format!(
            "unsupported safetensors dtype {other:?} on tensor {tensor_name:?} (expected BF16, F16, or F32)"
        ))),
    }
}

fn decode_slice_into(dtype: Dtype, bytes: &[u8], dst: &mut [f64]) -> Result<(), V2CompilerError> {
    match dtype {
        Dtype::BF16 => {
            for (out, chunk) in dst.iter_mut().zip(bytes.chunks_exact(2)) {
                let val = bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f64();
                if !val.is_finite() {
                    return Err(V2CompilerError::NonFiniteValue {
                        context: "checkpoint::rows::decode(BF16)",
                    });
                }
                *out = val;
            }
        }
        Dtype::F16 => {
            for (out, chunk) in dst.iter_mut().zip(bytes.chunks_exact(2)) {
                let val = f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f64();
                if !val.is_finite() {
                    return Err(V2CompilerError::NonFiniteValue {
                        context: "checkpoint::rows::decode(F16)",
                    });
                }
                *out = val;
            }
        }
        Dtype::F32 => {
            for (out, chunk) in dst.iter_mut().zip(bytes.chunks_exact(4)) {
                let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                if !val.is_finite() {
                    return Err(V2CompilerError::NonFiniteValue {
                        context: "checkpoint::rows::decode(F32)",
                    });
                }
                *out = val;
            }
        }
        _ => unreachable!("validated by dtype_byte_width"),
    }
    Ok(())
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

fn mmap_checkpoint_shard(
    snapshot_dir: &Path,
    tensor_name: &str,
) -> Result<(PathBuf, Vec<String>, Mmap), V2CompilerError> {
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

    let file = File::open(&shard_path).map_err(|e| {
        V2CompilerError::WireIntegrity(format!("open {}: {e}", shard_path.display()))
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| V2CompilerError::WireIntegrity(format!("stat {}: {e}", shard_path.display())))?
        .len();
    if file_len == 0 {
        return Err(V2CompilerError::WireIntegrity(format!(
            "empty safetensors shard {}",
            shard_path.display()
        )));
    }
    // SAFETY: local read-only `.safetensors` checkpoint shard; `SafeTensors::deserialize`
    // borrows `Mmap` strictly within the caller's stack frame while decoding into owned buffers.
    let mmap = unsafe { MmapOptions::new().map(&file) }.map_err(|e| {
        V2CompilerError::WireIntegrity(format!("mmap {}: {e}", shard_path.display()))
    })?;
    Ok((shard_path, search_names, mmap))
}

fn resolve_matrix_2d_view<'a>(
    archive: &'a SafeTensors<'a>,
    shard_path: &Path,
    tensor_name: &str,
    search_names: &[String],
) -> Result<(TensorView<'a>, usize, usize, Dtype, usize), V2CompilerError> {
    let (resolved_name, view) = search_names
        .iter()
        .find_map(|n| archive.tensor(n).ok().map(|v| (n.as_str(), v)))
        .ok_or_else(|| {
            V2CompilerError::WireIntegrity(format!(
                "tensor {tensor_name:?} not found in {}",
                shard_path.display()
            ))
        })?;
    let dtype = view.dtype();
    let elem_w = dtype_byte_width(resolved_name, dtype)?;
    let &[nrows, ncols] = view.shape() else {
        return Err(V2CompilerError::InvalidConfig {
            context: "resolve_matrix_2d_view",
            reason: format!("expected 2D tensor for {resolved_name:?}, got {:?}", view.shape()),
        });
    };
    if nrows == 0 || ncols == 0 {
        return Err(V2CompilerError::EmptyMatrix {
            context: "resolve_matrix_2d_view",
            nrows,
            ncols,
        });
    }
    Ok((view, nrows, ncols, dtype, elem_w))
}

/// Inspect `(nrows, ncols)` of a 2D `.safetensors` matrix without faulting in its float payload.
pub fn inspect_safetensor_matrix_2d_shape(
    snapshot_dir: &Path,
    tensor_name: &str,
) -> Result<(usize, usize), V2CompilerError> {
    let (shard_path, search_names, mmap) = mmap_checkpoint_shard(snapshot_dir, tensor_name)?;
    let archive = SafeTensors::deserialize(&mmap).map_err(|e| {
        V2CompilerError::WireIntegrity(format!("parse {}: {e}", shard_path.display()))
    })?;
    let (_, nrows, ncols, _, _) =
        resolve_matrix_2d_view(&archive, &shard_path, tensor_name, &search_names)?;
    Ok((nrows, ncols))
}

/// Selective row reader for large 2D `.safetensors` tables (`BF16`, `F16`, or `F32`), faulting in
/// strictly the OS pages touched by `row_indices` (`< 64 KiB` scratch memory even on `27B` vocabs).
pub fn load_selective_bf16_rows(
    snap: &Path,
    tensor_name: &str,
    row_indices: &[usize],
) -> Result<BTreeMap<usize, Vec<f64>>, V2CompilerError> {
    let (shard_path, search_names, mmap) = mmap_checkpoint_shard(snap, tensor_name)?;
    let archive = SafeTensors::deserialize(&mmap).map_err(|e| {
        V2CompilerError::WireIntegrity(format!("parse {}: {e}", shard_path.display()))
    })?;
    let (view, nrows, ncols, dtype, elem_w) =
        resolve_matrix_2d_view(&archive, &shard_path, tensor_name, &search_names)?;
    let row_byte_len = ncols * elem_w;
    let data = view.data();
    let mut out = BTreeMap::new();
    for &r in row_indices {
        if out.contains_key(&r) {
            continue;
        }
        if r >= nrows {
            return Err(V2CompilerError::InvalidConfig {
                context: "load_selective_bf16_rows",
                reason: format!(
                    "row index {r} out of bounds for `{tensor_name}` with {nrows} rows"
                ),
            });
        }
        let byte_lo = r * row_byte_len;
        let mut decoded = vec![0.0_f64; ncols];
        decode_slice_into(dtype, &data[byte_lo..byte_lo + row_byte_len], &mut decoded)?;
        out.insert(r, decoded);
    }
    Ok(out)
}

/// Stream contiguous `chunk_rows` batches of a 2D `.safetensors` matrix (`[0 .. row_limit)`) in
/// bounded scratch memory, invoking `on_chunk(row_start, batch_rows, ncols, flat_f64)`.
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
    let (shard_path, search_names, mmap) = mmap_checkpoint_shard(snapshot_dir, tensor_name)?;
    let archive = SafeTensors::deserialize(&mmap).map_err(|e| {
        V2CompilerError::WireIntegrity(format!("parse {}: {e}", shard_path.display()))
    })?;
    let (view, nrows, ncols, dtype, elem_w) =
        resolve_matrix_2d_view(&archive, &shard_path, tensor_name, &search_names)?;
    let eff_rows = max_rows.map_or(nrows, |cap| cap.min(nrows));
    let batch_cap = chunk_rows.max(1).min(eff_rows.max(1));
    let row_byte_len = ncols * elem_w;
    let data = &view.data()[..eff_rows * row_byte_len];
    let mut f64_buf = vec![0.0_f64; batch_cap * ncols];

    let mut start = 0usize;
    while start < eff_rows {
        let m = (eff_rows - start).min(batch_cap);
        let byte_slice = &data[start * row_byte_len..(start + m) * row_byte_len];
        let dst_slice = &mut f64_buf[..m * ncols];
        decode_slice_into(dtype, byte_slice, dst_slice)?;
        on_chunk(start, m, ncols, dst_slice)?;
        start += m;
    }
    Ok((eff_rows, ncols))
}
