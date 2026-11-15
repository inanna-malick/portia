//! Pure-Rust Qwen3.5 `.safetensors` GQA loader, selective `BF16` row reader, and exact
//! submerged `SO(d)` Gram-Schmidt chordal rotator (`v2_pointer_bridge::qwen_loader`).

use crate::v2_pointer_bridge::Qwen35GqaEvalBlock;
use half::{bf16, f16};
use portia_compiler::numerics::safetensors_io::{
    load_qwen35_gqa_pointer_layer, load_qwen35_rmsnorm_scale_1p, load_safetensor_matrix_2d,
};
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{dot_f64, l2_norm, normalize_unit_vec};
use portia_compiler::V2CompilerError;
use safetensors::tensor::Metadata;
use safetensors::Dtype;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Locate the latest cached HuggingFace snapshot directory under `~/.cache/huggingface/hub/<repo_dir_name>/snapshots`.
#[must_use]
pub fn find_latest_hf_snapshot(repo_dir_name: &str) -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let snaps = PathBuf::from(home)
        .join(".cache/huggingface/hub")
        .join(repo_dir_name)
        .join("snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(snaps)
        .ok()?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    dirs.sort();
    dirs.pop()
}

/// Load a complete [`Qwen35GqaEvalBlock`] from a Qwen3.5 HuggingFace `.safetensors` snapshot,
/// delegating `GqaPointerLayer` (`q_proj`, `k_proj`, `v_proj`, `input_layernorm`, `q_norm`, `k_norm`)
/// directly to [`load_qwen35_gqa_pointer_layer`].
pub fn load_qwen35_gqa_eval_block(
    snap: &Path,
    layer: usize,
    hidden_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    rope_theta: f64,
) -> Result<Qwen35GqaEvalBlock, V2CompilerError> {
    let gqa = load_qwen35_gqa_pointer_layer(snap, layer, 0.25)?;
    if gqa.hidden_dim != hidden_dim {
        return Err(V2CompilerError::DimensionMismatch {
            context: "load_qwen35_gqa_eval_block(hidden_dim)",
            expected: hidden_dim,
            actual: gqa.hidden_dim,
        });
    }
    if gqa.num_q_heads != num_q_heads || gqa.num_kv_heads != num_kv_heads {
        return Err(V2CompilerError::InvalidConfig {
            context: "load_qwen35_gqa_eval_block",
            reason: format!(
                "expected ({num_q_heads}, {num_kv_heads}) Q/KV heads, got ({}, {})",
                gqa.num_q_heads, gqa.num_kv_heads
            ),
        });
    }
    let pfx = "model.language_model.";
    let w_o_proj = load_safetensor_matrix_2d(
        snap,
        &format!("{pfx}layers.{layer}.self_attn.o_proj.weight"),
    )?;
    let final_norm = load_qwen35_rmsnorm_scale_1p(snap, &format!("{pfx}norm.weight"))?;
    Qwen35GqaEvalBlock::try_new(gqa, w_o_proj, final_norm, rope_theta)
}

/// Selective 2D row reader (`BF16`/`F16`/`F32`) for large embedding tables (`embed_tokens.weight`),
/// validating `.safetensors` metadata via [`safetensors::tensor::Metadata`] without allocating the full vocabulary.
pub fn load_selective_bf16_rows(
    snap: &Path,
    tensor_name: &str,
    row_indices: &[usize],
) -> Result<BTreeMap<usize, Vec<f64>>, V2CompilerError> {
    let idx_path = snap.join("model.safetensors.index.json");
    let shard_path = if idx_path.exists() {
        let raw = std::fs::read_to_string(&idx_path)
            .map_err(|e| V2CompilerError::WireIntegrity(format!("read index.json: {e}")))?;
        let v: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| V2CompilerError::WireIntegrity(format!("parse index.json: {e}")))?;
        let shard = v["weight_map"][tensor_name]
            .as_str()
            .ok_or_else(|| V2CompilerError::WireIntegrity(format!("missing `{tensor_name}`")))?;
        snap.join(shard)
    } else {
        snap.join("model.safetensors")
    };

    let mut f = File::open(&shard_path)
        .map_err(|e| V2CompilerError::WireIntegrity(format!("open shard: {e}")))?;
    let mut len_b = [0u8; 8];
    f.read_exact(&mut len_b)
        .map_err(|e| V2CompilerError::WireIntegrity(format!("read hdr len: {e}")))?;
    let hlen = usize::try_from(u64::from_le_bytes(len_b))
        .map_err(|_| V2CompilerError::WireIntegrity("header length overflow".to_string()))?;
    let mut hdr_b = vec![0u8; hlen];
    f.read_exact(&mut hdr_b)
        .map_err(|e| V2CompilerError::WireIntegrity(format!("read hdr: {e}")))?;
    let metadata: Metadata = serde_json::from_slice(&hdr_b)
        .map_err(|e| V2CompilerError::WireIntegrity(format!("safetensors metadata: {e}")))?;
    let info = metadata
        .info(tensor_name)
        .ok_or_else(|| V2CompilerError::WireIntegrity(format!("missing `{tensor_name}`")))?;
    let [rows, cols] = info.shape.as_slice() else {
        return Err(V2CompilerError::WireIntegrity(format!(
            "expected 2D tensor `{tensor_name}`, got {:?}",
            info.shape
        )));
    };
    let elem_bytes = match info.dtype {
        Dtype::BF16 | Dtype::F16 => 2usize,
        Dtype::F32 => 4usize,
        other => {
            return Err(V2CompilerError::WireIntegrity(format!(
                "unsupported dtype {other:?} on `{tensor_name}`"
            )));
        }
    };
    let base_off = 8u64 + (hlen as u64) + (info.data_offsets.0 as u64);
    let mut out = BTreeMap::new();
    let mut row_bytes = vec![0u8; cols * elem_bytes];
    for &r in row_indices {
        if out.contains_key(&r) {
            continue;
        }
        if r >= *rows {
            return Err(V2CompilerError::WireIntegrity(format!(
                "row {r} out of bounds for `{tensor_name}` (rows={rows})"
            )));
        }
        let off = base_off + ((r * cols * elem_bytes) as u64);
        f.seek(SeekFrom::Start(off))
            .map_err(|e| V2CompilerError::WireIntegrity(format!("seek row {r}: {e}")))?;
        f.read_exact(&mut row_bytes)
            .map_err(|e| V2CompilerError::WireIntegrity(format!("read row {r}: {e}")))?;
        let vec_f64: Vec<f64> = match info.dtype {
            Dtype::BF16 => row_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c).to_f64())
                .collect(),
            Dtype::F16 => row_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c).to_f64())
                .collect(),
            Dtype::F32 => row_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c) as f64)
                .collect(),
            _ => unreachable!(),
        };
        out.insert(r, vec_f64);
    }
    Ok(out)
}

/// Exact norm-preserving `SO(d)` chordal rotation `h' = cos(theta)*h + ||h||*sin(theta)*v_perp`
/// where `v_perp` is orthogonal to BOTH `h` AND `q_forbidden` via 1-step joint Gram-Schmidt (`O(k*d)`).
#[must_use]
pub fn rotate_chordal_submerged(
    h: &[f64],
    raw_dir: &[f64],
    theta_rad: f64,
    q_forbidden: Option<&OrthonormalSubspace>,
) -> (Vec<f64>, Vec<f64>) {
    let r = l2_norm(h);
    let Some(h_hat) = normalize_unit_vec(h) else {
        return (h.to_vec(), vec![0.0; h.len()]);
    };
    let mut v = match q_forbidden {
        Some(q) => q.project_out(raw_dir),
        None => raw_dir.to_vec(),
    };
    let h_residual_dir = match q_forbidden {
        Some(q) => normalize_unit_vec(&q.project_out(&h_hat)),
        None => Some(h_hat),
    };
    if let Some(u_h) = h_residual_dir {
        let alpha = dot_f64(&u_h, &v);
        for (vi, &ui) in v.iter_mut().zip(&u_h) {
            *vi -= alpha * ui;
        }
    }
    if let Some(q) = q_forbidden {
        v = q.project_out(&v);
    }
    let v_perp = normalize_unit_vec(&v).unwrap_or_else(|| vec![0.0; h.len()]);
    let (s, c) = theta_rad.sin_cos();
    let mut h_new = vec![0.0; h.len()];
    let mut delta_tan = vec![0.0; h.len()];
    for i in 0..h.len() {
        delta_tan[i] = r * s * v_perp[i];
        h_new[i] = c * h[i] + delta_tan[i];
    }
    (h_new, delta_tan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    #[test]
    fn selective_bf16_rows_reads_real_safetensors_and_rejects_out_of_bounds_row() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cells: Vec<bf16> = [1.5_f32, -2.0, 0.25, 4.0, -8.0, 3.5]
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let bytes: Vec<u8> = cells.into_iter().flat_map(bf16::to_le_bytes).collect();
        let view = TensorView::new(Dtype::BF16, vec![3, 2], &bytes).expect("view");
        let buf = safetensors::serialize([("embed.weight", view)], None).expect("serialize");
        std::fs::write(dir.path().join("model.safetensors"), buf).expect("write");

        let rows = load_selective_bf16_rows(dir.path(), "embed.weight", &[2, 0, 2]).expect("rows");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[&0], vec![1.5, -2.0]);
        assert_eq!(rows[&2], vec![-8.0, 3.5]);
        assert!(load_selective_bf16_rows(dir.path(), "embed.weight", &[3]).is_err());
    }
}
