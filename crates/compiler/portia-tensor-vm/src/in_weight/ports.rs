//! Stream and verify calibrated native Qwen residual, lexical, and readout ports.
use crate::TensorVmError;
use safetensors::Dtype;
use safetensors_surgeon::{
    discover_checkpoint_shards, read_safetensors_header, Qwen35GeometryWitness,
};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub(super) fn invalid(reason: impl Into<String>) -> TensorVmError {
    TensorVmError::InvalidConfig(reason.into())
}

pub(super) fn io(path: &Path, source: std::io::Error) -> TensorVmError {
    TensorVmError::Io {
        path: path.to_owned(),
        source,
    }
}

pub(super) fn config(path: &Path) -> Result<Value, TensorVmError> {
    let file = File::open(path).map_err(|e| io(path, e))?;
    serde_json::from_reader(file).map_err(|source| TensorVmError::Json {
        context: path.display().to_string(),
        source,
    })
}

fn verify_cells(
    file: &mut File,
    path: &Path,
    start: u64,
    bytes: usize,
    name: &str,
    mut accepts: impl FnMut(usize, f32) -> bool,
) -> Result<(), TensorVmError> {
    file.seek(SeekFrom::Start(start)).map_err(|e| io(path, e))?;
    let mut buffer = [0; 16 * 1024];
    let mut cell = 0;
    let mut left = bytes;
    while left > 0 {
        let size = left.min(buffer.len());
        file.read_exact(&mut buffer[..size])
            .map_err(|e| io(path, e))?;
        for &bits in buffer[..size].as_chunks::<4>().0 {
            let got = f32::from_le_bytes(bits);
            if !got.is_finite() || !accepts(cell, got) {
                return Err(invalid(format!(
                    "uncalibrated native port {name}[{cell}]: unexpected value {got}"
                )));
            }
            cell += 1;
        }
        left -= size;
    }
    Ok(())
}

/// Verify every coordinate of the caller's declared lexical basis and readout,
/// the host norm scales, and the inert native residual writers. The source
/// checkpoint must be immutable throughout validation and patch application.
pub fn verify_calibrated_fp32_bus(
    source: &Path,
    geometry: &Qwen35GeometryWitness,
    vocab_size: usize,
    mut accepts_embedding: impl FnMut(usize, usize, f32) -> bool,
    mut accepts_unembedding: impl FnMut(usize, usize, f32) -> bool,
) -> Result<(), TensorVmError> {
    let cfg = config(&source.join("config.json"))?;
    let text = cfg.get("text_config").unwrap_or(&cfg);
    if text.get("attention_bias").and_then(Value::as_bool) == Some(true) {
        return Err(invalid(
            "biased attention output ports are unsupported by the calibrated FP32 backend",
        ));
    }
    if text.get("tie_word_embeddings").and_then(Value::as_bool) != Some(false) {
        return Err(invalid(
            "native bus requires an independent, untied lm_head",
        ));
    }
    let width = geometry.hidden_size();
    let shards = discover_checkpoint_shards(source)?;
    let mut required = BTreeSet::from([
        "lm_head.weight".to_string(),
        "model.embed_tokens.weight".into(),
        "model.norm.weight".into(),
    ]);
    for layer in 0..geometry.num_hidden_layers() {
        let prefix = format!("model.layers.{layer}");
        for suffix in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "mlp.down_proj.weight",
        ] {
            required.insert(format!("{prefix}.{suffix}"));
        }
        match geometry.layer_type(layer) {
            Some(safetensors_surgeon::Qwen35LayerType::LinearAttention) => {
                required.insert(format!("{prefix}.linear_attn.out_proj.weight"));
                required.insert(format!("{prefix}.linear_attn.norm.weight"));
            }
            Some(safetensors_surgeon::Qwen35LayerType::FullAttention) => {
                required.insert(format!("{prefix}.self_attn.o_proj.weight"));
            }
            None => return Err(invalid("missing attention layer when binding native ports")),
        }
    }
    for shard in shards.shard_filenames {
        let path = source.join(shard);
        let (base, metadata) = read_safetensors_header(&path)?;
        let mut file = File::open(&path).map_err(|e| io(&path, e))?;
        for (physical, info) in metadata.tensors() {
            let name = physical.replace("model.language_model.", "model.");
            if !required.remove(&name) {
                continue;
            }
            if info.dtype != Dtype::F32 {
                return Err(invalid(format!(
                    "native lowering requires FP32 checkpoint ports; {name} is {:?}",
                    info.dtype
                )));
            }
            let (offset, end) = info.data_offsets;
            let start = base
                .checked_add(offset as u64)
                .ok_or_else(|| invalid("native port tensor offset overflow"))?;
            let bytes = end - offset;
            if name == "model.embed_tokens.weight" || name == "lm_head.weight" {
                if info.shape != [vocab_size, width] {
                    return Err(invalid(format!(
                        "calibrated {name} shape disagrees with lexer and residual width"
                    )));
                }
                let accepts: &mut dyn FnMut(usize, usize, f32) -> bool = if name == "lm_head.weight"
                {
                    &mut accepts_unembedding
                } else {
                    &mut accepts_embedding
                };
                verify_cells(&mut file, &path, start, bytes, &name, |i, value| {
                    accepts(i / width, i % width, value)
                })?;
            } else {
                // Qwen residual RMSNorm uses (weight + 1). DeltaNet's value
                // norm instead uses the literal weight. A disabled base writer
                // preserves the certified lexical/constant/workspace axes.
                let expected = f32::from(name.ends_with(".linear_attn.norm.weight"));
                verify_cells(&mut file, &path, start, bytes, &name, |_, value| {
                    value == expected
                })?;
            }
        }
    }
    if let Some(missing) = required.first() {
        return Err(invalid(format!("missing native port tensor {missing}")));
    }
    Ok(())
}
