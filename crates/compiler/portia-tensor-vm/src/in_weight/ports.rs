//! Stream and verify calibrated native Qwen residual, lexical, and readout ports.
use crate::TensorVmError;
use safetensors::Dtype;
use safetensors_surgeon::{
    discover_checkpoint_shards, read_safetensors_header, Qwen35GeometryWitness,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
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
    visit_cells(file, path, name, start, bytes, Dtype::F32, |i, value| {
        if accepts(i, value) {
            Ok(())
        } else {
            Err(invalid(format!(
                "uncalibrated native port {name}[{i}]: unexpected value {value}"
            )))
        }
    })
}

fn visit_cells(
    file: &mut File,
    path: &Path,
    name: &str,
    start: u64,
    bytes: usize,
    dtype: Dtype,
    mut visit: impl FnMut(usize, f32) -> Result<(), TensorVmError>,
) -> Result<(), TensorVmError> {
    let stride = if dtype == Dtype::F32 {
        4
    } else if dtype == Dtype::BF16 {
        2
    } else {
        return Err(invalid(format!(
            "unsupported native port dtype {dtype:?} in {name}"
        )));
    };
    if !bytes.is_multiple_of(stride) {
        return Err(invalid("partial native port cell"));
    }
    file.seek(SeekFrom::Start(start)).map_err(|e| io(path, e))?;
    let mut buffer = [0; 16 * 1024];
    let mut cell = 0;
    let mut left = bytes;
    while left > 0 {
        let size = left.min(buffer.len());
        file.read_exact(&mut buffer[..size])
            .map_err(|e| io(path, e))?;
        for word in buffer[..size].chunks_exact(stride) {
            let value = if stride == 4 {
                f32::from_le_bytes([word[0], word[1], word[2], word[3]])
            } else {
                f32::from_bits(u32::from(u16::from_le_bytes([word[0], word[1]])) << 16)
            };
            if !value.is_finite() {
                return Err(invalid(format!("non-finite native port {name}[{cell}]")));
            }
            visit(cell, value)?;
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

/// Prove a set of token-triggered unit pulses at a stock Qwen3.5 DeltaNet input.
/// Per-token embeddings are exhaustive, including rows beyond the tokenizer vocabulary.
/// For a later host, an inert residual prefix preserves both coordinates and their RMS.
pub fn verify_token_pulse_ports(
    source: &Path,
    geometry: &Qwen35GeometryWitness,
    layer: usize,
    tokenizer_rows: usize,
    controls: &BTreeMap<usize, BTreeSet<u32>>,
) -> Result<(), TensorVmError> {
    use safetensors_surgeon::{
        load_checkpoint_headers, resolve_checkpoint_tensor_shard, Qwen35LayerType,
    };

    let width = geometry.hidden_size();
    if controls.is_empty()
        || controls.iter().any(|(wire, ids)| {
            *wire >= width || ids.is_empty() || ids.iter().any(|id| *id as usize >= tokenizer_rows)
        })
    {
        return Err(invalid(
            "invalid native token pulse wires or effective tokenizer rows",
        ));
    }
    if geometry.layer_type(layer) != Some(Qwen35LayerType::LinearAttention) {
        return Err(invalid(
            "native pulse receiver must be a Qwen3.5 DeltaNet layer",
        ));
    }
    let cfg = config(&source.join("config.json"))?;
    let cfg = cfg.get("text_config").unwrap_or(&cfg);
    let vocab = cfg["vocab_size"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|v| *v >= tokenizer_rows)
        .ok_or_else(|| invalid("invalid checkpoint vocabulary for native pulses"))?;
    let headers = load_checkpoint_headers(source)?;
    let mut embeddings = [
        "model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "model.llm.embed_tokens.weight",
    ]
    .into_iter()
    .filter(|name| headers.contains_key(*name));
    let embedding = embeddings
        .next()
        .ok_or_else(|| invalid("missing native pulse embedding tensor"))?;
    if embeddings.next().is_some() {
        return Err(invalid("ambiguous native pulse embedding tensors"));
    }
    let prefix = embedding.trim_end_matches("embed_tokens.weight");
    let visit = |name: &str, action: &mut dyn FnMut(usize, f32) -> Result<(), TensorVmError>| {
        let (path, _, base, info) = resolve_checkpoint_tensor_shard(source, &[name])?;
        let (offset, end) = info.data_offsets;
        let start = base
            .checked_add(offset as u64)
            .ok_or_else(|| invalid("native pulse tensor offset overflow"))?;
        let mut file = File::open(&path).map_err(|e| io(&path, e))?;
        visit_cells(
            &mut file,
            &path,
            name,
            start,
            end - offset,
            info.dtype,
            action,
        )
    };
    // A nonzero earlier attention or MLP output can alter the row energy even when its
    // write lies outside the control coordinates. In that case the command amplitude
    // depends on the live prefix and the embedding no longer proves a unit pulse.
    if layer > 0 && (cfg["attention_bias"] == true || cfg["mlp_bias"] == true) {
        return Err(invalid("cannot certify a biased native pulse prefix"));
    }
    for i in 0..layer {
        let attention = match geometry.layer_type(i) {
            Some(Qwen35LayerType::LinearAttention) => "linear_attn.out_proj",
            Some(Qwen35LayerType::FullAttention) => "self_attn.o_proj",
            None => return Err(invalid("missing layer in native pulse prefix")),
        };
        for writer in [attention, "mlp.down_proj"] {
            let tensor = format!("{prefix}layers.{i}.{writer}.weight");
            let info = headers
                .get(&tensor)
                .ok_or_else(|| invalid(format!("missing native pulse prefix writer {tensor}")))?;
            if info.shape.len() != 2 || info.shape[0] != width || info.shape[1] == 0 {
                return Err(invalid(format!(
                    "invalid native pulse prefix writer {tensor}"
                )));
            }
            let mut zero = |cell: usize, value| {
                if value == 0. {
                    Ok(())
                } else {
                    Err(invalid(format!(
                        "live upstream writer {tensor}[{cell}] prevents unit pulse verification"
                    )))
                }
            };
            visit(&tensor, &mut zero)?;
            let bias = format!("{prefix}layers.{i}.{writer}.bias");
            if headers.contains_key(&bias) {
                visit(&bias, &mut zero)?;
            }
        }
    }
    let norm = format!("{prefix}layers.{layer}.input_layernorm.weight");
    if headers.get(&norm).is_none_or(|t| t.shape != [width])
        || headers[embedding].shape != [vocab, width]
    {
        return Err(invalid(
            "native pulse embedding or input RMSNorm shape mismatch",
        ));
    }
    let mut gains = vec![0.; width];
    visit(&norm, &mut |i, w| {
        gains[i] = 1.0 + w;
        Ok(())
    })?;
    let dtype = headers[embedding].dtype;
    let mut row = vec![0.; width];
    visit(embedding, &mut |i, value| {
        let col = i % width;
        row[col] = value;
        if col + 1 != width {
            return Ok(());
        }
        let token = i / width;
        let mut row_rms = None;
        for (&wire, triggers) in controls {
            let active = u32::try_from(token).is_ok_and(|t| triggers.contains(&t));
            let correct = if active {
                let rms = *row_rms.get_or_insert_with(|| {
                    let sum: f64 = row.iter().map(|&x| f64::from(x).powi(2)).sum();
                    if sum > f64::from(f32::MAX) {
                        f64::INFINITY
                    } else {
                        (sum / width as f64 + f64::from(geometry.rms_norm_eps())).sqrt()
                    }
                });
                let amplitude = f64::from(row[wire]) * f64::from(gains[wire]) / rms;
                // Strict interior of the BF16 rounding interval for 1.0, leaving room
                // for the stock FP32 reduction. F32 sources use a small arithmetic tolerance.
                let tolerance = if dtype == Dtype::BF16 { 0.0019 } else { 1e-6 };
                (amplitude - 1.0).abs() < tolerance
            } else {
                row[wire] == 0.
            };
            if !correct {
                return Err(invalid(format!("unverified PinIntent pulse at layer {layer}, token {token}, residual {wire} (command={active})")));
            }
        }
        Ok(())
    })
}
