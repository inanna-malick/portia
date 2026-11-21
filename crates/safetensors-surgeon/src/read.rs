//! Validated checkpoint discovery and single-tensor `f64` reader (`BF16` / `F16` / `F32`).

use crate::{mmap, SurgeonError};
use half::{bf16, f16};
use safetensors::Dtype;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io;
use std::path::{Component, Path, PathBuf};

pub(crate) const INDEX: &str = "model.safetensors.index.json";
pub(crate) const AUXILIARIES: [&str; 14] = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "portia_model_provenance.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
];

fn io_error(path: &Path, source: io::Error) -> SurgeonError {
    SurgeonError::Io {
        path: path.into(),
        source,
    }
}

fn format_error(path: &Path, message: impl Into<String>) -> SurgeonError {
    SurgeonError::SafetensorsFormat {
        path: path.into(),
        message: message.into(),
    }
}

pub(crate) fn json(path: &Path) -> Result<Value, SurgeonError> {
    let bytes = fs::read(path).map_err(|e| io_error(path, e))?;
    serde_json::from_slice(&bytes).map_err(|source| SurgeonError::Json {
        path: path.into(),
        source,
    })
}

pub(crate) fn exists(path: &Path) -> Result<bool, SurgeonError> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(io_error(path, e)),
    }
}

pub(crate) fn regular_file(path: &Path) -> Result<fs::Metadata, SurgeonError> {
    let metadata = fs::metadata(path).map_err(|e| io_error(path, e))?;
    if !metadata.is_file() {
        return Err(io_error(
            path,
            io::Error::new(io::ErrorKind::InvalidInput, "expected a regular file"),
        ));
    }
    Ok(metadata)
}

pub(crate) fn shard_name(name: &str) -> Result<(), SurgeonError> {
    let mut components = Path::new(name).components();
    let basename =
        matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none();
    if !basename
        || name.contains(['/', '\\', '\0', ':'])
        || name.contains("..")
        || name == INDEX
        || AUXILIARIES.contains(&name)
    {
        return Err(SurgeonError::UnsafeShardFilename(name.into()));
    }
    Ok(())
}

pub(crate) type Discovery = (Option<Value>, BTreeMap<String, String>, BTreeSet<String>);

pub(crate) fn discover(input: &Path) -> Result<Discovery, SurgeonError> {
    let path = input.join(INDEX);
    if !exists(&path)? {
        return Ok((
            None,
            BTreeMap::new(),
            BTreeSet::from(["model.safetensors".into()]),
        ));
    }
    let mut index = json(&path)?;
    let object = index
        .as_object_mut()
        .ok_or_else(|| format_error(&path, "index must be an object"))?;
    let weights = object
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| format_error(&path, "weight_map must be an object"))?;
    let mut weight_map = BTreeMap::new();
    let mut names = BTreeSet::new();
    for (name, value) in weights {
        let filename = value
            .as_str()
            .ok_or_else(|| format_error(&path, "weight_map values must be filenames"))?;
        shard_name(filename)?;
        weight_map.insert(name.clone(), filename.to_owned());
        names.insert(filename.to_owned());
    }
    let metadata = object
        .entry("metadata")
        .or_insert_with(|| Value::Object(Default::default()));
    if !metadata.is_object() {
        return Err(format_error(&path, "index metadata must be an object"));
    }
    Ok((Some(index), weight_map, names))
}

/// Read the first matching candidate tensor (`BF16`, `F16`, or `F32`) from a single-file or sharded
/// `.safetensors` directory after full shard-filename, header, offset, shape, and finiteness checks.
pub fn read_checkpoint_tensor_f64<S: AsRef<str>>(
    checkpoint_dir: &Path,
    candidate_names: &[S],
) -> Result<(Vec<usize>, Vec<f64>), SurgeonError> {
    let primary = candidate_names.first().map_or("", S::as_ref).to_owned();
    if primary.is_empty() {
        return Err(SurgeonError::MissingTensor { name: primary });
    }
    let (index, weight_map, _) = discover(checkpoint_dir)?;
    let (shard_path, search_names): (PathBuf, Vec<&str>) = if index.is_some() {
        let (matched, shard) = candidate_names
            .iter()
            .find_map(|c| weight_map.get(c.as_ref()).map(|s| (c.as_ref(), s)))
            .ok_or_else(|| SurgeonError::MissingTensor {
                name: primary.clone(),
            })?;
        (checkpoint_dir.join(shard), vec![matched])
    } else {
        (
            checkpoint_dir.join("model.safetensors"),
            candidate_names.iter().map(S::as_ref).collect(),
        )
    };

    regular_file(&shard_path)?;
    let (data_start, metadata) = mmap::read_metadata(&shard_path)?;
    let (resolved_name, info) = search_names
        .into_iter()
        .find_map(|name| metadata.info(name).map(|inf| (name, inf)))
        .ok_or(SurgeonError::MissingTensor { name: primary })?;

    let byte_len = info
        .data_offsets
        .1
        .checked_sub(info.data_offsets.0)
        .ok_or_else(|| format_error(&shard_path, "inverted tensor data_offsets"))?;
    let start_offset = data_start
        .checked_add(
            u64::try_from(info.data_offsets.0)
                .map_err(|_| format_error(&shard_path, "tensor start offset overflows u64"))?,
        )
        .ok_or_else(|| format_error(&shard_path, "tensor absolute offset overflows u64"))?;

    let file = File::open(&shard_path).map_err(|e| io_error(&shard_path, e))?;
    let mut reader = mmap::Reader::new(&file, &shard_path)?;
    let mut raw = vec![0u8; byte_len];
    reader.read_exact(start_offset, &mut raw)?;

    let elems: Vec<f64> = match info.dtype {
        Dtype::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_bits(u16::from_le_bytes(c)).to_f64())
            .collect(),
        Dtype::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_bits(u16::from_le_bytes(c)).to_f64())
            .collect(),
        Dtype::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c) as f64)
            .collect(),
        dtype => {
            return Err(SurgeonError::UnsupportedDtype {
                name: resolved_name.to_owned(),
                dtype,
            });
        }
    };
    if let Some(idx) = elems.iter().position(|v| !v.is_finite()) {
        let (row, col) = crate::tensor::flat_index_to_row_col(&info.shape, idx);
        return Err(SurgeonError::NonFiniteResult {
            name: resolved_name.to_owned(),
            row,
            col,
        });
    }
    Ok((info.shape.clone(), elems))
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    #[test]
    fn read_2d_bf16_tensor_reports_exact_row_and_col_for_non_finite_cell() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (rows, cols) = (4usize, 8usize);
        let mut cells = vec![bf16::from_f32(1.25); rows * cols];
        cells[2 * cols + 5] = bf16::INFINITY;
        let raw_bytes: Vec<u8> = cells.into_iter().flat_map(bf16::to_le_bytes).collect();
        let view = TensorView::new(Dtype::BF16, vec![rows, cols], &raw_bytes).expect("tensor view");
        let serialized = safetensors::serialize([("proj.weight", view)], None).expect("serialize");
        fs::write(dir.path().join("model.safetensors"), serialized).expect("write shard");

        let err = read_checkpoint_tensor_f64(dir.path(), &["proj.weight"])
            .expect_err("Inf cell at (2, 5) must fail closed");
        match err {
            SurgeonError::NonFiniteResult { name, row, col } => {
                assert_eq!(name, "proj.weight");
                assert_eq!((row, col), (2, 5));
            }
            other => panic!("expected NonFiniteResult at (2, 5), got {other:?}"),
        }
    }

    #[test]
    fn auxiliaries_include_chat_template_json_processor_and_generation_config_json() {
        for aux in [
            "chat_template.jinja",
            "chat_template.json",
            "generation_config.json",
            "processor_config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
        ] {
            assert!(AUXILIARIES.contains(&aux), "{aux} must be in AUXILIARIES");
            assert!(matches!(
                shard_name(aux),
                Err(SurgeonError::UnsafeShardFilename(_))
            ));
        }
    }
}
