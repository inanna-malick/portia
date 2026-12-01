//! Validated checkpoint discovery and single-tensor `f64` reader (`BF16` / `F16` / `F32`).

mod tokenizer;
pub use tokenizer::{
    read_checkpoint_tokenizer, read_checkpoint_tokenizer_value, validate_effective_tokenizer,
};

use crate::{mmap, SurgeonError};
use half::{bf16, f16};
use safetensors::{
    tensor::{Metadata, TensorInfo},
    Dtype,
};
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

/// Validated single-shard or `model.safetensors.index.json` shard topology for a checkpoint directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredCheckpointShards {
    /// Parsed `model.safetensors.index.json` when present (`None` for single-file `model.safetensors`).
    pub index_json: Option<Value>,
    /// Mapping from tensor key to validated shard basename (`empty` when `index_json.is_none()`).
    pub weight_map: BTreeMap<String, String>,
    /// Unique validated shard basenames referenced by the checkpoint (`{"model.safetensors"}` when unsharded).
    pub shard_filenames: BTreeSet<String>,
}

/// Validate that `name` is a safe single-component `.safetensors` shard filename (rejecting path
/// traversal, separators, `model.safetensors.index.json`, and auxiliary JSON/template filenames).
pub fn validate_shard_filename(name: &str) -> Result<(), SurgeonError> {
    shard_name(name)
}

/// Discover single-file (`model.safetensors`) or indexed (`model.safetensors.index.json`) shards in
/// `checkpoint_dir`, validating every `weight_map` shard basename before opening any shard file.
pub fn discover_checkpoint_shards(
    checkpoint_dir: &Path,
) -> Result<DiscoveredCheckpointShards, SurgeonError> {
    let (index_json, weight_map, shard_filenames) = discover(checkpoint_dir)?;
    Ok(DiscoveredCheckpointShards {
        index_json,
        weight_map,
        shard_filenames,
    })
}

/// Enumerate all regular `.safetensors` shard filenames present in `checkpoint_dir` in canonical
/// sorted order, validating each basename against [`validate_shard_filename`].
pub fn discover_safetensors_shards(checkpoint_dir: &Path) -> Result<Vec<String>, SurgeonError> {
    let entries = fs::read_dir(checkpoint_dir).map_err(|e| io_error(checkpoint_dir, e))?;
    let mut shards = BTreeSet::new();
    for entry in entries {
        let entry = entry.map_err(|e| io_error(checkpoint_dir, e))?;
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if !name.ends_with(".safetensors") {
            continue;
        }
        if entry.path().is_file() {
            shard_name(&name)?;
            shards.insert(name);
        }
    }
    Ok(shards.into_iter().collect())
}

/// Read and validate only the `.safetensors` JSON header of `shard_path` (`<= 100 MB`, exact file
/// payload coverage, zero tensor payload allocation), returning `(data_start_offset, metadata)`.
pub fn read_safetensors_header(shard_path: &Path) -> Result<(u64, Metadata), SurgeonError> {
    regular_file(shard_path)?;
    mmap::read_metadata(shard_path)
}

/// Read and validate only the `.safetensors` JSON header of `shard_path`, returning
/// `(data_start_offset, raw_header_json_bytes)` for deterministic cryptographic provenance hashing.
pub fn read_safetensors_header_bytes(shard_path: &Path) -> Result<(u64, Vec<u8>), SurgeonError> {
    regular_file(shard_path)?;
    let (data_start, raw_header, _metadata) = mmap::read_metadata_with_raw_header(shard_path)?;
    Ok((data_start, raw_header))
}

/// Load and cross-validate all tensor header entries across every shard in `checkpoint_dir`
/// without reading tensor payload bytes.
pub fn load_checkpoint_headers(
    checkpoint_dir: &Path,
) -> Result<BTreeMap<String, TensorInfo>, SurgeonError> {
    let (index, weight_map, shard_names) = discover(checkpoint_dir)?;
    let mut all_tensors = BTreeMap::new();
    let mut owners = BTreeMap::new();
    for filename in shard_names {
        let path = checkpoint_dir.join(&filename);
        regular_file(&path)?;
        let (_, metadata) = mmap::read_metadata(&path)?;
        for (name, info) in metadata.tensors() {
            if owners.insert(name.clone(), filename.clone()).is_some() {
                return Err(SurgeonError::SafetensorsFormat {
                    path,
                    message: format!("tensor {name:?} appears in multiple shards"),
                });
            }
            all_tensors.insert(name, info.clone());
        }
    }
    if index.is_some() && owners != weight_map {
        return Err(SurgeonError::SafetensorsFormat {
            path: checkpoint_dir.join(INDEX),
            message: "weight_map must exactly match all tensors and their owning shards".into(),
        });
    }
    Ok(all_tensors)
}

/// Resolve the first matching tensor name in `candidate_names` to `(shard_path, resolved_name, data_start, info)`
/// after validating shard filenames and `.safetensors` header bounds.
pub fn resolve_checkpoint_tensor_shard<S: AsRef<str>>(
    checkpoint_dir: &Path,
    candidate_names: &[S],
) -> Result<(PathBuf, String, u64, TensorInfo), SurgeonError> {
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
        .find_map(|name| metadata.info(name).map(|inf| (name.to_owned(), inf.clone())))
        .ok_or(SurgeonError::MissingTensor { name: primary })?;
    Ok((shard_path, resolved_name, data_start, info))
}

/// Read the first matching candidate tensor (`BF16`, `F16`, or `F32`) from a single-file or sharded
/// `.safetensors` directory after full shard-filename, header, offset, shape, and finiteness checks.
pub fn read_checkpoint_tensor_f64<S: AsRef<str>>(
    checkpoint_dir: &Path,
    candidate_names: &[S],
) -> Result<(Vec<usize>, Vec<f64>), SurgeonError> {
    let (shard_path, resolved_name, data_start, info) =
        resolve_checkpoint_tensor_shard(checkpoint_dir, candidate_names)?;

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
                name: resolved_name,
                dtype,
            });
        }
    };
    if let Some(idx) = elems.iter().position(|v| !v.is_finite()) {
        let (row, col) = crate::tensor::flat_index_to_row_col(&info.shape, idx);
        return Err(SurgeonError::NonFiniteResult {
            name: resolved_name,
            row,
            col,
        });
    }
    Ok((info.shape, elems))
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
