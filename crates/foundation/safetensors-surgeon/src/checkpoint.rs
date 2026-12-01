use crate::read::{discover, exists, json, regular_file, AUXILIARIES, INDEX};
use crate::{mmap, output, tensor, CheckpointPatchPlan, PatchReceipt, SurgeonError};
use safetensors::tensor::TensorInfo;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub(crate) struct Shard {
    pub filename: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub data_start: u64,
    pub tensors: BTreeMap<String, TensorInfo>,
    pub metadata: Option<BTreeMap<String, String>>,
    pub rewrite: Option<PlannedRewrite>,
}

pub(crate) struct PlannedRewrite {
    pub header_bytes: Vec<u8>,
    pub payload_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DestinationInit {
    CreateViaRename,
    PopulateExistingEmptyDir,
}

pub(crate) struct Preflight {
    pub output_dir: PathBuf,
    pub destination_init: DestinationInit,
    pub shards: Vec<Shard>,
    pub index: Option<Value>,
    pub config: Option<Value>,
    pub auxiliaries: Vec<(String, PathBuf)>,
    pub total_tensor_bytes: u64,
}

fn io_error(path: &Path, source: io::Error) -> SurgeonError {
    SurgeonError::Io {
        path: path.into(),
        source,
    }
}

fn invalid(path: &Path, message: &str) -> SurgeonError {
    io_error(path, io::Error::new(io::ErrorKind::InvalidInput, message))
}

fn format_error(path: &Path, message: impl Into<String>) -> SurgeonError {
    SurgeonError::SafetensorsFormat {
        path: path.into(),
        message: message.into(),
    }
}

fn destination_with_policy(
    input: &Path,
    output: &Path,
    allow_existing_empty: bool,
) -> Result<(PathBuf, DestinationInit), SurgeonError> {
    let init = if exists(output)? {
        if !allow_existing_empty {
            return Err(SurgeonError::DestinationAlreadyExists {
                path: output.to_path_buf(),
            });
        }
        DestinationInit::PopulateExistingEmptyDir
    } else {
        DestinationInit::CreateViaRename
    };
    let path = match init {
        DestinationInit::PopulateExistingEmptyDir => {
            let metadata = fs::symlink_metadata(output).map_err(|e| io_error(output, e))?;
            if metadata.file_type().is_symlink() || !metadata.is_dir() {
                return Err(invalid(output, "output must be a directory, not a symlink"));
            }
            if fs::read_dir(output)
                .map_err(|e| io_error(output, e))?
                .next()
                .transpose()
                .map_err(|e| io_error(output, e))?
                .is_some()
            {
                return Err(invalid(output, "output directory must be empty"));
            }
            fs::canonicalize(output).map_err(|e| io_error(output, e))?
        }
        DestinationInit::CreateViaRename => {
            let name = output
                .file_name()
                .ok_or_else(|| invalid(output, "missing output directory name"))?;
            let parent = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let parent = fs::canonicalize(parent).map_err(|e| io_error(parent, e))?;
            if !parent.is_dir() {
                return Err(invalid(&parent, "output parent must be a directory"));
            }
            parent.join(name)
        }
    };
    if path.starts_with(input) || input.starts_with(&path) {
        return Err(invalid(
            output,
            "input and output directories must be distinct and not nested",
        ));
    }
    Ok((path, init))
}

pub(crate) fn update_u64_keys(
    root: &mut serde_json::Map<String, Value>,
    keys: &[&str],
    expected_old: usize,
    new_value: usize,
    mismatch_msg: &'static str,
    missing_msg: &'static str,
) -> Result<(), SurgeonError> {
    let error = || SurgeonError::ConfigMismatch(mismatch_msg.into());
    let mut found = false;
    for &key in keys {
        if let Some(slot) = root.get_mut(key) {
            if slot.as_u64() != Some(expected_old as u64) {
                return Err(error());
            }
            *slot = new_value.into();
            found = true;
        }
    }
    if let Some(text) = root.get_mut("text_config") {
        let text = text.as_object_mut().ok_or_else(error)?;
        for &key in keys {
            if let Some(slot) = text.get_mut(key) {
                if slot.as_u64() != Some(expected_old as u64) {
                    return Err(error());
                }
                *slot = new_value.into();
                found = true;
            }
        }
    }
    if !found {
        return Err(SurgeonError::ConfigMismatch(missing_msg.into()));
    }
    Ok(())
}

fn config(input: &Path, plan: &CheckpointPatchPlan) -> Result<Option<Value>, SurgeonError> {
    if plan.config_intermediate_size.is_none()
        && plan.config_num_experts.is_none()
        && plan.qwen35.is_none()
    {
        return Ok(None);
    }
    let path = input.join("config.json");
    if !exists(&path)? {
        return Err(SurgeonError::ConfigMismatch("missing config.json".into()));
    }
    let mut value = json(&path)?;
    if let Some(layout) = &plan.qwen35 {
        // Publication reopens the source independently of lowering. Bind this read to
        // the geometry that produced the edits before applying its head-count changes.
        let source = crate::Qwen35GeometryWitness::from_config(&value)?;
        layout.update_config(source, &mut value)?;
    }
    let root = value
        .as_object_mut()
        .ok_or_else(|| SurgeonError::ConfigMismatch("config.json root must be an object".into()))?;
    if let Some(update) = &plan.config_intermediate_size {
        update_u64_keys(
            root,
            &["intermediate_size"],
            update.expected_old_size,
            update.new_size,
            "every present intermediate_size must match expected_old_size",
            "missing intermediate_size",
        )?;
    }
    if let Some(update) = &plan.config_num_experts {
        update_u64_keys(
            root,
            &["num_local_experts", "n_routed_experts"],
            update.expected_old_experts,
            update.new_experts,
            "every present num_local_experts / n_routed_experts must match expected_old_experts",
            "missing num_local_experts or n_routed_experts",
        )?;
    }
    Ok(Some(value))
}

fn validate_plan(shards: &mut [Shard], plan: &CheckpointPatchPlan) -> Result<u64, SurgeonError> {
    if let Some(layout) = &plan.qwen35 {
        layout.validate_headers(shards.iter().flat_map(|s| s.tensors.iter()))?;
    }
    let tensors: BTreeMap<_, _> = shards
        .iter()
        .flat_map(|s| s.tensors.iter().map(move |(n, t)| (n, (s, t))))
        .collect();
    for name in plan.edits.keys().chain(plan.expected_shapes.keys()) {
        if !tensors.contains_key(name) {
            return Err(SurgeonError::MissingTensor { name: name.clone() });
        }
    }
    for (name, expected) in &plan.expected_shapes {
        let shape = &tensors[name].1.shape;
        if shape.len() != 2 {
            return Err(SurgeonError::NotMatrix2D {
                name: name.clone(),
                actual: shape.clone(),
            });
        }
        if (shape[0], shape[1]) != *expected {
            return Err(SurgeonError::DimensionMismatch {
                name: name.clone(),
                expected: *expected,
                actual: (shape[0], shape[1]),
            });
        }
    }
    let mut input_total = 0u64;
    let mut output_total = 0u64;
    for shard in shards {
        let overflow = || format_error(&shard.path, "byte accounting overflow");
        let input_bytes = shard.bytes - shard.data_start;
        input_total = input_total.checked_add(input_bytes).ok_or_else(overflow)?;
        if !shard
            .tensors
            .keys()
            .any(|name| plan.edits.contains_key(name))
        {
            output_total = output_total.checked_add(input_bytes).ok_or_else(overflow)?;
            continue;
        }
        let mut offset = 0usize;
        let mut header = serde_json::Map::new();
        if let Some(metadata) = &shard.metadata {
            header.insert(
                "__metadata__".into(),
                serde_json::to_value(metadata).expect("string map"),
            );
        }
        for (name, info) in &shard.tensors {
            let mut new = match plan.edits.get(name) {
                Some(edit) => tensor::validate(name, info, edit, &shard.path)?,
                None => info.clone(),
            };
            let end = offset
                .checked_add(new.data_offsets.1 - new.data_offsets.0)
                .ok_or_else(overflow)?;
            new.data_offsets = (offset, end);
            offset = end;
            header.insert(
                name.clone(),
                serde_json::to_value(new).expect("tensor info"),
            );
        }
        let mut header_bytes = serde_json::to_vec(&header).expect("header serialization");
        let header_len = header_bytes.len().checked_add(7).ok_or_else(overflow)? / 8 * 8;
        if header_len > 100_000_000 {
            return Err(format_error(
                &shard.path,
                "output header exceeds safetensors limit",
            ));
        }
        header_bytes.resize(header_len, b' ');
        let output_bytes = (offset as u64)
            .checked_add(header_len as u64)
            .and_then(|n| n.checked_add(8))
            .ok_or_else(overflow)?;
        i64::try_from(i128::from(output_bytes) - i128::from(shard.bytes))
            .map_err(|_| overflow())?;
        output_total = output_total
            .checked_add(offset as u64)
            .ok_or_else(overflow)?;
        shard.rewrite = Some(PlannedRewrite {
            header_bytes,
            payload_bytes: offset as u64,
        });
    }
    i64::try_from(i128::from(output_total) - i128::from(input_total))
        .map_err(|_| format_error(Path::new(INDEX), "total tensor byte delta exceeds i64"))?;
    Ok(input_total)
}

pub(crate) fn preflight(
    input: &Path,
    output: &Path,
    plan: &CheckpointPatchPlan,
) -> Result<Preflight, SurgeonError> {
    preflight_with_policy(input, output, plan, true)
}

pub(crate) fn preflight_no_clobber(
    input: &Path,
    output: &Path,
    plan: &CheckpointPatchPlan,
) -> Result<Preflight, SurgeonError> {
    preflight_with_policy(input, output, plan, false)
}

fn preflight_with_policy(
    input: &Path,
    output: &Path,
    plan: &CheckpointPatchPlan,
    allow_existing_empty: bool,
) -> Result<Preflight, SurgeonError> {
    let input = fs::canonicalize(input).map_err(|e| io_error(input, e))?;
    if !input.is_dir() {
        return Err(invalid(&input, "input must be a directory"));
    }
    let (output_dir, destination_init) =
        destination_with_policy(&input, output, allow_existing_empty)?;
    let (index, weights, names) = discover(&input)?;
    let mut shards = Vec::new();
    let mut owners = BTreeMap::new();
    for filename in names {
        let path = input.join(&filename);
        let bytes = regular_file(&path)?.len();
        let (data_start, metadata) = mmap::read_metadata(&path)?;
        let tensors: BTreeMap<_, _> = metadata
            .tensors()
            .into_iter()
            .map(|(n, t)| (n, t.clone()))
            .collect();
        for name in tensors.keys() {
            if owners.insert(name.clone(), filename.clone()).is_some() {
                return Err(format_error(
                    &path,
                    format!("tensor {name:?} appears in multiple shards"),
                ));
            }
        }
        let metadata = metadata
            .metadata()
            .as_ref()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect());
        shards.push(Shard {
            filename,
            path,
            bytes,
            data_start,
            tensors,
            metadata,
            rewrite: None,
        });
    }
    if index.is_some() && owners != weights {
        return Err(format_error(
            &input.join(INDEX),
            "weight_map must exactly match all tensors and their owning shards",
        ));
    }
    let total_tensor_bytes = validate_plan(&mut shards, plan)?;
    let config = config(&input, plan)?;
    let mut auxiliaries = Vec::new();
    for name in AUXILIARIES {
        if name == "config.json" && config.is_some() {
            continue;
        }
        let path = input.join(name);
        if exists(&path)? {
            regular_file(&path)?;
            auxiliaries.push((name.into(), path));
        }
    }
    Ok(Preflight {
        output_dir,
        destination_init,
        shards,
        index,
        config,
        auxiliaries,
        total_tensor_bytes,
    })
}

pub(crate) fn apply(
    input: &Path,
    output: &Path,
    plan: &CheckpointPatchPlan,
) -> Result<PatchReceipt, SurgeonError> {
    output::apply(preflight(input, output, plan)?, plan)
}

pub(crate) fn stage_no_clobber(
    input: &Path,
    output: &Path,
    plan: &CheckpointPatchPlan,
) -> Result<output::StagedCheckpointPublication, SurgeonError> {
    output::stage(preflight_no_clobber(input, output, plan)?, plan)
}
