//! Local HF snapshot provenance & 3-way compatibility checks (`capture <-> cartridge <-> runtime`).
//! Validates `config.json`, weight metadata + 64 KiB head/tail shard samples, and tokenizer files.

use super::{resolve_model_family, ModelIdentityError};
use anyhow::{Context, Result};
use portia_core::{
    ArtifactProvenanceRecord, CheckpointCompatibilityKey, ComputeDtype, ProvenanceError,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const SHARD_SAMPLE_WINDOW_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeProvenance {
    pub requested_model: String,
    pub resolved_model_family: Option<String>,
    pub cartridge_model_family: Option<String>,
    pub cartridge_sha256: Option<String>,
    pub cartridge_path: Option<String>,
    pub model_mismatch_override: bool,
    pub cartridge_mounted: bool,
    pub actual_model_loaded: bool,
    pub checkpoint_revision: Option<String>,
    pub resolved_model_path: Option<String>,
    pub device: Option<String>,
    pub dtype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compatibility_key: Option<Box<CheckpointCompatibilityKey>>,
}

#[derive(Debug, thiserror::Error)]
pub enum SnapshotProvenanceError {
    #[error("checkpoint snapshot directory does not exist: {0}")]
    MissingSnapshotDir(PathBuf),
    #[error("missing required checkpoint config.json in {0}")]
    MissingConfigJson(PathBuf),
    #[error("missing required weight metadata (model.safetensors.index.json or model.safetensors) in {0}")]
    MissingWeightMetadata(PathBuf),
    #[error("invalid model.safetensors.index.json at {path}: {detail}")]
    InvalidWeightIndex { path: PathBuf, detail: String },
    #[error("missing safetensors weight shard {shard:?} referenced by {index_path}")]
    MissingWeightShard { index_path: PathBuf, shard: String },
    #[error("missing required tokenizer metadata (tokenizer.json or tokenizer_config.json) in {0}")]
    MissingTokenizerMetadata(PathBuf),
    #[error("malformed safetensors shard at {path}: {detail}")]
    InvalidSafetensorsHeader { path: PathBuf, detail: String },
    #[error("capture <-> cartridge compatibility failure: {0}")]
    CaptureCartridgeMismatch(#[source] ProvenanceError),
    #[error("cartridge <-> runtime compatibility failure: {0}")]
    CartridgeRuntimeMismatch(#[source] ProvenanceError),
    #[error("capture <-> runtime compatibility failure: {0}")]
    CaptureRuntimeMismatch(#[source] ProvenanceError),
    #[error("cartridge checkpoint_revision {cartridge_rev:?} mismatches runtime snapshot revision {runtime_rev:?} at {path}")]
    CartridgeRevisionMismatch {
        runtime_rev: String,
        cartridge_rev: String,
        path: String,
    },
}

/// Optional provenance attestation fields layered alongside [`WireCartridgeManifestJson`].
#[derive(Deserialize)]
struct CartridgeCompatibilityEnvelope {
    #[serde(default)]
    provenance_record: Option<ArtifactProvenanceRecord>,
}

fn infer_snapshot_revision(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let parent = path.parent()?.file_name()?.to_str()?;
    (parent == "snapshots" && name.len() == 40 && name.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| name.to_ascii_lowercase())
}

pub fn inspect_runtime_provenance(
    model: &str,
    cartridge: &Path,
    options: &super::WorkerLaunchOptions,
) -> Result<RuntimeProvenance> {
    let family = resolve_model_family(model, options.model_family.as_deref())?;
    let model_path = Path::new(model);
    let local_revision = infer_snapshot_revision(model_path);
    let compat_res = model_path.is_dir().then(|| {
        compute_snapshot_compatibility_key(model_path, family.as_deref(), ComputeDtype::Bfloat16, None)
    });
    let mut result = RuntimeProvenance {
        requested_model: model.to_string(),
        resolved_model_family: family.clone(),
        model_mismatch_override: options.allow_cartridge_model_mismatch,
        checkpoint_revision: local_revision.clone(),
        resolved_model_path: model_path.is_dir().then(|| model.to_string()),
        ..Default::default()
    };
    if crate::worker::is_unpatched_base_cartridge_sentinel(cartridge) {
        result.compatibility_key = compat_res.and_then(Result::ok).map(Box::new);
        return Ok(result);
    }
    let bytes = std::fs::read(cartridge)
        .with_context(|| format!("reading cartridge {}", cartridge.display()))?;
    let raw_str = std::str::from_utf8(&bytes)
        .with_context(|| format!("cartridge {} is not valid UTF-8", cartridge.display()))?;
    let manifest = portia_compiler::wire::WireCartridgeManifestJson::from_json_str(raw_str)
        .with_context(|| format!("invalid cartridge manifest at {}", cartridge.display()))?;
    let probe: CartridgeCompatibilityEnvelope = serde_json::from_slice(&bytes).map_err(|e| {
        portia_compiler::error::V2CompilerError::WireIntegrity(format!(
            "Failed to deserialize cartridge provenance envelope at {}: {e}",
            cartridge.display()
        ))
    })?;
    let has_compat_attestation =
        probe.provenance_record.is_some() || manifest.checkpoint_compatibility.is_some();
    result.compatibility_key = match compat_res {
        Some(Ok(key)) => Some(Box::new(key)),
        Some(Err(err)) if !options.allow_cartridge_model_mismatch && has_compat_attestation => {
            return Err(err);
        }
        Some(Err(err))
            if !options.allow_cartridge_model_mismatch
                && matches!(
                    err.downcast_ref::<SnapshotProvenanceError>(),
                    Some(
                        SnapshotProvenanceError::InvalidSafetensorsHeader { .. }
                            | SnapshotProvenanceError::InvalidWeightIndex { .. }
                            | SnapshotProvenanceError::MissingWeightShard { .. }
                    )
                ) =>
        {
            return Err(err);
        }
        Some(Err(_)) | None => None,
    };
    let artifact_family = manifest.model_family()?.map(str::to_string);
    if !options.allow_cartridge_model_mismatch {
        if family.is_none() {
            return Err(ModelIdentityError::UnknownModelFamily { model: model.into() }.into());
        }
        if artifact_family != family {
            return Err(ModelIdentityError::CartridgeModelMismatch {
                requested: family,
                cartridge: artifact_family,
                path: cartridge.display().to_string(),
            }
            .into());
        }
        if let (Some(runtime_rev), Some(cart_rev)) = (
            local_revision.as_deref(),
            manifest.header.as_ref().and_then(|h| h.checkpoint_revision.as_deref()),
        ) {
            if !cart_rev.trim().is_empty() && !runtime_rev.eq_ignore_ascii_case(cart_rev.trim()) {
                return Err(SnapshotProvenanceError::CartridgeRevisionMismatch {
                    runtime_rev: runtime_rev.to_string(),
                    cartridge_rev: cart_rev.to_string(),
                    path: cartridge.display().to_string(),
                }
                .into());
            }
        }
        if let Some(runtime_key) = result.compatibility_key.as_deref() {
            if let Some(record) = &probe.provenance_record {
                let cart_key = record.attestation().require_compatibility().map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)?;
                cart_key.verify_compatible_with(runtime_key).map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)?;
            } else if let Some(cart_key) = &manifest.checkpoint_compatibility {
                cart_key.verify_compatible_with(runtime_key).map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)?;
            }
        }
    }
    result.cartridge_path = Some(cartridge.display().to_string());
    result.cartridge_sha256 = Some(format!("{:x}", Sha256::digest(&bytes)));
    result.cartridge_model_family = artifact_family;
    Ok(result)
}

fn read_validated_safetensors_header_bytes(path: &Path) -> Result<(u64, Vec<u8>)> {
    let f = File::open(path).with_context(|| format!("opening safetensors shard {}", path.display()))?;
    // SAFETY: local checkpoint shard opened read-only for metadata validation before model load.
    let mmap = unsafe { memmap2::MmapOptions::new().map(&f) }
        .with_context(|| format!("mapping safetensors shard {}", path.display()))?;
    let (header_size, _metadata) = safetensors::SafeTensors::read_metadata(&mmap).map_err(|e| {
        SnapshotProvenanceError::InvalidSafetensorsHeader { path: path.to_path_buf(), detail: e.to_string() }
    })?;
    Ok((8 + header_size as u64, mmap[8..8 + header_size].to_vec()))
}

pub(crate) fn hash_safetensors_payload_window(hasher: &mut Sha256, shard_name: &str, path: &Path) -> Result<()> {
    let (payload_offset, hdr) = read_validated_safetensors_header_bytes(path)?;
    let mut f = File::open(path).with_context(|| format!("opening safetensors shard {}", path.display()))?;
    let file_len = f.metadata()?.len();
    let sample_len = file_len.saturating_sub(payload_offset).min(SHARD_SAMPLE_WINDOW_BYTES as u64) as usize;
    let (mut head_buf, mut tail_buf) = (vec![0u8; sample_len], vec![0u8; sample_len]);
    f.seek(SeekFrom::Start(payload_offset))?;
    f.read_exact(&mut head_buf)?;
    f.seek(SeekFrom::Start(file_len.saturating_sub(sample_len as u64)))?;
    f.read_exact(&mut tail_buf)?;
    hasher.update(b"\0shard_sample\0");
    hasher.update(shard_name.as_bytes());
    hasher.update(b"\0");
    hasher.update(file_len.to_le_bytes());
    hasher.update(&hdr);
    hasher.update(&head_buf);
    hasher.update(&tail_buf);
    Ok(())
}

/// Compute [`CheckpointCompatibilityKey`] from a local HF snapshot directory (`< 1 ms` bounded I/O).
pub fn compute_snapshot_compatibility_key(
    snapshot_dir: &Path,
    explicit_family: Option<&str>,
    compute_dtype: ComputeDtype,
    git_tree_digest: Option<String>,
) -> Result<CheckpointCompatibilityKey> {
    if !snapshot_dir.is_dir() {
        return Err(SnapshotProvenanceError::MissingSnapshotDir(snapshot_dir.to_path_buf()).into());
    }
    let config_path = snapshot_dir.join("config.json");
    if !config_path.is_file() {
        return Err(SnapshotProvenanceError::MissingConfigJson(snapshot_dir.to_path_buf()).into());
    }
    let snapshot_str = snapshot_dir.to_string_lossy();
    let canonical_family = resolve_model_family(&snapshot_str, explicit_family)?
        .ok_or_else(|| ModelIdentityError::UnknownModelFamily { model: snapshot_str.into_owned() })?;

    let mut cfg_hasher = Sha256::new();
    cfg_hasher.update(b"config.json\0");
    cfg_hasher.update(std::fs::read(&config_path)?);

    let (index_path, single_shard) = (snapshot_dir.join("model.safetensors.index.json"), snapshot_dir.join("model.safetensors"));
    let mut required_shards = std::collections::BTreeSet::new();
    if index_path.is_file() {
        let index_bytes = std::fs::read(&index_path)?;
        let index_val: serde_json::Value = serde_json::from_slice(&index_bytes).map_err(|e| {
            SnapshotProvenanceError::InvalidWeightIndex {
                path: index_path.clone(),
                detail: e.to_string(),
            }
        })?;
        let weight_map = index_val
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
            .filter(|m| !m.is_empty())
            .ok_or_else(|| SnapshotProvenanceError::InvalidWeightIndex {
                path: index_path.clone(),
                detail: "missing or empty weight_map object".into(),
            })?;
        for shard_val in weight_map.values() {
            let shard_str = shard_val.as_str().ok_or_else(|| {
                SnapshotProvenanceError::InvalidWeightIndex {
                    path: index_path.clone(),
                    detail: "weight_map entry is not a string".into(),
                }
            })?;
            if shard_str.is_empty()
                || shard_str.contains('/')
                || shard_str.contains('\\')
                || shard_str == ".."
                || shard_str == "."
            {
                return Err(SnapshotProvenanceError::InvalidWeightIndex {
                    path: index_path.clone(),
                    detail: format!("unsafe shard filename {shard_str:?}"),
                }
                .into());
            }
            if !snapshot_dir.join(shard_str).is_file() {
                return Err(SnapshotProvenanceError::MissingWeightShard {
                    index_path: index_path.clone(),
                    shard: shard_str.to_string(),
                }
                .into());
            }
            required_shards.insert(shard_str.to_string());
        }
        cfg_hasher.update(b"\0model.safetensors.index.json\0");
        cfg_hasher.update(index_bytes);
    } else if single_shard.is_file() {
        cfg_hasher.update(b"\0model.safetensors:header\0");
        cfg_hasher.update(read_validated_safetensors_header_bytes(&single_shard)?.1);
    } else {
        return Err(SnapshotProvenanceError::MissingWeightMetadata(snapshot_dir.to_path_buf()).into());
    }

    let mut shard_names: Vec<String> = std::fs::read_dir(snapshot_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .filter_map(|e| e.file_name().into_string().ok().filter(|n| n.ends_with(".safetensors")))
        .collect();
    for req in required_shards {
        if !shard_names.contains(&req) {
            shard_names.push(req);
        }
    }
    shard_names.sort();
    for shard_name in &shard_names {
        hash_safetensors_payload_window(&mut cfg_hasher, shard_name, &snapshot_dir.join(shard_name))?;
    }
    let checkpoint_config_sha256 = format!("{:x}", cfg_hasher.finalize());

    let mut tok_hasher = Sha256::new();
    let mut found_tok = false;
    for name in ["tokenizer.json", "tokenizer_config.json"] {
        let p = snapshot_dir.join(name);
        if p.is_file() {
            found_tok = true;
            tok_hasher.update(name.as_bytes());
            tok_hasher.update(b"\0");
            tok_hasher.update(std::fs::read(&p)?);
            tok_hasher.update(b"\0");
        }
    }
    if !found_tok {
        return Err(SnapshotProvenanceError::MissingTokenizerMetadata(snapshot_dir.to_path_buf()).into());
    }
    Ok(CheckpointCompatibilityKey::new(
        canonical_family,
        &checkpoint_config_sha256,
        &format!("{:x}", tok_hasher.finalize()),
        compute_dtype,
        git_tree_digest,
    )?)
}

pub fn verify_capture_cartridge_runtime_compatibility(
    capture: &CheckpointCompatibilityKey,
    cartridge: &CheckpointCompatibilityKey,
    runtime: &CheckpointCompatibilityKey,
) -> Result<(), SnapshotProvenanceError> {
    capture.verify_compatible_with(cartridge).map_err(SnapshotProvenanceError::CaptureCartridgeMismatch)?;
    cartridge.verify_compatible_with(runtime).map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)?;
    capture.verify_compatible_with(runtime).map_err(SnapshotProvenanceError::CaptureRuntimeMismatch)
}

pub fn verify_provenance_records_compatible(
    capture: &ArtifactProvenanceRecord,
    cartridge: &ArtifactProvenanceRecord,
    runtime: &CheckpointCompatibilityKey,
) -> Result<(), anyhow::Error> {
    Ok(verify_capture_cartridge_runtime_compatibility(
        capture.attestation().require_compatibility()?,
        cartridge.attestation().require_compatibility()?,
        runtime,
    )?)
}

#[cfg(test)]
#[path = "provenance_tests.rs"]
mod tests;
