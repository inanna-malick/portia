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
    #[serde(default)]
    checkpoint_compatibility: Option<CheckpointCompatibilityKey>,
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
    let local_compat = model_path.is_dir().then(|| {
        compute_snapshot_compatibility_key(model_path, family.as_deref(), ComputeDtype::Bfloat16, None)
            .ok()
            .map(Box::new)
    }).flatten();
    let mut result = RuntimeProvenance {
        requested_model: model.to_string(),
        resolved_model_family: family.clone(),
        model_mismatch_override: options.allow_cartridge_model_mismatch,
        checkpoint_revision: local_revision.clone(),
        resolved_model_path: model_path.is_dir().then(|| model.to_string()),
        compatibility_key: local_compat,
        ..Default::default()
    };
    if crate::worker::is_unpatched_base_cartridge_sentinel(cartridge) {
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
            } else if let Some(cart_key) = &probe.checkpoint_compatibility {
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

fn hash_safetensors_payload_window(hasher: &mut Sha256, shard_name: &str, path: &Path) -> Result<()> {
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
    if index_path.is_file() {
        cfg_hasher.update(b"\0model.safetensors.index.json\0");
        cfg_hasher.update(std::fs::read(&index_path)?);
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
mod tests {
    use super::*;

    fn write_snapshot_fixture(dir: &Path, payload_byte: u8, tok_body: &str) {
        std::fs::write(dir.join("config.json"), r#"{"_name_or_path":"Qwen/Qwen3.5-0.8B"}"#).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok_body).unwrap();
        let hdr = br#"{"lm_head.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
        let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(hdr);
        bytes.extend_from_slice(&[payload_byte; 8]);
        std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
    }

    #[test]
    fn snapshot_key_detects_in_place_weight_mutation_and_runtime_cartridge_drift() {
        let dir_a = tempfile::tempdir().unwrap();
        assert!(compute_snapshot_compatibility_key(dir_a.path(), None, ComputeDtype::Bfloat16, None).is_err());
        write_snapshot_fixture(dir_a.path(), 0x3f, r#"{"version":"1.0"}"#);
        let key_a = compute_snapshot_compatibility_key(dir_a.path(), None, ComputeDtype::Bfloat16, None).unwrap();
        write_snapshot_fixture(dir_a.path(), 0x40, r#"{"version":"1.0"}"#);
        let key_mut = compute_snapshot_compatibility_key(dir_a.path(), None, ComputeDtype::Bfloat16, None).unwrap();
        assert_ne!(key_a.checkpoint_config_sha256(), key_mut.checkpoint_config_sha256());

        let (cart_ok, cart_stale) = (dir_a.path().join("ok.json"), dir_a.path().join("stale.json"));
        std::fs::write(&cart_ok, serde_json::json!({"model_id":"Qwen/Qwen3.5-0.8B","widened_slots":4,"banks":{},"checkpoint_compatibility":key_mut}).to_string()).unwrap();
        std::fs::write(&cart_stale, serde_json::json!({"model_id":"Qwen/Qwen3.5-0.8B","widened_slots":4,"banks":{},"checkpoint_compatibility":key_a}).to_string()).unwrap();
        let prov = inspect_runtime_provenance(dir_a.path().to_str().unwrap(), &cart_ok, &super::super::WorkerLaunchOptions::default()).unwrap();
        assert_eq!(prov.compatibility_key.as_deref(), Some(&key_mut));
        assert!(inspect_runtime_provenance(dir_a.path().to_str().unwrap(), &cart_stale, &super::super::WorkerLaunchOptions::default()).is_err());

        let cart_bad = dir_a.path().join("bad_manifest.json");
        std::fs::write(&cart_bad, r#"{"model_id":"Qwen/Qwen3.5-0.8B","widened_slots":0,"banks":{}}"#).unwrap();
        assert!(inspect_runtime_provenance(dir_a.path().to_str().unwrap(), &cart_bad, &super::super::WorkerLaunchOptions::default()).is_err());
    }

    #[test]
    fn indexed_shard_key_detects_swapped_tensor_header_offsets_with_identical_payload_bytes() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"_name_or_path":"Qwen/Qwen3.5-0.8B"}"#).unwrap();
        std::fs::write(dir.path().join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
        std::fs::write(dir.path().join("model.safetensors.index.json"), r#"{"weight_map":{"a":"s1.safetensors","b":"s1.safetensors"}}"#).unwrap();
        let write_shard = |hdr: &[u8]| {
            let mut buf = (hdr.len() as u64).to_le_bytes().to_vec();
            buf.extend_from_slice(hdr);
            buf.extend_from_slice(&[0x11; 16]);
            std::fs::write(dir.path().join("s1.safetensors"), buf).unwrap();
        };
        write_shard(br#"{"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[2,2],"data_offsets":[8,16]}}"#);
        let k1 = compute_snapshot_compatibility_key(dir.path(), None, ComputeDtype::Bfloat16, None).unwrap();
        write_shard(br#"{"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[8,16]},"b":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#);
        let k2 = compute_snapshot_compatibility_key(dir.path(), None, ComputeDtype::Bfloat16, None).unwrap();
        assert_ne!(k1.checkpoint_config_sha256(), k2.checkpoint_config_sha256());
    }
}
