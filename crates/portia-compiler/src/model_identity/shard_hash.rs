//! Bounded-I/O `.safetensors` header + 64 KiB head/tail shard sampling for
//! [`CheckpointCompatibilityKey`] (`model_identity::shard_hash`).

use super::{resolve_model_family, ModelIdentityError, SnapshotProvenanceError};
use anyhow::{Context, Result};
use portia_core::{CheckpointCompatibilityKey, ComputeDtype};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const SHARD_SAMPLE_WINDOW_BYTES: usize = 64 * 1024;

fn read_validated_safetensors_header_bytes(path: &Path) -> Result<(u64, Vec<u8>)> {
    safetensors_surgeon::read_safetensors_header_bytes(path).map_err(|e| {
        SnapshotProvenanceError::InvalidSafetensorsHeader {
            path: path.to_path_buf(),
            detail: e.to_string(),
        }
        .into()
    })
}

pub(crate) fn hash_safetensors_payload_window(
    hasher: &mut Sha256,
    shard_name: &str,
    path: &Path,
) -> Result<()> {
    let (payload_offset, hdr) = read_validated_safetensors_header_bytes(path)?;
    let mut f =
        File::open(path).with_context(|| format!("opening safetensors shard {}", path.display()))?;
    let file_len = f.metadata()?.len();
    let sample_len = file_len
        .saturating_sub(payload_offset)
        .min(SHARD_SAMPLE_WINDOW_BYTES as u64) as usize;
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

/// Compute raw `config_sha256` (`sha256(config.json)`) and framed `tokenizer_sha256`
/// (`sha256` over `<filename>\0<raw_bytes>\0` for present `["tokenizer.json", "tokenizer_config.json"]`),
/// matching `MeasuredWorkerHello` (`R2-19`) byte-for-byte across Rust and Python workers.
pub fn compute_raw_config_and_tokenizer_digests(snapshot_dir: &Path) -> Result<(String, String)> {
    if !snapshot_dir.is_dir() {
        return Err(SnapshotProvenanceError::MissingSnapshotDir(snapshot_dir.to_path_buf()).into());
    }
    let config_path = snapshot_dir.join("config.json");
    if !config_path.is_file() {
        return Err(SnapshotProvenanceError::MissingConfigJson(snapshot_dir.to_path_buf()).into());
    }
    let config_bytes = std::fs::read(&config_path)?;
    let config_sha256 = format!("{:x}", Sha256::digest(&config_bytes));
    let tokenizer_sha256 = compute_framed_tokenizer_sha256(snapshot_dir)?;
    Ok((config_sha256, tokenizer_sha256))
}

fn compute_framed_tokenizer_sha256(snapshot_dir: &Path) -> Result<String> {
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
        return Err(
            SnapshotProvenanceError::MissingTokenizerMetadata(snapshot_dir.to_path_buf()).into(),
        );
    }
    Ok(format!("{:x}", tok_hasher.finalize()))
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
        .ok_or_else(|| ModelIdentityError::UnknownModelFamily {
            model: snapshot_str.into_owned(),
        })?;

    let mut cfg_hasher = Sha256::new();
    cfg_hasher.update(b"config.json\0");
    cfg_hasher.update(std::fs::read(&config_path)?);

    let (index_path, single_shard) = (
        snapshot_dir.join("model.safetensors.index.json"),
        snapshot_dir.join("model.safetensors"),
    );
    let mut required_shards = BTreeSet::new();
    if index_path.is_file() {
        let index_bytes = std::fs::read(&index_path)?;
        let discovered = safetensors_surgeon::discover_checkpoint_shards(snapshot_dir).map_err(
            |e| SnapshotProvenanceError::InvalidWeightIndex {
                path: index_path.clone(),
                detail: e.to_string(),
            },
        )?;
        if discovered.weight_map.is_empty() {
            return Err(SnapshotProvenanceError::InvalidWeightIndex {
                path: index_path.clone(),
                detail: "missing or empty weight_map object".into(),
            }
            .into());
        }
        for shard_str in &discovered.shard_filenames {
            if !snapshot_dir.join(shard_str).is_file() {
                return Err(SnapshotProvenanceError::MissingWeightShard {
                    index_path: index_path.clone(),
                    shard: shard_str.clone(),
                }
                .into());
            }
            required_shards.insert(shard_str.clone());
        }
        cfg_hasher.update(b"\0model.safetensors.index.json\0");
        cfg_hasher.update(index_bytes);
    } else if single_shard.is_file() {
        cfg_hasher.update(b"\0model.safetensors:header\0");
        cfg_hasher.update(read_validated_safetensors_header_bytes(&single_shard)?.1);
    } else {
        return Err(
            SnapshotProvenanceError::MissingWeightMetadata(snapshot_dir.to_path_buf()).into(),
        );
    }

    let mut shard_names = safetensors_surgeon::discover_safetensors_shards(snapshot_dir)?;
    for req in required_shards {
        if !shard_names.contains(&req) {
            shard_names.push(req);
        }
    }
    shard_names.sort();
    for shard_name in &shard_names {
        hash_safetensors_payload_window(
            &mut cfg_hasher,
            shard_name,
            &snapshot_dir.join(shard_name),
        )?;
    }
    let checkpoint_config_sha256 = format!("{:x}", cfg_hasher.finalize());
    let tokenizer_sha256 = compute_framed_tokenizer_sha256(snapshot_dir)?;
    Ok(CheckpointCompatibilityKey::new(
        canonical_family,
        &checkpoint_config_sha256,
        &tokenizer_sha256,
        compute_dtype,
        git_tree_digest,
    )?)
}
