//! Full content identity of the native checkpoint beneath a phase-switched cartridge.
use super::{hash_record, invalid, recurrent::RecurrentHost};
use crate::error::V2CompilerError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InstalledSubstrate {
    pub base_intermediate_size: usize,
    pub files: BTreeMap<String, String>,
    /// Framed active tokenizer identity reported by the measured worker handshake.
    pub worker_tokenizer_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recurrent_host: Option<RecurrentHost>,
    pub sha256: String,
}

impl InstalledSubstrate {
    /// Identify the index and all shards actually opened by the checkpoint loader.
    /// The configured expert width on Inkling and the dense width on Qwen address
    /// different physical MLPs.
    pub fn read(dir: &Path) -> Result<Self, V2CompilerError> {
        Self::inspect(dir, None)
    }

    /// Take the already streamed shard hashes from the surgeon while the staging directory is private.
    pub fn from_staged(
        dir: &Path,
        patch: &safetensors_surgeon::PatchReceipt,
    ) -> Result<Self, V2CompilerError> {
        let hashes = patch
            .shards
            .iter()
            .map(|s| (s.filename.clone(), s.sha256.clone()))
            .collect();
        Self::inspect(dir, Some(hashes))
    }

    fn inspect(
        dir: &Path,
        shard_hashes: Option<BTreeMap<String, String>>,
    ) -> Result<Self, V2CompilerError> {
        let discovered = safetensors_surgeon::discover_checkpoint_shards(dir).map_err(invalid)?;
        let mut names = discovered.shard_filenames;
        if let Some(hashes) = &shard_hashes {
            if !names.iter().eq(hashes.keys()) {
                return Err(invalid(
                    "surgeon receipt does not cover installed checkpoint shards",
                ));
            }
        }
        names.extend(["config.json".to_owned(), "tokenizer.json".to_owned()]);
        if discovered.index_json.is_some() {
            names.insert("model.safetensors.index.json".to_owned());
        }
        for name in [
            "generation_config.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "tokenizer.model",
            "portia_model_provenance.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "chat_template.jinja",
        ] {
            if dir.join(name).try_exists().map_err(invalid)? {
                names.insert(name.to_owned());
            }
        }
        let mut files = BTreeMap::new();
        for name in names {
            if let Some(digest) = shard_hashes.as_ref().and_then(|hashes| hashes.get(&name)) {
                files.insert(name, digest.clone());
                continue;
            }
            let path = dir.join(&name);
            let mut input =
                File::open(&path).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
            let mut hash = Sha256::new();
            std::io::copy(&mut input, &mut hash).map_err(invalid)?;
            files.insert(name, format!("{:x}", hash.finalize()));
        }
        let config_bytes = std::fs::read(dir.join("config.json")).map_err(invalid)?;
        if format!("{:x}", Sha256::digest(&config_bytes)) != files["config.json"] {
            return Err(invalid(
                "checkpoint config changed during substrate inspection",
            ));
        }
        let config: serde_json::Value = serde_json::from_slice(&config_bytes).map_err(invalid)?;
        let text = config.get("text_config").unwrap_or(&config);
        let base_intermediate_size = text
            .get("moe_intermediate_size")
            .or_else(|| text.get("intermediate_size"))
            .and_then(|v| v.as_u64())
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0)
            .ok_or_else(|| invalid("installed substrate lacks physical intermediate size"))?;
        let (worker_config, worker_tokenizer_sha256) =
            crate::model_identity::compute_raw_config_and_tokenizer_digests(dir)
                .map_err(invalid)?;
        if worker_config != files["config.json"] {
            return Err(invalid(
                "installed config changed during worker identity measurement",
            ));
        }
        let recurrent_host = config
            .get("portia_recurrent_host")
            .map(|v| serde_json::from_value::<RecurrentHost>(v.clone()))
            .transpose()
            .map_err(invalid)?;
        if let Some(host) = &recurrent_host {
            host.validate()?;
        }
        let mut installed = Self {
            base_intermediate_size,
            files,
            worker_tokenizer_sha256,
            recurrent_host,
            sha256: String::new(),
        };
        installed.sha256 = installed.digest()?;
        Ok(installed)
    }

    fn digest(&self) -> Result<String, V2CompilerError> {
        if let Some(host) = &self.recurrent_host {
            host.validate()?;
            hash_record(
                b"portia.installed_substrate.recurrent.v1",
                &(
                    self.base_intermediate_size,
                    &self.files,
                    &self.worker_tokenizer_sha256,
                    &host.pin_executable_sha256,
                ),
            )
        } else {
            hash_record(
                b"portia.installed_substrate.v2",
                &(
                    self.base_intermediate_size,
                    &self.files,
                    &self.worker_tokenizer_sha256,
                ),
            )
        }
    }

    /// Check the serialized identity before using it as offline capture provenance.
    pub fn validate(&self) -> Result<(), V2CompilerError> {
        if self.base_intermediate_size == 0
            || !portia_core::provenance::is_valid_sha256_hex(&self.worker_tokenizer_sha256)
            || !self.files.contains_key("config.json")
            || !self.files.contains_key("tokenizer.json")
            || !self.files.keys().any(|n| n.ends_with(".safetensors"))
            || self
                .files
                .values()
                .any(|s| !portia_core::provenance::is_valid_sha256_hex(s))
            || self.sha256 != self.digest()?
        {
            return Err(invalid("invalid installed substrate content receipt"));
        }
        Ok(())
    }

    pub fn verify_at(&self, dir: &Path) -> Result<(), V2CompilerError> {
        if &Self::read(dir)? != self {
            return Err(invalid("installed substrate differs from bank release"));
        }
        Ok(())
    }
}
