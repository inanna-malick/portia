//! Runtime identity and snapshot compatibility checks.

use super::{ModelIdentityError, INKLING_2_MINI_MODEL_ID};
use anyhow::Result;
use portia_core::{
    ArtifactProvenanceRecord, CheckpointCompatibilityKey, MeasuredWorkerHello, ModelFamily,
    ProvenanceError,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub use super::shard_hash::{
    compute_raw_config_and_tokenizer_digests, compute_snapshot_compatibility_key,
};

#[must_use]
pub fn is_qwen3_dense_model_type(raw: &str) -> bool {
    raw.trim().eq_ignore_ascii_case("qwen3")
}

#[must_use]
pub fn is_qwen35_hybrid_model_type(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text"
    )
}

/// Return `true` when `model_type` denotes an `Inkling-2-Mini` / `Inkling2Loop` architecture
/// (`"inkling2"`, `"inkling2_loop"`, or `"inkling2_loop_text"`).
#[must_use]
pub fn is_inkling2_model_type(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "inkling2" | "inkling2_loop" | "inkling2_loop_text"
    )
}

/// Map known `config.json` `model_type` tags onto canonical HuggingFace family identifiers when unambiguous.
#[must_use]
pub fn canonical_family_for_model_type(raw: &str) -> Option<&'static str> {
    is_inkling2_model_type(raw).then_some(INKLING_2_MINI_MODEL_ID)
}

pub fn extract_raw_config_model_types(raw: &serde_json::Value) -> Vec<String> {
    let mut out = Vec::new();
    for val in [
        raw.get("model_type"),
        raw.get("text_config").and_then(|tc| tc.get("model_type")),
    ]
    .into_iter()
    .flatten()
    {
        if let Some(mt) = val.as_str().map(str::trim).filter(|s| !s.is_empty()) {
            let s = mt.to_string();
            if !out.contains(&s) {
                out.push(s);
            }
        }
    }
    out
}

pub fn verify_config_model_type_compatible_with_family(
    model_type: &str,
    canonical_family: &ModelFamily,
) -> Result<()> {
    if is_inkling2_model_type(model_type) {
        if !canonical_family.is_inkling() {
            return Err(ModelIdentityError::ModelFamilyConflict {
                declared: canonical_family.to_string(),
                discovered: INKLING_2_MINI_MODEL_ID.to_string(),
            }
            .into());
        }
    } else if is_qwen3_dense_model_type(model_type) {
        if matches!(
            canonical_family,
            ModelFamily::Qwen3_5 { .. } | ModelFamily::Inkling2Mini
        ) {
            return Err(ModelIdentityError::ModelFamilyConflict {
                declared: canonical_family.to_string(),
                discovered: format!("model_type={model_type}"),
            }
            .into());
        }
    } else if is_qwen35_hybrid_model_type(model_type)
        && matches!(
            canonical_family,
            ModelFamily::Qwen3 { .. } | ModelFamily::Inkling2Mini
        )
    {
        return Err(ModelIdentityError::ModelFamilyConflict {
            declared: canonical_family.to_string(),
            discovered: format!("model_type={model_type}"),
        }
        .into());
    }
    Ok(())
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeProvenance {
    pub requested_model: String,
    #[serde(deserialize_with = "deserialize_family_hint")]
    pub resolved_model_family: Option<ModelFamily>,
    #[serde(deserialize_with = "deserialize_family_hint")]
    pub cartridge_model_family: Option<ModelFamily>,
    pub cartridge_sha256: Option<String>,
    pub cartridge_path: Option<String>,
    pub model_mismatch_override: bool,
    pub cartridge_mounted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bank_release: Option<Box<crate::wire::deployment::DynamicBankRelease>>,
    pub actual_model_loaded: bool,
    pub checkpoint_revision: Option<String>,
    /// SHA-256 of the loaded HF backend tokenizer's exact serialized UTF-8 bytes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_tokenizer_sha256: Option<String>,
    /// Physical ChatML controls from the loaded backend tokenizer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qwen_thinking_tokens: Option<portia_core::bpe::QwenThinkingTokens>,
    pub resolved_model_path: Option<String>,
    pub device: Option<String>,
    pub dtype: Option<String>,
    /// Digest of the worker's numerical implementation and effective hardware profile.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_numerical_backend_sha256")]
    pub numerical_backend_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compatibility_key: Option<Box<CheckpointCompatibilityKey>>,
    #[serde(
        default,
        alias = "measured_witness",
        skip_serializing_if = "Option::is_none"
    )]
    pub measured_hello: Option<MeasuredWorkerHello>,
}

/// Older workers echoed a local path or opaque launch label in optional identity fields.
/// Preserve missing identity while still rejecting malformed explicit repository declarations.
fn deserialize_family_hint<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<ModelFamily>, D::Error> {
    let raw = Option::<String>::deserialize(d)?;
    super::parse_recorded_model_family(raw.as_deref()).map_err(serde::de::Error::custom)
}

fn deserialize_numerical_backend_sha256<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<String>, D::Error> {
    let digest = Option::<String>::deserialize(d)?;
    if digest.as_deref().is_some_and(|value| !portia_core::provenance::is_valid_sha256_hex(value)) {
        return Err(serde::de::Error::custom("invalid numerical backend SHA-256"));
    }
    Ok(digest)
}

impl RuntimeProvenance {
    fn family_candidates(&self) -> impl Iterator<Item = ModelFamily> + '_ {
        let resolved_path = self.resolved_model_path.as_deref();
        let requested = self.requested_model.as_str();
        let hints = [
            self.measured_hello.as_ref().map(|h| h.canonical_model_family.as_str()),
            (Some(requested) != resolved_path).then_some(requested),
        ];
        self.resolved_model_family
            .clone()
            .into_iter()
            .chain(hints.into_iter().flatten().filter_map(|hint| {
                super::family_from_hint(hint).ok().flatten()
            }))
            .chain(resolved_path.into_iter().filter_map(|path| {
                if portia_core::ModelSourceSpec::looks_like_filesystem_path(path) {
                    super::family_from_hint(path).ok().flatten()
                } else {
                    // A two-component local path has the same spelling as a custom repo ID.
                    ModelFamily::parse_flexible(path)
                        .ok()
                        .filter(|family| !matches!(family, ModelFamily::CustomRepo(_)))
                }
            }))
    }

    /// Resolve the checkpoint identity, including custom repositories, before consulting launch hints.
    #[must_use]
    pub fn model_family(&self) -> Option<ModelFamily> {
        self.family_candidates().next()
    }

    /// A custom repository can still carry a known protocol through a measured hello or snapshot hint.
    #[must_use]
    pub fn protocol_family(&self) -> Option<ModelFamily> {
        self.family_candidates()
            .find(|family| !matches!(family, ModelFamily::CustomRepo(_)))
    }

    /// Legacy worker reports select controls through their catalog family.
    #[must_use]
    pub fn qwen_thinking_tokens(&self) -> portia_core::bpe::QwenThinkingTokens {
        self.qwen_thinking_tokens.unwrap_or_else(|| {
            portia_core::bpe::QwenThinkingTokens::for_family(self.protocol_family().as_ref())
        })
    }

    /// The Qwen wire is independent of the resolved checkpoint tuning.
    #[must_use]
    pub const fn qwen_turn_wire_style(&self) -> portia_core::QwenTurnWireStyle {
        portia_core::QwenTurnWireStyle::PostThinkDirect
    }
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
    #[error(
        "missing required tokenizer metadata (tokenizer.json or tokenizer_config.json) in {0}"
    )]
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

pub fn verify_capture_cartridge_runtime_compatibility(
    capture: &CheckpointCompatibilityKey,
    cartridge: &CheckpointCompatibilityKey,
    runtime: &CheckpointCompatibilityKey,
) -> Result<(), SnapshotProvenanceError> {
    capture
        .verify_compatible_with(cartridge)
        .map_err(SnapshotProvenanceError::CaptureCartridgeMismatch)?;
    cartridge
        .verify_compatible_with(runtime)
        .map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)?;
    capture
        .verify_compatible_with(runtime)
        .map_err(SnapshotProvenanceError::CaptureRuntimeMismatch)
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

pub use super::inspect::{inspect_cartridge, inspect_runtime_provenance, verify_measured_worker_hello, InspectedCartridge};
