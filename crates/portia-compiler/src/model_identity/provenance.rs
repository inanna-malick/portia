//! Local HF snapshot provenance & 3-way compatibility checks (`capture <-> cartridge <-> runtime`).

use super::{
    is_unpatched_base_cartridge_sentinel, normalize_model_identifier, resolve_model_family,
    ModelIdentityError,
};
use crate::numerics::checkpoint::qwen_config::{
    is_qwen35_hybrid_model_type, is_qwen3_dense_model_type, Qwen35CheckpointConfig,
    QWEN3_VOCAB_SIZE,
};
use crate::wire::{WireCartridgeManifestJson, WireSiteCartridgeManifestJson};
use anyhow::{bail, Context, Result};
use portia_core::{
    ArtifactKind, ArtifactProvenanceRecord, CheckpointCompatibilityKey, ComputeDtype,
    MeasuredWorkerHello, ModelFamily, ProvenanceError, QueryLayout, QwenScaleBand,
    RmsNormWeightConvention,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub use super::shard_hash::{
    compute_raw_config_and_tokenizer_digests, compute_snapshot_compatibility_key,
};
use super::INKLING_2_MINI_MODEL_ID;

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

pub(crate) fn extract_raw_config_model_types(raw: &serde_json::Value) -> Vec<String> {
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

pub(crate) fn verify_config_model_type_compatible_with_family(
    model_type: &str,
    canonical_family: &str,
) -> Result<()> {
    let parsed_fam = ModelFamily::parse_flexible(canonical_family).ok();
    if is_inkling2_model_type(model_type) {
        if !parsed_fam.as_ref().is_some_and(ModelFamily::is_inkling) {
            return Err(ModelIdentityError::ModelFamilyConflict {
                declared: canonical_family.to_string(),
                discovered: INKLING_2_MINI_MODEL_ID.to_string(),
            }
            .into());
        }
    } else if is_qwen3_dense_model_type(model_type) {
        if matches!(
            parsed_fam,
            Some(ModelFamily::Qwen3_5 { .. } | ModelFamily::Inkling2Mini)
        ) {
            return Err(ModelIdentityError::ModelFamilyConflict {
                declared: canonical_family.to_string(),
                discovered: format!("model_type={model_type}"),
            }
            .into());
        }
    } else if is_qwen35_hybrid_model_type(model_type)
        && matches!(
            parsed_fam,
            Some(ModelFamily::Qwen3 { .. } | ModelFamily::Inkling2Mini)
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

/// Extract canonical model family from `config.json` `model_type` (checking both top-level and `text_config`).
pub(crate) fn extract_config_model_type_families(raw: &serde_json::Value) -> Vec<String> {
    let mut out = Vec::new();
    for mt_str in extract_raw_config_model_types(raw) {
        if let Some(mt) = canonical_family_for_model_type(&mt_str) {
            let s = mt.to_string();
            if !out.contains(&s) {
                out.push(s);
            }
        }
    }
    out
}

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
    #[serde(
        default,
        alias = "measured_witness",
        skip_serializing_if = "Option::is_none"
    )]
    pub measured_hello: Option<MeasuredWorkerHello>,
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

fn infer_snapshot_revision(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let parent = path.parent()?.file_name()?.to_str()?;
    (parent == "snapshots" && name.len() == 40 && name.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| name.to_ascii_lowercase())
}

/// Exhaustive domain outcome of inspecting a cartridge path (`|Type| == |ValidStates|`),
/// eliminating `(RuntimeProvenance, Option<WireCartridgeManifestJson>)` where `None` conflated
/// `--cartridge none` (`UnpatchedBase`) with recurrent `"17@2"` [`Site`](Self::Site) manifests!
#[derive(Debug, Clone)]
pub enum InspectedCartridge {
    UnpatchedBase {
        provenance: RuntimeProvenance,
    },
    Layer {
        provenance: RuntimeProvenance,
        manifest: Box<WireCartridgeManifestJson>,
    },
    Site {
        provenance: RuntimeProvenance,
        manifest: Box<WireSiteCartridgeManifestJson>,
    },
}

impl InspectedCartridge {
    #[inline]
    #[must_use]
    pub const fn provenance(&self) -> &RuntimeProvenance {
        match self {
            Self::UnpatchedBase { provenance }
            | Self::Layer { provenance, .. }
            | Self::Site { provenance, .. } => provenance,
        }
    }

    #[inline]
    #[must_use]
    pub fn into_provenance(self) -> RuntimeProvenance {
        match self {
            Self::UnpatchedBase { provenance }
            | Self::Layer { provenance, .. }
            | Self::Site { provenance, .. } => provenance,
        }
    }
}

pub fn inspect_runtime_provenance(
    model: &str,
    cartridge: &Path,
    options: &super::WorkerLaunchOptions,
) -> Result<RuntimeProvenance> {
    inspect_cartridge(model, cartridge, options).map(InspectedCartridge::into_provenance)
}

/// Inspect `model <-> cartridge` provenance into an exhaustive [`InspectedCartridge`] sum type
/// (`UnpatchedBase | Layer | Site`), preserving `"17@2"` site manifests instead of dropping them to `None`.
pub fn inspect_cartridge(
    model: &str,
    cartridge: &Path,
    options: &super::WorkerLaunchOptions,
) -> Result<InspectedCartridge> {
    let family = resolve_model_family(model, options.model_family.as_deref())?;
    let model_path = Path::new(model);
    let local_revision = infer_snapshot_revision(model_path);
    let compat_res = model_path.is_dir().then(|| {
        compute_snapshot_compatibility_key(
            model_path,
            family.as_deref(),
            ComputeDtype::Bfloat16,
            None,
        )
    });
    let mut result = RuntimeProvenance {
        requested_model: model.to_string(),
        resolved_model_family: family.clone(),
        model_mismatch_override: options.allow_cartridge_model_mismatch,
        checkpoint_revision: local_revision.clone(),
        resolved_model_path: model_path.is_dir().then(|| model.to_string()),
        ..Default::default()
    };
    if is_unpatched_base_cartridge_sentinel(cartridge) {
        result.compatibility_key = compat_res.and_then(Result::ok).map(Box::new);
        return Ok(InspectedCartridge::UnpatchedBase { provenance: result });
    }
    let bytes = std::fs::read(cartridge)
        .with_context(|| format!("reading cartridge {}", cartridge.display()))?;
    let raw_str = std::str::from_utf8(&bytes)
        .with_context(|| format!("cartridge {} is not valid UTF-8", cartridge.display()))?;

    enum ParsedManifestKind {
        Layer(Box<WireCartridgeManifestJson>),
        Site(Box<WireSiteCartridgeManifestJson>),
    }

    let (parsed_kind, artifact_family, cart_compat, cart_prov_rec, cart_rev_opt) =
        match WireCartridgeManifestJson::from_json_str(raw_str) {
            Ok(manifest) => {
                let fam = manifest.model_family()?.map(str::to_string);
                let compat = manifest.checkpoint_compatibility.clone();
                let prov_rec = manifest.provenance_record.clone();
                let rev = manifest
                    .header
                    .as_ref()
                    .and_then(|h| h.checkpoint_revision.clone());
                (
                    ParsedManifestKind::Layer(Box::new(manifest)),
                    fam,
                    compat,
                    prov_rec,
                    rev,
                )
            }
            Err(layer_err) => match WireSiteCartridgeManifestJson::from_json_str(raw_str) {
                Ok(site_manifest) => {
                    let fam = site_manifest.model_family()?.map(str::to_string);
                    let compat = site_manifest.checkpoint_compatibility.clone();
                    let prov_rec = site_manifest.provenance_record.clone();
                    let rev = site_manifest
                        .header
                        .as_ref()
                        .and_then(|h| h.checkpoint_revision.clone());
                    (
                        ParsedManifestKind::Site(Box::new(site_manifest)),
                        fam,
                        compat,
                        prov_rec,
                        rev,
                    )
                }
                Err(_) => {
                    return Err(layer_err).with_context(|| {
                        format!("invalid cartridge manifest at {}", cartridge.display())
                    });
                }
            },
        };
    let has_compat_attestation = cart_prov_rec.is_some() || cart_compat.is_some();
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
    if !options.allow_cartridge_model_mismatch {
        if family.is_none() {
            return Err(ModelIdentityError::UnknownModelFamily {
                model: model.into(),
            }
            .into());
        }
        if artifact_family != family {
            return Err(ModelIdentityError::CartridgeModelMismatch {
                requested: family,
                cartridge: artifact_family,
                path: cartridge.display().to_string(),
            }
            .into());
        }
        if let (Some(runtime_rev), Some(cart_rev)) =
            (local_revision.as_deref(), cart_rev_opt.as_deref())
        {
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
            if let Some(record) = &cart_prov_rec {
                if record.artifact_kind() != ArtifactKind::CompiledCartridge {
                    anyhow::bail!(
                        "cartridge provenance_record artifact_kind must be compiled_cartridge, got {}",
                        record.artifact_kind().as_str()
                    );
                }
                let cart_key = record
                    .attestation()
                    .require_compatibility()
                    .map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)?;
                cart_key
                    .verify_compatible_with(runtime_key)
                    .map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)?;
            }
            if let Some(cart_key) = &cart_compat {
                cart_key
                    .verify_compatible_with(runtime_key)
                    .map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)?;
            }
        }
    }
    result.cartridge_path = Some(cartridge.display().to_string());
    result.cartridge_sha256 = Some(format!("{:x}", Sha256::digest(&bytes)));
    result.cartridge_model_family = artifact_family;
    Ok(match parsed_kind {
        ParsedManifestKind::Layer(manifest) => InspectedCartridge::Layer {
            provenance: result,
            manifest,
        },
        ParsedManifestKind::Site(manifest) => InspectedCartridge::Site {
            provenance: result,
            manifest,
        },
    })
}

/// Legacy compatibility shim delegating to [`inspect_cartridge`] while downstream callers migrate
/// in Wave L-1 (`Sister L1..L4` replace callers with `inspect_cartridge`).
pub fn inspect_runtime_provenance_and_manifest(
    model: &str,
    cartridge: &Path,
    options: &super::WorkerLaunchOptions,
) -> Result<(RuntimeProvenance, Option<WireCartridgeManifestJson>)> {
    match inspect_cartridge(model, cartridge, options)? {
        InspectedCartridge::UnpatchedBase { provenance }
        | InspectedCartridge::Site { provenance, .. } => Ok((provenance, None)),
        InspectedCartridge::Layer {
            provenance,
            manifest,
        } => Ok((provenance, Some(*manifest))),
    }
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

/// Reference `(num_layers, hidden_size, base_intermediate_size, num_q_heads, num_kv_heads, head_dim, tie_word_embeddings)`
/// for published `Qwen3` (`0.6B..32B`) checkpoints (`ASTRA_QWEN_WSM_ARCHITECTURE_REPORT.md` §1).
const fn expected_qwen3_reference_geometry(
    scale: QwenScaleBand,
) -> Option<(usize, usize, usize, usize, usize, usize, bool)> {
    match scale {
        QwenScaleBand::B0_6 => Some((28, 1024, 3072, 16, 8, 128, true)),
        QwenScaleBand::B1_7 => Some((28, 2048, 6144, 16, 8, 128, true)),
        QwenScaleBand::B4 => Some((36, 2560, 9728, 32, 8, 128, true)),
        QwenScaleBand::B8 => Some((36, 4096, 12288, 32, 8, 128, false)),
        QwenScaleBand::B14 => Some((40, 5120, 17408, 40, 8, 128, false)),
        QwenScaleBand::B32 => Some((64, 5120, 25600, 64, 8, 128, false)),
        QwenScaleBand::B0_8 | QwenScaleBand::B2 | QwenScaleBand::B9 | QwenScaleBand::B27 => None,
    }
}

/// Fail-closed `R2-19` verification of a worker's measured loaded-checkpoint witness (`MeasuredWorkerHello`)
/// against expected `RuntimeProvenance` and (when local on disk) `config.json` + tokenizer digests.
pub fn verify_measured_worker_hello(
    hello: &MeasuredWorkerHello,
    expected: &RuntimeProvenance,
    local_checkpoint_dir: Option<&Path>,
) -> Result<()> {
    hello
        .validate()
        .map_err(|e| anyhow::anyhow!("invalid measured_hello witness: {e}"))?;

    let hello_family_norm = normalize_model_identifier(&hello.canonical_model_family);
    if !expected.model_mismatch_override {
        if let Some(ref exp_fam) = expected.resolved_model_family {
            let exp_norm = normalize_model_identifier(exp_fam);
            if hello_family_norm != exp_norm {
                bail!(
                    "R2-19 measured_hello canonical_model_family {:?} (normalized {:?}) != expected {:?}",
                    hello.canonical_model_family,
                    hello_family_norm,
                    exp_norm
                );
            }
        }
    }

    let parsed_family = ModelFamily::parse_flexible(&hello_family_norm).map_err(|e| {
        anyhow::anyhow!(
            "R2-19 invalid measured_hello canonical_model_family {:?}: {e}",
            hello.canonical_model_family
        )
    })?;
    match &parsed_family {
        ModelFamily::Qwen3 { scale, .. } => {
            if hello.rmsnorm_convention != RmsNormWeightConvention::DirectWeight {
                bail!(
                    "R2-19 Qwen3 measured_hello requires rmsnorm_convention=direct_weight, got {:?}",
                    hello.rmsnorm_convention
                );
            }
            if hello.query_layout != QueryLayout::Plain {
                bail!(
                    "R2-19 Qwen3 measured_hello requires query_layout=plain, got {:?}",
                    hello.query_layout
                );
            }
            if !expected.model_mismatch_override {
                if let Some((exp_l, exp_d, exp_ff, exp_hq, exp_hkv, exp_hd, exp_tie)) =
                    expected_qwen3_reference_geometry(*scale)
                {
                    if hello.num_hidden_layers != exp_l
                        || hello.hidden_size != exp_d
                        || hello.intermediate_size < exp_ff
                        || hello.num_attention_heads != exp_hq
                        || hello.num_key_value_heads != exp_hkv
                        || hello.head_dim != exp_hd
                        || hello.tie_word_embeddings != exp_tie
                        || hello.vocab_size != QWEN3_VOCAB_SIZE
                    {
                        bail!(
                            "R2-19 Qwen3-{} measured_hello geometry mismatch: got (L={}, d={}, ff={}, hq={}, hkv={}, hd={}, V={}, tied={}), expected (L={exp_l}, d={exp_d}, ff>={exp_ff}, hq={exp_hq}, hkv={exp_hkv}, hd={exp_hd}, V={QWEN3_VOCAB_SIZE}, tied={exp_tie})",
                            scale.as_str(),
                            hello.num_hidden_layers,
                            hello.hidden_size,
                            hello.intermediate_size,
                            hello.num_attention_heads,
                            hello.num_key_value_heads,
                            hello.head_dim,
                            hello.vocab_size,
                            hello.tie_word_embeddings,
                        );
                    }
                }
            }
        }
        ModelFamily::Qwen3_5 { .. } => {
            if hello.rmsnorm_convention != RmsNormWeightConvention::OnePlusOffset {
                bail!(
                    "R2-19 Qwen3.5 measured_hello requires rmsnorm_convention=one_plus_offset, got {:?}",
                    hello.rmsnorm_convention
                );
            }
            if hello.query_layout != QueryLayout::InterleavedOutputGate {
                bail!(
                    "R2-19 Qwen3.5 measured_hello requires query_layout=interleaved_output_gate, got {:?}",
                    hello.query_layout
                );
            }
        }
        ModelFamily::Inkling2Mini | ModelFamily::CustomRepo(_) => {}
    }

    if !expected.model_mismatch_override {
        if let Some(dir) = local_checkpoint_dir.filter(|p| p.is_dir()) {
            let (exp_cfg_sha, exp_tok_sha) = compute_raw_config_and_tokenizer_digests(dir)
                .with_context(|| {
                    format!(
                        "computing local checkpoint config/tokenizer SHA-256 in {}",
                        dir.display()
                    )
                })?;
            if hello.config_sha256 != exp_cfg_sha {
                bail!(
                    "R2-19 measured_hello.config_sha256 ({}) != local config.json SHA-256 ({exp_cfg_sha}) in {}",
                    hello.config_sha256,
                    dir.display()
                );
            }
            if hello.tokenizer_sha256 != exp_tok_sha {
                bail!(
                    "R2-19 measured_hello.tokenizer_sha256 ({}) != local tokenizer SHA-256 ({exp_tok_sha}) in {}",
                    hello.tokenizer_sha256,
                    dir.display()
                );
            }
            let cfg_path = dir.join("config.json");
            let raw_cfg_bytes = std::fs::read(&cfg_path)
                .with_context(|| format!("R2-19 reading {}", cfg_path.display()))?;
            let raw_cfg_val: serde_json::Value = serde_json::from_slice(&raw_cfg_bytes)
                .with_context(|| format!("R2-19 invalid JSON in {}", cfg_path.display()))?;
            let cfg_model_types = extract_raw_config_model_types(&raw_cfg_val);
            for mt in &cfg_model_types {
                verify_config_model_type_compatible_with_family(mt, &hello_family_norm)?;
            }
            let is_inkling = parsed_family.is_inkling()
                || cfg_model_types.iter().any(|mt| is_inkling2_model_type(mt));
            if is_inkling {
                let icfg = crate::inkling::InklingCheckpointConfig::from_checkpoint_dir(dir)
                    .with_context(|| {
                        format!("R2-19 invalid Inkling config.json in {}", dir.display())
                    })?;
                if hello.hidden_size != icfg.hidden_size
                    || hello.num_hidden_layers != icfg.num_hidden_layers
                {
                    bail!(
                        "R2-19 measured_hello disagrees with local Inkling config.json in {}",
                        dir.display()
                    );
                }
            } else {
                let cfg = Qwen35CheckpointConfig::from_checkpoint_dir(dir).with_context(|| {
                    format!("R2-19 invalid Qwen config.json in {}", dir.display())
                })?;
                if hello.hidden_size != cfg.d_model
                    || hello.intermediate_size != cfg.base_intermediate_size
                    || hello.num_hidden_layers != cfg.num_hidden_layers
                    || hello.head_dim != cfg.head_dim
                    || cfg
                        .num_attention_heads
                        .is_some_and(|hq| hello.num_attention_heads != hq)
                    || cfg
                        .num_key_value_heads
                        .is_some_and(|hkv| hello.num_key_value_heads != hkv)
                    || cfg.vocab_size.is_some_and(|v| hello.vocab_size != v)
                    || hello.tie_word_embeddings != cfg.tie_word_embeddings
                    || hello.rmsnorm_convention != cfg.rmsnorm_convention
                    || hello.query_layout != cfg.query_layout
                {
                    bail!(
                        "R2-19 measured_hello disagrees with local config.json in {}",
                        dir.display()
                    );
                }
            }
        }
        if let Some(ref compat) = expected.compatibility_key {
            if hello.tokenizer_sha256 != compat.tokenizer_sha256() {
                bail!(
                    "R2-19 measured_hello.tokenizer_sha256 ({}) != expected compatibility_key.tokenizer_sha256 ({})",
                    hello.tokenizer_sha256,
                    compat.tokenizer_sha256()
                );
            }
        }
    }
    Ok(())
}
