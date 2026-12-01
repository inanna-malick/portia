//! Local HF snapshot provenance & 3-way compatibility checks (`capture <-> cartridge <-> runtime`).

use super::{
    resolve_model_family,
    ModelIdentityError,
};
use crate::qwen_config::{Qwen35CheckpointConfig, QwenCheckpointGeometry, QWEN3_VOCAB_SIZE};
use crate::wire::{WireCartridgeManifestJson, WireSiteCartridgeManifestJson};
use anyhow::{bail, Context, Result};
use portia_core::{
    ArtifactKind, ComputeDtype, MeasuredWorkerHello, ModelFamily, QueryLayout,
    RmsNormWeightConvention,
};
use sha2::{Digest, Sha256};
use std::path::Path;

use super::provenance::*;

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
    pub fn bank_release(&self) -> Option<&crate::wire::deployment::DynamicBankRelease> {
        match self {
            Self::UnpatchedBase { .. } => None,
            Self::Layer { manifest, .. } => manifest.bank_release.as_ref(),
            Self::Site { manifest, .. } => manifest.bank_release.as_ref(),
        }
    }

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
    cartridge: Option<&Path>,
    options: &super::WorkerLaunchOptions,
) -> Result<RuntimeProvenance> {
    inspect_cartridge(model, cartridge, options).map(InspectedCartridge::into_provenance)
}

/// Inspect `model <-> cartridge` provenance into an exhaustive [`InspectedCartridge`] sum type
/// (`UnpatchedBase | Layer | Site`), preserving `"17@2"` site manifests instead of dropping them to `None`.
pub fn inspect_cartridge(
    model: &str,
    cartridge: Option<&Path>,
    options: &super::WorkerLaunchOptions,
) -> Result<InspectedCartridge> {
    let dtype = std::env::var("PORTIA_DTYPE").ok().filter(|s| !s.trim().is_empty())
        .map(|s| ComputeDtype::parse_canonical(&s)).transpose()?.unwrap_or(ComputeDtype::Bfloat16);
    inspect_cartridge_for_dtype(model, cartridge, options, dtype)
}

/// Inspect a candidate for an explicitly selected execution precision.
pub fn inspect_cartridge_for_dtype(
    model: &str,
    cartridge: Option<&Path>,
    options: &super::WorkerLaunchOptions,
    dtype: ComputeDtype,
) -> Result<InspectedCartridge> {
    inspect_cartridge_inner(model, cartridge, options, dtype, false)
}

/// Read and validate archive declarations without selecting a checkpoint. The worker
/// handshake compares the pinned result against its measured checkpoint and mount.
pub fn inspect_cartridge_declarations(path: &Path) -> Result<InspectedCartridge> {
    inspect_cartridge_inner("unverified", Some(path), &super::WorkerLaunchOptions {
        allow_cartridge_model_mismatch: true, ..Default::default()
    }, ComputeDtype::Bfloat16, true)
}

fn inspect_cartridge_inner(model: &str, cartridge: Option<&Path>, options: &super::WorkerLaunchOptions, dtype: ComputeDtype, declarations_only: bool) -> Result<InspectedCartridge> {
    let family = resolve_model_family(model, options.model_family.as_deref())?;
    let model_path = Path::new(model);
    let local_revision = infer_snapshot_revision(model_path);
    let compat_res = model_path.is_dir().then(|| {
        compute_snapshot_compatibility_key(
            model_path,
            family.as_ref().map(portia_core::ModelFamily::canonical_id).as_deref(),
            dtype,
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
    let Some(cartridge) = cartridge else {
        result.compatibility_key = compat_res.and_then(Result::ok).map(Box::new);
        return Ok(InspectedCartridge::UnpatchedBase { provenance: result });
    };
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
                let fam = super::parse_recorded_model_family(manifest.model_family()?)?;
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
                    let fam = super::parse_recorded_model_family(site_manifest.model_family()?)?;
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
    let release = match &parsed_kind {
        ParsedManifestKind::Layer(cart) => cart.bank_release.as_ref(),
        ParsedManifestKind::Site(cart) => cart.bank_release.as_ref(),
    };
    if let Some(release) = release {
        result.bank_release = Some(Box::new(release.clone()));
        if options.allow_cartridge_model_mismatch && !declarations_only {
            bail!("dynamic release cannot override its installed checkpoint identity");
        }
        if model_path.is_dir() {
            if release.compute_dtype != dtype {
                bail!("dynamic release requires compute dtype {}, requested {}", release.compute_dtype, dtype);
            }
            release.installed_substrate.verify_at(model_path)?;
        }
    }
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
                requested: family.map(String::from),
                cartridge: artifact_family.map(String::from),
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

    let parsed_family = ModelFamily::parse_flexible(&hello.canonical_model_family).map_err(|e| {
        anyhow::anyhow!(
            "R2-19 invalid measured_hello canonical_model_family {:?}: {e}",
            hello.canonical_model_family
        )
    })?;
    if !expected.model_mismatch_override {
        if let Some(expected_family) = &expected.resolved_model_family {
            if &parsed_family != expected_family {
                bail!(
                    "R2-19 measured_hello canonical_model_family {:?} != expected {expected_family}",
                    hello.canonical_model_family
                );
            }
        }
    }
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
                if let Some(expected) = QwenCheckpointGeometry::qwen3(*scale) {
                    if hello.num_hidden_layers != expected.num_hidden_layers
                        || hello.hidden_size != expected.hidden_size
                        || hello.intermediate_size < expected.base_intermediate_size
                        || hello.num_attention_heads != expected.num_attention_heads
                        || hello.num_key_value_heads != expected.num_key_value_heads
                        || hello.head_dim != expected.head_dim
                        || hello.tie_word_embeddings != expected.tie_word_embeddings
                        || hello.vocab_size != QWEN3_VOCAB_SIZE
                    {
                        bail!(
                            "R2-19 Qwen3-{} measured_hello geometry mismatch: got (L={}, d={}, ff={}, hq={}, hkv={}, hd={}, V={}, tied={}), expected base geometry {expected:?} (V={QWEN3_VOCAB_SIZE}; intermediate size may be widened)",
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
            if cfg_model_types.is_empty() {
                bail!(
                    "R2-19 local config.json in {} is missing required `model_type`",
                    dir.display()
                );
            }
            for mt in &cfg_model_types {
                verify_config_model_type_compatible_with_family(mt, &parsed_family)?;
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
            } else if matches!(
                parsed_family,
                ModelFamily::Qwen3 { .. } | ModelFamily::Qwen3_5 { .. }
            ) {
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
            } else {
                let text_cfg = raw_cfg_val.get("text_config").unwrap_or(&raw_cfg_val);
                let cfg_u64 = |key: &str| {
                    text_cfg
                        .get(key)
                        .or_else(|| raw_cfg_val.get(key))
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize)
                };
                if cfg_u64("hidden_size").is_some_and(|d| hello.hidden_size != d)
                    || cfg_u64("num_hidden_layers").is_some_and(|l| hello.num_hidden_layers != l)
                    || cfg_u64("intermediate_size").is_some_and(|ff| hello.intermediate_size != ff)
                    || cfg_u64("head_dim").is_some_and(|hd| hello.head_dim != hd)
                    || cfg_u64("num_attention_heads").is_some_and(|hq| hello.num_attention_heads != hq)
                    || cfg_u64("num_key_value_heads").is_some_and(|hkv| hello.num_key_value_heads != hkv)
                    || cfg_u64("vocab_size").is_some_and(|v| hello.vocab_size != v)
                {
                    bail!(
                        "R2-19 measured_hello disagrees with local CustomRepo config.json in {}",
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
