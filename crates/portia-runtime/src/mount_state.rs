//! Cartridge selection (`CartridgeSelection`), runtime mount state (`MountedCartridgeState`),
//! manifest validation, and worker handshake provenance (`RuntimeProvenance`).

use anyhow::{bail, Context, Result};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::relay::BankResolutionPolicy;
use portia_core::{CartridgeBank, CheckpointCompatibilityKey};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Return `true` when `cartridge` explicitly requests un-augmented `Base` trunk weights (`"none"`).
#[must_use]
pub fn is_unpatched_base_cartridge_sentinel(cartridge: &Path) -> bool {
    cartridge
        .to_str()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("none"))
}

/// Explicit cartridge selection policy (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CartridgeSelection {
    UnpatchedBase,
    DefaultForModel,
    ExplicitManifest(PathBuf),
}

impl CartridgeSelection {
    #[must_use]
    pub fn from_optional_path(cartridge: Option<&Path>) -> Self {
        match cartridge {
            None => Self::DefaultForModel,
            Some(p) if is_unpatched_base_cartridge_sentinel(p) => Self::UnpatchedBase,
            Some(p) => Self::ExplicitManifest(p.to_path_buf()),
        }
    }

    #[must_use]
    pub fn from_optional_str(raw: Option<&str>) -> Self {
        match raw.map(str::trim).filter(|s| !s.is_empty()) {
            None => Self::DefaultForModel,
            Some(s) => Self::from_optional_path(Some(Path::new(s))),
        }
    }

    #[must_use]
    pub fn as_optional_path(&self) -> Option<&Path> {
        match self {
            Self::DefaultForModel => None,
            Self::UnpatchedBase => Some(Path::new("none")),
            Self::ExplicitManifest(p) => Some(p.as_path()),
        }
    }

    #[must_use]
    pub const fn is_unpatched_base(&self) -> bool {
        matches!(self, Self::UnpatchedBase)
    }
}

/// Runtime cartridge mount state (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MountedCartridgeState {
    UnpatchedBaseTrunk,
    ShellWorkerAllBanks,
    LoadedManifest {
        available_banks: BTreeSet<CartridgeBank>,
    },
}

impl MountedCartridgeState {
    #[must_use]
    pub const fn is_unpatched_base_trunk(&self) -> bool {
        matches!(self, Self::UnpatchedBaseTrunk)
    }

    #[must_use]
    pub fn has_manifest_bank(&self, bank: CartridgeBank) -> bool {
        match self {
            Self::UnpatchedBaseTrunk => false,
            Self::ShellWorkerAllBanks => true,
            Self::LoadedManifest { available_banks } => available_banks.contains(&bank),
        }
    }

    #[must_use]
    pub fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        match self {
            Self::UnpatchedBaseTrunk => BankResolutionPolicy::UnpatchedBaseTrunk,
            Self::ShellWorkerAllBanks => BankResolutionPolicy::AllRequestedMounted,
            Self::LoadedManifest { available_banks } => {
                BankResolutionPolicy::ManifestMounted(available_banks.clone())
            }
        }
    }

    #[must_use]
    pub const fn widened_slots(&self, scale_default: usize) -> usize {
        match self {
            Self::UnpatchedBaseTrunk => 0,
            Self::ShellWorkerAllBanks | Self::LoadedManifest { .. } => scale_default,
        }
    }
}

/// Validate an explicitly supplied `--cartridge` JSON path before spawning the worker.
pub fn validate_explicit_cartridge_path(cartridge: &Path) -> Result<()> {
    if is_unpatched_base_cartridge_sentinel(cartridge) {
        return Ok(());
    }
    if !cartridge.exists() {
        bail!("Explicit cartridge file not found: {:?}", cartridge);
    }
    if !cartridge.is_file() {
        bail!("Explicit cartridge path is not a regular file: {:?}", cartridge);
    }
    let raw = std::fs::read_to_string(cartridge)
        .with_context(|| format!("Failed to read explicit cartridge file {:?}", cartridge))?;
    WireCartridgeManifestJson::from_json_str(&raw).with_context(|| {
        format!(
            "Explicit cartridge file {:?} failed WireCartridgeManifestJson schema validation",
            cartridge
        )
    })?;
    Ok(())
}

/// Runtime checkpoint + cartridge provenance handshake record returned by `RuntimeMetadata`.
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
