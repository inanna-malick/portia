//! Cartridge request normalization (`CartridgeRequestSpec`), runtime mount state
//! (`MountedCartridgeState`), manifest validation, and worker handshake provenance
//! (`RuntimeProvenance`).

use super::pipes::load_manifest_mode_grammars_and_banks;
use crate::error::Result;
pub use portia_compiler::model_identity::{
    is_unpatched_base_cartridge_sentinel, RuntimeProvenance,
};
use portia_core::relay::BankResolutionPolicy;
use portia_core::{CartridgeBank, CartridgeRequestSpec};
use std::collections::BTreeSet;
use std::path::Path;

/// Return `true` when `cartridge` is an unpatched-base sentinel (`"none"` or `"stock"`, case-insensitive).
#[must_use]
pub fn is_unpatched_base_or_stock_sentinel(cartridge: &Path) -> bool {
    is_unpatched_base_cartridge_sentinel(cartridge)
        || cartridge
            .to_str()
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("stock"))
}

/// Normalize an optional CLI/API `--cartridge` path into [`CartridgeRequestSpec`], mapping both
/// `"none"` and `"stock"` sentinels to [`CartridgeRequestSpec::UnpatchedBase`].
#[must_use]
pub fn parse_cli_cartridge_request_spec(cartridge: Option<&Path>) -> CartridgeRequestSpec {
    match cartridge {
        None => CartridgeRequestSpec::AutoDefaultForModel,
        Some(p) if is_unpatched_base_or_stock_sentinel(p) => CartridgeRequestSpec::UnpatchedBase,
        Some(p) => CartridgeRequestSpec::ExplicitFile(p.to_path_buf()),
    }
}

/// Pure resolver applying `PORTIA_CARTRIDGE_JSON` when `cli_spec` is
/// [`CartridgeRequestSpec::AutoDefaultForModel`] (`"none"` / `"stock"` -> `UnpatchedBase`,
/// `<path>` -> `ExplicitFile`).
#[must_use]
pub fn resolve_cartridge_request_spec_with_env(
    cli_spec: &CartridgeRequestSpec,
    env_cartridge_json: Option<&str>,
) -> CartridgeRequestSpec {
    match cli_spec {
        CartridgeRequestSpec::UnpatchedBase => CartridgeRequestSpec::UnpatchedBase,
        CartridgeRequestSpec::ExplicitFile(p) if is_unpatched_base_or_stock_sentinel(p) => {
            CartridgeRequestSpec::UnpatchedBase
        }
        CartridgeRequestSpec::ExplicitFile(p) => CartridgeRequestSpec::ExplicitFile(p.clone()),
        CartridgeRequestSpec::AutoDefaultForModel => {
            if let Some(trimmed) = env_cartridge_json.map(str::trim).filter(|s| !s.is_empty()) {
                parse_cli_cartridge_request_spec(Some(Path::new(trimmed)))
            } else {
                CartridgeRequestSpec::AutoDefaultForModel
            }
        }
    }
}

/// Resolve effective [`CartridgeRequestSpec`] against the process `PORTIA_CARTRIDGE_JSON`
/// environment variable when `cli_spec` is [`CartridgeRequestSpec::AutoDefaultForModel`].
#[must_use]
pub fn resolve_effective_cartridge_request_spec(
    cli_spec: &CartridgeRequestSpec,
) -> CartridgeRequestSpec {
    let env_val = std::env::var("PORTIA_CARTRIDGE_JSON").ok();
    resolve_cartridge_request_spec_with_env(cli_spec, env_val.as_deref())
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
    let _ = load_manifest_mode_grammars_and_banks(cartridge)?;
    Ok(())
}
