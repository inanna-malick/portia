//! Cartridge request normalization (`CartridgeRequestSpec`), runtime mount state
//! (`MountedCartridgeState`), manifest validation, and worker handshake provenance
//! (`RuntimeProvenance`).

use super::pipes::load_manifest_mode_grammars_and_banks;
use crate::error::Result;
pub use portia_arch::model_identity::{is_unpatched_base_cartridge_sentinel, RuntimeProvenance};
use portia_core::relay::BankResolutionPolicy;
use portia_core::{CartridgeBank, CartridgeRequestSpec};
use std::collections::BTreeSet;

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
        CartridgeRequestSpec::ExplicitFile(p) => CartridgeRequestSpec::ExplicitFile(p.clone()),
        CartridgeRequestSpec::AutoDefaultForModel => {
            CartridgeRequestSpec::from_optional_str(env_cartridge_json)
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
pub fn validate_cartridge_request(cartridge: &CartridgeRequestSpec) -> Result<()> {
    if let CartridgeRequestSpec::ExplicitFile(path) = cartridge {
        load_manifest_mode_grammars_and_banks(path)?;
    }
    Ok(())
}
