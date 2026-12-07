//! Cartridge request normalization (`CartridgeRequestSpec`), runtime mount state
//! (`MountedCartridgeState`), manifest validation, and worker handshake provenance
//! (`RuntimeProvenance`).

use super::pipes::load_inspected_manifest;
use crate::error::Result;
use crate::error::WorkerLaunchError;
use portia_arch::model_identity::InspectedCartridge;
pub use portia_arch::model_identity::RuntimeProvenance;
use portia_arch::wire::deployment::{BankProtocol, DynamicBankRelease};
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
    Released(Box<DynamicBankRelease>),
    LoadedManifest {
        available_banks: BTreeSet<CartridgeBank>,
    },
}

impl MountedCartridgeState {
    pub(super) fn from_inspected(inspected: &InspectedCartridge) -> Self {
        if let Some(r) = inspected.bank_release() {
            return Self::Released(Box::new(r.clone()));
        }
        let available_banks = match inspected {
            InspectedCartridge::UnpatchedBase { .. } => return Self::UnpatchedBaseTrunk,
            InspectedCartridge::Layer { manifest, .. } => manifest
                .banks
                .keys()
                .chain(manifest.recurrent_span_gates.keys())
                .map(|k| k.bank())
                .collect(),
            InspectedCartridge::Site { manifest, .. } => manifest
                .banks
                .keys()
                .chain(manifest.recurrent_span_gates.keys())
                .map(|k| k.bank())
                .collect(),
        };
        Self::LoadedManifest { available_banks }
    }

    pub(super) fn observe(
        &self,
        provenance: &RuntimeProvenance,
        banks: BTreeSet<CartridgeBank>,
    ) -> Result<Self> {
        let mismatch = |detail: &str| WorkerLaunchError::MeasuredHelloMismatch {
            detail: detail.to_string(),
        };
        if let Self::Released(expected) = self {
            if Some(expected) != provenance.bank_release.as_ref() {
                return Err(mismatch("worker reported a different dynamic bank release").into());
            }
        }
        let resident_pin = provenance
            .measured_hello
            .as_ref()
            .and_then(|hello| hello.resident_pin_sha256.as_ref());
        let expected_pin = provenance
            .bank_release
            .as_ref()
            .and_then(|release| release.installed_substrate.recurrent_host.as_ref())
            .map(|host| &host.pin_executable_sha256);
        let reported_shutter = provenance.measured_hello.as_ref()
            .and_then(|hello| hello.recurrent_shutter_sha256.as_ref());
        let expected_shutter = provenance.bank_release.as_ref()
            .map(|release| release.recurrent_shutter_sha256())
            .transpose().map_err(|err| mismatch(&err.to_string()))?.flatten();
        if reported_shutter != expected_shutter.as_ref() {
            return Err(mismatch("worker mounted another recurrent shutter proof").into());
        }
        if resident_pin != expected_pin {
            return Err(mismatch("resident recurrent pins require their verified shutter release").into());
        }
        if let Some(release) = &provenance.bank_release {
            if release.mode == portia_arch::wire::fitting::CompilationMode::WindTunnelRapid
                && std::env::var_os("PORTIA_ALLOW_WIND_TUNNEL").as_deref()
                    != Some(std::ffi::OsStr::new("1"))
            {
                return Err(
                    mismatch("WindTunnelRapid requires an explicit diagnostic worker").into(),
                );
            }
            release
                .verify_commitment()
                .map_err(|e| mismatch(&e.to_string()))?;
            let hello = provenance
                .measured_hello
                .as_ref()
                .ok_or_else(|| mismatch("bank release lacks measured worker hello"))?;
            let family = provenance
                .protocol_family()
                .ok_or_else(|| mismatch("unknown worker bank protocol"))?;
            let protocol = BankProtocol::for_family(&family);
            if !provenance.cartridge_mounted
                || provenance.model_mismatch_override
                || !provenance.actual_model_loaded
                || provenance
                    .cartridge_sha256
                    .as_deref()
                    .is_none_or(|s| !portia_core::provenance::is_valid_sha256_hex(s))
                || release.installed_substrate.files.get("config.json")
                    != Some(&hello.config_sha256)
                || release.installed_substrate.worker_tokenizer_sha256 != hello.tokenizer_sha256
                || release.installed_substrate.base_intermediate_size != hello.intermediate_size
                || release.compute_dtype != hello.compute_dtype
                || hello.mounted_banks_sha256.as_ref() != Some(&release.replay_sha256)
                || banks != release.routing.steered_banks
                || protocol != Some(release.routing.protocol)
            {
                return Err(mismatch(
                    "worker measured a different substrate, phase protocol or bank inventory",
                )
                .into());
            }
            return Ok(Self::Released(release.clone()));
        }
        Ok(match self {
            Self::ShellWorkerAllBanks
                if banks.is_empty()
                    && !provenance.cartridge_mounted
                    && provenance.cartridge_sha256.is_none()
                    && provenance
                        .cartridge_path
                        .as_deref()
                        .is_none_or(portia_core::CartridgeRequestSpec::is_unpatched_sentinel) =>
            {
                Self::UnpatchedBaseTrunk
            }
            Self::ShellWorkerAllBanks => Self::LoadedManifest {
                available_banks: banks,
            },
            Self::LoadedManifest { .. } if !banks.is_empty() => Self::LoadedManifest {
                available_banks: banks,
            },
            _ => self.clone(),
        })
    }

    #[must_use]
    pub const fn is_unpatched_base_trunk(&self) -> bool {
        matches!(self, Self::UnpatchedBaseTrunk)
    }

    #[must_use]
    pub fn has_manifest_bank(&self, bank: CartridgeBank) -> bool {
        match self {
            Self::UnpatchedBaseTrunk => false,
            Self::ShellWorkerAllBanks => true,
            Self::Released(r) => r.routing.steered_banks.contains(&bank),
            Self::LoadedManifest { available_banks } => available_banks.contains(&bank),
        }
    }

    #[must_use]
    pub fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        match self {
            Self::UnpatchedBaseTrunk => BankResolutionPolicy::UnpatchedBaseTrunk,
            Self::ShellWorkerAllBanks => BankResolutionPolicy::AllRequestedMounted,
            Self::Released(r) => BankResolutionPolicy::Released {
                steered: r.routing.steered_banks.clone(),
                base_passthrough: r.routing.declared_base_passthrough_banks.clone(),
                replay_sha256: r.replay_sha256.clone(),
            },
            Self::LoadedManifest { available_banks } => {
                BankResolutionPolicy::ManifestMounted(available_banks.clone())
            }
        }
    }

    pub(super) fn bank_resolution_policy_for_worker(
        &self,
        provenance: &RuntimeProvenance,
    ) -> BankResolutionPolicy {
        if let Self::LoadedManifest { available_banks } = self {
            if provenance.protocol_family().is_some_and(|family| family.is_qwen3() || family.is_qwen3_5()) {
                return BankResolutionPolicy::MeasuredManifest(available_banks.clone());
            }
        }
        self.bank_resolution_policy()
    }

    #[must_use]
    pub const fn widened_slots(&self, scale_default: usize) -> usize {
        match self {
            Self::UnpatchedBaseTrunk => 0,
            Self::Released(r) => r.widened_slots,
            Self::ShellWorkerAllBanks | Self::LoadedManifest { .. } => scale_default,
        }
    }
}

/// Validate an explicitly supplied `--cartridge` JSON path before spawning the worker.
pub fn validate_cartridge_request(cartridge: &CartridgeRequestSpec) -> Result<()> {
    if let CartridgeRequestSpec::ExplicitFile(path) = cartridge {
        load_inspected_manifest(path)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::{Mode, ModelFamily};

    #[test]
    fn partial_qwen_manifest_records_physical_base_without_relabeling_inkling() {
        let read = CartridgeBank::ModePayload(Mode::Read);
        let inventory = BTreeSet::from([CartridgeBank::ThinkingStance, read]);
        let mount = MountedCartridgeState::LoadedManifest { available_banks: inventory.clone() };
        let for_family = |family| mount.bank_resolution_policy_for_worker(&RuntimeProvenance {
            resolved_model_family: Some(family),
            ..Default::default()
        });
        let authored = BankResolutionPolicy::ManifestMounted(inventory);
        let inkling = for_family(ModelFamily::Inkling2Mini);
        assert_eq!(inkling, authored);
        for family in ["Qwen/Qwen3-4B", "Qwen/Qwen3.5-0.8B"] {
            let qwen = for_family(ModelFamily::parse_flexible(family).unwrap());
            for bank in [CartridgeBank::OrientTrunk, CartridgeBank::ModePayload(Mode::Probe), CartridgeBank::ModePayload(Mode::Result)] {
                assert_eq!(qwen.resolve(bank), CartridgeBank::Base);
                assert_eq!(authored.resolve(bank), bank);
            }
            for bank in [CartridgeBank::Base, CartridgeBank::ThinkingStance, read] {
                assert_eq!(qwen.resolve(bank), bank);
            }
        }
    }

    #[test]
    fn mmu_recurrent_span_gates_and_tool_obs_error_preserve_bijective_prefix_and_base_fallback() {
        use portia_arch::wire::{
            WireCartridgeManifestJson, WireDeltaNetHeadGateBiasJson, WireRecurrentSpanGateJson,
        };
        use portia_core::{LayerIndex, PenOwner, PrefillSegmentKind, RouteTag, WireBankKey};
        use sha2::{Digest, Sha256};
        use std::collections::BTreeMap;

        let ok_bank = CartridgeBank::tool_observation(true);
        let err_bank = CartridgeBank::tool_observation(false);
        assert_eq!(ok_bank.wire_key(), "Prefill:ToolObs");
        assert_eq!(err_bank.wire_key(), "Prefill:ToolObsError");

        // 1. Unmounted manifest falls back cleanly to Base (`Δh == 0`) for both ToolObs and ToolObsError.
        let unmounted = MountedCartridgeState::from_inspected(&InspectedCartridge::Layer {
            provenance: RuntimeProvenance::default(),
            manifest: Box::new(WireCartridgeManifestJson {
                model_id: Some("Qwen/Qwen3.5-0.8B-Base".into()),
                base_intermediate_size: 32,
                widened_slots: 0,
                ..Default::default()
            }),
        });
        let unmounted_pol = unmounted.bank_resolution_policy();
        assert_eq!(unmounted_pol.resolve(ok_bank), CartridgeBank::Base);
        assert_eq!(unmounted_pol.resolve(err_bank), CartridgeBank::Base);

        // 2. MMU-only manifest (`widened_slots == 0`) with `recurrent_span_gates` mounts `Prefill:ToolObsError`
        // while keeping unmounted `Prefill:ToolObs` on `Base`, preserving bijective `(bank, token_id)` digests.
        let mut mmu_manifest = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3.5-0.8B-Base".into()),
            base_intermediate_size: 32,
            widened_slots: 0,
            ..Default::default()
        };
        mmu_manifest.recurrent_span_gates.insert(
            WireBankKey(err_bank),
            WireRecurrentSpanGateJson {
                layers: BTreeMap::from([(
                    LayerIndex::new(0),
                    WireDeltaNetHeadGateBiasJson {
                        in_proj_a_bias: vec![2.0, 2.0],
                        in_proj_b_bias: vec![-5.0, -5.0],
                    },
                )]),
            },
        );
        let mounted = MountedCartridgeState::from_inspected(&InspectedCartridge::Layer {
            provenance: RuntimeProvenance::default(),
            manifest: Box::new(mmu_manifest),
        });
        let mounted_pol = mounted.bank_resolution_policy();
        assert_eq!(mounted_pol.resolve(ok_bank), CartridgeBank::Base);
        assert_eq!(mounted_pol.resolve(err_bank), err_bank);
        assert_eq!(
            err_bank,
            CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObsError)
        );

        let make_span = |req: CartridgeBank| crate::wire::EpisodeWireSpan {
            thinking_budget_forced: false,
            kind: crate::wire::EpisodeSpanKind::ToolObservation {
                turn_index: 0,
                event_id: "ev0".into(),
                route: RouteTag::ToDatabase,
            },
            pen: PenOwner::HarnessPen,
            requested_bank: req,
            resolved_bank: mounted_pol.resolve(req),
            producer_bank: None,
            inferred_mode: Some(Mode::Read),
            text: "<|im_start|>user\n<tool_response>\nerr\n</tool_response><|im_end|>\n".into(),
            token_ids: vec![101, 102, 103],
            captured_layers: Default::default(),
            captured_sites: Default::default(),
        };
        let mut h_ok = Sha256::new();
        let mut h_err = Sha256::new();
        assert_eq!(make_span(ok_bank).hash_consumed_tokens(&mut h_ok), Some(3));
        assert_eq!(make_span(err_bank).hash_consumed_tokens(&mut h_err), Some(3));
        assert_ne!(
            h_ok.finalize(),
            h_err.finalize(),
            "identical token_ids under Base vs Prefill:ToolObsError must produce distinct ColdSeam4 prefix digests"
        );
    }
}
