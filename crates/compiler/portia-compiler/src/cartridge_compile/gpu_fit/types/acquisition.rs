//! Authenticate the original worker's effective banks independently of a fitted stage projection.
use super::PhysicalFitHistories;
use crate::{lowering::CaptureHistory, V2CompilerError};
use portia_arch::wire::WireCartridgeManifestJson;
use portia_core::{provenance::is_valid_sha256_hex, CartridgeBank};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum AcquisitionRecord {
    Stock { installed_substrate_sha256: String },
    Mounted { installed_substrate_sha256: String, manifest_sha256: String, mounted_banks_sha256: String, manifest_json: String },
}

/// Exact UTF-8 manifest bytes preserve the handshake's content address across reserialization.
/// The cached resolver is derived only from those bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "AcquisitionRecord")]
pub struct AcquisitionMount {
    #[serde(flatten)]
    record: AcquisitionRecord,
    #[serde(skip)]
    installed: BTreeSet<CartridgeBank>,
    #[serde(skip)]
    reachable: Option<BTreeSet<CartridgeBank>>,
}

fn invalid(reason: impl Into<String>) -> V2CompilerError { V2CompilerError::WireIntegrity(reason.into()) }

impl TryFrom<AcquisitionRecord> for AcquisitionMount {
    type Error = V2CompilerError;

    fn try_from(record: AcquisitionRecord) -> Result<Self, Self::Error> {
        let mut installed = BTreeSet::new();
        let mut reachable = None;
        let sha = match &record {
            AcquisitionRecord::Stock { installed_substrate_sha256 } => installed_substrate_sha256,
            AcquisitionRecord::Mounted { installed_substrate_sha256, manifest_sha256, mounted_banks_sha256, manifest_json } => {
                if !is_valid_sha256_hex(mounted_banks_sha256) {
                    return Err(invalid("missing original worker physical bank fingerprint"));
                }
                if format!("{:x}", Sha256::digest(manifest_json.as_bytes())) != *manifest_sha256 {
                    return Err(invalid("acquisition manifest bytes differ from the measured worker digest"));
                }
                let manifest = WireCartridgeManifestJson::from_json_str(manifest_json)?;
                if let Some(release) = manifest.bank_release {
                    if release.installed_substrate.sha256 != *installed_substrate_sha256 || release.replay_sha256 != *mounted_banks_sha256 {
                        return Err(invalid("acquisition release differs from the original loaded banks or substrate"));
                    }
                    installed = release.routing.steered_banks;
                    reachable = Some(installed.union(&release.routing.declared_base_passthrough_banks).copied().collect());
                } else {
                    // The live Qwen mounter opens one bank for each nonempty MLP or recurrent span-gate map.
                    installed = manifest.effective_steered_banks();
                }
                installed_substrate_sha256
            }
        };
        if !is_valid_sha256_hex(sha) {
            return Err(invalid("acquisition requires a measured installed-substrate SHA-256"));
        }
        Ok(Self { record, installed, reachable })
    }
}

impl AcquisitionMount {
    pub fn stock(installed_substrate_sha256: String) -> Result<Self, V2CompilerError> {
        AcquisitionRecord::Stock { installed_substrate_sha256 }.try_into()
    }

    pub fn mounted(installed_substrate_sha256: String, manifest_sha256: String, mounted_banks_sha256: String, manifest_json: String) -> Result<Self, V2CompilerError> {
        AcquisitionRecord::Mounted { installed_substrate_sha256, manifest_sha256, mounted_banks_sha256, manifest_json }.try_into()
    }

    pub fn substrate_sha256(&self) -> &str {
        match &self.record {
            AcquisitionRecord::Stock { installed_substrate_sha256 } | AcquisitionRecord::Mounted { installed_substrate_sha256, .. } => installed_substrate_sha256,
        }
    }

    pub fn manifest_sha256(&self) -> Option<&str> {
        match &self.record {
            AcquisitionRecord::Stock { .. } => None,
            AcquisitionRecord::Mounted { manifest_sha256, .. } => Some(manifest_sha256),
        }
    }

    pub fn identity_sha256(&self) -> String {
        let mut digest = Sha256::new();
        digest.update(b"portia.source-mount.v1\0");
        digest.update(self.substrate_sha256());
        if let AcquisitionRecord::Mounted { manifest_sha256, mounted_banks_sha256, .. } = &self.record {
            digest.update(manifest_sha256);
            digest.update(mounted_banks_sha256);
        }
        format!("{:x}", digest.finalize())
    }

    pub fn verify_history(&self, history: &CaptureHistory) -> Result<(), V2CompilerError> {
        if self.reachable.as_ref().is_some_and(|banks| history.spans.iter().any(|span| !banks.contains(&span.requested_bank))) {
            return Err(invalid("requested acquisition bank is outside the original release protocol"));
        }
        history.verify_effective_banks(&self.installed)
    }
}

impl PhysicalFitHistories {
    pub fn verify_source_history(&self, history: &CaptureHistory) -> Result<(), V2CompilerError> {
        match &self.acquisition {
            Some(source) => source.verify_history(history),
            None => history.verify_effective_banks(&BTreeSet::new()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole};
    use crate::lowering::CaptureBankSpan;
    use portia_arch::wire::WireSlotEntryJson;
    use portia_core::{LayerIndex, Mode, WireBankKey};

    #[test]
    fn replay_separates_permanent_source_and_fitted_bank_projection() -> anyhow::Result<()> {
        let installed = "a".repeat(64);
        let physical = "b".repeat(64);
        let stock = AcquisitionMount::stock(installed.clone())?;
        let bank = CartridgeBank::ModePayload(Mode::Read);
        let tape = |effective| CaptureHistory {
            world_id: "read-world".into(), pack: "journal".into(), role: EvidenceRole::Positive,
            fold: EvidenceFold::Fit, intervention: None,
            spans: vec![CaptureBankSpan { requested_bank: bank, bank: effective, token_ids: vec![2, 8] }],
        };
        let mut manifest = WireCartridgeManifestJson {
            base_intermediate_size: 8, widened_slots: 2, ..Default::default()
        };
        let entry = WireSlotEntryJson {
            slot_lo: 8, slot_hi: 9, w_gate: vec![vec![1.]], w_up: vec![vec![1.]], w_down: vec![vec![1.]],
            ..Default::default()
        };
        manifest.permanent_static.insert(LayerIndex::new(0), vec![entry.clone()]);
        let mount = |m: &WireCartridgeManifestJson| -> anyhow::Result<_> {
            let raw = serde_json::to_string_pretty(m)?;
            let sha = format!("{:x}", Sha256::digest(&raw));
            Ok(AcquisitionMount::mounted(installed.clone(), sha, physical.clone(), raw)?)
        };
        let permanent = mount(&manifest)?;
        assert_ne!(permanent.identity_sha256(), stock.identity_sha256());
        permanent.verify_history(&tape(CartridgeBank::Base))?;
        assert!(permanent.verify_history(&tape(bank)).is_err());
        manifest.banks.entry(WireBankKey(bank)).or_default().insert(LayerIndex::new(1), vec![entry]);
        let original = mount(&manifest)?;
        original.verify_history(&tape(bank))?;
        assert!(original.verify_history(&tape(CartridgeBank::Base)).is_err());
        let mut stale = serde_json::to_value(&original)?;
        stale["manifest_json"] = (stale["manifest_json"].as_str().unwrap().to_owned() + "\n").into();
        assert!(serde_json::from_value::<AcquisitionMount>(stale).is_err());

        // Pure k=1 RecurrentSpanGate manifests (`banks = {}`, `widened_slots = 0`) authenticate their steered banks.
        let mut gate = portia_arch::wire::WireRecurrentSpanGateJson::default();
        gate.layers.insert(
            LayerIndex::new(0),
            portia_arch::wire::WireDeltaNetHeadGateBiasJson {
                in_proj_a_bias: vec![-6.0_f32; 16],
                in_proj_b_bias: vec![-4.0_f32; 16],
            },
        );
        let mut k1_mmu = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3.5-0.8B-Base".into()),
            base_intermediate_size: 3584,
            widened_slots: 0,
            ..Default::default()
        };
        k1_mmu
            .recurrent_span_gates
            .insert(WireBankKey(CartridgeBank::ThinkingStance), gate);
        let k1_mount = mount(&k1_mmu)?;
        let stance_tape = |effective| CaptureHistory {
            world_id: "mmu-world".into(),
            pack: "journal".into(),
            role: EvidenceRole::Positive,
            fold: EvidenceFold::Fit,
            intervention: None,
            spans: vec![CaptureBankSpan {
                requested_bank: CartridgeBank::ThinkingStance,
                bank: effective,
                token_ids: vec![2, 8],
            }],
        };
        k1_mount.verify_history(&stance_tape(CartridgeBank::ThinkingStance))?;
        assert!(k1_mount.verify_history(&stance_tape(CartridgeBank::Base)).is_err());
        Ok(())
    }
}
