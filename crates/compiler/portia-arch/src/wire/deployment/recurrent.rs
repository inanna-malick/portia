//! One permanent recurrent host and the observable phases that may drive it.
use super::{invalid, BankRoutingPlan};
use crate::{error::V2CompilerError, ir_id::ClipboardSlotId};
use portia_core::{provenance::is_valid_sha256_hex, CartridgeBank, LayerIndex};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShutterRole {
    LatchOnly,
    ClearOnly,
    WriteOnly,
    ReadOnly,
    WriteRead,
}
impl ShutterRole {
    pub fn latch(self) -> bool {
        matches!(self, Self::LatchOnly | Self::WriteOnly | Self::WriteRead)
    }
    pub fn clear(self) -> bool {
        matches!(self, Self::ClearOnly | Self::WriteOnly | Self::WriteRead)
    }
    pub fn write(self) -> bool {
        self.latch() || self.clear()
    }
    pub fn read(self) -> bool {
        matches!(self, Self::ReadOnly | Self::WriteRead)
    }
}

/// Installed DeltaNet location of an obligation. Both head indices are absolute
/// within the widened layer. The address selects a key coordinate in that head.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClipboardSlotPlacement {
    pub id: ClipboardSlotId,
    pub layer: LayerIndex,
    pub key_head: usize,
    pub value_head: usize,
    pub address: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecurrentHostSlot {
    pub slot: ClipboardSlotId,
    pub layer: LayerIndex,
    pub key_head: usize,
    pub value_head: usize,
    pub address: usize,
    pub phase_roles: BTreeMap<CartridgeBank, ShutterRole>,
}
/// Immutable upstream identity written before computing the installed snapshot digest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum NativeSourceCommitment {
    Published {
        source_substrate_sha256: String,
        source_manifest_sha256: String,
        compilation_sha256: String,
        slot_stages_sha256: String,
    },
    StageProjection {
        source_substrate_sha256: String,
    },
}

impl NativeSourceCommitment {
    pub fn published(
        source_substrate_sha256: String,
        source_manifest_sha256: String,
        compilation: &crate::wire::fitting::CompilationReceipt,
        slot_stages: &BTreeMap<ClipboardSlotId, String>,
    ) -> Result<Self, V2CompilerError> {
        if compilation.native_origin.is_some() {
            return Err(invalid(
                "a native installation must originate from an original static compilation",
            ));
        }
        compilation.validate()?;
        let compilation_sha256 =
            super::hash_record(b"portia.installed.native-compilation.v1", compilation)?;
        if slot_stages.is_empty()
            || slot_stages.values().any(|stage| {
                !matches!(
                    compilation.stages.get(stage),
                    Some(crate::wire::fitting::FitDisposition::Fitted { .. })
                )
            })
        {
            return Err(invalid("native register duty has no original fitted stage"));
        }
        let slot_stages_sha256 =
            super::hash_record(b"portia.installed.native-duties.v1", slot_stages)?;
        let source = Self::Published {
            source_substrate_sha256,
            source_manifest_sha256,
            compilation_sha256,
            slot_stages_sha256,
        };
        source.validate()?;
        Ok(source)
    }

    fn validate(&self) -> Result<(), V2CompilerError> {
        let valid = match self {
            Self::Published {
                source_substrate_sha256,
                source_manifest_sha256,
                compilation_sha256,
                slot_stages_sha256,
            } => [
                source_substrate_sha256,
                source_manifest_sha256,
                compilation_sha256,
                slot_stages_sha256,
            ]
            .into_iter()
            .all(|sha| is_valid_sha256_hex(sha)),
            Self::StageProjection {
                source_substrate_sha256,
            } => is_valid_sha256_hex(source_substrate_sha256),
        };
        if valid {
            Ok(())
        } else {
            Err(invalid("invalid installed native source digest"))
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecurrentHost {
    pub native_source: NativeSourceCommitment,
    pub pin_executable_sha256: String,
    pub slots: Vec<RecurrentHostSlot>,
    /// Other private registers installed alongside the shutter remain observable as controls.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub protected_siblings: Vec<ClipboardSlotPlacement>,
}
impl RecurrentHost {
    pub fn validate(&self) -> Result<(), V2CompilerError> {
        self.native_source.validate()?;
        if !is_valid_sha256_hex(&self.pin_executable_sha256) || self.slots.is_empty() {
            return Err(invalid("missing recurrent host identity"));
        }
        let mut ids = BTreeSet::new();
        let mut keys = BTreeSet::new();
        let mut values = BTreeSet::new();
        for s in &self.slots {
            if !ids.insert(s.slot)
                || !keys.insert((s.layer, s.key_head))
                || !values.insert((s.layer, s.value_head))
                || s.address != 0
                || s.layer.get() == 0
                || s.phase_roles.contains_key(&CartridgeBank::Base)
                || !s.phase_roles.values().any(|r| r.latch())
                || !s.phase_roles.values().any(|r| r.clear())
                || !s.phase_roles.values().any(|r| r.read())
            {
                return Err(invalid(
                    "invalid, unreachable or overlapping native shutter control",
                ));
            }
        }
        for s in &self.protected_siblings {
            if s.address != 0
                || !ids.insert(s.id)
                || !keys.insert((s.layer, s.key_head))
                || !values.insert((s.layer, s.value_head))
            {
                return Err(invalid("overlapping protected native sibling"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShutterDriver {
    pub role: ShutterRole,
    pub layer: LayerIndex,
    pub slot_lo: usize,
    pub slot_hi: usize,
    pub coefficients_sha256: String,
}

/// Finite nonnegative physical measurement with canonical bitwise equality.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "f32", into = "f32")]
pub struct ShutterMetric(u32);
impl ShutterMetric {
    pub fn get(self) -> f32 {
        f32::from_bits(self.0)
    }
}
impl TryFrom<f32> for ShutterMetric {
    type Error = String;
    fn try_from(x: f32) -> Result<Self, String> {
        if !x.is_finite() || x < 0. {
            return Err("invalid shutter measurement".into());
        }
        Ok(Self(if x == 0. { 0 } else { x.to_bits() }))
    }
}
impl From<ShutterMetric> for f32 {
    fn from(v: ShutterMetric) -> Self {
        v.get()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShutterPhaseProof {
    pub slot: ClipboardSlotId,
    pub bank: CartridgeBank,
    pub driver: Option<ShutterDriver>,
    pub write_gain: ShutterMetric,
    pub read_gain: ShutterMetric,
    pub off_write_max_abs: ShutterMetric,
    pub off_read_max_abs: ShutterMetric,
    pub sibling_max_abs: ShutterMetric,
    pub disarmed_logits_max_abs: ShutterMetric,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurnAnchorProof {
    pub first_token: TurnAnchorBounds,
    pub endpoint: TurnAnchorBounds,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurnAnchorBounds {
    pub signed_state_floor: ShutterMetric,
    pub signed_read_floor: ShutterMetric,
    pub retained_state_drift: ShutterMetric,
    pub muted_logits_max_abs: ShutterMetric,
    pub sibling_max_abs: ShutterMetric,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifiedShutterReplay {
    pub installed_substrate_sha256: String,
    pub pin_executable_sha256: String,
    pub bank_payloads_sha256: String,
    pub request_sha256: String,
    pub raw_rows_sha256: String,
    pub runner_sha256: String,
    pub probes: Vec<ShutterPhaseProof>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub turn_anchors: BTreeMap<ClipboardSlotId, TurnAnchorProof>,
}
impl VerifiedShutterReplay {
    pub fn validate(
        &self,
        host: &RecurrentHost,
        routing: &BankRoutingPlan,
        installed_sha256: &str,
        bank_payloads_sha256: &str,
    ) -> Result<(), V2CompilerError> {
        host.validate()?;
        let digests = [
            &self.installed_substrate_sha256,
            &self.pin_executable_sha256,
            &self.bank_payloads_sha256,
            &self.request_sha256,
            &self.raw_rows_sha256,
            &self.runner_sha256,
        ];
        if self.installed_substrate_sha256 != installed_sha256
            || self.pin_executable_sha256 != host.pin_executable_sha256
            || self.bank_payloads_sha256 != bank_payloads_sha256
            || digests.iter().any(|s| !is_valid_sha256_hex(s))
        {
            return Err(invalid("shutter replay physical identity mismatch"));
        }
        let phases = routing.protocol.reachable_banks();
        let anchored = host
            .slots
            .iter()
            .filter(|slot| {
                slot.phase_roles
                    .contains_key(&CartridgeBank::PrefillSegment(
                        portia_core::PrefillSegmentKind::User,
                    ))
            })
            .map(|slot| slot.slot)
            .collect::<BTreeSet<_>>();
        if self.turn_anchors.keys().copied().collect::<BTreeSet<_>>() != anchored
            || self
                .turn_anchors
                .values()
                .flat_map(|proof| [&proof.first_token, &proof.endpoint])
                .any(|v| {
                    v.signed_state_floor.get() < 1.
                        || v.signed_read_floor.get() < 0.25
                        || v.retained_state_drift.get() > 1e-6
                        || v.sibling_max_abs.get() > 1e-6
                        || v.muted_logits_max_abs.get() > 1e-3
                })
        {
            return Err(invalid(
                "turn anchor fails physical transition or continuation controls",
            ));
        }
        let mut required = BTreeSet::new();
        for s in &host.slots {
            if s.phase_roles
                .keys()
                .any(|p| !routing.steered_banks.contains(p))
            {
                return Err(invalid("shutter active in unsteered phase"));
            }
            required.extend(phases.iter().map(|phase| (s.slot, *phase)));
        }
        for p in &self.probes {
            if !required.remove(&(p.slot, p.bank)) {
                return Err(invalid("duplicate or unreachable shutter probe"));
            }
            let s = host
                .slots
                .iter()
                .find(|s| s.slot == p.slot)
                .ok_or_else(|| invalid("unknown shutter slot"))?;
            let role = s.phase_roles.get(&p.bank);
            if p.driver.as_ref().map(|d| &d.role) != role
                || p.driver.as_ref().is_some_and(|d| {
                    d.slot_lo >= d.slot_hi
                        || d.layer >= s.layer
                        || !is_valid_sha256_hex(&d.coefficients_sha256)
                })
            {
                return Err(invalid(
                    "physical phase driver differs from installed register scope",
                ));
            }
            let write = role.is_some_and(|r| r.write());
            let read = role.is_some_and(|r| r.read());
            if (write && p.write_gain.get() < 1.)
                || (!role.is_some_and(|r| r.latch() && r.clear())
                    && p.off_write_max_abs.get() > 1e-6)
                || (read && p.read_gain.get() < 0.25)
                || (!read && p.off_read_max_abs.get() > 1e-3)
                || p.sibling_max_abs.get() > 1e-6
                || p.disarmed_logits_max_abs.get() > 1e-3
            {
                return Err(invalid(
                    "stock recurrent shutter fails its activity or containment margin",
                ));
            }
        }
        if !required.is_empty() {
            return Err(invalid(
                "shutter replay omits a reachable phase or physical slot",
            ));
        }
        Ok(())
    }
}
