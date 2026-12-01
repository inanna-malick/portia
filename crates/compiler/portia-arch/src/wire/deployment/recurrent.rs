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
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecurrentHost {
    pub pin_executable_sha256: String,
    pub slots: Vec<RecurrentHostSlot>,
    /// Other private registers installed alongside the shutter remain observable as controls.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub protected_siblings: Vec<ClipboardSlotPlacement>,
}
impl RecurrentHost {
    pub fn validate(&self) -> Result<(), V2CompilerError> {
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
pub struct VerifiedShutterReplay {
    pub installed_substrate_sha256: String,
    pub pin_executable_sha256: String,
    pub bank_payloads_sha256: String,
    pub request_sha256: String,
    pub raw_rows_sha256: String,
    pub runner_sha256: String,
    pub probes: Vec<ShutterPhaseProof>,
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
