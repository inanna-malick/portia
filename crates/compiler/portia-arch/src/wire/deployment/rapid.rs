//! Source policy and physical omission evidence behind a diagnostic bank promotion to Base.
use super::{invalid, BankRoutingPlan};
use crate::{
    error::V2CompilerError,
    wire::fitting::{CompilationMode, CompilationReceipt, FitDisposition, FitOmission},
};
use portia_core::{provenance::is_valid_sha256_hex, CartridgeBank, MountPolicy};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

type OmittedBankGroups = BTreeMap<CartridgeBank, BTreeMap<usize, BTreeMap<String, FitOmission>>>;

/// Exact preimage of one group in the v1 physical allocation digest. Resource JSON
/// stays byte-exact across transports that reorder embedded object keys.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalGroupRecord {
    pub id: usize,
    pub members: Vec<usize>,
    pub predecessors: BTreeSet<usize>,
    pub mount: MountPolicy,
    pub layer: usize,
    pub slots: (usize, usize),
    pub inhibitors: Vec<usize>,
    pub resources: Vec<String>,
}

impl PhysicalGroupRecord {
    pub fn allocation_sha256(records: &[Self]) -> Result<String, V2CompilerError> {
        let mut hash = Sha256::new();
        hash.update(b"portia.physical.allocation.v1");
        for g in records {
            serde_json::to_writer(&mut hash, &(g.id, &g.members, &g.predecessors, g.mount, g.layer, g.slots.0, g.slots.1, &g.inhibitors)).map_err(invalid)?;
            for resource in &g.resources { hash.update(resource.as_bytes()); }
        }
        Ok(format!("{:x}", hash.finalize()))
    }

    /// The recurrent shutter owns its declared phases even when its head is static.
    pub fn steered_banks(&self) -> Result<BTreeSet<CartridgeBank>, V2CompilerError> {
        let mut banks = BTreeSet::new();
        if let MountPolicy::DynamicBank(bank) = self.mount { banks.insert(bank); }
        for resource in &self.resources {
            let value: serde_json::Value = serde_json::from_str(resource).map_err(invalid)?;
            if let Ok(clipboard) = crate::wire::PinIntentSpec::deserialize(&value) {
                banks.extend(clipboard.slots.iter().flat_map(|s| s.phase_roles.keys().copied()));
            }
        }
        Ok(banks)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RapidBankProjection {
    pub declared: BankRoutingPlan,
    pub plan_sha256: String,
    pub allocation_sha256: String,
    /// Original allocation group ID → every constituent stage's explicit omission.
    #[serde(deserialize_with = "omitted_bank_groups")]
    pub omitted_banks: OmittedBankGroups,
    /// A cross-phase owner needs the original allocation to authenticate the banks it drives.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allocation: Vec<PhysicalGroupRecord>,
}

fn omitted_bank_groups<'de, D: serde::Deserializer<'de>>(de: D) -> Result<OmittedBankGroups, D::Error> {
    use serde::de::Error;
    // An internally tagged worker reply buffers object keys as strings. Read the
    // same canonical decimal IDs in a standalone manifest and in that envelope.
    let banks = BTreeMap::<CartridgeBank, BTreeMap<String, _>>::deserialize(de)?;
    let mut result = BTreeMap::new();
    for (bank, groups) in banks {
        let mut parsed = BTreeMap::new();
        for (key, omissions) in groups {
            let id = key.parse::<usize>().map_err(D::Error::custom)?;
            if id.to_string() != key {
                return Err(D::Error::custom(format!("noncanonical allocation group ID {key:?}")));
            }
            parsed.insert(id, omissions);
        }
        result.insert(bank, parsed);
    }
    Ok(result)
}

impl RapidBankProjection {
    pub fn effective_routing(&self) -> Result<BankRoutingPlan, V2CompilerError> {
        self.declared.validate()?;
        if !is_valid_sha256_hex(&self.plan_sha256) || !is_valid_sha256_hex(&self.allocation_sha256)
        {
            return Err(invalid("invalid Rapid bank projection source"));
        }
        let mut routing = self.declared.clone();
        if !self.allocation.is_empty()
            && (PhysicalGroupRecord::allocation_sha256(&self.allocation)? != self.allocation_sha256
                || self.allocation.iter().enumerate().any(|(i,g)| g.id != i || g.members.is_empty() || g.resources.len() != g.members.len())) {
            return Err(invalid("Rapid omission witness differs from the registered physical allocation"));
        }
        let mounts: Vec<_> = self.allocation.iter().map(PhysicalGroupRecord::steered_banks).collect::<Result<_,_>>()?;
        let mut groups = BTreeMap::new();
        let mut stages = BTreeSet::new();
        for (&bank, census) in &self.omitted_banks {
            if !routing.steered_banks.remove(&bank) || census.is_empty() {
                return Err(invalid(
                    "Rapid bank projection requires authored steered groups",
                ));
            }
            if !mounts.is_empty() && census.keys().copied().ne(mounts.iter().enumerate().filter_map(|(id,banks)|banks.contains(&bank).then_some(id))) {
                return Err(invalid("Rapid omission differs from the phase's complete physical owner census"));
            }
            for (&group, keys) in census {
                if let Some(previous) = groups.insert(group, keys) {
                    if mounts.is_empty() || previous != keys { return Err(invalid("conflicting or unregistered multi-bank omission")); }
                    continue;
                }
                if keys.is_empty() || self.allocation.get(group).is_some_and(|g|g.members.len() != keys.len())
                    || keys.keys().any(|key| key.is_empty() || !stages.insert(key))
                {
                    return Err(invalid("ambiguous or empty Rapid group omission"));
                }
            }
            routing.declared_base_passthrough_banks.insert(bank);
        }
        routing.validate()?;
        Ok(routing)
    }

    pub(super) fn verify_compilation(
        &self,
        receipt: &CompilationReceipt,
    ) -> Result<(), V2CompilerError> {
        let physical = receipt
            .interference
            .as_ref()
            .ok_or_else(|| invalid("Rapid bank projection needs physical stage replay"))?;
        if receipt.mode != CompilationMode::WindTunnelRapid
            || self.plan_sha256 != receipt.plan_sha256
            || self.allocation_sha256 != physical.allocation_sha256
            || !self.allocation.is_empty() && self.allocation.len() != physical.allocated_groups
        {
            return Err(invalid(
                "Rapid bank projection differs from the authored plan or replay allocation",
            ));
        }
        physical
            .verify(&receipt.executable_sha256, &self.allocation_sha256)
            .map_err(invalid)?;
        for groups in self.omitted_banks.values() {
            for (group, keys) in groups {
                if !physical.omitted_groups.contains(group)
                    || keys.iter().any(|(key, &reason)| {
                        receipt.stages.get(key) != Some(&FitDisposition::Omitted { reason })
                    })
                {
                    return Err(invalid("Rapid bank projection contains a retained group or a different stage disposition"));
                }
            }
        }
        Ok(())
    }
}
