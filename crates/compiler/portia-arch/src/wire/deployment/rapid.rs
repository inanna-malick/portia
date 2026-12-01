//! Source policy and physical omission evidence behind a diagnostic bank promotion to Base.
use super::{invalid, BankRoutingPlan};
use crate::{
    error::V2CompilerError,
    wire::fitting::{CompilationMode, CompilationReceipt, FitDisposition, FitOmission},
};
use portia_core::{provenance::is_valid_sha256_hex, CartridgeBank};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RapidBankProjection {
    pub declared: BankRoutingPlan,
    pub plan_sha256: String,
    pub allocation_sha256: String,
    /// Original allocation group ID → every constituent stage's explicit omission.
    pub omitted_banks: BTreeMap<CartridgeBank, BTreeMap<usize, BTreeMap<String, FitOmission>>>,
}

impl RapidBankProjection {
    pub fn effective_routing(&self) -> Result<BankRoutingPlan, V2CompilerError> {
        self.declared.validate()?;
        if !is_valid_sha256_hex(&self.plan_sha256) || !is_valid_sha256_hex(&self.allocation_sha256)
        {
            return Err(invalid("invalid Rapid bank projection source"));
        }
        let mut routing = self.declared.clone();
        let mut groups = BTreeSet::new();
        let mut stages = BTreeSet::new();
        for (&bank, census) in &self.omitted_banks {
            if !routing.steered_banks.remove(&bank) || census.is_empty() {
                return Err(invalid(
                    "Rapid bank projection requires authored steered groups",
                ));
            }
            for (&group, keys) in census {
                if !groups.insert(group)
                    || keys.is_empty()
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
