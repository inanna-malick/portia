//! Derive diagnostic Base routing from the original physical register census.
use super::super::PreparedFit;
use anyhow::{bail, ensure, Context, Result};
use portia_arch::wire::{
    deployment::{PhysicalGroupRecord, RapidBankProjection},
    fitting::{CompilationMode, FitDisposition},
    stage_replay::StageInterferenceReport,
    WireCartridgeManifestJson,
};
use portia_core::{CartridgeBank, MountPolicy};
use std::collections::{BTreeMap, BTreeSet};

impl PreparedFit {
    pub(super) fn rapid_bank_projection(
        &self,
        candidate: &WireCartridgeManifestJson,
        measured: Option<&StageInterferenceReport>,
    ) -> Result<Option<RapidBankProjection>> {
        let Some(declared) = &self.routing else {
            return Ok(None);
        };
        let present: BTreeSet<_> = candidate.banks.keys().map(|key| key.bank()).collect();
        if self.request.compilation_mode != CompilationMode::WindTunnelRapid
            || measured.is_none_or(|proof| proof.omitted_groups.is_empty())
        {
            return Ok(None);
        }
        ensure!(
            present.is_subset(&declared.steered_banks),
            "candidate has a bank outside the authored stage policy"
        );
        let replay =
            measured.context("absent steered bank requires a sparse signed physical replay")?;
        let allocation = self.allocation.physical_records(&(0..self.allocation.coalesced_groups.len()).collect())?;
        let allocation_sha256 = PhysicalGroupRecord::allocation_sha256(&allocation)?;
        replay
            .verify(&candidate.physical_executable_sha256()?, &allocation_sha256)
            .map_err(anyhow::Error::msg)?;
        let absent: BTreeSet<_> = declared
            .steered_banks
            .difference(&present)
            .copied()
            .collect();
        let mut omitted_banks: BTreeMap<CartridgeBank, BTreeMap<_, _>> = BTreeMap::new();
        let mut recurrent = false;
        for group in &allocation {
            let banks = group.steered_banks()?;
            let missing: Vec<_> = absent.intersection(&banks).copied().collect();
            if missing.is_empty() { continue; }
            ensure!(
                replay.omitted_groups.contains(&group.id),
                "absent {missing:?} payload for retained physical group {}", group.id
            );
            let mut stages = BTreeMap::new();
            for &wire in &group.members {
                let key = self
                    .wire_stage_keys
                    .get(wire)
                    .context("allocation lacks its registered stage key")?;
                let Some(FitDisposition::Omitted { reason }) = self.outcomes.get(key) else {
                    bail!(
                        "absent {missing:?} group {} requires an explicit omission for stage {key}", group.id
                    );
                };
                stages.insert(key.clone(), *reason);
            }
            for bank in missing {
                recurrent |= group.mount != MountPolicy::DynamicBank(bank);
                omitted_banks.entry(bank).or_default().insert(group.id, stages.clone());
            }
        }
        ensure!(
            omitted_banks.keys().copied().collect::<BTreeSet<_>>() == absent,
            "missing steered bank has no authored physical group to omit"
        );
        Ok(Some(RapidBankProjection {
            declared: declared.clone(),
            plan_sha256: self.request.plan_sha256.clone(),
            allocation_sha256,
            omitted_banks,
            allocation: if recurrent { allocation } else { Vec::new() },
        }))
    }
}
