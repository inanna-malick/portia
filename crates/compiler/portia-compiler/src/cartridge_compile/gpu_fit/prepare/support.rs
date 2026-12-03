//! Determine which independently fitted SQL write openers have enough signed cursors.
use super::*;
use crate::ir::regalloc::{AllocatedWireLeaf, RegisterAllocationPlan};
use portia_core::{CartridgeBank, Mode, MountPolicy};

#[cfg(test)]
mod tests;

const MIN_POSITIVE_CURSORS: usize = 3;
const MIN_WORLDS: usize = 2;

impl FitEvidence {
    pub(crate) fn require_sealed_dml_support(
        &self,
        allocation: &RegisterAllocationPlan,
        mode: CompilationMode,
    ) -> Result<()> {
        if mode != CompilationMode::ReleaseSealed {
            return Ok(());
        }
        for wire in &allocation.allocated_wires {
            if let Some(reason) = self.dml_support_omission(wire)? {
                bail!(
                    "sealed compilation: {} has insufficient DML opener support ({reason:?}); requires at least {MIN_POSITIVE_CURSORS} distinct positive physical cursors and {MIN_WORLDS} disjoint worlds per fold",
                    wire.label
                );
            }
        }
        Ok(())
    }

    pub(crate) fn rapid_omitted_leaves(
        &self,
        allocation: &RegisterAllocationPlan,
        selection: &FitSelection,
    ) -> Result<BTreeSet<usize>> {
        let mut omitted = BTreeSet::new();
        for (index, wire) in allocation.allocated_wires.iter().enumerate() {
            if selection.disable.contains(&wire.label) || self.dml_support_omission(wire)?.is_some()
            {
                omitted.insert(index);
            }
        }
        Ok(omitted)
    }

    pub(super) fn dml_support_omission(
        &self,
        wire: &AllocatedWireLeaf,
    ) -> Result<Option<FitOmission>> {
        let Some(name) = wire.wire.leaf_name.as_deref() else {
            return Ok(None);
        };
        if wire.span.mount != MountPolicy::DynamicBank(CartridgeBank::ModePayload(Mode::Write))
            || name
                .strip_prefix("payload_write_opener_")
                .is_none_or(|id| id.parse::<u32>().is_err())
        {
            return Ok(None);
        }
        let key = if self.stages.contains_key(&wire.label) {
            &wire.label
        } else {
            name
        };
        let rows = self.stages.get(key).map(Vec::as_slice).unwrap_or_default();
        let registrations = self.physical_histories.rows.get(key);
        ensure!(
            registrations.is_none_or(|rs| rs.len() == rows.len()),
            "{key}: cursor and evidence counts differ"
        );
        let mut histories = [BTreeSet::new(), BTreeSet::new()];
        let mut worlds = [BTreeSet::new(), BTreeSet::new()];
        for (i, row) in self.fit_rows(key, rows)? {
            if row.role != EvidenceRole::Positive {
                continue;
            }
            let Some(id) = registrations.and_then(|rs| rs[i]) else {
                continue;
            };
            let tape = self
                .physical_histories
                .tapes
                .get(id)
                .context("DML opener cursor outside capture")?;
            ensure!(
                (tape.fold, tape.role, &tape.world_id, &tape.pack)
                    == (row.fold, row.role, &row.world_id, &row.pack),
                "{key}: DML opener cursor disagrees with signed evidence"
            );
            let fold = usize::from(row.fold == EvidenceFold::Guard);
            histories[fold].insert(tape.physical_cursor());
            worlds[fold].insert(&row.world_id);
        }
        ensure!(
            worlds[0].is_disjoint(&worlds[1]),
            "{key}: DML opener world crosses Fit and Guard folds"
        );
        Ok((histories.iter().any(|h| h.len() < MIN_POSITIVE_CURSORS)
            || worlds.iter().any(|w| w.len() < MIN_WORLDS))
        .then(|| FitOmission::InsufficientSupport {
            fit_histories: histories[0].len(),
            fit_worlds: worlds[0].len(),
            guard_histories: histories[1].len(),
            guard_worlds: worlds[1].len(),
        }))
    }
}
