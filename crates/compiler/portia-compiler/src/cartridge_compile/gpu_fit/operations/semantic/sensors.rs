//! Signed directions for the registered binary sensors that actually drive a semantic clipboard.
use super::super::super::*;
use crate::ir::regalloc::{AllocatedWireLeaf, RegisterAllocationPlan};
use crate::ir::{CaptureStageSpec, IrDocument, Organ, TriggerHandle};
use crate::lowering::{
    CaptureHistory, CaptureRegistry, InputHistories, ReceiverInput, StageEvidenceArchive,
    StagedFitRows,
};
use anyhow::{ensure, Context, Result};
use portia_arch::wire::{fitting::FitOmission, PulseDriver};
use portia_core::LayerIndex;
use std::collections::{BTreeMap, BTreeSet};

mod direction;
use direction::{measure, Observation};

/// Keyed by the allocated, scoped receiver. Empty sets are uninhabited duties.
#[derive(Default)]
pub(crate) struct SensorPairs(BTreeMap<String, BTreeSet<[usize; 2]>>);

impl SensorPairs {
    pub(crate) fn resolve(
        program: &FitProgram,
        evidence: &FitEvidence,
        alloc: &RegisterAllocationPlan,
    ) -> Result<Self> {
        let mut out = Self::default();
        let mut consumed = BTreeSet::new();
        if !program
            .kernels
            .iter()
            .any(|k| matches!(k.kernel, FitKernel::SemanticDarkControl { .. }))
        {
            ensure!(
                evidence.physical_histories.semantic_twins.is_empty(),
                "sensor registration requires an authored semantic operation"
            );
            return Ok(out);
        }
        let document = IrDocument::from_allocation(alloc);
        for op in &program.kernels {
            let [FitReceiver::Clipboard { leaf, slot }] = op.receivers.as_slice() else {
                continue;
            };
            ensure!(
                matches!(op.kernel, FitKernel::SemanticDarkControl { .. }),
                "unexpected non-semantic clipboard receiver"
            );
            let mut receivers = alloc
                .allocated_wires
                .iter()
                .filter(|w| &w.label == leaf || w.wire.leaf_name.as_ref() == Some(leaf));
            let pin = receivers.next().context("missing allocated clipboard")?;
            ensure!(
                receivers.next().is_none(),
                "ambiguous scoped clipboard receiver"
            );
            let Organ::PinIntent { clipboard } = pin.wire.organ() else {
                anyhow::bail!("semantic receiver is not a clipboard")
            };
            let s = clipboard
                .slots
                .iter()
                .find(|s| document.published_id(s.id) == Some(*slot))
                .context("semantic receiver names another slot")?;
            let control = evidence.physical_histories.semantic_twins.get(&op.key);
            let mut legal = BTreeSet::new();
            for driver in [&s.latch, &s.discharge, &s.read, &clipboard.span_close] {
                let PulseDriver::SemanticTwinDiode { locus } = driver else {
                    continue;
                };
                let predecessors =
                    &alloc.coalesced_groups[pin.coalesce_group_id].predecessor_groups;
                let readers = alloc.allocated_wires.iter().filter(|w| {
                    matches!(w.wire.organ(), Organ::ResidualRotation {target_dir, ..} if target_dir.is_empty())
                        && matches!(w.wire.trigger(), TriggerHandle::Locus(l) if l.id() == *locus)
                        && predecessors.contains(&w.coalesce_group_id)
                });
                for w in readers {
                    ensure!(
                        w.host_mlp_layer < clipboard.layer.get(),
                        "{}: semantic reader must precede its owning clipboard",
                        w.label
                    );
                    legal.insert(w.label.as_str());
                    let pairs = out.0.entry(w.label.clone()).or_default();
                    if let Some(source) = control.and_then(|c| c.sensors.get(&w.label)) {
                        pairs.extend(source);
                    }
                }
            }
            if let Some(control) = control {
                ensure!(
                    consumed.insert(&op.key)
                        && control.sensors.keys().all(|k| legal.contains(k.as_str())),
                    "{}: sensor registration outside the slot's allocated driver loci",
                    op.key
                );
            }
        }
        ensure!(
            consumed.len() == evidence.physical_histories.semantic_twins.len(),
            "sensor registration references an unauthored semantic operation"
        );
        for (leaf, pairs) in &out.0 {
            if pairs.is_empty() {
                continue;
            }
            let ids: BTreeSet<_> = pairs.iter().flatten().copied().collect();
            let rows = evidence
                .physical_histories
                .rows
                .get(leaf)
                .context("registered sensor lacks its scoped tape indices")?;
            let labels = evidence
                .stages
                .get(leaf)
                .context("registered sensor lacks its scoped roles")?;
            ensure!(
                rows.len() == labels.len(),
                "sensor role and tape count disagree"
            );
            let mut seen = BTreeSet::new();
            for (&id, label) in rows.iter().zip(labels) {
                let id = id.context("unobserved registered sensor tape")?;
                let h = evidence
                    .physical_histories
                    .tapes
                    .get(id)
                    .context("unknown sensor tape")?;
                ensure!(
                    EvidenceRow::from_history(label.row, h) == *label,
                    "sensor tape disagrees with signed stage role/world"
                );
                if h.role != EvidenceRole::Background {
                    ensure!(seen.insert(id), "duplicate registered sensor tape");
                }
            }
            ensure!(
                ids == seen,
                "sensor pairs do not cover the declared positive and negative rows"
            );
        }
        Ok(out)
    }

    pub(crate) fn validate_retained(
        &self, allocation: &RegisterAllocationPlan, omitted: &BTreeMap<usize, FitOmission>,
        histories: &PhysicalFitHistories,
    ) -> Result<()> {
        for wire in allocation.allocated_wires.iter().filter(|w| !omitted.contains_key(&w.coalesce_group_id)) {
            if let Some(pairs) = self.0.get(&wire.label) {
                direction::validate_pairs(pairs, histories)?;
            }
        }
        Ok(())
    }

    pub(crate) fn uninhabited(&self, leaf: &str, tapes: &[CaptureHistory]) -> bool {
        self.0.get(leaf).is_some_and(|p| {
            [EvidenceFold::Fit, EvidenceFold::Guard]
                .iter()
                .any(|&fold| !p.iter().any(|[i, _]| tapes[*i].fold == fold))
        })
    }

    pub(crate) fn archived_target(
        &self,
        w: &AllocatedWireLeaf,
        evidence: &FitEvidence,
        staged: Option<&StagedFitRows>,
        supplemental: &mut crate::ir::lowered_plan::SidecarRowMatrices,
    ) -> Result<Option<Vec<f64>>> {
        let Some(pairs) = self.0.get(&w.label) else {
            return Ok(None);
        };
        let captured =
            staged.context("semantic sensor needs its own predecessor residual capture")?;
        let archive = evidence
            .stage_replay
            .as_ref()
            .context("missing mounted semantic sensor archive")?;
        let arm = archive
            .stages
            .iter()
            .find(|s| s.receiver_groups.contains(&w.coalesce_group_id))
            .context("absent sensor predecessor stage")?;
        let rows = observed_archive(archive, captured)?;
        let fit = measure(pairs, &evidence.physical_histories, &rows, None)?;
        ensure!(
            captured.measured_targets.get(&w.label) == Some(&fit.axis),
            "{}: archived target differs from matched predecessor fit residuals",
            w.label
        );
        fit.record(w, &arm.predecessor, supplemental)?;
        Ok(Some(fit.axis))
    }
}

fn observed_archive<'a>(
    archive: &'a StageEvidenceArchive,
    rows: &'a StagedFitRows,
) -> Result<Vec<Observation<'a>>> {
    rows.on
        .iter()
        .map(|r| (true, r))
        .chain(rows.off.iter().map(|r| (false, r)))
        .map(|(on, r)| {
            let h = archive
                .histories
                .get(r.history_index)
                .context("invalid sensor stage history")?;
            ensure!(
                on == (h.role == EvidenceRole::Positive),
                "sensor stage history in incorrect residual hook"
            );
            Ok((h, r.residual.as_slice()))
        })
        .collect()
}

impl FitEvidence {
    /// Placement must test the same hooks and enrolled pairs used by the executable reader.
    pub fn semantic_sensor_pairs(
        &self,
        program: &FitProgram,
        allocation: &RegisterAllocationPlan,
    ) -> Result<BTreeMap<String, BTreeSet<[usize; 2]>>> {
        Ok(SensorPairs::resolve(program, self, allocation)?.0)
    }

    /// Calibrate a reader from the residual-after-attention hook on its allocated layer.
    /// On the deployed pass the predecessor's direction is fixed before testing its guard.
    pub fn bind_semantic_sensor_targets(
        &self,
        program: &FitProgram,
        alloc: &RegisterAllocationPlan,
        stage: &CaptureStageSpec,
        registry: &mut CaptureRegistry,
        histories: &[InputHistories],
        deployed: bool,
    ) -> Result<()> {
        let selection = SensorPairs::resolve(program, self, alloc)?;
        selection.bind_targets(&self.physical_histories, alloc, stage, registry, histories, deployed)
    }
}

impl SensorPairs {
    pub(crate) fn bind_targets(
        &self,
        source_histories: &PhysicalFitHistories,
        alloc: &RegisterAllocationPlan,
        stage: &CaptureStageSpec,
        registry: &mut CaptureRegistry,
        histories: &[InputHistories],
        deployed: bool,
    ) -> Result<()> {
        for w in &alloc.allocated_wires {
            let Some(pairs) = self.0.get(&w.label) else {
                continue;
            };
            if !stage.receiver_groups.contains(&w.coalesce_group_id) {
                continue;
            }
            let layer = LayerIndex::new(w.host_mlp_layer);
            let t = w.wire.trigger();
            let positive = &registry.resolve(t, layer)?.pos_residuals;
            let negative = registry.off_residuals(t, layer)?;
            let mut rows = Vec::new();
            for (hook, matrix, on) in [
                (ReceiverInput::Residual(t, layer), positive, true),
                (ReceiverInput::OffResidual(t, layer), negative, false),
            ] {
                let measured = &histories
                    .iter()
                    .find(|r| r.input == hook)
                    .context("missing matched sensor residual hook")?
                    .rows;
                ensure!(
                    measured.len() == matrix.nrows(),
                    "sensor residual history count mismatch"
                );
                for (i, h) in measured.iter().enumerate() {
                    ensure!(
                        on == (h.role == EvidenceRole::Positive),
                        "sensor role disagrees with mounted residual hook"
                    );
                    rows.push((h, matrix.row(i)));
                }
            }
            let fixed = deployed
                .then(|| registry.target_direction(&w.label, layer, &[], positive.hidden_dim()))
                .transpose()?;
            let fit = measure(pairs, source_histories, &rows, fixed)?;
            registry.bind_target_direction(&w.label, layer, fit.axis)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
