//! Record the actual final-logit difference for each legal alternative at its own BPE cursor.
use super::PayloadMarginReadout;
use crate::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole, FitEvidence, PayloadCorrectionDuty};
use crate::ir::{regalloc::RegisterAllocationPlan, CaptureStageSpec, Organ};
use crate::lowering::{InputHistories, ReceiverInput, StageReplay};
use crate::numerics::activation_sidecar::SidecarRows;
use crate::V2CompilerError;
use portia_arch::wire::stage_replay::PayloadGuardMargin;
use portia_core::{LayerIndex, MountPolicy};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub(crate) struct MeasuredPayloadMargin {
    readout: PayloadMarginReadout,
    logits: Vec<f64>,
}

pub(crate) type MeasuredPayloadMargins = BTreeMap<usize, Vec<MeasuredPayloadMargin>>;

fn bad(detail: impl Into<String>) -> V2CompilerError {
    V2CompilerError::WireIntegrity(detail.into())
}

/// Re-establish the original registration by physical token/bank prefix before fitting
/// from a detached archive. A matching number of scalar columns is insufficient.
pub(crate) fn verify_registration(
    evidence: &FitEvidence, allocation: &RegisterAllocationPlan,
) -> Result<(), V2CompilerError> {
    let Some(archive) = &evidence.stage_replay else {return Ok(())};
    for stage in &archive.stages {
        for &group in &stage.receiver_groups {
            let group = allocation.coalesced_groups.get(group).ok_or_else(|| bad("unknown archived receiver group"))?;
            for &leaf in &group.member_wire_indices {
                let wire = &allocation.allocated_wires[leaf];
                if wire.wire.leaf_name.as_deref().and_then(PayloadCorrectionDuty::from_leaf_name).is_none() {continue;}
                if evidence.payload_pairs_for_wire(wire).map_err(|e| bad(e.to_string()))?.is_none() {
                    return Err(bad("archived payload receiver has no measured source registration"));
                }
                for arm in std::iter::once(&stage.predecessor).chain(&stage.deployed) {
                    let registered = arm.payload_margins.get(&leaf).ok_or_else(||bad("archive lacks registered payload token comparisons"))?;
                    let pivot = arm.margin_receivers.get(&leaf).and_then(|&id| arm.inputs.get(id))
                        .ok_or_else(||bad("archive lacks registered payload pivot receiver"))?;
                    let expected = super::payload_readouts(evidence,wire,&archive.histories,&pivot.history_indices)?;
                    if expected.is_empty() || expected != *registered {return Err(bad("archived payload comparisons disagree with witnessed token pairs or tapes"));}
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn final_logit_pivots(stage: &CaptureStageSpec, allocation: &RegisterAllocationPlan) -> BTreeSet<ReceiverInput> {
    stage.receiver_groups.iter()
        .flat_map(|&group| &allocation.coalesced_groups[group].member_wire_indices)
        .filter_map(|&leaf| {
            let wire = &allocation.allocated_wires[leaf];
            PayloadCorrectionDuty::from_leaf_name(wire.wire.leaf_name.as_deref()?)?;
            Some(ReceiverInput::On(wire.wire.trigger(), LayerIndex::new(wire.host_mlp_layer)))
        }).collect()
}

pub(crate) fn archive<'a>(
    measured: &'a MeasuredPayloadMargins, views: &mut BTreeMap<String, SidecarRows<'a>>,
) -> BTreeMap<usize, Vec<PayloadMarginReadout>> {
    measured.iter().map(|(&leaf, traces)| {
        let rows = traces.iter().map(|trace| {
            views.insert(trace.readout.tensor_name(leaf), SidecarRows::Single(&trace.logits));
            trace.readout.clone()
        }).collect();
        (leaf, rows)
    }).collect()
}

pub(crate) fn restore(
    stage: &CaptureStageSpec, allocation: &RegisterAllocationPlan, histories: &[InputHistories],
    registrations: &BTreeMap<usize, Vec<PayloadMarginReadout>>, tensors: &mut BTreeMap<String, Vec<Vec<f64>>>,
) -> Result<MeasuredPayloadMargins, V2CompilerError> {
    let mut measured = BTreeMap::new();
    for (&leaf, readouts) in registrations {
        let wire = allocation.allocated_wires.get(leaf).ok_or_else(|| bad("unknown payload margin receiver"))?;
        let duty = wire.wire.leaf_name.as_deref().and_then(PayloadCorrectionDuty::from_leaf_name)
            .ok_or_else(|| bad("payload margins on an unrelated receiver"))?;
        if !stage.receiver_groups.contains(&wire.coalesce_group_id) || !matches!(wire.wire.organ(), Organ::ResidualRotation { .. })
            || wire.span.mount != MountPolicy::DynamicBank(duty.bank()) || readouts.is_empty() {
            return Err(bad("payload margins disagree with the installed receiver"));
        }
        let pivot = ReceiverInput::On(wire.wire.trigger(), LayerIndex::new(wire.host_mlp_layer));
        let histories = &histories.iter().find(|h| h.input == pivot).ok_or_else(|| bad("missing payload margin pivot"))?.rows;
        let mut covered = BTreeSet::new();
        let mut traces = Vec::new();
        for readout in readouts {
            if readout.pair.preferred == readout.pair.sampled || readout.ordinals.is_empty()
                || readout.ordinals.len() != readout.source_cursor_sha256.len()
                || !portia_core::provenance::is_valid_sha256_hex(&readout.acquisition_sha256)
                || readout.source_cursor_sha256.iter().any(|s| !portia_core::provenance::is_valid_sha256_hex(s))
                || readout.ordinals.windows(2).any(|w| w[0] >= w[1]) {
                return Err(bad("invalid pair or unordered payload pivot ordinals"));
            }
            for &i in &readout.ordinals {
                let h = histories.get(i).ok_or_else(|| bad("payload margin ordinal outside its measured pivot"))?;
                if h.role != EvidenceRole::Positive || h.spans.last().is_none_or(|s| s.requested_bank != duty.bank()) {
                    return Err(bad("payload margin references an unrelated role or bank"));
                }
                covered.insert(i);
            }
            let raw = tensors.remove(&readout.tensor_name(leaf)).ok_or_else(|| bad("missing or duplicate measured payload logit pair"))?;
            let n = readout.ordinals.len();
            if !(raw.len() == n && raw.iter().all(|r| r.len()==1) || matches!(raw.as_slice(),[row] if row.len()==n)) {
                return Err(bad("wrong number of measured payload logits"));
            }
            let logits: Vec<_> = raw.into_iter().flatten().collect();
            if !logits.iter().all(|value| value.is_finite()) {return Err(bad("nonfinite payload logits"));}
            traces.push(MeasuredPayloadMargin { readout: readout.clone(), logits });
        }
        if !covered.into_iter().eq(0..histories.len()) {return Err(bad("payload margin register omits a positive pivot"));}
        measured.insert(leaf,traces);
    }
    Ok(measured)
}

pub(crate) fn hash(measured: &MeasuredPayloadMargins, hash: &mut Sha256) -> Result<(), V2CompilerError> {
    for (&leaf, traces) in measured {
        for trace in traces {
            hash.update(b"payload margin");
            serde_json::to_writer(&mut *hash, &(leaf,&trace.readout)).map_err(|e| bad(e.to_string()))?;
            for logit in &trace.logits { hash.update(logit.to_le_bytes()); }
        }
    }
    Ok(())
}

pub(crate) fn guard(
    stage: &CaptureStageSpec, allocation: &RegisterAllocationPlan, groups: &BTreeSet<usize>, (reference, deployed): (&StageReplay, &StageReplay),
    before: &MeasuredPayloadMargins, after: &MeasuredPayloadMargins,
) -> Result<Vec<PayloadGuardMargin>, V2CompilerError> {
    let mut receipts = Vec::new();
    let required: BTreeSet<_> = stage.receiver_groups.iter()
        .flat_map(|&group| &allocation.coalesced_groups[group].member_wire_indices)
        .copied().filter(|&leaf| allocation.allocated_wires[leaf].wire.leaf_name.as_deref()
            .is_some_and(|name| PayloadCorrectionDuty::from_leaf_name(name).is_some()))
        .collect();
    if !required.iter().eq(before.keys()) || before.keys().ne(after.keys()) {
        return Err(bad("missing paired payload logit observation for a fitted receiver"));
    }
    for (&leaf, actual) in after {
        let w = &allocation.allocated_wires[leaf];
        if !groups.contains(&w.coalesce_group_id) {return Err(bad("payload guard did not mount its receiver"));}
        let baseline = &before[&leaf];
        let pivot = ReceiverInput::On(w.wire.trigger(), LayerIndex::new(w.host_mlp_layer));
        let histories = &reference.histories.iter().find(|h| h.input==pivot).ok_or_else(|| bad("missing predecessor payload guard pivot"))?.rows;
        let deployed_histories = &deployed.histories.iter().find(|h| h.input==pivot).ok_or_else(|| bad("missing deployed payload guard pivot"))?.rows;
        if actual.len()!=baseline.len() {return Err(bad("payload contrasts changed between interventions"));}
        let start = receipts.len();
        for (a,b) in baseline.iter().zip(actual) {
            if a.readout != b.readout || a.logits.len()!=b.logits.len() || a.logits.len()!=a.readout.ordinals.len() {
                return Err(bad("payload pairs or ordered pivot ordinals changed between interventions"));
            }
            for ((&ordinal, source_sha), (&predecessor_margin, &deployed_margin)) in
                a.readout.ordinals.iter().zip(&a.readout.source_cursor_sha256).zip(a.logits.iter().zip(&b.logits)) {
                let h = histories.get(ordinal).ok_or_else(|| bad("missing payload guard history"))?;
                if h.fold != EvidenceFold::Guard {continue;}
                let installed = deployed_histories.get(ordinal).ok_or_else(|| bad("missing deployed payload guard history"))?;
                if !h.same_requested_cursor(installed) {return Err(bad("deployed payload guard observed a different requested cursor"));}
                let receipt = PayloadGuardMargin { receiver: w.label.clone(), world_id: h.world_id.clone(),
                    cursor_sha256:source_sha.clone(), acquisition_sha256:a.readout.acquisition_sha256.clone(),
                    predecessor_cursor_sha256:h.cursor_sha256()?, deployed_cursor_sha256:installed.cursor_sha256()?,
                    preferred:a.readout.pair.preferred,
                    sampled:a.readout.pair.sampled, predecessor_margin, deployed_margin };
                if !receipt.passes() {
                    return Err(bad(format!("{} world {} cursor {}: preferred {} vs sampled {}, held-out logit margin {predecessor_margin} -> {deployed_margin}",
                        w.label, receipt.world_id, receipt.cursor_sha256, receipt.preferred, receipt.sampled)));
                }
                receipts.push(receipt);
            }
        }
        if receipts.len() == start {return Err(bad("payload correction lacks held-out paired logits"));}
    }
    Ok(receipts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge_compile::gpu_fit::PayloadTokenPair;
    use crate::ir::{regalloc::allocate_neural_registers, HostSpan, Locus};
    use crate::lowering::{CaptureBankSpan, CaptureHistory};
    use crate::numerics::sod::ChordalAngleRad;
    use portia_core::{CartridgeBank, Mode, TokenId};

    #[test]
    fn mounted_payload_guard_checks_each_held_out_pair_at_its_positive_pivot() -> anyhow::Result<()> {
        let layer = LayerIndex::new(1);
        let duty = PayloadCorrectionDuty::Read;
        let locus = Locus::new();
        let circuit = locus.rotates_to(layer, vec![1.,0.], ChordalAngleRad::new(0.07))
            .named(duty.leaf_name()).mounted_on(HostSpan::mode_payload(Mode::Read));
        let allocation = allocate_neural_registers(&circuit, 2)?;
        let stage = &circuit.capture_plan()?.stages[0];
        let pair = |sampled| PayloadTokenPair { preferred:TokenId::new(4), sampled:TokenId::new(sampled) };
        let history = |fold, id| CaptureHistory {
            world_id:format!("root-{id}"), pack:"journal".into(), fold, role:EvidenceRole::Positive,
            spans:vec![CaptureBankSpan {requested_bank:CartridgeBank::OrientTrunk,bank:CartridgeBank::Base,token_ids:vec![1]},
                CaptureBankSpan {requested_bank:duty.bank(),bank:CartridgeBank::Base,token_ids:vec![id]}], intervention:None,
        };
        let replay = StageReplay { executable_sha256:None, histories:vec![InputHistories {
            input:ReceiverInput::On(locus.into(),layer), rows:vec![history(EvidenceFold::Fit,10),history(EvidenceFold::Guard,11)]
        }]};
        let groups = replay.deployed_groups(stage, &allocation);
        assert_eq!(groups,stage.receiver_groups);
        let mut original = replay.histories[0].rows.clone();
        let mut deployed = replay.clone();
        for h in &mut original { h.spans[0].bank = CartridgeBank::OrientTrunk; }
        for h in &mut deployed.histories[0].rows { h.spans[1].bank = duty.bank(); }
        let comparisons = [(0, [pair(5)].into()), (1, [pair(5), pair(6)].into())].into();
        let acquisition_sha = "a".repeat(64);
        let readouts = super::super::match_payload_forks(&comparisons, &original, &replay.histories[0].rows, &[0,1], &acquisition_sha)?;
        let names = [readouts[0].tensor_name(0), readouts[1].tensor_name(0)];
        let registrations = [(0, readouts)].into();
        let measure = |a,b| {
            let mut tensors = [(names[0].clone(),vec![vec![-7.],vec![a]]), (names[1].clone(),vec![vec![b]])].into();
            restore(stage, &allocation, &replay.histories, &registrations,&mut tensors)
        };
        let isolated = measure(-1.,0.25)?;
        let improved = measure(0.25,0.5)?;
        let arms = (&replay, &deployed);
        let receipt = guard(stage,&allocation,&groups,arms,&isolated,&improved)?;
        assert_eq!(receipt.len(),2);
        assert!(receipt.iter().all(|row| row.world_id=="root-11"));
        assert_eq!(receipt[0].predecessor_margin,-1.);
        assert_eq!(receipt[1].sampled,TokenId::new(6));
        assert_eq!(receipt[0].acquisition_sha256, acquisition_sha);
        assert_eq!(receipt[0].cursor_sha256, original[1].cursor_sha256()?);
        assert_eq!(receipt[0].predecessor_cursor_sha256, replay.histories[0].rows[1].cursor_sha256()?);
        assert_eq!(receipt[0].deployed_cursor_sha256, deployed.histories[0].rows[1].cursor_sha256()?);
        assert_ne!(receipt[0].cursor_sha256, receipt[0].predecessor_cursor_sha256);
        assert_ne!(receipt[0].predecessor_cursor_sha256, receipt[0].deployed_cursor_sha256);
        assert!(guard(stage,&allocation,&groups,arms,&isolated,&measure(0.25,0.1)?).is_err());
        assert!(guard(stage,&allocation,&groups,arms,&isolated,&measure(0.,0.5)?).is_err());
        assert!(guard(stage,&allocation,&BTreeSet::new(),arms,&isolated,&improved).is_err());
        Ok(())
    }
}
