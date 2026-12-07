//! Hardware replay evidence for one grouped receiver pass.
use super::{HeadwindGuard, PinReceiver};
use crate::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole};
use crate::error::V2CompilerError;
use crate::ir::regalloc::RegisterAllocationPlan;
use crate::ir::{CaptureStageSpec, KeySpanLocus, TriggerHandle};
use crate::lowering::tables::CaptureRegistry;
use crate::numerics::StateMatrix;
pub use portia_arch::wire::stage_replay::{StageInterferenceReceipt, StageInterferenceReport};
use portia_arch::ir_id::ClipboardSlotId;
use portia_core::{CartridgeBank, LayerIndex, MountPolicy};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StagePass {
    Predecessors,
    Deployed,
}

/// Complete Rust-allocated mount offered to the backend. On the deployed pass the
/// backend replays the exact cursor histories captured on the isolated intervention.
#[derive(Debug)]
pub struct StageCaptureRequest<'a> {
    pub resident: &'a super::StageResident,
    pub pass: StagePass,
    pub stage: &'a CaptureStageSpec,
    pub allocation: &'a RegisterAllocationPlan,
    pub mounted_groups: &'a BTreeSet<usize>,
    pub replay_histories: Option<&'a [InputHistories]>,
}

/// Contiguous tokens actually consumed under one bank, including the receiver cursor.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CaptureBankSpan {
    /// The phase selected by the protocol before installing a particular executable.
    pub requested_bank: CartridgeBank,
    /// The bank physically selected for these tokens in this observation.
    pub bank: CartridgeBank,
    pub token_ids: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiverInput {
    On(TriggerHandle, LayerIndex),
    Residual(TriggerHandle, LayerIndex),
    Off(TriggerHandle, LayerIndex),
    OffResidual(TriggerHandle, LayerIndex),
    Pin(PinReceiver),
    HeadwindGuard(TriggerHandle, LayerIndex, HeadwindGuard),
    NaturalKey(KeySpanLocus, LayerIndex),
    BackgroundKey(KeySpanLocus, LayerIndex),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CaptureHistory {
    pub world_id: String,
    pub pack: String,
    pub fold: EvidenceFold,
    pub role: EvidenceRole,
    pub spans: Vec<CaptureBankSpan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intervention: Option<super::SiblingForward>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PhysicalCursor<'a> {
    world: &'a str,
    pack: &'a str,
    fold: EvidenceFold,
    intervention: Option<&'a super::SiblingForward>,
    spans: &'a [CaptureBankSpan],
}

impl CaptureHistory {
    /// Hash the complete recorded tape with its world, role, fold and physically resolved banks.
    pub fn cursor_sha256(&self) -> Result<String, V2CompilerError> {
        let bytes = serde_json::to_vec(self).map_err(|e| err(e.to_string()))?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }

    fn same_origin(&self, other: &Self) -> bool {
        self.world_id == other.world_id
            && self.pack == other.pack
            && self.fold == other.fold
            && self.intervention == other.intervention
    }

    /// Leaves can classify an identical physical cursor differently for their own supervision.
    pub(crate) fn physical_cursor(&self) -> PhysicalCursor<'_> {
        PhysicalCursor {
            world: &self.world_id,
            pack: &self.pack,
            fold: self.fold,
            intervention: self.intervention.as_ref(),
            spans: &self.spans,
        }
    }

    pub(crate) fn same_physical_cursor(&self, other: &Self) -> bool {
        self.physical_cursor() == other.physical_cursor()
    }

    /// Match the source trajectory across physically different stage projections.
    pub fn same_requested_cursor(&self, other: &Self) -> bool {
        self.same_origin(other) && self.role == other.role
            && self.spans.len() == other.spans.len()
            && self
                .spans
                .iter()
                .zip(&other.spans)
                .all(|(a, b)| a.requested_bank == b.requested_bank && a.token_ids == b.token_ids)
    }

    /// A causal shutter arm changes only the bank of the final armed interval.
    /// Span lengths can differ when the control continues its preceding bank.
    fn same_shutter_input(&self, disarmed: &Self) -> bool {
        let Some((active, before)) = self.spans.split_last() else { return false };
        let Some(control_bank) = disarmed.spans.last().map(|s| s.requested_bank) else { return false };
        if self.intervention != disarmed.intervention {
            return false;
        }
        let mut control = disarmed.spans.iter().flat_map(|s| {
            s.token_ids.iter().map(move |&id| (s.requested_bank, s.bank, id))
        });
        for span in before {
            for &id in &span.token_ids {
                if control.next() != Some((span.requested_bank, span.bank, id)) {
                    return false;
                }
            }
        }
        active.token_ids.iter().all(|&id| {
            control.next().is_some_and(|(bank, _, token)| bank == control_bank && token == id)
        }) && control.next().is_none()
    }

    pub(crate) fn verify_requested_banks(
        &self,
        routing: &portia_arch::wire::deployment::BankRoutingPlan,
    ) -> Result<(), V2CompilerError> {
        for span in &self.spans {
            if !routing.steered_banks.contains(&span.requested_bank)
                && !routing.declared_base_passthrough_banks.contains(&span.requested_bank)
            {
                return Err(err(format!("requested source bank {} is outside the registered protocol", span.requested_bank)));
            }
        }
        Ok(())
    }

    pub(crate) fn verify_effective_banks(
        &self,
        installed: &BTreeSet<CartridgeBank>,
    ) -> Result<(), V2CompilerError> {
        for span in &self.spans {
            let expected = if installed.contains(&span.requested_bank) {
                span.requested_bank
            } else {
                CartridgeBank::Base
            };
            if expected != span.bank {
                return Err(err(format!("requested {:?} resolves to {expected:?} under the projected executable, worker observed {:?}", span.requested_bank, span.bank)));
            }
        }
        if self.spans.is_empty()
            || self.spans.iter().any(|s| s.token_ids.is_empty())
            || self
                .spans
                .windows(2)
                .any(|w| w[0].requested_bank == w[1].requested_bank)
        {
            return Err(err("empty or uncoalesced physical bank history"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputHistories {
    pub input: ReceiverInput,
    /// One physical token/bank history per matrix row, in capture order.
    pub rows: Vec<CaptureHistory>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageReplay {
    /// Measured installed executable on the worker; None indicates the unmodified checkpoint.
    pub executable_sha256: Option<String>,
    pub histories: Vec<InputHistories>,
}

fn err(reason: impl Into<String>) -> V2CompilerError {
    V2CompilerError::InvalidConfig {
        context: "physical capture replay",
        reason: reason.into(),
    }
}

pub(super) fn installed_banks(
    manifest: Option<&crate::wire::WireCartridgeManifestJson>,
) -> BTreeSet<CartridgeBank> {
    manifest
        .into_iter()
        .flat_map(|m| &m.banks)
        .filter(|(_, layers)| layers.values().any(|rows| !rows.is_empty()))
        .map(|(key, _)| key.bank())
        .collect()
}

/// The requested protocol phase of a physical receiver, independent of how that phase
/// resolves to weights in the stock or projected checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReceiverCursor {
    Mounted(MountPolicy),
    DisarmedCarrier { slot: ClipboardSlotId, group: usize },
    EarlierKey,
}

impl ReceiverCursor {
    pub(super) fn verify(
        self,
        requested: CartridgeBank,
        alloc: &RegisterAllocationPlan,
    ) -> Result<(), V2CompilerError> {
        match self {
            Self::Mounted(mount) if !mount.co_mounted_with(MountPolicy::DynamicBank(requested)) =>
                Err(err("wrong receiver bank at the physical cursor")),
            Self::DisarmedCarrier { slot, .. } if alloc.allocated_wires.iter().any(|leaf| {
                matches!(leaf.wire.organ(), crate::ir::Organ::PhaseCarrier { installed_slot, .. } if *installed_slot == slot)
                    && leaf.span.mount == MountPolicy::DynamicBank(requested)
            }) => Err(err("carrier control ends in an armed requested bank of its register")),
            Self::Mounted(_) | Self::DisarmedCarrier { .. } | Self::EarlierKey => Ok(()),
        }
    }
}

impl CaptureStageSpec {
    /// Only a signed disarmed arm with the same physical prefix certifies shutter isolation.
    /// Background observations remain available without contributing a causal pair.
    pub(super) fn verify_carrier_controls<'a>(
        &self,
        alloc: &RegisterAllocationPlan,
        mut rows: impl FnMut(ReceiverInput) -> Option<Vec<&'a CaptureHistory>>,
    ) -> Result<(), V2CompilerError> {
        for &id in &self.receiver_groups {
            let g = &alloc.coalesced_groups[id];
            if !matches!(alloc.allocated_wires[g.member_wire_indices[0]].wire.organ(), crate::ir::Organ::PhaseCarrier { .. }) {
                continue;
            }
            let layer = LayerIndex::new(g.host_mlp_layer);
            let armed = rows(ReceiverInput::On(g.trigger, layer)).ok_or_else(|| err("missing armed carrier rows"))?;
            let disarmed = rows(ReceiverInput::Off(g.trigger, layer)).ok_or_else(|| err("missing disarmed carrier rows"))?;
            let mut cohorts: BTreeMap<_, (Vec<_>, Vec<_>)> = BTreeMap::new();
            for h in armed {
                if h.role != EvidenceRole::Positive {
                    return Err(err("armed carrier cursor lacks positive source supervision"));
                }
                cohorts.entry((&h.pack, &h.world_id, h.fold)).or_default().0.push(h);
            }
            for h in disarmed {
                match h.role {
                    EvidenceRole::Negative => cohorts.entry((&h.pack, &h.world_id, h.fold)).or_default().1.push(h),
                    EvidenceRole::Background => {}
                    EvidenceRole::Positive => return Err(err("disarmed carrier cursor has positive source supervision")),
                }
            }
            if cohorts.is_empty() || cohorts.values().any(|(on, off)| {
                on.iter().any(|a| !off.iter().any(|b| a.same_shutter_input(b)))
                    || off.iter().any(|b| !on.iter().any(|a| a.same_shutter_input(b)))
            }) {
                return Err(err("carrier controls require paired BPE prefixes and identical physical history before the shutter switch"));
            }
        }
        Ok(())
    }

    fn visit_receivers(&self, alloc: &RegisterAllocationPlan, mut record: impl FnMut(ReceiverInput, ReceiverCursor)) {
        for &id in &self.receiver_groups {
            let g = &alloc.coalesced_groups[id];
            let layer = LayerIndex::new(g.host_mlp_layer);
            let in_mount = ReceiverCursor::Mounted(g.mount_policy);
            let control = match (&alloc.allocated_wires[g.member_wire_indices[0]].wire.organ, g.mount_policy) {
                (crate::ir::Organ::PhaseCarrier { installed_slot, .. }, MountPolicy::DynamicBank(_)) =>
                    ReceiverCursor::DisarmedCarrier { slot: *installed_slot, group: id },
                _ => in_mount,
            };
            let mut triggers = vec![(g.trigger, layer, control)];
            // Resolve priority through authored occurrence order, never through transient symbol numbering.
            triggers.extend(
                alloc
                    .allocated_wires
                    .iter()
                    .filter(|w| g.inhibited_by.iter().any(|r| r.label == w.label))
                    .map(|w| (w.wire.trigger(), w.host_mlp_layer.into(), in_mount)),
            );
            for &i in &g.member_wire_indices {
                match alloc.allocated_wires[i].wire.organ() {
                    crate::ir::Organ::DampHeadwind { passed_twin, .. } => {
                        triggers.push(((*passed_twin).into(), layer, in_mount));
                        for role in [
                            HeadwindGuard::Failed,
                            HeadwindGuard::Passed,
                            HeadwindGuard::Background,
                        ] {
                            record(ReceiverInput::HeadwindGuard(g.trigger, layer, role), in_mount);
                        }
                    }
                    crate::ir::Organ::ReflexGateClamp {
                        benign_contrast: Some(l),
                        ..
                    } => triggers.push(((*l).into(), layer, in_mount)),
                    crate::ir::Organ::SubmergedPointer {
                        window,
                        actuation: crate::ir::PointerActuation::AttendNaturalKeys { key_span, .. },
                        ..
                    } => {
                        record(ReceiverInput::NaturalKey(*key_span, window.target_gqa()), ReceiverCursor::EarlierKey);
                        record(ReceiverInput::BackgroundKey(*key_span, window.target_gqa()), ReceiverCursor::EarlierKey);
                    }
                    crate::ir::Organ::PinIntent { clipboard } => {
                        for port in PinReceiver::declarations(id, clipboard) {
                            record(ReceiverInput::Pin(port), in_mount);
                        }
                    }
                    _ => (),
                }
            }
            for (trig, l, off_cursor) in triggers {
                record(ReceiverInput::On(trig, l), in_mount);
                record(ReceiverInput::Residual(trig, l), in_mount);
                record(ReceiverInput::Off(trig, l), off_cursor);
                record(ReceiverInput::OffResidual(trig, l), off_cursor);
            }
        }
    }

    /// Array selectors in physical group/leaf order, invariant under process-local symbol allocation.
    pub fn receiver_inputs(&self, alloc: &RegisterAllocationPlan) -> Vec<ReceiverInput> {
        let mut order = Vec::new();
        let mut seen = BTreeSet::new();
        self.visit_receivers(alloc, |input, _| {
            if seen.insert(input) { order.push(input); }
        });
        order
    }

    pub(super) fn receiver_cursors(&self, alloc: &RegisterAllocationPlan) -> Result<BTreeMap<ReceiverInput, ReceiverCursor>, V2CompilerError> {
        let mut policies = BTreeMap::new();
        let mut conflict = None;
        self.visit_receivers(alloc, |input, cursor| {
            if policies.insert(input, cursor).is_some_and(|other| other != cursor) {
                conflict = Some(input);
            }
        });
        if let Some(input) = conflict {
            return Err(err(format!("shared receiver {input:?} requires incompatible physical bank or register controls")));
        }
        Ok(policies)
    }
    pub fn input_shapes(
        &self,
        registry: &CaptureRegistry,
        allocation: &RegisterAllocationPlan,
    ) -> Result<BTreeMap<ReceiverInput, usize>, V2CompilerError> {
        self.receiver_inputs(allocation)
            .into_iter()
            .map(|k| Ok((k, k.matrix(registry)?.nrows())))
            .collect()
    }
}

impl ReceiverInput {
    pub(super) fn matrix(self, r: &CaptureRegistry) -> Result<&StateMatrix, V2CompilerError> {
        Ok(match self {
            Self::On(t, l) => &r.resolve(t, l)?.on_cursor_pre_mlp,
            Self::Residual(t, l) => &r.resolve(t, l)?.pos_residuals,
            Self::Off(t, l) => &r.resolve(t, l)?.off_cursor_pre_mlp,
            Self::OffResidual(t, l) => r.off_residuals(t, l)?,
            Self::NaturalKey(k, l) => &r.resolve_key_span(k, l)?.target_key_residuals,
            Self::BackgroundKey(k, l) => &r.resolve_key_span(k, l)?.background_key_residuals,
            Self::Pin(p) => r.pin_receiver(p)?,
            Self::HeadwindGuard(t, l, role) => {
                let capture = r
                    .headwind
                    .get(&(t, l))
                    .ok_or_else(|| err("missing held-out headwind receiver states"))?;
                match role {
                    HeadwindGuard::Failed => &capture.failed,
                    HeadwindGuard::Passed => &capture.passed,
                    HeadwindGuard::Background => &capture.background,
                }
            }
        })
    }
}

impl StageReplay {
    pub(super) fn verify(
        &mut self,
        expected: Option<&str>,
        installed_banks: &BTreeSet<CartridgeBank>,
        stage: &CaptureStageSpec,
        registry: &CaptureRegistry,
        stages: &[CaptureStageSpec],
        alloc: &RegisterAllocationPlan,
    ) -> Result<(), V2CompilerError> {
        if self.executable_sha256.as_deref() != expected {
            return Err(err("worker used a different staged executable"));
        }
        let order = stage.receiver_inputs(alloc);
        let cursors = stage.receiver_cursors(alloc)?;
        let ordinals: BTreeMap<_, _> = order.iter().enumerate().map(|(i, k)| (*k, i)).collect();
        self.histories
            .sort_by_key(|h| ordinals.get(&h.input).copied());
        let shapes = stage.input_shapes(registry, alloc)?;
        if self.histories.len() != shapes.len() || order.len() != shapes.len() {
            return Err(err("incomplete receiver row histories"));
        }
        let by_input: BTreeMap<_, _> = self
            .histories
            .iter()
            .map(|h| (h.input, h.rows.as_slice()))
            .collect();
        // Explicit sequential duties must occur in the supplied history. Other retained
        // writers are mounted for their physical influence whenever the tape selects them.
        let ordered_transitions: BTreeSet<_> = stage.receiver_groups.iter().flat_map(|&id|
            alloc.coalesced_groups[id].predecessor_groups.intersection(&stage.predecessor_groups).copied()
        ).collect();
        for &id in &stage.receiver_groups {
            let group = &alloc.coalesced_groups[id];
            let layer = LayerIndex::new(group.host_mlp_layer);
            let t = group.trigger;
            if let crate::ir::Organ::DampHeadwind {
                passed_twin,
                wrong_minus_right,
                ..
            } = alloc.allocated_wires[group.member_wire_indices[0]]
                .wire
                .organ()
            {
                let pass = (*passed_twin).into();
                let source = &registry.headwind[&(t, layer)];
                source.verify_fit(
                    &registry.resolve(t, layer)?.on_cursor_pre_mlp,
                    &registry.resolve(pass, layer)?.on_cursor_pre_mlp,
                    &registry.resolve(t, layer)?.off_cursor_pre_mlp,
                    registry.target_direction(
                        &alloc.allocated_wires[group.member_wire_indices[0]].label,
                        layer,
                        wrong_minus_right,
                        source.failed.hidden_dim(),
                    )?,
                )?;
                let e = &source.provenance;
                for (k, worlds) in [
                    (ReceiverInput::On(t, layer), &e.fit_failed),
                    (ReceiverInput::On(pass, layer), &e.fit_passed),
                    (ReceiverInput::Off(t, layer), &e.fit_background),
                ] {
                    let rows = by_input
                        .get(&k)
                        .ok_or_else(|| err("missing headwind calibration origins"))?;
                    if rows.len() != worlds.len()
                        || !rows
                            .iter()
                            .zip(worlds)
                            .all(|(r, w)| r.fold == EvidenceFold::Fit && r.world_id == w.world_id)
                    {
                        return Err(err(
                            "headwind calibration sources differ from physical histories",
                        ));
                    }
                }
            }
        }
        for (input, history) in order.iter().zip(&self.histories) {
            let companion = match *input {
                ReceiverInput::On(t, l) => Some(ReceiverInput::Residual(t, l)),
                ReceiverInput::Off(t, l) => Some(ReceiverInput::OffResidual(t, l)),
                _ => None,
            };
            if companion
                .is_some_and(|other| by_input.get(&other).copied() != Some(history.rows.as_slice()))
            {
                return Err(err(
                    "normalized and native receiver operands use different physical cursors",
                ));
            }
            if *input != history.input
                || shapes.get(input) != Some(&history.rows.len())
                || history.rows.is_empty()
            {
                return Err(err("missing or misidentified receiver rows"));
            }
            for (index, origin) in history.rows.iter().enumerate() {
                let valid_role = match *input {
                    ReceiverInput::On(t, l) => {
                        use crate::solvers::swiglu::polarity::CursorPolarity;
                        let role = match registry.resolve(t, l)?.polarities.get(index) {
                            Some(CursorPolarity::PlusOne) => EvidenceRole::Positive,
                            Some(CursorPolarity::MinusOne) => EvidenceRole::Negative,
                            Some(CursorPolarity::ZeroNeutral) => EvidenceRole::Background,
                            None => return Err(err("receiver row has no signed polarity")),
                        };
                        role == origin.role
                            || matches!(t,TriggerHandle::Locus(locus) if stage.benign_contrasts.contains(&(locus,l)))
                                && origin.role == EvidenceRole::Negative
                    }
                    ReceiverInput::Off(..) => origin.role != EvidenceRole::Positive,
                    ReceiverInput::HeadwindGuard(t, l, kind) => {
                        let evidence = &registry.headwind[&(t, l)].provenance;
                        let (worlds, role) = match kind {
                            HeadwindGuard::Failed => {
                                (&evidence.guard_failed, EvidenceRole::Positive)
                            }
                            HeadwindGuard::Passed => {
                                (&evidence.guard_passed, EvidenceRole::Negative)
                            }
                            HeadwindGuard::Background => {
                                (&evidence.guard_background, EvidenceRole::Background)
                            }
                        };
                        origin.fold == EvidenceFold::Guard
                            && origin.role == role
                            && worlds
                                .get(index)
                                .is_some_and(|row| row.world_id == origin.world_id)
                    }
                    _ => true,
                };
                if !valid_role {
                    return Err(err(
                        "physical receiver row disagrees with its measured role",
                    ));
                }
                if origin.world_id.trim().is_empty() || origin.pack.trim().is_empty() {
                    return Err(err("receiver row lacks a physical world or pack"));
                }
                let row = &origin.spans;
                let Some(last) = row.last() else {
                    return Err(err("empty replay history"));
                };
                origin.verify_effective_banks(installed_banks)?;
                // Natural key states are read at their own earlier cursor, potentially during a
                // different prefill bank, before the downstream reader's predecessors have fired.
                let cursor = cursors[input];
                cursor.verify(last.requested_bank, alloc)?;
                if cursor == ReceiverCursor::EarlierKey {
                    continue;
                }
                // Require a realizable history for every declared transition. Independent branches
                // impose no relative order, while same-token predecessors already have strict depth.
                let mut arrival = BTreeMap::new();
                for s in stages {
                    for &id in s.receiver_groups.intersection(&ordered_transitions) {
                        let from =
                            alloc.coalesced_groups[id].predecessor_groups
                                .intersection(&ordered_transitions)
                                .map(|up| {
                                    arrival.get(up).copied().ok_or_else(|| {
                                        err("missing predecessor in replay schedule")
                                    })
                                })
                                .collect::<Result<Vec<usize>, _>>()?
                                .into_iter()
                                .max()
                                .unwrap_or(0);
                        let mount = alloc.coalesced_groups[id].mount_policy;
                        let pos = (from..row.len())
                            .find(|&i| mount.co_mounted_with(MountPolicy::DynamicBank(row[i].bank)))
                            .ok_or_else(|| err("ordered history omits a predecessor bank"))?;
                        arrival.insert(id, pos);
                    }
                }
            }
        }
        stage.verify_carrier_controls(alloc, |input| by_input.get(&input).map(|rows| rows.iter().collect()))?;
        Ok(())
    }

    /// Edits potentially visible at the receiver's hook. On earlier tokens, edits at later layers
    /// can affect the KV/recurrent cache. A previous token in the current span counts too.
    pub(super) fn deployed_groups(
        &self,
        stage: &CaptureStageSpec,
        alloc: &RegisterAllocationPlan,
    ) -> BTreeSet<usize> {
        let mut groups = stage.predecessor_groups.clone();
        let payload_pivots = super::online::margin::payload::final_logit_pivots(stage, alloc);
        for history in &self.histories {
            let final_logits = payload_pivots.contains(&history.input);
            let layer = match history.input {
                ReceiverInput::On(_, l)
                | ReceiverInput::Residual(_, l)
                | ReceiverInput::Off(_, l)
                | ReceiverInput::OffResidual(_, l)
                | ReceiverInput::NaturalKey(_, l)
                | ReceiverInput::BackgroundKey(_, l)
                | ReceiverInput::HeadwindGuard(_, l, _) => l.get(),
                ReceiverInput::Pin(port) => port.layer.get(),
            };
            for origin in &history.rows {
                let row = &origin.spans;
                for (i, span) in row.iter().enumerate() {
                    let earlier_token = i + 1 < row.len() || span.token_ids.len() > 1;
                    groups.extend(
                        alloc
                            .coalesced_groups
                            .iter()
                            .filter(|g| {
                                (earlier_token || final_logits
                                    || g.host_mlp_layer < layer
                                    || (g.host_mlp_layer == layer
                                        && g.member_wire_indices.iter().any(|&i| {
                                            matches!(
                                                alloc.allocated_wires[i].wire.organ(),
                                                crate::ir::Organ::PinIntent { .. }
                                            )
                                        })))
                                    && g.mount_policy.co_mounted_with(MountPolicy::DynamicBank(
                                        span.requested_bank,
                                    ))
                            })
                            .map(|g| g.group_id),
                    );
                }
            }
        }
        groups
    }
}

/// The fit consumes the BF16 receiver matrices and readouts from this observation.
pub(super) fn receiver_inputs_digest(
    stage: &CaptureStageSpec,
    allocation: &RegisterAllocationPlan,
    registry: &CaptureRegistry,
    replay: &StageReplay,
) -> Result<String, V2CompilerError> {
    let mut hash = Sha256::new();
    let parameters = super::calibration::Calibration::read(stage, allocation, registry)?;
    serde_json::to_writer(&mut hash, &parameters).map_err(|e| err(e.to_string()))?;
    super::online::margin::payload::hash(&registry.payload_margins, &mut hash)?;
    for (index, observation) in &registry.observed_margins {
        serde_json::to_writer(&mut hash, &(index, &observation.contrast, observation.logits.len())).map_err(|e|err(e.to_string()))?;
        for value in &observation.logits {hash.update(value.to_le_bytes());}
    }
    for (index, history) in replay.histories.iter().enumerate() {
        let matrix = history.input.matrix(registry)?;
        serde_json::to_writer(&mut hash,&(index,matrix.nrows(),matrix.hidden_dim())).map_err(|e| err(e.to_string()))?;
        for &value in matrix.as_slice() {
            let rounded = half::bf16::from_f64(value);
            if !rounded.is_finite() {return Err(err("non-finite BF16 receiver observation"));}
            hash.update(rounded.to_bits().to_le_bytes());
        }
    }
    Ok(format!("{:x}", hash.finalize()))
}

pub(super) fn compare(
    stage: &CaptureStageSpec,
    (isolated, reference): (&CaptureRegistry, &StageReplay),
    (physical, deployed): (&CaptureRegistry, &StageReplay),
    bound: f64,
    groups: BTreeSet<usize>,
    (alloc, allocation_sha256): (&RegisterAllocationPlan, &str),
) -> Result<StageInterferenceReceipt, V2CompilerError> {
    if reference.histories.len() != deployed.histories.len()
        || !reference
            .histories
            .iter()
            .zip(&deployed.histories)
            .all(|(a, b)| {
                a.input == b.input
                    && a.rows.len() == b.rows.len()
                    && a.rows
                        .iter()
                        .zip(&b.rows)
                        .all(|(a, b)| a.same_requested_cursor(b))
            })
    {
        return Err(err(
            "counterfactual replay used different token or bank histories",
        ));
    }
    if !bound.is_finite() || bound < 0.0 {
        return Err(err("invalid receiver interference bound"));
    }
    for &(trig, layer) in &stage.triggers {
        if isolated.resolve(trig, layer)?.polarities != physical.resolve(trig, layer)?.polarities {
            return Err(err("receiver polarity changed between counterfactuals"));
        }
    }
    let parameters = super::calibration::Calibration::read(stage, alloc, isolated)?;
    if parameters != super::calibration::Calibration::read(stage, alloc, physical)? {
        return Err(err(
            "physical fit direction, margin readouts or rail changed between interventions",
        ));
    }
    if isolated.observed_margins.keys().ne(physical.observed_margins.keys()) {
        return Err(err("counterfactual omitted a native margin observation"));
    }
    for (index,before) in &isolated.observed_margins {
        let after=&physical.observed_margins[index];
        if before.contrast!=after.contrast || before.logits.len()!=after.logits.len() {
            return Err(err("counterfactual substituted a native output contrast or pivot"));
        }
        // Compare actual end-of-backbone decisions across the complete physical
        // interventions. A sufficient native decision must remain sufficient;
        // a deficient one must not move farther from the declared target.
        for (&native,&treated) in before.logits.iter().zip(&after.logits) {
            if !before.contrast.preserves_margin(native, treated) {return Err(err("mounted intervention regressed the observed native decision margin"));}
        }

    }
    let payload_guard_margins = super::online::margin::payload::guard(
        stage, alloc, &groups, (reference, deployed), &isolated.payload_margins, &physical.payload_margins,
    )?;
    let mut min_signed = f64::INFINITY;
    let mut max_signed = f64::NEG_INFINITY;

    for history in &reference.histories {
        let a = history.input.matrix(isolated)?;
        let b = history.input.matrix(physical)?;
        if a.nrows() != b.nrows() || a.hidden_dim() != b.hidden_dim() {
            return Err(err("counterfactual receiver shape mismatch"));
        }
        for (&left, &right) in a.as_slice().iter().zip(b.as_slice()) {
            let ab = half::bf16::from_f64(left);
            let bb = half::bf16::from_f64(right);
            if !ab.is_finite() || !bb.is_finite() {
                return Err(err("non-finite BF16 receiver observation"));
            }
            let delta = bb.to_f64() - ab.to_f64();
            min_signed = min_signed.min(delta);
            max_signed = max_signed.max(delta);
        }
    }
    let max_delta = min_signed.abs().max(max_signed.abs());
    if !max_delta.is_finite() || max_delta > bound {
        return Err(err(format!(
            "co-active edits changed stage {} BF16 receiver by {max_delta}, exceeding {bound}",
            stage.stage_index
        )));
    }
    let history_digest = |replay: &StageReplay| {
        let mut hash = Sha256::new();
        serde_json::to_writer(
            &mut hash,
            &replay.histories.iter().map(|h| &h.rows).collect::<Vec<_>>(),
        )
        .map_err(|e| err(e.to_string()))?;
        Ok::<_, V2CompilerError>(format!("{:x}", hash.finalize()))
    };
    let predecessor_inputs_sha256 = receiver_inputs_digest(stage, alloc, isolated, reference)?;
    let deployed_inputs_sha256 = if std::ptr::eq(isolated,physical) {
        predecessor_inputs_sha256.clone()
    } else {
        receiver_inputs_digest(stage, alloc, physical, deployed)?
    };
    Ok(StageInterferenceReceipt {
        payload_guard_margins,
        stage_index: stage.stage_index,
        receiver_groups: stage.receiver_groups.clone(),
        predecessor_groups: stage.predecessor_groups.clone(),
        deployed_groups: groups,
        allocation_sha256: allocation_sha256.into(),
        predecessor_executable_sha256: reference.executable_sha256.clone(),
        deployed_executable_sha256: deployed.executable_sha256.clone(),
        predecessor_history_sha256: history_digest(reference)?,
        deployed_history_sha256: history_digest(deployed)?,
        predecessor_inputs_sha256,
        deployed_inputs_sha256,
        min_signed_bf16_input_delta: min_signed,
        max_signed_bf16_input_delta: max_signed,
        max_bf16_input_delta: max_delta,
        receiver_bound: bound,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_carrier_replay_matches_tokens_across_a_coalesced_disarmed_interval() {
        let base = CartridgeBank::Base;
        let armed = CartridgeBank::ThinkingStance;
        let span = |requested_bank, bank, ids: &[u32]| CaptureBankSpan {
            requested_bank, bank, token_ids: ids.to_vec(),
        };
        let history = |role, spans| CaptureHistory {
            world_id: "one".into(), pack: "shutter".into(), fold: EvidenceFold::Guard,
            role, spans, intervention: None,
        };
        let active = history(EvidenceRole::Positive, vec![
            span(base, base, &[7, 9]), span(armed, armed, &[5, 4])
        ]);
        let mut control = history(EvidenceRole::Negative, vec![span(base, base, &[7, 9, 5, 4])]);
        assert!(active.same_shutter_input(&control));
        control.spans[0].token_ids[3] = 6;
        assert!(!active.same_shutter_input(&control));
        control.spans = vec![span(base, armed, &[7, 9]), span(CartridgeBank::OrientTrunk, base, &[5, 4])];
        assert!(!active.same_shutter_input(&control));
        control.spans[0].bank = base;
        assert!(active.same_shutter_input(&control));
    }
}
