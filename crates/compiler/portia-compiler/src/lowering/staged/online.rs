//! Rust-planned physical forward requests. The tensor worker observes named hooks and complete
//! histories. Rust retains the authority to select each group, fit row and mount.
#[path = "online/relational.rs"]
pub mod relational;
#[path = "online/margin.rs"]
pub mod margin;
#[path = "online/observations.rs"]
pub mod observations;
#[path = "online/mount.rs"]
mod mount;
pub use mount::{ObservedMount, StageMount, StagePlacement, SubstrateMount};
mod placement;
pub use placement::OnlinePlacement;
pub(crate) use placement::physical_supplied_placement;
use super::{CaptureHistory, HeadwindGuard, PinCaptureHook, ReceiverInput, StagePass};
use crate::cartridge_compile::gpu_fit::{
    AcquisitionMount, EvidenceFold, EvidenceRole, FitCheckpoint, FitEvidence, TensorFile,
};
use crate::error::V2CompilerError;
use crate::ir::{regalloc::RegisterAllocationPlan, CaptureStageSpec, Organ, TriggerHandle};
use crate::wire::WireCartridgeManifestJson;
use portia_arch::wire::deployment::BankRoutingPlan;
use portia_core::{CartridgeBank, LayerIndex};
use serde::{Deserialize, Serialize};
use std::{collections::{BTreeMap, BTreeSet}, path::PathBuf};

/// Bind calibration against rows and cursor histories observed at the same physical hooks.
pub type StageCalibrationBinder<'a> = dyn FnMut(
    &mut crate::lowering::CaptureRegistry,
    &[super::InputHistories],
) -> Result<(), V2CompilerError> + 'a;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageForwardHook {
    PreMlpNormalized,
    ResidualAfterAttention,
    RecurrentInputAfterLayerNorm,
    ResidPre,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForwardOperand {
    pub tensor: String,
    pub layer: LayerIndex,
    pub hook: StageForwardHook,
    pub history_indices: Vec<usize>,
}
#[derive(Debug, Serialize)]
pub struct StageForwardRequest<'a> {
    pub schema_version: &'static str,
    pub plan_sha256: &'a str,
    pub checkpoint_config_sha256: &'a str,
    pub checkpoint: &'a FitCheckpoint,
    pub installed_substrate_sha256: &'a SubstrateMount,
    pub allocation_sha256: String,
    pub stage_index: usize,
    pub pass: StagePass,
    pub mount: StageMount<&'a WireCartridgeManifestJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acquisition: Option<&'a AcquisitionMount>,
    pub placement: StagePlacement<&'a BankRoutingPlan>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub deflation_bases: BTreeMap<String, PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_a_dense_deltas: Vec<crate::rail_base::LayerAProjectedDeltaWire>,
    pub histories: Vec<CaptureHistory>,
    pub inputs: Vec<ForwardOperand>,
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    pub logit_contrasts: Vec<margin::LogitContrast>,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageForwardResponse {
    pub schema_version: String,
    pub request_sha256: String,
    #[serde(default)]
    pub bank_arithmetic: Option<StageBankArithmetic>,
    pub mount: ObservedMount,
    pub histories: Vec<CaptureHistory>,
    pub sidecar: TensorFile,
}

/// Arithmetic observed by the Qwen stage producer, separate from backend/device identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageBankArithmetic {
    PhysicalSingleRoundingV1,
}

impl StageBankArithmetic {
    pub(super) fn for_effective_banks(mut banks: impl Iterator<Item = CartridgeBank>) -> Option<Self> {
        let first = banks.next()?;
        banks.any(|bank| bank != first).then_some(Self::PhysicalSingleRoundingV1)
    }

    pub(super) fn for_projection<M: std::borrow::Borrow<WireCartridgeManifestJson>>(
        mount: &StageMount<M>, histories: &[CaptureHistory],
    ) -> Option<Self> {
        let installed = super::replay::installed_banks(mount.manifest());
        Self::for_effective_banks(histories.iter().flat_map(|history| &history.spans).map(|span| {
            installed.get(&span.requested_bank).copied().unwrap_or(CartridgeBank::Base)
        }))
    }

    pub(super) fn verify(required: Option<Self>, observed: Option<Self>) -> Result<(), V2CompilerError> {
        if required.is_some() && required != observed {
            return Err(bad("mixed-bank observation lacks the physical single-rounding witness; recapture this evidence"));
        }
        Ok(())
    }
}

fn bad(s: impl Into<String>) -> V2CompilerError {
    V2CompilerError::WireIntegrity(s.into())
}

impl super::replay::ReceiverCursor {
    /// The installed host can authorize other drivers outside this projected circuit.
    fn installed_carrier_slot<'a>(
        self,
        alloc: &RegisterAllocationPlan,
        evidence: &FitEvidence,
        installed: &'a portia_arch::wire::deployment::InstalledSubstrate,
    ) -> Result<Option<&'a portia_arch::wire::deployment::recurrent::RecurrentHostSlot>, V2CompilerError> {
        let Self::DisarmedCarrier { group, slot } = self else {
            return Ok(None);
        };
        let leaf = &alloc.allocated_wires[alloc.coalesced_groups[group].member_wire_indices[0]];
        let measured = evidence.phase_carriers.get(&leaf.label).or_else(|| {
            let name = leaf.wire.leaf_name.as_ref()?;
            if alloc.allocated_wires.iter().any(|w| w.label != leaf.label && w.wire.leaf_name.as_ref() == Some(name)) {
                return None;
            }
            evidence.phase_carriers.get(name)
        }).ok_or_else(|| bad("carrier control lacks the installed register measurement"))?;
        if !measured.rail.guard.admits(Some(slot)) {
            return Err(bad("carrier guard excludes a different native register"));
        }
        if &measured.rail.baseline != installed {
            return Err(bad("carrier baseline differs from the physically loaded checkpoint"));
        }
        let host = installed.recurrent_host.as_ref()
            .ok_or_else(|| bad("carrier control lacks its installed recurrent host"))?;
        alloc.phase_carrier_host_slot(group, host).map(Some)
    }
}

impl ReceiverInput {
    pub(super) fn forward_site(self) -> (LayerIndex, StageForwardHook) {
        use StageForwardHook as H;
        match self {
            Self::On(_, l) | Self::Off(_, l) | Self::HeadwindGuard(_, l, _) => {
                (l, H::PreMlpNormalized)
            }
            Self::Residual(_, l) | Self::OffResidual(_, l) => (l, H::ResidualAfterAttention),
            Self::NaturalKey(_, l) | Self::BackgroundKey(_, l) => (l, H::ResidPre),
            Self::Pin(p) => (
                p.layer,
                match p.hook() {
                    PinCaptureHook::ResidualAfterAttention => H::ResidualAfterAttention,
                    PinCaptureHook::RecurrentInputAfterLayerNorm => H::RecurrentInputAfterLayerNorm,
                },
            ),
        }
    }
}

impl<'a> StageForwardRequest<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        plan_sha256: &'a str,
        checkpoint: &'a FitCheckpoint,
        installed_substrate_sha256: &'a SubstrateMount,
        alloc: &RegisterAllocationPlan,
        stage: &CaptureStageSpec,
        original_stage: &CaptureStageSpec,
        pass: StagePass,
        mount: StageMount<&'a WireCartridgeManifestJson>,
        evidence: &'a FitEvidence,
        placement: StagePlacement<&'a BankRoutingPlan>,
    ) -> Result<Self, V2CompilerError> {
        let source = &evidence.physical_histories;
        if source.acquisition.as_ref().is_some_and(|a| a.substrate_sha256() != installed_substrate_sha256.sha256()) {
            return Err(bad("forward checkpoint differs from the original acquisition substrate"));
        }
        let order = stage.receiver_inputs(alloc);
        let cursors = stage.receiver_cursors(alloc)?;
        let mut histories = Vec::new();
        let mut lookup = BTreeMap::new();
        let mut inputs = Vec::new();
        for (i, key) in order.iter().copied().enumerate() {
            let rows = original_stage
                .registered_rows(key, stage, alloc, evidence)?
                .ok_or_else(|| bad(format!("missing registered physical inputs for {key:?}")))?;
            if rows.is_empty() {
                return Err(bad(format!(
                    "stage {} lacks measured physical histories for {key:?}",
                    stage.stage_index
                )));
            }
            let mut ids = Vec::new();
            let cursor = cursors[&key];
            let carrier_slot = cursor.installed_carrier_slot(alloc, evidence, installed_substrate_sha256.installed())?;
            for row in rows {
                let origin = source
                    .tapes
                    .get(row)
                    .ok_or_else(|| bad("online source references absent tape"))?;
                source.verify_source_history(origin)?;
                let last = origin.spans.last().ok_or_else(|| bad("source history lacks its final cursor"))?;
                cursor.verify(last.requested_bank, alloc)?;
                if carrier_slot.is_some_and(|slot| slot.phase_roles.contains_key(&last.requested_bank)) {
                    return Err(bad("carrier control uses an armed phase of its installed register"));
                }
                let local = *lookup.entry(row).or_insert_with(|| {
                    let x = histories.len();
                    histories.push(origin.clone());
                    x
                });
                ids.push(local);
            }
            let (layer, hook) = key.forward_site();
            inputs.push(ForwardOperand {
                tensor: format!("receiver.{i}"),
                layer,
                hook,
                history_indices: ids,
            });
        }
        stage.verify_carrier_controls(alloc, |key| {
            let index = order.iter().position(|k| *k == key)?;
            Some(inputs[index].history_indices.iter().map(|&i| &histories[i]).collect())
        })?;
        placement.verify(&mount, &histories)?;
        Ok(Self {
            schema_version: "portia-stage-forward-v2",
            plan_sha256,
            checkpoint_config_sha256: checkpoint.compatibility.checkpoint_config_sha256(),
            checkpoint,
            installed_substrate_sha256,
            allocation_sha256: alloc.physical_sha256()?,
            stage_index: stage.stage_index,
            pass,
            acquisition: source.acquisition.as_ref(),
            mount,
            placement,
            deflation_bases: BTreeMap::new(),
            layer_a_dense_deltas: Vec::new(),
            logit_contrasts:margin::requests(stage,alloc,&inputs,evidence,&histories)?,
            histories,
            inputs,
        })
    }
}

impl CaptureStageSpec {
    fn registered_rows(
        &self,
        key: ReceiverInput,
        selected: &Self,
        alloc: &RegisterAllocationPlan,
        evidence: &FitEvidence,
    ) -> Result<Option<Vec<usize>>, V2CompilerError> {
        let canonical = self.receiver_inputs(alloc);
        let index = canonical
            .iter()
            .position(|k| *k == key)
            .ok_or_else(|| bad("receiver is outside original stage allocation"))?;
        if let Some(overrides) = evidence
            .physical_histories
            .receiver_rows
            .get(&self.stage_index)
        {
            if overrides.keys().any(|i| *i >= canonical.len()) {
                return Err(bad("unallocated online receiver override"));
            }
            if let Some(rows) = overrides.get(&index) {
                for &id in rows {
                    let history = evidence
                        .physical_histories
                        .tapes
                        .get(id)
                        .ok_or_else(|| bad("unregistered receiver override tape"))?;
                    evidence.physical_histories.verify_source_history(history)?;
                }
                return Ok((!rows.is_empty()).then(|| rows.clone()));
            }
        }
        source_rows(key, selected, alloc, evidence)
    }

    /// A missing registered operand omits a diagnostic group. Corrupt or crossed custody is an error.
    pub fn has_registered_inputs(
        &self,
        alloc: &RegisterAllocationPlan,
        evidence: &FitEvidence,
        group: usize,
    ) -> Result<bool, V2CompilerError> {
        if !self.receiver_groups.contains(&group) {
            return Err(bad(
                "physical input selection uses a group from another stage",
            ));
        }
        let mut selected = self.clone();
        selected.receiver_groups = BTreeSet::from([group]);
        for key in selected.receiver_inputs(alloc) {
            if self
                .registered_rows(key, &selected, alloc, evidence)?
                .is_none()
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

fn source_rows(
    key: ReceiverInput,
    stage: &CaptureStageSpec,
    allocation: &RegisterAllocationPlan,
    evidence: &FitEvidence,
) -> Result<Option<Vec<usize>>, V2CompilerError> {
    use EvidenceRole as R;
    use ReceiverInput as K;
    let (trigger, layer) = match key {
        K::On(t, l)
        | K::Residual(t, l)
        | K::Off(t, l)
        | K::OffResidual(t, l)
        | K::HeadwindGuard(t, l, _) => (t, l),
        K::Pin(port) => {
            let mut found=BTreeSet::new();
            for w in &allocation.allocated_wires {
                if matches!(w.wire.trigger(),TriggerHandle::Locus(l) if l.id()==port.locus) {
                    let physical=&evidence.physical_histories;
                    let registered=if physical.semantic_twins.is_empty() {
                        physical.native_cursors.get(&w.label).cloned().unwrap_or_default()
                    } else {
                        physical.semantic_twins.iter().filter_map(|(key, control)| {
                            Some((control.ports.get(&w.label)?, physical.rows.get(key)?))
                        }).flat_map(|(ids, admitted)| admitted.iter().flatten().filter(|id|ids.contains(id)).copied()).collect()
                    };
                    {
                        for i in registered {
                            let history = physical.tapes.get(i).ok_or_else(||bad("unregistered native control cursor"))?;
                            physical.verify_source_history(history)?;
                            found.insert(i);
                        }
                    }
                }
            }
            return Ok((!found.is_empty()).then(||found.into_iter().collect()));
        }
        K::NaturalKey(..) | K::BackgroundKey(..) => return Ok(None),
    };
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for leaf in &allocation.allocated_wires {
        let owning = stage.receiver_groups.contains(&leaf.coalesce_group_id);
        let used_inhibitor = stage.receiver_groups.iter().any(|g| {
            allocation.coalesced_groups[*g]
                .inhibited_by
                .iter()
                .any(|r| r.label == leaf.label)
        });
        if layer.get() != leaf.host_mlp_layer || (!owning && !used_inhibitor) {
            continue;
        }
        let passed = matches!(leaf.wire.organ(),Organ::DampHeadwind{passed_twin,..} if TriggerHandle::from(*passed_twin)==trigger);
        if !passed && leaf.wire.trigger() != trigger {
            continue;
        }
        let name = if evidence.stages.contains_key(&leaf.label) {
            leaf.label.as_str()
        } else if let Some(name) = leaf.wire.leaf_name.as_deref() {
            if evidence.stages.contains_key(name)
                && allocation
                    .allocated_wires
                    .iter()
                    .filter(|w| w.wire.leaf_name.as_deref() == Some(name))
                    .count()
                    != 1
            {
                return Err(bad(format!(
                    "ambiguous unscoped physical history selector {name}"
                )));
            }
            name
        } else {
            leaf.label.as_str()
        };
        if let Organ::PinIntent{clipboard}=leaf.wire.organ() {
            if !evidence.stages.contains_key(name) {
                for slot in &clipboard.slots {
                    let port=crate::lowering::PinReceiver{group:leaf.coalesce_group_id,port:crate::lowering::PinCapturePort::Read(slot.id),
                        locus:match slot.read {portia_arch::wire::PulseDriver::SemanticTwinDiode{locus}=>locus,_=>continue},layer};
                    if let Some(ids)=source_rows(K::Pin(port),stage,allocation,evidence)?{
                        for i in ids {
                            let role=evidence.physical_histories.tapes[i].role;
                            let wanted=matches!(key,K::On(..)|K::Residual(..))==(role==R::Positive);
                            if wanted && seen.insert(i){out.push(i);}
                        }
                    }
                }
                continue;
            }
        }
        let Some(labels) = evidence.stages.get(name) else {
            continue;
        };
        let Some(tapes) = evidence.physical_histories.rows.get(name) else {
            return Ok(None);
        };
        if labels.len() != tapes.len() {
            return Err(bad(format!(
                "{name}: physical histories do not cover evidence rows"
            )));
        }
        let headwind = matches!(leaf.wire.organ(), Organ::DampHeadwind { .. });
        for (ordinal, label) in evidence.fit_rows(name, labels)? {
            let index = tapes[ordinal];
            let wanted = match key {
                K::HeadwindGuard(_, _, kind) => {
                    label.fold == EvidenceFold::Guard
                        && label.role
                            == match kind {
                                HeadwindGuard::Failed => R::Positive,
                                HeadwindGuard::Passed => R::Negative,
                                HeadwindGuard::Background => R::Background,
                            }
                }
                K::On(..) | K::Residual(..) if headwind => {
                    label.fold == EvidenceFold::Fit
                        && label.role == if passed { R::Negative } else { R::Positive }
                }
                K::Off(..) | K::OffResidual(..) if headwind => {
                    label.fold == EvidenceFold::Fit && label.role == R::Background
                }
                K::On(..) | K::Residual(..) => {
                    label.role == R::Positive
                        || matches!(trigger, TriggerHandle::Axis(_)) && label.role == R::Negative
                }
                K::Off(..) | K::OffResidual(..) => {
                    label.role == R::Background
                        || matches!(trigger, TriggerHandle::Locus(_)) && label.role == R::Negative
                }
                _ => false,
            };
            if !wanted {
                continue;
            }
            let Some(id) = index else { return Ok(None) };
            let origin = evidence
                .physical_histories
                .tapes
                .get(id)
                .ok_or_else(|| bad("unregistered physical history"))?;
            evidence.physical_histories.verify_source_history(origin)?;
            if (&origin.world_id, &origin.pack, origin.fold, origin.role)
                != (&label.world_id, &label.pack, label.fold, label.role)
            {
                return Err(bad(
                    "fit supervision disagrees with physical replay history",
                ));
            }
            if seen.insert(id) {
                out.push(id)
            }
        }
    }
    Ok((!out.is_empty()).then_some(out))
}

impl StageForwardRequest<'_> {
    /// Validate receipt identity, actual mounted phases, ordered cursors, tensor names and shapes.
    pub fn verify_observation(&self,response:&StageForwardResponse,request_sha256:&str,directory:&std::path::Path)
        -> Result<(crate::ir::SidecarBindingReceipt,crate::ir::lowered_plan::SidecarRowMatrices),V2CompilerError> {
        let substrate = self.installed_substrate_sha256.sha256();
        let mount_matches = if directory.join("observation.json").try_exists().map_err(|e| bad(e.to_string()))? {
            observations::observed_mount_matches(directory, &serde_json::to_vec(self).map_err(|e| bad(e.to_string()))?,
                &self.mount, substrate, response).map_err(|e| bad(e.to_string()))?
        } else {
            self.mount.observed(substrate, &response.mount)
        };
        if response.schema_version != "portia-stage-forward-result-v2"
            || response.request_sha256 != request_sha256
            || !mount_matches
            || response.histories.len() != self.histories.len()
            || !self
                .histories
                .iter()
                .zip(&response.histories)
                .all(|(a, b)| a.same_requested_cursor(b))
        {
            return Err(bad("stage forward used a different request, physical checkpoint, mounted executable or token/bank history"));
        }
        let installed_banks = super::replay::installed_banks(self.mount.manifest());
        for observed in &response.histories {
            observed.verify_effective_banks(&installed_banks)?;
        }
        StageBankArithmetic::verify(StageBankArithmetic::for_projection(&self.mount, &self.histories), response.bank_arithmetic)?;
        if !response
            .sidecar
            .path
            .components()
            .all(|p| matches!(p, std::path::Component::Normal(_)))
        {
            return Err(bad("invalid stage forward sidecar path"));
        }
        let directory = directory.canonicalize().map_err(|e| bad(e.to_string()))?;
        let path = directory
            .join(&response.sidecar.path)
            .canonicalize()
            .map_err(|e| bad(e.to_string()))?;
        if !path.starts_with(directory) {
            return Err(bad(
                "stage forward sidecar escaped its worker output directory",
            ));
        }
        let (sidecar, tensors) =
            crate::ir::bind_and_verify_activation_sidecar(&path, Some(&response.sidecar.sha256), None)?;
        let expected_width=self.inputs.iter().find_map(|op|tensors.get(&op.tensor)?.first().map(Vec::len)).unwrap_or(0);
        if expected_width==0 || self.inputs.len()+self.logit_contrasts.len()!=tensors.len() || self.logit_contrasts.iter().any(|op|tensors.get(&op.tensor).is_none_or(|rows|rows.len()!=op.history_indices.len() || rows.iter().any(|r|r.len()!=1 || !r[0].is_finite()))) || self.inputs.iter().any(|op| {
            tensors.get(&op.tensor).is_none_or(|rows| rows.len()!=op.history_indices.len()
                || rows.iter().any(|r| r.len()!=expected_width || !r.iter().all(|x|x.is_finite())))
        }) {return Err(bad("physical forward returned different receiver matrices or dimensions"));}
        Ok((sidecar,tensors))
    }
    /// Import the independently fingerprinted readback. A domain binder can add fixed measured
    /// readouts but cannot substitute any worker-observed matrix or cursor history.
    #[allow(clippy::too_many_arguments)]
    pub fn accept(
        &self,
        response: StageForwardResponse,
        request_sha256: &str,
        directory: &std::path::Path,
        stages: &[CaptureStageSpec],
        allocation: &RegisterAllocationPlan,
        bind: &mut StageCalibrationBinder<'_>,
    ) -> Result<(crate::lowering::CaptureRegistry, super::StageReplay), V2CompilerError> {
        use super::{ArchivedReceiverRows, ArchivedStagePass};
        use crate::solvers::swiglu::polarity::CursorPolarity;
        let stage = stages
            .iter().find(|stage| stage.stage_index == self.stage_index)
            .ok_or_else(|| bad("unknown stage forward receiver"))?;
        let (sidecar,tensors)=self.verify_observation(&response,request_sha256,directory)?;
        let installed_banks=super::replay::installed_banks(self.mount.manifest());
        let canonical = stage.receiver_inputs(allocation);
        if self.inputs.len() != canonical.len() {
            return Err(bad("stage request omits a receiver"));
        }
        let margin_receivers = self.logit_contrasts.iter().map(|m| {
            Ok((m.leaf, margin::pivot_receiver(&canonical, allocation, m.leaf)?))
        }).collect::<Result<_, V2CompilerError>>()?;
        let inputs = self
            .inputs
            .iter()
            .zip(canonical)
            .map(|(op, key)| {
                let polarities = if matches!(key, ReceiverInput::On(TriggerHandle::Axis(_), _)) {
                    op.history_indices
                        .iter()
                        .map(|&i| match self.histories[i].role {
                            EvidenceRole::Positive => CursorPolarity::PlusOne,
                            EvidenceRole::Negative => CursorPolarity::MinusOne,
                            EvidenceRole::Background => CursorPolarity::ZeroNeutral,
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                ArchivedReceiverRows {
                    tensor: op.tensor.clone(),
                    site: Some((op.layer, op.hook)),
                    history_indices: op.history_indices.clone(),
                    polarities,
                    headwind: None,
                }
            })
            .collect();
        let mut payload_margins = BTreeMap::<usize, Vec<_>>::new();
        for contrast in &self.logit_contrasts {
            if let Some(readout) = &contrast.payload {
                payload_margins.entry(contrast.leaf).or_default().push(readout.clone());
            }
        }
        let arm = ArchivedStagePass {
            payload_margins,
            observed_margins:self.logit_contrasts.iter().filter(|m| m.payload.is_none()).map(|p|(p.leaf,p.contrast.clone())).collect(),
            margin_receivers,
            relational: Default::default(),
            executable_sha256: self.mount.executable_sha256().map(str::to_owned),
            sidecar,
            inputs,
            margin_calibration: Default::default(),
        };
        let (registry, mut replay) =
            arm.registry_from_tensors(stage, allocation, &response.histories, tensors, Some(bind), self.pass)?;
        replay.verify(
            self.mount.executable_sha256(),
            &installed_banks,
            stage,
            &registry,
            stages,
            allocation,
        )?;
        Ok((registry, replay))
    }
}

impl super::StageReplay {
    pub fn visible_groups(
        &self,
        stage: &CaptureStageSpec,
        allocation: &RegisterAllocationPlan,
    ) -> BTreeSet<usize> {
        self.deployed_groups(stage, allocation)
    }
}

/// Historical coalescing and census are available only through a verified frozen package.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum RapidSemantics {
    #[default]
    ScopedLeaf,
    FrozenCoalesced,
}

/// Resolved layout before the first live tensor pass. No unmeasured coefficients enter this step.
#[derive(Clone)]
pub struct OnlineLayout {
    pub topology: crate::ir::PlanTopologyWitness,
    pub circuit: crate::ir::Circuit,
    pub allocation: RegisterAllocationPlan,
    pub evidence: FitEvidence,
    pub placement_profile: Option<crate::ir::PlacementProfileReceipt>,
    binding: placement::Binding,
    rapid_semantics: RapidSemantics,
    pub bank_routing: Option<BankRoutingPlan>,
    pub program: crate::cartridge_compile::gpu_fit::FitProgram,
    pub checkpoint: FitCheckpoint,
    pub plan_sha256: String,
    pub widened_slots: usize,
    pub base_intermediate_size: usize,
}
impl OnlineLayout {
    /// Select the contract recorded by an already verified, explicitly requested frozen archive.
    pub fn with_frozen_rapid_semantics(mut self, frozen: &super::FrozenStageFit) -> Self {
        self.rapid_semantics = frozen.rapid_semantics();
        self
    }

    pub(crate) fn rapid_semantics(&self) -> RapidSemantics { self.rapid_semantics }

    pub fn with_fit_knobs(mut self, knobs: &crate::cartridge_compile::gpu_fit::FitKnobs) -> Result<Self, V2CompilerError> {
        self.ensure_bound()?;
        if let Some(fit) = knobs.apply(&self.circuit, &self.allocation, self.widened_slots, &self.program, &self.evidence)
            .map_err(|e| bad(e.to_string()))? {
            self.circuit = fit.circuit;
            self.allocation = fit.allocation;
            self.evidence = fit.evidence;
            self.program = fit.program;
        }
        Ok(self)
    }

    pub fn for_plan<D: crate::ir::lowered_plan::PlanDomain + Serialize>(
        plan: &crate::ir::LoweredCircuitPlan<D>,
        evidence: &FitEvidence,
        revision: &str,
        base: usize,
        capacity: usize,
        placement: Option<&crate::wire::placement::PlacementMeasurements>,
    ) -> Result<Option<Self>, V2CompilerError> {
        use sha2::{Digest, Sha256};
        if evidence.physical_histories.is_empty() || evidence.stage_replay.is_some() {
            return Ok(None);
        }
        plan.validate_v2().map_err(|e| bad(e.to_string()))?;
        let plan_sha256 = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(plan).map_err(|e| bad(e.to_string()))?)
        );
        Self::from_validated_plan(plan, evidence, revision, base, capacity, placement, plan_sha256)
    }

    /// A capture session already authenticated the authored plan and computed its digest.
    pub(crate) fn from_validated_plan<D: crate::ir::lowered_plan::PlanDomain + Serialize>(
        plan: &crate::ir::LoweredCircuitPlan<D>,
        evidence: &FitEvidence,
        revision: &str,
        base: usize,
        capacity: usize,
        placement: Option<&crate::wire::placement::PlacementMeasurements>,
        plan_sha256: String,
    ) -> Result<Option<Self>, V2CompilerError> {
        if evidence.physical_histories.is_empty() || evidence.stage_replay.is_some() {
            return Ok(None);
        }
        let topo = plan
            .topology
            .as_ref()
            .ok_or_else(|| bad("physical forward requires checkpoint topology"))?;
        let authored = plan
            .circuit
            .as_ref()
            .or_else(|| plan.domain_spec.embedded_circuit())
            .ok_or_else(|| bad("physical forward requires the declared circuit"))?;
        let (circuit, profile, binding) = placement::Binding::from_capture(authored, placement, capacity)?;
        let allocation = crate::ir::regalloc::allocate_neural_registers(&circuit, capacity)?;
        if let Some(p) = &profile {
            crate::ir::placement::verify_selected_allocation(p, &allocation)?;
        }
        let checkpoint = FitCheckpoint {
            compatibility: topo.compatibility.clone(),
            revision: revision.into(),
        };
        Ok(Some(Self {
            topology: topo.clone(),
            circuit,
            allocation,
            evidence: evidence.clone(),
            placement_profile: profile,
            binding,
            rapid_semantics: RapidSemantics::default(),
            bank_routing: plan.bank_routing.clone(),
            program: plan
                .fitting
                .clone()
                .ok_or_else(|| bad("physical fit plan lacks declared program"))?,
            checkpoint,
            plan_sha256,
            base_intermediate_size: base,
            widened_slots: capacity,
        }))
    }
}
