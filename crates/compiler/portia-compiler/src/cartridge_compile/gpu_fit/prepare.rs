//! Derive row selectors, numerical targets and physical addresses from a single resolved circuit.
mod availability;
mod knobs;
pub use knobs::{FitKnobs, LeafKnobs, OperationKnobs};
mod selection;
mod source;
mod support;
pub use selection::FitSelection;
pub use source::{VerifiedActivationSidecar, VerifiedFitSource};
mod verification;
use super::*;
use crate::cartridge_compile::{
    MountTarget, PipeSlotObligationSpec, SlotRange, TensorPipeCaptureResponse,
};
use crate::ir::lowered_plan::{PlanDomain, SidecarRowMatrices};
use crate::ir::regalloc::allocate_neural_registers;
use crate::ir::{LoweredCircuitPlan, Organ};
use crate::lowering::online::RapidSemantics;
use crate::numerics::activation_sidecar::write_f64_row_matrices_sidecar;
use crate::wire::fitting::{CompilationMode, FitDisposition, FitOmission, WorldFolds};
use anyhow::{bail, ensure, Context, Result};
use portia_core::LayerIndex;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub(super) fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub struct FitSource<'a, D> {
    pub input: &'a Path,
    pub plan: &'a LoweredCircuitPlan<D>,
    pub evidence: &'a FitEvidence,
    pub checkpoint_revision: &'a str,
    pub base_intermediate_size: usize,
    pub widened_slots: usize,
    pub placement: Option<&'a crate::wire::placement::PlacementMeasurements>,
    pub obligations: &'a [PipeSlotObligationSpec],
    pub scoped_gates: super::super::category_v2::VerifiedScopedGates,
}

impl<D> Clone for FitSource<'_, D> {
    fn clone(&self) -> Self {
        Self { scoped_gates: self.scoped_gates.clone(), ..*self }
    }
}

pub(super) fn selectors(
    s: &mut FitSelectors,
    fold: EvidenceFold,
    role: EvidenceRole,
) -> &mut Vec<usize> {
    match (fold, role) {
        (EvidenceFold::Fit, EvidenceRole::Positive) => &mut s.fit_positive,
        (EvidenceFold::Fit, EvidenceRole::Negative) => &mut s.fit_negative,
        (EvidenceFold::Fit, EvidenceRole::Background) => &mut s.fit_background,
        (EvidenceFold::Guard, EvidenceRole::Positive) => &mut s.guard_positive,
        (EvidenceFold::Guard, EvidenceRole::Negative) => &mut s.guard_negative,
        (EvidenceFold::Guard, EvidenceRole::Background) => &mut s.guard_background,
    }
}

fn rows_key(role: EvidenceRole) -> &'static str {
    match role {
        EvidenceRole::Positive => "positive",
        EvidenceRole::Negative => "negative",
        EvidenceRole::Background => "background",
    }
}

fn insufficient(s: &FitSelectors, mode: CompilationMode) -> Option<FitOmission> {
    if s.fit_positive.is_empty() {
        Some(FitOmission::NoFitPositive)
    } else if s.fit_negative.is_empty() {
        Some(FitOmission::NoFitNegative)
    } else if mode == CompilationMode::ReleaseSealed && s.guard_positive.is_empty() {
        Some(FitOmission::NoGuardPositive)
    } else if mode == CompilationMode::ReleaseSealed && s.guard_negative.is_empty() {
        Some(FitOmission::NoGuardNegative)
    } else {
        None
    }
}

impl FitEvidence {
    fn packed(&self) -> Result<BTreeMap<String, WorldFolds>> {
        let mut packs: BTreeMap<String, WorldFolds> = BTreeMap::new();
        let mut ids = BTreeMap::new();
        for row in self.stages.values().flatten() {
            ensure!(
                !row.world_id.trim().is_empty() && !row.pack.trim().is_empty(),
                "missing physical fold identity"
            );
            let key = (row.fold, row.pack.as_str());
            ensure!(
                ids.insert(&row.world_id, key).is_none_or(|old| old == key),
                "world {:?} crosses physical packs or folds",
                row.world_id
            );
            // Neutral control prefixes test interference. They do not demonstrate
            // the task, irrespective of how many tokens or prefixes were probed.
            if row.role == EvidenceRole::Background { continue; }
            let pair = packs.entry(row.pack.clone()).or_default();
            match row.fold {
                EvidenceFold::Fit => &mut pair.fit,
                EvidenceFold::Guard => &mut pair.guard,
            }
            .insert(row.world_id.clone());
        }
        Ok(packs)
    }
}

fn supplemental_file(
    request_dir: &Path,
    matrices: &SidecarRowMatrices,
) -> Result<Option<TensorFile>> {
    if matrices.is_empty() {
        return Ok(None);
    }
    let temp = tempfile::NamedTempFile::new_in(request_dir)?;
    write_f64_row_matrices_sidecar(
        temp.path(),
        &matrices
            .iter()
            .map(|(k, v)| (k.clone(), v.as_slice()))
            .collect(),
    )?;
    let hash = digest(&std::fs::read(temp.path())?);
    let path = request_dir.join(format!("fit-inputs-{hash}.safetensors"));
    match temp.persist_noclobber(&path) {
        Ok(_) => {}
        Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => ensure!(
            digest(&std::fs::read(&path)?) == hash,
            "existing supplemental bytes changed"
        ),
        Err(e) => return Err(e.error.into()),
    }
    Ok(Some(TensorFile {
        path: path.canonicalize()?,
        sha256: hash,
    }))
}

pub fn prepare_fit<D: PlanDomain + Serialize>(
    source: &FitSource<'_, D>,
    mode: CompilationMode,
    request_dir: &Path,
) -> Result<PreparedFit> {
    prepare_fit_with_native(source,mode,request_dir,&BTreeSet::new(),None)
}

/// Prepare the authorized allocation groups from a capture. A prefix can only produce a temporary candidate.
pub fn prepare_fit_with_native<D: PlanDomain + Serialize>(
    source: &FitSource<'_, D>, mode: CompilationMode, request_dir: &Path,
    native_leaves: &BTreeSet<String>, active_groups: Option<&BTreeSet<usize>>,
) -> Result<PreparedFit> {
    prepare_fit_at(source,mode,request_dir,native_leaves,active_groups,None)
}

pub fn prepare_fit_at<D:PlanDomain+Serialize>(source:&FitSource<'_,D>,mode:CompilationMode,request_dir:&Path,
    native_leaves:&BTreeSet<String>,active_groups:Option<&BTreeSet<usize>>,stage_directory:Option<&Path>
)->Result<PreparedFit>{
    prepare_fit_at_with_knobs(source, mode, request_dir, native_leaves, active_groups, stage_directory, &FitKnobs::default(), None)
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_fit_at_with_knobs<D:PlanDomain+Serialize>(source:&FitSource<'_,D>,mode:CompilationMode,request_dir:&Path,
    native_leaves:&BTreeSet<String>,active_groups:Option<&BTreeSet<usize>>,stage_directory:Option<&Path>,knobs:&FitKnobs,
    layout: Option<&crate::lowering::online::OnlineLayout>,
)->Result<PreparedFit>{
    validate_prepare_mode(mode, active_groups, knobs)?;
    VerifiedFitSource::bind(source.clone())?.prepare_at(
        mode, request_dir, native_leaves, active_groups, stage_directory, knobs, layout, None,
    )
}

fn validate_prepare_mode(mode: CompilationMode, active_groups: Option<&BTreeSet<usize>>, knobs: &FitKnobs) -> Result<()> {
    ensure!(knobs.is_empty() || mode == CompilationMode::WindTunnelRapid, "fit knobs require WindTunnelRapid");
    ensure!(active_groups.is_none() || mode == CompilationMode::WindTunnelRapid, "a partial allocation cannot seal a release");
    Ok(())
}

impl<D: PlanDomain + Serialize> VerifiedFitSource<'_, D> {
    /// Prepare one physical batch or final release against the bound source.
    /// Replacement replay is temporary and cannot replace the signed capture histories.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_at(&self, mode: CompilationMode, request_dir: &Path,
        native_leaves: &BTreeSet<String>, active_groups: Option<&BTreeSet<usize>>, stage_directory: Option<&Path>, knobs: &FitKnobs,
        layout: Option<&crate::lowering::online::OnlineLayout>, stage_replay: Option<&crate::lowering::StageEvidenceArchive>,
    ) -> Result<PreparedFit> {
        validate_prepare_mode(mode, active_groups, knobs)?;
        if let Some(archive) = stage_replay {
            let mut overlay = self.stage_evidence.borrow_mut();
            let evidence = overlay.get_or_insert_with(|| self.source.evidence.clone());
            evidence.stage_replay = Some(archive.clone());
            let prepared = prepare_verified(self, evidence, mode, request_dir, native_leaves, active_groups, stage_directory, knobs, layout);
            evidence.stage_replay = None;
            prepared
        } else {
            prepare_verified(self, self.source.evidence, mode, request_dir, native_leaves, active_groups, stage_directory, knobs, layout)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_verified<D: PlanDomain + Serialize>(verified: &VerifiedFitSource<'_, D>,
    source_evidence: &FitEvidence, mode: CompilationMode, request_dir: &Path,
    native_leaves: &BTreeSet<String>, active_groups: Option<&BTreeSet<usize>>, stage_directory: Option<&Path>, knobs: &FitKnobs,
    layout: Option<&crate::lowering::online::OnlineLayout>,
) -> Result<PreparedFit> {
    let source = &verified.source;
    let plan = source.plan;
    let topo = plan.topology.as_ref().expect("verified fit topology");
    let program = plan.fitting.as_ref().expect("verified fitting program");
    if let Some(archive) = &source_evidence.stage_replay {
        ensure!(archive.plan_sha256 == verified.plan_sha256
            && archive.checkpoint_config_sha256 == topo.compatibility.checkpoint_config_sha256(),
            "staged archive differs from the pinned plan or checkpoint");
        if let Some(routes) = &plan.bank_routing {
            for history in &archive.histories { history.verify_requested_banks(routes)?; }
        }
    }
    let binding = verified.capture_binding();
    let geometry = verified.geometry();
    let circuit = plan
        .circuit
        .as_ref()
        .or_else(|| plan.domain_spec.embedded_circuit())
        .context("tensor fitting requires the declared circuit")?;
    let plan_sha256 = &verified.plan_sha256;
    let (physical, profile) = match layout {
        Some(layout) => {
            verified.verify_layout(layout)?;
            layout.fit_binding(circuit, source.placement, plan_sha256, active_groups.is_some())?
        }
        None => crate::lowering::online::physical_supplied_placement(
            circuit, source_evidence, source.placement, source.widened_slots,
        )?,
    };
    if !plan.capture_stages.is_empty() {
        let authored_schedule = physical.with_rapid_omissions(&BTreeSet::new()).capture_plan()?;
        ensure!(
            authored_schedule.stages == plan.capture_stages,
            "capture schedule differs from resolved circuit"
        );
    }
    let allocation = allocate_neural_registers(&physical, source.widened_slots)?;
    source_evidence.require_sealed_dml_support(&allocation, mode)?;
    let selection = source_evidence.stage_replay.as_ref().map(|a| a.selection.clone()).unwrap_or_default();
    let rapid_semantics = layout.map_or(RapidSemantics::default(), |layout| layout.rapid_semantics());
    let scoped_rapid = mode == CompilationMode::WindTunnelRapid && rapid_semantics == RapidSemantics::ScopedLeaf;
    let omitted = if scoped_rapid {
        source_evidence.rapid_omitted_leaves(&allocation, &selection)?
    } else {
        BTreeSet::new()
    };
    let (physical, allocation) = if omitted.is_empty() {
        (physical, allocation)
    } else {
        let physical = physical.with_rapid_omissions(&omitted);
        let allocation = allocate_neural_registers(&physical, source.widened_slots)?;
        (std::borrow::Cow::Owned(physical), allocation)
    };
    let schedule = physical.capture_plan()?;
    if let Some(receipt) = &profile {
        crate::ir::placement::verify_selected_allocation(receipt, &allocation)?;
    }
    let effective = knobs.apply(&physical, &allocation, source.widened_slots, program, source_evidence)?;
    let (physical, allocation, program, evidence, schedule) = match &effective {
        Some(value) => (std::borrow::Cow::Borrowed(&value.circuit), value.allocation.clone(), &value.program, &value.evidence, value.circuit.capture_plan()?),
        None => (physical, allocation, program, source_evidence, schedule),
    };
    if rapid_semantics == RapidSemantics::FrozenCoalesced {
        let archive = evidence.stage_replay.as_ref().context("historical Rapid semantics require a frozen archive")?;
        ensure!(mode == CompilationMode::WindTunnelRapid && active_groups.is_none()
            && archive.frozen_executable_sha256.is_some() && !archive.fit_batches.is_empty()
            && &archive.plan_sha256 == plan_sha256 && archive.allocation_sha256 == allocation.physical_sha256()?,
            "historical Rapid semantics require the frozen executable and original allocation");
    }
    crate::lowering::online::margin::payload::verify_registration(evidence, &allocation)?;
    let required_inventory=program.required_inventory(&allocation);
    let mut registered_native=native_leaves.clone();
    registered_native.extend(allocation.allocated_wires.iter().filter(|w|
        crate::cartridge_compile::category_v2::registered_leaf(evidence,w)).map(|w|w.label.clone()));
    let native_leaves=&registered_native;
    let source_dir = verified.source_path.parent().context("missing capture parent")?;
    let stage_dir=stage_directory.unwrap_or(source_dir).canonicalize()?;
    let mut outcomes = BTreeMap::new();
    let mut stages = Vec::new();
    let mut allocated = BTreeMap::new();
    let mut supplemental = SidecarRowMatrices::new();
    let mut contrasts = super::fisher_geometry::SameModeFitSupport::default();
    let mut verification = verification::VerificationRows::default();
    let mut obligations = BTreeMap::new();
    let mut operation_rows=BTreeMap::new();
    let mut fisher_histories = BTreeMap::new();
    let mut semantic_history_indices=BTreeMap::new();
    let mut consumed = BTreeSet::new();
    let mut used_kernel = BTreeSet::new();
    let mut native_groups = BTreeSet::new();
    let mut phase_carriers = BTreeMap::new();
    let mut carrier_measurements = BTreeSet::new();
    let mut native_seen = BTreeSet::new();
    ensure!(
        program
            .kernels
            .iter()
            .all(|k| k.kernel.is_direct_leaf_kernel() || !k.receivers.is_empty()),
        "analytical operation requires declared physical receivers"
    );
    if let Some(groups) = active_groups {
        ensure!(groups.iter().all(|&group|group < allocation.coalesced_groups.len()), "stage request names an unknown physical group");
    }

    let sensors = if effective.is_some() {
        // Knobs are applied after source authentication. Use their exact projected
        // inputs rather than treating a modified FitEvidence as the source corpus.
        std::rc::Rc::new(super::operations::semantic::sensors::SensorPairs::resolve(program, evidence, &allocation)?)
    } else {
        verified.sensor_pairs(program, &allocation, &selection)?
    };
    let packs = evidence.packed()?;
    let archive_scope = evidence.stage_replay.as_ref().and_then(|archive| archive.retained_groups.as_ref());
    ensure!(selection.is_empty() || mode == CompilationMode::WindTunnelRapid,"operator stage selection is Rapid-only");
    let mut unavailable = if archive_scope.is_some() || !selection.is_empty() {
        ensure!(mode == CompilationMode::WindTunnelRapid, "a sparse Rapid stage archive cannot seal a release");
        ensure!(!evidence.physical_histories.is_empty(), "sparse staged capture lacks the original physical registration");
        let unavailable = evidence.uninhabited_groups_with_sensors(program, &physical, &allocation, mode, &selection, rapid_semantics, &sensors)?;
        let admitted: BTreeSet<_> = (0..allocation.coalesced_groups.len()).filter(|id| !unavailable.contains_key(id)).collect();
        let full: BTreeSet<_>=(0..allocation.coalesced_groups.len()).collect();
        let retained = archive_scope.unwrap_or(&full);
        ensure!(&admitted == retained, "archived Rapid receiver subset differs from the physically inhabited allocation");
        ensure!(active_groups.is_none_or(|active| active.is_subset(retained)), "partial stage selected an unavailable physical receiver");
        unavailable
    } else if evidence.physical_histories.is_empty() && evidence.measured_readouts.values().any(|r| matches!(r, MeasuredSqlReadout::NoFitCompetitor)) {
        let omitted = evidence.sql_readout_omissions(&allocation)?;
        ensure!(mode == CompilationMode::WindTunnelRapid || omitted.is_empty(),
            "sealed compilation has unavailable SQL readouts {omitted:?}");
        omitted
    } else if !evidence.physical_histories.payload_readouts.is_empty() || evidence.measured_readouts.values().any(|r| r.omission().is_some())
        || allocation.allocated_wires.iter().any(|w| sensors.uninhabited(&w.label, &evidence.physical_histories.tapes)) {
        evidence.uninhabited_groups_with_sensors(program, &physical, &allocation, mode, &selection, rapid_semantics, &sensors)?
    } else {BTreeMap::new()};
    if scoped_rapid && archive_scope.is_none() {
        for wire in &allocation.allocated_wires {
            if let Some(reason) = evidence.dml_support_omission(wire)? {
                unavailable.insert(wire.coalesce_group_id, reason);
            }
        }
    }
    if let Some(profile) = &profile {
        if !profile.omitted_leaves.is_empty() {
            ensure!(mode == CompilationMode::WindTunnelRapid && allocation.allocated_wires.iter().enumerate().all(|(i, w)|
                profile.omitted_leaves.contains(&i) == unavailable.contains_key(&w.coalesce_group_id)),
                "placement selection differs from the verified Rapid receiver census");
        }
    }
    if !unavailable.is_empty() && unavailable.len() == allocation.coalesced_groups.len() {
        bail!("no valid retained physical receivers: {unavailable:?}");
    }
    let mut receivers = BTreeMap::new();
    let measured_kernels = program
        .kernels
        .iter()
        .filter(|kernel| !kernel.receivers.is_empty())
        .map(|kernel| super::operations::resolve_receivers(kernel, &allocation,evidence,&required_inventory))
        .collect::<Result<Vec<_>>>()?;
    for k in &measured_kernels {
        ensure!(
            !k.key.is_empty() && !outcomes.contains_key(&k.key) && k.depends_on.is_empty(),
            "duplicate or unresolved independent analytical kernel"
        );
        let active = active_groups.is_none_or(|groups| {
            let owns = |r: &FitReceiver| allocation.allocated_wires.iter().any(|w|
                (w.wire.leaf_name.as_ref().unwrap_or(&w.label)==r.leaf() || w.label==r.leaf()) && groups.contains(&w.coalesce_group_id));
            match k.kernel {
                FitKernel::LaminarTransport{..} => k.receivers.iter().any(owns),
                _ => k.receivers.iter().all(owns),
            }
        });
        let available = k.receivers.iter().all(|receiver| allocation.allocated_wires.iter().any(|wire| {
            (wire.label == receiver.leaf() || wire.wire.leaf_name.as_deref() == Some(receiver.leaf()))
                && !unavailable.contains_key(&wire.coalesce_group_id)
                && archive_scope.is_none_or(|retained| retained.contains(&wire.coalesce_group_id))
        }));
        let (outcome, stage) = if active && available {
            super::operations::stage(k, &allocation, evidence, mode)?
        } else {
            (FitDisposition::Omitted{reason:FitOmission::UpstreamUnavailable},None)
        };
        for r in &k.receivers {
            if matches!(r, FitReceiver::Clipboard { .. }) { continue; }
            ensure!(
                receivers.insert(r.leaf().to_string(), (k, r)).is_none(),
                "multiple numerical fits claim one physical receiver"
            );
        }
        if let Some(s) = stage {
            if evidence.physical_histories.semantic_twins.contains_key(&k.key) {
                let (matrices, histories) = super::operations::semantic::observed::operands(k,evidence,&allocation,&physical,
                    &stage_dir,source_dir,plan_sha256,topo.compatibility.checkpoint_config_sha256(),geometry)?;
                semantic_history_indices.insert(k.key.clone(),histories);
                for (name,rows) in matrices { ensure!(supplemental.insert(name,rows).is_none(),"duplicate physical semantic operand"); }
            }
            if let Some(probe)=crate::lowering::online::relational::RelationalProbe::resolve(k,&allocation,&evidence.physical_histories,archive_scope)? {
                let archive=evidence.stage_replay.as_ref().context("joint relational forward requires a physical stage archive")?;
                let substrate=evidence.installed_substrate_sha256.as_deref().context("relational forward lacks installed substrate witness")?;
                probe.check_registration(k,evidence,source_dir)?;
                let tensors=probe.read(k,archive,&stage_dir,substrate,&allocation)?;
                for (name,matrix) in tensors {ensure!(supplemental.insert(name,matrix).is_none(),"two numerical kernels claim the same joined operand");}
            }
            stages.push(s);
        }
        outcomes.insert(k.key.clone(), outcome);
        used_kernel.insert(&k.key);
        consumed.insert(k.key.clone());
    }
    if mode == CompilationMode::ReleaseSealed && allocation.coalesced_groups.len() > 1 {
        ensure!(
            evidence.stage_replay.is_some(),
            "multi-group release requires independent deployed receiver histories"
        );
    }

    let mut wire_stage_keys = Vec::with_capacity(allocation.allocated_wires.len());
    for (wire_index, wire) in allocation.allocated_wires.iter().enumerate() {
        let short_key = wire
            .wire
            .leaf_name
            .as_deref()
            .unwrap_or(&wire.label)
            .to_string();
        let key=if required_inventory.contains(&wire.label) || native_leaves.contains(&wire.label) || evidence.phase_carriers.contains_key(&wire.label) || evidence.stages.contains_key(&wire.label) {wire.label.clone()} else {short_key.clone()};
        wire_stage_keys.push(key.clone());
        ensure!(
            !outcomes.contains_key(&key),
            "ambiguous numerical leaf name {key}"
        );
        ensure!(wire.label==short_key || !evidence.stages.contains_key(&short_key) || !evidence.stages.contains_key(&wire.label),"{key}: ambiguous compact and scoped observations for the same receiver");
        let evidence_key=if evidence.stages.contains_key(&wire.label){&wire.label}else{&short_key};
        consumed.insert(evidence_key.clone());
        let native_key = native_leaves.get(&wire.label).or_else(|| native_leaves.get(&short_key));
        let by_native = native_key.is_some();
        if wire.span.mount==portia_core::MountPolicy::DynamicBank(portia_core::CartridgeBank::ThinkingStance)
            && portia_core::domain::epistemic::CognitiveHabit::PRECOMMITMENT.iter().any(|(_,name)|*name==short_key)
        {
            let signed=evidence.physical_histories.precommitment.contains_key(&wire.label);
            ensure!(by_native==signed && (!evidence.stages.contains_key(evidence_key) || signed),
                "{key}: thought-entry habit requires its own pinned cross-domain SHW source");
        }
        let is_carrier=matches!(wire.wire.organ(),Organ::PhaseCarrier{..});
        let phase_measurement=evidence.phase_carriers.get(&key);
        if let Some(measurement)=phase_measurement {
            ensure!(is_carrier && !by_native && plan.bank_routing.is_some() && !measurement.preview_checkpoint.as_os_str().is_empty(),
                "{key}: phase measurement must belong to one deterministic routed carrier");
            carrier_measurements.insert(key.clone());
        }
        if let Some(declared) = native_key { native_seen.insert(declared.clone()); }
        let physically_missing = unavailable.get(&wire.coalesce_group_id).copied();
        if physically_missing.is_some() || active_groups.is_some_and(|active|!active.contains(&wire.coalesce_group_id)) {
            consumed.insert(key.clone());
            outcomes.insert(key.clone(),FitDisposition::Omitted{reason:physically_missing.unwrap_or(FitOmission::UpstreamUnavailable)});
            if let Some(kernel)=program.kernels.iter().find(|k|k.key==key) {used_kernel.insert(&kernel.key);}
            continue;
        }
        if let Some(result) = super::operations::semantic::clipboard_outcome(
            wire, &key, &allocation, &measured_kernels, &outcomes, evidence, by_native,
        )? {
            if matches!(result, FitDisposition::Fitted { .. }) {
                super::operations::semantic::check_placement(wire, &plan.placement, plan.bank_routing.as_ref(), active_groups.is_some())?;
            } else {
                for k in &measured_kernels {
                    if k.receivers.iter().any(|r| matches!(r,FitReceiver::Clipboard {leaf,..} if leaf==&key)) {
                        stages.retain(|s| s.key!=k.key);
                        outcomes.insert(k.key.clone(),result.clone());
                    }
                }
            }
            consumed.insert(key.clone());
            outcomes.insert(key,result);
            continue;
        }
        if by_native || is_carrier {
            ensure!(!(by_native && is_carrier),"{key}: phase carrier already belongs to its physical emitter");
            ensure!(!receivers.contains_key(&key) && !program.kernels.iter().any(|k|k.key==key), "{key}: both numerical and native compilation claim this physical leaf");
            let group=&allocation.coalesced_groups[wire.coalesce_group_id];
            ensure!(if is_carrier {group.member_wire_indices.len()==1} else {group.member_wire_indices.iter().all(|&n|{let w=&allocation.allocated_wires[n];native_leaves.contains(&w.label)||native_leaves.contains(w.wire.leaf_name.as_ref().unwrap_or(&w.label))})}, "{key}: a physical group must have one solver");
            let rows=evidence.stages.get(evidence_key).map(Vec::as_slice).unwrap_or_default();
            let mut selection=FitSelectors::default();let mut folds=WorldFolds::default();
            for (_, row) in evidence.fit_rows(evidence_key, rows)? {
                selectors(&mut selection,row.fold,row.role).push(row.row);
                if row.role!=EvidenceRole::Background {
                    match row.fold {EvidenceFold::Fit=>&mut folds.fit,EvidenceFold::Guard=>&mut folds.guard}.insert(row.world_id.clone());
                }
            }
            let upstream_missing=group.predecessor_groups.iter().filter(|&id| archive_scope.is_none_or(|g|g.contains(id))).any(|&id| allocation.coalesced_groups[id].member_wire_indices.iter().any(|&n| {
                let w=&allocation.allocated_wires[n]; let done=active_groups.is_some() && evidence.stage_replay.as_ref().is_some_and(|a|a.stages.iter().any(|s|s.receiver_groups.contains(&id))); !done && !matches!(outcomes.get(&w.label).or_else(||outcomes.get(w.wire.leaf_name.as_ref().unwrap_or(&w.label))),Some(FitDisposition::Fitted{..}))
            }));
            let missing=if upstream_missing {Some(FitOmission::UpstreamUnavailable)} else if is_carrier && phase_measurement.is_none(){Some(FitOmission::MissingMeasurements)}else{insufficient(&selection,mode)};
            let outcome=if let Some(reason)=missing {
                ensure!(mode==CompilationMode::WindTunnelRapid,"release native stage {key} missing {reason:?}");
                FitDisposition::Omitted{reason}
            } else {
                let archive=evidence.stage_replay.as_ref().context("native realization requires measured physical receiver histories")?;
                let staged=archive.predecessor_fit_rows(&physical,&allocation,wire.coalesce_group_id,&stage_dir,plan_sha256,topo.compatibility.checkpoint_config_sha256())?;
                if matches!(wire.wire.organ(),Organ::MarginAssist{..}) {
                    if let Some(rail)=evidence.receiver_rails.get(&wire.label) {
                        let expected=crate::lowering::online::margin::NativeContrast::registered(evidence,wire)?;
                        ensure!(staged.observed_margin.as_ref()==Some(&expected) && staged.margin.as_ref().and_then(|m|m.homogeneous_rail.as_deref())==Some(rail),
                            "{key}: raw staged logit contrast or installed rail differs from registered margin");
                    }
                }
                let mut registered=Vec::new();
                for (ordinal, row) in evidence.fit_rows(evidence_key, rows)? {
                    if let Some(origins)=evidence.physical_histories.rows.get(evidence_key) {
                        ensure!(origins.len()==rows.len(),"native rows and history registration differ in length");
                        let id=origins[ordinal].context("unregistered native source sample")?;
                        let origin=evidence.physical_histories.tapes.get(id).context("native sample outside source corpus")?;
                        ensure!(origin.world_id==row.world_id && origin.fold==row.fold && origin.pack==row.pack && origin.role==row.role,"native observation changed its physical supervision");
                        let matches = |index| archive.histories.get(index)
                            .is_some_and(|history: &crate::lowering::CaptureHistory| history.same_requested_cursor(origin));
                        if let Some(candidate) = staged.on.iter().chain(&staged.off).find(|r| matches(r.history_index)) {
                            if is_carrier {
                                registered.push((candidate, &archive.histories[candidate.history_index]));
                            }
                        } else {
                            ensure!(!is_carrier && staged.native.values().flatten().any(|r| matches(r.history_index)),
                                "native physical source was not present in the mounted predecessor pass");
                        }
                        continue;
                    }
                    let table=if row.role==EvidenceRole::Positive{&staged.on}else{&staged.off};
                    let id=table.get(row.row).context("native evidence selector exceeds the receiver matrix")?;
                    ensure!(id.world_id==row.world_id && id.pack==row.pack && id.fold==row.fold && id.role==row.role, "{key}: native fit evidence disagrees with measured receiver history");
                    if is_carrier {registered.push((id,archive.histories.get(id.history_index).context("phase carrier history out of range")?));}
                }
                if let Some(m)=phase_measurement {
                    // Every physical carrier row must have exactly one declared source.
                    // In particular, an unregistered extra off row cannot borrow another slot's controls.
                    let admitted = registered.iter().map(|(r, _)| r.history_index).collect::<BTreeSet<_>>();
                    ensure!(registered.len() == admitted.len()
                        && admitted.len() == staged.on.len() + staged.off.len()
                        && staged.on.iter().chain(&staged.off).all(|r| admitted.contains(&r.history_index)),
                        "{key}: physical carrier operands differ from the registered source cursors");
                    super::operations::phase::register(wire,&key,m,&registered)?;
                    phase_carriers.insert(key.clone(),super::operations::phase::Carrier{wire_index,measurement:m.clone()});
                } else {native_groups.insert(wire.coalesce_group_id);}
                FitDisposition::Fitted{worlds:folds}
            };
            consumed.insert(key.clone());outcomes.insert(key,outcome);continue;
        }
        let fitted_operand = receivers
            .get(&key)
            .copied()
            .or_else(|| receivers.get(&wire.label).copied());
        if let Some((op, receiver)) = fitted_operand {
            let result = outcomes[&op.key].clone();
            if !matches!(result, FitDisposition::Fitted { .. }) {
                outcomes.insert(
                    key.clone(),
                    FitDisposition::Omitted {
                        reason: FitOmission::UpstreamUnavailable,
                    },
                );
                consumed.insert(key);
                continue;
            }
            if !matches!(receiver, FitReceiver::Transport { .. }) {
                ensure!(
                    allocation.coalesced_groups[wire.coalesce_group_id]
                        .member_wire_indices
                        .len()
                        == 1
                        && wire.inhibited_by.is_empty(),
                    "relational receiver has unverified coalesced/inhibited writes"
                );
                ensure!(
                    evidence
                        .stages
                        .get(&key)
                        .is_none_or(|e| e == &evidence.stages[&op.key]),
                    "relational receiver must use the jointly observed edge pairs"
                );
                allocated.insert(
                    key.clone(),
                    (
                        MountTarget::resolved(wire.span.mount),
                        wire.rel_slot_lo,
                        wire.rel_slot_hi,
                    ),
                );
                consumed.insert(key.clone());
                outcomes.insert(key, result);
                continue;
            }
        }
        let rows = evidence
            .stages
            .get(evidence_key)
            .map(Vec::as_slice)
            .unwrap_or_default();
        consumed.insert(key.clone());
        let authored: Vec<_> = program.kernels.iter().filter(|k| k.key == key).collect();
        ensure!(authored.len() <= 1, "duplicate authored fit kernel {key}");
        let authored = authored.first().copied();
        if let Some(k) = authored {
            ensure!(
                k.layer.get() == wire.host_mlp_layer,
                "{key} kernel moved off allocated host"
            );
            used_kernel.insert(&k.key);
        }
        let layer = LayerIndex::new(wire.host_mlp_layer);
        let mut selected = FitSelectors::default();
        let mut worlds = WorldFolds::default();
        let mut known = BTreeSet::new();
        let mut pres = Vec::new();
        let mut residuals = Vec::new();
        let histories=evidence.physical_histories.rows.get(evidence_key);
        if let Some(reg)=histories {ensure!(reg.len()==rows.len(),"{key}: logical row/tape counts differ");}
        let group=&allocation.coalesced_groups[wire.coalesce_group_id];
        let needs_predecessor = group.fit_predecessors().iter().any(|id| archive_scope.is_none_or(|retained| retained.contains(id)));
        if !rows.is_empty() && needs_predecessor && evidence.stage_replay.as_ref().is_none_or(|a|!a.stages.iter().any(|stage|stage.receiver_groups.contains(&wire.coalesce_group_id))){
            ensure!(mode==CompilationMode::WindTunnelRapid,"release stage {key} missing its physical predecessor");
            outcomes.insert(key.clone(),FitDisposition::Omitted{reason:FitOmission::UpstreamUnavailable});
            continue;
        }
        let mut applied_rows=Vec::new();
        let mut verification_sources = Vec::new();
        let mut registered_fisher = Vec::new();
        let scoped = geometry.contains_key(&format!("{evidence_key}.positive_activations"));
        if scoped && (histories.is_none() || evidence.stage_replay.is_none()) {
            ensure!(
                source.scoped_gates.matches(evidence_key.as_str(), wire.host_mlp_layer, &binding.raw_safetensors_sha256, wire.wire.organ()),
                "{key}: scoped evidence does not belong to the resolved physical layer"
            );
        }
        let physical_rows = evidence
            .stage_replay
            .as_ref()
            .filter(|_| {
                !rows.is_empty() && matches!(wire.wire.organ(), Organ::ResidualRotation { .. })
            })
            .map(|archive| {
                archive.predecessor_fit_rows(
                    &physical,
                    &allocation,
                    wire.coalesce_group_id,
                    &stage_dir,
                    plan_sha256,
                    topo.compatibility.checkpoint_config_sha256(),
                )
            })
            .transpose()?;
        let original = if matches!(wire.wire.organ(), Organ::ResidualRotation { .. }) {
            PipeSlotObligationSpec::for_allocated_leaf(source.obligations, wire)?
        } else {
            None
        };
        let mut declared_rows = BTreeSet::new();
        if let Some(obligation) = original.filter(|_| physical_rows.is_some() && !scoped) {
            for (role, indices) in [(EvidenceRole::Positive, &obligation.positive_prompt_indices),
                (EvidenceRole::Negative, &obligation.negative_prompt_indices),
                (EvidenceRole::Background, &obligation.background_prompt_indices)] {
                declared_rows.extend(indices.iter().map(|&i| (role, i)));
            }
        }
        let predecessor = evidence.stage_replay.as_ref().and_then(|archive| archive.stages.iter()
            .find(|stage| stage.receiver_groups.contains(&wire.coalesce_group_id)));
        let mut seen_cursors = BTreeMap::new();
        let mut seen_rows = BTreeMap::new();
        for (ordinal,r) in rows.iter().enumerate() {
            let registered=histories.map(|tapes|tapes[ordinal]);
            let physical_sibling = scoped && source.scoped_gates.observed_sibling(evidence_key, r)?;
            ensure!(!physical_sibling || registered.is_some(), "{key}: missing replay classification for a measured sibling");
            if registered == Some(None) {
                ensure!(mode == CompilationMode::WindTunnelRapid,
                    "release stage {key} lacks the physical intervention history for {} row {}", r.world_id, r.row);
                // A deflated lane still has measured static operands. Replaying its
                // tokens through stock weights cannot reconstruct its intervention.
                if active_groups.is_some() || evidence.stage_replay.is_some()
                    || !group.predecessor_groups.is_empty() || !physical_sibling {
                    continue;
                }
            }
            applied_rows.push(r.clone());
            ensure!(
                known.insert((r.role, r.row)),
                "{key}: duplicate evidence row within role"
            );
            // A staged solver without a declared global source addresses its own role matrices.
            let role_local = scoped || (registered.is_some() && physical_rows.is_some() && original.is_none());
            let address = if role_local {
                verification::EvidenceAddress::RoleLocal(r.role, r.row)
            } else { verification::EvidenceAddress::Global(r.row) };
            ensure!(
                seen_rows
                    .insert(address, (&r.world_id, r.fold, r.role))
                    .is_none(),
                "{key}: overlapping or conflicting supervision"
            );
            if r.role != EvidenceRole::Background {
                match r.fold { EvidenceFold::Fit => &mut worlds.fit, EvidenceFold::Guard => &mut worlds.guard }.insert(r.world_id.clone());
            }
            let index = if matches!(wire.wire.organ(), Organ::ResidualRotation { .. }) {
                let (a, b) = if scoped {
                    let role = rows_key(r.role);
                    (
                        format!("{evidence_key}.{role}_activations"),
                        format!("{evidence_key}.{role}_residuals"),
                    )
                } else {
                    (format!("activations.{layer}"), format!("residuals.{layer}"))
                };
                let mut replayed_history = None;
                let mut registered_history = None;
                let (pre,res)=if let (Some(Some(tape)),Some(physical))=(registered,&physical_rows) {
                    let measured=evidence.stage_replay.as_ref().context("missing stage archive")?;
                    let original=evidence.physical_histories.tapes.get(tape).context("registered tape out of range")?;
                    ensure!(original.world_id==r.world_id && original.pack==r.pack && original.fold==r.fold && original.role==r.role,"{key}: registered tape differs from supervised world/fold/role");
                    let table=if r.role==EvidenceRole::Positive{&physical.on}else{&physical.off};
                    let mut matching=table.iter().filter(|row|measured.histories.get(row.history_index).is_some_and(|measured|measured.same_requested_cursor(original)));
                    let actual=matching.next().context("registered physical tape absent from installed predecessor capture")?;
                    ensure!(matching.next().is_none(), "{key}: ambiguous measured precursor tape");
                    // Several different authenticated pairs can share the same lane
                    // and cursor. They contribute one independent root's total mass.
                    let previous = seen_cursors.insert((r.role,actual.history_index), physical_sibling);
                    ensure!(previous.is_none_or(|verified| verified && physical_sibling), "{key}: repeated precursor tape");
                    replayed_history = Some(&measured.histories[actual.history_index]);
                    registered_history = Some(actual.history_index);
                    (&actual.pre_mlp,&actual.residual)
                }else {
                let pre = geometry
                    .get(&a)
                    .and_then(|v| v.get(r.row))
                    .with_context(|| format!("{key}: missing {a} row {}", r.row))?;
                let res = geometry
                    .get(&b)
                    .and_then(|v| v.get(r.row))
                    .with_context(|| format!("{key}: missing measured {b} row {}", r.row))?;
                ensure!(
                    pre.len() == res.len() && !pre.is_empty(),
                    "{key}: residual and pre-MLP widths differ"
                );
                if let Some(physical) = &physical_rows {
                    let expected = if r.role == EvidenceRole::Positive {
                        &physical.on
                    } else {
                        &physical.off
                    };
                    let matches = expected
                        .iter()
                        .filter(|p| {
                            p.role == r.role
                                && p.fold == r.fold
                                && p.world_id == r.world_id
                                && p.pack == r.pack
                                && &p.pre_mlp == pre
                                && &p.residual == res
                        })
                        .collect::<Vec<_>>();
                    ensure!(matches.len()==1 && seen_cursors.insert((r.role,matches[0].history_index), false).is_none(), "{key}: training row does not uniquely identify its measured predecessor tape and residual");
                }
                    (pre,res)
                };
                let origin = if !scoped && physical_rows.is_none() {
                    let history = registered.flatten().map(|id| evidence.physical_histories.tapes
                        .get(id).context("global receiver history index outside the capture")).transpose()?;
                    verification::VerificationOrigin::Captured { row: r, history }
                } else if let Some(history) = replayed_history {
                    if let verification::EvidenceAddress::Global(_) = address {
                        ensure!(declared_rows.contains(&(r.role,r.row)), "{key}: source row {} was not declared in its physical role", r.row);
                    }
                    let pass = predecessor.context("measured receiver has no authenticated predecessor")?;
                    verification::VerificationOrigin::Replayed { address, row:r, measured:history, executable:pass.predecessor.executable_sha256.as_deref() }
                } else {
                    verification::VerificationOrigin::RoleLocal
                };
                verification_sources.push(origin);
                registered_fisher.push(registered_history);
                pres.push(pre.clone());
                residuals.push(res.clone());
                pres.len() - 1
            } else {
                r.row
            };
            selectors(&mut selected, r.fold, r.role).push(index);
        }
        let group = &allocation.coalesced_groups[wire.coalesce_group_id];
        let selected_predecessors = || group.predecessor_groups.iter().filter(|&id| archive_scope.is_none_or(|g|g.contains(id)));
        let missing_predecessor = selected_predecessors().any(|p| {
            allocation.coalesced_groups[*p]
                .member_wire_indices
                .iter()
                .any(|&idx| {
                    let leaf = &allocation.allocated_wires[idx];
                    let local=leaf.wire.leaf_name.as_deref().unwrap_or(&leaf.label);
                    let already_captured=active_groups.is_some() && evidence.stage_replay.as_ref().is_some_and(|a|a.stages.iter().any(|s|s.receiver_groups.contains(p)));
                    !already_captured && !matches!(outcomes.get(&leaf.label).or_else(||outcomes.get(local)),Some(FitDisposition::Fitted{..}))
                })
        });
        let unsupported = if selected_predecessors().next().is_some()
            && (evidence.stage_replay.is_none() || missing_predecessor)
        {
            Some(FitOmission::UpstreamUnavailable)
        } else if group.member_wire_indices.len() > 1 || !wire.inhibited_by.is_empty() {
            Some(FitOmission::MissingMeasurements)
        } else if authored.is_some_and(|a| {
            a.depends_on
                .iter()
                .any(|d| !matches!(outcomes.get(d), Some(FitDisposition::Fitted { .. })))
        }) {
            Some(FitOmission::UpstreamUnavailable)
        } else {
            insufficient(&selected, mode).or(evidence.payload_guard_omission(wire, &selected)?)
        };
        let omit = |why: FitOmission| -> Result<FitDisposition> {
            ensure!(
                mode == CompilationMode::WindTunnelRapid,
                "release stage {key} lacks evidence: {why:?}"
            );
            Ok(FitDisposition::Omitted { reason: why })
        };
        if let Some(why) = unsupported {
            outcomes.insert(key.clone(), omit(why)?);
            continue;
        }
        operation_rows.insert(key.clone(),applied_rows.clone());
        if registered_fisher.iter().any(Option::is_some) { fisher_histories.insert(key.clone(), registered_fisher); }
        let slots = wire.rel_slot_hi - wire.rel_slot_lo;
        let (kernel, inputs) = if let Organ::ResidualRotation {
            target_dir, angle, ..
        } = wire.wire.organ()
        {
            let radians = angle.radians();
            let sensor = sensors.archived_target(wire, evidence, physical_rows.as_ref(), &mut supplemental)?;
            let installed = evidence.measured_sql_readout(wire)?.and_then(|r| r.direction());
            ensure!(sensor.is_none() || installed.is_none(), "{key}: paired sensor and installed token readout both claim the receiver");
            let measured = sensor.as_deref().or(installed);
            ensure!(target_dir.is_empty() || measured.is_none_or(|direction| direction == target_dir), "{key}: declared target differs from measured SQL readout");
            let target = measured.unwrap_or(target_dir)
                .iter()
                .map(|v| v * radians.signum())
                .collect::<Vec<_>>();
            let kernel = FitKernel::FisherDiode {
                slots,
                angle_rad: radians.abs(),
                target_column: fitted_operand.and_then(|(_, r)| {
                    if let FitReceiver::Transport { column, .. } = r {
                        Some(*column)
                    } else {
                        None
                    }
                }),
            };
            ensure!(
                target.len() == pres[0].len() && target.iter().any(|&x| x != 0.),
                "{key}: declared target has no measured hidden-width direction"
            );
            ensure!(
                authored.is_none_or(|a| a.kernel == kernel && a.inputs.is_empty()),
                "{key}: runtime Fisher settings differ from authored rotation"
            );
            let prefix = format!("fit.{key}");
            let mut inputs: BTreeMap<String, String> = ["activations", "residuals", "target"]
                .into_iter()
                .map(|r| (r.into(), format!("{prefix}.{r}")))
                .collect();
            for (role, values) in super::fisher_geometry::operands(
                evidence_key, &applied_rows, evidence, geometry, pres[0].len(),
            )? {
                let address = format!("{prefix}.{role}");
                supplemental.insert(address.clone(), values);
                inputs.insert(role.to_owned(), address);
            }
            let verified = pres.iter().zip(&residuals).zip(verification_sources)
                .map(|((pre, residual), origin)| verification.insert(layer, pre, residual, origin))
                .collect::<Result<Vec<_>>>()?;
            let indices = |fit: &[usize], guard: &[usize]| {
                fit.iter().chain(guard).map(|&i| verified[i]).collect()
            };
            let mount = MountTarget::resolved(wire.span.mount);
            let mut ob = PipeSlotObligationSpec {
                obligation_id: key.clone(),
                organ: None,
                readout_contrast: None,
                layer,
                mount: mount.clone(),
                slots: SlotRange::try_new(wire.rel_slot_lo, wire.rel_slot_hi)?,
                positive_prompt_indices: indices(&selected.fit_positive, &selected.guard_positive),
                negative_prompt_indices: indices(&selected.fit_negative, &selected.guard_negative),
                background_prompt_indices: indices(
                    &selected.fit_background,
                    &selected.guard_background,
                ),
                v_target: target.clone(),
                theta_rad: radians.abs(),
                gate_target: 1.,
                gate_neg_target: -6.,
                expected_mode: None,
            };
            if let Some(original) = original {
                ensure!(
                    original.layer == layer && original.mount == mount && original.organ.is_none(),
                    "{key}: native obligations disagree with resolved organ"
                );
                ob.expected_mode = original.expected_mode;
                ob.gate_target = original.gate_target;
                ob.gate_neg_target = original.gate_neg_target;
            }
            contrasts.register(&schedule, wire.coalesce_group_id, &ob,
                selected.fit_positive.iter().map(|&i| verified[i]))?;
            obligations.insert(key.clone(), ob);
            supplemental.insert(inputs["activations"].clone(), pres);
            supplemental.insert(inputs["residuals"].clone(), residuals);
            if let Some((op, FitReceiver::Transport { at_destination, .. })) = fitted_operand {
                inputs.insert(
                    "target".into(),
                    format!(
                        "stage.{}.{}",
                        op.key,
                        if *at_destination {
                            "transported"
                        } else {
                            "basis"
                        }
                    ),
                );
            } else {
                supplemental.insert(inputs["target"].clone(), vec![target]);
            }
            (kernel, inputs)
        } else if let Some(a) = authored {
            ensure!(
                a.kernel
                    .inputs()
                    .iter()
                    .all(|role| a.inputs.contains_key(*role))
                    && a.inputs.keys().all(|role| {
                        a.kernel.inputs().contains(&role.as_str())
                            || a.kernel.optional_inputs().contains(&role.as_str())
                    }),
                "{key}: missing or unknown numerical operand"
            );
            (a.kernel.clone(), a.inputs.clone())
        } else {
            outcomes.insert(key.clone(), omit(FitOmission::MissingMeasurements)?);
            continue;
        };
        let outputs = kernel
            .outputs()
            .iter()
            .map(|r| (r.to_string(), format!("stage.{key}.{r}")))
            .collect();
        allocated.insert(
            key.clone(),
            (
                MountTarget::resolved(wire.span.mount),
                wire.rel_slot_lo,
                wire.rel_slot_hi,
            ),
        );
        outcomes.insert(key.clone(), FitDisposition::Fitted { worlds });
        stages.push(FitStage {
            key,
            layer,
            kernel,
            inputs,
            selectors: selected,
            outputs,
        });
    }
    contrasts.bind(&mut stages, &obligations, &verification.activations, &mut supplemental)?;
    ensure!(
        evidence.stages.keys().chain(evidence.paired_midpoints.keys()).all(|k| consumed.contains(k)),
        "capture includes supervision for an absent circuit leaf"
    );
    ensure!(
        program.kernels.iter().all(|k| used_kernel.contains(&k.key)),
        "plan includes numerical kernels outside its circuit"
    );
    for duty in &required_inventory {
        ensure!(!duty.trim().is_empty(), "empty required stage identity");
        let disposition = outcomes.entry(duty.clone()).or_insert(FitDisposition::Omitted {
            reason: FitOmission::MissingMeasurements,
        });
        ensure!(mode == CompilationMode::WindTunnelRapid || matches!(disposition, FitDisposition::Fitted { .. }),
            "required release stage {duty:?} was never fitted");
    }
    if let (Some(retained), None) = (archive_scope, active_groups) {
        let mut fitted = BTreeSet::new();
        for wire in &allocation.allocated_wires {
            let local_name = wire.wire.leaf_name.as_deref().unwrap_or(&wire.label);
            if matches!(outcomes.get(&wire.label).or_else(||outcomes.get(local_name)),Some(FitDisposition::Fitted{..})) {
                fitted.insert(wire.coalesce_group_id);
            }
        }
        ensure!(&fitted == retained, "realized Rapid groups differ from the verified physical stage selection");
    }
    ensure!(&native_seen==native_leaves,"native declaration is absent from the physical circuit");
    ensure!(evidence.phase_carriers.keys().eq(carrier_measurements.iter()),"unregistered phase carrier measurement");
    ensure!(!stages.is_empty() || !native_groups.is_empty() || !phase_carriers.is_empty(), "no inhabited numerical or native stages");
    let represented:BTreeSet<_>=outcomes.values().filter_map(|o|if let FitDisposition::Fitted{worlds}=o{Some(worlds)}else{None})
        .flat_map(|w|w.fit.iter().chain(&w.guard)).cloned().collect();
    let packs=packs.into_iter().map(|(key,mut folds)|{folds.fit.retain(|id|represented.contains(id));folds.guard.retain(|id|represented.contains(id));(key,folds)}).collect();
    crate::wire::fitting::CompilationReceipt::validate_coverage(
        mode,
        &program.required_packs,
        &packs,
        &outcomes,
    )?;
    ensure!(evidence.receiver_rails.keys().all(|leaf| allocation.allocated_wires.iter().any(|wire| wire.label==*leaf && matches!(wire.wire.organ(), Organ::MarginAssist{..})) || measured_kernels.iter().any(|k|k.receivers.iter().any(|r|matches!(r,FitReceiver::Clipboard{leaf:name,..} if leaf==name)))),
        "rail evidence names a leaf outside an authored margin or semantic clipboard");
    ensure!(evidence.margin_floors.iter().all(|(leaf, floor)| floor.is_finite() && *floor >= 0.
        && evidence.receiver_rails.contains_key(leaf)
        && allocation.allocated_wires.iter().any(|wire| wire.label == *leaf && matches!(wire.wire.organ(), Organ::MarginAssist { .. }))),
        "native margin floor requires a finite nonnegative value and an allocated homogeneous margin receiver");
    let request = FitRequest {
        schema_version: "portia-circuit-fit-request-v1".into(),
        compilation_mode: mode,
        plan_sha256: plan_sha256.clone(),
        recurrent_shutter_request: evidence.recurrent_shutter_request.as_ref().map(|file| -> Result<TensorFile> {
            ensure!(plan.bank_routing.is_some(), "recurrent shutter requests require a dynamic bank policy");
            let path=source.input.parent().unwrap_or(Path::new(".")).join(&file.path).canonicalize()?;
            ensure!(digest(&std::fs::read(&path)?)==file.sha256, "recurrent shutter request SHA mismatch");
            Ok(TensorFile {path, sha256:file.sha256.clone()})
        }).transpose()?,
        micro_probe: None,
        vram_probe_sha256: None,
        installed_substrate_sha256: evidence.installed_substrate_sha256.clone(),
        fit_knobs_sha256: knobs.sha256()?,
        fit_knobs: knobs.clone(),
        source_sha256: verified.source_sha256.clone(),
        checkpoint: FitCheckpoint {
            compatibility: topo.compatibility.clone(),
            revision: source.checkpoint_revision.to_owned(),
        },
        capture: CaptureFile {
            path: verified.capture_path().to_owned(),
            sha256: binding.raw_safetensors_sha256.clone(),
            logical_sha256: binding.logical_capture_sha256.clone(),
        },
        supplemental: supplemental_file(request_dir, &supplemental)?,
        operands: evidence
            .operands
            .as_ref()
            .map(|file| -> Result<TensorFile> {
                let path = source
                    .input
                    .parent()
                    .unwrap_or(Path::new("."))
                    .join(&file.path)
                    .canonicalize()?;
                ensure!(
                    digest(&std::fs::read(&path)?) == file.sha256,
                    "numerical operand archive digest differs"
                );
                Ok(TensorFile {
                    path,
                    sha256: file.sha256.clone(),
                })
            })
            .transpose()?,
        stages,
    };
    operation_rows.extend(measured_kernels.iter().filter_map(|op| evidence.stages.get(&op.key).map(|rows|(op.key.clone(),rows.clone()))));
    ensure!(evidence.native_source.is_none() || (plan.bank_routing.is_some() && evidence.installed_substrate_sha256.is_some() && evidence.recurrent_shutter_request.is_some()),
        "native source requires a new independently captured routed overlay with a registered shutter replay");
    Ok(PreparedFit {
        frozen_numerical: None,
        rapid_selection: selection.publication_receipt_with_semantics(&allocation, program, &unavailable, rapid_semantics)?,
        stance_fragments: evidence.physical_histories.precommitment.values().flat_map(|domains| domains.values().cloned()).collect(),
        margin_floors: evidence.margin_floors.clone(),
        phase_carriers,
        native_source:evidence.native_source.clone(),native_origin:None,
        request,
        required_packs: program.required_packs.clone(),
        packs,
        outcomes,
        obligations,
        active_groups: active_groups.cloned(),
        receiver_rails: evidence.receiver_rails.clone(),
        operation_rows,
        fisher_histories,
        semantic_history_indices,
        measured_kernels,
        native_groups,
        partial:active_groups.is_some(),
        circuit: physical.into_owned(),
        allocation,
        stage_replay: evidence.stage_replay.clone(),
        source_path: verified.source_path.clone(),
        stage_directory:stage_dir,
        source_directory: source_dir.to_owned(),
        installed_substrate_sha256: evidence.installed_substrate_sha256.clone(),
        base_intermediate_size: source.base_intermediate_size,
        widened_slots: source.widened_slots,
        placement_profile: profile,
        allocated,
        routing: plan.bank_routing.clone(),
        wire_stage_keys,
        capture: TensorPipeCaptureResponse::new(verification.activations)
            .with_residuals(verification.residuals),
    })
}
