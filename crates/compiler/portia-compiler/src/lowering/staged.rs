//! Kleisli multi-stage `compile_circuit_staged` runner & asymmetric `EpistemicBus` codebook
//! prebuilder (`lowering::staged`).

use crate::discovery::epistemic::synthesize_epistemic_codebook_asymmetric;
use crate::discovery::gqa_bus::EpistemicAxis;
use crate::error::V2CompilerError;
use crate::ir::regalloc::{
    allocate_neural_registers_with_kv_groups, AllocatedCoalescedGroup, RegisterAllocationPlan,
};
use crate::ir::{Circuit, EpistemicBus, Organ};
mod archive;
pub use archive::{
    ArchivedReceiverRows, ArchivedStage, ArchivedStagePass, FrozenFitBatch, FrozenNumerical, FrozenStageFit, StageEvidenceArchive, StageRefitEvidence, StagedFitRow,
    StagedFitRows, StagedNativeRow,
};
mod calibration;
mod deflation;
pub use deflation::{RecordedDeflation, DeflationBasis, SiblingForward};
mod native;
pub mod online;
pub use native::{HeadwindGuard, PinCaptureHook, PinCapturePort, PinReceiver};
mod replay;
pub(crate) use replay::PhysicalCursor;
mod traversal;
mod verify;
use crate::ir::CaptureStageSpec;
use crate::lowering::extract::rule_worker::{CompiledGroupArtifact, PrebuiltBusCodebook};
use crate::lowering::tables::{CaptureRegistry, CompiledCircuit, ModelGeometryTables};
use crate::lowering::{
    assemble_compiled_circuit, compile_groups_parallel, verify_group_triggers_linked,
};
use crate::wire::WireCartridgeManifestJson;
use portia_arch::ir_id::EpistemicBusId;
pub use replay::{
    CaptureBankSpan, CaptureHistory, InputHistories, ReceiverInput, StageCaptureRequest,
    StageInterferenceReceipt, StageInterferenceReport, StagePass, StageReplay,
};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
pub use traversal::{StageDriver, StageObservation, StageResident, StageTraversal};
pub use verify::{project_stage_manifest, verify_stage_interference, CapturedStageInputs};

pub(crate) type PrebuiltBusMap = BTreeMap<
    EpistemicBusId,
    (
        EpistemicBus,
        PrebuiltBusCodebook,
        BTreeSet<EpistemicAxis>,
        usize,
    ),
>;

pub(crate) fn prebuild_bus_codebooks(
    plan: &RegisterAllocationPlan,
    selected: Option<&BTreeSet<usize>>,
    geom: &ModelGeometryTables,
) -> Result<PrebuiltBusMap, V2CompilerError> {
    let mut buses: BTreeMap<EpistemicBusId, (EpistemicBus, BTreeSet<EpistemicAxis>, usize)> =
        BTreeMap::new();
    for w in plan
        .allocated_wires
        .iter()
        .filter(|w| selected.is_none_or(|ids| ids.contains(&w.coalesce_group_id)))
    {
        match w.wire.organ() {
            Organ::EpistemicStamp { bus, axis, .. } => {
                let entry = buses
                    .entry(bus.id())
                    .or_insert_with(|| (bus.clone(), BTreeSet::new(), 0));
                entry.1.insert(*axis);
            }
            Organ::EpistemicRead { bus, .. } => {
                let entry = buses
                    .entry(bus.id())
                    .or_insert_with(|| (bus.clone(), BTreeSet::new(), 0));
                entry.2 += 1;
            }
            Organ::ResidualRotation { .. }
            | Organ::SubmergedPointer { .. }
            | Organ::DeltaNetControl { .. }
            | Organ::DampHeadwind { .. }
            | Organ::PinIntent { .. }
            | Organ::PhaseCarrier { .. }
            | Organ::MarginAssist { .. }
            | Organ::ReflexGateClamp { .. } => {}
        }
    }

    let mut out = BTreeMap::new();
    for (bus_id, (bus, axes, readers)) in buses {
        let target_gqa = bus.window().target_gqa().get();
        let gqa =
            geom.gqa_layers
                .get(&target_gqa)
                .ok_or_else(|| V2CompilerError::InvalidConfig {
                    context: "compile_circuit(EpistemicBus)",
                    reason: format!(
                        "missing GqaPointerLayer for `{bus}` target GQA layer {target_gqa}"
                    ),
                })?;
        let key_forbidden = gqa.build_key_stamp_forbidden_basis(
            bus.symbolic_copy_heads().as_slice(),
            geom.w_u_top_basis.as_ref(),
        )?;
        let query_forbidden = gqa.build_query_reader_forbidden_basis(
            bus.symbolic_copy_heads().as_slice(),
            geom.w_u_top_basis.as_ref(),
            true,
        )?;
        let codebook = synthesize_epistemic_codebook_asymmetric(
            gqa,
            bus.symbolic_copy_heads(),
            &key_forbidden,
            &query_forbidden,
        )?;
        let min_gain = codebook.min_matched_qk_gain_for(axes.iter());
        if min_gain <= 0.0 {
            return Err(V2CompilerError::DegenerateProjectedTarget {
                rule: bus.to_string(),
                norm: min_gain,
            });
        }
        out.insert(
            bus_id,
            (
                bus,
                PrebuiltBusCodebook {
                    codebook,
                    key_forbidden,
                    query_forbidden,
                },
                axes,
                readers,
            ),
        );
    }
    Ok(out)
}

pub(super) fn verify_compiled_placement(
    receipt: &crate::ir::PlacementProfileReceipt,
    plan: &RegisterAllocationPlan,
    manifest: &WireCartridgeManifestJson,
) -> Result<(), V2CompilerError> {
    crate::ir::placement::verify_selected_allocation(receipt, plan)?;
    for g in &plan.coalesced_groups {
        let mut predecessors = g.fit_predecessors();
        predecessors.retain(|&id| !receipt.omitted_leaves.contains(&plan.coalesced_groups[id].member_wire_indices[0]));
        let partial = project_stage_manifest(manifest, plan, &predecessors)?;
        let sha = partial
            .as_ref()
            .map(|p| p.physical_executable_sha256())
            .transpose()?;
        for &member in &g.member_wire_indices {
            receipt
                .verify_upstream(&receipt.leaves[member].rule, sha.as_deref())
                .map_err(V2CompilerError::WireIntegrity)?;
        }
    }
    Ok(())
}

/// Kleisli multi-stage capture & compilation runner (`circuit.capture_plan()` -> Stage `0..K`).
///
/// Compiles each upstream stage's `CoalesceGroup`s **at most once**, hands Stage `s + 1` the live
/// predecessor executable, compares the replayed receiver inputs under deployed co-activation,
/// and returns the complete [`CompiledCircuit`].
pub fn compile_circuit_staged<F>(
    circuit: &Circuit,
    geom: &ModelGeometryTables,
    capture_stage: F,
) -> Result<CompiledCircuit, V2CompilerError>
where
    F: FnMut(
        &StageCaptureRequest<'_>,
        Option<&WireCartridgeManifestJson>,
        &mut CaptureRegistry,
    ) -> Result<StageReplay, V2CompilerError>,
{
    compile_circuit_staged_with_profile(circuit, geom, None, capture_stage)
}

/// Resolve placement before the first capture, then carry that schedule through each mounted pass.
pub fn compile_circuit_staged_with_profile<F>(
    circuit: &Circuit,
    geom: &ModelGeometryTables,
    measurements: Option<&portia_arch::wire::placement::PlacementMeasurements>,
    mut capture_stage: F,
) -> Result<CompiledCircuit, V2CompilerError>
where
    F: FnMut(
        &StageCaptureRequest<'_>,
        Option<&WireCartridgeManifestJson>,
        &mut CaptureRegistry,
    ) -> Result<StageReplay, V2CompilerError>,
{
    let kv_groups: BTreeMap<usize, usize> = geom
        .gqa_layers
        .iter()
        .map(|(&ly, g)| (ly, g.kv_group_size()))
        .collect();
    let (physical, receipt) =
        circuit.physical_for_compile(crate::ir::placement::CompilePlacement::captured(measurements, geom.widened_slot_capacity, Some(&kv_groups)))?;
    let circuit = physical.as_ref();
    let allocation = allocate_neural_registers_with_kv_groups(
        circuit,
        geom.widened_slot_capacity,
        Some(&kv_groups),
    )?;
    let buses = prebuild_bus_codebooks(&allocation, None, geom)?;
    let codebooks = buses
        .iter()
        .map(|(&id, (_, pre, _, _))| (id, pre.clone()))
        .collect();
    let symbols = crate::ir::IrDocument::from_allocation(&allocation);
    let empty = super::native_group_manifest(std::iter::empty(), &symbols, geom)?;
    let traversal = StageTraversal::new(
        circuit,
        &allocation,
        (0..allocation.coalesced_groups.len()).collect(),
        empty,
        receipt.as_ref(),
        StageResident::Stock,
    )?;
    let mut driver = NativeStageDriver {
        callback: &mut capture_stage,
        geom,
        allocation: &allocation,
        symbols,
        codebooks,
        artifacts: Default::default(),
        captures: Default::default(),
        deployed_headwinds: Default::default(),
        group_stage: Default::default(),
    };
    let (candidate, report) = traversal.execute(&mut driver)?;
    let NativeStageDriver {
        artifacts,
        captures,
        deployed_headwinds,
        group_stage,
        ..
    } = driver;
    let mut result = assemble_compiled_circuit(
        allocation,
        artifacts,
        buses,
        |id| {
            let stage = group_stage[&id];
            let source = &captures[&stage];
            (source, deployed_headwinds.get(&stage).unwrap_or(source))
        },
        geom,
        crate::wire::DEFAULT_SWIGLU_LEAK_CEILING,
        receipt,
        Some(candidate),
    )?;
    report
        .verify(
            &result.manifest.physical_executable_sha256()?,
            &report.allocation_sha256,
        )
        .map_err(V2CompilerError::WireIntegrity)?;
    result.stage_interference = Some(report);
    Ok(result)
}

struct NativeStageDriver<'a, F> {
    callback: &'a mut F,
    geom: &'a ModelGeometryTables,
    allocation: &'a RegisterAllocationPlan,
    symbols: crate::ir::IrDocument,
    codebooks: BTreeMap<EpistemicBusId, PrebuiltBusCodebook>,
    artifacts: BTreeMap<usize, CompiledGroupArtifact>,
    captures: BTreeMap<usize, CaptureRegistry>,
    deployed_headwinds: BTreeMap<usize, CaptureRegistry>,
    group_stage: BTreeMap<usize, usize>,
}

impl<F> StageDriver for NativeStageDriver<'_, F>
where
    F: FnMut(
        &StageCaptureRequest<'_>,
        Option<&WireCartridgeManifestJson>,
        &mut CaptureRegistry,
    ) -> Result<StageReplay, V2CompilerError>,
{
    type Error = V2CompilerError;
    fn capture(
        &mut self,
        request: &StageCaptureRequest<'_>,
        projection: Option<&WireCartridgeManifestJson>,
        _: Option<&CaptureRegistry>,
    ) -> Result<StageObservation, Self::Error> {
        let mut registry = CaptureRegistry::new();
        let replay = (self.callback)(request, projection, &mut registry)?;
        Ok(StageObservation { registry, replay })
    }
    fn retain(
        &mut self,
        stage: &CaptureStageSpec,
        pass: StagePass,
        observation: StageObservation,
    ) -> Result<(), Self::Error> {
        if pass == StagePass::Predecessors {
            self.captures
                .insert(stage.stage_index, observation.registry);
            self.group_stage.extend(
                stage
                    .receiver_groups
                    .iter()
                    .map(|&id| (id, stage.stage_index)),
            );
        } else if !observation.registry.headwind.is_empty() {
            self.deployed_headwinds.insert(stage.stage_index, observation.registry);
        }
        Ok(())
    }
    fn baseline(&self, stage: &CaptureStageSpec) -> Result<Cow<'_, CaptureRegistry>, Self::Error> {
        self.captures
            .get(&stage.stage_index)
            .map(Cow::Borrowed)
            .ok_or_else(|| V2CompilerError::WireIntegrity("missing isolated native capture".into()))
    }
    fn fit(
        &mut self,
        _: &[usize],
        ids: &BTreeSet<usize>,
        _: Option<&WireCartridgeManifestJson>,
    ) -> Result<WireCartridgeManifestJson, Self::Error> {
        let mut batch = BTreeMap::new();
        let mut by_stage: BTreeMap<usize, Vec<&AllocatedCoalescedGroup>> = BTreeMap::new();
        for &id in ids {
            by_stage
                .entry(self.group_stage[&id])
                .or_default()
                .push(&self.allocation.coalesced_groups[id]);
        }
        for (stage, groups) in by_stage {
            let registry = &self.captures[&stage];
            verify_group_triggers_linked(&groups, &self.allocation.allocated_wires, registry)?;
            let compiled = compile_groups_parallel(
                &groups,
                &self.allocation.allocated_wires,
                registry,
                self.geom,
                &self.codebooks,
                false,
            )?;
            batch.extend(groups.into_iter().map(|g| g.group_id).zip(compiled));
        }
        let result = super::native_group_manifest(batch.values(), &self.symbols, self.geom)?;
        self.artifacts.extend(batch);
        Ok(result)
    }
}

#[cfg(test)]
mod tests;
