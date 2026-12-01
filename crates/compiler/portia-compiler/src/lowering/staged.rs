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
pub use archive::{ArchivedReceiverRows, ArchivedStage, ArchivedStagePass, StagedFitRows, StagedFitRow, StagedNativeRow, StageEvidenceArchive};
mod calibration;
mod deflation;
pub use deflation::{RecordedDeflation, DeflationBasis, SiblingForward};
mod native;
pub mod online;
pub use native::{HeadwindGuard, PinReceiver, PinCaptureHook, PinCapturePort};
mod replay;
mod verify;
use crate::lowering::extract::rule_worker::{CompiledGroupArtifact, PrebuiltBusCodebook};
use crate::lowering::tables::{CaptureRegistry, CompiledCircuit, ModelGeometryTables};
use crate::lowering::{
    assemble_compiled_circuit, compile_groups_parallel, verify_group_triggers_linked,
};
use crate::wire::layer::LayerMap;
use crate::wire::{WireCartridgeHeader, WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::{LayerIndex, MountPolicy, WireBankKey};
pub use replay::{
    CaptureBankSpan, CaptureHistory, InputHistories, ReceiverInput, StageCaptureRequest, StageInterferenceReceipt,
    StageInterferenceReport, StagePass, StageReplay,
};
use std::collections::{BTreeMap, BTreeSet};
pub use verify::{project_stage_manifest, verify_stage_interference, CapturedStageInputs};
use portia_arch::ir_id::EpistemicBusId;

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
    for w in plan.allocated_wires.iter().filter(|w|selected.is_none_or(|ids|ids.contains(&w.coalesce_group_id))) {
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
            | Organ::PhaseCarrier { .. } | Organ::MarginAssist { .. }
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

fn build_partial_stage_manifest<'a>(
    artifact: impl Fn(usize) -> Option<&'a CompiledGroupArtifact>,
    groups: &BTreeSet<usize>,
    symbols: &crate::ir::IrDocument,
    geom: &ModelGeometryTables,
) -> Result<Option<WireCartridgeManifestJson>, V2CompilerError> {
    if groups.is_empty() {
        return Ok(None);
    }
    let arts = groups
        .iter()
        .map(|id| {
            artifact(*id).ok_or_else(|| {
                V2CompilerError::WireIntegrity(format!("group {id} has not been compiled"))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut gram = BTreeMap::new();
    let mut banks: BTreeMap<WireBankKey, LayerMap<Vec<WireSlotEntryJson>>> = BTreeMap::new();
    let mut permanent_static: LayerMap<Vec<WireSlotEntryJson>> = BTreeMap::new();
    for art in &arts {
        for (mode, g) in &art.mode_grammar_entries {
            if gram.insert(*mode, g.clone()).is_some_and(|prev| prev != *g) {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "conflicting grammar for {mode:?} in staged mount"
                )));
            }
        }
        let Some(ref entry) = art.entry else {
            continue;
        };
        let lk = LayerIndex::new(art.host_mlp_layer);
        match art.mount_policy {
            MountPolicy::PermanentStatic => {
                permanent_static.entry(lk).or_default().push(entry.clone());
            }
            MountPolicy::DynamicBank(bank) => {
                banks
                    .entry(WireBankKey(bank))
                    .or_default()
                    .entry(lk)
                    .or_default()
                    .push(entry.clone());
            }
        }
    }
    Ok(Some(WireCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: geom.model_id.clone(),
            checkpoint_revision: None,
            capture_sha256: None,
        }),
        model_id: Some(geom.model_id.clone()),
        checkpoint_compatibility: None,
        provenance_record: None,
        compilation: None,
        placement_study: None,
        placement_profile: None,
        base_intermediate_size: geom.base_intermediate_size,
        widened_slots: geom.widened_slot_capacity,
        native_slot_replacements: arts
            .iter()
            .filter_map(|a| a.native_replacement.clone())
            .collect(),
        pin_intents: arts.iter().filter_map(|a| a.pin_intent.clone())
            .map(|pin| symbols.published_clipboard(pin)).collect::<Result<_, _>>()?,
        banks,
        permanent_static,
        vocab_patches: Vec::new(),
        softcapped_swiglu: None,
        mode_grammars: gram,
        bank_release: None,
        bisimulation_receipt: None,
    }))
}

pub(super) fn verify_compiled_placement(
    receipt: &crate::ir::PlacementProfileReceipt,
    plan: &RegisterAllocationPlan,
    artifacts: &BTreeMap<usize, CompiledGroupArtifact>,
    geom: &ModelGeometryTables,
) -> Result<(), V2CompilerError> {
    crate::ir::placement::verify_selected_allocation(receipt, plan)?;
    let symbols = crate::ir::IrDocument::from_allocation(plan);
    for g in &plan.coalesced_groups {
        let partial =
            build_partial_stage_manifest(|id| artifacts.get(&id), &g.predecessor_groups, &symbols, geom)?;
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
        circuit.physical_for_compile(measurements, geom.widened_slot_capacity, Some(&kv_groups))?;
    let circuit = physical.as_ref();
    let cap_plan = circuit.capture_plan()?;
    let reg_plan = allocate_neural_registers_with_kv_groups(
        circuit,
        geom.widened_slot_capacity,
        Some(&kv_groups),
    )?;
    let bus_meta = prebuild_bus_codebooks(&reg_plan,None, geom)?;
    let codebooks_only: BTreeMap<EpistemicBusId, PrebuiltBusCodebook> = bus_meta
        .iter()
        .map(|(&id, (_, pre, _, _))| (id, pre.clone()))
        .collect();

    let allocation_sha256 = reg_plan.physical_sha256()?;
    let symbols = crate::ir::IrDocument::from_allocation(&reg_plan);
    let mut artifacts = BTreeMap::new();
    let mut inputs = Vec::new();
    let mut group_stage = BTreeMap::new();
    for stage in &cap_plan.stages {
        let mut partial =
            build_partial_stage_manifest(|id| artifacts.get(&id), &stage.predecessor_groups, &symbols, geom)?;
        if let Some(p) = &mut partial {
            p.placement_profile = receipt.clone();
        }
        let sha = partial
            .as_ref()
            .map(|p| p.physical_executable_sha256())
            .transpose()?;
        if let Some(p) = &receipt {
            for &gid in &stage.receiver_groups {
                for &leaf in &reg_plan.coalesced_groups[gid].member_wire_indices {
                    p.verify_upstream(&cap_plan.candidates[leaf].rule, sha.as_deref())
                        .map_err(V2CompilerError::WireIntegrity)?;
                }
            }
        }
        let mut registry = CaptureRegistry::new();
        let mut replay = capture_stage(
            &StageCaptureRequest {
                pass: StagePass::Predecessors,
                stage,
                allocation: &reg_plan,
                mounted_groups: &stage.predecessor_groups,
                replay_histories: None,
            },
            partial.as_ref(),
            &mut registry,
        )?;
        replay.verify(
            sha.as_deref(),
            &replay::installed_banks(partial.as_ref()),
            stage,
            &registry,
            &cap_plan.stages,
            &reg_plan,
        )?;
        let groups: Vec<&AllocatedCoalescedGroup> = stage
            .receiver_groups
            .iter()
            .map(|&id| &reg_plan.coalesced_groups[id])
            .collect();
        verify_group_triggers_linked(&groups, &reg_plan.allocated_wires, &registry)?;
        let compiled = compile_groups_parallel(
            &groups,
            &reg_plan.allocated_wires,
            &registry,
            geom,
            &codebooks_only,
            false,
        )?;
        for (g, art) in groups.into_iter().zip(compiled) {
            artifacts.insert(g.group_id, art);
            group_stage.insert(g.group_id, stage.stage_index);
        }
        inputs.push((replay, registry));
    }
    let mut checks = Vec::new();
    for (stage, (reference, isolated)) in cap_plan.stages.iter().zip(&inputs) {
        let groups = reference.deployed_groups(stage, &reg_plan);
        let bound = stage
            .receiver_groups
            .iter()
            .flat_map(|&id| &reg_plan.coalesced_groups[id].member_wire_indices)
            .map(|&i| f64::from(reg_plan.allocated_wires[i].wire.receiver_input_bound))
            .fold(f64::INFINITY, f64::min);
        let check = if groups == stage.predecessor_groups {
            replay::compare(
                stage,
                (isolated, reference),
                (isolated, reference),
                bound,
                groups,
                (&reg_plan, &allocation_sha256),
            )?
        } else {
            let partial = build_partial_stage_manifest(|id| artifacts.get(&id), &groups, &symbols, geom)?;
            let sha = partial
                .as_ref()
                .map(|p| p.physical_executable_sha256())
                .transpose()?;
            let mut physical = CaptureRegistry::new();
            let mut observed = capture_stage(
                &StageCaptureRequest {
                    pass: StagePass::Deployed,
                    stage,
                    allocation: &reg_plan,
                    mounted_groups: &groups,
                    replay_histories: Some(&reference.histories),
                },
                partial.as_ref(),
                &mut physical,
            )?;
            observed.verify(
                sha.as_deref(),
                &replay::installed_banks(partial.as_ref()),
                stage,
                &physical,
                &cap_plan.stages,
                &reg_plan,
            )?;
            replay::compare(
                stage,
                (isolated, reference),
                (&physical, &observed),
                bound,
                groups,
                (&reg_plan, &allocation_sha256),
            )?
        };
        checks.push(check);
    }
    if !(0..reg_plan.coalesced_groups.len()).all(|id| artifacts.contains_key(&id)) {
        return Err(V2CompilerError::WireIntegrity("missing compiled stage group".into()));
    }
    let mut result = assemble_compiled_circuit(
        reg_plan,
        artifacts,
        bus_meta,
        |id, t, l| inputs[group_stage[&id]].1.resolve(t, l),
        geom,
        crate::wire::DEFAULT_SWIGLU_LEAK_CEILING,
        receipt,
    )?;
    let report = StageInterferenceReport {
        allocated_groups: cap_plan.coalesced_slot_groups,
        omitted_groups: Default::default(),
        executable_sha256: result.manifest.physical_executable_sha256()?,
        allocation_sha256,
        stages: checks,
    };
    report
        .verify(
            &result.manifest.physical_executable_sha256()?,
            &report.allocation_sha256,
        )
        .map_err(V2CompilerError::WireIntegrity)?;
    result.stage_interference = Some(report);
    Ok(result)
}
