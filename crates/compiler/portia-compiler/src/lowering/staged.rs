//! Kleisli multi-stage `compile_circuit_staged` runner & asymmetric `EpistemicBus` codebook
//! prebuilder (`lowering::staged`).

use crate::discovery::epistemic::synthesize_epistemic_codebook_asymmetric;
use crate::discovery::gqa_bus::EpistemicAxis;
use crate::error::V2CompilerError;
use crate::ir::regalloc::{
    allocate_neural_registers_with_kv_groups, AllocatedCoalescedGroup, RegisterAllocationPlan,
};
use crate::ir::{CaptureStageSpec, Circuit, EpistemicBus, Organ};
use crate::lowering::audit::chordal::verify_seq_causality_and_provenance;
use crate::lowering::extract::rule_worker::{CompiledGroupArtifact, PrebuiltBusCodebook};
use crate::lowering::tables::{CaptureRegistry, CompiledCircuit, ModelGeometryTables};
use crate::lowering::{assemble_compiled_circuit, compile_groups_parallel, verify_group_triggers_linked};
use crate::wire::{WireCartridgeHeader, WireCartridgeManifestJson, WireSlotEntryJson};
use crate::wire::layer::LayerMap;
use portia_core::{LayerIndex, MountPolicy, WireBankKey};
use std::collections::{BTreeMap, BTreeSet};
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
    geom: &ModelGeometryTables,
) -> Result<PrebuiltBusMap, V2CompilerError> {
    let mut buses: BTreeMap<EpistemicBusId, (EpistemicBus, BTreeSet<EpistemicAxis>, usize)> =
        BTreeMap::new();
    for w in &plan.allocated_wires {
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
            | Organ::MarginAssist { .. }
            | Organ::ReflexGateClamp { .. } => {}
        }
    }

    let mut out = BTreeMap::new();
    for (bus_id, (bus, axes, readers)) in buses {
        let target_gqa = bus.window().target_gqa().get();
        let gqa = geom.gqa_layers.get(&target_gqa).ok_or_else(|| {
            V2CompilerError::InvalidConfig {
                context: "compile_circuit(EpistemicBus)",
                reason: format!(
                    "missing GqaPointerLayer for `{bus}` target GQA layer {target_gqa}"
                ),
            }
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

fn build_partial_stage_manifest(
    cached_arts: &BTreeMap<usize, CompiledGroupArtifact>,
    geom: &ModelGeometryTables,
) -> WireCartridgeManifestJson {
    let mut banks: BTreeMap<WireBankKey, LayerMap<Vec<WireSlotEntryJson>>> = BTreeMap::new();
    let mut permanent_static: LayerMap<Vec<WireSlotEntryJson>> = BTreeMap::new();
    for art in cached_arts.values() {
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
    WireCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: geom.model_id.clone(),
            checkpoint_revision: None,
            capture_sha256: None,
        }),
        model_id: Some(geom.model_id.clone()),
        checkpoint_compatibility: None,
        provenance_record: None,
        placement_study: None,
        placement_profile: None,
        base_intermediate_size: geom.base_intermediate_size,
        widened_slots: geom.widened_slot_capacity,
        native_slot_replacements: cached_arts
            .values()
            .filter_map(|a| a.native_replacement.clone())
            .collect(),
        pin_intents: cached_arts
            .values()
            .filter_map(|a| a.pin_intent.clone())
            .collect(),
        banks,
        permanent_static,
        vocab_patches: Vec::new(),
        softcapped_swiglu: None,
        mode_grammars: BTreeMap::new(),
        bisimulation_receipt: None,
    }
}

/// Kleisli multi-stage capture & compilation runner (`circuit.capture_plan()` -> Stage `0..K`).
///
/// Compiles each upstream stage's `CoalesceGroup`s **at most once**, hands Stage `s + 1` the live
/// upstream `WireCartridgeManifestJson`, stamps `AfterUpstreamStages` provenance automatically,
/// and returns the complete [`CompiledCircuit`].
pub fn compile_circuit_staged<F>(
    circuit: &Circuit,
    geom: &ModelGeometryTables,
    capture_stage: F,
) -> Result<CompiledCircuit, V2CompilerError>
where
    F: FnMut(
        &CaptureStageSpec,
        Option<&WireCartridgeManifestJson>,
        &mut CaptureRegistry,
    ) -> Result<(), V2CompilerError>,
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
        &CaptureStageSpec,
        Option<&WireCartridgeManifestJson>,
        &mut CaptureRegistry,
    ) -> Result<(), V2CompilerError>,
{
    let (physical, receipt) = circuit.physical_for_compile(measurements)?;
    let circuit = physical.as_ref();
    let cap_plan = circuit.capture_plan()?;
    let kv_groups: BTreeMap<usize, usize> = geom
        .gqa_layers
        .iter()
        .map(|(&ly, g)| (ly, g.kv_group_size()))
        .collect();
    let reg_plan = allocate_neural_registers_with_kv_groups(
        circuit,
        geom.widened_slot_capacity,
        Some(&kv_groups),
    )?;
    let bus_meta = prebuild_bus_codebooks(&reg_plan, geom)?;
    let codebooks_only: BTreeMap<EpistemicBusId, PrebuiltBusCodebook> = bus_meta
        .iter()
        .map(|(&id, (_, pre, _, _))| (id, pre.clone()))
        .collect();

    let mut registry = CaptureRegistry::new();
    let symbols = crate::ir::IrDocument::from_allocation(&reg_plan);
    let mut cached_arts: BTreeMap<usize, CompiledGroupArtifact> = BTreeMap::new();
    let mut partial_manifest: Option<WireCartridgeManifestJson> = None;

    for (s_idx, stage) in cap_plan.stages.iter().enumerate() {
        capture_stage(stage, partial_manifest.as_ref(), &mut registry)?;
        for &(trig, layer) in &stage.triggers {
            registry.stamp_stage_provenance_if_arrival(trig, layer, &stage.upstream_mounted_layers);
        }
        if let Some(next_stage) = cap_plan.stages.get(s_idx + 1) {
            let needed: Vec<&AllocatedCoalescedGroup> = reg_plan
                .coalesced_groups
                .iter()
                .filter(|g| {
                    next_stage
                        .upstream_mounted_layers
                        .contains(&LayerIndex::new(g.host_mlp_layer))
                        && !cached_arts.contains_key(&g.group_id)
                })
                .collect();
            verify_group_triggers_linked(&needed, &reg_plan.allocated_wires, &registry)?;
            let new_arts = compile_groups_parallel(
                &needed,
                &reg_plan.allocated_wires,
                &registry,
                geom,
                &codebooks_only,
                false,
            )?;
            for (g, art) in needed.into_iter().zip(new_arts) {
                cached_arts.insert(g.group_id, art);
            }
            let mut partial = build_partial_stage_manifest(&cached_arts, geom);
            partial.pin_intents = partial.pin_intents.into_iter().map(|pin| symbols.published_clipboard(pin)).collect::<Result<_,_>>()?;
            partial.placement_profile = receipt.clone();
            partial_manifest = Some(partial);
        }
    }

    let remaining: Vec<&AllocatedCoalescedGroup> = reg_plan
        .coalesced_groups
        .iter()
        .filter(|g| !cached_arts.contains_key(&g.group_id))
        .collect();
    verify_group_triggers_linked(&remaining, &reg_plan.allocated_wires, &registry)?;
    verify_seq_causality_and_provenance(circuit, &registry)?;
    let rem_arts = compile_groups_parallel(
        &remaining,
        &reg_plan.allocated_wires,
        &registry,
        geom,
        &codebooks_only,
        false,
    )?;
    for (g, art) in remaining.into_iter().zip(rem_arts) {
        cached_arts.insert(g.group_id, art);
    }

    let ordered_arts: Vec<CompiledGroupArtifact> = (0..reg_plan.coalesced_groups.len())
        .map(|gid| cached_arts.remove(&gid).expect("all groups compiled"))
        .collect();
    assemble_compiled_circuit(
        reg_plan,
        ordered_arts,
        bus_meta,
        &registry,
        geom,
        crate::wire::DEFAULT_SWIGLU_LEAK_CEILING,
        receipt,
    )
}
