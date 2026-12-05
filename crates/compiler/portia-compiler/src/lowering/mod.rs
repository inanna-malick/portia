//! Lowering & Kleisli Staged Linker Pass (`lowering`): Links a compositional [`Circuit`] against
//! [`CaptureRegistry`], coalesces $\mathfrak{so}(d)$ Lie equivalence classes, and emits a verified
//! [`WireCartridgeManifestJson`].

pub(crate) mod audit;
pub mod bisimulation;
pub mod captures;
pub(crate) mod extract;
mod staged;
pub use staged::online;
pub(crate) use staged::PhysicalCursor;
pub mod tables;

pub use audit::chordal::min_positive_chordal_push_cosine;
pub use bisimulation::verify_wire_cartridge_bisimulation;
pub use extract::coalesce::build_union_forbidden_subspace;
pub use staged::{StageDriver, StageObservation, StageResident, StageTraversal, project_stage_manifest, HeadwindGuard, PinReceiver, PinCaptureHook, PinCapturePort, FrozenFitBatch, ArchivedStage, ArchivedStagePass, ArchivedReceiverRows, StagedFitRows, StagedFitRow, StagedNativeRow, StageEvidenceArchive, verify_stage_interference, CapturedStageInputs, compile_circuit_staged, compile_circuit_staged_with_profile, CaptureBankSpan, CaptureHistory, DeflationBasis, RecordedDeflation, SiblingForward, InputHistories,
    ReceiverInput, StagePass, StageReplay, StageCaptureRequest, StageInterferenceReceipt, StageInterferenceReport, StageRefitEvidence, FrozenStageFit, FrozenNumerical};
pub use tables::{
    AxisCapture, CaptureRegistry, CaptureStageProvenance, CompiledCircuit, CompiledProgramV2,
    KeySpanCapture, LocusCapture, ModelGeometryTables, RuleCaptureData,
};

use crate::error::V2CompilerError;
use crate::ir::regalloc::{
    allocate_neural_registers_with_kv_groups, AllocatedCoalescedGroup, AllocatedWireLeaf,
    RegisterAllocationPlan,
};
use crate::ir::scope_types::{CartridgeScope, ScopedCircuit};
use crate::ir::{Circuit, EpistemicBridgeAudit, Organ, TriggerHandle};
use crate::lowering::audit::chordal::verify_seq_causality_and_provenance;
use crate::lowering::extract::coalesce::compile_coalesced_group;
use crate::lowering::extract::rule_worker::{CompiledGroupArtifact, PrebuiltBusCodebook};
use crate::lowering::staged::{prebuild_bus_codebooks, PrebuiltBusMap};
use crate::wire::{
    DEFAULT_SWIGLU_LEAK_CEILING, ModeDecodeAudit, ResidualSource, WireBisimulationReceipt,
    WireCartridgeHeader, WireCartridgeManifestJson,
};
use portia_core::{LayerIndex, MountPolicy, WireBankKey};
use rayon::prelude::*;
use std::collections::{BTreeMap,BTreeSet};
use portia_arch::ir_id::EpistemicBusId;

pub(crate) fn compile_groups_parallel(
    groups: &[&AllocatedCoalescedGroup],
    all_wires: &[AllocatedWireLeaf],
    registry: &CaptureRegistry,
    geom: &ModelGeometryTables,
    bus_codebooks: &BTreeMap<EpistemicBusId, PrebuiltBusCodebook>,
    build_concolic_lenses: bool,
) -> Result<Vec<CompiledGroupArtifact>, V2CompilerError> {
    groups
        .par_iter()
        .map(|group| {
            compile_coalesced_group(group, all_wires, registry, geom, bus_codebooks, build_concolic_lenses)
        })
        .collect()
}

pub(crate) fn verify_group_triggers_linked(
    groups: &[&AllocatedCoalescedGroup],
    all_wires: &[AllocatedWireLeaf],
    registry: &CaptureRegistry,
) -> Result<(), V2CompilerError> {
    for g in groups {
        let layer = LayerIndex::new(g.host_mlp_layer);
        let _ = registry.resolve(g.trigger, layer)?;
        for inh in &g.inhibited_by {
            let _ = registry.resolve(inh.trigger, inh.layer)?;
        }
        for &w_idx in &g.member_wire_indices {
            if let Organ::ReflexGateClamp {
                benign_contrast: Some(loc),
                ..
            } = all_wires[w_idx].wire.organ()
            {
                let _ = registry.resolve(TriggerHandle::Locus(*loc), layer)?;
            }
        }
    }
    Ok(())
}

/// Encode a fitted batch in global allocation order, including its document's published pin IDs.
pub(super) fn native_group_manifest<'a>(
    artifacts: impl IntoIterator<Item = &'a CompiledGroupArtifact>,
    symbols: &crate::ir::IrDocument,
    geom: &ModelGeometryTables,
) -> Result<WireCartridgeManifestJson, V2CompilerError> {
    let mut manifest = WireCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: geom.model_id.clone(),
            checkpoint_revision: None,
            capture_sha256: None,
        }),
        model_id: Some(geom.model_id.clone()),
        base_intermediate_size: geom.base_intermediate_size,
        widened_slots: geom.widened_slot_capacity,
        ..Default::default()
    };
    for art in artifacts {
        for (mode, grammar) in &art.mode_grammar_entries {
            if manifest
                .mode_grammars
                .insert(*mode, grammar.clone())
                .is_some_and(|old| old != *grammar)
            {
                return Err(V2CompilerError::InvalidConfig {
                    context: "compile_circuit(mode_grammars)",
                    reason: format!("conflicting grammar bindings for mode `{}`", mode.as_str()),
                });
            }
        }
        if let Some(native) = &art.native_replacement {
            manifest.native_slot_replacements.push(native.clone());
        }
        if let Some(pin) = &art.pin_intent {
            manifest.pin_intents.push(symbols.published_clipboard(pin.clone())?);
        }
        if let Some(entry) = &art.entry {
            let layers = match art.mount_policy {
                MountPolicy::PermanentStatic => &mut manifest.permanent_static,
                MountPolicy::DynamicBank(bank) => manifest.banks.entry(WireBankKey(bank)).or_default(),
            };
            layers.entry(LayerIndex::new(art.host_mlp_layer)).or_default().push(entry.clone());
        }
    }
    Ok(manifest)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_compiled_circuit<'a>(
    mut plan: RegisterAllocationPlan,
    artifacts: BTreeMap<usize, CompiledGroupArtifact>,
    bus_meta: PrebuiltBusMap,
    sources: impl Fn(usize) -> (&'a CaptureRegistry, &'a CaptureRegistry),
    geom: &ModelGeometryTables,
    leak_ceiling: f64,
    placement_profile: Option<crate::ir::PlacementProfileReceipt>,
    realized_manifest: Option<WireCartridgeManifestJson>,
) -> Result<CompiledCircuit, V2CompilerError> {
    if !leak_ceiling.is_finite() || leak_ceiling <= 0.0 {
        return Err(V2CompilerError::InvalidConfig {
            context: "assemble_compiled_circuit(leak_ceiling)",
            reason: format!("leak_ceiling must be finite and > 0, got {leak_ceiling}"),
        });
    }
    let symbols = crate::ir::IrDocument::from_allocation(&plan);
    let mut manifest = if let Some(candidate) = realized_manifest {
        if candidate.base_intermediate_size != geom.base_intermediate_size
            || candidate.widened_slots != geom.widened_slot_capacity
            || candidate.model_id.as_deref() != Some(geom.model_id.as_str())
        {
            return Err(V2CompilerError::WireIntegrity("staged executable differs from native model geometry".into()));
        }
        candidate
    } else {
        native_group_manifest(artifacts.values(), &symbols, geom)?
    };
    if let Some(receipt) = &placement_profile {
        staged::verify_compiled_placement(receipt, &plan, &manifest)?;
    }
    let mut concolic_lenses = BTreeMap::new();
    let mut resolved_target_dirs = BTreeMap::new();
    let mut deltanet_controls = Vec::new();
    let mut reflex_clamps = Vec::new();
    let mut post_bf16_bus_leaks: BTreeMap<EpistemicBusId, f64> = BTreeMap::new();

    let mut total_leaves_verified = 0usize;
    let mut total_pos_checked = 0usize;
    let mut total_neg_checked = 0usize;
    let mut min_pos_gate = f64::INFINITY;
    let mut max_neg_gate = f64::NEG_INFINITY;
    let mut max_neg_leak_l2 = 0.0_f64;
    let mut max_post_bf16_forb_rad = 0.0_f64;
    let mut max_post_bf16_forb_tan = 0.0_f64;
    let mut min_pos_cos = f64::INFINITY;
    let mut any_active_entry = false;

    let mut headwind_audits = Vec::new();
    let mut margin_assists = Vec::new();
    for (gid, art) in artifacts {
        if let (Some(_), Some(entry)) = (&art.headwind_audit, &art.entry) {
            let group = &mut plan.coalesced_groups[gid];
            group.rel_slot_lo = entry.slot_lo - geom.base_intermediate_size;
            group.rel_slot_hi = entry.slot_hi - geom.base_intermediate_size;
            for &i in &group.member_wire_indices {
                plan.allocated_wires[i].rel_slot_lo = group.rel_slot_lo;
                plan.allocated_wires[i].rel_slot_hi = group.rel_slot_hi;
            }
        }
        if let Some(mut audit) = art.headwind_audit {
            if matches!(audit.target, crate::wire::HeadwindTarget::Conditional { .. }) {
                let group = &plan.coalesced_groups[gid];
                let leaf = &plan.allocated_wires[group.member_wire_indices[0]];
                let Organ::DampHeadwind { wrong_minus_right, .. } = leaf.wire.organ() else {
                    return Err(V2CompilerError::WireIntegrity("conditional headwind audit belongs to a different organ".into()));
                };
                let layer = LayerIndex::new(group.host_mlp_layer);
                let guard_source = sources(gid).1;
                let guard = guard_source.headwind.get(&(group.trigger, layer)).ok_or_else(||
                    V2CompilerError::WireIntegrity("missing native headwind controls at the deployed receiver".into()))?;
                let native = &geom.downstream_mlps[&group.host_mlp_layer];
                let axis = guard_source.target_direction(&leaf.label, layer, wrong_minus_right, native.hidden_dim)?;
                crate::solvers::mlp::headwind::verify_mounted_conditional(guard, native, axis, geom.w_u_top_basis.as_ref(), &mut audit, &manifest)?;
            }
            headwind_audits.push(audit);
        }
        if art.pin_intent.is_some() {
            // Recurrent latching is exercised on the exported checkpoint, outside the MLP audit.
            continue;
        }
        total_leaves_verified += art.member_labels.len();
        deltanet_controls.extend(art.deltanet_audits);
        reflex_clamps.extend(art.reflex_audits);
        for (bid, lk) in art.bus_post_bf16_wv_leaks {
            let e = post_bf16_bus_leaks.entry(bid).or_insert(0.0);
            *e = e.max(lk);
        }
        total_pos_checked += art.pos_checked;
        total_neg_checked += art.neg_checked;

        let Some(entry) = art.entry else {
            continue;
        };
        if let Some(audit) = art.margin_assist {
            max_neg_leak_l2 = max_neg_leak_l2.max(art.max_neg_leak_l2);
            margin_assists.push(audit);
            continue;
        }
        any_active_entry = true;
        min_pos_gate = min_pos_gate.min(art.min_pos_gate);
        max_neg_gate = max_neg_gate.max(art.max_neg_gate);
        max_neg_leak_l2 = max_neg_leak_l2.max(art.max_neg_leak_l2);
        max_post_bf16_forb_rad = max_post_bf16_forb_rad.max(art.post_bf16_forbidden_leak_rad);
        max_post_bf16_forb_tan = max_post_bf16_forb_tan.max(art.post_bf16_forbidden_leak_tan);
        let layer_key = LayerIndex::new(art.host_mlp_layer);
        let cap = sources(gid).0.resolve(art.trigger, layer_key)?;
        let mut rule_cos = min_positive_chordal_push_cosine(
            &entry,
            &cap.polarities,
            &cap.on_cursor_pre_mlp,
            &art.target_hat,
            None,
        );
        if !cap.solver_config.extra_on_cursor_rows.is_empty()
            && cap
                .polarities
                .iter()
                .all(|&p| p == crate::solvers::swiglu::polarity::CursorPolarity::PlusOne)
        {
            let ext_mat = crate::numerics::StateMatrix::from_rows(
                "extra_on_audit",
                &cap.solver_config.extra_on_cursor_rows,
            )?;
            let ext_pol = vec![
                crate::solvers::swiglu::polarity::CursorPolarity::PlusOne;
                ext_mat.nrows()
            ];
            rule_cos = rule_cos.min(min_positive_chordal_push_cosine(
                &entry,
                &ext_pol,
                &ext_mat,
                &art.target_hat,
                None,
            ));
        }
        min_pos_cos = min_pos_cos.min(rule_cos);
        for member_lbl in &art.member_labels {
            resolved_target_dirs.insert(member_lbl.clone(), art.resolved_unit_omega.clone());
        }
        resolved_target_dirs.insert(art.group_name.clone(), art.resolved_unit_omega);
        if let Some(lens) = art.lens {
            for member_lbl in &art.member_labels {
                concolic_lenses.insert(member_lbl.clone(), lens.clone());
            }
            concolic_lenses.insert(art.group_name, lens);
        }

    }

    let mut epistemic_bridges = Vec::with_capacity(bus_meta.len());
    for (bus_id, (bus, pre, axes, reader_count)) in bus_meta {
        let min_matched_qk_gain = pre.codebook.min_matched_qk_gain_for(axes.iter());
        epistemic_bridges.push(EpistemicBridgeAudit {
            bridge_name: symbols.published_id(bus_id).ok_or_else(|| V2CompilerError::WireIntegrity("compiled bus absent from allocated document".into()))?.to_string(),
            window: bus.window(),
            axes_stamped: axes.into_iter().collect(),
            reader_count,
            min_matched_qk_gain,
            max_cross_axis_crosstalk: pre.codebook.max_cross_axis_crosstalk,
            max_wv_leakage: pre.codebook.max_wv_leakage,
            max_post_bf16_wv_leakage: post_bf16_bus_leaks.get(&bus_id).copied().unwrap_or(0.0),
        });
    }

    epistemic_bridges.sort_by(|a,b|a.bridge_name.cmp(&b.bridge_name));

    let exclusively_stance =
        !any_active_entry && (!headwind_audits.is_empty() || !margin_assists.is_empty());
    let (eff_min_pos, eff_max_neg, eff_min_cos) = if any_active_entry {
        let cos = if min_pos_cos.is_finite() { min_pos_cos } else { 0.0 };
        (min_pos_gate, max_neg_gate, cos)
    } else if exclusively_stance {
        (0., 0., 0.)
    } else {
        (1.0, -10.0, 1.0)
    };

    let receipt = WireBisimulationReceipt {
        headwind_audits,
        margin_assists,
        total_leaves_verified,
        positive_rows_checked: total_pos_checked,
        negative_rows_checked: total_neg_checked,
        min_positive_gate_pre_silu: eff_min_pos,
        max_negative_gate_pre_silu: eff_max_neg,
        max_negative_swiglu_leak_l2: max_neg_leak_l2,
        leak_ceiling,
        min_positive_chordal_cosine: eff_min_cos,
        mode_decode: ModeDecodeAudit::Unchecked,
        residual_source: if exclusively_stance {
            ResidualSource::PhysicalStanceAudit
        } else {
            ResidualSource::SolverPostFitGateAndPushAudit
        },
        post_bf16_forbidden_leak_rad: Some(max_post_bf16_forb_rad),
        post_bf16_forbidden_leak_tan: Some(max_post_bf16_forb_tan),
        epistemic_bridges: epistemic_bridges.clone(),
        deltanet_controls: deltanet_controls.clone(),
        reflex_clamps: reflex_clamps.clone(),
    };

    manifest.placement_profile = placement_profile;
    manifest.bisimulation_receipt = (total_leaves_verified != 0).then_some(receipt);
    manifest.seal_physical_executable()?;
    if any_active_entry {
        manifest.verify_compiled_circuit_integrity()?;
    } else {
        manifest.verify_schema_integrity_allowing_identity()?;
    }

    Ok(CompiledProgramV2 {
        stage_interference: None,
        allocated: plan.allocated_wires,
        coalesced_groups: plan.coalesced_groups,
        epistemic_bridges,
        deltanet_controls,
        reflex_clamps,
        manifest,
        concolic_lenses,
        resolved_target_dirs,
    })
}

fn compile_circuit_with_leak_ceiling(
    circuit: &Circuit,
    registry: &CaptureRegistry,
    geom: &ModelGeometryTables,
    leak_ceiling: f64,
    build_concolic_lenses: bool,
) -> Result<CompiledCircuit, V2CompilerError> {
    for g in geom.gqa_layers.values() {
        g.validate()?;
    }
    let kv_groups: BTreeMap<usize, usize> = geom
        .gqa_layers
        .iter()
        .map(|(&ly, g)| (ly, g.kv_group_size()))
        .collect();
    let (physical, receipt) = circuit.physical_for_compile(crate::ir::placement::CompilePlacement::captured(
        registry.placement.as_ref(), geom.widened_slot_capacity, Some(&kv_groups)))?;
    if receipt.is_some() && registry.selected_placement.is_some() {
        return Err(V2CompilerError::WireIntegrity("a selected placement cannot override a placement computed from measurements".into()));
    }
    let receipt=receipt.or_else(||registry.selected_placement.clone());
    let circuit = physical.as_ref();
    let plan = allocate_neural_registers_with_kv_groups(
        circuit,
        geom.widened_slot_capacity,
        Some(&kv_groups),
    )?;
    let group_refs: Vec<&AllocatedCoalescedGroup> = plan.coalesced_groups.iter().collect();
    verify_group_triggers_linked(&group_refs, &plan.allocated_wires, registry)?;
    verify_seq_causality_and_provenance(circuit, registry)?;

    let bus_meta = prebuild_bus_codebooks(&plan,None, geom)?;
    let codebooks_only: BTreeMap<EpistemicBusId, PrebuiltBusCodebook> = bus_meta
        .iter()
        .map(|(&id, (_, pre, _, _))| (id, pre.clone()))
        .collect();

    let artifacts = compile_groups_parallel(
        &group_refs,
        &plan.allocated_wires,
        registry,
        geom,
        &codebooks_only,
        build_concolic_lenses,
    )?;
    assemble_compiled_circuit(plan, artifacts.into_iter().enumerate().collect(), bus_meta, |_| (registry, registry), geom, leak_ceiling, receipt, None)
}

/// Evaluate named native physical groups against the full circuit's allocation.
/// Cross-stage and mixed-fitter interference is certified when the assembled result is published.
pub fn realize_allocated_native_groups(
    plan: &RegisterAllocationPlan,
    group_ids: &BTreeSet<usize>,
    registry: &CaptureRegistry,
    geom: &ModelGeometryTables,
) -> Result<CompiledCircuit, V2CompilerError> {
    realize_native_stage_groups(plan,&[(group_ids,registry)],geom)
}

/// Realize each native group on the exact physical predecessor capture of its own stage.
pub fn realize_native_stage_groups(
    plan:&RegisterAllocationPlan, stages:&[(&BTreeSet<usize>,&CaptureRegistry)],geom:&ModelGeometryTables,
)->Result<CompiledCircuit,V2CompilerError>{
    let mut sources=BTreeMap::new();
    for &(ids,registry) in stages {
        for &id in ids {
            if sources.insert(id,registry).is_some(){return Err(V2CompilerError::WireIntegrity("duplicate native stage group".into()));}
        }
    }
    let all_ids:BTreeSet<_>=sources.keys().copied().collect();
    if all_ids.is_empty(){return Err(V2CompilerError::WireIntegrity("empty native group selection".into()));}
    let bus_meta=prebuild_bus_codebooks(plan,Some(&all_ids),geom)?;
    let codebooks=bus_meta.iter().map(|(&id,(_,p,_,_))|(id,p.clone())).collect();
    let mut compiled=BTreeMap::new();
    for &(group_ids,registry) in stages {
    let groups = group_ids.iter().map(|id| {
        let group = plan.coalesced_groups.get(*id)
            .filter(|g| g.group_id == *id)
            .ok_or_else(|| V2CompilerError::WireIntegrity(format!("unknown native group {id}")))?;
        let [member] = group.member_wire_indices.as_slice() else {
            return Err(V2CompilerError::WireIntegrity(format!("native group {id} is not a single physical organ")));
        };
        let leaf = plan.allocated_wires.get(*member)
            .filter(|w| w.coalesce_group_id == *id && w.host_mlp_layer == group.host_mlp_layer)
            .ok_or_else(|| V2CompilerError::WireIntegrity(format!("native group {id} lacks its allocated leaf")))?;
        if !matches!(leaf.wire.organ(), Organ::MarginAssist { .. } | Organ::DampHeadwind { .. } | Organ::PinIntent { .. } | Organ::EpistemicRead{..}|Organ::EpistemicStamp{..}|Organ::DeltaNetControl{..}|Organ::SubmergedPointer{actuation:crate::ir::PointerActuation::FocusHeadGates{..}|crate::ir::PointerActuation::AutoCloakCopyHeads{..},..}) {
            return Err(V2CompilerError::WireIntegrity(format!("group {id} is not a native physical organ")));
        }
        Ok(group)
    }).collect::<Result<Vec<_>, _>>()?;
        verify_group_triggers_linked(&groups,&plan.allocated_wires,registry)?;
        let artifacts=compile_groups_parallel(&groups,&plan.allocated_wires,registry,geom,&codebooks,false)?;
        compiled.extend(group_ids.iter().copied().zip(artifacts));
    }
    assemble_compiled_circuit(plan.clone(),compiled,bus_meta,|id| (sources[&id], sources[&id]),
        geom,DEFAULT_SWIGLU_LEAK_CEILING,None,None)

}

/// Link and compile a compositional [`Circuit`] + [`CaptureRegistry`] into [`CompiledCircuit`].
pub fn compile_circuit(
    circuit: &Circuit,
    registry: &CaptureRegistry,
    geom: &ModelGeometryTables,
) -> Result<CompiledCircuit, V2CompilerError> {
    compile_circuit_with_leak_ceiling(circuit, registry, geom, DEFAULT_SWIGLU_LEAK_CEILING, false)
}

/// Link and compile a [`ScopedCircuit<S>`], threading `scoped.scope.leak_ceiling()` directly into
/// [`WireBisimulationReceipt::leak_ceiling`] and enforcing `manifest.verify_schema_integrity()`.
pub fn compile_scoped_circuit<S: CartridgeScope>(
    scoped: &ScopedCircuit<S>,
    registry: &CaptureRegistry,
    geom: &ModelGeometryTables,
) -> Result<CompiledCircuit, V2CompilerError> {
    compile_circuit_with_leak_ceiling(
        &scoped.circuit,
        registry,
        geom,
        scoped.scope.leak_ceiling(),
        true,
    )
}

/// Alias delegating directly to [`compile_circuit`].
pub fn compile_intent_program(
    circuit: &Circuit,
    registry: &CaptureRegistry,
    geom: &ModelGeometryTables,
) -> Result<CompiledProgramV2, V2CompilerError> {
    compile_circuit(circuit, registry, geom)
}


#[cfg(test)]
mod tests {
    use super::{
        compile_circuit, compile_scoped_circuit, CaptureRegistry, ModelGeometryTables,
        RuleCaptureData,
    };
    use crate::discovery::gqa_bus::GqaPointerLayer;
    use crate::error::V2CompilerError;
    use crate::ir::scope_types::{ScopedCircuit, StaticPermanentScope};
    use crate::ir::{DeltaNetActuation, DeltaNetWindow, Locus, Organ};
    use crate::numerics::sod::ChordalAngleRad;
    use crate::numerics::StateMatrix;
    use crate::solvers::deltanet::scrub::{DeltaNetGateLayer, RetentionSchedule};
    use crate::solvers::V2SolverConfig;
    use portia_core::LayerIndex;

    #[test]
    fn scoped_circuit_threads_leak_ceiling_and_rejects_cancelled_audited_organ() {
        let d = 64usize;
        let hd = 8usize;
        let mut wq = vec![vec![0.0; d]; 2 * 2 * hd];
        let mut wk = vec![vec![0.0; d]; hd];
        let mut wv = vec![vec![0.0; d]; hd];
        for i in 0..hd {
            wv[i][i] = 1.0;
            wq[i][16 + i] = 1.2;
            wk[i][16 + i] = 1.2;
        }
        let gqa = GqaPointerLayer::try_new(
            15,
            d,
            2,
            1,
            hd,
            0,
            vec![1.0; d],
            vec![1.0; hd],
            vec![1.0; hd],
            StateMatrix::from_rows("wq", &wq).unwrap(),
            StateMatrix::from_rows("wk", &wk).unwrap(),
            StateMatrix::from_rows("wv", &wv).unwrap(),
        )
        .unwrap();
        let mut geom = ModelGeometryTables {
            model_id: "Qwen/Qwen3.5-0.8B".into(),
            base_intermediate_size: 256,
            widened_slot_capacity: 16,
            ..Default::default()
        };
        geom.gqa_layers.insert(15, gqa);

        let mk_vec = |idx: usize, val: f64| {
            let mut v = vec![0.0; d];
            v[idx] = val;
            v
        };
        let (loc_a, loc_b) = (Locus::new(), Locus::new());
        let mut reg = CaptureRegistry::new();
        for (loc, c_on) in [(loc_a, 40usize), (loc_b, 41usize)] {
            let mut off_v = mk_vec(42, 4.0);
            off_v[c_on] = 0.5;
            reg.bind_locus_slice(
                loc,
                LayerIndex::new(14),
                RuleCaptureData::standard_positive(
                    StateMatrix::from_rows("on", &[mk_vec(c_on, 5.0)]).unwrap(),
                    StateMatrix::from_rows("res", &[mk_vec(48, 20.0)]).unwrap(),
                    StateMatrix::from_rows("off", &[off_v]).unwrap(),
                    V2SolverConfig::default(),
                ),
            );
        }

        let rot = loc_a.drives(Organ::ResidualRotation {
            layer: LayerIndex::new(14),
            target_dir: mk_vec(50, 1.0),
            angle: ChordalAngleRad::new(0.25),
        });
        let scoped_ok = ScopedCircuit::<StaticPermanentScope>::new_static(rot.clone(), 0.08);
        let compiled_ok = compile_scoped_circuit(&scoped_ok, &reg, &geom).unwrap();
        assert_eq!(
            compiled_ok.manifest.bisimulation_receipt.as_ref().unwrap().leak_ceiling,
            0.08
        );
        let scoped_impossible = ScopedCircuit::<StaticPermanentScope>::new_static(rot, 1e-18);
        assert!(compile_scoped_circuit(&scoped_impossible, &reg, &geom).is_err());

        let dn = DeltaNetGateLayer::try_new(
            15,
            d,
            2,
            vec![1.0; d],
            StateMatrix::from_rows("wa", &[mk_vec(30, 1.0), mk_vec(31, 1.0)]).unwrap(),
            StateMatrix::from_rows("wb", &[mk_vec(32, 1.0), mk_vec(33, 1.0)]).unwrap(),
            RetentionSchedule::Uniform,
            None,
        )
        .unwrap();
        geom.deltanet_layers.insert(15, dn);
        let dn_win = DeltaNetWindow::before_deltanet(LayerIndex::new(15)).unwrap();
        let dn_pos = loc_a.drives(Organ::DeltaNetControl {
            window: dn_win,
            actuation: DeltaNetActuation::WriteShield { shield_heads: vec![0] },
            angle: ChordalAngleRad::new(0.25),
        });
        let dn_neg = loc_a.drives(Organ::DeltaNetControl {
            window: dn_win,
            actuation: DeltaNetActuation::WriteShield { shield_heads: vec![0] },
            angle: ChordalAngleRad::new(-0.25),
        });
        assert!(matches!(
            compile_circuit(&dn_pos.and(dn_neg), &reg, &geom),
            Err(V2CompilerError::DegenerateProjectedTarget { .. })
        ));
    }
}
