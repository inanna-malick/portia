//! Lowering & Kleisli Staged Linker Pass (`lowering`): Links a compositional [`Circuit`] against
//! [`CaptureRegistry`], coalesces $\mathfrak{so}(d)$ Lie equivalence classes, and emits a verified
//! [`WireCartridgeManifestJson`].

pub mod captures;
mod chordal_audit;
mod coalesce;
mod organ_audit;
mod pointer_worker;
mod rule_worker;
mod staged;
pub mod tables;

pub use chordal_audit::min_positive_chordal_push_cosine;
pub use coalesce::build_union_forbidden_subspace;
pub use staged::compile_circuit_staged;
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
use crate::lowering::chordal_audit::verify_seq_causality_and_provenance;
use crate::lowering::coalesce::compile_coalesced_group;
use crate::lowering::rule_worker::{CompiledGroupArtifact, PrebuiltBusCodebook};
use crate::lowering::staged::{prebuild_bus_codebooks, PrebuiltBusMap};
use crate::wire::{
    DEFAULT_SWIGLU_LEAK_CEILING, ModeDecodeAudit, ResidualSource, WireBisimulationReceipt,
    WireCartridgeHeader, WireCartridgeManifestJson, WireSlotEntryJson,
};
use crate::wire_layer::LayerMap;
use portia_core::{GrammarCartridgeSpec, LayerIndex, Mode, MountPolicy, WireBankKey};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::num::NonZeroU64;

pub(crate) fn compile_groups_parallel(
    groups: &[&AllocatedCoalescedGroup],
    all_wires: &[AllocatedWireLeaf],
    registry: &CaptureRegistry,
    geom: &ModelGeometryTables,
    bus_codebooks: &BTreeMap<NonZeroU64, PrebuiltBusCodebook>,
) -> Result<Vec<CompiledGroupArtifact>, V2CompilerError> {
    groups
        .par_iter()
        .map(|g| compile_coalesced_group(g, all_wires, registry, geom, bus_codebooks))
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

pub(crate) fn assemble_compiled_circuit(
    plan: RegisterAllocationPlan,
    artifacts: Vec<CompiledGroupArtifact>,
    bus_meta: PrebuiltBusMap,
    registry: &CaptureRegistry,
    geom: &ModelGeometryTables,
    leak_ceiling: f64,
) -> Result<CompiledCircuit, V2CompilerError> {
    if !leak_ceiling.is_finite() || leak_ceiling <= 0.0 {
        return Err(V2CompilerError::InvalidConfig {
            context: "assemble_compiled_circuit(leak_ceiling)",
            reason: format!("leak_ceiling must be finite and > 0, got {leak_ceiling}"),
        });
    }
    let mut banks: BTreeMap<WireBankKey, LayerMap<Vec<WireSlotEntryJson>>> = BTreeMap::new();
    let mut permanent_static: LayerMap<Vec<WireSlotEntryJson>> = BTreeMap::new();
    let mut mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec> = BTreeMap::new();
    let mut concolic_lenses = BTreeMap::new();
    let mut resolved_target_dirs = BTreeMap::new();
    let mut deltanet_controls = Vec::new();
    let mut reflex_clamps = Vec::new();
    let mut post_bf16_bus_leaks: BTreeMap<NonZeroU64, f64> = BTreeMap::new();

    let mut total_leaves_verified = 0usize;
    let mut total_pos_checked = 0usize;
    let mut total_neg_checked = 0usize;
    let mut min_pos_gate = f64::INFINITY;
    let mut max_neg_gate = f64::NEG_INFINITY;
    let mut max_neg_leak_l2 = 0.0_f64;
    let mut min_pos_cos = f64::INFINITY;
    let mut any_active_entry = false;

    for art in artifacts {
        total_leaves_verified += art.member_labels.len();
        for (mode_key, grammar) in art.mode_grammar_entries {
            if let Some(prev) = mode_grammars.get(&mode_key) {
                if prev != &grammar {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "compile_circuit(mode_grammars)",
                        reason: format!(
                            "conflicting grammar bindings for mode `{}`",
                            mode_key.as_str()
                        ),
                    });
                }
            }
            mode_grammars.insert(mode_key, grammar);
        }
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
        any_active_entry = true;
        min_pos_gate = min_pos_gate.min(art.min_pos_gate);
        max_neg_gate = max_neg_gate.max(art.max_neg_gate);
        max_neg_leak_l2 = max_neg_leak_l2.max(art.max_neg_leak_l2);
        let layer_key = LayerIndex::new(art.host_mlp_layer);
        let cap = registry.resolve(art.trigger, layer_key)?;
        let rule_cos = min_positive_chordal_push_cosine(
            &entry,
            &cap.polarities,
            &cap.on_cursor_pre_mlp,
            &art.target_hat,
            None,
        );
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

        match art.mount_policy {
            MountPolicy::PermanentStatic => {
                permanent_static.entry(layer_key).or_default().push(entry);
            }
            MountPolicy::DynamicBank(bank) => {
                banks
                    .entry(WireBankKey(bank))
                    .or_default()
                    .entry(layer_key)
                    .or_default()
                    .push(entry);
            }
        }
    }

    let mut epistemic_bridges = Vec::with_capacity(bus_meta.len());
    for (bus_id, (bus, pre, axes, reader_count)) in bus_meta {
        let min_matched_qk_gain = pre.codebook.min_matched_qk_gain_for(axes.iter());
        epistemic_bridges.push(EpistemicBridgeAudit {
            bridge_name: bus.to_string(),
            window: bus.window(),
            axes_stamped: axes.into_iter().collect(),
            reader_count,
            min_matched_qk_gain,
            max_cross_axis_crosstalk: pre.codebook.max_cross_axis_crosstalk,
            max_wv_leakage: pre.codebook.max_wv_leakage,
            max_post_bf16_wv_leakage: post_bf16_bus_leaks.get(&bus_id).copied().unwrap_or(0.0),
        });
    }

    let (eff_min_pos, eff_max_neg, eff_min_cos) = if any_active_entry {
        let cos = if min_pos_cos.is_finite() { min_pos_cos } else { 0.0 };
        (min_pos_gate, max_neg_gate, cos)
    } else {
        (1.0, -10.0, 1.0)
    };

    let receipt = WireBisimulationReceipt {
        total_leaves_verified,
        positive_rows_checked: total_pos_checked,
        negative_rows_checked: total_neg_checked,
        min_positive_gate_pre_silu: eff_min_pos,
        max_negative_gate_pre_silu: eff_max_neg,
        max_negative_swiglu_leak_l2: max_neg_leak_l2,
        leak_ceiling,
        min_positive_chordal_cosine: eff_min_cos,
        mode_decode: ModeDecodeAudit::Unchecked,
        residual_source: ResidualSource::SolverPostFitGateAndPushAudit,
        epistemic_bridges: epistemic_bridges.clone(),
        deltanet_controls: deltanet_controls.clone(),
        reflex_clamps: reflex_clamps.clone(),
    };

    let manifest = WireCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: geom.model_id.clone(),
            checkpoint_revision: None,
            capture_sha256: None,
        }),
        model_id: Some(geom.model_id.clone()),
        checkpoint_compatibility: None,
        base_intermediate_size: geom.base_intermediate_size,
        widened_slots: geom.widened_slot_capacity,
        banks,
        permanent_static,
        mode_grammars,
        bisimulation_receipt: Some(receipt),
    };
    if any_active_entry {
        manifest.verify_compiled_circuit_integrity()?;
    } else {
        manifest.verify_schema_integrity_allowing_identity()?;
    }

    Ok(CompiledProgramV2 {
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
) -> Result<CompiledCircuit, V2CompilerError> {
    for g in geom.gqa_layers.values() {
        g.validate()?;
    }
    let kv_groups: BTreeMap<usize, usize> = geom
        .gqa_layers
        .iter()
        .map(|(&ly, g)| (ly, g.kv_group_size()))
        .collect();
    let plan = allocate_neural_registers_with_kv_groups(
        circuit,
        geom.widened_slot_capacity,
        Some(&kv_groups),
    )?;
    let group_refs: Vec<&AllocatedCoalescedGroup> = plan.coalesced_groups.iter().collect();
    verify_group_triggers_linked(&group_refs, &plan.allocated_wires, registry)?;
    verify_seq_causality_and_provenance(circuit, registry)?;

    let bus_meta = prebuild_bus_codebooks(&plan, geom)?;
    let codebooks_only: BTreeMap<NonZeroU64, PrebuiltBusCodebook> = bus_meta
        .iter()
        .map(|(&id, (_, pre, _, _))| (id, pre.clone()))
        .collect();

    let artifacts = compile_groups_parallel(
        &group_refs,
        &plan.allocated_wires,
        registry,
        geom,
        &codebooks_only,
    )?;
    assemble_compiled_circuit(plan, artifacts, bus_meta, registry, geom, leak_ceiling)
}

/// Link and compile a compositional [`Circuit`] + [`CaptureRegistry`] into [`CompiledCircuit`].
pub fn compile_circuit(
    circuit: &Circuit,
    registry: &CaptureRegistry,
    geom: &ModelGeometryTables,
) -> Result<CompiledCircuit, V2CompilerError> {
    compile_circuit_with_leak_ceiling(circuit, registry, geom, DEFAULT_SWIGLU_LEAK_CEILING)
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
