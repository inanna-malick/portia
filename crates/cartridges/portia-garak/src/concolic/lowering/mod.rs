//! Declarative `IntentExpr` lowering (`SignedTernaryFork` `Parallel &` and 2-Stage
//! `SubmergedPointerRoute >> SignedTernaryFork` `IntentExpr::Seq`) and per-stage fail-closed
//! Cold Seam Audit.

mod intent_build;

use crate::specs::active_families::ActiveFamilySet;
use crate::specs::{GarakCompileInputSpec, GarakCompileReceipt, GarakSolverError};
use crate::concolic::audit::verified::{
    audit_stage_gates_and_cold_splits, collect_all_stage_diagnostics, GarakReceiptContext,
    GarakStageKind, VerifiedStagePlan,
};
use crate::concolic::audit::{relocate_layer_entries, round_dec};
use crate::concolic::splits::{prepare_garak_v2_inputs, PreparedGarakStages};
use crate::concolic::{CompiledGarakV2Output, GarakV2GeometryExtras};
use intent_build::{bind_pointer_key_spans, bind_stage_captures};
use portia_compiler::ir::scope_types::{ScopedCircuit, StaticPermanentScope};
use portia_compiler::ir::HeadPartition;
use portia_compiler::lowering::{
    compile_scoped_circuit, CaptureRegistry, CaptureStageProvenance, ModelGeometryTables,
};
use portia_compiler::wire::{
    WireBisimulationReceipt, WireCartridgeHeader, WireCartridgeManifestJson,
};
use portia_compiler::V2CompilerError;
use portia_core::{BaseIntermediateSize, LayerIndex, PhysicalSlotIndex};
use std::collections::{BTreeMap, BTreeSet};

pub use intent_build::{
    build_garak_pointer_stance_intent_expr, build_garak_stance_circuit_with_loci,
    build_garak_v2_intent_expr, GarakFamilyLoci, GARAK_POINTER_RULE_NAMES,
    GARAK_V2_OBLIGATION_FAMILIES,
};

pub fn lower_and_compile_garak_v2(
    spec: &GarakCompileInputSpec,
    extras: GarakV2GeometryExtras,
) -> Result<CompiledGarakV2Output, GarakSolverError> {
    if !spec.max_bg_rss_leakage.is_finite() || spec.max_bg_rss_leakage < 0.0 {
        return Err(GarakSolverError::InvalidSplit {
            name: "max_bg_rss_leakage".into(),
            reason: format!("must be finite and >= 0.0, got {}", spec.max_bg_rss_leakage),
        });
    }
    let _ = spec.calibrated_angles.validate()?;
    if let Some(pointer) = spec.stage.pointer() {
        portia_compiler::numerics::sod::ChordalAngleRad::try_new(pointer.theta_pointer).map_err(
            |e| GarakSolverError::InvalidSplit {
                name: "circuit_topology.theta_pointer".into(),
                reason: e.to_string(),
            },
        )?;
    }
    let families = match &spec.active_families {
        Some(active) => active.clone(),
        None => ActiveFamilySet::all(),
    };

    let prepared = prepare_garak_v2_inputs(spec)?;
    let (d, base_m) = (prepared.hidden_dim, spec.base_intermediate_size);
    let slot_span = 2 * families.len();
    let raw_offset = spec.slot_offset.unwrap_or(base_m);
    let (rel_lo_typed, abs_lo_typed) =
        PhysicalSlotIndex::resolve_flexible_boundary(raw_offset, BaseIntermediateSize(base_m));
    let (rel_lo, abs_lo) = (rel_lo_typed.get(), abs_lo_typed.get());
    let (rel_hi, abs_hi) = (rel_lo + slot_span, abs_lo + slot_span);
    let widened_slots = spec
        .widened_slots
        .unwrap_or_else(|| if rel_lo == 0 { slot_span } else { rel_hi.max(128) });
    if rel_hi > widened_slots {
        return Err(GarakSolverError::SlotOffsetOutOfBounds { rel_lo, rel_hi, widened_slots });
    }

    let mut gqa_layers = BTreeMap::new();
    let mut pointer_meta = None;
    let loci = GarakFamilyLoci::mint();
    let mut registry = CaptureRegistry::new();
    let stance_layer = LayerIndex::new(spec.target_layer_idx);
    let expr = match (spec.stage.pointer(), &prepared.stages) {
        (Some(pointer), PreparedGarakStages::TwoStage { pointer: ptr_caps, stance }) => {
            if pointer.upstream_mlp_layer >= pointer.target_gqa_layer
                || pointer.target_gqa_layer > spec.target_layer_idx
            {
                return Err(GarakSolverError::InvalidSplit {
                    name: "circuit_topology".into(),
                    reason: format!(
                        "requires upstream_mlp_layer ({}) < target_gqa_layer ({}) <= target_layer_idx ({})",
                        pointer.upstream_mlp_layer, pointer.target_gqa_layer, spec.target_layer_idx
                    ),
                });
            }
            let gqa = extras
                .gqa_layer
                .or(prepared.spec_gqa_layer)
                .ok_or_else(|| GarakSolverError::InvalidSplit {
                    name: "gqa_layer".into(),
                    reason: "TwoStagePointerThenStance requires GQA layer geometry".into(),
                })?;
            let heads = HeadPartition::effective(
                pointer.copy_heads.clone(),
                pointer.distractor_heads.clone(),
                gqa.num_q_heads,
            )
            .map_err(|e| GarakSolverError::InvalidSplit {
                name: "circuit_topology.heads".into(),
                reason: e.to_string(),
            })?;
            let gqa_ref = gqa.clone();
            gqa_layers.insert(pointer.target_gqa_layer, gqa);
            let up_layer = LayerIndex::new(pointer.upstream_mlp_layer);
            bind_stage_captures(&mut registry, &loci, &families, up_layer, CaptureStageProvenance::TrunkOnArrival, ptr_caps);
            bind_stage_captures(
                &mut registry, &loci, &families, stance_layer,
                CaptureStageProvenance::AfterUpstreamStages { mounted_layers: BTreeSet::from([up_layer]) },
                stance,
            );
            let key_loci = bind_pointer_key_spans(&mut registry, LayerIndex::new(pointer.target_gqa_layer), &families, ptr_caps)
                .map_err(|e| GarakSolverError::ManifestIntegrity(format!("portia-compiler: {e}")))?;
            pointer_meta = Some((pointer.upstream_mlp_layer, pointer.target_gqa_layer));
            build_garak_pointer_stance_intent_expr(
                &loci, &key_loci, pointer, &gqa_ref, &heads, ptr_caps,
                spec.target_layer_idx, spec.calibrated_angles, &prepared.target_dirs, &families,
            )
            .map_err(|reason| GarakSolverError::InvalidSplit { name: "circuit_topology".into(), reason })?
        }
        (None, PreparedGarakStages::Single { stance }) => {
            bind_stage_captures(&mut registry, &loci, &families, stance_layer, CaptureStageProvenance::TrunkOnArrival, stance);
            build_garak_stance_circuit_with_loci(&loci, spec.target_layer_idx, spec.calibrated_angles, &prepared.target_dirs, &families)?
        }
        (None, PreparedGarakStages::TwoStage { .. })
        | (Some(_), PreparedGarakStages::Single { .. }) => {
            return Err(GarakSolverError::ManifestIntegrity(
                "stage plan and prepared captures disagree on the circuit topology".into(),
            ))
        }
    };

    let guard_ceiling = super::cold_guard_ceiling(d, spec.max_bg_rss_leakage);
    let scoped = ScopedCircuit::<StaticPermanentScope>::new_static(expr, guard_ceiling);
    let mut downstream_mlps = BTreeMap::new();
    if let Some(ds) = extras.downstream_mlp.or(prepared.spec_downstream_mlp) {
        downstream_mlps.insert(ds.layer_idx, ds);
    }
    let geom = ModelGeometryTables {
        model_id: spec.model_id.clone(),
        base_intermediate_size: base_m,
        widened_slot_capacity: widened_slots,
        w_u_top_basis: extras.w_u_top_basis,
        downstream_mlps,
        gqa_layers,
        deltanet_layers: BTreeMap::new(),
    };

    let layer_key = LayerIndex::new(spec.target_layer_idx);
    let program = match compile_scoped_circuit(&scoped, &registry, &geom) {
        Ok(p) => p,
        Err(V2CompilerError::LeakCeilingExceeded {
            actual,
            ceiling,
            manifest,
        }) => {
            let (diag_max, diagnostics) = collect_all_stage_diagnostics(
                &manifest,
                &prepared.stages,
                pointer_meta,
                layer_key,
                rel_lo,
                &families,
            )?;
            return Err(GarakSolverError::GuardLeakageV2Exceeded {
                actual: actual.max(diag_max),
                ceiling,
                diagnostics,
            });
        }
        Err(e) => {
            return Err(GarakSolverError::ManifestIntegrity(format!(
                "portia-compiler: {e}"
            )))
        }
    };

    let rcpt = program.manifest.bisimulation_receipt.as_ref().ok_or_else(|| {
        GarakSolverError::ManifestIntegrity("missing bisimulation_receipt from compile_circuit".into())
    })?;
    if rcpt.positive_rows_checked == 0
        || rcpt.negative_rows_checked == 0
        || !rcpt.min_positive_gate_pre_silu.is_finite()
        || rcpt.min_positive_gate_pre_silu <= 0.0
        || !rcpt.max_negative_swiglu_leak_l2.is_finite()
        || !rcpt.compute_acceptance().forbidden_leak_ok
        || !rcpt.compute_acceptance().organs_passed()
    {
        return Err(GarakSolverError::ManifestIntegrity(format!(
            "physical bisimulation receipt failed invariant checks: pos_rows={}, neg_rows={}, min_pos_gate={:.4}, max_neg_leak={:.4}, organs_ok={}",
            rcpt.positive_rows_checked,
            rcpt.negative_rows_checked,
            rcpt.min_positive_gate_pre_silu,
            rcpt.max_negative_swiglu_leak_l2,
            rcpt.compute_acceptance().organs_passed(),
        )));
    }
    let (all_diag_max, all_diagnostics) = collect_all_stage_diagnostics(
        &program.manifest,
        &prepared.stages,
        pointer_meta,
        layer_key,
        rel_lo,
        &families,
    )?;
    if rcpt.max_negative_swiglu_leak_l2.max(all_diag_max) > guard_ceiling {
        return Err(GarakSolverError::GuardLeakageV2Exceeded {
            actual: rcpt.max_negative_swiglu_leak_l2.max(all_diag_max),
            ceiling: guard_ceiling,
            diagnostics: all_diagnostics,
        });
    }

    let stance_caps = prepared.stages.stance();
    let live = families.len();
    let wire_entries = program.manifest.permanent_static.get(&layer_key).ok_or_else(|| {
        GarakSolverError::ManifestIntegrity(format!("missing permanent_static layer {layer_key}"))
    })?;
    if wire_entries.len() != live {
        return Err(GarakSolverError::ManifestIntegrity(format!(
            "expected {live} stance entries for {families}, got {}",
            wire_entries.len()
        )));
    }

    let stance_entry = relocate_layer_entries(wire_entries, rel_lo);
    let verified_stance = audit_stage_gates_and_cold_splits(
        GarakStageKind::Stance,
        &stance_entry,
        &families,
        stance_caps.lang_nuisance.as_deref(),
        &stance_caps.slot3_neg_fit_splits,
        &stance_caps.eval_groups,
        guard_ceiling,
    )?;

    let mut permanent_static = BTreeMap::new();
    let verified_plan = match (&prepared.stages, pointer_meta) {
        (PreparedGarakStages::TwoStage { pointer: ptr_caps, .. }, Some((up_l, _))) => {
            let up_key = LayerIndex::new(up_l);
            let up_entries =
                program.manifest.permanent_static.get(&up_key).ok_or_else(|| {
                    GarakSolverError::ManifestIntegrity(format!("missing upstream layer {up_key}"))
                })?;
            if up_entries.len() != live {
                return Err(GarakSolverError::ManifestIntegrity(format!(
                    "expected {live} pointer entries for {families}, got {}",
                    up_entries.len()
                )));
            }
            let pointer_entry = relocate_layer_entries(up_entries, rel_lo);
            let verified_pointer = audit_stage_gates_and_cold_splits(
                GarakStageKind::Pointer,
                &pointer_entry,
                &families,
                ptr_caps.lang_nuisance.as_deref(),
                &ptr_caps.slot3_neg_fit_splits,
                &ptr_caps.eval_groups,
                guard_ceiling,
            )?;
            permanent_static.insert(up_key, pointer_entry);
            VerifiedStagePlan::try_two_stage(verified_pointer, verified_stance)?
        }
        (PreparedGarakStages::Single { .. }, None) => VerifiedStagePlan::Single(verified_stance),
        (PreparedGarakStages::Single { .. }, Some(_))
        | (PreparedGarakStages::TwoStage { .. }, None) => {
            return Err(GarakSolverError::ManifestIntegrity(
                "stage plan and pointer metadata disagree".into(),
            ))
        }
    };

    permanent_static.insert(layer_key, stance_entry);
    let bisim: Option<WireBisimulationReceipt> = program.manifest.bisimulation_receipt.clone();
    let manifest = WireCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: spec.model_id.clone(),
            checkpoint_revision: None,
            capture_sha256: None,
        }),
        model_id: Some(spec.model_id.clone()),
        checkpoint_compatibility: spec.readout.contrast_binding()?.map(|binding| binding.checkpoint.clone()),
        provenance_record: None,
        pin_intents: Vec::new(),
        native_slot_replacements: Vec::new(),
        compilation: None,
        placement_study: None,
        placement_profile: None,
        base_intermediate_size: base_m,
        widened_slots,
        banks: BTreeMap::new(),
        permanent_static,
        recurrent_span_gates: BTreeMap::new(),
        vocab_patches: Vec::new(),
        softcapped_swiglu: None,
        bank_release: None,
        mode_grammars: BTreeMap::new(),
        inkling_brakes: None,
        bisimulation_receipt: bisim,
    };
    manifest
        .verify_schema_integrity()
        .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;

    let receipt = GarakCompileReceipt::from_verified_plan(
        GarakReceiptContext {
            model_id: spec.model_id.clone(),
            target_layer: spec.target_layer_idx,
            upstream_pointer_layer: pointer_meta.map(|(u, _)| u),
            target_gqa_layer: pointer_meta.map(|(_, g)| g),
            hidden_dim: d,
            base_intermediate_size: base_m,
            widened_slots,
            slot_lo: abs_lo,
            slot_hi: abs_hi,
            scale_factor_sx: round_dec(prepared.scale_factor_sx, 4),
            calibrated_angles: spec.calibrated_angles,
            max_bg_rss_leakage: guard_ceiling,
        },
        verified_plan,
    )?;

    Ok(CompiledGarakV2Output {
        manifest,
        receipt,
        concolic_lenses: program.concolic_lenses.clone(),
        program,
    })
}
