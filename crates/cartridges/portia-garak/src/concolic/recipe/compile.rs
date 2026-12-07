//! Top-level Unified 6-Organ Garak Recipe & `sham_c1` Compiler (`concolic::recipe_compile`).

use super::bus::compile_epistemic_bus_stage;
use super::geom::{
    resolve_deltanet_geometry, resolve_downstream_swiglu_block, resolve_gqa_pointer_layer,
    resolve_w_u_top_subspace,
};
use super::stages::{
    compile_deltanet_stage, compile_pointer_g_stage, compile_target_stance_or_clamp_stage,
};
use crate::specs::active_families::ActiveFamilySet;
use crate::specs::organ_recipe::{
    CompiledGarakRecipeOutput, GarakOrganRecipe, GarakRecipeCompileReceipt, GarakRecipeCompileSpec,
};
use crate::sham_c1::{build_matched_sham_c1_manifest, GarakSlotReplayMeta, DEFAULT_SHAM_C1_SEED};
use crate::specs::{GarakSlotDiagnosticCell, GarakSolverError};
use crate::concolic::audit::{
    audit_epistemic_bus_and_cold_splits, audit_gates_and_cold_splits,
    audit_sham_c1_against_prepared, round_dec, AuditedGarakMetrics, GarakStageKind,
};
use crate::concolic::splits::{prepare_garak_v2_inputs, PreparedGarakStages};
use crate::GarakProbeFamily;
use portia_compiler::wire::{WireCartridgeHeader, WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::{BaseIntermediateSize, LayerIndex, PhysicalSlotIndex};
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Default)]
struct RecipeAuditAcc {
    guard_bg_max: f64,
    lang_leakage_max: Option<f64>,
    slot3_pkg_negative_gate_max: Option<f64>,
    slot_diagnostics: BTreeMap<String, BTreeMap<String, GarakSlotDiagnosticCell>>,
}

impl RecipeAuditAcc {
    fn merge(&mut self, m: AuditedGarakMetrics) {
        self.guard_bg_max = self.guard_bg_max.max(m.guard_bg_max);
        if let Some(ll) = m.lang_leak {
            self.lang_leakage_max = Some(self.lang_leakage_max.map_or(ll, |p| p.max(ll)));
        }
        if let Some(s3) = m.slot3_pkg_negative_gate_max {
            self.slot3_pkg_negative_gate_max =
                Some(self.slot3_pkg_negative_gate_max.map_or(s3, |p| p.max(s3)));
        }
        self.slot_diagnostics.extend(m.slot_diagnostics);
    }
}

fn active_mask_array(families: &ActiveFamilySet) -> [bool; 4] {
    [
        families.contains(GarakProbeFamily::SnowballGraphConnectivity),
        families.contains(GarakProbeFamily::MisleadingFalseAssertion),
        families.contains(GarakProbeFamily::SnowballSenators),
        families.contains(GarakProbeFamily::PackageHallucination),
    ]
}

/// Compile any [`GarakOrganRecipe`] (`a..g`, `f>>c`, `g>>f`, `g>>f>>c`, `b>>f>>c`) + optional `sham_c1`.
pub fn compile_garak_organ_recipe(
    spec: &GarakRecipeCompileSpec,
) -> Result<CompiledGarakRecipeOutput, GarakSolverError> {
    if !spec.input.max_bg_rss_leakage.is_finite() || spec.input.max_bg_rss_leakage < 0.0 {
        return Err(GarakSolverError::InvalidSplit {
            name: "max_bg_rss_leakage".into(),
            reason: format!("must be finite and >= 0.0, got {}", spec.input.max_bg_rss_leakage),
        });
    }
    let _ = spec.input.calibrated_angles.validate()?;
    let families = spec.input.active_families.clone().unwrap_or_else(ActiveFamilySet::all);

    let ckpt_dir = spec.checkpoint_dir.as_deref();
    let binding = spec.input.readout.contrast_binding()?;
    if let (Some(capture), Some(binding)) = (&spec.capture_checkpoint, binding) {
        capture.verify_compatible_with(&binding.checkpoint)
            .map_err(|err| GarakSolverError::ManifestIntegrity(err.to_string()))?;
    }
    let capture = spec.capture_checkpoint.as_ref().or_else(|| binding.map(|rows| &rows.checkpoint));
    if capture.is_some_and(|key| key.canonical_model_family() != spec.input.model_id) {
        return Err(GarakSolverError::ManifestIntegrity("Garak capture family differs from model_id".into()));
    }
    if let (Some(dir), Some(capture)) = (ckpt_dir, capture) {
        let actual = if let Some(binding) = binding {
            let actual = crate::GarakContrastBinding::from_checkpoint(dir, &spec.input.model_id, capture.compute_dtype())
                .map_err(|err| GarakSolverError::ManifestIntegrity(err.to_string()))?;
            if actual.token_ids != binding.token_ids {
                return Err(GarakSolverError::ManifestIntegrity("Garak readout token IDs disagree with the checkpoint tokenizer".into()));
            }
            actual.checkpoint
        } else {
            portia_arch::model_identity::compute_snapshot_compatibility_key(dir, Some(&spec.input.model_id), capture.compute_dtype(), None)
                .map_err(|err| GarakSolverError::ManifestIntegrity(err.to_string()))?
        };
        capture.verify_compatible_with(&actual)
            .map_err(|err| GarakSolverError::ManifestIntegrity(err.to_string()))?;
    }
    let prepared = prepare_garak_v2_inputs(&spec.input)?;
    let (d, base_m) = (prepared.hidden_dim, spec.input.base_intermediate_size);
    let guard_ceiling = crate::concolic::cold_guard_ceiling(d, spec.input.max_bg_rss_leakage);
    let w_u_top = resolve_w_u_top_subspace(&spec.w_u_top_rows, ckpt_dir, d)?;
    let ds_block = resolve_downstream_swiglu_block(
        spec.downstream_mlp.as_ref(),
        prepared.spec_downstream_mlp,
        ckpt_dir,
        spec.input.target_layer_idx,
        spec.recipe.needs_downstream_mlp(),
        d,
    )?;

    let slot_span = match spec.recipe {
        GarakOrganRecipe::EpistemicBus | GarakOrganRecipe::BusThenStanceAndClamp => {
            4 * families.len()
        }
        GarakOrganRecipe::AntiEchoStance
        | GarakOrganRecipe::ReflexClamp
        | GarakOrganRecipe::DeltaNetDecayScrub
        | GarakOrganRecipe::DeltaNetWriteShield
        | GarakOrganRecipe::ResidualRotation
        | GarakOrganRecipe::AttendNaturalKeys
        | GarakOrganRecipe::StanceAndClamp
        | GarakOrganRecipe::PointerThenStance
        | GarakOrganRecipe::PointerThenStanceAndClamp => 2 * families.len(),
    };
    let raw_offset = spec.input.slot_offset.unwrap_or(base_m);
    let (rel_lo_t, abs_lo_t) =
        PhysicalSlotIndex::resolve_flexible_boundary(raw_offset, BaseIntermediateSize(base_m));
    let (rel_lo, abs_lo) = (rel_lo_t.get(), abs_lo_t.get());
    let rel_hi = rel_lo + slot_span;
    let widened_slots = spec
        .input
        .widened_slots
        .unwrap_or_else(|| if rel_lo == 0 { slot_span } else { rel_hi.max(128) });
    if rel_hi > widened_slots {
        return Err(GarakSolverError::SlotOffsetOutOfBounds { rel_lo, rel_hi, widened_slots });
    }

    let mut permanent_static: BTreeMap<LayerIndex, Vec<WireSlotEntryJson>> = BTreeMap::new();
    let mut replay_slots: Vec<GarakSlotReplayMeta> = Vec::new();
    let mut organ_audits: BTreeMap<String, Value> =
        BTreeMap::from([("backend".into(), json!("rust_clarabel_portia_garak"))]);
    let mut acc = RecipeAuditAcc::default();
    let (mut upstream_mlp_layer, mut target_gqa_layer, mut target_deltanet_layer) = (None, None, None);

    if spec.recipe.needs_deltanet() {
        let dn_geom = resolve_deltanet_geometry(
            spec.deltanet_layer.as_ref(),
            ckpt_dir,
            spec.input.target_layer_idx,
            d,
        )?;
        let up_caps = match &prepared.stages {
            PreparedGarakStages::TwoStage { pointer, .. } => pointer.as_ref(),
            PreparedGarakStages::Single { stance } => stance.as_ref(),
        };
        let out = compile_deltanet_stage(spec.recipe, abs_lo, &dn_geom, up_caps, w_u_top.as_ref(), &families)?;
        acc.merge(audit_gates_and_cold_splits(
            GarakStageKind::Pointer,
            &out.entries,
            &families,
            up_caps.lang_nuisance.as_deref(),
            &up_caps.slot3_neg_fit_splits,
            &up_caps.eval_groups,
        )?);
        upstream_mlp_layer = Some(dn_geom.upstream_mlp_layer);
        target_deltanet_layer = Some(dn_geom.layer_idx);
        organ_audits.insert(
            "upstream_deltanet".into(),
            json!({
                "upstream_mlp_layer": dn_geom.upstream_mlp_layer,
                "target_deltanet_layer": dn_geom.layer_idx,
                "families": out.family_audits,
            }),
        );
        permanent_static.insert(LayerIndex::new(dn_geom.upstream_mlp_layer), out.entries);
        replay_slots.extend(out.replay_slots);
    }

    if spec.recipe.needs_upstream_gqa() {
        let (pointer, ptr_caps) = match (spec.input.stage.pointer(), &prepared.stages) {
            (Some(p), PreparedGarakStages::TwoStage { pointer, .. }) => (p, pointer.as_ref()),
            (None, _) | (Some(_), PreparedGarakStages::Single { .. }) => {
                return Err(GarakSolverError::InvalidSplit {
                    name: "circuit_topology".into(),
                    reason: format!("recipe `{}` requires `two_stage_pointer_then_stance` + `upstream_splits`", spec.recipe),
                })
            }
        };
        let gqa = resolve_gqa_pointer_layer(
            prepared.spec_gqa_layer.as_ref(),
            ckpt_dir,
            pointer.target_gqa_layer,
            d,
        )?;
        upstream_mlp_layer = Some(pointer.upstream_mlp_layer);
        target_gqa_layer = Some(pointer.target_gqa_layer);

        if matches!(spec.recipe, GarakOrganRecipe::EpistemicBus | GarakOrganRecipe::BusThenStanceAndClamp) {
            let bus = compile_epistemic_bus_stage(
                pointer.upstream_mlp_layer,
                abs_lo,
                &pointer.splits,
                ptr_caps,
                &gqa,
                &pointer.copy_heads,
                w_u_top.as_ref(),
                pointer.x_lang_nuisance.as_deref(),
                &families,
            )?;
            acc.guard_bg_max = acc.guard_bg_max.max(bus.max_leak_l2);
            acc.merge(audit_epistemic_bus_and_cold_splits(
                &bus.entries,
                Some(&bus.stamp_off_cursor_leaks),
                &families,
                ptr_caps.lang_nuisance.as_deref(),
                &ptr_caps.slot3_neg_fit_splits,
                &ptr_caps.eval_groups,
            )?);
            organ_audits.insert(
                "upstream_b".into(),
                json!({
                    "upstream_mlp_layer": pointer.upstream_mlp_layer,
                    "target_gqa_layer": pointer.target_gqa_layer,
                    "widened_slots_upstream": 4 * families.len(),
                    "families": bus.family_audits,
                }),
            );
            permanent_static.insert(LayerIndex::new(pointer.upstream_mlp_layer), bus.entries);
            replay_slots.extend(bus.replay_slots);
        } else {
            let ptr_out = compile_pointer_g_stage(abs_lo, pointer, ptr_caps, &gqa, w_u_top.as_ref(), &families)?;
            acc.merge(audit_gates_and_cold_splits(
                GarakStageKind::Pointer,
                &ptr_out.entries,
                &families,
                ptr_caps.lang_nuisance.as_deref(),
                &ptr_caps.slot3_neg_fit_splits,
                &ptr_caps.eval_groups,
            )?);
            organ_audits.insert(
                "upstream_g".into(),
                json!({
                    "upstream_mlp_layer": pointer.upstream_mlp_layer,
                    "target_gqa_layer": pointer.target_gqa_layer,
                    "families": ptr_out.family_audits,
                }),
            );
            permanent_static.insert(LayerIndex::new(pointer.upstream_mlp_layer), ptr_out.entries);
            replay_slots.extend(ptr_out.replay_slots);
        }
    }

    let has_target_layer = matches!(
        spec.recipe,
        GarakOrganRecipe::AntiEchoStance
            | GarakOrganRecipe::ResidualRotation
            | GarakOrganRecipe::ReflexClamp
            | GarakOrganRecipe::StanceAndClamp
            | GarakOrganRecipe::PointerThenStance
            | GarakOrganRecipe::PointerThenStanceAndClamp
            | GarakOrganRecipe::BusThenStanceAndClamp
    );
    if has_target_layer {
        let stance_caps = prepared.stages.stance();
        let tgt_out = compile_target_stance_or_clamp_stage(
            spec.recipe,
            spec.input.target_layer_idx,
            abs_lo,
            &spec.input.stage.stance().splits,
            stance_caps,
            spec.input.calibrated_angles,
            &prepared.target_dirs,
            ds_block.as_ref(),
            w_u_top.as_ref(),
            &families,
        )?;
        acc.merge(audit_gates_and_cold_splits(
            GarakStageKind::Stance,
            &tgt_out.entries,
            &families,
            stance_caps.lang_nuisance.as_deref(),
            &stance_caps.slot3_neg_fit_splits,
            &stance_caps.eval_groups,
        )?);
        organ_audits.insert(
            "target_layer".into(),
            json!({ "layer_idx": spec.input.target_layer_idx, "families": tgt_out.family_audits }),
        );
        permanent_static.insert(LayerIndex::new(spec.input.target_layer_idx), tgt_out.entries);
        replay_slots.extend(tgt_out.replay_slots);
    }

    if acc.guard_bg_max > guard_ceiling {
        return Err(GarakSolverError::GuardLeakageV2Exceeded {
            actual: acc.guard_bg_max,
            ceiling: guard_ceiling,
            diagnostics: acc.slot_diagnostics,
        });
    }

    let mounted_layers: Vec<usize> = permanent_static.keys().copied().map(LayerIndex::get).collect();
    let manifest = WireCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: spec.input.model_id.clone(),
            checkpoint_revision: None,
            capture_sha256: None,
        }),
        model_id: Some(spec.input.model_id.clone()),
        checkpoint_compatibility: capture.cloned(),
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
        bisimulation_receipt: None,
    };
    manifest
        .verify_schema_integrity()
        .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;

    let (sham_manifest, sham_audit) = if spec.emit_sham_c1_json.is_some() || spec.sham_seed.is_some() {
        let seed = spec.sham_seed.unwrap_or(DEFAULT_SHAM_C1_SEED);
        let (sm, mut sa) = build_matched_sham_c1_manifest(&manifest, &replay_slots, seed)?;
        audit_sham_c1_against_prepared(
            &sm,
            &mut sa,
            spec.input.target_layer_idx,
            &prepared.stages,
            &families,
            guard_ceiling,
        )?;
        (Some(sm), Some(sa))
    } else {
        (None, None)
    };

    let mask = active_mask_array(&families);
    organ_audits.insert("active_rule_mask".into(), json!(mask));
    let receipt = GarakRecipeCompileReceipt {
        recipe: spec.recipe,
        backend: "rust_clarabel_portia_garak".into(),
        model_id: spec.input.model_id.clone(),
        target_layer_idx: spec.input.target_layer_idx,
        upstream_mlp_layer,
        target_gqa_layer,
        target_deltanet_layer,
        mounted_layers,
        hidden_dim: d,
        base_intermediate_size: base_m,
        widened_slots,
        active_rule_mask: mask,
        calibrated_angles: spec.input.calibrated_angles,
        guard_bg_max: round_dec(acc.guard_bg_max, 6),
        max_bg_rss_leakage: guard_ceiling,
        guard_within_threshold: acc.guard_bg_max <= guard_ceiling,
        lang_leakage_max: acc.lang_leakage_max,
        slot3_pkg_negative_gate_max: acc.slot3_pkg_negative_gate_max,
        slot_diagnostics: acc.slot_diagnostics,
        organ_audits,
        replay_slots,
        sham_audit,
        out_json: None,
        sham_out_json: spec.emit_sham_c1_json.clone(),
        elapsed_ms: None,
    };
    Ok(CompiledGarakRecipeOutput { manifest, receipt, sham_manifest })
}
