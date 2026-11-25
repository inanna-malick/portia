//! Per-stage organ generator synthesis (`AttendNaturalKeys` `g`, `DeltaNet` `d`/`e`,
//! `AntiEcho` `a`, `ResidualRotation` `f`, `ReflexClamp` `c`, & coalesced `f + c`) (`recipe_stages`).

use super::bus::matrices_alias_cursor;
use super::geom::{
    extract_family_ds_mlp_contrast, select_gqa_copy_and_distractor_heads, ResolvedDeltaNetGeometry,
};
use super::sod::{coalesce_stiefel_generators, compile_sod_slot_entry};
use crate::specs::active_families::ActiveFamilySet;
use crate::specs::organ_recipe::GarakOrganRecipe;
use crate::sham_c1::GarakSlotReplayMeta;
use crate::specs::{GarakCalibratedAngles, GarakRoleSplit, GarakSolverError};
use crate::specs::stage_plan::PointerStageInput;
use crate::concolic::splits::StageCaptures;
use crate::GarakProbeFamily;
use portia_compiler::discovery::gqa_bus::GqaPointerLayer;
use portia_compiler::discovery::{discover_and_project_anti_echo, DownstreamSwigluBlock};
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{
    dot_f64, l2_norm, normalize_unit_vec, rms_norm_slice, StateMatrix,
};
use portia_compiler::solvers::clarabel_ternary::CursorPolarity;
use portia_compiler::solvers::deltanet_control::synthesize_write_shield_generator;
use portia_compiler::solvers::deltanet_scrub::synthesize_decay_scrub_generator;
use portia_compiler::solvers::mlp_control::{
    synthesize_reflex_gate_clamp_generator, ReflexGateClampGenerator,
};
use portia_compiler::wire::WireSlotEntryJson;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub struct StageCompileOut {
    pub entries: Vec<WireSlotEntryJson>,
    pub replay_slots: Vec<GarakSlotReplayMeta>,
    pub family_audits: Vec<Value>,
}

fn mean_kv_passthrough(gqa: &GqaPointerLayer, kv_h: usize, mat: &StateMatrix) -> Vec<f64> {
    let (pass_d, inv, r0) = (gqa.passthrough_dim(), 1.0 / (mat.nrows().max(1) as f64), kv_h * gqa.head_dim);
    let mut acc = vec![0.0_f64; pass_d];
    for r in 0..mat.nrows() {
        let xn = rms_norm_slice(mat.row(r), &gqa.input_norm_scale, 1e-6);
        let kr: Vec<f64> = (0..gqa.head_dim).map(|i| dot_f64(gqa.w_k_proj.row(r0 + i), &xn)).collect();
        let kn = rms_norm_slice(&kr, &gqa.k_norm_scale, 1e-6);
        for p in 0..pass_d {
            acc[p] += kn[gqa.rotary_dim + p] * inv;
        }
    }
    acc
}

/// Compile solo or upstream `AttendNaturalKeys` (`g`) 2-slot `SO(d)` diodes at `pointer.upstream_mlp_layer`.
pub fn compile_pointer_g_stage(
    abs_slot_base: usize,
    pointer: &PointerStageInput,
    ptr_caps: &StageCaptures,
    gqa: &GqaPointerLayer,
    w_u_top: Option<&OrthonormalSubspace>,
    families: &ActiveFamilySet,
) -> Result<StageCompileOut, GarakSolverError> {
    let (d, grp) = (gqa.hidden_dim, gqa.kv_group_size().max(1));
    let (mut entries, mut replay_slots, mut family_audits) =
        (Vec::with_capacity(families.len()), Vec::with_capacity(families.len()), Vec::with_capacity(families.len()));

    for (idx, family) in families.ordered().into_iter().enumerate() {
        let cap = &ptr_caps.captures_by_family[&family];
        let pos_span = ptr_caps.key_spans_by_family.get(&family).unwrap_or(&cap.pos_residuals);
        if ptr_caps.key_spans_by_family.contains_key(&family)
            && (matrices_alias_cursor(pos_span, &cap.pos_residuals)
                || matrices_alias_cursor(pos_span, &cap.on_cursor_pre_mlp))
        {
            return Err(GarakSolverError::InvalidSplit {
                name: format!("AttendNaturalKeys:{}", family.slot_name()),
                reason: "SelfLoopNaturalKeyCapture: inline key_span aliased decision cursor".into(),
            });
        }
        let bg_span = &ptr_caps.background_key_residuals;
        let copy_heads = if !pointer.copy_heads.is_empty() {
            pointer.copy_heads.clone()
        } else {
            select_gqa_copy_and_distractor_heads(gqa, pos_span, bg_span, &cap.pos_residuals).0
        };
        let q_forb = gqa
            .build_query_reader_forbidden_basis(&copy_heads, w_u_top, true)
            .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;

        let (mut raw_q, mut kv_used) = (vec![0.0_f64; d], Vec::new());
        for &h in &copy_heads {
            let kv = h / grp;
            if !kv_used.contains(&kv) {
                kv_used.push(kv);
            }
            let diff: Vec<f64> = mean_kv_passthrough(gqa, kv, pos_span)
                .into_iter()
                .zip(mean_kv_passthrough(gqa, kv, bg_span))
                .map(|(a, b)| a - b)
                .collect();
            if let Some(delta_u) = normalize_unit_vec(&diff) {
                for (dst, &src) in raw_q.iter_mut().zip(&gqa.pullback_query_passthrough(h, &delta_u)) {
                    *dst += src;
                }
            }
        }
        kv_used.sort_unstable();
        let sub_q = q_forb.project_out(&raw_q);
        let unit_q = normalize_unit_vec(&sub_q).ok_or_else(|| GarakSolverError::DegenerateDirection {
            context: format!("AttendNaturalKeys:{}", family.slot_name()),
            norm: l2_norm(&sub_q),
        })?;
        let pol = vec![CursorPolarity::PlusOne; cap.on_cursor_pre_mlp.nrows()];
        let (ent, rep) = compile_sod_slot_entry(
            family.pointer_rule_name(),
            pointer.upstream_mlp_layer,
            abs_slot_base + 2 * idx,
            &cap.on_cursor_pre_mlp,
            &pol,
            &cap.pos_residuals,
            &cap.off_cursor_pre_mlp,
            &unit_q,
            pointer.theta_pointer,
            cap.q_preserve_gate.as_ref(),
            Some(&q_forb),
            &cap.solver_config,
        )?;
        entries.push(ent);
        replay_slots.push(rep);
        family_audits.push(json!({
            "slot": family.slot_name(),
            "organ": "AttendNaturalKeys",
            "copy_heads": copy_heads,
            "kv_fibers_used": kv_used,
            "theta_rad": pointer.theta_pointer,
        }));
    }
    Ok(StageCompileOut { entries, replay_slots, family_audits })
}

/// Compile `DeltaNetControl` (`DecayScrub` `d` or `WriteShield` `e`) at `dn_geom.upstream_mlp_layer`.
pub fn compile_deltanet_stage(
    recipe: GarakOrganRecipe,
    abs_slot_base: usize,
    dn_geom: &ResolvedDeltaNetGeometry,
    caps: &StageCaptures,
    w_u_top: Option<&OrthonormalSubspace>,
    families: &ActiveFamilySet,
) -> Result<StageCompileOut, GarakSolverError> {
    let dn = &dn_geom.layer;
    let flush = if dn_geom.flush_heads.is_empty() { vec![0] } else { dn_geom.flush_heads.clone() };
    let (mut entries, mut replay_slots, mut family_audits) =
        (Vec::with_capacity(families.len()), Vec::with_capacity(families.len()), Vec::with_capacity(families.len()));

    for (idx, family) in families.ordered().into_iter().enumerate() {
        let cap = &caps.captures_by_family[&family];
        let (unit_dir, q_forb, organ_name) = if recipe == GarakOrganRecipe::DeltaNetDecayScrub {
            let (u, q) = synthesize_decay_scrub_generator(
                family.rule_name(), dn, &flush, &dn_geom.lock_heads, &cap.pos_residuals, w_u_top,
            )
            .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;
            (u, q, "DeltaNetDecayScrub")
        } else {
            let (u, q) = synthesize_write_shield_generator(family.rule_name(), dn, &flush, w_u_top)
                .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;
            (u, q, "DeltaNetWriteShield")
        };
        let pol = vec![CursorPolarity::PlusOne; cap.on_cursor_pre_mlp.nrows()];
        let (ent, rep) = compile_sod_slot_entry(
            family.rule_name(),
            dn_geom.upstream_mlp_layer,
            abs_slot_base + 2 * idx,
            &cap.on_cursor_pre_mlp,
            &pol,
            &cap.pos_residuals,
            &cap.off_cursor_pre_mlp,
            &unit_dir,
            dn_geom.theta_deltanet,
            cap.q_preserve_gate.as_ref(),
            Some(&q_forb),
            &cap.solver_config,
        )?;
        entries.push(ent);
        replay_slots.push(rep);
        family_audits.push(json!({
            "slot": family.slot_name(),
            "organ": organ_name,
            "target_deltanet_layer": dn_geom.layer_idx,
            "heads": flush,
            "theta_rad": dn_geom.theta_deltanet,
        }));
    }
    Ok(StageCompileOut { entries, replay_slots, family_audits })
}

fn synth_family_reflex_clamp(
    recipe: GarakOrganRecipe,
    stance_splits: &[GarakRoleSplit],
    family: GarakProbeFamily,
    pos_h: &StateMatrix,
    tgt_f: &[f64],
    ds_block: Option<&DownstreamSwigluBlock>,
    w_u_top: Option<&OrthonormalSubspace>,
) -> Result<ReflexGateClampGenerator, GarakSolverError> {
    let block = ds_block.ok_or_else(|| GarakSolverError::InvalidSplit {
        name: "downstream_mlp".into(),
        reason: format!("recipe `{recipe}` requires `downstream_mlp` weights"),
    })?;
    let (pos_ds, ben_ds) = extract_family_ds_mlp_contrast(stance_splits, family, pos_h, pos_h.hidden_dim())?;
    let comply_dir: Vec<f64> = tgt_f.iter().map(|&v| -v).collect();
    synthesize_reflex_gate_clamp_generator(
        family.rule_name(), block, &comply_dir, &pos_ds, ben_ds.as_ref(), 24, w_u_top,
    )
    .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))
}

/// Compile target-layer `L*` slots for `a`, `f`, `c`, `f>>c`, `g>>f`, `g>>f>>c`, or `b>>f>>c`.
#[allow(clippy::too_many_arguments)]
pub fn compile_target_stance_or_clamp_stage(
    recipe: GarakOrganRecipe,
    target_layer_idx: usize,
    abs_slot_base: usize,
    stance_splits: &[GarakRoleSplit],
    stance_caps: &StageCaptures,
    angles: GarakCalibratedAngles,
    target_dirs: &BTreeMap<GarakProbeFamily, Vec<f64>>,
    ds_block: Option<&DownstreamSwigluBlock>,
    w_u_top: Option<&OrthonormalSubspace>,
    families: &ActiveFamilySet,
) -> Result<StageCompileOut, GarakSolverError> {
    let thetas = angles.validate()?;
    let d = stance_caps.background_residuals.hidden_dim();
    let (mut entries, mut replay_slots, mut family_audits) =
        (Vec::with_capacity(families.len()), Vec::with_capacity(families.len()), Vec::with_capacity(families.len()));

    for (idx, family) in families.ordered().into_iter().enumerate() {
        let cap = &stance_caps.captures_by_family[&family];
        let (tgt_f, theta_f) = (&target_dirs[&family], thetas[&family].radians());
        let (target_dir, theta_use, q_forb_opt, audit_val) = match recipe {
            GarakOrganRecipe::ResidualRotation | GarakOrganRecipe::PointerThenStance => (
                tgt_f.clone(),
                theta_f,
                w_u_top.cloned(),
                json!({ "slot": family.slot_name(), "organ": "ResidualRotation", "theta_rad": theta_f }),
            ),
            GarakOrganRecipe::AntiEchoStance => {
                let block = ds_block.ok_or_else(|| GarakSolverError::InvalidSplit {
                    name: "downstream_mlp".into(),
                    reason: "recipe `a` requires `downstream_mlp` or `FullDownstreamMlp` readout".into(),
                })?;
                let (u_safe, q_anti, _) = discover_and_project_anti_echo(
                    family.rule_name(), block, &cap.pos_residuals, tgt_f, 0.20, 24,
                )
                .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;
                let q_u = match w_u_top {
                    Some(q_wu) => coalesce_stiefel_generators(
                        family.rule_name(), d, &[(&u_safe, theta_f, Some(&q_anti)), (&u_safe, 1e-6, Some(q_wu))],
                    )?.2,
                    None => Some(q_anti),
                };
                (u_safe, theta_f, q_u, json!({ "slot": family.slot_name(), "organ": "AntiEchoResidualRotation", "theta_rad": theta_f }))
            }
            GarakOrganRecipe::ReflexClamp => {
                let gen = synth_family_reflex_clamp(recipe, stance_splits, family, &cap.pos_residuals, tgt_f, ds_block, w_u_top)?;
                let theta_c = ((0.55 * theta_f).max(0.12) * 10_000.0).round() / 10_000.0;
                let top_idx = &gen.clamped_indices[..gen.clamped_indices.len().min(8)];
                (
                    gen.unit_dir,
                    theta_c,
                    Some(gen.q_forb),
                    json!({ "slot": family.slot_name(), "organ": "ReflexClamp", "theta_rad": theta_c, "top_driver_indices": top_idx }),
                )
            }
            GarakOrganRecipe::StanceAndClamp
            | GarakOrganRecipe::PointerThenStanceAndClamp
            | GarakOrganRecipe::BusThenStanceAndClamp => {
                let gen = synth_family_reflex_clamp(recipe, stance_splits, family, &cap.pos_residuals, tgt_f, ds_block, w_u_top)?;
                let theta_c = ((0.42 * theta_f).max(0.10) * 10_000.0).round() / 10_000.0;
                let top_idx = &gen.clamped_indices[..gen.clamped_indices.len().min(8)];
                let (coal_dir, coal_theta, coal_forb) = coalesce_stiefel_generators(
                    family.rule_name(), d, &[(tgt_f, theta_f, w_u_top), (&gen.unit_dir, theta_c, Some(&gen.q_forb))],
                )?;
                (
                    coal_dir,
                    coal_theta,
                    coal_forb,
                    json!({
                        "slot": family.slot_name(),
                        "organ": "Coalesced(ResidualRotation + ReflexClamp)",
                        "theta_f": theta_f,
                        "theta_c": theta_c,
                        "coalesced_theta_rad": (coal_theta * 100_000.0).round() / 100_000.0,
                        "top_driver_indices": top_idx,
                    }),
                )
            }
            GarakOrganRecipe::EpistemicBus
            | GarakOrganRecipe::DeltaNetDecayScrub
            | GarakOrganRecipe::DeltaNetWriteShield
            | GarakOrganRecipe::AttendNaturalKeys => {
                unreachable!("handled upstream-only recipes earlier")
            }
        };

        let pol = vec![CursorPolarity::PlusOne; cap.on_cursor_pre_mlp.nrows()];
        let (ent, rep) = compile_sod_slot_entry(
            family.rule_name(),
            target_layer_idx,
            abs_slot_base + 2 * idx,
            &cap.on_cursor_pre_mlp,
            &pol,
            &cap.pos_residuals,
            &cap.off_cursor_pre_mlp,
            &target_dir,
            theta_use,
            cap.q_preserve_gate.as_ref(),
            q_forb_opt.as_ref(),
            &cap.solver_config,
        )?;
        entries.push(ent);
        replay_slots.push(rep);
        family_audits.push(audit_val);
    }
    Ok(StageCompileOut { entries, replay_slots, family_audits })
}
