//! Realize measured contrastive stances at the addresses of a complete mixed program.
use super::super::{
    resolve_stance_obligations,
    slot_fit::{build_bisimulation_receipt, compile_obligation_records, summarize_dev_neg_audits},
    spec::{
        fold_obligation_inline_fit_vectors_into_sidecar_receipt, hydrate_top_level_geometry,
        BoundCapture,
    },
    CategoryCompileOptions, CategorySlotObligationSpec, NativeRealization,
};
use crate::{
    cartridge_compile::gpu_fit::PreparedFit,
    ir::{
        lowered_plan::{
            CircuitPlacementKind, LoweredCircuitPlan, StaticPlacementMode,
            CIRCUIT_PLAN_V2_SCHEMA_VERSION,
        },
        regalloc::{AllocatedCoalescedGroup, RegisterAllocationPlan},
        Organ, TriggerHandle,
    },
    numerics::StateMatrix,
    wire::{CompiledSlotBf16, WireCartridgeHeader, WireCartridgeManifestJson, WireSlotEntryJson},
};
use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use portia_core::{LayerIndex, MountPolicy};
use std::{collections::BTreeSet, path::Path};

fn selected_obligations<D>(
    plan: &LoweredCircuitPlan<D>,
    options: &CategoryCompileOptions,
    allocation: &RegisterAllocationPlan,
    groups: &BTreeSet<usize>,
) -> Result<Vec<(usize, CategorySlotObligationSpec)>> {
    ensure!(!groups.is_empty(), "empty stance selection");
    let schedule = plan
        .circuit
        .as_ref()
        .context("stance requires a resolved circuit")?
        .capture_plan()?;
    ensure!(
        plan.capture_stages.is_empty() || schedule.stages == plan.capture_stages,
        "declared stance schedule differs from resolved circuit"
    );
    let mut selected = Vec::with_capacity(groups.len());
    for &id in groups {
        let group = allocation
            .coalesced_groups
            .get(id)
            .context("unknown stance group")?;
        let [index] = group.member_wire_indices.as_slice() else {
            bail!("stance requires a singleton group")
        };
        let wire = allocation
            .allocated_wires
            .get(*index)
            .context("unknown stance leaf")?;
        let candidate = schedule
            .candidates
            .get(*index)
            .context("unknown stance capture candidate")?;
        let Organ::ResidualRotation {
            layer,
            target_dir,
            angle,
        } = wire.wire.organ()
        else {
            bail!("stance requires a residual rotation")
        };
        ensure!(
            group.group_id == id
                && wire.coalesce_group_id == id
                && group.inhibited_by.is_empty()
                && matches!(group.trigger, TriggerHandle::Locus(_))
                && candidate.trigger == group.trigger
                && wire.wire.leaf_name().is_some()
                && candidate.rule == wire.label
                && candidate.sites.len() == 1
                && candidate.sites[0].layer == *layer
                && group.host_mlp_layer == layer.get()
                && matches!(group.mount_policy, MountPolicy::PermanentStatic | MountPolicy::DynamicBank(portia_core::CartridgeBank::ThinkingStance)),
            "stance needs a named, unipolar and uninhibited rotation on its registered layer and phase"
        );
        let stage = schedule
            .stages
            .iter()
            .find(|s| s.receiver_groups.contains(&id))
            .context("missing stance capture stage")?;
        // The contrastive collector runs on the stock checkpoint. Its two arms do not
        // record an installed predecessor hash, so neither arm can certify a downstream fit.
        ensure!(
            group.predecessor_groups.is_empty() && stage.predecessor_groups.is_empty(),
            "contrastive stance capture cannot attest predecessor-mounted arms"
        );
        let mut matches = options
            .slot_obligations
            .iter()
            .filter(|o| o.obligation_id == candidate.rule);
        let mut ob = matches
            .next()
            .cloned()
            .context("missing exact named stance obligation")?;
        ensure!(matches.next().is_none() && ob.contrastive_stance.is_some() && ob.physical_capture.is_none()
            && ob.layer_idx == layer.get() && ob.mount.as_ref().map_or(MountPolicy::PermanentStatic, |m| m.policy()) == group.mount_policy
            && ob.explicit_native_slot_index.is_none(),
            "stance obligation {} is duplicated or disagrees with its allocated organ, layer or mount", ob.obligation_id);
        // A routed SHW direction is computed from both pinned source domains at
        // realization. An explicit author-supplied direction must still agree.
        let fitted_direction = group.mount_policy == MountPolicy::DynamicBank(portia_core::CartridgeBank::ThinkingStance)
            && matches!(ob.contrastive_stance, Some(super::StanceCaptureInput::CalibrationFiles(_)));
        ensure!(
            target_dir.is_empty() && fitted_direction
                || target_dir.iter().all(|v| v.is_finite()) && target_dir.iter().any(|&v| v != 0.),

            "stance {} requires a finite declared direction or a registered thought-entry fit",
            ob.obligation_id
        );
        ob.declared_target_dir.clone_from(target_dir);
        ob.write_scale = angle.radians();
        selected.push((id, ob));
    }
    Ok(selected)
}

fn allocated_stance_pair_entry(
    mut radial: CompiledSlotBf16,
    mut tangential: CompiledSlotBf16,
    group: &AllocatedCoalescedGroup,
    base: usize,
) -> Result<WireSlotEntryJson> {
    ensure!(
        group.rel_slot_hi.checked_sub(group.rel_slot_lo) == Some(2)
            && base.checked_add(group.rel_slot_hi).is_some()
            && radial.hidden_dim() == tangential.hidden_dim(),
        "invalid allocated stance pair"
    );
    radial.slot_offset = group.rel_slot_lo;
    tangential.slot_offset = group.rel_slot_lo + 1;
    Ok(WireSlotEntryJson::from_contiguous_slots(
        &[radial, tangential],
        base,
    )?)
}

fn load_checkpoint_wu_top(
    installed: Option<&Path>,
    d_expected: usize,
) -> Result<Option<crate::numerics::OrthonormalSubspace>> {
    use crate::numerics::checkpoint::{io, qwen_config::QwenCheckpointConfig, wu_svd};
    let Some(dir) = installed else {
        return Ok(None);
    };
    let Ok(cfg) = QwenCheckpointConfig::from_checkpoint_dir(dir) else {
        return Ok(None);
    };
    if cfg.num_hidden_layers <= 1 || cfg.d_model != d_expected {
        return Ok(None);
    }
    let Ok(layout) = io::resolve_checkpoint_layout(dir, &cfg) else {
        return Ok(None);
    };
    let wu_rank = 96.min((cfg.d_model / 8).max(1));
    Ok(Some(
        wu_svd::load_w_u_top_singular_subspace_with_layout(
            dir,
            wu_rank,
            &layout,
            cfg.rmsnorm_convention,
        )?
        .with_all_priority(),
    ))
}

fn build_stance_sod_pair(
    record: &super::super::slot_fit::CompiledObligationRecord,
    q_forb: Option<&crate::numerics::OrthonormalSubspace>,
) -> Result<(CompiledSlotBf16, CompiledSlotBf16)> {
    use crate::numerics::sod::{
        quantize_and_polish_bf16_nullspace, ChordalAngleRad, StiefelChordalFrame,
    };
    use crate::solvers::conic::carrier::eval_bf16_silu;
    let res_mat = if !record.obligation.stance_raw_residuals.is_empty() {
        StateMatrix::from_rows("stance_raw_residuals", &record.obligation.stance_raw_residuals)?
    } else {
        record.on_cal_mat.clone()
    };
    let angle = ChordalAngleRad::try_new(record.write_scale)?;
    let q_all = q_forb.filter(|q| q.rank() > 0).map(|q| q.clone().with_all_priority());
    let frame = StiefelChordalFrame::construct(
        &record.obligation.obligation_id,
        &res_mat,
        &record.conditioned_dir,
        angle,
        q_all.as_ref(),
    )?;
    let d = record.slot.hidden_dim();
    let mut sum_act = 0.0_f64;
    for r in 0..record.on_cal_mat.nrows() {
        let row = record.on_cal_mat.row(r);
        let mut g = 0.0_f64;
        let mut u = 0.0_f64;
        for j in 0..d {
            let x = bf16::from_f64(row[j]).to_f64();
            g += record.slot.w_gate[j].to_f64() * x;
            u += record.slot.w_up[j].to_f64() * x;
        }
        let silu = eval_bf16_silu(bf16::from_f64(g)).to_f64();
        let prod = bf16::from_f64(silu * bf16::from_f64(u).to_f64()).to_f64();
        sum_act += prod;
    }
    let mean_act = sum_act / (record.on_cal_mat.nrows().max(1) as f64);
    ensure!(
        mean_act.is_finite() && mean_act > 1e-6,
        "stance carrier `{}` produced non-positive mean activation {mean_act}",
        record.obligation.obligation_id
    );
    let w_down_rad = frame.scaled_radial_down(mean_act);
    let w_down_tan = frame.scaled_tangential_down(mean_act);
    let rad_bf16 = quantize_and_polish_bf16_nullspace(&w_down_rad, q_all.as_ref(), 6);
    let tan_bf16 = quantize_and_polish_bf16_nullspace(&w_down_tan, q_all.as_ref(), 6);
    let radial = CompiledSlotBf16 {
        slot_offset: 0,
        w_gate: record.slot.w_gate.clone(),
        w_up: record.slot.w_up.clone(),
        w_down: rad_bf16,
    };
    let tangential = CompiledSlotBf16 {
        slot_offset: 1,
        w_gate: record.slot.w_gate.clone(),
        w_up: record.slot.w_up.clone(),
        w_down: tan_bf16,
    };
    Ok((radial, tangential))
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn realize_allocated_stances<D: crate::ir::lowered_plan::PlanDomain>(
    input: &Path,
    plan: &LoweredCircuitPlan<D>,
    options: &CategoryCompileOptions,
    capture: &mut BoundCapture<'_>,
    prepared: &PreparedFit,
    groups: &BTreeSet<usize>,
    staged_axes: &std::collections::BTreeMap<String,Vec<f64>>,
    stance_gate_rows: &std::collections::BTreeMap<String, super::super::slot_fit::ScopedGateRows>,
    installed: Option<&Path>,
) -> Result<NativeRealization> {
    let widened_slots = match plan.placement {
        CircuitPlacementKind::StaticHfSafetensors {static_mode: StaticPlacementMode::WidenedMlp {widened_slots}} => widened_slots,
        CircuitPlacementKind::DynamicRuntimeSpan => {
            let routing = plan.bank_routing.as_ref().context("entry stance requires declared bank routing")?;
            ensure!(routing.steered_banks.contains(&portia_core::CartridgeBank::ThinkingStance),
                "entry stance is outside the authored bank policy");
            prepared.widened_slots
        }
        _ => bail!("contrastive stance requires allocated widened MLP slots"),
    };
    ensure!(widened_slots == prepared.widened_slots && options.widened_slots.is_none_or(|w| w == widened_slots)
        && options.emit_sham_c1_out.is_none() && options.emit_label_permuted_out.is_none() && options.emit_slot_ablations_dir.is_none()
        && options.vocab_patches.is_empty(), "mixed stance requires its allocated width and cannot realize standalone controls or vocabulary edits");
    let stratum = plan.domain_spec.required_stratum();
    let dom_exact_zero = plan.domain_spec.requires_exact_bf16_zero();
    let (ids, mut obligations): (Vec<_>, Vec<_>) =
        selected_obligations(plan, options, &prepared.allocation, groups)?
            .into_iter()
            .unzip();
    ensure!(
        obligations
            .iter()
            .all(|ob| stratum.is_none() || ob.stratum.as_deref() == stratum),
        "allocated stance outside requested category stratum"
    );
    let guards = resolve_stance_obligations(input, options, Some(capture), &mut obligations)?;
    for ob in &obligations {
        if let Some(axis) = staged_axes.get(&ob.obligation_id) {
            ensure!(axis == &ob.target_readout_vector, "stage direction differs from registered stance calibration");
        }
    }
    fold_obligation_inline_fit_vectors_into_sidecar_receipt(
        Some(&mut capture.receipt),
        &obligations,
        options.use_strict_pre_divergence_cursors,
        &options.sibling_pairs,
    )?;
    let family = prepared
        .request
        .checkpoint
        .compatibility
        .canonical_model_family();
    let mut geometry = hydrate_top_level_geometry(
        options,
        plan,
        Some(family),
        false,
        &obligations,
        Some(&capture.matrices),
    )?;
    if let Some(q_wu) = load_checkpoint_wu_top(installed, geometry.hidden_dim)? {
        let mut union_rows = Vec::new();
        for c in 0..q_wu.rank() {
            union_rows.push(q_wu.basis_col(c).to_vec());
        }
        if let Some(ref existing) = geometry.q_protected {
            for c in 0..existing.rank() {
                union_rows.push(existing.basis_col(c).to_vec());
            }
        }
        let um = StateMatrix::from_rows("stance_q_union_wu_top", &union_rows)?;
        let max_rank = union_rows.len().min(geometry.hidden_dim.saturating_sub(2).max(1));
        geometry.q_protected = Some(
            crate::numerics::OrthonormalSubspace::from_row_space_svd(
                "stance_q_union_wu_top",
                &um,
                1e-7,
                max_rank,
            )?
            .with_all_priority(),
        );
    } else if let Some(existing) = geometry.q_protected.take() {
        geometry.q_protected = Some(existing.with_all_priority());
    }
    let (compiled, exact_zero) = compile_obligation_records(
        options,
        &geometry,
        Some(&capture.matrices),
        &obligations,
        stance_gate_rows,
        dom_exact_zero,
    )?;
    let audits: Vec<_> = compiled.iter().map(|c| c.audit.clone()).collect();
    let dev_neg = summarize_dev_neg_audits(&audits);
    let neg_rows = compiled
        .iter()
        .map(|c| {
            c.off_mat.as_ref().map_or(0, StateMatrix::nrows)
                + c.dev_neg_mat.as_ref().map_or(0, StateMatrix::nrows)
        })
        .sum();
    ensure!(
        compiled.iter().all(|c| c.dev_neg_mat.is_some()),
        "stance lacks protected held-out BF16 rows"
    );
    let receipt = build_bisimulation_receipt(geometry.hidden_dim, &audits, neg_rows);
    let bisimulation_holds = receipt.bisimulation_holds();
    let mut manifest = WireCartridgeManifestJson {
        placement_study: options.placement_study,
        placement_profile: prepared.placement_profile.clone(),
        header: Some(WireCartridgeHeader {
            model_family: family.to_owned(),
            checkpoint_revision: Some(prepared.request.checkpoint.revision.clone()),
            capture_sha256: Some(capture.receipt.logical_capture_sha256.clone()),
        }),
        model_id: Some(family.to_owned()),
        checkpoint_compatibility: Some(prepared.request.checkpoint.compatibility.clone()),
        base_intermediate_size: prepared.base_intermediate_size,
        widened_slots,
        bisimulation_receipt: Some(receipt),
        ..Default::default()
    };
    for (id, record) in ids.into_iter().zip(compiled) {
        let group = &prepared.allocation.coalesced_groups[id];
        let (radial_slot, tangential_slot) =
            build_stance_sod_pair(&record, geometry.q_protected.as_ref())?;
        let entry = allocated_stance_pair_entry(
            radial_slot,
            tangential_slot,
            group,
            prepared.base_intermediate_size,
        )?;
        let layers = match group.mount_policy {
            MountPolicy::PermanentStatic => &mut manifest.permanent_static,
            MountPolicy::DynamicBank(bank) => manifest.banks.entry(portia_core::WireBankKey(bank)).or_default(),
        };
        layers.entry(LayerIndex::new(group.host_mlp_layer))
            .or_default()
            .push(entry);
        let span = &prepared.allocation.allocated_wires[group.member_wire_indices[0]].span;
        if let Some((mode, grammar)) = crate::lowering::extract::rule_worker::extract_mode_grammar_entry(span) {
            ensure!(manifest.mode_grammars.get(&mode).is_none_or(|existing| *existing == grammar), "conflicting mode grammars on stance groups");
            manifest.mode_grammars.insert(mode, grammar);
        }
    }
    manifest.verify_compiled_circuit_integrity()?;
    let mut annotations = serde_json::Map::new();
    annotations.insert("placement_kind".into(), "widened_mlp".into());
    if let Some((gate, fraction, count)) = dev_neg {
        annotations.insert("dev_neg_max_gate_bf16".into(), gate.into());
        annotations.insert("dev_neg_exact_zero_fraction".into(), fraction.into());
        annotations.insert("dev_neg_rows_checked".into(), count.into());
    }
    Ok(NativeRealization {
        scaffold_guard_outcomes: guards,
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        model_family: Some(family.to_owned()),
        placement_kind: "widened_mlp".into(),
        widened_slots,
        native_replaced_slots: 0,
        annotations,
        controls: Vec::new(),
        bisimulation_holds,
        exact_bf16_zero_verified: exact_zero,
        dev_neg_max_gate_bf16: dev_neg.map(|(g, _, _)| g),
        dev_neg_exact_zero_fraction: dev_neg.map(|(_, f, _)| f),
        manifest,
        installed_sha256: None,
        pending_headwinds: Vec::new(),
        source_sha256: prepared.request.source_sha256.clone(),
        fit_knobs_sha256: prepared.request.fit_knobs_sha256.clone(),
        realized_groups: groups.clone(),
    })
}

#[cfg(test)]
mod tests;
