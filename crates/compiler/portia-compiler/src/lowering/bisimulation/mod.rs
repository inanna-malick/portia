//! Authoritative `half::bf16` SwiGLU forward-pass bisimulation verifier over
//! [`WireCartridgeManifestJson`] (`lowering::bisimulation`).

mod coverage;
mod mode_decode;

use crate::cartridge_compile::elaborate::on_cursor::OrientTrunkModeSets;
use crate::cartridge_compile::input_specs::{PipeSlotObligationSpec, TensorPipeCaptureResponse};
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use crate::wire::{
    ModeDecodeAudit, ResidualSource, WireBisimulationReceipt, WireCartridgeManifestJson,
    WireSlotEntryJson, DEFAULT_SWIGLU_LEAK_CEILING, TOTAL_RESERVED_SLOTS,
};
use anyhow::{bail, Result};
use coverage::{audit_entries_covered, CoveredEntry, CoveredEntrySource};
use mode_decode::{
    basis_is_decodable, eval_composed_tangential_push, evaluate_wire_entry_bf16,
    match_synthetic_canonical_mode, mode_readout_bases, verify_positive_row_mode_decode,
};
use portia_core::{CartridgeBank, LayerIndex, MountPolicy};
use std::collections::{BTreeMap, BTreeSet};

/// Raw (uncompressed) reverse-bias ceiling (`SiLU(-6.0) = -0.0148`) every off-cursor row must satisfy.
pub(crate) const RAW_NEGATIVE_GATE_CEILING: f64 = -6.0;

pub(crate) const SAME_MODE_GATE_FLOOR: f64 = -0.15;
pub(crate) fn same_mode_gate_ceiling(gate_target: f64) -> f64 {
    gate_target + 0.55
}

/// Verify pure-Rust `bf16` SwiGLU forward-pass bisimulation on a [`WireCartridgeManifestJson`].
pub fn verify_wire_cartridge_bisimulation(
    cartridge: &WireCartridgeManifestJson,
    capture: &TensorPipeCaptureResponse,
    obligations: &[PipeSlotObligationSpec],
) -> Result<WireBisimulationReceipt> {
    verify_with_companions(cartridge,capture,obligations,&BTreeSet::new())
}

/// Companion slots are verified against their own typed physical response (for example a GQA NoPE pair).
/// Ordinary cosine audits still evaluate the entire co-mounted program.
pub(crate) fn verify_with_companions(cartridge:&WireCartridgeManifestJson,capture:&TensorPipeCaptureResponse,obligations:&[PipeSlotObligationSpec],
    companions:&BTreeSet<(MountPolicy,portia_core::LayerIndex,usize,usize)>)->Result<WireBisimulationReceipt>{
    if obligations.is_empty() {
        bail!("verify_wire_cartridge_bisimulation requires at least 1 obligation");
    }
    cartridge.verify_schema_integrity()?;
    if !cartridge.native_slot_replacements.is_empty()
        || !cartridge.pin_intents.is_empty()
        || cartridge
            .bisimulation_receipt
            .as_ref()
            .is_some_and(|r| r.headwind_audits.iter().any(|audit| {
                let crate::wire::HeadwindTarget::Conditional { mount, slot_lo } = audit.target else { return true };
                audit.replay.is_none() || !slot_lo.get().checked_add(2).is_some_and(|end| companions.contains(&(mount, LayerIndex::new(audit.layer), slot_lo.get(), end)))
            }))
    {
        bail!("slot-only obligations cannot authenticate headwind or recurrent effects; verify with the physical circuit captures");
    }
    let leak_ceiling = cartridge
        .bisimulation_receipt
        .as_ref()
        .map_or(DEFAULT_SWIGLU_LEAK_CEILING, |r| r.leak_ceiling);
    if !leak_ceiling.is_finite() || leak_ceiling <= 0.0 {
        bail!("invalid bisimulation leak_ceiling {leak_ceiling}");
    }
    let d = capture.infer_hidden_dim()?;
    let base_inter = cartridge.base_intermediate_size;
    let cap = if cartridge.widened_slots == 0 {
        TOTAL_RESERVED_SLOTS
    } else {
        cartridge.widened_slots
    };

    let mut union_pos_by_mount_layer: BTreeMap<(MountPolicy, LayerIndex), BTreeSet<usize>> =
        BTreeMap::new();
    for spec in obligations {
        let mp = spec.mount.policy();
        union_pos_by_mount_layer
            .entry((mp, spec.layer))
            .or_default()
            .extend(spec.positive_prompt_indices.iter().copied());
    }

    let orient_modes = OrientTrunkModeSets::from_obligations(obligations);
    let mode_readout_bases = mode_readout_bases(obligations)?;

    let mut margin_assists = Vec::new();
    let mut covered:BTreeSet<CoveredEntry>=companions.iter().map(|&(policy,layer,lo,hi)|{
        let source=match policy{MountPolicy::PermanentStatic=>CoveredEntrySource::PermanentStaticMap,MountPolicy::DynamicBank(_)=>CoveredEntrySource::BankMap(policy)};
        (source,layer,lo,hi)
    }).collect();
    let mut positive_rows_checked = 0usize;
    let mut negative_rows_checked = 0usize;
    let mut min_positive_gate_pre_silu = f64::INFINITY;
    let mut max_negative_gate_pre_silu = f64::NEG_INFINITY;
    let mut max_negative_swiglu_leak_l2 = 0.0_f64;
    let mut min_positive_chordal_cosine = f64::INFINITY;
    let (mut decode_matches, mut decode_checked) = (0usize, 0usize);

    for spec in obligations {
        let layer_idx = spec.layer;
        if !capture.has_observed_residuals(layer_idx) {
            bail!(
                "verify_wire_cartridge_bisimulation requires observed pre-RMSNorm `residuals` at layer {layer_idx}"
            );
        }
        if spec.v_target.len() != d {
            bail!(
                "obligation {} v_target len ({}) != hidden_dim ({d})",
                spec.obligation_id,
                spec.v_target.len()
            );
        }
        let mount_policy = spec.mount.policy();
        let (abs_lo, abs_hi) = spec.resolve_physical_slot_bounds(base_inter, cap)?;

        let (source_key, target_entries) = match mount_policy {
            MountPolicy::PermanentStatic => {
                let entries = cartridge.permanent_static.get(&layer_idx).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Missing permanent_static layer {layer_idx:?} in WireCartridgeManifestJson"
                    )
                })?;
                (CoveredEntrySource::PermanentStaticMap, entries)
            }
            MountPolicy::DynamicBank(bank) => {
                let bank_key = portia_core::WireBankKey(bank);
                let entries = cartridge
                    .banks
                    .get(&bank_key)
                    .and_then(|m| m.get(&layer_idx))
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Missing bank {bank_key:?} layer {layer_idx:?} in WireCartridgeManifestJson"
                        )
                    })?;
                (CoveredEntrySource::BankMap(mount_policy), entries)
            }
        };

        let entry = target_entries
            .iter()
            .find(|e| e.slot_lo == abs_lo && e.slot_hi == abs_hi)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Obligation {} slots [{abs_lo}..{abs_hi}) not found in {:?} layer {layer_idx:?}",
                    spec.obligation_id,
                    mount_policy.wire_key()
                )
            })?;
        if !covered.insert((source_key, layer_idx, entry.slot_lo, entry.slot_hi)) {
            bail!(
                "Duplicate obligation coverage for slot entry [{}..{}) in {:?} layer {layer_idx:?}",
                entry.slot_lo,
                entry.slot_hi,
                mount_policy.wire_key()
            );
        }

        let co_mounted_configs: Vec<(&[WireSlotEntryJson], BTreeSet<usize>)> = match mount_policy {
            MountPolicy::DynamicBank(_) => {
                let static_entries = cartridge
                    .permanent_static
                    .get(&layer_idx)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let mut u_pos = union_pos_by_mount_layer
                    .get(&(mount_policy, layer_idx))
                    .cloned()
                    .unwrap_or_default();
                if let Some(s_pos) =
                    union_pos_by_mount_layer.get(&(MountPolicy::PermanentStatic, layer_idx))
                {
                    u_pos.extend(s_pos.iter().copied());
                }
                vec![(static_entries, u_pos)]
            }
            MountPolicy::PermanentStatic => {
                let base_pos = union_pos_by_mount_layer
                    .get(&(MountPolicy::PermanentStatic, layer_idx))
                    .cloned()
                    .unwrap_or_default();
                let mut cfgs: Vec<(&[WireSlotEntryJson], BTreeSet<usize>)> =
                    vec![(&[], base_pos.clone())];
                for (bank_key, layer_map) in &cartridge.banks {
                    if let Some(dyn_entries) = layer_map.get(&layer_idx) {
                        let mut u_pos = base_pos.clone();
                        if let Some(b_pos) = union_pos_by_mount_layer
                            .get(&(MountPolicy::DynamicBank(bank_key.bank()), layer_idx))
                        {
                            u_pos.extend(b_pos.iter().copied());
                        }
                        cfgs.push((dyn_entries.as_slice(), u_pos));
                    }
                }
                cfgs
            }
        };

        let pos_pre = StateMatrix::from_rows(
            "pos_pre",
            &capture.extract_pre_mlp_rows(layer_idx, &spec.positive_prompt_indices)?,
        )?
        .quantize_bf16();
        let pos_res = StateMatrix::from_rows(
            "pos_res",
            &capture.extract_residual_rows(layer_idx, &spec.positive_prompt_indices)?,
        )?;

        let all_neg_indices = orient_modes.resolve_bisim_neg_indices(spec);
        let neg_pre = StateMatrix::from_rows(
            "neg_pre",
            &capture.extract_pre_mlp_rows(layer_idx, &all_neg_indices)?,
        )?
        .quantize_bf16();

        if let Some(
            crate::cartridge_compile::input_specs::ExplicitObligationOrgan::MarginAssist {
                envelope,
                ..
            },
        ) = &spec.organ
        {
            let axis = normalize_unit_vec(&spec.v_target).ok_or_else(|| {
                anyhow::anyhow!("empty margin-assist direction for {}", spec.obligation_id)
            })?;
            let strength = envelope.strength(&pos_res, spec.theta_rad)?;
            use crate::solvers::mlp::actuation::deployed_delta;
            let mut audit = envelope.audit(
                entry.slot_lo,
                &pos_pre,
                &pos_res,
                &neg_pre,
                None,
                &axis,
                spec.theta_rad,
                strength,
                |row| deployed_delta([entry], row),
            )?;
            audit.bank = match mount_policy {
                portia_core::MountPolicy::PermanentStatic => None,
                portia_core::MountPolicy::DynamicBank(bank) => Some(portia_core::WireBankKey(bank)),
            };
            audit.layer = layer_idx.get();
            for (co_mounted, _) in &co_mounted_configs {
                let composed = envelope.audit(
                    entry.slot_lo,
                    &pos_pre,
                    &pos_res,
                    &neg_pre,
                    None,
                    &axis,
                    spec.theta_rad,
                    strength,
                    |row| deployed_delta(target_entries.iter().chain(co_mounted.iter()), row),
                )?;
                if let (Some(target), Some(other)) = (&mut audit.saturated_turns, composed.saturated_turns) {
                    target.min_degrees = target.min_degrees.min(other.min_degrees);
                    target.max_degrees = target.max_degrees.max(other.max_degrees);
                }
                audit.max_unsaturated_turn_degrees = audit.max_unsaturated_turn_degrees.max(composed.max_unsaturated_turn_degrees);
                audit.max_unsaturated_overshoot_degrees = audit.max_unsaturated_overshoot_degrees.max(composed.max_unsaturated_overshoot_degrees);
                audit.max_relative_pivot_error = audit
                    .max_relative_pivot_error
                    .max(composed.max_relative_pivot_error);
                audit.max_relative_release = audit
                    .max_relative_release
                    .max(composed.max_relative_release);
            }
            max_negative_swiglu_leak_l2 =
                max_negative_swiglu_leak_l2.max(strength * audit.max_relative_release);
            positive_rows_checked += pos_pre.nrows();
            negative_rows_checked += neg_pre.nrows();
            margin_assists.push(audit);
            continue;
        }

        let h0_bar = pos_res.mean_row();
        let u_rad = normalize_unit_vec(&h0_bar).unwrap_or_else(|| vec![0.0; d]);
        let rad_dot_t = dot_f64(&u_rad, &spec.v_target);
        let v_tan_raw: Vec<f64> = (0..d)
            .map(|c| spec.v_target[c] - rad_dot_t * u_rad[c])
            .collect();
        let u_tan = normalize_unit_vec(&v_tan_raw)
            .or_else(|| normalize_unit_vec(&spec.v_target))
            .ok_or_else(|| {
                anyhow::anyhow!("degenerate v_target on obligation {}", spec.obligation_id)
            })?;

        let expected_canonical_mode =
            if mount_policy == MountPolicy::DynamicBank(CartridgeBank::OrientTrunk) {
                match_synthetic_canonical_mode(&spec.v_target, &u_rad)
                    .map(|matched| spec.expected_mode.unwrap_or(matched))
            } else {
                None
            };
        let decode_basis = mode_readout_bases
            .get(&(mount_policy, layer_idx))
            .filter(|basis| basis_is_decodable(basis));

        for r in 0..pos_pre.nrows() {
            let x_row = pos_pre.row(r);
            let h_row = pos_res.row(r);
            let (min_gate, _, dh_pair) = evaluate_wire_entry_bf16(entry, x_row)?;
            min_positive_gate_pre_silu = min_positive_gate_pre_silu.min(min_gate);

            let dh_pair_norm = l2_norm(&dh_pair);
            let pair_cos = if dh_pair_norm > 1e-12 {
                dot_f64(&dh_pair, &u_tan) / dh_pair_norm
            } else {
                0.0
            };

            let (dh_comp, delta_comp_tan, mut composed_cos) = eval_composed_tangential_push(
                target_entries,
                co_mounted_configs[0].0,
                x_row,
                &u_rad,
                &u_tan,
            )?;
            for (extra_entries, _) in co_mounted_configs.iter().skip(1) {
                let (_, _, bank_cos) = eval_composed_tangential_push(
                    target_entries,
                    extra_entries,
                    x_row,
                    &u_rad,
                    &u_tan,
                )?;
                composed_cos = composed_cos.min(bank_cos);
            }

            min_positive_chordal_cosine =
                min_positive_chordal_cosine.min(pair_cos.min(composed_cos));

            verify_positive_row_mode_decode(
                &spec.obligation_id,
                r,
                min_gate > 0.0 && pair_cos > 0.0 && composed_cos > 0.0,
                &delta_comp_tan,
                &u_rad,
                expected_canonical_mode,
                decode_basis,
                spec.expected_mode,
                &if mount_policy == MountPolicy::DynamicBank(CartridgeBank::OrientTrunk) {
                    orient_modes.admissible_modes(layer_idx, spec.positive_prompt_indices[r])
                } else {
                    BTreeSet::new()
                },
                &mut decode_checked,
                &mut decode_matches,
            )?;
            if mount_policy == MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)
                && l2_norm(h_row) > 1e-9
            {
                let h_after_dot: f64 = h_row
                    .iter()
                    .zip(&dh_comp)
                    .map(|(&h0, &dh)| h0 * (h0 + dh))
                    .sum();
                if h_after_dot <= 0.0 {
                    bail!(
                        "Obligation {} positive row {r} composed OrientTrunk output over-rotated residual past pi/2 (h0 · h_after = {h_after_dot:.4})",
                        spec.obligation_id
                    );
                }
            }
            positive_rows_checked += 1;
        }

        for (r, &prompt_idx) in all_neg_indices.iter().enumerate().take(neg_pre.nrows()) {
            let x_row = neg_pre.row(r);
            let (_, max_gate, dh_neg) = evaluate_wire_entry_bf16(entry, x_row)?;
            max_negative_gate_pre_silu = max_negative_gate_pre_silu.max(max_gate);
            max_negative_swiglu_leak_l2 = max_negative_swiglu_leak_l2.max(l2_norm(&dh_neg));

            for (extra_entries, u_pos) in &co_mounted_configs {
                if !u_pos.contains(&prompt_idx) {
                    let mut dh_comp_neg = vec![0.0_f64; d];
                    for e in target_entries.iter().chain(extra_entries.iter()) {
                        let (_, _, dh_e) = evaluate_wire_entry_bf16(e, x_row)?;
                        for c in 0..d {
                            dh_comp_neg[c] += dh_e[c];
                        }
                    }
                    max_negative_swiglu_leak_l2 =
                        max_negative_swiglu_leak_l2.max(l2_norm(&dh_comp_neg));
                }
            }
            negative_rows_checked += 1;
        }

        let same_mode_sib_indices = orient_modes.same_mode_sibling_indices(spec);
        if !same_mode_sib_indices.is_empty() {
            let sib_pre = StateMatrix::from_rows(
                "same_mode_sib_pre",
                &capture.extract_pre_mlp_rows(layer_idx, &same_mode_sib_indices)?,
            )?
            .quantize_bf16();
            let g_hi_ceil = same_mode_gate_ceiling(spec.gate_target);
            for (r, &sib_idx) in same_mode_sib_indices.iter().enumerate() {
                let x_sib = sib_pre.row(r);
                let (min_gate, max_gate, dh_sib) = evaluate_wire_entry_bf16(entry, x_sib)?;
                if max_gate <= RAW_NEGATIVE_GATE_CEILING {
                    max_negative_gate_pre_silu = max_negative_gate_pre_silu.max(max_gate);
                    max_negative_swiglu_leak_l2 = max_negative_swiglu_leak_l2.max(l2_norm(&dh_sib));
                    negative_rows_checked += 1;
                } else {
                    if min_gate < SAME_MODE_GATE_FLOOR {
                        bail!(
                            "Obligation {} co-mounted same-mode sibling row {sib_idx} fell into negative SiLU trough: min_gate={min_gate:.3}",
                            spec.obligation_id
                        );
                    }
                    if max_gate > g_hi_ceil {
                        bail!(
                            "Obligation {} co-mounted same-mode sibling row {sib_idx} exceeded gate ceiling {g_hi_ceil:.3}: max_gate={max_gate:.3}",
                            spec.obligation_id
                        );
                    }
                    let tan_push = dot_f64(&dh_sib, &u_tan);
                    if tan_push < -0.02 {
                        bail!(
                            "Obligation {} co-mounted same-mode sibling row {sib_idx} produced reverse-sign tangential cancellation ({tan_push:.4})",
                            spec.obligation_id
                        );
                    }
                }
            }
        }
    }

    audit_entries_covered(cartridge, &covered)?;

    let mode_decode = ModeDecodeAudit::new(decode_checked, decode_matches)?;
    let bisim_prev = cartridge.bisimulation_receipt.as_ref();
    let exclusively_stance = margin_assists.len() == obligations.len();
    if exclusively_stance {
        min_positive_gate_pre_silu = 0.;
        max_negative_gate_pre_silu = 0.;
        min_positive_chordal_cosine = 0.;
    }
    if !margin_assists.is_empty() {
        let executable_sha256 = cartridge.physical_executable_sha256()?;
        for audit in &mut margin_assists {
            audit.executable_sha256.clone_from(&executable_sha256);
        }
    }
    let receipt = WireBisimulationReceipt {
        total_leaves_verified: obligations.len(),
        positive_rows_checked,
        negative_rows_checked,
        min_positive_gate_pre_silu,
        max_negative_gate_pre_silu,
        max_negative_swiglu_leak_l2,
        leak_ceiling,
        min_positive_chordal_cosine,
        mode_decode,
        residual_source: if exclusively_stance {
            ResidualSource::PhysicalStanceAudit
        } else {
            ResidualSource::ObservedResiduals
        },
        post_bf16_forbidden_leak_rad: bisim_prev.and_then(|r| r.post_bf16_forbidden_leak_rad),
        post_bf16_forbidden_leak_tan: bisim_prev.and_then(|r| r.post_bf16_forbidden_leak_tan),
        epistemic_bridges: bisim_prev.map_or_else(Vec::new, |r| r.epistemic_bridges.clone()),
        deltanet_controls: bisim_prev.map_or_else(Vec::new, |r| r.deltanet_controls.clone()),
        headwind_audits: Vec::new(),
        margin_assists,
        reflex_clamps: bisim_prev.map_or_else(Vec::new, |r| r.reflex_clamps.clone()),
    };

    let bisimulation_holds = positive_rows_checked > 0
        && negative_rows_checked > 0
        && mode_decode.matches() == mode_decode.checked()
        && (exclusively_stance
            || (min_positive_gate_pre_silu > 0.0
                && min_positive_chordal_cosine > 0.0
                && max_negative_gate_pre_silu <= RAW_NEGATIVE_GATE_CEILING))
        && max_negative_swiglu_leak_l2 < leak_ceiling;

    if !bisimulation_holds || !receipt.bisimulation_holds() {
        bail!("WireCartridgeManifestJson forward bf16 SwiGLU bisimulation failed: {receipt:?}");
    }

    Ok(receipt)
}
