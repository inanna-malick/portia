//! Authoritative `half::bf16` SwiGLU forward-pass bisimulation verifier over
//! [`WireCartridgeManifestJson`] (`compile::bisimulation`).
//!
//! Split into `mode_decode` (bf16 entry evaluation + mode-decode helpers) and `coverage`
//! (executable-slot accountability) so every file stays inside the project LOC cap.

mod coverage;
mod mode_decode;

use crate::compile::input_specs::{PipeSlotObligationSpec, TensorPipeCaptureResponse};
use anyhow::{bail, Result};
use coverage::{audit_entries_covered, CoveredEntry, CoveredEntrySource};
use mode_decode::{
    basis_is_decodable, decode_mode_from_readout_basis, decode_synthetic_mode_from_tangential_delta,
    evaluate_wire_entry_bf16, match_synthetic_canonical_mode, mode_readout_bases,
};
use portia_compiler::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use portia_compiler::wire::{
    ModeDecodeAudit, ResidualSource, WireBisimulationReceipt,
    WireCartridgeManifestJson, WireSlotEntryJson, TOTAL_RESERVED_SLOTS,
};
use portia_core::{CartridgeBank, LayerIndex, MountPolicy};
use std::collections::{BTreeMap, BTreeSet};

/// Raw (uncompressed) reverse-bias ceiling every off-cursor capture row must satisfy.
///
/// The compressed prototype gate (`g <= g_neg_ceiling`, `SiLU(-8) ~= -0.0027`) alone cannot prove
/// suppression, because a stratum centroid can be feasible while a row folded into it still sits
/// near the `g = 0` leak band. The raw-row ceiling is therefore `-6.0`: `SiLU(-6.0) = -0.0148`, so
/// every raw background row retains **under `1.5%`** of its up-projection activation. The earlier
/// `-2.0` ceiling (`SiLU(-2.0) = -0.238`) admitted a `~24%` leak, and since `|Δh| ~ 0.238·‖w_down‖`
/// also satisfies the separate `0.25` L2 guard, that looser ceiling was the binding limit — i.e. the
/// "0% background leak" claim rested on a `~24%` allowance rather than on this gate.
const RAW_NEGATIVE_GATE_CEILING: f64 = -6.0;

/// Verify pure-Rust `bf16` SwiGLU forward-pass bisimulation on a [`WireCartridgeManifestJson`].
pub fn verify_wire_cartridge_bisimulation(
    cartridge: &WireCartridgeManifestJson,
    capture: &TensorPipeCaptureResponse,
    obligations: &[PipeSlotObligationSpec],
) -> Result<WireBisimulationReceipt> {
    if obligations.is_empty() {
        bail!("verify_wire_cartridge_bisimulation requires at least 1 obligation");
    }
    cartridge.verify_schema_integrity()?;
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
            .entry((mp, LayerIndex::new(spec.layer)))
            .or_default()
            .extend(spec.positive_prompt_indices.iter().copied());
    }

    let mode_readout_bases = mode_readout_bases(obligations)?;

    let mut covered: BTreeSet<CoveredEntry> = BTreeSet::new();
    let mut positive_rows_checked = 0usize;
    let mut negative_rows_checked = 0usize;
    let mut min_positive_gate_pre_silu = f64::INFINITY;
    let mut max_negative_gate_pre_silu = f64::NEG_INFINITY;
    let mut max_negative_swiglu_leak_l2 = 0.0_f64;
    let mut min_positive_chordal_cosine = f64::INFINITY;
    // Numerator/denominator of the mode decode: both only ever advance on a *genuine* decode
    // (canonical synthetic coordinate check, or the declared readout basis when it is
    // distinguishable), and `ModeDecodeAudit` keeps `matches <= checked` by construction.
    let (mut decode_matches, mut decode_checked) = (0usize, 0usize);
    let mut all_layers_have_observed_residuals = true;

    for spec in obligations {
        if !capture.has_observed_residuals(spec.layer) {
            all_layers_have_observed_residuals = false;
        }
        if spec.v_target.len() != d {
            bail!(
                "obligation {} v_target len ({}) != hidden_dim ({d})",
                spec.obligation_id,
                spec.v_target.len()
            );
        }
        let norm_bank_key = spec.mount.wire_key().to_string();
        let mount_policy = spec.mount.policy();
        let (abs_lo, abs_hi) = spec.resolve_physical_slot_bounds(base_inter, cap)?;
        let layer_idx = LayerIndex::new(spec.layer);

        let (source_key, target_entries) = match mount_policy {
            MountPolicy::PermanentStatic => {
                if let Some(entries) = cartridge.permanent_static.get(&layer_idx) {
                    (CoveredEntrySource::PermanentStaticMap, entries)
                } else {
                    let legacy = cartridge
                        .banks
                        .get(&norm_bank_key)
                        .and_then(|m| m.get(&layer_idx))
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "Missing permanent_static layer {layer_idx:?} in WireCartridgeManifestJson"
                            )
                        })?;
                    (CoveredEntrySource::BankMap(mount_policy), legacy)
                }
            }
            MountPolicy::DynamicBank(_) => {
                let entries = cartridge
                    .banks
                    .get(&norm_bank_key)
                    .and_then(|m| m.get(&layer_idx))
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Missing bank {norm_bank_key:?} layer {layer_idx:?} in WireCartridgeManifestJson"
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

        let co_mounted_static: &[WireSlotEntryJson] =
            if matches!(mount_policy, MountPolicy::DynamicBank(_)) {
                cartridge
                    .permanent_static
                    .get(&layer_idx)
                    .map(Vec::as_slice)
                    .unwrap_or(&[])
            } else {
                &[]
            };

        let pos_pre = StateMatrix::from_rows(
            "pos_pre",
            &capture.extract_pre_mlp_rows(spec.layer, &spec.positive_prompt_indices)?,
        )?
        .quantize_bf16();
        let pos_res = StateMatrix::from_rows(
            "pos_res",
            &capture.extract_residual_rows(spec.layer, &spec.positive_prompt_indices)?,
        )?;

        let mut all_neg_indices = spec.negative_prompt_indices.clone();
        for &bg_idx in &spec.background_prompt_indices {
            if !all_neg_indices.contains(&bg_idx) {
                all_neg_indices.push(bg_idx);
            }
        }
        let neg_pre = StateMatrix::from_rows(
            "neg_pre",
            &capture.extract_pre_mlp_rows(spec.layer, &all_neg_indices)?,
        )?
        .quantize_bf16();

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
                spec.expected_mode
                    .and_then(|m| {
                        match_synthetic_canonical_mode(&spec.v_target, &u_rad)
                            .filter(|&matched| matched == m)
                    })
                    .or_else(|| match_synthetic_canonical_mode(&spec.v_target, &u_rad))
            } else {
                None
            };
        let decode_basis = mode_readout_bases
            .get(&(mount_policy, layer_idx))
            .filter(|basis| basis_is_decodable(basis));

        for r in 0..pos_pre.nrows() {
            let x_row = pos_pre.row(r);
            let (g1, g2, dh_pair) = evaluate_wire_entry_bf16(entry, x_row)?;
            min_positive_gate_pre_silu = min_positive_gate_pre_silu.min(g1.min(g2));

            let dh_pair_norm = l2_norm(&dh_pair);
            let pair_cos = if dh_pair_norm > 1e-12 {
                dot_f64(&dh_pair, &u_tan) / dh_pair_norm
            } else {
                0.0
            };

            let mut dh_comp = vec![0.0_f64; d];
            for e in target_entries.iter().chain(co_mounted_static.iter()) {
                let (_, _, dh_e) = evaluate_wire_entry_bf16(e, x_row)?;
                for c in 0..d {
                    dh_comp[c] += dh_e[c];
                }
            }
            let comp_rad = dot_f64(&u_rad, &dh_comp);
            let delta_comp_tan: Vec<f64> =
                (0..d).map(|c| dh_comp[c] - comp_rad * u_rad[c]).collect();
            let comp_tan_norm = l2_norm(&delta_comp_tan);
            let composed_cos = if comp_tan_norm > 1e-12 {
                dot_f64(&delta_comp_tan, &u_tan) / comp_tan_norm
            } else {
                0.0
            };

            min_positive_chordal_cosine =
                min_positive_chordal_cosine.min(pair_cos.min(composed_cos));

            if g1 > 0.0 && g2 > 0.0 && pair_cos > 0.0 && composed_cos > 0.0 {
                if let Some(exp_mode) = expected_canonical_mode {
                    let decoded =
                        decode_synthetic_mode_from_tangential_delta(&delta_comp_tan, &u_rad);
                    if decoded != Some(exp_mode) {
                        bail!(
                            "Obligation {} composed bank-layer output decoded mode {decoded:?} != expected {exp_mode:?}",
                            spec.obligation_id
                        );
                    }
                    decode_checked += 1;
                    decode_matches += 1;
                } else if let (Some(basis), Some(exp_mode)) = (decode_basis, spec.expected_mode) {
                    // Real-readout decode: the composed tangential push must point at *its own*
                    // declared mode readout more than at any sibling mode's. Rows that are not
                    // decodably close to any declared mode stay uncounted rather than silently
                    // "matching".
                    if let Some((decoded, _)) =
                        decode_mode_from_readout_basis(&delta_comp_tan, &u_rad, basis)
                    {
                        if decoded != exp_mode {
                            bail!(
                                "Obligation {} composed bank-layer output decoded mode {decoded:?} != expected {exp_mode:?} over the declared mode readout basis",
                                spec.obligation_id
                            );
                        }
                        decode_checked += 1;
                        decode_matches += 1;
                    }
                }
            }
            positive_rows_checked += 1;
        }

        let mut co_mounted_union_pos = BTreeSet::new();
        for (&(mp, lk), pset) in &union_pos_by_mount_layer {
            if lk == layer_idx && mp.co_mounted_with(mount_policy) {
                co_mounted_union_pos.extend(pset.iter().copied());
            }
        }
        for (r, &prompt_idx) in all_neg_indices.iter().enumerate().take(neg_pre.nrows()) {
            let x_row = neg_pre.row(r);
            let (g1, g2, dh_neg) = evaluate_wire_entry_bf16(entry, x_row)?;
            max_negative_gate_pre_silu = max_negative_gate_pre_silu.max(g1.max(g2));
            max_negative_swiglu_leak_l2 = max_negative_swiglu_leak_l2.max(l2_norm(&dh_neg));

            if !co_mounted_union_pos.contains(&prompt_idx) {
                let mut dh_comp_neg = vec![0.0_f64; d];
                for e in target_entries.iter().chain(co_mounted_static.iter()) {
                    let (_, _, dh_e) = evaluate_wire_entry_bf16(e, x_row)?;
                    for c in 0..d {
                        dh_comp_neg[c] += dh_e[c];
                    }
                }
                max_negative_swiglu_leak_l2 =
                    max_negative_swiglu_leak_l2.max(l2_norm(&dh_comp_neg));
            }
            negative_rows_checked += 1;
        }
    }

    audit_entries_covered(cartridge, &covered)?;

    let mode_decode = ModeDecodeAudit::new(decode_checked, decode_matches)?;
    let bisimulation_holds = !obligations.is_empty()
        && positive_rows_checked > 0
        && negative_rows_checked > 0
        // Every mode decode that was actually performed must have matched; a cartridge where no
        // decode was possible is not credited with mode decoding it never tested.
        && mode_decode.matches() == mode_decode.checked()
        && min_positive_gate_pre_silu > 0.0
        && min_positive_chordal_cosine > 0.0
        // Raw (uncompressed) rows are gated deep inside the SiLU suppression region, not merely
        // below zero: a stratum prototype can be feasible while a row folded into it leaks.
        && max_negative_gate_pre_silu <= RAW_NEGATIVE_GATE_CEILING
        && max_negative_swiglu_leak_l2 < 0.25;

    let residual_source = if all_layers_have_observed_residuals {
        ResidualSource::ObservedResiduals
    } else {
        ResidualSource::ScaledPreMlp725xFallback
    };

    let receipt = WireBisimulationReceipt {
        total_leaves_verified: obligations.len(),
        positive_rows_checked,
        negative_rows_checked,
        min_positive_gate_pre_silu,
        max_negative_gate_pre_silu,
        max_negative_swiglu_leak_l2,
        min_positive_chordal_cosine,
        mode_decode,
        residual_source,
        bisimulation_holds,
        epistemic_bridges: cartridge.bisimulation_receipt.as_ref().map_or_else(Vec::new, |r| r.epistemic_bridges.clone()),
        deltanet_controls: cartridge.bisimulation_receipt.as_ref().map_or_else(Vec::new, |r| r.deltanet_controls.clone()),
        reflex_clamps: cartridge.bisimulation_receipt.as_ref().map_or_else(Vec::new, |r| r.reflex_clamps.clone()),
    };

    if !bisimulation_holds {
        bail!("WireCartridgeManifestJson forward bf16 SwiGLU bisimulation failed: {receipt:?}");
    }

    Ok(receipt)
}
