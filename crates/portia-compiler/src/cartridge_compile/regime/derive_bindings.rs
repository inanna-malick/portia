//! Guarded `RegimeExpr` rule-state binding -> `PipeSlotObligationSpec` derivation
//! (`cartridge_compile::regime::derive_bindings`).

use crate::cartridge_compile::{MountTarget, PipeSlotObligationSpec, SlotRange, TargetReadoutPolicy};
use crate::wire::canonical_mode_readout_vector;
use anyhow::{bail, Result};
use portia_core::pocket_dsl::GuardedRuleStateBinding;
use portia_core::{CartridgeBank, Mode, MountPolicy, WireBankKey};
use std::collections::BTreeMap;

fn mode_target_vector(mode: Mode, d: usize) -> Result<(Vec<f64>, f64)> {
    let v = canonical_mode_readout_vector(mode, d)?;
    let theta_rad = match mode {
        Mode::Probe => 0.58,
        Mode::Read => 0.65,
        Mode::Ask => 0.70,
        Mode::Write => 0.74,
        Mode::Abstain => 0.62,
        Mode::Result => 0.60,
    };
    Ok((v, theta_rad))
}

fn split_non_empty_indices(
    pos: &[usize],
    neg: &[usize],
    bg: &[usize],
) -> Option<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    if pos.is_empty() {
        return None;
    }
    if !neg.is_empty() {
        return Some((pos.to_vec(), neg.to_vec(), bg.to_vec()));
    }
    if bg.len() >= 2 {
        return Some((pos.to_vec(), vec![bg[0]], bg[1..].to_vec()));
    }
    None
}

pub(crate) fn checked_mode_target(
    map: &BTreeMap<Mode, Vec<f64>>,
    mode: Mode,
    d: usize,
) -> Result<Option<&Vec<f64>>> {
    let Some(v) = map.get(&mode) else {
        return Ok(None);
    };
    if v.len() != d {
        bail!(
            "mode_target_vectors[{:?}] length ({}) does not match hidden_dim ({d})",
            mode.as_str(),
            v.len()
        );
    }
    Ok(Some(v))
}

fn checked_payload_target(
    map: &BTreeMap<WireBankKey, Vec<f64>>,
    bank_key: WireBankKey,
    d: usize,
) -> Result<Option<&Vec<f64>>> {
    let Some(v) = map.get(&bank_key) else {
        return Ok(None);
    };
    if v.len() != d {
        bail!(
            "payload_target_vectors[{:?}] length ({}) does not match hidden_dim ({d})",
            bank_key.0.wire_key(),
            v.len()
        );
    }
    Ok(Some(v))
}

fn partition_payload_indices_for_mode(
    target_mode: Mode,
    bindings: &[GuardedRuleStateBinding],
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    let bg = bindings
        .first()
        .map(|b| b.background_prompt_indices.clone())
        .unwrap_or_default();
    for b in bindings {
        let dst = if b.mode == target_mode {
            &mut pos
        } else {
            &mut neg
        };
        for &idx in &b.positive_prompt_indices {
            if !dst.contains(&idx) {
                dst.push(idx);
            }
        }
    }
    if neg.is_empty() {
        for b in bindings.iter().filter(|b| b.mode == target_mode) {
            for &idx in &b.negative_prompt_indices {
                if !pos.contains(&idx) && !neg.contains(&idx) {
                    neg.push(idx);
                }
            }
        }
    }
    pos.sort_unstable();
    neg.sort_unstable();
    split_non_empty_indices(&pos, &neg, &bg).ok_or_else(|| {
        anyhow::anyhow!(
            "ModePayload({target_mode:?}) obligation has insufficient coverage on `row_states`"
        )
    })
}

pub(crate) fn derive_orient_trunk_obligations(
    d: usize,
    layer: usize,
    active_modes: &[Mode],
    bindings: &[GuardedRuleStateBinding],
    mode_targets: Option<&BTreeMap<Mode, Vec<f64>>>,
    target_policy: TargetReadoutPolicy,
) -> Result<Vec<PipeSlotObligationSpec>> {
    let mut obs = Vec::new();
    for (slot_idx, b) in bindings.iter().enumerate() {
        let Some((pos_idx, neg_idx, bg_idx)) = split_non_empty_indices(
            &b.positive_prompt_indices,
            &b.negative_prompt_indices,
            &b.background_prompt_indices,
        ) else {
            continue;
        };
        let explicit_v = match mode_targets {
            Some(m) => checked_mode_target(m, b.mode, d)?.cloned(),
            None => None,
        };
        let theta_rad = match b.mode {
            Mode::Probe => 0.58,
            Mode::Read => 0.65,
            Mode::Ask => 0.70,
            Mode::Write => 0.74,
            Mode::Abstain => 0.62,
            Mode::Result => 0.60,
        };
        let v_target = match explicit_v {
            Some(v) => v,
            None if target_policy.allows_synthetic() => mode_target_vector(b.mode, d)?.0,
            None => bail!(
                "Production compile missing readout target vector for mode {:?} in `compiler_weight_geometry` / `mode_target_vectors`",
                b.mode
            ),
        };
        let slot_lo = 2 * (slot_idx % 16);
        obs.push(PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: format!("{}_l{}", b.rule_id, layer),
            mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
            expected_mode: Some(b.mode),
            layer,
            slots: SlotRange::pair(slot_lo),
            positive_prompt_indices: pos_idx,
            negative_prompt_indices: neg_idx,
            background_prompt_indices: bg_idx,
            v_target,
            theta_rad,
            gate_target: 3.4,
            gate_neg_target: -8.0,
        });
    }
    if obs.is_empty() {
        bail!(
            "No guarded regime rule had non-empty positive and negative/background coverage over the supplied `row_states` (active_modes={active_modes:?})"
        );
    }
    Ok(obs)
}

pub(crate) fn derive_payload_obligations(
    d: usize,
    layer: usize,
    active_modes: &[Mode],
    bindings: &[GuardedRuleStateBinding],
    payload_targets: &BTreeMap<WireBankKey, Vec<f64>>,
) -> Result<Vec<PipeSlotObligationSpec>> {
    let mut obs = Vec::new();
    for (p_idx, &mode) in active_modes.iter().enumerate() {
        for (prefix, bank) in [
            ("payload", CartridgeBank::ModePayload(mode)),
            ("plan", CartridgeBank::ModePlan(mode)),
        ] {
            let bank_key = WireBankKey(bank);
            if let Some(vp) = checked_payload_target(payload_targets, bank_key, d)? {
                let (pos, neg, bg) = partition_payload_indices_for_mode(mode, bindings)?;
                let slot_lo = 32 + 2 * (p_idx % 16);
                obs.push(PipeSlotObligationSpec {
                    organ: None,
                    readout_contrast: None,
                    obligation_id: format!("{prefix}_{}_col_l{layer}", mode.as_str().to_lowercase()),
                    mount: MountTarget::resolved(MountPolicy::DynamicBank(bank)),
                    expected_mode: Some(mode),
                    layer,
                    slots: SlotRange::pair(slot_lo),
                    positive_prompt_indices: pos,
                    negative_prompt_indices: neg,
                    background_prompt_indices: bg,
                    v_target: vp.clone(),
                    theta_rad: 0.72,
                    gate_target: 3.5,
                    gate_neg_target: -8.0,
                });
            }
        }
    }
    Ok(obs)
}

pub(crate) fn derive_obligations_from_bindings(
    d: usize,
    layer: usize,
    active_modes: &[Mode],
    bindings: &[GuardedRuleStateBinding],
    mode_targets: Option<&BTreeMap<Mode, Vec<f64>>>,
    payload_targets: Option<&BTreeMap<WireBankKey, Vec<f64>>>,
    target_policy: TargetReadoutPolicy,
) -> Result<Vec<PipeSlotObligationSpec>> {
    let mut obs = derive_orient_trunk_obligations(
        d,
        layer,
        active_modes,
        bindings,
        mode_targets,
        target_policy,
    )?;
    if let Some(pmap) = payload_targets {
        obs.extend(derive_payload_obligations(
            d,
            layer,
            active_modes,
            bindings,
            pmap,
        )?);
    }
    Ok(obs)
}
