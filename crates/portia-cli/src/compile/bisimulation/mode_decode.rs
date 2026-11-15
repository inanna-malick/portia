//! Mode-decode helpers for the `bf16` SwiGLU forward-pass verifier (`compile::bisimulation`).

use super::super::input_specs::PipeSlotObligationSpec;
use anyhow::{bail, Result};
use portia_compiler::numerics::{
    dot_f64, l2_norm, normalize_unit_vec, quantize_slice_bf16_f64, silu_f64,
};
use portia_compiler::wire::{
    canonical_mode_readout_vector, WireSlotEntryJson,
};
use portia_core::{LayerIndex, Mode, MountPolicy};
use std::collections::BTreeMap;

pub(super) fn evaluate_wire_entry_bf16(
    entry: &WireSlotEntryJson,
    x_bf16: &[f64],
) -> Result<(f64, f64, Vec<f64>)> {
    let d = x_bf16.len();
    entry.verify_dimensions(d)?;
    let span = entry.slot_span();
    let mut g = Vec::with_capacity(span);
    let mut act = Vec::with_capacity(span);
    for (wg_row, wu_row) in entry.w_gate.iter().zip(entry.w_up.iter()).take(span) {
        let wg_q: Vec<f64> = wg_row.iter().map(|&v| f64::from(v)).collect();
        let wu_q: Vec<f64> = wu_row.iter().map(|&v| f64::from(v)).collect();
        let wg_bf16 = quantize_slice_bf16_f64(&wg_q);
        let wu_bf16 = quantize_slice_bf16_f64(&wu_q);
        let gk = dot_f64(&wg_bf16, x_bf16);
        let uk = dot_f64(&wu_bf16, x_bf16);
        g.push(gk);
        act.push(silu_f64(gk) * uk);
    }
    let mut dh = vec![0.0_f64; d];
    for (r, wd_row) in entry.w_down.iter().enumerate().take(d) {
        let mut acc = 0.0_f64;
        for (&act_k, &wd_rk) in act.iter().zip(wd_row.iter()).take(span) {
            let wd_q = quantize_slice_bf16_f64(&[f64::from(wd_rk)])[0];
            acc += act_k * wd_q;
        }
        dh[r] = acc;
    }
    let g0 = g[0];
    let g1_or_g0 = if span >= 2 { g[1] } else { g[0] };
    Ok((g0, g1_or_g0, dh))
}

fn project_canonical_mode_tangent(mode: Mode, u_rad: &[f64]) -> Option<Vec<f64>> {
    let d = u_rad.len();
    let base = canonical_mode_readout_vector(mode, d).ok()?;
    let rad_dot = dot_f64(&base, u_rad);
    let proj: Vec<f64> = base
        .iter()
        .zip(u_rad)
        .map(|(&b, &r)| b - rad_dot * r)
        .collect();
    normalize_unit_vec(&proj)
}

pub(super) fn match_synthetic_canonical_mode(target: &[f64], u_rad: &[f64]) -> Option<Mode> {
    let d = target.len();
    if d < 8 {
        return None;
    }
    let t_rad = dot_f64(target, u_rad);
    let t_tan_raw: Vec<f64> = target
        .iter()
        .zip(u_rad)
        .map(|(&t, &r)| t - t_rad * r)
        .collect();
    let t_tan = normalize_unit_vec(&t_tan_raw)?;
    for mode in Mode::ALL {
        if let Some(m_tan) = project_canonical_mode_tangent(mode, u_rad) {
            if dot_f64(&t_tan, &m_tan) > 0.999_999 {
                return Some(mode);
            }
        }
    }
    None
}

/// `(MountPolicy, layer)`-scoped declared mode readout basis: unit `v_target` per expected mode.
pub(super) type ModeReadoutBasis = BTreeMap<Mode, Vec<f64>>;

/// Unit mode readout directions declared by the obligations themselves (real `lm_head` contrast
/// vectors or canonical synthetic coordinates), keyed by bank + layer.
pub(super) fn mode_readout_bases(
    obligations: &[PipeSlotObligationSpec],
) -> Result<BTreeMap<(MountPolicy, LayerIndex), ModeReadoutBasis>> {
    let mut out: BTreeMap<(MountPolicy, LayerIndex), ModeReadoutBasis> = BTreeMap::new();
    for spec in obligations {
        let mount_policy = spec.mount.policy();
        let Some(mode) = spec.expected_mode else {
            continue;
        };
        let Some(unit) = normalize_unit_vec(&spec.v_target) else {
            continue;
        };
        out.entry((mount_policy, LayerIndex::new(spec.layer)))
            .or_default()
            .entry(mode)
            .or_insert(unit);
    }
    Ok(out)
}

/// Whether `basis` can genuinely decode a mode: at least two readout directions that are mutually
/// distinguishable (`|cos| < 0.5`). Otherwise a "decode" would restate gate positivity, which is
/// exactly the circular-detector failure this verifier must not report as a mode check.
pub(super) fn basis_is_decodable(basis: &ModeReadoutBasis) -> bool {
    let dirs: Vec<&Vec<f64>> = basis.values().collect();
    if dirs.len() < 2 {
        return false;
    }
    for (i, a) in dirs.iter().enumerate() {
        for b in dirs.iter().skip(i + 1) {
            if dot_f64(a, b).abs() > 0.5 {
                return false;
            }
        }
    }
    true
}

/// Decode the tangential output delta against the declared mode readout basis.
///
/// Returns the confidently (`cos > 0.25`) best-matching mode and its cosine, or `None` when the
/// delta is not decodably close to any declared mode direction (an *unchecked* row, never a silent
/// "match").
pub(super) fn decode_mode_from_readout_basis(
    delta_tan: &[f64],
    u_rad: &[f64],
    basis: &ModeReadoutBasis,
) -> Option<(Mode, f64)> {
    let unit_delta = normalize_unit_vec(delta_tan)?;
    let mut best: Option<(Mode, f64)> = None;
    for (&mode, dir) in basis {
        let rad_dot = dot_f64(dir, u_rad);
        let tan: Vec<f64> = dir
            .iter()
            .zip(u_rad)
            .map(|(&b, &r)| b - rad_dot * r)
            .collect();
        let Some(unit_tan) = normalize_unit_vec(&tan) else {
            continue;
        };
        let score = dot_f64(&unit_delta, &unit_tan);
        if best.is_none_or(|(_, b)| score > b) {
            best = Some((mode, score));
        }
    }
    best.filter(|&(_, s)| s > 0.25)
}

pub(super) fn decode_synthetic_mode_from_tangential_delta(
    delta_tan: &[f64],
    u_rad: &[f64],
) -> Option<Mode> {
    let unit_delta = normalize_unit_vec(delta_tan)?;
    let mut best: Option<(Mode, f64)> = None;
    for mode in Mode::ALL {
        if let Some(m_tan) = project_canonical_mode_tangent(mode, u_rad) {
            let score = dot_f64(&unit_delta, &m_tan);
            if best.is_none_or(|(_, b)| score > b) {
                best = Some((mode, score));
            }
        }
    }
    best.filter(|&(_, s)| s > 0.25).map(|(m, _)| m)
}

pub(super) fn eval_composed_tangential_push(
    target_entries: &[WireSlotEntryJson],
    extra_entries: &[WireSlotEntryJson],
    x_bf16: &[f64],
    u_rad: &[f64],
    u_tan: &[f64],
) -> Result<(Vec<f64>, f64)> {
    let d = x_bf16.len();
    let mut dh_comp = vec![0.0_f64; d];
    for e in target_entries.iter().chain(extra_entries.iter()) {
        let (_, _, dh_e) = evaluate_wire_entry_bf16(e, x_bf16)?;
        for c in 0..d {
            dh_comp[c] += dh_e[c];
        }
    }
    let comp_rad = dot_f64(u_rad, &dh_comp);
    let delta_comp_tan: Vec<f64> = (0..d).map(|c| dh_comp[c] - comp_rad * u_rad[c]).collect();
    let comp_tan_norm = l2_norm(&delta_comp_tan);
    let composed_cos = if comp_tan_norm > 1e-12 {
        dot_f64(&delta_comp_tan, u_tan) / comp_tan_norm
    } else {
        0.0
    };
    Ok((delta_comp_tan, composed_cos))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_positive_row_mode_decode(
    obligation_id: &str,
    row_idx: usize,
    gates_and_cos_positive: bool,
    delta_comp_tan: &[f64],
    u_rad: &[f64],
    expected_canonical_mode: Option<Mode>,
    decode_basis: Option<&ModeReadoutBasis>,
    expected_mode: Option<Mode>,
    decode_checked: &mut usize,
    decode_matches: &mut usize,
) -> Result<()> {
    if let Some(exp_mode) = expected_canonical_mode {
        *decode_checked += 1;
        if !gates_and_cos_positive {
            return Ok(());
        }
        let decoded = decode_synthetic_mode_from_tangential_delta(delta_comp_tan, u_rad);
        if decoded != Some(exp_mode) {
            bail!(
                "Obligation {obligation_id} composed bank-layer output decoded mode {decoded:?} != expected {exp_mode:?}"
            );
        }
        *decode_matches += 1;
    } else if let (Some(basis), Some(exp_mode)) = (decode_basis, expected_mode) {
        *decode_checked += 1;
        if !gates_and_cos_positive {
            return Ok(());
        }
        match decode_mode_from_readout_basis(delta_comp_tan, u_rad, basis) {
            Some((decoded, _)) if decoded == exp_mode => {
                *decode_matches += 1;
            }
            other => {
                let decoded = other.map(|(m, _)| m);
                bail!(
                    "Obligation {obligation_id} positive row {row_idx} composed bank-layer output decoded mode {decoded:?} != expected {exp_mode:?} over the declared mode readout basis"
                );
            }
        }
    }
    Ok(())
}
