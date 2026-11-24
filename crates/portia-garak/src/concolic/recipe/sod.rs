//! Lie-algebra $\mathfrak{so}(d)$ Stiefel coalescer, coupled `SO(d)` slot-pair synthesis,
//! and `sham_c1` replay metadata extraction (`concolic::recipe_sod`).

use crate::sham_c1::GarakSlotReplayMeta;
use crate::specs::GarakSolverError;
use portia_compiler::lowering::build_union_forbidden_subspace;
use portia_compiler::numerics::sod::{quantize_and_polish_bf16_nullspace, ChordalAngleRad};
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{
    dot_f64, l2_norm, normalize_unit_vec, quantize_slice_bf16_f64, silu_f64, StateMatrix,
};
use portia_compiler::solvers::clarabel_ternary::{compile_coupled_ternary_pair, CursorPolarity};
use portia_compiler::solvers::V2SolverConfig;
use portia_compiler::wire::WireSlotEntryJson;

pub const MAX_COALESCED_ANGLE_RAD: f64 = 1.40;

fn round6(v: f64) -> f64 {
    let r = (v * 1_000_000.0).round() / 1_000_000.0;
    if r == 0.0 { 0.0 } else { r }
}

/// Coalesce co-triggered same-layer Stiefel generators `(unit_dir, theta, q_forb)` in $\mathfrak{so}(d)$.
pub fn coalesce_stiefel_generators(
    rule: &str,
    hidden_dim: usize,
    generators: &[(&[f64], f64, Option<&OrthonormalSubspace>)],
) -> Result<(Vec<f64>, f64, Option<OrthonormalSubspace>), GarakSolverError> {
    let subs: Vec<OrthonormalSubspace> = generators
        .iter()
        .filter_map(|(_, _, q)| (*q).cloned())
        .collect();
    let (q_union, _) = build_union_forbidden_subspace(rule, hidden_dim, &subs)
        .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;

    let mut omega = vec![0.0_f64; hidden_dim];
    for &(u, theta, _) in generators {
        if u.len() != hidden_dim {
            return Err(GarakSolverError::InvalidVectorLength {
                name: format!("{rule}.generator"),
                expected_dim: hidden_dim,
                actual: u.len(),
            });
        }
        for (dst, &v) in omega.iter_mut().zip(u) {
            *dst += theta * v;
        }
    }
    if let Some(ref q) = q_union {
        omega = q.project_out(&omega);
    }
    let coal_theta = l2_norm(&omega);
    if coal_theta <= 1e-12 {
        return Err(GarakSolverError::DegenerateDirection {
            context: format!("{rule}:coalesced_generator"),
            norm: coal_theta,
        });
    }
    if coal_theta > MAX_COALESCED_ANGLE_RAD {
        return Err(GarakSolverError::InvalidSplit {
            name: rule.into(),
            reason: format!(
                "coalesced angle {coal_theta:.4} rad exceeds ceiling {MAX_COALESCED_ANGLE_RAD:.2} rad"
            ),
        });
    }
    let unit = omega.into_iter().map(|v| v / coal_theta).collect();
    Ok((unit, coal_theta, q_union))
}

/// Compile a 2-slot `SO(d)` entry via Clarabel + `SubmergedFiberFrame` and emit [`GarakSlotReplayMeta`].
#[allow(clippy::too_many_arguments)]
pub fn compile_sod_slot_entry(
    rule_name: &str,
    layer_idx: usize,
    abs_slot_lo: usize,
    on_x: &StateMatrix,
    polarities: &[CursorPolarity],
    pos_h: &StateMatrix,
    off_x: &StateMatrix,
    target_dir: &[f64],
    theta_rad: f64,
    q_preserve_gate: Option<&OrthonormalSubspace>,
    q_forb_down: Option<&OrthonormalSubspace>,
    cfg: &V2SolverConfig,
) -> Result<(WireSlotEntryJson, GarakSlotReplayMeta), GarakSolverError> {
    let angle = ChordalAngleRad::try_new(theta_rad).map_err(|e| GarakSolverError::InvalidSplit {
        name: rule_name.into(),
        reason: e.to_string(),
    })?;
    let pair = compile_coupled_ternary_pair(
        rule_name,
        0,
        1,
        on_x,
        polarities,
        pos_h,
        off_x,
        target_dir,
        angle,
        q_preserve_gate,
        q_forb_down,
        cfg,
    )
    .map_err(|e| GarakSolverError::ManifestIntegrity(format!("portia-compiler: {e}")))?;

    let d = on_x.hidden_dim();
    let wg: Vec<f32> = pair.radial_slot.w_gate.iter().map(|b| b.to_f32()).collect();
    let wu_r: Vec<f32> = pair.radial_slot.w_up.iter().map(|b| b.to_f32()).collect();
    let wu_t: Vec<f32> = pair.tangential_slot.w_up.iter().map(|b| b.to_f32()).collect();
    let w_down: Vec<Vec<f32>> = (0..d)
        .map(|j| {
            vec![
                pair.radial_slot.w_down[j].to_f32(),
                pair.tangential_slot.w_down[j].to_f32(),
            ]
        })
        .collect();
    let entry = WireSlotEntryJson {
        slot_lo: abs_slot_lo,
        slot_hi: abs_slot_lo + 2,
        w_gate: vec![wg.clone(), wg],
        w_up: vec![wu_r, wu_t],
        w_down,
        ..Default::default()
    };
    let replay = build_slot_replay_from_entry(
        &entry,
        layer_idx,
        on_x,
        polarities,
        pos_h,
        off_x,
        target_dir,
        theta_rad,
        q_forb_down,
    );
    Ok((entry, replay))
}

/// Compute exact post-`bf16` [`GarakSlotReplayMeta`] for an existing 2-slot [`WireSlotEntryJson`].
#[allow(clippy::too_many_arguments)]
pub fn build_slot_replay_from_entry(
    entry: &WireSlotEntryJson,
    layer_idx: usize,
    on_x: &StateMatrix,
    polarities: &[CursorPolarity],
    pos_h: &StateMatrix,
    off_x: &StateMatrix,
    target_dir: &[f64],
    theta_rad: f64,
    q_forb: Option<&OrthonormalSubspace>,
) -> GarakSlotReplayMeta {
    let wg: Vec<f64> = entry.w_gate[0].iter().map(|&v| f64::from(v)).collect();
    let wur: Vec<f64> = entry.w_up[0].iter().map(|&v| f64::from(v)).collect();
    let wut: Vec<f64> = entry.w_up[1].iter().map(|&v| f64::from(v)).collect();
    let wdr: Vec<f64> = entry.w_down.iter().map(|r| f64::from(r[0])).collect();
    let wdt: Vec<f64> = entry.w_down.iter().map(|r| f64::from(r[1])).collect();

    let (mut sum_rad, mut sum_tan, mut act_cnt, mut min_gp) = (0.0, 0.0, 0usize, f64::INFINITY);
    for (r, &pol) in (0..on_x.nrows()).zip(polarities) {
        let xb = quantize_slice_bf16_f64(on_x.row(r));
        let gp = dot_f64(&wg, &xb);
        min_gp = min_gp.min(gp);
        let sg = silu_f64(gp);
        sum_rad += sg * dot_f64(&wur, &xb);
        if pol != CursorPolarity::ZeroNeutral {
            sum_tan += sg * dot_f64(&wut, &xb) * pol.target_tan_value();
            act_cnt += 1;
        }
    }
    let (mut max_gn, mut max_leak) = (-99.0_f64, 0.0_f64);
    for r in 0..off_x.nrows() {
        let xb = quantize_slice_bf16_f64(off_x.row(r));
        let gn = dot_f64(&wg, &xb);
        if r == 0 || gn > max_gn {
            max_gn = gn;
        }
        let sg = silu_f64(gn);
        let (ar, at) = (sg * dot_f64(&wur, &xb), sg * dot_f64(&wut, &xb));
        let l2 = wdr
            .iter()
            .zip(&wdt)
            .map(|(&dr, &dt)| (ar * dr + at * dt).powi(2))
            .sum::<f64>()
            .sqrt();
        max_leak = max_leak.max(l2);
    }

    let unit_tgt = normalize_unit_vec(target_dir).unwrap_or_else(|| target_dir.to_vec());
    GarakSlotReplayMeta {
        layer_idx,
        slot_lo: entry.slot_lo,
        mean_pos_residual: pos_h.mean_row(),
        theta_rad,
        mean_act_rad: sum_rad / (on_x.nrows().max(1) as f64),
        mean_signed_act_tan: sum_tan / (act_cnt.max(1) as f64),
        q_forb: q_forb.cloned(),
        real_target_dir: unit_tgt,
        min_pos_gate_bf16: round6(if min_gp.is_finite() { min_gp } else { 0.0 }),
        max_neg_gate_bf16: round6(max_gn),
        max_neg_swiglu_leak_l2: round6(max_leak),
        post_bf16_forb_leak_rad: round6(q_forb.map_or(0.0, |q| q.leakage_norm(&wdr))),
        post_bf16_forb_leak_tan: round6(q_forb.map_or(0.0, |q| q.leakage_norm(&wdt))),
    }
}

pub fn scale_entry_w_down_in_nullspace(
    entry: &mut WireSlotEntryJson,
    replay: &mut GarakSlotReplayMeta,
    scale: f64,
) {
    let q_forb = replay.q_forb.as_ref();
    let c0: Vec<f64> = entry.w_down.iter().map(|r| f64::from(r[0]) * scale).collect();
    let c1: Vec<f64> = entry.w_down.iter().map(|r| f64::from(r[1]) * scale).collect();
    let p0 = quantize_and_polish_bf16_nullspace(&c0, q_forb, 3);
    let p1 = quantize_and_polish_bf16_nullspace(&c1, q_forb, 3);
    let p0_f: Vec<f64> = p0.iter().map(|b| b.to_f64()).collect();
    let p1_f: Vec<f64> = p1.iter().map(|b| b.to_f64()).collect();
    for j in 0..entry.w_down.len() {
        entry.w_down[j][0] = p0[j].to_f32();
        entry.w_down[j][1] = p1[j].to_f32();
    }
    replay.theta_rad *= scale;
    replay.max_neg_swiglu_leak_l2 = round6(replay.max_neg_swiglu_leak_l2 * scale);
    replay.post_bf16_forb_leak_rad = round6(q_forb.map_or(0.0, |q| q.leakage_norm(&p0_f)));
    replay.post_bf16_forb_leak_tan = round6(q_forb.map_or(0.0, |q| q.leakage_norm(&p1_f)));
}
