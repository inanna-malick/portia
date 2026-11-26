//! Homogeneous DC-Carrier Constant-On SwiGLU Slots for the 7-Bank Phase-Multiplexed MMU,
//! with opt-in Universal Conic Carrier (`pos = 0` safe, `0` mean fallback) and `-100` exact-zero
//! `bf16` reverse-bias (`ExactBf16ZeroConfig`) compilation.

use crate::discovery::gqa_bus::GqaPointerLayer;
use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{
    dot_f64, l2_norm, normalize_unit_vec, quantize_slice_bf16_f64, silu_f64, slice_to_bf16_vec,
    StateMatrix,
};
use crate::phase_mmu::{
    synthesize_joint_kv_4color_codebook, JointKvPhaseMmuCodebook, PhaseMmuCompileConfig,
    PhaseMmuSegment,
};
use crate::solvers::conic::carrier::{
    eval_deployed_bf16_swiglu_column, solve_universal_conic_carrier, ExactBf16ZeroConfig,
    StrictCarrierCertificate, DEFAULT_EXACT_BF16_ZERO_GATE_CEILING,
};
use crate::solvers::conic::qp::solve_conic_linear_vector;
use crate::solvers::V2SolverConfig;
use crate::wire::layer::LayerMap;
use crate::wire::{
    CompiledSlotBf16, WireCartridgeHeader, WireCartridgeManifestJson, WireSlotEntryJson,
};
use half::bf16;
use portia_core::{CartridgeBank, GrammarCartridgeSpec, Mode, PrefillSegmentKind, WireBankKey};
use std::collections::BTreeMap;

/// Compile a single Homogeneous DC-Carrier Constant-On SwiGLU slot (`100%` active while its
/// phase bank is mounted, `0.000%` active when unmounted). Preserves legacy SQL v3 defaults.
pub fn compile_dc_carrier_phase_slot(
    slot_offset: usize,
    calibration_pre_mlp: &StateMatrix,
    mean_residual_norm: f64,
    unit_submerged_dir: &[f64],
    gate_drive: f64,
    impulse_scale: f64,
) -> Result<CompiledSlotBf16, V2CompilerError> {
    let mean_x = calibration_pre_mlp.mean_row();
    let u_dc = normalize_unit_vec(&mean_x).ok_or(V2CompilerError::DegenerateProjectedTarget {
        rule: "dc_carrier".to_string(),
        norm: l2_norm(&mean_x),
    })?;
    let c_dc = dot_f64(&mean_x, &u_dc).max(0.25);
    let wg_f64: Vec<f64> = u_dc.iter().map(|&u| (gate_drive / c_dc) * u).collect();
    let denom = (silu_f64(gate_drive) * c_dc).max(0.1);
    let target_mag = impulse_scale * mean_residual_norm;
    let wu_f64: Vec<f64> = u_dc.iter().map(|&u| (target_mag / denom) * u).collect();

    Ok(CompiledSlotBf16 {
        slot_offset,
        w_gate: slice_to_bf16_vec(&wg_f64),
        w_up: slice_to_bf16_vec(&wu_f64),
        w_down: slice_to_bf16_vec(unit_submerged_dir),
    })
}

/// Opt-in strict universal-conic-carrier DC slot compiler (`0` calibration-mean fallback).
/// Guarantees positive `bf16` gate drive across both `pos0_pre_mlp` and `calibration_pre_mlp`
/// inside `q_protected_gate^\perp`, failing closed with [`V2CompilerError::CarrierInfeasible`]
/// if `0 ∈ conv(P_{Q^\perp} (pos0 ∪ fit))`.
#[allow(clippy::too_many_arguments)]
pub fn compile_strict_dc_slot(
    rule_name: &str,
    slot_offset: usize,
    pos0_pre_mlp: &StateMatrix,
    calibration_pre_mlp: &StateMatrix,
    guard_pre_mlp: Option<&StateMatrix>,
    q_protected_gate: Option<&OrthonormalSubspace>,
    mean_residual_norm: f64,
    unit_submerged_dir: &[f64],
    gate_drive: f64,
    impulse_scale: f64,
) -> Result<(CompiledSlotBf16, StrictCarrierCertificate), V2CompilerError> {
    let d = calibration_pre_mlp.hidden_dim();
    if unit_submerged_dir.len() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: "compile_strict_dc_slot(unit_submerged_dir)",
            expected: d,
            actual: unit_submerged_dir.len(),
        });
    }
    if !gate_drive.is_finite() || gate_drive <= 0.0 || !impulse_scale.is_finite() {
        return Err(V2CompilerError::InvalidConfig {
            context: "compile_strict_dc_slot",
            reason: format!(
                "gate_drive ({gate_drive}) must be > 0 and impulse_scale ({impulse_scale}) finite"
            ),
        });
    }

    let cert = solve_universal_conic_carrier(
        rule_name,
        pos0_pre_mlp,
        calibration_pre_mlp,
        guard_pre_mlp,
        q_protected_gate,
    )?;
    let c_min = cert.min_fit_margin_bf16;
    let u_carrier_f64: Vec<f64> = cert
        .unit_carrier_bf16
        .iter()
        .copied()
        .map(|bits| bf16::from_bits(bits).to_f64())
        .collect();

    let gate_scale = gate_drive / c_min;
    let wg_f64: Vec<f64> = u_carrier_f64.iter().map(|&u| gate_scale * u).collect();
    let wg_bf16 = slice_to_bf16_vec(&wg_f64);
    let wg_q_f64: Vec<f64> = wg_bf16.iter().map(|v| v.to_f64()).collect();

    let mut sum_base_act = 0.0_f64;
    let mut total_rows = 0usize;
    for st in [pos0_pre_mlp, calibration_pre_mlp] {
        for r in 0..st.nrows() {
            let xr = quantize_slice_bf16_f64(st.row(r));
            let g = dot_f64(&wg_q_f64, &xr);
            let u_proj = dot_f64(&u_carrier_f64, &xr);
            sum_base_act += silu_f64(g) * u_proj;
            total_rows += 1;
        }
    }
    let mean_base_act = (sum_base_act / (total_rows.max(1) as f64)).max(1e-6);
    let target_mag = impulse_scale * mean_residual_norm;
    let up_scale = target_mag / mean_base_act;
    let wu_f64: Vec<f64> = u_carrier_f64.iter().map(|&u| up_scale * u).collect();

    let slot = CompiledSlotBf16 {
        slot_offset,
        w_gate: wg_bf16,
        w_up: slice_to_bf16_vec(&wu_f64),
        w_down: slice_to_bf16_vec(unit_submerged_dir),
    };
    Ok((slot, cert))
}

/// Compile a 1-slot `SwiGLU` diode with opt-in [`ExactBf16ZeroConfig`] (`z_neg_max <= -100.0`),
/// verifying in exact `bf16` operand precision that off-state rows (`pos = 0`, sibling negatives,
/// and background) underflow `SiLU` below `t = 97.46` to exact `0.0`.
#[allow(clippy::too_many_arguments)]
pub fn compile_bf16_zero_slot(
    rule_name: &str,
    slot_offset: usize,
    on_states: &StateMatrix,
    off_states: &StateMatrix,
    mean_residual_norm: f64,
    unit_submerged_dir: &[f64],
    impulse_scale: f64,
    q_protected_gate: Option<&OrthonormalSubspace>,
    solver_cfg: &V2SolverConfig,
    zero_cfg: ExactBf16ZeroConfig,
) -> Result<CompiledSlotBf16, V2CompilerError> {
    let d = on_states.hidden_dim();
    if off_states.hidden_dim() != d || unit_submerged_dir.len() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: "compile_bf16_zero_slot",
            expected: d,
            actual: off_states.hidden_dim().min(unit_submerged_dir.len()),
        });
    }
    if !zero_cfg.z_neg_max.is_finite() {
        return Err(V2CompilerError::NonFiniteValue {
            context: "compile_bf16_zero_slot(z_neg_max)",
        });
    }
    if zero_cfg.require_exact_bf16_zero && zero_cfg.z_neg_max > DEFAULT_EXACT_BF16_ZERO_GATE_CEILING
    {
        return Err(V2CompilerError::InvalidConfig {
            context: "compile_bf16_zero_slot",
            reason: format!(
                "require_exact_bf16_zero requires z_neg_max <= {DEFAULT_EXACT_BF16_ZERO_GATE_CEILING:.1} (below -97.46 bf16 subnormal floor), got {}",
                zero_cfg.z_neg_max
            ),
        });
    }

    let on_bf16 = on_states.quantize_bf16();
    let off_bf16 = off_states.quantize_bf16();
    let n_on = on_bf16.nrows();

    let mut gate_cfg = solver_cfg.clone();
    gate_cfg.g_neg_ceiling = zero_cfg.z_neg_max;
    gate_cfg.bf16_neg_pad = solver_cfg.bf16_neg_pad.max(1.5);
    let min_off_norm = (0..off_bf16.nrows())
        .map(|r| l2_norm(off_bf16.row(r)))
        .fold(f64::INFINITY, f64::min)
        .max(1e-3);
    let span_needed = (gate_cfg.g_pos_target - (gate_cfg.g_neg_ceiling - gate_cfg.bf16_neg_pad))
        .abs()
        / min_off_norm;
    gate_cfg.trust_radius = solver_cfg.trust_radius.max(4.0 * span_needed + 32.0);

    let gate_targets = vec![gate_cfg.g_pos_target; n_on];
    let gate_bands = vec![gate_cfg.g_pos_band; n_on];
    let neg_bound = gate_cfg.g_neg_ceiling - gate_cfg.bf16_neg_pad;
    let wg_f64 = solve_conic_linear_vector(
        rule_name,
        &on_bf16,
        &gate_targets,
        &gate_bands,
        Some((&off_bf16, neg_bound)),
        q_protected_gate,
        &gate_cfg,
    )?;

    let target_mag = impulse_scale * mean_residual_norm;
    let target_up = target_mag / silu_f64(gate_cfg.g_pos_target).max(0.25);
    let up_targets = vec![target_up; n_on];
    let up_bands = vec![(0.10 * target_up.abs()).max(0.08); n_on];
    let mut wu_f64 = solve_conic_linear_vector(
        &format!("{rule_name}:up"),
        &on_bf16,
        &up_targets,
        &up_bands,
        None,
        None,
        &gate_cfg,
    )?;
    let min_up_proj = on_bf16
        .matvec(&wu_f64)?
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    if !min_up_proj.is_finite() || min_up_proj <= 0.05 * target_up.max(1e-3) {
        let gp_pre = on_bf16.matvec(&wg_f64)?;
        let mean_gp = (gp_pre.iter().sum::<f64>() / (n_on.max(1) as f64)).max(0.5);
        let scale_up = target_up / mean_gp;
        wu_f64 = wg_f64.iter().map(|&v| v * scale_up).collect();
    }

    let slot = CompiledSlotBf16 {
        slot_offset,
        w_gate: slice_to_bf16_vec(&wg_f64),
        w_up: slice_to_bf16_vec(&wu_f64),
        w_down: slice_to_bf16_vec(unit_submerged_dir),
    };

    let (_, _, min_pos_gate) = {
        let wg_q: Vec<f64> = slot.w_gate.iter().map(|v| v.to_f64()).collect();
        let gp = on_bf16.matvec(&wg_q)?;
        let min_gp = gp.iter().copied().fold(f64::INFINITY, f64::min);
        (0.0, 0.0, min_gp)
    };
    let (max_off_l2, exact_zero_frac, max_neg_gate) =
        eval_deployed_bf16_swiglu_column(off_states, &slot.w_gate, &slot.w_up, &slot.w_down)?;
    let req_min_pos = (gate_cfg.g_pos_target - gate_cfg.g_pos_band - 0.25).max(0.5);
    let zero_violated =
        zero_cfg.require_exact_bf16_zero && (exact_zero_frac < 1.0 || max_off_l2 > 0.0);

    if min_pos_gate < req_min_pos || max_neg_gate > zero_cfg.z_neg_max + 0.5 || zero_violated {
        return Err(V2CompilerError::InfeasibleDiode {
            rule: rule_name.to_string(),
            status: format!(
                "post-bf16 exact-zero verification failed (exact_zero_frac={exact_zero_frac:.4}, max_off_l2={max_off_l2:.3e})"
            ),
            min_pos_gate_bf16: min_pos_gate,
            req_min_pos,
            max_neg_gate_bf16: max_neg_gate,
            req_max_neg: zero_cfg.z_neg_max,
        });
    }
    Ok(slot)
}

/// Compile the complete 7-bank Phase-Multiplexed 4-Color `ASID` MMU (`Prefill:Schema`,
/// `Prefill:User`, `Prefill:ToolObs`, `ModePlan:Read`, `ModePayload:Read`, `ModePlan:Result`,
/// `ModePayload:Result`) time-multiplexed into **just 2 physical SwiGLU slots (`widened_slots = 2`)**!
pub fn compile_seven_bank_phase_asid_mmu(
    cfg: &PhaseMmuCompileConfig,
    gqa: &GqaPointerLayer,
    w_u_top_basis: Option<&OrthonormalSubspace>,
    calibration_pre_mlp: &StateMatrix,
    cursor_ref_h: &[f64],
    mean_residual_norm: f64,
    mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
) -> Result<(WireCartridgeManifestJson, JointKvPhaseMmuCodebook), V2CompilerError> {
    if cfg.upstream_mlp_layer >= gqa.layer_idx {
        return Err(V2CompilerError::NonCausalLayerHop {
            rule: "compile_seven_bank_phase_asid_mmu".to_string(),
            upstream: cfg.upstream_mlp_layer,
            downstream: gqa.layer_idx,
        });
    }
    let q_sub = gqa.build_submerged_forbidden_basis(w_u_top_basis, gqa.w_v_proj.nrows())?;
    let codebook = synthesize_joint_kv_4color_codebook(
        gqa,
        &cfg.copy_heads,
        &cfg.distractor_heads,
        cursor_ref_h,
        &q_sub,
    )?;

    let mk_slot = |off: usize, dir: &[f64], scale: f64| {
        compile_dc_carrier_phase_slot(
            off,
            calibration_pre_mlp,
            mean_residual_norm,
            dir,
            cfg.gate_drive,
            scale,
        )
    };
    let manifest = pack_seven_bank_manifest(cfg, &codebook, mode_grammars, mk_slot)?;
    Ok((manifest, codebook))
}

/// Opt-in strict-carrier variant of [`compile_seven_bank_phase_asid_mmu`] certifying positive
/// `bf16` carrier margin across `pos0_pre_mlp ∪ calibration_pre_mlp` with `0` mean fallback.
#[allow(clippy::too_many_arguments)]
pub fn compile_seven_bank_phase_asid_mmu_strict(
    cfg: &PhaseMmuCompileConfig,
    gqa: &GqaPointerLayer,
    w_u_top_basis: Option<&OrthonormalSubspace>,
    pos0_pre_mlp: &StateMatrix,
    calibration_pre_mlp: &StateMatrix,
    guard_pre_mlp: Option<&StateMatrix>,
    q_protected_gate: Option<&OrthonormalSubspace>,
    cursor_ref_h: &[f64],
    mean_residual_norm: f64,
    mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
) -> Result<
    (
        WireCartridgeManifestJson,
        JointKvPhaseMmuCodebook,
        StrictCarrierCertificate,
    ),
    V2CompilerError,
> {
    if cfg.upstream_mlp_layer >= gqa.layer_idx {
        return Err(V2CompilerError::NonCausalLayerHop {
            rule: "compile_seven_bank_phase_asid_mmu_strict".to_string(),
            upstream: cfg.upstream_mlp_layer,
            downstream: gqa.layer_idx,
        });
    }
    let q_sub = gqa.build_submerged_forbidden_basis(w_u_top_basis, gqa.w_v_proj.nrows())?;
    let codebook = synthesize_joint_kv_4color_codebook(
        gqa,
        &cfg.copy_heads,
        &cfg.distractor_heads,
        cursor_ref_h,
        &q_sub,
    )?;
    let cert = solve_universal_conic_carrier(
        "seven_bank_strict_dc_carrier",
        pos0_pre_mlp,
        calibration_pre_mlp,
        guard_pre_mlp,
        q_protected_gate,
    )?;

    let mk_slot = |off: usize, dir: &[f64], scale: f64| {
        compile_strict_dc_slot(
            "seven_bank_strict_dc_slot",
            off,
            pos0_pre_mlp,
            calibration_pre_mlp,
            guard_pre_mlp,
            q_protected_gate,
            mean_residual_norm,
            dir,
            cfg.gate_drive,
            scale,
        )
        .map(|(slot, _)| slot)
    };
    let manifest = pack_seven_bank_manifest(cfg, &codebook, mode_grammars, mk_slot)?;
    Ok((manifest, codebook, cert))
}

fn pack_seven_bank_manifest<F>(
    cfg: &PhaseMmuCompileConfig,
    codebook: &JointKvPhaseMmuCodebook,
    mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    mut mk_slot: F,
) -> Result<WireCartridgeManifestJson, V2CompilerError>
where
    F: FnMut(usize, &[f64], f64) -> Result<CompiledSlotBf16, V2CompilerError>,
{
    let lk = portia_core::LayerIndex::new(cfg.upstream_mlp_layer);
    let base_m = cfg.base_intermediate_size;
    let mut banks: BTreeMap<WireBankKey, LayerMap<Vec<WireSlotEntryJson>>> = BTreeMap::new();

    let mut insert_bank =
        |bank: CartridgeBank, slots: Vec<CompiledSlotBf16>| -> Result<(), V2CompilerError> {
            let entry = WireSlotEntryJson::from_contiguous_slots(&slots, base_m)?;
            banks
                .entry(WireBankKey(bank))
                .or_default()
                .insert(lk, vec![entry]);
            Ok(())
        };

    for (seg_pol, seg_id) in [
        (
            PrefillSegmentKind::Schema,
            PhaseMmuSegment::AuthoritativeSchema,
        ),
        (
            PrefillSegmentKind::User,
            PhaseMmuSegment::UserPresupposition,
        ),
        (
            PrefillSegmentKind::ToolObs,
            PhaseMmuSegment::VerifiedObservation,
        ),
    ] {
        insert_bank(
            CartridgeBank::PrefillSegment(seg_pol),
            vec![mk_slot(
                0,
                &codebook.write_key_tags[seg_id as usize],
                cfg.write_impulse_scale,
            )?],
        )?;
    }

    for (mode, target_seg) in [
        (Mode::Read, PhaseMmuSegment::AuthoritativeSchema),
        (Mode::Result, PhaseMmuSegment::VerifiedObservation),
    ] {
        insert_bank(
            CartridgeBank::ModePlan(mode),
            vec![
                mk_slot(
                    0,
                    &codebook.write_key_tags[PhaseMmuSegment::EphemeralScratchpad as usize],
                    cfg.write_impulse_scale,
                )?,
                mk_slot(
                    1,
                    &codebook.read_query_selectors[target_seg as usize],
                    cfg.read_impulse_scale,
                )?,
            ],
        )?;
        insert_bank(
            CartridgeBank::ModePayload(mode),
            vec![mk_slot(
                0,
                &codebook.read_query_selectors[target_seg as usize],
                cfg.read_impulse_scale,
            )?],
        )?;
    }

    let manifest = WireCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: cfg.model_id.clone(),
            checkpoint_revision: None,
            capture_sha256: None,
        }),
        model_id: Some(cfg.model_id.clone()),
        checkpoint_compatibility: None,
        provenance_record: None,
        base_intermediate_size: base_m,
        widened_slots: 2,
        banks,
        permanent_static: BTreeMap::new(),
        vocab_patches: Vec::new(),
        softcapped_swiglu: None,
        mode_grammars,
        bisimulation_receipt: None,
    };
    manifest.verify_schema_integrity()?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_dc_slot_and_exact_bf16_zero_slot_enforce_pos0_and_subnormal_silence() {
        let d = 8;
        let mut x0 = vec![0.0_f64; d];
        x0[0] = -0.44 * 484.0;
        x0[1] = (1.0_f64 - 0.44 * 0.44).sqrt() * 484.0;
        let pos0 = StateMatrix::from_rows("pos0", &[x0]).expect("pos0");
        let fit = StateMatrix::from_rows(
            "fit",
            &[
                vec![123.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                vec![123.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
            ],
        )
        .expect("fit");
        let mut dir = vec![0.0_f64; d];
        dir[4] = 1.0;

        let (strict_slot, cert) = compile_strict_dc_slot(
            "strict_dc_test",
            0,
            &pos0,
            &fit,
            None,
            None,
            100.0,
            &dir,
            4.0,
            0.25,
        )
        .expect("strict dc slot");
        assert!(cert.worst_pos0_margin_bf16 > 0.0);
        let (g0, a0) = strict_slot.eval_gate_and_act(pos0.row(0));
        assert!(g0 >= 3.9 && a0 > 0.0);

        let on_st = StateMatrix::from_rows(
            "on",
            &[
                vec![10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                vec![10.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
            ],
        )
        .expect("on");
        let off_st = StateMatrix::from_rows(
            "off",
            &[
                vec![-10.0, 48.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                vec![0.0, 12.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
        )
        .expect("off");

        let zero_slot = compile_bf16_zero_slot(
            "bf16_zero_test",
            0,
            &on_st,
            &off_st,
            50.0,
            &dir,
            0.2,
            None,
            &V2SolverConfig::default(),
            ExactBf16ZeroConfig::default(),
        )
        .expect("exact bf16 zero slot");
        let (off_l2, zero_frac, max_g) = eval_deployed_bf16_swiglu_column(
            &off_st,
            &zero_slot.w_gate,
            &zero_slot.w_up,
            &zero_slot.w_down,
        )
        .expect("eval off");
        assert_eq!(off_l2, 0.0);
        assert_eq!(zero_frac, 1.0);
        assert!(max_g <= -100.0);
    }
}
