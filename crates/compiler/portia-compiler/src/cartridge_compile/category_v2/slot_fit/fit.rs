use super::*;

pub(in super::super) fn stack_state_matrices(
    context: &'static str,
    a: &StateMatrix,
    b: &StateMatrix,
) -> Result<StateMatrix, V2CompilerError> {
    let d = a.hidden_dim();
    if b.hidden_dim() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context,
            expected: d,
            actual: b.hidden_dim(),
        });
    }
    let mut rows = Vec::with_capacity(a.nrows() + b.nrows());
    for r in 0..a.nrows() {
        rows.push(a.row(r).to_vec());
    }
    for r in 0..b.nrows() {
        rows.push(b.row(r).to_vec());
    }
    StateMatrix::from_rows(context, &rows)
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn compile_one_category_slot_with_options(
    rule_id: &str,
    slot_offset: usize,
    pos0_mat: Option<&StateMatrix>,
    fit_mat: &StateMatrix,
    off_mat: Option<&StateMatrix>,
    guard_mat: Option<&StateMatrix>,
    dev_neg_mat: Option<&StateMatrix>,
    unit_dir: &[f64],
    write_scale: f64,
    req_exact_zero: bool,
    q_protected: Option<&OrthonormalSubspace>,
    solver_opts: &CategorySlotSolverOptions,
) -> Result<(CompiledSlotBf16, SlotPostBf16Audit), V2CompilerError> {
    let d = fit_mat.hidden_dim();
    if let Some(unnorm) = solver_opts.unnormalized_residual_norm {
        if !unnorm.is_finite() || unnorm <= 0.0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "compile_one_category_slot(unnormalized_residual_norm)",
                reason: format!("unnormalized_residual_norm must be finite and > 0.0, got {unnorm}"),
            });
        }
    }
    let eff_down_q = merge_protection_subspaces(
        d,
        q_protected,
        &[solver_opts.w_u_top_down.as_ref()],
    )?
    .map(OrthonormalSubspace::with_all_priority);

    let mut dir_proj = unit_dir.to_vec();
    if let Some(ref qp) = eff_down_q.as_ref().filter(|q| q.rank() > 0) {
        dir_proj = qp.project_out(&qp.project_out(&dir_proj));
    }
    let clean_dir = normalize_unit_vec(&dir_proj).ok_or_else(|| {
        V2CompilerError::DegenerateProjectedTarget {
            rule: rule_id.to_string(),
            norm: l2_norm(&dir_proj),
        }
    })?;

    let on_mat = match pos0_mat {
        Some(p0) => stack_state_matrices("compile_one_category_slot(pos0_union_fit)", p0, fit_mat)?,
        None => fit_mat.clone(),
    };
    let mean_on_norm = (0..on_mat.nrows())
        .map(|r| l2_norm(on_mat.row(r)))
        .sum::<f64>()
        / (on_mat.nrows().max(1) as f64);
    let effective_res_norm = solver_opts
        .unnormalized_residual_norm
        .unwrap_or(mean_on_norm)
        .max(1.0);
    // Keep output `W_U_top` strictly off the input `w_gate` cone: on `DynamicBank`, `w_gate`
    // uses explicit `q_protected_gate` (midpoint deflation) or `build_continuation_preserve_gate`
    // under `BoundedSocSlack { max_l2_leak: 0.25 }`, matching `coalesce.rs:498-499`.
    let is_dynamic_bank = matches!(
        solver_opts.mount_policy,
        portia_core::MountPolicy::DynamicBank(_)
    );
    let gate_q_protected = if is_dynamic_bank {
        solver_opts.q_protected_gate.as_ref()
    } else {
        solver_opts.q_protected_gate.as_ref().or(q_protected)
    };

    let solve_bf16_diode =
        |on_states: &StateMatrix,
         off_states: &StateMatrix,
         z_cfg: ExactBf16ZeroConfig|
         -> Result<(CompiledSlotBf16, usize), V2CompilerError> {
            let mut base_cfg = V2SolverConfig::for_mount_policy(
                solver_opts.mount_policy,
                d,
                on_states.nrows(),
                off_states.nrows(),
            );
            base_cfg.g_pos_band = base_cfg.g_pos_band.max(1.25);
            let dyn_preserve = (gate_q_protected.is_none() && is_dynamic_bank)
                .then(|| {
                    crate::solvers::conic::scale::build_continuation_preserve_gate(
                        on_states,
                        off_states,
                        (d / 8).clamp(1, 16),
                    )
                })
                .transpose()?
                .flatten();
            let cont_rank = dyn_preserve.as_ref().map_or(0, OrthonormalSubspace::rank);
            let eff_gate_q = gate_q_protected.or(dyn_preserve.as_ref());
            if !solver_opts.gate_nuisance_cov_rows.is_empty()
                && solver_opts.gate_gamma_nuisance > 0.0
            {
                base_cfg.nuisance_cov_rows = solver_opts.gate_nuisance_cov_rows.clone();
                base_cfg.gamma_nuisance = solver_opts.gate_gamma_nuisance;
            }
            let slot_opts = Bf16ZeroSlotOptions {
                min_positive_gate_margin: solver_opts.min_positive_gate_margin,
                universal_positive_w_up_carrier: solver_opts.universal_positive_w_up_carrier,
            };
            if slot_opts.min_positive_gate_margin.is_some() {
                let slot = compile_bf16_zero_slot_with_options(
                    rule_id,
                    slot_offset,
                    on_states,
                    off_states,
                    effective_res_norm,
                    &clean_dir,
                    write_scale,
                    eff_gate_q,
                    &base_cfg,
                    z_cfg,
                    slot_opts,
                )?;
                return Ok((slot, cont_rank));
            }
            match compile_bf16_zero_slot_with_options(
                rule_id,
                slot_offset,
                on_states,
                off_states,
                effective_res_norm,
                &clean_dir,
                write_scale,
                eff_gate_q,
                &base_cfg,
                z_cfg,
                slot_opts,
            ) {
                Ok(s) => Ok((s, cont_rank)),
                Err(_) => {
                    let mut wide_cone_cfg = base_cfg;
                    wide_cone_cfg.g_pos_target = 12.0;
                    wide_cone_cfg.g_pos_band = 10.5;
                    wide_cone_cfg.trust_radius = wide_cone_cfg.trust_radius.max(128.0);
                    let slot = compile_bf16_zero_slot_with_options(
                        rule_id,
                        slot_offset,
                        on_states,
                        off_states,
                        effective_res_norm,
                        &clean_dir,
                        write_scale,
                        eff_gate_q,
                        &wide_cone_cfg,
                        z_cfg,
                        slot_opts,
                    )?;
                    Ok((slot, cont_rank))
                }
            }
        };

    let (mut slot, continuation_preserve_gate_rank) = if let Some(off) = off_mat {
        let z_cfg = if req_exact_zero {
            ExactBf16ZeroConfig::default()
        } else {
            ExactBf16ZeroConfig {
                z_neg_max: -8.5,
                require_exact_bf16_zero: false,
            }
        };
        solve_bf16_diode(&on_mat, off, z_cfg)?
    } else {
        if req_exact_zero {
            return Err(V2CompilerError::InvalidConfig {
                context: "realize_native_category",
                reason: format!("`{rule_id}` sets require_exact_bf16_zero=true without off-states"),
            });
        }
        let (dc_slot, dc_cert) = compile_strict_dc_slot(
            rule_id,
            slot_offset,
            pos0_mat.unwrap_or(fit_mat),
            fit_mat,
            guard_mat,
            gate_q_protected,
            effective_res_norm,
            &clean_dir,
            4.0,
            write_scale,
        )?;
        if let Some(gm_margin) = dc_cert.min_guard_margin_bf16 {
            if !gm_margin.is_finite() || gm_margin <= 0.0 {
                return Err(V2CompilerError::CarrierInfeasible {
                    context: format!("{rule_id}(guard_states)"),
                    hull_residual_l2: 0.0,
                    min_margin: gm_margin,
                });
            }
        }
        (dc_slot, 0)
    };
    if let Some(ref qp) = eff_down_q.as_ref().filter(|q| q.rank() > 0) {
        let wd_f64: Vec<f64> = slot.w_down.iter().map(|v| v.to_f64()).collect();
        slot.w_down = crate::numerics::sod::quantize_and_polish_bf16_nullspace(
            &wd_f64,
            Some(qp),
            6,
        );
    }

    let (mut min_pos_g, mut min_pos_cos) =
        eval_deployed_bf16_positive_audit(&on_mat, &slot, &clean_dir)?;
    let mut pos_rows_checked = on_mat.nrows();
    let (max_off_l2, mut exact_zero_ok, max_off_g) = if let Some(off) = off_mat {
        let (l2, zf, mg) =
            eval_deployed_bf16_swiglu_column(off, &slot.w_gate, &slot.w_up, &slot.w_down)?;
        (
            l2,
            req_exact_zero && l2 == 0.0 && (zf - 1.0).abs() <= 1e-12,
            Some(mg),
        )
    } else {
        (0.0, false, None)
    };
    if let Some(gm) = guard_mat {
        let (g_min_g, g_min_cos) = eval_deployed_bf16_positive_audit(gm, &slot, &clean_dir)?;
        if !g_min_g.is_finite() || g_min_g < 0.5 {
            return Err(V2CompilerError::InfeasibleDiode {
                rule: rule_id.to_string(),
                status: format!("held-out positive guard_mat gate {g_min_g:.4} < 0.5"),
                min_pos_gate_bf16: g_min_g,
                req_min_pos: 0.5,
                max_neg_gate_bf16: max_off_g.unwrap_or(0.0),
                req_max_neg: if req_exact_zero {
                    ExactBf16ZeroConfig::default().z_neg_max
                } else {
                    -8.5
                },
            });
        }
        min_pos_g = min_pos_g.min(g_min_g);
        min_pos_cos = min_pos_cos.min(g_min_cos);
        pos_rows_checked += gm.nrows();
    }

    let (dev_neg_rows_checked, dev_neg_max_gate_bf16, dev_neg_max_leak_l2_bf16, dev_neg_exact_zero_fraction) =
        if let Some(dnm) = dev_neg_mat {
            if dnm.hidden_dim() != d {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "compile_one_category_slot(dev_neg_mat)",
                    expected: d,
                    actual: dnm.hidden_dim(),
                });
            }
            let (dn_l2, dn_zf, dn_mg) =
                eval_deployed_bf16_swiglu_column(dnm, &slot.w_gate, &slot.w_up, &slot.w_down)?;
            if !dn_l2.is_finite() || !dn_zf.is_finite() || !dn_mg.is_finite() {
                return Err(V2CompilerError::NonFiniteValue {
                    context: "compile_one_category_slot(dev_neg_mat)",
                });
            }
            let leak_ceiling =
                (DEFAULT_SWIGLU_LEAK_CEILING * ((d as f64) / 1024.0).sqrt().min(2.0)).max(0.05);
            if req_exact_zero {
                let dn_zero_ok = dn_l2 == 0.0 && (dn_zf - 1.0).abs() <= 1e-12;
                exact_zero_ok &= dn_zero_ok;
                if !dn_zero_ok {
                    return Err(V2CompilerError::InfeasibleDiode {
                        rule: rule_id.to_string(),
                        status: format!(
                            "held-out dev_guard negative rows violated exact bf16 zero (max_gate={dn_mg:.4}, leak_l2={dn_l2:.4e}, exact_zero_fraction={dn_zf:.4})"
                        ),
                        min_pos_gate_bf16: min_pos_g,
                        req_min_pos: 0.5,
                        max_neg_gate_bf16: dn_mg,
                        req_max_neg: ExactBf16ZeroConfig::default().z_neg_max,
                    });
                }
            } else if dn_mg > -8.5 || dn_l2 > leak_ceiling {
                return Err(V2CompilerError::InfeasibleDiode {
                    rule: rule_id.to_string(),
                    status: format!(
                        "held-out dev_guard negative rows leaked (max_gate={dn_mg:.4}, leak_l2={dn_l2:.4e}, ceiling={leak_ceiling:.4})"
                    ),
                    min_pos_gate_bf16: min_pos_g,
                    req_min_pos: 0.5,
                    max_neg_gate_bf16: dn_mg,
                    req_max_neg: -8.5,
                });
            }
            (dnm.nrows(), Some(dn_mg), Some(dn_l2), Some(dn_zf))
        } else {
            (0, None, None, None)
        };

    let post_bf16_forbidden_leak_rad = eff_down_q.as_ref().filter(|q| q.rank() > 0).map(|qp| {
        let wd_f64: Vec<f64> = slot.w_down.iter().map(|v| v.to_f64()).collect();
        let wn = l2_norm(&wd_f64).max(1e-12);
        qp.leakage_norm(&wd_f64) / wn
    });

    Ok((
        slot,
        SlotPostBf16Audit {
            pos_rows_checked,
            min_pos_gate_bf16: min_pos_g,
            min_pos_chordal_cos_bf16: min_pos_cos,
            max_off_gate_bf16: max_off_g,
            max_off_leak_l2_bf16: max_off_l2,
            dev_neg_rows_checked,
            dev_neg_max_gate_bf16,
            dev_neg_max_leak_l2_bf16,
            dev_neg_exact_zero_fraction,
            post_bf16_forbidden_leak_rad,
            post_bf16_forbidden_leak_tan: None,
            continuation_preserve_gate_rank,
            exact_zero_ok,
        },
    ))
}

fn eval_deployed_bf16_pair_positive(
    states: &StateMatrix,
    radial: &CompiledSlotBf16,
    tangential: &CompiledSlotBf16,
    target_unit_dir: &[f64],
) -> Result<(f64, f64, f64), V2CompilerError> {
    let d = states.hidden_dim();
    let mut x_bf16 = vec![bf16::ZERO; d];
    let mut delta = vec![0.0_f64; d];
    let mut min_gate = f64::INFINITY;
    let mut min_cos = f64::INFINITY;
    let mut sum_l2 = 0.0_f64;

    for r in 0..states.nrows() {
        for (j, &xj) in states.row(r).iter().enumerate() {
            x_bf16[j] = bf16::from_f64(xj);
        }
        delta.fill(0.0);
        for slot in [radial, tangential] {
            let g_sum: f32 = x_bf16
                .iter()
                .zip(&slot.w_gate)
                .map(|(&x, &w)| x.to_f32() * w.to_f32())
                .sum();
            let u_sum: f32 = x_bf16
                .iter()
                .zip(&slot.w_up)
                .map(|(&x, &w)| x.to_f32() * w.to_f32())
                .sum();
            let g = bf16::from_f32(g_sum);
            let u = bf16::from_f32(u_sum);
            let act_f32 = bf16::from_f32(eval_bf16_silu(g).to_f32() * u.to_f32()).to_f32();
            min_gate = min_gate.min(g.to_f64());
            for (j, &wd) in slot.w_down.iter().enumerate() {
                delta[j] += f64::from(bf16::from_f32(act_f32 * wd.to_f32()).to_f32());
            }
        }
        let yn = l2_norm(&delta);
        let cos_r = if yn > 1e-30 {
            (dot_f64(&delta, target_unit_dir) / yn).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        min_cos = min_cos.min(cos_r);
        sum_l2 += yn;
    }
    Ok((min_gate, min_cos, sum_l2 / (states.nrows().max(1) as f64)))
}

fn eval_deployed_bf16_pair_negative(
    states: &StateMatrix,
    radial: &CompiledSlotBf16,
    tangential: &CompiledSlotBf16,
) -> (f64, f64, f64) {
    let d = states.hidden_dim();
    let mut x_bf16 = vec![bf16::ZERO; d];
    let mut delta = vec![0.0_f64; d];
    let mut max_l2 = 0.0_f64;
    let mut exact_zero_rows = 0usize;
    let mut max_gate = f64::NEG_INFINITY;

    for r in 0..states.nrows() {
        for (j, &xj) in states.row(r).iter().enumerate() {
            x_bf16[j] = bf16::from_f64(xj);
        }
        delta.fill(0.0);
        let mut row_all_zero = true;
        for slot in [radial, tangential] {
            let g_sum: f32 = x_bf16
                .iter()
                .zip(&slot.w_gate)
                .map(|(&x, &w)| x.to_f32() * w.to_f32())
                .sum();
            let u_sum: f32 = x_bf16
                .iter()
                .zip(&slot.w_up)
                .map(|(&x, &w)| x.to_f32() * w.to_f32())
                .sum();
            let g = bf16::from_f32(g_sum);
            let u = bf16::from_f32(u_sum);
            let act_f32 = bf16::from_f32(eval_bf16_silu(g).to_f32() * u.to_f32()).to_f32();
            max_gate = max_gate.max(g.to_f64());
            for (j, &wd) in slot.w_down.iter().enumerate() {
                let yq = bf16::from_f32(act_f32 * wd.to_f32());
                if yq.to_f32() != 0.0 {
                    row_all_zero = false;
                }
                delta[j] += f64::from(yq.to_f32());
            }
        }
        let yn = l2_norm(&delta);
        if yn != 0.0 {
            row_all_zero = false;
        }
        if row_all_zero {
            exact_zero_rows += 1;
        }
        max_l2 = max_l2.max(yn);
    }
    let zf = if states.nrows() == 0 {
        1.0
    } else {
        (exact_zero_rows as f64) / (states.nrows() as f64)
    };
    (max_l2, zf, max_gate)
}

/// Construct a 2-slot `SO(d)` [`StiefelChordalFrame`] pair for a contrastive stance obligation
/// and re-audit `on_cal_mat`, `guard_mat`, `off_mat`, `dev_neg_mat`, and `post_bf16_forbidden_leak`
/// (`rad` & `tan`) directly on the **deployed 2-slot `SO(d)` pair**.
pub(in super::super) fn realize_and_audit_stance_sod_pair(
    record: &mut CompiledObligationRecord,
    q_protected: Option<&OrthonormalSubspace>,
) -> Result<(CompiledSlotBf16, CompiledSlotBf16)> {
    use crate::numerics::sod::{
        quantize_and_polish_bf16_nullspace, ChordalAngleRad, StiefelChordalFrame,
    };
    use anyhow::ensure;

    let d = record.slot.hidden_dim();
    let q_all = merge_protection_subspaces(
        d,
        q_protected,
        &[record.solver_opts.w_u_top_down.as_ref()],
    )?
    .map(OrthonormalSubspace::with_all_priority);

    let res_mat = if !record.obligation.stance_raw_residuals.is_empty() {
        StateMatrix::from_rows("stance_raw_residuals", &record.obligation.stance_raw_residuals)?
    } else {
        record.on_cal_mat.clone()
    };
    let angle = ChordalAngleRad::try_new(record.write_scale)?;
    let frame = StiefelChordalFrame::construct(
        &record.obligation.obligation_id,
        &res_mat,
        &record.conditioned_dir,
        angle,
        q_all.as_ref(),
    )?;

    let mut x_bf16 = vec![bf16::ZERO; d];
    let mut sum_act = 0.0_f64;
    for r in 0..record.on_cal_mat.nrows() {
        for (j, &xj) in record.on_cal_mat.row(r).iter().enumerate() {
            x_bf16[j] = bf16::from_f64(xj);
        }
        let g_sum: f32 = x_bf16
            .iter()
            .zip(&record.slot.w_gate)
            .map(|(&x, &w)| x.to_f32() * w.to_f32())
            .sum();
        let u_sum: f32 = x_bf16
            .iter()
            .zip(&record.slot.w_up)
            .map(|(&x, &w)| x.to_f32() * w.to_f32())
            .sum();
        let g = bf16::from_f32(g_sum);
        let u = bf16::from_f32(u_sum);
        let prod = bf16::from_f32(eval_bf16_silu(g).to_f32() * u.to_f32()).to_f64();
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

    let forb_ceiling = crate::wire::DEFAULT_POST_BF16_FORBIDDEN_LEAK_CEILING
        * ((d as f64) / 1024.0).sqrt().max(1.0);
    let (post_bf16_forbidden_leak_rad, post_bf16_forbidden_leak_tan) =
        if let Some(ref qp) = q_all.as_ref().filter(|q| q.rank() > 0) {
            let rad_f64: Vec<f64> = rad_bf16.iter().map(|b| b.to_f64()).collect();
            let tan_f64: Vec<f64> = tan_bf16.iter().map(|b| b.to_f64()).collect();
            let l_rad = qp.leakage_norm(&rad_f64);
            let l_tan = qp.leakage_norm(&tan_f64);
            if !l_rad.is_finite()
                || !l_tan.is_finite()
                || l_rad >= forb_ceiling
                || l_tan >= forb_ceiling
            {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "stance `{}` post-bf16 forbidden-subspace leak exceeded ceiling ({forb_ceiling:.6}): rad={l_rad:.6}, tan={l_tan:.6}",
                    record.obligation.obligation_id,
                ))
                .into());
            }
            (Some(l_rad), Some(l_tan))
        } else {
            (None, None)
        };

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

    let (c_theta, s_theta) = (
        (frame.effective_angle.radians().cos() - 1.0),
        frame.effective_angle.radians().sin(),
    );
    let raw_chordal: Vec<f64> = (0..d)
        .map(|i| c_theta * frame.h_radial_hat[i] + s_theta * frame.v_tangent_hat[i])
        .collect();
    let chordal_hat = normalize_unit_vec(&raw_chordal).ok_or_else(|| {
        V2CompilerError::DegenerateProjectedTarget {
            rule: record.obligation.obligation_id.clone(),
            norm: l2_norm(&raw_chordal),
        }
    })?;

    let (mut min_pos_g, mut min_pos_cos, mean_pos_firing) =
        eval_deployed_bf16_pair_positive(&record.on_cal_mat, &radial, &tangential, &chordal_hat)?;
    let mut pos_rows_checked = record.on_cal_mat.nrows();

    let leak_ceiling =
        (DEFAULT_SWIGLU_LEAK_CEILING * ((d as f64) / 1024.0).sqrt().min(2.0)).max(0.05);
    let (max_off_l2, mut exact_zero_ok, max_off_g) = if let Some(ref off) = record.off_mat {
        let (l2, zf, mg) = eval_deployed_bf16_pair_negative(off, &radial, &tangential);
        let z_ok = record.req_exact_zero && l2 == 0.0 && (zf - 1.0).abs() <= 1e-12;
        if record.req_exact_zero && !z_ok {
            return Err(V2CompilerError::InfeasibleDiode {
                rule: record.obligation.obligation_id.clone(),
                status: format!(
                    "deployed 2-slot stance off_mat violated exact bf16 zero (max_gate={mg:.4}, leak_l2={l2:.4e}, exact_zero_fraction={zf:.4})"
                ),
                min_pos_gate_bf16: min_pos_g,
                req_min_pos: 0.5,
                max_neg_gate_bf16: mg,
                req_max_neg: ExactBf16ZeroConfig::default().z_neg_max,
            }
            .into());
        } else if !record.req_exact_zero && (mg > -7.95 || l2 >= leak_ceiling) {
            return Err(V2CompilerError::InfeasibleDiode {
                rule: record.obligation.obligation_id.clone(),
                status: format!(
                    "deployed 2-slot stance off_mat leaked (max_gate={mg:.4}, leak_l2={l2:.4e}, ceiling={leak_ceiling:.4})"
                ),
                min_pos_gate_bf16: min_pos_g,
                req_min_pos: 0.5,
                max_neg_gate_bf16: mg,
                req_max_neg: -8.5,
            }
            .into());
        }
        (l2, z_ok, Some(mg))
    } else {
        (0.0, false, None)
    };

    if let Some(ref gm) = record.guard_mat {
        let (g_min_g, g_min_cos, _) =
            eval_deployed_bf16_pair_positive(gm, &radial, &tangential, &chordal_hat)?;
        if !g_min_g.is_finite() || g_min_g < 0.5 {
            return Err(V2CompilerError::InfeasibleDiode {
                rule: record.obligation.obligation_id.clone(),
                status: format!("deployed 2-slot stance guard_mat gate {g_min_g:.4} < 0.5"),
                min_pos_gate_bf16: g_min_g,
                req_min_pos: 0.5,
                max_neg_gate_bf16: max_off_g.unwrap_or(0.0),
                req_max_neg: if record.req_exact_zero {
                    ExactBf16ZeroConfig::default().z_neg_max
                } else {
                    -8.5
                },
            }
            .into());
        }
        min_pos_g = min_pos_g.min(g_min_g);
        min_pos_cos = min_pos_cos.min(g_min_cos);
        pos_rows_checked += gm.nrows();
    }

    let (
        dev_neg_rows_checked,
        dev_neg_max_gate_bf16,
        dev_neg_max_leak_l2_bf16,
        dev_neg_exact_zero_fraction,
    ) = if let Some(ref dnm) = record.dev_neg_mat {
        let (dn_l2, dn_zf, dn_mg) = eval_deployed_bf16_pair_negative(dnm, &radial, &tangential);
        if !dn_l2.is_finite() || !dn_zf.is_finite() || !dn_mg.is_finite() {
            return Err(V2CompilerError::NonFiniteValue {
                context: "realize_and_audit_stance_sod_pair(dev_neg_mat)",
            }
            .into());
        }
        if record.req_exact_zero {
            let dn_zero_ok = dn_l2 == 0.0 && (dn_zf - 1.0).abs() <= 1e-12;
            exact_zero_ok &= dn_zero_ok;
            if !dn_zero_ok {
                return Err(V2CompilerError::InfeasibleDiode {
                    rule: record.obligation.obligation_id.clone(),
                    status: format!(
                        "deployed 2-slot stance dev_guard negative rows violated exact bf16 zero (max_gate={dn_mg:.4}, leak_l2={dn_l2:.4e}, exact_zero_fraction={dn_zf:.4})"
                    ),
                    min_pos_gate_bf16: min_pos_g,
                    req_min_pos: 0.5,
                    max_neg_gate_bf16: dn_mg,
                    req_max_neg: ExactBf16ZeroConfig::default().z_neg_max,
                }
                .into());
            }
        } else if dn_mg > -8.5 || dn_l2 > leak_ceiling {
            return Err(V2CompilerError::InfeasibleDiode {
                rule: record.obligation.obligation_id.clone(),
                status: format!(
                    "deployed 2-slot stance dev_guard negative rows leaked (max_gate={dn_mg:.4}, leak_l2={dn_l2:.4e}, ceiling={leak_ceiling:.4})"
                ),
                min_pos_gate_bf16: min_pos_g,
                req_min_pos: 0.5,
                max_neg_gate_bf16: dn_mg,
                req_max_neg: -8.5,
            }
            .into());
        }
        (dnm.nrows(), Some(dn_mg), Some(dn_l2), Some(dn_zf))
    } else {
        (0, None, None, None)
    };

    record.mean_pos_firing = mean_pos_firing;
    record.audit = SlotPostBf16Audit {
        pos_rows_checked,
        min_pos_gate_bf16: min_pos_g,
        min_pos_chordal_cos_bf16: min_pos_cos,
        max_off_gate_bf16: max_off_g,
        max_off_leak_l2_bf16: max_off_l2,
        dev_neg_rows_checked,
        dev_neg_max_gate_bf16,
        dev_neg_max_leak_l2_bf16,
        dev_neg_exact_zero_fraction,
        post_bf16_forbidden_leak_rad,
        post_bf16_forbidden_leak_tan,
        continuation_preserve_gate_rank: record.audit.continuation_preserve_gate_rank,
        exact_zero_ok,
    };
    record.stance_sod_pair = Some((radial.clone(), tangential.clone()));
    Ok((radial, tangential))
}

pub(in super::super) fn summarize_dev_neg_audits(
    audits: &[SlotPostBf16Audit],
) -> Option<(f64, f64, usize)> {
    let total_rows: usize = audits.iter().map(|a| a.dev_neg_rows_checked).sum();
    if total_rows == 0 {
        return None;
    }
    let max_gate = audits
        .iter()
        .filter_map(|a| a.dev_neg_max_gate_bf16)
        .fold(f64::NEG_INFINITY, f64::max);
    let weighted_zero_rows: f64 = audits
        .iter()
        .filter_map(|a| {
            a.dev_neg_exact_zero_fraction
                .map(|zf| zf * (a.dev_neg_rows_checked as f64))
        })
        .sum();
    let exact_zero_frac = weighted_zero_rows / (total_rows as f64);
    Some((max_gate, exact_zero_frac, total_rows))
}

pub(in super::super) fn build_bisimulation_receipt(
    d: usize,
    audits: &[SlotPostBf16Audit],
    neg_rows_checked: usize,
) -> WireBisimulationReceipt {
    let post_forb_rad = audits
        .iter()
        .filter_map(|a| a.post_bf16_forbidden_leak_rad)
        .reduce(f64::max);
    let post_forb_tan = audits
        .iter()
        .filter_map(|a| a.post_bf16_forbidden_leak_tan)
        .reduce(f64::max);
    WireBisimulationReceipt {
        total_leaves_verified: audits.len(),
        positive_rows_checked: audits.iter().map(|a| a.pos_rows_checked).sum(),
        negative_rows_checked: neg_rows_checked,
        min_positive_gate_pre_silu: audits
            .iter()
            .map(|a| a.min_pos_gate_bf16)
            .fold(f64::INFINITY, f64::min),
        max_negative_gate_pre_silu: audits
            .iter()
            .flat_map(|a| [a.max_off_gate_bf16, a.dev_neg_max_gate_bf16])
            .flatten()
            .fold(f64::NEG_INFINITY, f64::max),
        max_negative_swiglu_leak_l2: audits
            .iter()
            .map(|a| a.max_off_leak_l2_bf16.max(a.dev_neg_max_leak_l2_bf16.unwrap_or(0.0)))
            .fold(0.0, f64::max),
        leak_ceiling: (DEFAULT_SWIGLU_LEAK_CEILING * ((d as f64) / 1024.0).sqrt().min(2.0))
            .max(0.05),
        min_positive_chordal_cosine: audits
            .iter()
            .map(|a| a.min_pos_chordal_cos_bf16)
            .fold(f64::INFINITY, f64::min),
        mode_decode: ModeDecodeAudit::Unchecked,
        residual_source: ResidualSource::SolverPostFitGateAndPushAudit,
        post_bf16_forbidden_leak_rad: post_forb_rad,
        post_bf16_forbidden_leak_tan: post_forb_tan,
        epistemic_bridges: Vec::new(),
        deltanet_controls: Vec::new(),
        reflex_clamps: Vec::new(),
        headwind_audits: Vec::new(),
        margin_assists: Vec::new(),
    }
}
