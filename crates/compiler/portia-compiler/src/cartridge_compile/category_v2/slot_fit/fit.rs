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
    let mut dir_proj = unit_dir.to_vec();
    if let Some(qp) = q_protected.filter(|q| q.rank() > 0) {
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
    let gate_q_protected = solver_opts.q_protected_gate.as_ref().or(q_protected);

    let solve_bf16_diode =
        |on_states: &StateMatrix, off_states: &StateMatrix, z_cfg: ExactBf16ZeroConfig| {
            let mut base_cfg = V2SolverConfig::for_mount_policy(
                solver_opts.mount_policy,
                d,
                on_states.nrows(),
                off_states.nrows(),
            );
            base_cfg.g_pos_band = base_cfg.g_pos_band.max(1.25);
            let dyn_preserve = (gate_q_protected.is_none()
                && matches!(solver_opts.mount_policy, portia_core::MountPolicy::DynamicBank(_)))
            .then(|| {
                crate::solvers::conic::scale::build_continuation_preserve_gate(
                    on_states,
                    off_states,
                    (d / 8).clamp(1, 16),
                )
            })
            .transpose()?
            .flatten();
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
                return compile_bf16_zero_slot_with_options(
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
                );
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
                Ok(s) => Ok(s),
                Err(_) => {
                    let mut wide_cone_cfg = base_cfg;
                    wide_cone_cfg.g_pos_target = 12.0;
                    wide_cone_cfg.g_pos_band = 10.5;
                    wide_cone_cfg.trust_radius = wide_cone_cfg.trust_radius.max(128.0);
                    compile_bf16_zero_slot_with_options(
                        rule_id,
                        slot_offset,
                        on_states,
                        off_states,
                        effective_res_norm,
                        &clean_dir,
                        write_scale,
                        gate_q_protected,
                        &wide_cone_cfg,
                        z_cfg,
                        slot_opts,
                    )
                }
            }
        };

    let mut slot = if let Some(off) = off_mat {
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
        dc_slot
    };
    if let Some(qp) = q_protected.filter(|q| q.rank() > 0) {
        let wd_f64: Vec<f64> = slot.w_down.iter().map(|v| v.to_f64()).collect();
        let qp_all = qp.clone().with_all_priority();
        slot.w_down = crate::numerics::sod::quantize_and_polish_bf16_nullspace(
            &wd_f64,
            Some(&qp_all),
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

    let post_bf16_forbidden_leak = q_protected.filter(|q| q.rank() > 0).map(|qp| {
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
            post_bf16_forbidden_leak,
            exact_zero_ok,
        },
    ))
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
    let post_forb = audits
        .iter()
        .filter_map(|a| a.post_bf16_forbidden_leak)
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
        post_bf16_forbidden_leak_rad: post_forb,
        post_bf16_forbidden_leak_tan: None,
        epistemic_bridges: Vec::new(),
        deltanet_controls: Vec::new(),
        reflex_clamps: Vec::new(),
        headwind_audits: Vec::new(),
        margin_assists: Vec::new(),
    }
}
