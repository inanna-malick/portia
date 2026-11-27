use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn calibrate_unembed_rows<'a, U: VocabRowSource + ?Sized>(
    unembed_weight: &U,
    unpadded_v: usize,
    d: usize,
    target_channels: &[ExoChannel],
    donor_groups: &BTreeMap<u32, Vec<ExoChannel>>,
    tint_unembed_means: &BTreeMap<ExoChannel, Vec<f64>>,
    get_unembed_row: impl Fn(u32, &'static str) -> Result<&'a [f64], InklingCompilerError>,
    h_pos_map: &BTreeMap<ExoChannel, StateMatrix>,
    h_bg: Option<&StateMatrix>,
    norm_weight: Option<&[f64]>,
    carrier_states: Option<&StateMatrix>,
    multidepth: Option<&MultiDepthVocabMetadata>,
    options: &VocabIsaCompileOptions,
) -> Result<BTreeMap<ExoChannel, Vec<f64>>, InklingCompilerError> {
    let mut unembed_rows = BTreeMap::new();
    let h_bg_mat = h_bg.expect("checked Some");
    for &ch in target_channels {
        if !h_pos_map.contains_key(&ch) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_exo_isa_vocab_patches",
                reason: format!("h_pos_by_channel missing positive states for {ch}"),
            });
        }
    }
    let mut y_pos_map: BTreeMap<ExoChannel, StateMatrix> = BTreeMap::new();
    for (&ch, hm) in h_pos_map {
        y_pos_map.insert(ch, normalize_final_states(hm, norm_weight, options.eps)?);
    }
    let y_bg_norm = normalize_final_states(h_bg_mat, norm_weight, options.eps)?;
    let patched_ids: BTreeSet<u32> = target_channels.iter().map(|c| c.token_id()).collect();
    let u_kept = build_non_cloned_unembed_faer(unembed_weight, unpadded_v, &patched_ids);

    let bg_base_max = max_base_logits_against_kept(&y_bg_norm, u_kept.as_ref());
    let min_bg_base = bg_base_max.iter().copied().fold(f64::INFINITY, f64::min);
    let bg_ceil_eff = options.bg_logit_ceiling.min(min_bg_base - 2.0) - 1.5;
    let bg_soft_ceil_cap = softcap_logit(options.bg_logit_ceiling, options.logit_softcap);
    let bg_soft_ceils: Vec<f64> = bg_base_max
        .iter()
        .map(|&bm| (softcap_logit(bm, options.logit_softcap) - 1.5).min(bg_soft_ceil_cap))
        .collect();

    let bg_subcone_mats: Vec<StateMatrix> = split_spherical_subcones(&y_bg_norm, 4, 0.85, 2)?
        .into_iter()
        .map(|idxs| slice_rows(&y_bg_norm, &idxs, "vocab_bg_subcone"))
        .collect::<Result<Vec<_>, _>>()?;

    let mut pos_floors: BTreeMap<ExoChannel, f64> = BTreeMap::new();
    for &ch in target_channels {
        let max_base = max_base_logits_against_kept(&y_pos_map[&ch], u_kept.as_ref())
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max);
        pos_floors.insert(
            ch,
            options
                .target_logit_delta
                .max(max_base + options.target_logit_delta),
        );
    }

    let mut native_ceilings: BTreeMap<ExoChannel, f64> = BTreeMap::new();
    for (&ch, y_nat) in &y_pos_map {
        if !pos_floors.contains_key(&ch) {
            let u_nat = get_unembed_row(ch.token_id(), "native_ceiling")?;
            let min_nat = (0..y_nat.nrows())
                .map(|r| dot_f64(y_nat.row(r), u_nat))
                .fold(f64::INFINITY, f64::min);
            native_ceilings.insert(ch, min_nat - (options.target_logit_delta + 3.0));
        }
    }

    let mut sem_priors: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
    if options.use_semantic_prior {
        for &ch in target_channels {
            if let Some(self_v) = tint_unembed_means.get(&ch) {
                let others: Vec<&Vec<f64>> = tint_unembed_means
                    .iter()
                    .filter(|(&k, _)| k != ch)
                    .map(|(_, v)| v)
                    .collect();
                let contrast = if others.is_empty() {
                    self_v.clone()
                } else {
                    let inv_o = 1.0 / (others.len() as f64);
                    (0..d)
                        .map(|j| self_v[j] - others.iter().map(|o| o[j]).sum::<f64>() * inv_o)
                        .collect()
                };
                sem_priors.insert(ch, contrast);
            }
        }
    }

    for &ch in target_channels {
        let mut neg_list: Vec<(&StateMatrix, f64)> =
            bg_subcone_mats.iter().map(|m| (m, bg_ceil_eff)).collect();
        for (&sib_ch, y_sib) in &y_pos_map {
            if sib_ch != ch {
                let ceil = pos_floors
                    .get(&sib_ch)
                    .map(|&pf| pf - options.target_logit_delta)
                    .or_else(|| native_ceilings.get(&sib_ch).copied())
                    .unwrap_or(options.bg_logit_ceiling);
                neg_list.push((y_sib, ceil));
            }
        }

        let don_id = ch.unembed_donor_token_id();
        let mut u_donor = get_unembed_row(don_id, "calibrated_donor")?.to_vec();
        let k_don = donor_groups[&don_id].len();
        if options.conserve_donor_mass && k_don > 1 {
            if let Some(u_don_hat) = normalize_unit_vec(&u_donor) {
                let don_mat = StateMatrix::try_new("u_donor_row", 1, d, u_donor.clone())?;
                let y_don = normalize_final_states(&don_mat, norm_weight, options.eps)?;
                let denom = dot_f64(y_don.row(0), &u_don_hat).abs().max(1e-6);
                let shift = (k_don as f64).ln() / denom;
                for j in 0..d {
                    u_donor[j] -= shift * u_don_hat[j];
                }
            }
        }

        let ch_depths =
            multidepth.and_then(|md| md.depth_buckets_by_channel.get(&ch).map(Vec::as_slice));
        let ch_groups = multidepth
            .and_then(|md| md.group_ids_by_channel.as_ref())
            .and_then(|gm| gm.get(&ch).map(Vec::as_slice));
        let drift_w = multidepth.map_or(options.depth_penalty, |md| {
            md.depth_drift_weight.max(options.depth_penalty)
        });

        let row_solved = solve_calibrated_unembed_row(
            &y_pos_map[&ch],
            &neg_list,
            &u_donor,
            pos_floors[&ch],
            sem_priors.get(&ch).map(Vec::as_slice),
            ch_depths,
            ch_groups,
            drift_w,
            3.2,
            4.5,
            2.5,
        )?;
        unembed_rows.insert(ch, row_solved);
    }

    // Compute `y_neut_cal` from `carrier_states` if supplied, or neutral Turn-1 / cursor mean
    // so all calibrated opcodes share `u_c = cos(theta_0) * y_neut_hat + sin(theta_0) * v_perp_c`
    // on $S^{d-1}(1.0)$ under exact `30 * tanh((y @ u) / 30)` softcapping:
    let y_neut_opt: Option<Vec<f64>> = if options.conserve_donor_mass || options.conserve_joint_mass
    {
        if let Some(cs) = carrier_states {
            Some(normalize_final_states(cs, norm_weight, options.eps)?.mean_row())
        } else if let Some(md) = multidepth {
            let mut turn1_sum = vec![0.0_f64; d];
            let mut turn1_cnt = 0usize;
            for &ch in target_channels {
                if let Some(buckets) = md.depth_buckets_by_channel.get(&ch) {
                    let ym = &y_pos_map[&ch];
                    for (r, &b) in buckets.iter().enumerate() {
                        if b == IsaDepthBucket::Turn1 && r < ym.nrows() {
                            let row = ym.row(r);
                            for j in 0..d {
                                turn1_sum[j] += row[j];
                            }
                            turn1_cnt += 1;
                        }
                    }
                }
            }
            if turn1_cnt > 0 {
                let inv = 1.0 / (turn1_cnt as f64);
                Some(turn1_sum.into_iter().map(|v| v * inv).collect())
            } else {
                let y_refs: Vec<&StateMatrix> = y_pos_map.values().collect();
                Some(StateMatrix::vstack("all_cursor_carrier", &y_refs)?.mean_row())
            }
        } else {
            let y_refs: Vec<&StateMatrix> = y_pos_map.values().collect();
            Some(StateMatrix::vstack("all_cursor_carrier", &y_refs)?.mean_row())
        }
    } else {
        None
    };

    if let Some(y_neut_cal) = y_neut_opt {
        let y_neut_norm = l2_norm(&y_neut_cal);
        if y_neut_norm <= 1e-8 {
            return Err(InklingCompilerError::DegenerateReadout {
                context: "compile_exo_isa_vocab_patches_multidepth::y_neut_cal",
                reason: format!(
                    "neutral carrier state norm {y_neut_norm:.3e} <= 1e-8 while donor mass conservation was requested"
                ),
            });
        }
        let mu_hat: Vec<f64> = y_neut_cal.iter().map(|&v| v / y_neut_norm).collect();
        let mut v_perp_by_ch: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
        for &ch in target_channels {
            let v_p = project_orth_unit_against_axis(&unembed_rows[&ch], &mu_hat);
            v_perp_by_ch.insert(ch, v_p);
        }

        let mut don_soft_logits = Vec::with_capacity(donor_groups.len());
        for &d_id in donor_groups.keys() {
            let u_d = get_unembed_row(d_id, "joint_donor")?;
            don_soft_logits.push(softcap_logit(
                dot_f64(&y_neut_cal, u_d),
                options.logit_softcap,
            ));
        }
        let lse_donors_soft = logsumexp_f64(&don_soft_logits);

        // Estimate reference `theta_ref` per channel so the perpendicular polish loop directly
        // enforces the true `bg_soft_ceils` requirement `(cos * c_proj + sin * perp_dot) <= z_ceil`:
        let mut ref_theta_by_ch: BTreeMap<ExoChannel, f64> = BTreeMap::new();
        if options.conserve_joint_mass {
            let target_single = lse_donors_soft - (target_channels.len() as f64).ln();
            let z_req = invert_softcap_ceiling(target_single, options.logit_softcap);
            let cos_ref = (z_req / y_neut_norm).clamp(-0.998, 0.998);
            let th = cos_ref.acos();
            for &ch in target_channels {
                ref_theta_by_ch.insert(ch, th);
            }
        } else {
            for (&don_id, g_chs) in donor_groups {
                let u_d = get_unembed_row(don_id, "group_donor")?;
                let s_don = softcap_logit(dot_f64(&y_neut_cal, u_d), options.logit_softcap);
                let target_single = s_don - (g_chs.len() as f64).ln();
                let z_req = invert_softcap_ceiling(target_single, options.logit_softcap);
                let cos_ref = (z_req / y_neut_norm).clamp(-0.998, 0.998);
                let th = cos_ref.acos();
                for &ch in g_chs {
                    ref_theta_by_ch.insert(ch, th);
                }
            }
        }

        let bg_raw_ceils: Vec<f64> = bg_soft_ceils
            .iter()
            .map(|&sc| invert_softcap_ceiling(sc, options.logit_softcap))
            .collect();
        let bg_perp_rows: Vec<(Vec<f64>, f64, f64)> = (0..y_bg_norm.nrows())
            .map(|r| {
                let yr = y_bg_norm.row(r);
                let c_proj = dot_f64(yr, &mu_hat);
                let a_r: Vec<f64> = (0..d).map(|j| yr[j] - c_proj * mu_hat[j]).collect();
                let a_sq = dot_f64(&a_r, &a_r);
                (a_r, a_sq, c_proj)
            })
            .collect();

        let project_channel_onto_bg_cap =
            |ch: ExoChannel, v_cur: &mut Vec<f64>, sweeps: usize| -> f64 {
                let th = ref_theta_by_ch[&ch];
                let cos_th = th.cos();
                let sin_th = th.sin().max(1e-4);
                let mut max_exc = 0.0_f64;
                for _ in 0..sweeps {
                    let mut changed = false;
                    for ((a_r, a_sq, c_proj), &bg_raw_ceil) in
                        bg_perp_rows.iter().zip(bg_raw_ceils.iter())
                    {
                        if *a_sq <= 1e-12 {
                            continue;
                        }
                        let a_norm = a_sq.sqrt();
                        let default_perp_ceil = -0.05 * a_norm;
                        let req_perp_ceil = ((bg_raw_ceil - 0.02) - cos_th * c_proj) / sin_th;
                        let eff_ceil = default_perp_ceil.min(req_perp_ceil);
                        if eff_ceil <= -0.995 * a_norm {
                            continue;
                        }
                        let cur_dot = dot_f64(a_r, v_cur);
                        if cur_dot > eff_ceil {
                            let step = 1.05 * (cur_dot - eff_ceil) / *a_sq;
                            for j in 0..d {
                                v_cur[j] -= step * a_r[j];
                            }
                            if l2_norm(v_cur) <= 1e-9 {
                                for j in 0..d {
                                    v_cur[j] = -a_r[j] / a_norm;
                                }
                            } else {
                                *v_cur = project_orth_unit_against_axis(v_cur, &mu_hat);
                            }
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }
                for ((a_r, a_sq, c_proj), &bg_raw_ceil) in
                    bg_perp_rows.iter().zip(bg_raw_ceils.iter())
                {
                    if *a_sq <= 1e-12 {
                        continue;
                    }
                    let default_perp_ceil = -0.05 * a_sq.sqrt();
                    let req_perp_ceil = ((bg_raw_ceil - 0.02) - cos_th * c_proj) / sin_th;
                    let eff_ceil = default_perp_ceil.min(req_perp_ceil);
                    max_exc = max_exc.max(dot_f64(a_r, v_cur) - eff_ceil);
                }
                max_exc
            };

        for &ch in target_channels {
            if let Some(vc) = v_perp_by_ch.get_mut(&ch) {
                let _ = project_channel_onto_bg_cap(ch, vc, 8);
            }
        }

        // Multi-class margin + exact spherical-cap background ceiling polish on $S^{d-1}(1.0) \cap \hat{y}_{\text{neut}}^\perp$:
        let sample_norm = l2_norm(y_pos_map[&target_channels[0]].row(0)).max(1.0);
        let margin_target = if target_channels.len() >= 2 {
            0.22 * sample_norm / (target_channels.len() as f64).sqrt()
        } else {
            0.0
        };
        for step_idx in 0..64 {
            let mut worst_def = 0.0_f64;
            let mut worst_pair: Option<(ExoChannel, ExoChannel, Vec<f64>)> = None;
            if target_channels.len() >= 2 {
                for &ch in target_channels {
                    let ym = &y_pos_map[&ch];
                    for r in 0..ym.nrows() {
                        let yr = ym.row(r);
                        let s_self = dot_f64(yr, &v_perp_by_ch[&ch]);
                        let mut best_rival = f64::NEG_INFINITY;
                        let mut rival_ch = ch;
                        for &oth in target_channels {
                            if oth != ch {
                                let s_oth = dot_f64(yr, &v_perp_by_ch[&oth]);
                                if s_oth > best_rival {
                                    best_rival = s_oth;
                                    rival_ch = oth;
                                }
                            }
                        }
                        let def = margin_target - (s_self - best_rival);
                        if def > worst_def {
                            worst_def = def;
                            worst_pair = Some((ch, rival_ch, yr.to_vec()));
                        }
                    }
                }
            }
            if worst_def <= 0.0 {
                break;
            }
            let lr = 0.16 / (1.0 + 0.03 * (step_idx as f64));
            if let Some((win_ch, riv_ch, yr)) = worst_pair {
                let y_perp = project_orth_unit_against_axis(&yr, &mu_hat);
                if let Some(vw) = v_perp_by_ch.get_mut(&win_ch) {
                    let nudged: Vec<f64> = (0..d).map(|j| vw[j] + lr * y_perp[j]).collect();
                    *vw = project_orth_unit_against_axis(&nudged, &mu_hat);
                    let _ = project_channel_onto_bg_cap(win_ch, vw, 4);
                }
                if riv_ch != win_ch {
                    if let Some(vr) = v_perp_by_ch.get_mut(&riv_ch) {
                        let nudged: Vec<f64> =
                            (0..d).map(|j| vr[j] - 0.5 * lr * y_perp[j]).collect();
                        *vr = project_orth_unit_against_axis(&nudged, &mu_hat);
                        let _ = project_channel_onto_bg_cap(riv_ch, vr, 4);
                    }
                }
            }
        }
        for &ch in target_channels {
            if let Some(vc) = v_perp_by_ch.get_mut(&ch) {
                let _ = project_channel_onto_bg_cap(ch, vc, 12);
            }
        }

        if options.conserve_joint_mass {
            let theta_0 = bisect_shared_carrier_theta0(
                &y_neut_cal,
                &mu_hat,
                y_neut_norm,
                lse_donors_soft,
                target_channels,
                &v_perp_by_ch,
                Some((&y_bg_norm, &bg_soft_ceils)),
                options.logit_softcap,
            )?;
            let (cos_t0, sin_t0) = (theta_0.cos(), theta_0.sin());
            for &ch in target_channels {
                let vp = &v_perp_by_ch[&ch];
                let spherical: Vec<f64> = (0..d)
                    .map(|j| cos_t0 * mu_hat[j] + sin_t0 * vp[j])
                    .collect();
                unembed_rows.insert(ch, project_unembed_to_unit_sphere(&spherical)?);
            }
            let emitted_soft: Vec<f64> = target_channels
                .iter()
                .map(|ch| {
                    let u_f32_rt: Vec<f64> = unembed_rows[ch]
                        .iter()
                        .map(|&v| f64::from(v as f32))
                        .collect();
                    softcap_logit(dot_f64(&y_neut_cal, &u_f32_rt), options.logit_softcap)
                })
                .collect();
            let lse_emitted = logsumexp_f64(&emitted_soft);
            if (lse_emitted - lse_donors_soft).abs() > CARRIER_MASS_CONSERVATION_TOL_NATS {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_exo_isa_vocab_patches_multidepth::joint_mass_verification",
                    reason: format!(
                        "emitted vocabulary rows failed joint donor partition-mass conservation (lse_emitted={lse_emitted:.5} vs lse_donors={lse_donors_soft:.5})"
                    ),
                });
            }
        } else {
            for (&don_id, g_chs) in donor_groups {
                let u_d = get_unembed_row(don_id, "group_donor")?;
                let s_don = softcap_logit(dot_f64(&y_neut_cal, u_d), options.logit_softcap);
                let theta_g = bisect_shared_carrier_theta0(
                    &y_neut_cal,
                    &mu_hat,
                    y_neut_norm,
                    s_don,
                    g_chs,
                    &v_perp_by_ch,
                    Some((&y_bg_norm, &bg_soft_ceils)),
                    options.logit_softcap,
                )?;
                let (cos_tg, sin_tg) = (theta_g.cos(), theta_g.sin());
                for &ch in g_chs {
                    let vp = &v_perp_by_ch[&ch];
                    let spherical: Vec<f64> = (0..d)
                        .map(|j| cos_tg * mu_hat[j] + sin_tg * vp[j])
                        .collect();
                    unembed_rows.insert(ch, project_unembed_to_unit_sphere(&spherical)?);
                }
                let grp_soft: Vec<f64> = g_chs
                    .iter()
                    .map(|ch| {
                        let u_f32_rt: Vec<f64> = unembed_rows[ch]
                            .iter()
                            .map(|&v| f64::from(v as f32))
                            .collect();
                        softcap_logit(dot_f64(&y_neut_cal, &u_f32_rt), options.logit_softcap)
                    })
                    .collect();
                let lse_grp = logsumexp_f64(&grp_soft);
                if (lse_grp - s_don).abs() > CARRIER_MASS_CONSERVATION_TOL_NATS {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "compile_exo_isa_vocab_patches_multidepth::donor_group_mass_verification",
                        reason: format!(
                            "emitted donor group {don_id} failed partition-mass conservation (lse_group={lse_grp:.5} vs s_donor={s_don:.5})"
                        ),
                    });
                }
            }
        }
    } else {
        for &ch in target_channels {
            let u_unit = project_unembed_to_unit_sphere(&unembed_rows[&ch])?;
            unembed_rows.insert(ch, u_unit);
        }
    }

    // Verify background ceiling across ALL emitted `f32`-quantized channel unembed rows (`B13.4`):
    for &ch in target_channels {
        let u_f32_rt: Vec<f64> = unembed_rows[&ch]
            .iter()
            .map(|&v| f64::from(v as f32))
            .collect();
        for (r, &bg_soft_ceil) in bg_soft_ceils.iter().enumerate() {
            let s_bg = softcap_logit(dot_f64(y_bg_norm.row(r), &u_f32_rt), options.logit_softcap);
            if s_bg > bg_soft_ceil + BG_SOFTCAP_CEILING_TOL_LOGITS {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_exo_isa_vocab_patches_multidepth::bg_ceiling_verification",
                    reason: format!(
                        "emitted unembed row for {ch} violated background logit ceiling at row {r} (soft_logit={s_bg:.4} > ceil={bg_soft_ceil:.4})"
                    ),
                });
            }
        }
    }
    Ok(unembed_rows)
}
