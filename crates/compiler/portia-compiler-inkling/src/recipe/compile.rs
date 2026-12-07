use super::*;

fn enforce_pass_aware_cross_loop_nullspace(
    site: LoopSiteCoord,
    wd: Vec<f64>,
    x_pos: &StateMatrix,
    dynamic_outlier_k: usize,
    post_conv_calibrated: bool,
    skeleton: Option<&HydratedInklingSkeleton>,
) -> Result<Vec<f64>, InklingCompilerError> {
    let Some(skel) = skeleton else {
        return Ok(wd);
    };
    if !site_feeds_cross_loop_messages(skel.topology, site) {
        return Ok(wd);
    }
    let d = wd.len();
    let mut outliers = merge_outlier_coords_with_empirical(x_pos, dynamic_outlier_k.clamp(1, d))?;
    let causal_q = collect_causal_downstream_queries(&skel.reader_query_bank, site, true)?;
    let q_rows: Vec<Vec<f64>> = causal_q.map_or_else(Vec::new, |qm| {
        (0..qm.nrows()).map(|r| qm.row(r).to_vec()).collect()
    });
    if post_conv_calibrated {
        let orig_norm = l2_norm(&wd);
        let mut proj = project_orthogonal_two_pass(&wd, &q_rows, &outliers, 1e-12)?;
        let proj_norm = l2_norm(&proj);
        if proj_norm <= 1e-12 {
            return Err(InklingCompilerError::DegenerateReadout {
                context: "compile_inkling_from_d1_bundle::cross_loop_nullspace",
                reason: format!(
                    "readout vanished after 104-reader (BlockAttnRes + MessageAttnRes) projection at {site}"
                ),
            });
        }
        if orig_norm > 1e-12 {
            let scale = orig_norm / proj_norm;
            for v in &mut proj {
                *v *= scale;
            }
        }
        Ok(proj)
    } else {
        let sconv = skel
            .post_mlp_sconv
            .get(&site.layer.get())
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::post_mlp_sconv",
                reason: format!("skeleton missing post_mlp_sconv for layer {}", site.layer),
            })?;
        for c in sconv.near_singular_coords(MIN_STATIC_SCONV_CURSOR_GAIN) {
            if !outliers.contains(&c) {
                outliers.push(c);
            }
        }
        let eff_delta: Vec<f64> = (0..d).map(|i| sconv.cursor_gain_at(i) * wd[i]).collect();
        let proj_delta = project_orthogonal_two_pass(&eff_delta, &q_rows, &outliers, 1e-12)?;
        if l2_norm(&proj_delta) <= 1e-12 {
            return Err(InklingCompilerError::DegenerateReadout {
                context: "compile_inkling_from_d1_bundle::cross_loop_nullspace",
                reason: format!(
                    "precompensated readout vanished after 104-reader projection at {site}"
                ),
            });
        }
        Ok((0..d)
            .map(|i| {
                let g = sconv.cursor_gain_at(i);
                if g.abs() < MIN_STATIC_SCONV_CURSOR_GAIN || outliers.contains(&i) {
                    0.0
                } else {
                    proj_delta[i] / g
                }
            })
            .collect())
    }
}

/// Compile a full-stack `Inkling-2-Mini` `WireSiteCartridgeManifestJson` directly from a `D1`
/// capture bundle (`anchors.parquet` metadata + mmap `HydratedLabStatesBundle` + optional `HydratedInklingSkeleton`):
/// - Wires `probe_h_final_channel_separability` + `compile_exo_isa_vocab_patches_multidepth` + `evaluate_exo_isa_unembed_lgo_cv` over sparse `VocabRowSource`.
/// - Wires `compute_causal_site_readout_target` / `compute_coda_l23_readout_target` (`dynamic_outlier_k = 12`).
/// - Wires `distill_counterfactual_siblings_at_k_div` + `tier2_from_counterfactual_pairs` over `EpisodeLineageKey` chains with real `emitted_token_id`s.
/// - Wires `compile_static_moe_router_row` (`&skeleton.routers`), fail-closed `evaluate_conformal_diode_repo_cv` (`pos ⊥ neg ⊥ bg`), and `simulate_surgery_against_skeleton`.
pub fn compile_inkling_from_d1_bundle(
    anchors: &[D1AnchorRecord],
    states: &HydratedLabStatesBundle,
    skeleton: Option<&HydratedInklingSkeleton>,
    options: &D1BundleCompileOptions,
) -> Result<CompiledD1BundleOutput, InklingCompilerError> {
    let partition = partition_calibration_anchors(anchors, states, skeleton, options)?;
    let D1VocabReadout {
        channel_separability,
        vocab_patches,
        vocab_isa_lgo_cv,
    } = compile_d1_vocab_readout(anchors, states, skeleton, options, &partition)?;
    let D1CalibrationPartition {
        d,
        repo_key_to_id,
        repo_ids_by_idx,
        chosen_visit,
        site_slot,
        site,
        disposition,
        pos_idxs,
        neg_idxs,
        solver_bg_idxs,
        pos_aids,
        neg_aids,
        bg_aids,
        has_disjoint_bg,
    } = partition;
    // 5. Seed placeholder readout vector; per-obligation `readout_w_down` is solved jointly over
    //    `ker(Q_causal) ∩ ker(outlier_coords(&ob.x_pos))` once each obligation's exact `x_pos` is built:
    let readout_w_down = vec![1.0_f64; d];

    let mut x_bg_data = Vec::with_capacity(bg_aids.len() * d);
    let mut bg_repo_ids = Vec::with_capacity(solver_bg_idxs.len());
    for &bi in &solver_bg_idxs {
        x_bg_data
            .extend_from_slice(states.mlp_in_row(anchors[bi].anchor_id.get() as usize, site_slot)?);
        bg_repo_ids.push(repo_ids_by_idx[bi]);
    }
    let x_bg = StateMatrix::try_new("d1_x_bg", bg_aids.len(), d, x_bg_data)?;

    let build_other_passes_for =
        |target_pos_aids: &[usize]| -> Result<Option<StateMatrix>, InklingCompilerError> {
            if !matches!(disposition, FullStackSiteDisposition::Core(_)) {
                return Ok(None);
            }
            let l_idx = site.layer.get();
            let cur_p = site.visit.get();
            let mut other_data = Vec::new();
            let mut other_cnt = 0usize;
            for p_idx in 0..3 {
                if p_idx == cur_p {
                    continue;
                }
                let other_vs = 6 + (l_idx - 6) + 12 * p_idx;
                if let Some(oslot) = states.visit_slot(other_vs) {
                    for &aid in target_pos_aids {
                        other_data.extend_from_slice(states.mlp_in_row(aid, oslot)?);
                        other_cnt += 1;
                    }
                }
            }
            if other_cnt > 0 {
                Ok(Some(StateMatrix::try_new(
                    "d1_x_pos_other_passes",
                    other_cnt,
                    d,
                    other_data,
                )?))
            } else {
                Ok(None)
            }
        };

    // 6. Counterfactual `k_div` sibling distillation & strict pre-decision guard on `OrientTrunk`/`ExoPlan` (`B13.1`):
    let cf_pairs =
        extract_counterfactual_pairs_from_d1(anchors, &repo_ids_by_idx, states, site_slot)?;
    let k_div_pairs_distilled = cf_pairs.len();
    let requires_pre_decision_only = matches!(
        options.target_bank,
        CartridgeBank::OrientTrunk | CartridgeBank::ExoPlan(_)
    );

    let mut obligations: Vec<InklingFullStackSiteObligation> = Vec::new();
    let mut readout_aids_by_ob: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();

    if requires_pre_decision_only {
        let pre_pos_idxs: Vec<usize> = pos_idxs
            .iter()
            .copied()
            .filter(|&i| is_pre_decision_anchor_kind(anchors[i].anchor_kind))
            .collect();
        let pre_neg_idxs_all: Vec<usize> = neg_idxs
            .iter()
            .copied()
            .filter(|&i| is_pre_decision_anchor_kind(anchors[i].anchor_kind))
            .collect();

        let (x_pos, pos_repo_ids, ob_pos_aids) = if !cf_pairs.is_empty() {
            let split = distill_counterfactual_siblings_at_k_div(&cf_pairs)?;
            let Some(pre_cursors) = split.pre_divergence_cursors else {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_inkling_from_d1_bundle::orient_pre_divergence",
                    reason: format!(
                        "{} requires measured pre-divergence cursor states (k <= k_div - 1); post-divergence k_div states are forbidden",
                        options.target_bank.wire_key()
                    ),
                });
            };
            if pre_pos_idxs.is_empty() {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_inkling_from_d1_bundle::orient_pre_decision_pos",
                    reason: format!(
                        "{} requires pre-decision positive anchors (found 0; post-decision KDiv/CodeFenceHinge/PostProbeDigest rows are forbidden)",
                        options.target_bank.wire_key()
                    ),
                });
            }
            let p_aids: Vec<usize> = pre_pos_idxs
                .iter()
                .map(|&i| anchors[i].anchor_id.get() as usize)
                .collect();
            (pre_cursors, split.pre_divergence_cursor_repo_ids, p_aids)
        } else {
            if pre_pos_idxs.is_empty() {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_inkling_from_d1_bundle::orient_pre_decision_pos",
                    reason: format!(
                        "{} requires pre-decision positive anchors (found 0; post-decision KDiv/CodeFenceHinge/PostProbeDigest rows are forbidden)",
                        options.target_bank.wire_key()
                    ),
                });
            }
            let mut xp_data = Vec::with_capacity(pre_pos_idxs.len() * d);
            let mut p_repos = Vec::with_capacity(pre_pos_idxs.len());
            let mut p_aids = Vec::with_capacity(pre_pos_idxs.len());
            for &pi in &pre_pos_idxs {
                let aid = anchors[pi].anchor_id.get() as usize;
                xp_data.extend_from_slice(states.mlp_in_row(aid, site_slot)?);
                p_repos.push(repo_ids_by_idx[pi]);
                p_aids.push(aid);
            }
            (
                StateMatrix::try_new("d1_orient_pre_pos", p_aids.len(), d, xp_data)?,
                p_repos,
                p_aids,
            )
        };

        // Exclude any negative pre-cursor vector that duplicates a shared-prefix `x_pos` row:
        let mut xn_data = Vec::new();
        let mut neg_repo_ids = Vec::new();
        let mut ob_neg_aids = Vec::new();
        for &ni in &pre_neg_idxs_all {
            let aid = anchors[ni].anchor_id.get() as usize;
            let cand = states.mlp_in_row(aid, site_slot)?;
            let dup_of_pos = (0..x_pos.nrows()).any(|pr| {
                x_pos
                    .row(pr)
                    .iter()
                    .zip(cand)
                    .all(|(a, b)| (a - b).abs() <= 1e-6)
            });
            if dup_of_pos {
                continue;
            }
            xn_data.extend_from_slice(cand);
            neg_repo_ids.push(repo_ids_by_idx[ni]);
            ob_neg_aids.push(aid);
        }
        if ob_neg_aids.is_empty() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::orient_pre_decision_neg",
                reason: format!(
                    "{} requires pre-decision negative anchors distinct from x_pos (found 0; post-divergence k_div states are forbidden)",
                    options.target_bank.wire_key()
                ),
            });
        }
        let x_neg = StateMatrix::try_new("d1_orient_pre_neg", ob_neg_aids.len(), d, xn_data)?;
        let x_pos_other_passes = build_other_passes_for(&ob_pos_aids)?;

        obligations.push(InklingFullStackSiteObligation {
            obligation_id: format!(
                "d1_{}_v{}",
                options.target_bank.wire_key().replace(':', "_"),
                chosen_visit.get()
            ),
            bank: options.target_bank,
            site,
            disposition,
            diode: DiodeTargets::default(),
            x_pos,
            x_neg,
            x_bg: x_bg.clone(),
            x_pos_other_passes,
            pos_group_ids: Some(pos_repo_ids),
            neg_group_ids: Some(neg_repo_ids),
            bg_group_ids: has_disjoint_bg.then(|| bg_repo_ids.clone()),
            pair_midpoints: None,
            readout_w_down: readout_w_down.clone(),
            dynamic_outlier_k: Some(options.dynamic_outlier_k),
            post_conv_calibrated: options.post_conv_calibrated,
        });
        readout_aids_by_ob.push((ob_pos_aids, ob_neg_aids));
    } else if !cf_pairs.is_empty() {
        let x_pos_other_passes = build_other_passes_for(&pos_aids)?;
        if let CartridgeBank::ExoPayload(ch) = options.target_bank {
            let mut built = InklingFullStackSiteObligation::tier2_from_counterfactual_pairs(
                ch,
                &cf_pairs,
                site,
                disposition,
                readout_w_down.clone(),
                x_bg.clone(),
                None,
                Some(options.dynamic_outlier_k),
                options.post_conv_calibrated,
            )?;
            for ob in &mut built {
                if let Some(ref x_other) = x_pos_other_passes {
                    ob.x_pos_other_passes = Some(x_other.clone());
                }
                if has_disjoint_bg {
                    ob.bg_group_ids = Some(bg_repo_ids.clone());
                }
                readout_aids_by_ob.push((pos_aids.clone(), neg_aids.clone()));
            }
            obligations.extend(built);
        } else {
            let split = distill_counterfactual_siblings_at_k_div(&cf_pairs)?;
            obligations.push(InklingFullStackSiteObligation {
                obligation_id: format!(
                    "d1_{}_v{}",
                    options.target_bank.wire_key().replace(':', "_"),
                    chosen_visit.get()
                ),
                bank: options.target_bank,
                site,
                disposition,
                diode: DiodeTargets::default(),
                x_pos: split.post_divergence_pass,
                x_neg: split.post_divergence_fail,
                x_bg: x_bg.clone(),
                x_pos_other_passes,
                pos_group_ids: Some(split.post_pass_repo_ids),
                neg_group_ids: Some(split.post_fail_repo_ids),
                bg_group_ids: has_disjoint_bg.then(|| bg_repo_ids.clone()),
                pair_midpoints: Some(split.pair_midpoints),
                readout_w_down: readout_w_down.clone(),
                dynamic_outlier_k: Some(options.dynamic_outlier_k),
                post_conv_calibrated: options.post_conv_calibrated,
            });
            readout_aids_by_ob.push((pos_aids.clone(), neg_aids.clone()));
        }
    } else {
        let x_pos_other_passes = build_other_passes_for(&pos_aids)?;
        let mut xp_data = Vec::with_capacity(pos_aids.len() * d);
        let mut pos_repo_ids = Vec::with_capacity(pos_idxs.len());
        for &pi in &pos_idxs {
            xp_data.extend_from_slice(
                states.mlp_in_row(anchors[pi].anchor_id.get() as usize, site_slot)?,
            );
            pos_repo_ids.push(repo_ids_by_idx[pi]);
        }
        let mut xn_data = Vec::with_capacity(neg_aids.len() * d);
        let mut neg_repo_ids = Vec::with_capacity(neg_idxs.len());
        for &ni in &neg_idxs {
            xn_data.extend_from_slice(
                states.mlp_in_row(anchors[ni].anchor_id.get() as usize, site_slot)?,
            );
            neg_repo_ids.push(repo_ids_by_idx[ni]);
        }
        let x_pos = StateMatrix::try_new("d1_x_pos", pos_aids.len(), d, xp_data)?;
        let x_neg = StateMatrix::try_new("d1_x_neg", neg_aids.len(), d, xn_data)?;
        obligations.push(InklingFullStackSiteObligation {
            obligation_id: format!(
                "d1_{}_v{}",
                options.target_bank.wire_key().replace(':', "_"),
                chosen_visit.get()
            ),
            bank: options.target_bank,
            site,
            disposition,
            diode: DiodeTargets::default(),
            x_pos,
            x_neg,
            x_bg: x_bg.clone(),
            x_pos_other_passes,
            pos_group_ids: Some(pos_repo_ids),
            neg_group_ids: Some(neg_repo_ids),
            bg_group_ids: has_disjoint_bg.then(|| bg_repo_ids.clone()),
            pair_midpoints: None,
            readout_w_down: readout_w_down.clone(),
            dynamic_outlier_k: Some(options.dynamic_outlier_k),
            post_conv_calibrated: options.post_conv_calibrated,
        });
        readout_aids_by_ob.push((pos_aids.clone(), neg_aids.clone()));
    }

    let mut readout_certificate: Option<D1ReadoutCertificate> = None;
    for (ob, (ob_p_aids, ob_n_aids)) in obligations.iter_mut().zip(readout_aids_by_ob.iter()) {
        let (wd, cert) = compute_d1_obligation_readout_w_down(
            ob.site,
            ob_p_aids,
            ob_n_aids,
            states,
            site_slot,
            skeleton,
            Some(&ob.x_pos),
            options.dynamic_outlier_k,
            options.target_logit_delta,
            ob.post_conv_calibrated,
            options.allow_unverified_gate1,
        )?;
        ob.readout_w_down = enforce_pass_aware_cross_loop_nullspace(
            ob.site,
            wd,
            &ob.x_pos,
            options.dynamic_outlier_k,
            ob.post_conv_calibrated,
            skeleton,
        )?;
        if readout_certificate.is_none() || !cert.is_measured_final_reader() {
            readout_certificate = Some(cert);
        }
    }

    if options.compile_role_obligations {
        for stance in [
            ExoRoleStance::Coordinator,
            ExoRoleStance::SpecTester,
            ExoRoleStance::Implementer,
            ExoRoleStance::Reviewer,
        ] {
            if options.target_bank == CartridgeBank::ExoRole(stance) {
                continue;
            }
            let st_pos: Vec<usize> = pos_idxs
                .iter()
                .copied()
                .filter(|&i| anchors[i].parsed_role_stance() == Some(stance))
                .collect();
            let st_neg: Vec<usize> = neg_idxs
                .iter()
                .copied()
                .filter(|&i| anchors[i].parsed_role_stance() == Some(stance))
                .collect();
            if st_pos.is_empty() || st_neg.is_empty() {
                continue;
            }
            let st_pos_aids: Vec<usize> = st_pos
                .iter()
                .map(|&i| anchors[i].anchor_id.get() as usize)
                .collect();
            let st_neg_aids: Vec<usize> = st_neg
                .iter()
                .map(|&i| anchors[i].anchor_id.get() as usize)
                .collect();
            let mut sp_d = Vec::with_capacity(st_pos.len() * d);
            let mut sp_g = Vec::with_capacity(st_pos.len());
            for &pi in &st_pos {
                sp_d.extend_from_slice(
                    states.mlp_in_row(anchors[pi].anchor_id.get() as usize, site_slot)?,
                );
                sp_g.push(repo_ids_by_idx[pi]);
            }
            let mut sn_d = Vec::with_capacity(st_neg.len() * d);
            let mut sn_g = Vec::with_capacity(st_neg.len());
            for &ni in &st_neg {
                sn_d.extend_from_slice(
                    states.mlp_in_row(anchors[ni].anchor_id.get() as usize, site_slot)?,
                );
                sn_g.push(repo_ids_by_idx[ni]);
            }
            let role_xp = StateMatrix::try_new("d1_role_pos", st_pos.len(), d, sp_d)?;
            let (st_w_down, st_cert) = compute_d1_obligation_readout_w_down(
                site,
                &st_pos_aids,
                &st_neg_aids,
                states,
                site_slot,
                skeleton,
                Some(&role_xp),
                options.dynamic_outlier_k,
                options.target_logit_delta,
                options.post_conv_calibrated,
                options.allow_unverified_gate1,
            )?;
            if readout_certificate.is_none() || !st_cert.is_measured_final_reader() {
                readout_certificate = Some(st_cert);
            }
            let st_w_down = enforce_pass_aware_cross_loop_nullspace(
                site,
                st_w_down,
                &role_xp,
                options.dynamic_outlier_k,
                options.post_conv_calibrated,
                skeleton,
            )?;
            let mut role_ob = InklingFullStackSiteObligation::role_slot(
                stance,
                site,
                disposition,
                role_xp,
                StateMatrix::try_new("d1_role_neg", st_neg.len(), d, sn_d)?,
                x_bg.clone(),
                None,
                Some(sp_g),
                st_w_down,
                Some(options.dynamic_outlier_k),
                options.post_conv_calibrated,
            );
            role_ob.neg_group_ids = Some(sn_g);
            role_ob.bg_group_ids = has_disjoint_bg.then(|| bg_repo_ids.clone());
            obligations.push(role_ob);
        }
    }

    let final_readout_certificate =
        readout_certificate.unwrap_or(D1ReadoutCertificate::SiteResidualNoSkeleton);

    // 7. Leave-Repo-Out Vovk `(n + 1)` conformal CV across obligations with >= 2 disjoint repos (`pos ⊥ neg ⊥ bg`),
    //    evaluating the exact effective negative bank (`xn_eff` including `x_pos_other_passes`) and in-fold `pair_midpoints`:
    let mut conformal_reports = BTreeMap::new();
    if has_disjoint_bg {
        for ob in &obligations {
            if let (Some(ref p_repos), Some(ref n_repos), Some(ref b_repos)) =
                (&ob.pos_group_ids, &ob.neg_group_ids, &ob.bg_group_ids)
            {
                if p_repos.len() == ob.x_pos.nrows()
                    && n_repos.len() == ob.x_neg.nrows()
                    && b_repos.len() == ob.x_bg.nrows()
                {
                    let (xn_cv, n_repos_cv) = if let (Some(_), Some(ref x_other)) =
                        (ob.disposition.pass_filter(ob.site), &ob.x_pos_other_passes)
                    {
                        if !p_repos.is_empty() && x_other.nrows().is_multiple_of(p_repos.len()) {
                            let merged_xn = StateMatrix::vstack(
                                "conformal_cv_xn_with_other_passes",
                                &[&ob.x_neg, x_other],
                            )?;
                            let mut merged_nr = n_repos.clone();
                            for _ in 0..(x_other.nrows() / p_repos.len()) {
                                merged_nr.extend_from_slice(p_repos);
                            }
                            (merged_xn, merged_nr)
                        } else {
                            (ob.x_neg.clone(), n_repos.clone())
                        }
                    } else {
                        (ob.x_neg.clone(), n_repos.clone())
                    };
                    if can_run_leave_repo_out_cv(p_repos, &n_repos_cv, b_repos) {
                        let pm_opt = ob
                            .pair_midpoints
                            .as_ref()
                            .filter(|pm| pm.nrows() == p_repos.len() && p_repos == n_repos);
                        let pm_repos_opt = pm_opt.map(|_| p_repos.as_slice());
                        let rep = evaluate_conformal_diode_repo_cv_with_midpoints(
                            &ob.x_pos,
                            p_repos,
                            &xn_cv,
                            &n_repos_cv,
                            &ob.x_bg,
                            b_repos,
                            pm_opt,
                            pm_repos_opt,
                            &ob.diode,
                            options.conformal_alpha,
                        )?;
                        conformal_reports.insert(ob.obligation_id.clone(), rep);
                    }
                }
            }
        }
    }

    let conformal_passed_count = conformal_reports
        .values()
        .filter(|r| r.gate1_conformal_passed)
        .count();
    let conformal_failed_count = obligations.len().saturating_sub(conformal_passed_count);

    if !options.allow_unverified_gate1 {
        if repo_key_to_id.len() < 2 || conformal_reports.len() < obligations.len() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::conformal_gate1",
                reason: format!(
                    "Gate-1 Leave-Repo-Out conformal verification requires >= 2 disjoint repositories across pos/neg/bg for all {} obligations (evaluated {}, distinct_repos={}); pass --allow-unverified-gate1 only for smoke tests",
                    obligations.len(),
                    conformal_reports.len(),
                    repo_key_to_id.len()
                ),
            });
        }
        for (ob_id, rep) in &conformal_reports {
            if !rep.gate1_conformal_passed {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_inkling_from_d1_bundle::conformal_gate1",
                    reason: format!(
                        "obligation {ob_id:?} failed Gate-1 Leave-Repo-Out conformal calibration (certified_fpr_bound={:.4}, alpha={:.4}, oof_pos_tpr={:.4}, min_margin={:.4}, n_bg={}); pass --allow-unverified-gate1 only for smoke tests",
                        rep.pooled_conformal.certified_fpr_bound,
                        rep.alpha,
                        rep.out_of_fold_pos_tpr,
                        rep.min_out_of_fold_pos_margin,
                        rep.pooled_conformal.n_bg
                    ),
                });
            }
        }
    }

    // 8. Compile full-stack manifest with `&skeleton.routers` (`compile_static_moe_router_row`):
    let (moe_inter, model_id) = match skeleton {
        Some(skel) => (
            skel.config.moe_intermediate_size,
            skel.config.model_id.clone(),
        ),
        None => (
            if d == INKLING_HIDDEN_SIZE {
                INKLING_MOE_INTERMEDIATE_SIZE
            } else {
                (d / 2).max(1)
            },
            INKLING_2_MINI_MODEL_ID.to_string(),
        ),
    };
    let mut recipe = InklingFullStackExoRecipe::new(d, moe_inter, obligations.clone());
    recipe.model_id = model_id;
    recipe.capture_sha256 = options.capture_sha256.clone();
    recipe.allow_unverified_gate1 = options.allow_unverified_gate1;
    let compiled = compile_inkling_full_stack_exo_manifest(
        &recipe,
        vocab_patches,
        skeleton.map(|s| &s.routers),
    )?;

    let deployed_slots_passed_count = compiled
        .slot_bundles
        .values()
        .filter(|b| b.diagnostics.deployed_slot_passed && b.diagnostics.gate1_passed)
        .count();
    let deployed_slots_failed_count = compiled
        .slot_bundles
        .len()
        .saturating_sub(deployed_slots_passed_count);

    if !options.allow_unverified_gate1 && deployed_slots_failed_count > 0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_from_d1_bundle::deployed_slot_gate",
            reason: format!(
                "{deployed_slots_failed_count} of {} compiled slot bundles failed deployed-slot / Gate-1 checks",
                compiled.slot_bundles.len()
            ),
        });
    }

    // 9. Verify causal reader nullspace, ShortConv precomp, and Top-8 router margins against skeleton:
    let skeleton_simulation = if let Some(skel) = skeleton {
        if !compiled.manifest.banks.is_empty() {
            let mut sim_spec =
                SkeletonSurgerySpec::from_wire_site_manifest(&compiled.manifest, 1e-5)?;
            for item in &mut sim_spec.sites {
                if let Some(ob) = obligations
                    .iter()
                    .find(|o| o.site == item.site && item.label.starts_with(o.bank.wire_key()))
                {
                    item.x_pos_rows = Some(
                        (0..ob.x_pos.nrows())
                            .map(|r| ob.x_pos.row(r).to_vec())
                            .collect(),
                    );
                    item.x_bg_rows = Some(
                        (0..ob.x_bg.nrows())
                            .map(|r| ob.x_bg.row(r).to_vec())
                            .collect(),
                    );
                }
            }
            let sim_report = simulate_surgery_against_skeleton(skel, &sim_spec)?;
            if !sim_report.passed {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_inkling_from_d1_bundle::simulate_surgery_against_skeleton",
                    reason: format!(
                        "compiled D1 manifest failed skeleton surgery audit (max_causal_reader_abs_cos={:.3e}, max_outlier={:.3e})",
                        sim_report.max_causal_reader_abs_cos, sim_report.max_outlier_coord_abs
                    ),
                });
            }
            Some(sim_report)
        } else {
            None
        }
    } else {
        None
    };

    let gate1_certified = !options.allow_unverified_gate1
        && final_readout_certificate.is_measured_final_reader()
        && conformal_failed_count == 0
        && conformal_passed_count == compiled.slot_bundles.len()
        && deployed_slots_failed_count == 0
        && skeleton_simulation.as_ref().is_none_or(|s| s.passed);

    Ok(CompiledD1BundleOutput {
        manifest: compiled.manifest,
        slot_bundles: compiled.slot_bundles,
        channel_separability,
        vocab_isa_lgo_cv,
        conformal_reports,
        conformal_passed_count,
        conformal_failed_count,
        deployed_slots_passed_count,
        deployed_slots_failed_count,
        readout_certificate: final_readout_certificate,
        gate1_certified,
        skeleton_simulation,
        k_div_pairs_distilled,
    })
}
