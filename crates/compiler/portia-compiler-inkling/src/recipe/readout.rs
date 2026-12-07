use super::*;

fn resolve_anchor_h_final_row(
    states: &HydratedLabStatesBundle,
    anchor_id: usize,
) -> Result<&[f64], InklingCompilerError> {
    states
        .h_final_row(anchor_id)?
        .ok_or_else(|| InklingCompilerError::InvalidSpec {
            context: "resolve_anchor_h_final_row",
            reason: format!(
                "Gate-1 certified compile requires measured h_final, but anchor_id={anchor_id} lacks measured h_final (h_final_present=false); refusing to substitute Visit-47 or site-local residual (pass --allow-unverified-gate1 only for uncertified smoke exploration)"
            ),
        })
}

fn resolve_anchor_final_input_alpha47(
    states: &HydratedLabStatesBundle,
    anchor_id: usize,
) -> Result<f64, InklingCompilerError> {
    let row = states
        .final_input_alpha_row(anchor_id)?
        .ok_or_else(|| InklingCompilerError::InvalidSpec {
            context: "resolve_anchor_final_input_alpha47",
            reason: format!(
                "Gate-1 certified compile requires measured per-anchor final_input_alpha, but anchor_id={anchor_id} lacks measured final_input_alpha (final_input_alpha_present=false; pass --allow-unverified-gate1 only for uncertified smoke exploration)"
            ),
        })?;
    let alpha_fin = row.last().copied().unwrap_or(0.0);
    if !alpha_fin.is_finite() || alpha_fin <= 0.0 || alpha_fin > 1.0 + 1e-4 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "resolve_anchor_final_input_alpha47",
            reason: format!(
                "anchor_id={anchor_id} has invalid measured final_input_alpha={alpha_fin} (expected finite in (0, 1])"
            ),
        });
    }
    Ok(alpha_fin.min(1.0))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_d1_obligation_readout_w_down(
    site: LoopSiteCoord,
    pos_ids: &[usize],
    neg_ids: &[usize],
    states: &HydratedLabStatesBundle,
    site_slot: usize,
    skeleton: Option<&HydratedInklingSkeleton>,
    x_pos_for_outliers: Option<&StateMatrix>,
    dynamic_outlier_k: usize,
    target_logit_delta: f64,
    post_conv_calibrated: bool,
    allow_analytical_estimate: bool,
) -> Result<(Vec<f64>, D1ReadoutCertificate), InklingCompilerError> {
    let d = states.hidden_size;
    let owned_cal_mat = if x_pos_for_outliers.is_none() {
        let mut cal_rows = Vec::with_capacity((pos_ids.len() + neg_ids.len()) * d);
        for &aid in pos_ids.iter().chain(neg_ids.iter()) {
            cal_rows.extend_from_slice(states.mlp_in_row(aid, site_slot)?);
        }
        Some(StateMatrix::try_new(
            "d1_cal_states",
            pos_ids.len() + neg_ids.len(),
            d,
            cal_rows,
        )?)
    } else {
        None
    };
    let cal_mat = x_pos_for_outliers.unwrap_or_else(|| owned_cal_mat.as_ref().expect("built"));
    let k_eff = dynamic_outlier_k.clamp(1, d);
    let mut outlier_coords = merge_outlier_coords_with_empirical(cal_mat, k_eff)?;

    let mut v_pos_mean = vec![0.0_f64; d];
    let mut v_neg_mean = vec![0.0_f64; d];
    for &aid in pos_ids {
        let rp = states.resid_post_row(aid, site_slot)?;
        for j in 0..d {
            v_pos_mean[j] += rp[j] / (pos_ids.len() as f64);
        }
    }
    for &aid in neg_ids {
        let rn = states.resid_post_row(aid, site_slot)?;
        for j in 0..d {
            v_neg_mean[j] += rn[j] / (neg_ids.len() as f64);
        }
    }

    if let Some(skel) = skeleton {
        let layer_idx = site.layer.get();
        let sconv = skel.post_mlp_sconv.get(&layer_idx).ok_or_else(|| {
            InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::post_mlp_sconv",
                reason: format!("skeleton missing post_mlp_sconv for layer {layer_idx}"),
            }
        })?;

        let mut measured_err: Option<InklingCompilerError> = None;
        let mut h_fin_pos = vec![0.0_f64; d];
        let mut h_fin_neg = vec![0.0_f64; d];
        let mut alpha_sum = 0.0_f64;
        let mut alpha_min = f64::INFINITY;

        for &aid in pos_ids {
            match (
                resolve_anchor_h_final_row(states, aid),
                resolve_anchor_final_input_alpha47(states, aid),
            ) {
                (Ok(hf), Ok(a_fin)) => {
                    for j in 0..d {
                        h_fin_pos[j] += hf[j] / (pos_ids.len() as f64);
                    }
                    alpha_sum += a_fin;
                    alpha_min = alpha_min.min(a_fin);
                }
                (Err(e), _) | (_, Err(e)) => {
                    measured_err = Some(e);
                    break;
                }
            }
        }
        if measured_err.is_none() {
            for &aid in neg_ids {
                match (
                    resolve_anchor_h_final_row(states, aid),
                    resolve_anchor_final_input_alpha47(states, aid),
                ) {
                    (Ok(hf), Ok(a_fin)) => {
                        for j in 0..d {
                            h_fin_neg[j] += hf[j] / (neg_ids.len() as f64);
                        }
                        alpha_min = alpha_min.min(a_fin);
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        measured_err = Some(e);
                        break;
                    }
                }
            }
        }

        if let Some(err) = measured_err {
            if !allow_analytical_estimate {
                return Err(err);
            }
            // Explicit uncertified analytical site-local contrast projected into `ker(Q_causal) ∩ ker(outliers)`
            // (never flooring 0.10 / 0.5 as a measured Coda readout!).
            let causal_q =
                collect_causal_downstream_queries(&skel.reader_query_bank, site, false)?;
            if !post_conv_calibrated {
                for c in sconv.near_singular_coords(MIN_STATIC_SCONV_CURSOR_GAIN) {
                    if !outlier_coords.contains(&c) {
                        outlier_coords.push(c);
                    }
                }
            }
            let prot_rows: Vec<Vec<f64>> = causal_q.map_or_else(Vec::new, |qm| {
                (0..qm.nrows()).map(|r| qm.row(r).to_vec()).collect()
            });
            let raw_diff: Vec<f64> = v_pos_mean
                .iter()
                .zip(&v_neg_mean)
                .map(|(a, b)| a - b)
                .collect();
            let mut proj =
                project_orthogonal_two_pass(&raw_diff, &prot_rows, &outlier_coords, 1e-12)?;
            let nrm = l2_norm(&proj);
            if nrm <= 1e-12 {
                return Err(InklingCompilerError::DegenerateReadout {
                    context: "compile_inkling_from_d1_bundle::analytical_site_estimate",
                    reason: format!(
                        "zero site-local residual contrast after causal-query and outlier projection at site {site}"
                    ),
                });
            }
            let scale = target_logit_delta / (nrm * (d as f64).sqrt().max(1.0));
            for x in &mut proj {
                *x *= scale;
            }
            if !post_conv_calibrated {
                for (i, val) in proj.iter_mut().enumerate() {
                    let g = sconv.cursor_gain_at(i);
                    if g.abs() < MIN_STATIC_SCONV_CURSOR_GAIN {
                        *val = 0.0;
                    } else {
                        *val /= g;
                    }
                }
            }
            for &c in &outlier_coords {
                if c < d {
                    proj[c] = 0.0;
                }
            }
            return Ok((
                proj,
                D1ReadoutCertificate::AnalyticalSiteEstimate {
                    reason: err.to_string(),
                },
            ));
        }

        let alpha_fin = alpha_sum / (pos_ids.len() as f64);
        let cert = D1ReadoutCertificate::MeasuredFinalReader {
            pos_h_final_count: pos_ids.len(),
            neg_h_final_count: neg_ids.len(),
            mean_final_input_alpha: alpha_fin,
            min_final_input_alpha: alpha_min,
        };

        let norm_w = &skel.final_norm_weight;
        let y_pos = weighted_rms_norm(&h_fin_pos, norm_w, INKLING_RMS_EPS)?;
        let y_neg = weighted_rms_norm(&h_fin_neg, norm_w, INKLING_RMS_EPS)?;
        let diff: Vec<f64> = y_pos
            .iter()
            .zip(&y_neg)
            .map(|(&yp, &yn)| yp - yn)
            .collect();
        if l2_norm(&diff) <= 1e-12 {
            return Err(InklingCompilerError::DegenerateReadout {
                context: "compile_inkling_from_d1_bundle::readout",
                reason: format!("zero positive/negative h_final contrast at site {site}"),
            });
        }
        let u_pos = project_unembed_to_unit_sphere(&diff)?;
        let u_neg_vec: Vec<f64> = u_pos.iter().map(|&v| -v).collect();
        let u_negs = StateMatrix::try_new("d1_u_negs", 1, d, u_neg_vec)?;
        let raw_pos = dot_f64(&y_pos, &u_pos);
        let raw_neg = -raw_pos;

        if !post_conv_calibrated {
            let target = compute_causal_site_readout_target(
                site,
                &skel.reader_query_bank,
                cal_mat,
                k_eff,
                &v_pos_mean,
                &h_fin_pos,
                alpha_fin,
                norm_w,
                &u_pos,
                &u_negs,
                raw_pos,
                &[raw_neg],
                sconv,
                target_logit_delta,
            )?;
            return Ok((target.w_down, cert));
        }

        let causal_q = collect_causal_downstream_queries(&skel.reader_query_bank, site, false)?;
        for c in sconv.near_singular_coords(MIN_STATIC_SCONV_CURSOR_GAIN) {
            if !outlier_coords.contains(&c) {
                outlier_coords.push(c);
            }
        }
        let coda_opts = CodaReadoutOptions {
            target_logit_delta,
            outlier_coords,
            precompensate_sconv: false,
            ..CodaReadoutOptions::default()
        };
        let target = compute_coda_l23_readout_target(
            &v_pos_mean,
            &h_fin_pos,
            alpha_fin,
            norm_w,
            &u_pos,
            &u_negs,
            raw_pos,
            &[raw_neg],
            sconv,
            causal_q.as_ref(),
            &coda_opts,
        )?;
        Ok((target.w_down, cert))
    } else {
        if !allow_analytical_estimate {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::missing_skeleton",
                reason: "certified Gate-1 D1 compilation requires HydratedInklingSkeleton and measured h_final + final_input_alpha; pass --allow-unverified-gate1 only for smoke tests".to_string(),
            });
        }
        let mut raw_diff: Vec<f64> = v_pos_mean
            .iter()
            .zip(&v_neg_mean)
            .map(|(a, b)| a - b)
            .collect();
        for &c in &outlier_coords {
            if c < d {
                raw_diff[c] = 0.0;
            }
        }
        let nrm = l2_norm(&raw_diff);
        if nrm <= 1e-12 {
            return Err(InklingCompilerError::DegenerateReadout {
                context: "compile_inkling_from_d1_bundle::fallback_readout",
                reason: format!("zero residual contrast after outlier guard at site {site}"),
            });
        }
        let scale = target_logit_delta / (nrm * (d as f64).sqrt().max(1.0));
        Ok((
            raw_diff.into_iter().map(|v| v * scale).collect(),
            D1ReadoutCertificate::SiteResidualNoSkeleton,
        ))
    }
}

pub(super) const fn is_pre_decision_anchor_kind(kind: D1AnchorKind) -> bool {
    matches!(
        kind,
        D1AnchorKind::KDivPreCursor
            | D1AnchorKind::OpcodeCursor
            | D1AnchorKind::Hinge(
                ExoAnchorKind::TurnOpenThink
                    | ExoAnchorKind::CotMidRealization
                    | ExoAnchorKind::CotEndHandoff
                    | ExoAnchorKind::CommandHead
                    | ExoAnchorKind::SubcommandHead
            )
    )
}

fn resolve_measured_anchor_token_id(a: &D1AnchorRecord) -> Option<u32> {
    a.emitted_token_id
        .map(TokenId::get)
        .or_else(|| a.parsed_channel().map(ExoChannel::token_id))
}

const fn k_div_kind_sort_rank(kind: D1AnchorKind) -> u8 {
    match kind {
        D1AnchorKind::KDivPreCursor => 0,
        D1AnchorKind::Hinge(_) | D1AnchorKind::OpcodeCursor => 1,
        D1AnchorKind::KDiv => 2,
    }
}

pub(super) fn extract_counterfactual_pairs_from_d1(
    anchors: &[D1AnchorRecord],
    repo_ids_by_anchor: &[usize],
    states: &HydratedLabStatesBundle,
    site_slot: usize,
) -> Result<Vec<CounterfactualSiblingPair>, InklingCompilerError> {
    let d = states.hidden_size;
    let mut anchor_idx_by_id: BTreeMap<AnchorId, usize> = BTreeMap::new();
    for (idx, a) in anchors.iter().enumerate() {
        anchor_idx_by_id.insert(a.anchor_id, idx);
    }

    let mut chains_by_key: BTreeMap<EpisodeLineageKey, Vec<usize>> = BTreeMap::new();
    for (idx, a) in anchors.iter().enumerate() {
        if matches!(a.anchor_kind, D1AnchorKind::KDiv | D1AnchorKind::KDivPreCursor)
            && resolve_measured_anchor_token_id(a).is_none()
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "extract_counterfactual_pairs_from_d1::missing_emitted_token_id",
                reason: format!(
                    "{} anchor {} lacks measured emitted_token_id (synthetic token fabrication is forbidden)",
                    a.anchor_kind, a.anchor_id
                ),
            });
        }
        let mut root_idx = idx;
        for _ in 0..anchors.len() {
            let Some(par_id) = anchors[root_idx].parent_anchor_id.as_anchor_id() else {
                break;
            };
            let Some(&par_idx) = anchor_idx_by_id.get(&par_id) else {
                break;
            };
            if par_idx == root_idx
                || anchors[par_idx].run_id != a.run_id
                || anchors[par_idx].arm != a.arm
                || anchors[par_idx].task_id != a.task_id
                || anchors[par_idx].trajectory_role != a.trajectory_role
            {
                break;
            }
            root_idx = par_idx;
        }
        let key = EpisodeLineageKey {
            run_id: a.run_id.clone(),
            arm: a.arm,
            task_id: a.task_id.clone(),
            parent_anchor: anchors[root_idx].parent_anchor_id,
            role: a.trajectory_role,
        };
        chains_by_key.entry(key).or_default().push(idx);
    }
    for idxs in chains_by_key.values_mut() {
        idxs.sort_by_key(|&i| {
            (
                anchors[i].turn_seq,
                anchors[i].tok_idx,
                k_div_kind_sort_rank(anchors[i].anchor_kind),
                anchors[i].anchor_id,
            )
        });
    }

    let mut owner_chain_by_anchor_id: BTreeMap<AnchorId, EpisodeLineageKey> = BTreeMap::new();
    for (k, idxs) in &chains_by_key {
        for &i in idxs {
            owner_chain_by_anchor_id.insert(anchors[i].anchor_id, k.clone());
        }
    }

    let mut pass_chains = BTreeMap::new();
    let mut fail_chains = BTreeMap::new();
    for (k, idxs) in &chains_by_key {
        let any_true = idxs
            .iter()
            .any(|&i| anchors[i].effective_h0_pass() == Some(true));
        let any_false = idxs
            .iter()
            .any(|&i| anchors[i].effective_h0_pass() == Some(false));
        let chain_h0 = if any_true && !any_false {
            Some(true)
        } else if any_false && !any_true {
            Some(false)
        } else {
            anchors[idxs[0]].effective_h0_pass()
        };
        if chain_h0 == Some(true) {
            pass_chains.insert(k.clone(), idxs.clone());
        } else if chain_h0 == Some(false) {
            fail_chains.insert(k.clone(), idxs.clone());
        }
    }

    let mut linked_pairs: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    let mut seen_pair_keys = BTreeSet::new();

    for (f_key, f_idxs) in &fail_chains {
        if let Some(par_aid) = f_key.parent_anchor.as_anchor_id() {
            let mut matched_co_siblings = false;
            for (p_key, p_idxs) in &pass_chains {
                if p_key.run_id == f_key.run_id
                    && p_key.arm == f_key.arm
                    && p_key.task_id == f_key.task_id
                    && p_key.parent_anchor == AnchorParent::ChildOf(par_aid)
                {
                    matched_co_siblings = true;
                    if seen_pair_keys.insert((p_key.clone(), f_key.clone())) {
                        linked_pairs.push((p_idxs.clone(), f_idxs.clone()));
                    }
                }
            }
            if !matched_co_siblings {
                if let Some(p_key) = owner_chain_by_anchor_id.get(&par_aid) {
                    if let Some(p_idxs) = pass_chains.get(p_key) {
                        if seen_pair_keys.insert((p_key.clone(), f_key.clone())) {
                            linked_pairs.push((p_idxs.clone(), f_idxs.clone()));
                        }
                    }
                }
            }
        } else if !f_key.role.is_primary_episode() && !f_idxs.is_empty() {
            let f_turn = anchors[f_idxs[0]].turn_seq;
            for (p_key, p_idxs) in &pass_chains {
                if !p_idxs.is_empty()
                    && p_key.run_id == f_key.run_id
                    && p_key.arm == f_key.arm
                    && p_key.task_id == f_key.task_id
                    && p_key.parent_anchor == AnchorParent::Root
                    && !p_key.role.is_primary_episode()
                    && anchors[p_idxs[0]].turn_seq == f_turn
                    && seen_pair_keys.insert((p_key.clone(), f_key.clone()))
                {
                    linked_pairs.push((p_idxs.clone(), f_idxs.clone()));
                }
            }
        }
    }
    for (p_key, p_idxs) in &pass_chains {
        if let Some(par_aid) = p_key.parent_anchor.as_anchor_id() {
            let has_co_sibling_fail = fail_chains.keys().any(|f_key| {
                f_key.run_id == p_key.run_id
                    && f_key.arm == p_key.arm
                    && f_key.task_id == p_key.task_id
                    && f_key.parent_anchor == AnchorParent::ChildOf(par_aid)
            });
            if !has_co_sibling_fail {
                if let Some(f_key) = owner_chain_by_anchor_id.get(&par_aid) {
                    if let Some(f_idxs) = fail_chains.get(f_key) {
                        if seen_pair_keys.insert((p_key.clone(), f_key.clone())) {
                            linked_pairs.push((p_idxs.clone(), f_idxs.clone()));
                        }
                    }
                }
            }
        }
    }

    let mut pairs = Vec::with_capacity(linked_pairs.len());
    for (raw_p_idxs, raw_f_idxs) in linked_pairs {
        if raw_p_idxs.is_empty() || raw_f_idxs.is_empty() {
            continue;
        }
        // Strip any cloned `KDivPreCursor` row whose hidden vector equals a `KDiv` row in the same chain:
        let dedup_pre_cursor = |chain: &[usize]| -> Result<Vec<usize>, InklingCompilerError> {
            let kdiv_rows: Vec<&[f64]> = chain
                .iter()
                .filter(|&&idx| anchors[idx].anchor_kind == D1AnchorKind::KDiv)
                .map(|&idx| states.mlp_in_row(anchors[idx].anchor_id.get() as usize, site_slot))
                .collect::<Result<_, _>>()?;
            let mut filtered = Vec::with_capacity(chain.len());
            for &idx in chain {
                if anchors[idx].anchor_kind == D1AnchorKind::KDivPreCursor && !kdiv_rows.is_empty()
                {
                    let v = states.mlp_in_row(anchors[idx].anchor_id.get() as usize, site_slot)?;
                    let is_dup = kdiv_rows.iter().any(|kv| {
                        kv.len() == v.len()
                            && kv.iter().zip(v).all(|(a, b)| (a - b).abs() <= 1e-6)
                    });
                    if is_dup {
                        continue;
                    }
                }
                filtered.push(idx);
            }
            Ok(filtered)
        };
        let mut p_idxs = dedup_pre_cursor(&raw_p_idxs)?;
        let mut f_idxs = dedup_pre_cursor(&raw_f_idxs)?;
        let p_has_pre = p_idxs
            .iter()
            .any(|&i| anchors[i].anchor_kind == D1AnchorKind::KDivPreCursor);
        let f_has_pre = f_idxs
            .iter()
            .any(|&i| anchors[i].anchor_kind == D1AnchorKind::KDivPreCursor);
        if p_has_pre != f_has_pre {
            p_idxs.retain(|&i| anchors[i].anchor_kind != D1AnchorKind::KDivPreCursor);
            f_idxs.retain(|&i| anchors[i].anchor_kind != D1AnchorKind::KDivPreCursor);
        }
        // If pairing a single-row `KDiv` sibling against a multi-anchor parent chain (e.g. `[TurnOpenThink, KDiv]`),
        // align single-row chains on their terminal `KDiv` / decision hinge when lengths differ at 1:
        if p_idxs.len() == 1 && f_idxs.len() > 1 && !f_has_pre {
            if let Some(&last_f) = f_idxs
                .iter()
                .rfind(|&&i| anchors[i].anchor_kind == D1AnchorKind::KDiv)
                .or_else(|| f_idxs.last())
            {
                f_idxs = vec![last_f];
            }
        } else if f_idxs.len() == 1 && p_idxs.len() > 1 && !p_has_pre {
            if let Some(&last_p) = p_idxs
                .iter()
                .rfind(|&&i| anchors[i].anchor_kind == D1AnchorKind::KDiv)
                .or_else(|| p_idxs.last())
            {
                p_idxs = vec![last_p];
            }
        }
        if p_idxs.is_empty() || f_idxs.is_empty() {
            continue;
        }
        let Some(tokens_pass): Option<Vec<u32>> = p_idxs
            .iter()
            .map(|&pi| resolve_measured_anchor_token_id(&anchors[pi]))
            .collect()
        else {
            continue;
        };
        let Some(tokens_fail): Option<Vec<u32>> = f_idxs
            .iter()
            .map(|&fi| resolve_measured_anchor_token_id(&anchors[fi]))
            .collect()
        else {
            continue;
        };

        let Some(k_div) = first_token_divergence(&tokens_pass, &tokens_fail) else {
            continue;
        };
        if k_div >= tokens_pass.len() || k_div >= tokens_fail.len() {
            continue;
        }

        let mut sp_data = Vec::with_capacity(p_idxs.len() * d);
        for &pi in &p_idxs {
            sp_data.extend_from_slice(
                states.mlp_in_row(anchors[pi].anchor_id.get() as usize, site_slot)?,
            );
        }
        let mut sf_data = Vec::with_capacity(f_idxs.len() * d);
        for &fi in &f_idxs {
            sf_data.extend_from_slice(
                states.mlp_in_row(anchors[fi].anchor_id.get() as usize, site_slot)?,
            );
        }
        let states_pass = StateMatrix::try_new("d1_pair_pass", p_idxs.len(), d, sp_data)?;
        let states_fail = StateMatrix::try_new("d1_pair_fail", f_idxs.len(), d, sf_data)?;
        let repo_group_id = repo_ids_by_anchor[p_idxs[0]];
        pairs.push(CounterfactualSiblingPair {
            tokens_pass,
            tokens_fail,
            states_pass,
            states_fail,
            repo_group_id,
        });
    }
    Ok(pairs)
}

pub(super) fn can_run_leave_repo_out_cv(
    pos_repos: &[usize],
    neg_repos: &[usize],
    bg_repos: &[usize],
) -> bool {
    let mut all: Vec<usize> = pos_repos
        .iter()
        .chain(neg_repos.iter())
        .chain(bg_repos.iter())
        .copied()
        .collect();
    all.sort_unstable();
    all.dedup();
    if all.len() < 2 {
        return false;
    }
    all.iter().all(|&r| {
        pos_repos.iter().any(|&p| p != r)
            && neg_repos.iter().any(|&n| n != r)
            && bg_repos.iter().any(|&b| b != r)
    })
}
