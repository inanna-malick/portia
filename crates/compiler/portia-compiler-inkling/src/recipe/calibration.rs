use super::*;

pub(super) struct D1CalibrationPartition {
    pub(super) d: usize,
    pub(super) repo_key_to_id: BTreeMap<RepoSlug, usize>,
    pub(super) repo_ids_by_idx: Vec<usize>,
    pub(super) chosen_visit: VisitStepIndex,
    pub(super) site_slot: usize,
    pub(super) site: LoopSiteCoord,
    pub(super) disposition: FullStackSiteDisposition,
    pub(super) pos_idxs: Vec<usize>,
    pub(super) neg_idxs: Vec<usize>,
    pub(super) solver_bg_idxs: Vec<usize>,
    pub(super) pos_aids: Vec<usize>,
    pub(super) neg_aids: Vec<usize>,
    pub(super) bg_aids: Vec<usize>,
    pub(super) has_disjoint_bg: bool,
}

pub(super) fn partition_calibration_anchors(
    anchors: &[D1AnchorRecord],
    states: &HydratedLabStatesBundle,
    skeleton: Option<&HydratedInklingSkeleton>,
    options: &D1BundleCompileOptions,
) -> Result<D1CalibrationPartition, InklingCompilerError> {
    if anchors.len() < 2 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_from_d1_bundle",
            reason: format!(
                "D1 bundle requires at least 2 anchor rows for contrast calibration (found {})",
                anchors.len()
            ),
        });
    }
    if states.n_anchors != anchors.len() {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_inkling_from_d1_bundle::anchor_count",
            expected: anchors.len(),
            actual: states.n_anchors,
        });
    }
    if matches!(options.target_bank, CartridgeBank::Base) {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_from_d1_bundle::target_bank",
            reason: "target_bank cannot be CartridgeBank::Base".to_string(),
        });
    }
    let d = states.hidden_size;
    if let Some(skel) = skeleton {
        if skel.config.hidden_size != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compile_inkling_from_d1_bundle::skeleton_hidden_size",
                expected: d,
                actual: skel.config.hidden_size,
            });
        }
    }

    // Verify anchor_ids align 0..n_anchors or lookup by anchor_id cleanly:
    for a in anchors {
        if (a.anchor_id.get() as usize) >= states.n_anchors {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::anchor_id",
                reason: format!(
                    "anchor_id={} >= n_anchors={}",
                    a.anchor_id, states.n_anchors
                ),
            });
        }
    }

    // 1. Deterministic Leave-Repo-Out group ID assignment from `RepoSlug`:
    let mut repo_key_to_id: BTreeMap<RepoSlug, usize> = BTreeMap::new();
    let mut repo_ids_by_idx = Vec::with_capacity(anchors.len());
    for a in anchors {
        let key = a.resolved_repo_slug();
        let next_id = repo_key_to_id.len();
        let gid = *repo_key_to_id.entry(key).or_insert(next_id);
        repo_ids_by_idx.push(gid);
    }

    // 2. Resolve target `visit_step` and `(site, disposition)`:
    let chosen_visit = match options.target_visit_step {
        Some(vs) => {
            if states.visit_slot(vs).is_none() {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_inkling_from_d1_bundle::target_visit_step",
                    reason: format!(
                        "requested target_visit_step={vs} not present in bundle site_visits {:?}",
                        states.site_visits
                    ),
                });
            }
            VisitStepIndex::new(vs)
        }
        None => [47usize, 46, 41]
            .into_iter()
            .find(|&cand| states.visit_slot(cand).is_some())
            .map(VisitStepIndex::new)
            .or_else(|| {
                states
                    .site_visits
                    .iter()
                    .rev()
                    .copied()
                    .map(VisitStepIndex::new)
                    .find(|&vs| d1_visit_step_to_site_and_disposition(vs).is_ok())
            })
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::site_visits",
                reason: format!(
                    "bundle site_visits {:?} contains no compilable Core (L10..=17) or Coda (L22..=23) steps",
                    states.site_visits
                ),
            })?,
    };
    let site_slot = states
        .visit_slot(chosen_visit.get())
        .expect("chosen_visit verified present");
    let (site, disposition) = d1_visit_step_to_site_and_disposition(chosen_visit)?;

    // 3. Partition positive / negative / disjoint background anchors (`0` silent `bg = neg` in-fold aliasing,
    //    and `0` conflating teacher-forced `GuidedReplay` turns with autonomous coda decisions!):
    let mut pos_idxs: Vec<usize> = (0..anchors.len())
        .filter(|&i| anchors[i].is_autonomous_coda() && anchors[i].effective_h0_pass() == Some(true))
        .collect();
    let mut neg_idxs: Vec<usize> = (0..anchors.len())
        .filter(|&i| anchors[i].is_autonomous_coda() && anchors[i].effective_h0_pass() == Some(false))
        .collect();
    let mut bg_idxs: Vec<usize> = (0..anchors.len())
        .filter(|&i| anchors[i].is_autonomous_coda() && anchors[i].effective_h0_pass().is_none())
        .collect();

    if pos_idxs.is_empty() || neg_idxs.is_empty() {
        let all_unlabeled = anchors
            .iter()
            .filter(|a| a.is_autonomous_coda())
            .all(|a| a.effective_h0_pass().is_none());
        if all_unlabeled && matches!(options.target_bank, CartridgeBank::OrientTrunk) {
            pos_idxs.clear();
            neg_idxs.clear();
            bg_idxs.clear();
            for (i, a) in anchors.iter().enumerate() {
                if !a.is_autonomous_coda() {
                    continue;
                }
                if a.anchor_kind == D1AnchorKind::Hinge(ExoAnchorKind::CotEndHandoff) {
                    pos_idxs.push(i);
                } else {
                    neg_idxs.push(i);
                }
            }
        }
        if pos_idxs.is_empty() || neg_idxs.is_empty() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_from_d1_bundle::contrast",
                reason: format!(
                    "lab-capture D1 bundle lacks positive/negative contrast (pos_anchors={}, neg_anchors={}); provide both h0_pass=true and h0_pass=false anchors",
                    pos_idxs.len(),
                    neg_idxs.len()
                ),
            });
        }
    }

    // When all rows carry `h0_pass` labels (`Pending` is empty), partition opener/pre-cursor anchors
    // (`TurnOpenThink` / `KDivPreCursor`) into disjoint `bg_idxs` whenever decision/divergence hinges
    // remain in both `pos_idxs` and `neg_idxs`, keeping `pos_idxs ∩ neg_idxs ∩ bg_idxs` strictly disjoint
    // and never admitting a `KDivPreCursor` row whose hidden vector equals any `pos_idxs` (or `neg_idxs`) vector.
    let vec_matches_any = |cand_idx: usize,
                           ref_idxs: &[usize]|
     -> Result<bool, InklingCompilerError> {
        let cand_v = states.mlp_in_row(anchors[cand_idx].anchor_id.get() as usize, site_slot)?;
        for &ri in ref_idxs {
            let rv = states.mlp_in_row(anchors[ri].anchor_id.get() as usize, site_slot)?;
            if rv.len() == cand_v.len() && rv.iter().zip(cand_v).all(|(a, b)| (a - b).abs() <= 1e-6)
            {
                return Ok(true);
            }
        }
        Ok(false)
    };

    if bg_idxs.is_empty()
        && !matches!(
            options.target_bank,
            CartridgeBank::OrientTrunk | CartridgeBank::ExoPlan(_)
        )
    {
        let is_opener = |i: usize| {
            matches!(
                anchors[i].anchor_kind,
                D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink) | D1AnchorKind::KDivPreCursor
            )
        };
        let pos_dec: Vec<usize> = pos_idxs
            .iter()
            .copied()
            .filter(|&i| !is_opener(i))
            .collect();
        let neg_dec: Vec<usize> = neg_idxs
            .iter()
            .copied()
            .filter(|&i| !is_opener(i))
            .collect();
        if !pos_dec.is_empty() && !neg_dec.is_empty() {
            let mut opener_bg = Vec::new();
            for (i, anchor) in anchors.iter().enumerate() {
                if !is_opener(i) {
                    continue;
                }
                if anchor.anchor_kind == D1AnchorKind::KDivPreCursor
                    && (vec_matches_any(i, &pos_dec)? || vec_matches_any(i, &neg_dec)?)
                {
                    continue;
                }
                opener_bg.push(i);
            }
            opener_bg.sort_unstable();
            pos_idxs = pos_dec;
            neg_idxs = neg_dec;
            if !opener_bg.is_empty() {
                bg_idxs = opener_bg;
            }
        }
    } else if !bg_idxs.is_empty() {
        let mut clean_bg = Vec::with_capacity(bg_idxs.len());
        for &bi in &bg_idxs {
            if anchors[bi].anchor_kind == D1AnchorKind::KDivPreCursor
                && (vec_matches_any(bi, &pos_idxs)? || vec_matches_any(bi, &neg_idxs)?)
            {
                continue;
            }
            clean_bg.push(bi);
        }
        bg_idxs = clean_bg;
    }

    let has_disjoint_bg = !bg_idxs.is_empty();
    if !has_disjoint_bg && !options.allow_unverified_gate1 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_from_d1_bundle::missing_disjoint_background",
            reason: "D1 bundle has 0 disjoint background anchors (aliasing x_bg = x_neg is forbidden for Gate-1 conformal calibration); include Pending/opener background rows or pass --allow-unverified-gate1 for smoke tests"
                .to_string(),
        });
    }
    let solver_bg_idxs: Vec<usize> = if has_disjoint_bg {
        bg_idxs.clone()
    } else {
        neg_idxs.clone()
    };

    let pos_aids: Vec<usize> = pos_idxs
        .iter()
        .map(|&i| anchors[i].anchor_id.get() as usize)
        .collect();
    let neg_aids: Vec<usize> = neg_idxs
        .iter()
        .map(|&i| anchors[i].anchor_id.get() as usize)
        .collect();
    let bg_aids: Vec<usize> = solver_bg_idxs
        .iter()
        .map(|&i| anchors[i].anchor_id.get() as usize)
        .collect();

    Ok(D1CalibrationPartition {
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
    })
}

pub(super) struct D1VocabReadout {
    pub(super) channel_separability: Option<ChannelSeparabilityReport>,
    pub(super) vocab_patches: Vec<WireVocabChannelPatchJson>,
    pub(super) vocab_isa_lgo_cv: Option<VocabIsaLgoCvReport>,
}

pub(super) fn compile_d1_vocab_readout(
    anchors: &[D1AnchorRecord],
    states: &HydratedLabStatesBundle,
    skeleton: Option<&HydratedInklingSkeleton>,
    options: &D1BundleCompileOptions,
    partition: &D1CalibrationPartition,
) -> Result<D1VocabReadout, InklingCompilerError> {
    let d = partition.d;
    // 4. `h_final` channel separability probe + sparse multi-depth 15-token `vocab_patches`
    //    (consuming strictly measured `h_final` rows where `h_final_present == true`, `B10`):
    let mut h_pos_by_ch_rows: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
    let mut h_pos_by_ch_cnt: BTreeMap<ExoChannel, usize> = BTreeMap::new();
    let mut depth_by_ch: BTreeMap<ExoChannel, Vec<IsaDepthBucket>> = BTreeMap::new();
    let mut groups_by_ch: BTreeMap<ExoChannel, Vec<usize>> = BTreeMap::new();
    let mut h_bg_final_rows: Vec<f64> = Vec::new();
    let mut h_bg_group_ids: Vec<usize> = Vec::new();
    let mut h_bg_final_cnt = 0usize;

    for &i in &partition.pos_idxs {
        let aid = anchors[i].anchor_id.get() as usize;
        let Some(hf) = states.h_final_row(aid)? else {
            continue;
        };
        if let Some(ch) = anchors[i].parsed_channel() {
            h_pos_by_ch_rows
                .entry(ch)
                .or_default()
                .extend_from_slice(hf);
            *h_pos_by_ch_cnt.entry(ch).or_insert(0) += 1;
            depth_by_ch
                .entry(ch)
                .or_default()
                .push(anchors[i].depth_bucket());
            groups_by_ch
                .entry(ch)
                .or_default()
                .push(partition.repo_ids_by_idx[i]);
        } else {
            h_bg_final_rows.extend_from_slice(hf);
            h_bg_group_ids.push(partition.repo_ids_by_idx[i]);
            h_bg_final_cnt += 1;
        }
    }
    for &i in &partition.solver_bg_idxs {
        let aid = anchors[i].anchor_id.get() as usize;
        let Some(hf) = states.h_final_row(aid)? else {
            continue;
        };
        h_bg_final_rows.extend_from_slice(hf);
        h_bg_group_ids.push(partition.repo_ids_by_idx[i]);
        h_bg_final_cnt += 1;
    }

    let mut h_pos_by_channel = BTreeMap::new();
    for (ch, rows) in h_pos_by_ch_rows {
        let cnt = h_pos_by_ch_cnt[&ch];
        if cnt > 0 {
            h_pos_by_channel.insert(ch, StateMatrix::try_new("d1_h_pos_ch", cnt, d, rows)?);
        }
    }

    let channel_separability = if h_pos_by_channel.len() >= 2 {
        let all_g: BTreeSet<usize> = groups_by_ch.values().flatten().copied().collect();
        let lgo_ok = all_g.len() >= 2
            && all_g.iter().all(|&gid| {
                groups_by_ch
                    .values()
                    .flat_map(|v| v.iter())
                    .any(|&g| g != gid)
            });
        Some(probe_h_final_channel_separability(
            &h_pos_by_channel,
            skeleton.map(|s| s.final_norm_weight.as_slice()),
            lgo_ok.then_some(&groups_by_ch),
            1e-2,
            INKLING_RMS_EPS,
        )?)
    } else {
        None
    };

    let mut vocab_patches = Vec::new();
    let mut vocab_isa_lgo_cv = None;
    if options.compile_vocab_isa {
        if let Some(skel) = skeleton {
            let v_lim = skel
                .vocab_metadata
                .unpadded_vocab_size
                .max(skel.config.unpadded_vocab_size);
            if v_lim >= INKLING_UNPADDED_VOCAB_SIZE {
                if let (Ok(sparse_e), Ok(sparse_u)) = (
                    SparseVocabTable::from_skeleton_embed(skel),
                    SparseVocabTable::from_skeleton_unembed(skel),
                ) {
                    let tint_ch = skel.default_tint_ids_by_channel();
                    let tint_ro = skel.default_tint_ids_by_role();
                    let has_all_donors = ExoChannel::ALL.iter().all(|c| {
                        sparse_e.get_row(c.embed_donor_token_id()).is_some()
                            && sparse_u.get_row(c.unembed_donor_token_id()).is_some()
                            && sparse_e.get_row(c.token_id()).is_some()
                    });
                    if has_all_donors && !tint_ch.is_empty() && !tint_ro.is_empty() {
                        let bg_mat_opt = if h_bg_final_cnt > 0 {
                            Some(StateMatrix::try_new(
                                "d1_vocab_bg",
                                h_bg_final_cnt,
                                d,
                                h_bg_final_rows,
                            )?)
                        } else {
                            None
                        };
                        let full_13 = ExoChannel::ALL
                            .iter()
                            .all(|c| h_pos_by_channel.contains_key(c))
                            && bg_mat_opt.is_some();
                        let md_meta = MultiDepthVocabMetadata {
                            depth_buckets_by_channel: depth_by_ch,
                            group_ids_by_channel: (partition.repo_key_to_id.len() >= 2)
                                .then_some(groups_by_ch),
                            bg_group_ids: (partition.repo_key_to_id.len() >= 2
                                && h_bg_final_cnt > 0)
                                .then_some(h_bg_group_ids),
                            carrier_group_ids: None,
                            depth_drift_weight: 8.0,
                        };
                        let vocab_opts = VocabIsaCompileOptions::default();
                        vocab_patches = compile_exo_isa_vocab_patches_multidepth(
                            &sparse_e,
                            &sparse_u,
                            &tint_ch,
                            &tint_ro,
                            full_13.then_some(&h_pos_by_channel),
                            bg_mat_opt.as_ref(),
                            Some(&skel.final_norm_weight),
                            Some(&skel.embed_norm_weight),
                            None,
                            full_13.then_some(&md_meta),
                            &vocab_opts,
                        )?;
                        if full_13 {
                            if let (Some(ref bg_mat), Some(ref gmap), Some(ref bg_g)) = (
                                &bg_mat_opt,
                                &md_meta.group_ids_by_channel,
                                &md_meta.bg_group_ids,
                            ) {
                                let all_vg: BTreeSet<usize> =
                                    gmap.values().flatten().copied().collect();
                                let can_vocab_lgo = all_vg.len() >= 2
                                    && all_vg.iter().all(|&gid| {
                                        gmap.values().all(|v| v.iter().any(|&g| g != gid))
                                            && bg_g.iter().any(|&g| g != gid)
                                    });
                                if can_vocab_lgo {
                                    vocab_isa_lgo_cv = Some(evaluate_exo_isa_unembed_lgo_cv(
                                        &sparse_e,
                                        &sparse_u,
                                        &tint_ch,
                                        &tint_ro,
                                        &h_pos_by_channel,
                                        bg_mat,
                                        Some(&skel.final_norm_weight),
                                        Some(&skel.embed_norm_weight),
                                        None,
                                        &md_meta,
                                        &vocab_opts,
                                    )?);
                                }
                            }
                        } else {
                            for vp in &mut vocab_patches {
                                vp.unembed_row = None;
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(D1VocabReadout {
        channel_separability,
        vocab_patches,
        vocab_isa_lgo_cv,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::exo::lab_bridge::{CaptureCartridgeSource, D1CaptureProvenance};
    use portia_core::exo::{ExoSamplingParams, ExoTurnOrigin, TmlReasoningEffort};

    fn mk_anchor(
        id: u32,
        origin: ExoTurnOrigin,
        verdict: EpisodeH0Verdict,
        kind: ExoAnchorKind,
    ) -> D1AnchorRecord {
        let prov = D1CaptureProvenance::new(
            TmlReasoningEffort::XHigh099,
            ExoSamplingParams::default(),
            CaptureCartridgeSource::Stock,
        )
        .unwrap()
        .with_turn_origin(origin);
        D1AnchorRecord {
            capture_provenance: Some(prov),
            anchor_id: AnchorId::new(u64::from(id)),
            task_id: format!("repo_{id}__task"),
            anchor_kind: D1AnchorKind::Hinge(kind),
            channel: "read".to_string(),
            episode_verdict: verdict,
            ..D1AnchorRecord::default()
        }
    }

    #[test]
    fn partition_calibration_anchors_excludes_guided_replay_and_retains_autonomous_origins() {
        let anchors = vec![
            mk_anchor(
                0,
                ExoTurnOrigin::Stock,
                EpisodeH0Verdict::Passed,
                ExoAnchorKind::CotEndHandoff,
            ),
            mk_anchor(
                1,
                ExoTurnOrigin::SeededThink,
                EpisodeH0Verdict::Passed,
                ExoAnchorKind::CotEndHandoff,
            ),
            mk_anchor(
                2,
                ExoTurnOrigin::DeflatedSibling,
                EpisodeH0Verdict::Failed,
                ExoAnchorKind::CotEndHandoff,
            ),
            mk_anchor(
                3,
                ExoTurnOrigin::Stock,
                EpisodeH0Verdict::Pending,
                ExoAnchorKind::TurnOpenThink,
            ),
            // Teacher-forced `GuidedReplay` rows across Pass/Fail/Pending MUST be excluded!
            mk_anchor(
                4,
                ExoTurnOrigin::GuidedReplay,
                EpisodeH0Verdict::Passed,
                ExoAnchorKind::CotEndHandoff,
            ),
            mk_anchor(
                5,
                ExoTurnOrigin::GuidedReplay,
                EpisodeH0Verdict::Failed,
                ExoAnchorKind::CotEndHandoff,
            ),
            mk_anchor(
                6,
                ExoTurnOrigin::GuidedReplay,
                EpisodeH0Verdict::Pending,
                ExoAnchorKind::TurnOpenThink,
            ),
        ];
        let n = anchors.len();
        let d = 8usize;
        let states = HydratedLabStatesBundle {
            n_anchors: n,
            n_sites: 1,
            hidden_size: d,
            site_visits: vec![47],
            mlp_in_flat: vec![0.25_f64; n * d],
            resid_post_flat: vec![0.50_f64; n * d],
            h_final_flat: Some(vec![0.10_f64; n * d]),
            h_final_present: Some(vec![true; n]),
            final_input_alpha_flat: None,
            final_input_alpha_cols: 0,
            final_input_alpha_present: None,
        };
        let opts = D1BundleCompileOptions {
            target_bank: CartridgeBank::OrientTrunk,
            target_visit_step: Some(47),
            ..D1BundleCompileOptions::default()
        };
        let part = partition_calibration_anchors(&anchors, &states, None, &opts).unwrap();
        assert_eq!(part.pos_aids, vec![0, 1]);
        assert_eq!(part.neg_aids, vec![2]);
        assert_eq!(part.bg_aids, vec![3]);
    }
}
