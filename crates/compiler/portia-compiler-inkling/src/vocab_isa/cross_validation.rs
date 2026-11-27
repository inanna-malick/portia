use super::*;

/// Leave-One-Group-Out cross-validation confusion-matrix report for calibrated `15`-token `Exo` ISA
/// `unembed` patches under `30 * tanh(z / 30)` softcapped decoding (`Wave-9A`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocabIsaLgoCvReport {
    pub num_groups: usize,
    pub channel_order: Vec<ExoChannel>,
    pub cv_top1_acc: f64,
    pub min_channel_cv_acc: f64,
    pub per_channel_cv_acc: BTreeMap<ExoChannel, f64>,
    pub confusion_matrix: Vec<Vec<usize>>,
    pub max_off_diagonal_confusions: usize,
}

/// Evaluate Leave-One-Group-Out cross-validation top-1 accuracy and the `[C x C]` confusion matrix
/// for [`compile_exo_isa_vocab_patches_multidepth`] across disjoint repo/scenario groups.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_exo_isa_unembed_lgo_cv<E, U>(
    embed_weight: &E,
    unembed_weight: &U,
    tint_ids_by_channel: &BTreeMap<ExoChannel, Vec<u32>>,
    tint_ids_by_role: &BTreeMap<ExoRoleEnvelope, Vec<u32>>,
    h_pos_by_channel: &BTreeMap<ExoChannel, StateMatrix>,
    h_bg: &StateMatrix,
    norm_weight: Option<&[f64]>,
    embed_norm_weight: Option<&[f64]>,
    carrier_states: Option<&StateMatrix>,
    multidepth: &MultiDepthVocabMetadata,
    options: &VocabIsaCompileOptions,
) -> Result<VocabIsaLgoCvReport, InklingCompilerError>
where
    E: VocabRowSource + ?Sized,
    U: VocabRowSource + ?Sized,
{
    let Some(group_map) = &multidepth.group_ids_by_channel else {
        return Err(InklingCompilerError::InvalidSpec {
            context: "evaluate_exo_isa_unembed_lgo_cv",
            reason: "multidepth.group_ids_by_channel is required for Leave-One-Group-Out CV"
                .to_string(),
        });
    };
    let Some(bg_gids) = &multidepth.bg_group_ids else {
        return Err(InklingCompilerError::InvalidSpec {
            context: "evaluate_exo_isa_unembed_lgo_cv",
            reason: "multidepth.bg_group_ids is required so h_bg never leaks held-out groups"
                .to_string(),
        });
    };
    if bg_gids.len() != h_bg.nrows() {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "evaluate_exo_isa_unembed_lgo_cv::bg_group_ids",
            expected: h_bg.nrows(),
            actual: bg_gids.len(),
        });
    }
    let carrier_gids_opt = if let Some(cs) = carrier_states {
        let Some(cgids) = multidepth.carrier_group_ids.as_deref() else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "evaluate_exo_isa_unembed_lgo_cv",
                reason: "multidepth.carrier_group_ids is required when carrier_states is provided"
                    .to_string(),
            });
        };
        if cgids.len() != cs.nrows() {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "evaluate_exo_isa_unembed_lgo_cv::carrier_group_ids",
                expected: cs.nrows(),
                actual: cgids.len(),
            });
        }
        Some(cgids)
    } else {
        None
    };

    let channels: Vec<ExoChannel> = h_pos_by_channel.keys().copied().collect();
    if channels.len() < 2 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "evaluate_exo_isa_unembed_lgo_cv",
            reason: "requires at least 2 ExoChannels".to_string(),
        });
    }

    let mut all_groups = BTreeSet::new();
    for &ch in &channels {
        let Some(gids) = group_map.get(&ch) else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "evaluate_exo_isa_unembed_lgo_cv",
                reason: format!("missing group_ids for {ch}"),
            });
        };
        if gids.len() != h_pos_by_channel[&ch].nrows() {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "evaluate_exo_isa_unembed_lgo_cv::group_ids",
                expected: h_pos_by_channel[&ch].nrows(),
                actual: gids.len(),
            });
        }
        for &g in gids {
            all_groups.insert(g);
        }
    }
    if all_groups.len() < 2 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "evaluate_exo_isa_unembed_lgo_cv",
            reason: "Leave-One-Group-Out CV requires at least 2 distinct groups".to_string(),
        });
    }

    let n_cls = channels.len();
    let mut confusion_matrix = vec![vec![0usize; n_cls]; n_cls];
    let mut total_eval = 0usize;
    let mut total_hits = 0usize;

    for &heldout_g in &all_groups {
        let mut h_tr = BTreeMap::new();
        let mut d_tr = BTreeMap::new();
        let mut g_tr = BTreeMap::new();
        let mut tr_group_union = Vec::new();
        for &ch in &channels {
            let hm = &h_pos_by_channel[&ch];
            let gids = &group_map[&ch];
            let tr_idxs: Vec<usize> = (0..hm.nrows()).filter(|&i| gids[i] != heldout_g).collect();
            if tr_idxs.is_empty() {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "evaluate_exo_isa_unembed_lgo_cv",
                    reason: format!("holding out group {heldout_g} left empty train set for {ch}"),
                });
            }
            h_tr.insert(ch, slice_rows(hm, &tr_idxs, "isa_lgo_cv_tr")?);
            if let Some(b_vec) = multidepth.depth_buckets_by_channel.get(&ch) {
                d_tr.insert(ch, tr_idxs.iter().map(|&i| b_vec[i]).collect());
            }
            let ch_tr_gids: Vec<usize> = tr_idxs.iter().map(|&i| gids[i]).collect();
            tr_group_union.extend_from_slice(&ch_tr_gids);
            g_tr.insert(ch, ch_tr_gids);
        }

        let bg_tr_idxs: Vec<usize> = (0..h_bg.nrows())
            .filter(|&i| bg_gids[i] != heldout_g)
            .collect();
        if bg_tr_idxs.is_empty() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "evaluate_exo_isa_unembed_lgo_cv",
                reason: format!("holding out group {heldout_g} left empty h_bg train split"),
            });
        }
        let h_bg_tr = slice_rows(h_bg, &bg_tr_idxs, "isa_lgo_cv_bg_tr")?;
        let bg_tr_gids: Vec<usize> = bg_tr_idxs.iter().map(|&i| bg_gids[i]).collect();
        tr_group_union.extend_from_slice(&bg_tr_gids);

        let (carrier_tr_opt, carrier_tr_gids_opt) = match (carrier_states, carrier_gids_opt) {
            (Some(cs), Some(cgids)) => {
                let c_tr_idxs: Vec<usize> = (0..cs.nrows())
                    .filter(|&i| cgids[i] != heldout_g)
                    .collect();
                if c_tr_idxs.is_empty() {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "evaluate_exo_isa_unembed_lgo_cv",
                        reason: format!(
                            "holding out group {heldout_g} left empty carrier_states train split"
                        ),
                    });
                }
                let c_tr_gids: Vec<usize> = c_tr_idxs.iter().map(|&i| cgids[i]).collect();
                tr_group_union.extend_from_slice(&c_tr_gids);
                (
                    Some(slice_rows(cs, &c_tr_idxs, "isa_lgo_cv_carrier_tr")?),
                    Some(c_tr_gids),
                )
            }
            _ => (None, None),
        };

        super::super::router_and_diode::verify_disjoint_repo_groups(&tr_group_union, &[heldout_g])?;

        let fold_md = MultiDepthVocabMetadata {
            depth_buckets_by_channel: d_tr,
            group_ids_by_channel: Some(g_tr),
            bg_group_ids: Some(bg_tr_gids),
            carrier_group_ids: carrier_tr_gids_opt,
            depth_drift_weight: multidepth.depth_drift_weight,
        };
        let patches = compile_exo_isa_vocab_patches_multidepth(
            embed_weight,
            unembed_weight,
            tint_ids_by_channel,
            tint_ids_by_role,
            Some(&h_tr),
            Some(&h_bg_tr),
            norm_weight,
            embed_norm_weight,
            carrier_tr_opt.as_ref(),
            Some(&fold_md),
            options,
        )?;
        let mut u_fold: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
        for vp in &patches {
            if let Some(ch_str) = vp.label.strip_prefix("channel:") {
                if let Some(ch) = ExoChannel::parse_flexible(ch_str) {
                    if let Some(ur) = &vp.unembed_row {
                        u_fold.insert(ch, ur.iter().map(|&x| f64::from(x)).collect());
                    }
                }
            }
        }

        for (true_idx, &ch) in channels.iter().enumerate() {
            let hm = &h_pos_by_channel[&ch];
            let gids = &group_map[&ch];
            let va_idxs: Vec<usize> = (0..hm.nrows()).filter(|&i| gids[i] == heldout_g).collect();
            if va_idxs.is_empty() {
                continue;
            }
            let h_va = slice_rows(hm, &va_idxs, "isa_lgo_cv_va")?;
            let y_va = normalize_final_states(&h_va, norm_weight, options.eps)?;
            for r in 0..y_va.nrows() {
                let yr = y_va.row(r);
                let pred_idx = (0..n_cls)
                    .max_by(|&a, &b| {
                        let sa = softcap_logit(
                            dot_f64(yr, &u_fold[&channels[a]]),
                            options.logit_softcap,
                        );
                        let sb = softcap_logit(
                            dot_f64(yr, &u_fold[&channels[b]]),
                            options.logit_softcap,
                        );
                        sa.total_cmp(&sb)
                    })
                    .unwrap_or(0);
                confusion_matrix[true_idx][pred_idx] += 1;
                total_eval += 1;
                if pred_idx == true_idx {
                    total_hits += 1;
                }
            }
        }
    }

    let mut per_channel_cv_acc = BTreeMap::new();
    let mut min_ch_acc = 1.0_f64;
    let mut max_off_diag = 0usize;
    for (cls_i, &ch) in channels.iter().enumerate() {
        let row_sum: usize = confusion_matrix[cls_i].iter().sum();
        let hits = confusion_matrix[cls_i][cls_i];
        let acc = (hits as f64) / (row_sum.max(1) as f64);
        min_ch_acc = min_ch_acc.min(acc);
        per_channel_cv_acc.insert(ch, acc);
        for (pred_i, &cnt) in confusion_matrix[cls_i].iter().enumerate() {
            if pred_i != cls_i {
                max_off_diag = max_off_diag.max(cnt);
            }
        }
    }

    Ok(VocabIsaLgoCvReport {
        num_groups: all_groups.len(),
        channel_order: channels,
        cv_top1_acc: (total_hits as f64) / (total_eval.max(1) as f64),
        min_channel_cv_acc: min_ch_acc,
        per_channel_cv_acc,
        confusion_matrix,
        max_off_diagonal_confusions: max_off_diag,
    })
}
