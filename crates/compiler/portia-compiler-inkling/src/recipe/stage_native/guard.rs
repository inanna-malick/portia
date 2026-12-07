//! Independent verification of the physically deployed native stages.
use super::*;
use crate::alcove::{
    dequantize_mxfp8_alcove_payload_cols, is_mxfp8_expert_layer, is_nvfp4_expert_layer,
    mxfp8_dequant_nullspace_tol, InklingAlcovePayload, INKLING_MXFP8_EXPERT_START_LAYER,
};
use crate::staged::{Fold, InklingFitKnobs, InklingTarget, Pivot, StageObservation, VisitStage};
use crate::{
    audit_router_bias_candidate, softcapped_swiglu, ConformalGuardAudit, StaticRouterOptions,
    INKLING_GATE_SOFTCAP, INKLING_UP_SOFTCAP,
};
use half::bf16;

pub fn verify_vocab_guard(
    stage: &VisitStage,
    rows: &[FitRow<'_>],
    skeleton: &HydratedInklingSkeleton,
    manifest: &WireSiteCartridgeManifestJson,
) -> Result<(), InklingCompilerError> {
    if stage.target != InklingTarget::VocabIsa
        || rows.is_empty()
        || rows
            .iter()
            .any(|(h, o)| h.fold != Fold::Guard || h.id != o.id)
    {
        return Err(invalid(
            "expected independent Guard observations for VocabIsa",
        ));
    }
    // Recompute the 15 deterministic input rows from the mounted checkpoint.
    let expected = fit_stage_embed(skeleton)?;
    if expected.len() != 15 || expected.len() != manifest.vocab_patches.len() {
        return Err(invalid("VocabIsa requires 13 channel and 2 envelope rows"));
    }
    for (source, row) in expected.iter().zip(&manifest.vocab_patches) {
        if source.token_id != row.token_id
            || source.embed_row != row.embed_row
            || source.donor_token_id != row.donor_token_id
            || source.token_str != row.token_str
            || row.label != source.label
        {
            return Err(invalid(
                "deployed ISA identity or embed row differs from measured geometry",
            ));
        }
        let expected_norm = (skeleton.config.hidden_size as f64).sqrt();
        let measured_norm = |v: &[f32]| v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        if (measured_norm(&row.embed_row) - expected_norm).abs() > 1e-4
            || row.unembed_row.as_ref().is_some_and(|u| {
                u.len() != skeleton.config.hidden_size
                    || u.iter().any(|v| !v.is_finite())
                    || (measured_norm(u) - 1.0).abs() > 1e-4
            })
        {
            return Err(invalid("ISA row violates the Modula sphere"));
        }
        if stage.visit_step.get() == 47
            && (row.unembed_row.is_some() != ExoChannel::from_token_id(row.token_id).is_some())
        {
            return Err(invalid(
                "ISA readout patches must cover exactly the 13 channel output rows",
            ));
        }
    }
    if stage.visit_step.get() == 47 {
        let carrier = StateMatrix::from_rows(
            "neutral Guard Coda carrier",
            &rows
                .iter()
                .filter(|(h, _)| h.pivot == Pivot::Background)
                .map(|(_, o)| o.h_final.clone())
                .collect::<Vec<_>>(),
        )?;
        verify_donor_partition(skeleton, &manifest.vocab_patches, &carrier)?;
    }
    Ok(())
}

pub fn verify_quiet_guard(
    stage: &VisitStage,
    rows: &[FitRow<'_>],
    skeleton: &HydratedInklingSkeleton,
    manifest: &WireSiteCartridgeManifestJson,
    knobs: InklingFitKnobs,
    predecessor: &[StageObservation],
) -> Result<(bool, BTreeMap<String, ConformalGuardAudit>), InklingCompilerError> {
    let site = skeleton
        .topology
        .step_to_site(stage.visit_step)
        .ok_or_else(|| invalid("invalid quiet Guard visit"))?;
    if stage.target != InklingTarget::QuietAlcoves
        || rows.len() != predecessor.len()
        || rows
            .iter()
            .zip(predecessor)
            .any(|((h, _), p)| h.id != p.id || !p.margin.is_finite())
        || rows
            .iter()
            .any(|(h, o)| h.fold != Fold::Guard || h.id != o.id)
    {
        return Err(invalid(
            "expected independent Guard observations for quiet alcoves",
        ));
    }
    let layer = site.layer.get();
    if is_nvfp4_expert_layer(layer) {
        return Err(invalid(format!(
            "quiet alcove Guard rejects packed 4-bit NVFP4 layer {layer} (< {INKLING_MXFP8_EXPERT_START_LAYER}); target MXFP8 Coda layers L20..22"
        )));
    }
    let (stock_weights, stock_bias) = skeleton
        .routers
        .get(&layer)
        .ok_or_else(|| invalid("missing physical router"))?;
    let edits: Vec<_> = manifest
        .inkling_brakes
        .iter()
        .flat_map(|brakes| &brakes.alcoves)
        .filter(|e| e.layer_index.get() == layer)
        .collect();
    let edited: BTreeSet<_> = edits.iter().map(|e| e.expert_index.as_usize()).collect();
    for ((h, _), p) in rows.iter().zip(predecessor) {
        if let Pivot::QuietAlcove(room) = h.pivot {
            if p.margin < knobs.target_margin && !edited.contains(&room.expert_index().as_usize()) {
                return Err(invalid(format!(
                    "deficient Guard room {room:?} has no fitted quiet expert"
                )));
            }
        }
    }
    if edits.is_empty() {
        // A native-sufficient stage has no physical gate to certify.
        return Ok((false, BTreeMap::new()));
    }
    let untouched_bias: Vec<_> = stock_bias
        .iter()
        .enumerate()
        .filter(|(i, _)| !edited.contains(i))
        .map(|(_, &b)| b)
        .collect();
    let opts = StaticRouterOptions::quiet_alcove();
    let mut fit_biases = stock_bias.clone();
    let d = stock_weights.hidden_dim();
    let sconv = skeleton
        .post_mlp_sconv
        .get(&layer)
        .ok_or_else(|| invalid("missing physical post_mlp_sconv during quiet Guard"))?;
    let causal_q = collect_causal_downstream_queries(
        &skeleton.reader_query_bank,
        site,
        site_feeds_cross_loop_messages(skeleton.topology, site),
    )?;
    let nullspace_tol = mxfp8_dequant_nullspace_tol(d);

    for edit in &edits {
        let idx = edit.expert_index.as_usize();
        if edit.router_row.len() != d
            || idx >= stock_weights.nrows()
            || fit_biases.len() != stock_weights.nrows()
        {
            return Err(invalid("deployed router geometry differs from skeleton"));
        }
        let bias = f64::from(edit.router_bias);
        let audit = audit_router_bias_candidate(bias, &untouched_bias, None, 8, opts.eps_bg)?;
        if audit.is_deadlocked || audit.exceeds_bg_ceiling {
            return Err(invalid(format!(
                "quiet expert {idx} violates deployed bias window"
            )));
        }
        fit_biases[idx] = bias;

        // Materialize exact runtime-dequantized weights (`1x32` `MXFP8` on `L20..22`, `BF16` on `L23`),
        // matching `Inkling2LoopDequantizeExperts` bit-for-bit:
        let (wg_cols, wu_cols, wd_cols) = if is_mxfp8_expert_layer(layer) {
            dequantize_mxfp8_alcove_payload_cols(
                &edit.payload,
                d,
                skeleton.config.moe_intermediate_size,
            )?
        } else {
            let round_bf16 = |v: f32| f64::from(bf16::from_f32(v).to_f32());
            match &edit.payload {
                InklingAlcovePayload::SingleSlot {
                    w_gate,
                    w_up,
                    w_down,
                } => (
                    vec![w_gate.iter().copied().map(round_bf16).collect()],
                    vec![w_up.iter().copied().map(round_bf16).collect()],
                    vec![w_down.iter().copied().map(round_bf16).collect()],
                ),
                InklingAlcovePayload::MultiSlice {
                    active_slices,
                    w_gate,
                    w_up,
                    w_down,
                } => {
                    let s_cnt = active_slices.get();
                    let wg = (0..s_cnt)
                        .map(|s| {
                            w_gate[s * d..(s + 1) * d]
                                .iter()
                                .copied()
                                .map(round_bf16)
                                .collect()
                        })
                        .collect();
                    let wu = (0..s_cnt)
                        .map(|s| {
                            w_up[s * d..(s + 1) * d]
                                .iter()
                                .copied()
                                .map(round_bf16)
                                .collect()
                        })
                        .collect();
                    let wd = (0..s_cnt)
                        .map(|s| (0..d).map(|r| round_bf16(w_down[r * s_cnt + s])).collect())
                        .collect();
                    (wg, wu, wd)
                }
            }
        };

        // 1. Dequantized `w2` empirical outlier (`d_2027`) & causal `AttnRes` nullspace leak guard:
        for wd_col in &wd_cols {
            for &c in empirical_outlier_coords_for_dim(d) {
                if wd_col[c].abs() > 1e-12 {
                    return Err(invalid(format!(
                        "quiet expert {idx} dequantized w2 leaks into empirical outlier coordinate {c}"
                    )));
                }
            }
            let eff_delta: Vec<f64> = (0..d)
                .map(|r| sconv.cursor_gain_at(r) * wd_col[r])
                .collect();
            let step_l2 = l2_norm(&eff_delta);
            if step_l2 <= 1e-12 {
                return Err(invalid(format!(
                    "quiet expert {idx} dequantized w2 vanished after ShortConv gain"
                )));
            }
            if let Some(ref q_mat) = causal_q {
                for qr in 0..q_mat.nrows() {
                    let q_row = q_mat.row(qr);
                    let denom = step_l2 * l2_norm(q_row);
                    if denom > 1e-15 && (dot_f64(&eff_delta, q_row).abs() / denom) > nullspace_tol {
                        return Err(invalid(format!(
                            "quiet expert {idx} dequantized MXFP8 w2 exceeds causal AttnRes nullspace leak ceiling ({nullspace_tol:.1e})"
                        )));
                    }
                }
            }
        }

        // 2. `sham_c1` directional efficacy & Zener reverse-bias off-trigger silence on dequantized weights:
        for ((h, o), prev) in rows.iter().zip(predecessor) {
            if o.mlp_in.len() != d || prev.margin_cotangent.len() != d {
                return Err(invalid("quiet Guard observation width differs from skeleton"));
            }
            let mut delta_deq = vec![0.0_f64; d];
            let mut max_abs_act = 0.0_f64;
            for s in 0..wg_cols.len() {
                let g = dot_f64(&o.mlp_in, &wg_cols[s]);
                let u = dot_f64(&o.mlp_in, &wu_cols[s]);
                let act = softcapped_swiglu(g, u, INKLING_GATE_SOFTCAP, INKLING_UP_SOFTCAP);
                max_abs_act = max_abs_act.max(act.abs());
                for (r, slot_d) in delta_deq.iter_mut().enumerate() {
                    *slot_d += act * sconv.cursor_gain_at(r) * wd_cols[s][r];
                }
            }
            let is_room_target = matches!(h.pivot, Pivot::QuietAlcove(room)
                if room.expert_index().as_usize() == idx && prev.margin < knobs.target_margin);
            if is_room_target && dot_f64(&delta_deq, &prev.margin_cotangent) <= 1e-6 {
                return Err(invalid(format!(
                    "quiet expert {idx} failed sham_c1 directional Coda gain on dequantized MXFP8 weights at {}",
                    h.id
                )));
            }
            if h.pivot == Pivot::Background && max_abs_act > 0.10 {
                return Err(invalid(format!(
                    "quiet expert {idx} failed sham_c1 off-trigger Zener gate silence ({max_abs_act:.4e}) on dequantized MXFP8 weights at {}",
                    h.id
                )));
            }
        }
    }

    // 3. Worst-row `BF16` off-trigger perturbation (`Bf16WorstRow <= 0.35 * s_d`) & neutral Coda
    //    carrier log-partition mass drift (`<= 1e-4`) across Guard control histories:
    let mut bg_prev_rows = Vec::new();
    let mut bg_curr_rows = Vec::new();
    for ((h, o), prev) in rows.iter().zip(predecessor) {
        if !h.pivot.is_target() {
            if o.h_final.len() != d || prev.h_final.len() != d {
                return Err(invalid("quiet Guard control lacks full-width h_final"));
            }
            let mut diff_sq = 0.0_f64;
            let mut base_sq = 0.0_f64;
            for (&curr_v, &prev_v) in o.h_final.iter().zip(&prev.h_final) {
                let c_bf = f64::from(bf16::from_f32(curr_v as f32).to_f32());
                let p_bf = f64::from(bf16::from_f32(prev_v as f32).to_f32());
                diff_sq += (c_bf - p_bf) * (c_bf - p_bf);
                base_sq += p_bf * p_bf;
            }
            let s_d = base_sq.sqrt().max(1e-6);
            if diff_sq.sqrt() > 0.35 * s_d {
                return Err(invalid(format!(
                    "quiet alcove exceeds worst-row BF16 off-trigger ceiling at {}",
                    h.id
                )));
            }
            if h.pivot == Pivot::Background {
                bg_prev_rows.push(prev.h_final.as_slice());
                bg_curr_rows.push(o.h_final.as_slice());
            }
        }
    }
    if !bg_prev_rows.is_empty() {
        verify_quiet_guard_carrier_log_mass_drift(skeleton, &bg_prev_rows, &bg_curr_rows)?;
    }
    let mut certified = true;
    let mut receipt = BTreeMap::new();
    for expert in edited {
        let mut scores_pos = Vec::new();
        // Repeated cursors from one repository do not increase the number
        // of exchangeable controls in the finite-sample Vovk bound.
        let mut bg_by_repo = BTreeMap::<&str, f64>::new();
        for ((h, o), prev) in rows.iter().zip(predecessor) {
            let winners = o
                .router_top8
                .as_deref()
                .ok_or_else(|| invalid("missing actual deployed Top-8 observation"))?;
            let scores = o
                .router_scores
                .as_deref()
                .ok_or_else(|| invalid("missing deployed per-expert selection scores"))?;
            let target = matches!(h.pivot, Pivot::QuietAlcove(room)
                if room.expert_index().as_usize() == expert && prev.margin < knobs.target_margin);
            let margin = selection_margin(
                scores,
                winners,
                expert,
                &fit_biases,
                h.pivot == Pivot::Background,
                target,
            )
            .map_err(|reason| invalid(format!("quiet expert {expert} at {}: {reason}", h.id)))?;
            if target {
                scores_pos.push(margin);
            } else {
                bg_by_repo
                    .entry(&h.repo)
                    .and_modify(|s| *s = s.max(margin))
                    .or_insert(margin);
            }
        }
        let scores_bg: Vec<_> = bg_by_repo.into_values().collect();
        let label = format!("L{layer}.e{expert}");
        let report =
            ConformalGuardAudit::calibrate(&scores_bg, &scores_pos, knobs.conformal_alpha)?;
        certified &= report.certified();
        receipt.insert(label, report);
    }
    Ok((certified, receipt))
}

fn verify_quiet_guard_carrier_log_mass_drift(
    skeleton: &HydratedInklingSkeleton,
    prev_h_finals: &[&[f64]],
    curr_h_finals: &[&[f64]],
) -> Result<(), InklingCompilerError> {
    let Some(unembed_mat) = skeleton
        .special_lm_head_rows
        .as_ref()
        .or(skeleton.lexical_lm_head_rows.as_ref())
    else {
        return Ok(());
    };
    let d = skeleton.config.hidden_size;
    if unembed_mat.nrows() == 0 || unembed_mat.hidden_dim() != d {
        return Ok(());
    }
    let eps = VocabIsaCompileOptions::default().eps;
    let mean_carrier = |rows: &[&[f64]]| -> Result<Vec<f64>, InklingCompilerError> {
        let mut c = vec![0.0_f64; d];
        let inv = 1.0 / (rows.len() as f64);
        for row in rows {
            let y = weighted_rms_norm(row, &skeleton.final_norm_weight, eps)?;
            for (dst, val) in c.iter_mut().zip(y) {
                *dst += val * inv;
            }
        }
        Ok(c)
    };
    let c_prev = mean_carrier(prev_h_finals)?;
    let c_curr = mean_carrier(curr_h_finals)?;
    let log_mass = |carrier: &[f64]| -> f64 {
        let logits: Vec<f64> = (0..unembed_mat.nrows())
            .map(|r| {
                let z = dot_f64(carrier, unembed_mat.row(r));
                30.0 * (z / 30.0).tanh()
            })
            .collect();
        let max_z = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        max_z + logits.iter().map(|&z| (z - max_z).exp()).sum::<f64>().ln()
    };
    let drift = (log_mass(&c_curr) - log_mass(&c_prev)).abs();
    if !drift.is_finite() || drift > 1e-4 {
        return Err(invalid(format!(
            "quiet alcove neutral Guard Coda carrier log-mass drift ({drift:.3e}) exceeds 1e-4"
        )));
    }
    Ok(())
}

/// Compare the actual selected experts to the native post-sigmoid selection
/// scores. The eighth rival is the boundary for one expert to enter top-k.
fn selection_margin(
    scores: &[f64],
    winners: &[usize],
    expert: usize,
    biases: &[f64],
    background: bool,
    target: bool,
) -> Result<f64, &'static str> {
    if scores.len() != biases.len()
        || scores.len() < 9
        || expert >= scores.len()
        || scores
            .iter()
            .zip(biases)
            .any(|(s, b)| !(-1e-6..=1.0 + 1e-6).contains(&(s - b)))
    {
        return Err("invalid physical post-sigmoid router selection scores");
    }
    if winners.len() != 8
        || winners.iter().copied().collect::<BTreeSet<_>>().len() != 8
        || winners.iter().any(|&j| j >= scores.len())
    {
        return Err("invalid physical Top-8 router indices");
    }
    let weakest = winners
        .iter()
        .map(|&j| scores[j])
        .fold(f64::INFINITY, f64::min);
    if scores
        .iter()
        .enumerate()
        .any(|(j, &s)| !winners.contains(&j) && s > weakest + 1e-6)
    {
        return Err("native winners disagree with physical router scores");
    }
    let ceiling = StaticRouterOptions::quiet_alcove().bg_logit_ceiling;
    if background && scores[expert] - biases[expert] > 1.0 / (1.0 + (-ceiling).exp()) + 1e-6 {
        return Err("expert exceeds its background logit ceiling");
    }
    let rivals: Vec<_> = scores
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != expert)
        .map(|(_, &s)| s)
        .collect();
    let margin = scores[expert] - crate::router_and_diode::kth_largest(&rivals, 8);
    if winners.contains(&expert) != target || (target && margin <= 0.) || (!target && margin >= 0.)
    {
        return Err("native routing differs from the Guard obligation");
    }
    Ok(margin)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strict_finite_tail_requires_independent_repository_controls() {
        let exactly = vec![-1.; 199];
        let certified = ConformalGuardAudit::calibrate(&exactly, &[1.], 0.005).unwrap();
        assert!(certified.certified());
        let missing_one = ConformalGuardAudit::calibrate(&exactly[1..], &[1.], 0.005).unwrap();
        assert!(!missing_one.certified());
        assert_eq!(
            serde_json::from_value::<ConformalGuardAudit>(
                serde_json::to_value(&missing_one).unwrap()
            )
            .unwrap(),
            missing_one
        );
        assert!(ConformalGuardAudit::calibrate(&[], &[], 0.1).is_err());
    }

    #[test]
    fn router_guard_requires_measured_scores_winners_and_background_silence() {
        let bounds = [0.0; 10];
        let mut scores = [0.5; 10];
        scores[0] = 0.77;
        scores[1] = 0.003;
        scores[2] = 0.002;
        let winners = [0, 3, 4, 5, 6, 7, 8, 9];
        assert!(selection_margin(&scores, &winners, 0, &bounds, false, true).unwrap() > 0.);
        assert!(selection_margin(&scores, &winners, 1, &bounds, true, false).unwrap() < 0.);
        assert!(selection_margin(&scores, &winners, 0, &bounds, true, false).is_err());
        assert!(selection_margin(&scores, &winners, 1, &bounds, false, true).is_err());
        scores[1] = 0.07;
        assert!(selection_margin(&scores, &winners, 1, &bounds, true, false).is_err());
        scores[1] = 0.95;
        assert!(selection_margin(&scores, &winners, 0, &bounds, false, true).is_err());
        scores[1] = f64::NAN;
        assert!(selection_margin(&scores, &winners, 0, &bounds, false, true).is_err());
    }
}
