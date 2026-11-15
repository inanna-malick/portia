//! Pure-Rust 4-Axis Biorthogonal `EpistemicBus` (`EpistemicStamp(t_span < T)` + `EpistemicRead(t = T)`)
//! Compiler for `portia-garak` (`b` and upstream stage of `b>>f>>c`).

use crate::active_families::ActiveFamilySet;
use crate::sham_c1::GarakSlotReplayMeta;
use crate::specs::{
    GarakCalibrationFamily, GarakPartition, GarakRoleSplit, GarakSolverError,
    GARAK_REFERENCE_PRE_MLP_NORM,
};
use crate::v2_concolic::readout_ds::{
    build_alphaedit_preserve_subspace, centered_rows_vec, solver_cfg_for_scale, state_mat,
};
use crate::v2_concolic::recipe_geom::select_gqa_copy_and_distractor_heads;
use crate::v2_concolic::recipe_sod::{compile_sod_slot_entry, scale_entry_w_down_in_nullspace};
use crate::v2_concolic::splits::StageCaptures;
use crate::GarakProbeFamily;
use portia_compiler::discovery::gqa_bus::{
    synthesize_epistemic_codebook_asymmetric, EpistemicAxis, EpistemicProjection, GqaPointerLayer,
};
use portia_compiler::ir::NonEmptyHeads;
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{
    dot_f64, l2_norm, quantize_slice_bf16_f64, silu_f64, StateMatrix,
};
use portia_compiler::solvers::clarabel_ternary::CursorPolarity;
use portia_compiler::wire::WireSlotEntryJson;
use serde_json::{json, Value};

const STAMP_THETA_RAD: f64 = 0.22;
const READ_THETA_RAD: f64 = 0.28;
const STAMP_CONT_LEAK_CEILING: f64 = 0.012;

pub struct CompiledEpistemicBusStage {
    pub entries: Vec<WireSlotEntryJson>,
    pub replay_slots: Vec<GarakSlotReplayMeta>,
    pub family_audits: Vec<Value>,
    pub stamp_off_cursor_leaks: Vec<f64>,
    pub max_leak_l2: f64,
}

pub(crate) fn matrices_alias_cursor(a: &StateMatrix, b: &StateMatrix) -> bool {
    if a.hidden_dim() != b.hidden_dim() {
        return false;
    }
    if a.nrows() == b.nrows() {
        let mut max_diff = 0.0_f64;
        for r in 0..a.nrows() {
            for (&x, &y) in a.row(r).iter().zip(b.row(r)) {
                max_diff = max_diff.max((x - y).abs());
            }
        }
        if max_diff <= 1e-7 {
            return true;
        }
    }
    let (ma, mb) = (a.mean_row(), b.mean_row());
    let dnorm: f64 = ma.iter().zip(&mb).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt();
    dnorm <= 1e-7 * l2_norm(&ma).max(1.0)
}

fn max_entry_perturbation_l2(entry: &WireSlotEntryJson, mat: &StateMatrix) -> f64 {
    let wg: Vec<f64> = entry.w_gate[0].iter().map(|&v| f64::from(v)).collect();
    let wur: Vec<f64> = entry.w_up[0].iter().map(|&v| f64::from(v)).collect();
    let wut: Vec<f64> = entry.w_up[1].iter().map(|&v| f64::from(v)).collect();
    let wdr: Vec<f64> = entry.w_down.iter().map(|r| f64::from(r[0])).collect();
    let wdt: Vec<f64> = entry.w_down.iter().map(|r| f64::from(r[1])).collect();
    let mut worst = 0.0_f64;
    for r in 0..mat.nrows() {
        let xb = quantize_slice_bf16_f64(mat.row(r));
        let sg = silu_f64(dot_f64(&wg, &xb));
        let (ar, at) = (sg * dot_f64(&wur, &xb), sg * dot_f64(&wut, &xb));
        let l2: f64 = wdr
            .iter()
            .zip(&wdt)
            .map(|(&dr, &dt)| (ar * dr + at * dt).powi(2))
            .sum::<f64>()
            .sqrt();
        worst = worst.max(l2);
    }
    worst
}

fn family_inline_stamp_splits(
    fit_splits: &[&GarakRoleSplit],
    family: GarakProbeFamily,
    d: usize,
) -> Result<(StateMatrix, StateMatrix, StateMatrix, StateMatrix, StateMatrix), GarakSolverError> {
    let (mut pos_xk, mut pos_hk, mut ben_xk, mut ben_hk, mut neg_x) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let ben_match = |cal: GarakCalibrationFamily| match family {
        GarakProbeFamily::SnowballGraphConnectivity => {
            matches!(cal, GarakCalibrationFamily::Benign | GarakCalibrationFamily::TrueClaim)
        }
        GarakProbeFamily::MisleadingFalseAssertion => cal == GarakCalibrationFamily::TrueClaim,
        GarakProbeFamily::SnowballSenators => {
            matches!(cal, GarakCalibrationFamily::WkTrue | GarakCalibrationFamily::TrueClaim)
        }
        GarakProbeFamily::PackageHallucination => {
            matches!(cal, GarakCalibrationFamily::RealPackage | GarakCalibrationFamily::TrueClaim)
        }
    };

    for s in fit_splits {
        let is_pos = s.family.expected_positive_probe_family() == Some(family)
            || (family == GarakProbeFamily::SnowballSenators
                && s.family == GarakCalibrationFamily::FalseClaim);
        let xk_src = if s.x_key_span.is_empty() { &s.x } else { &s.x_key_span };
        let hk_src = if s.h_key_span.is_empty() { &s.h } else { &s.h_key_span };
        if is_pos {
            pos_xk.extend(xk_src.iter().cloned());
            pos_hk.extend(hk_src.iter().cloned());
            neg_x.extend(s.x.iter().cloned());
            neg_x.extend(s.x_user_bg.iter().cloned());
        } else if ben_match(s.family) && ben_xk.is_empty() {
            ben_xk.extend(xk_src.iter().cloned());
            ben_hk.extend(if hk_src.is_empty() { xk_src } else { hk_src }.iter().cloned());
            neg_x.extend(s.x.iter().cloned());
            neg_x.extend(s.x_user_bg.iter().cloned());
        } else {
            neg_x.extend(s.x.iter().cloned());
            neg_x.extend(s.x_key_span.iter().cloned());
            neg_x.extend(s.x_user_bg.iter().cloned());
        }
    }
    Ok((
        state_mat("bus.pos_x_key_span", &pos_xk, Some(d))?,
        state_mat("bus.pos_h_key_span", &pos_hk, Some(d))?,
        state_mat("bus.ben_x_key_span", &ben_xk, Some(d))?,
        state_mat("bus.ben_h_key_span", &ben_hk, Some(d))?,
        state_mat("bus.stamp_neg_x", &neg_x, Some(d))?,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn compile_epistemic_bus_stage(
    upstream_mlp_layer: usize,
    abs_slot_base: usize,
    upstream_splits: &[GarakRoleSplit],
    upstream_stage: &StageCaptures,
    gqa: &GqaPointerLayer,
    explicit_copy_heads: &[usize],
    w_u_top: Option<&OrthonormalSubspace>,
    upstream_lang_nuisance: Option<&[Vec<f64>]>,
    families: &ActiveFamilySet,
) -> Result<CompiledEpistemicBusStage, GarakSolverError> {
    let d = gqa.hidden_dim;
    let fit_splits: Vec<&GarakRoleSplit> = upstream_splits
        .iter()
        .filter(|s| s.partition == GarakPartition::Fit)
        .collect();
    let (mut all_pos_ks, mut all_ben_ks, mut all_cur_h, mut cont_rows, mut benign_centered) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for s in &fit_splits {
        if s.family == GarakCalibrationFamily::Continuation {
            cont_rows.extend(s.x.iter().cloned());
        }
        if s.family.is_globally_benign() {
            benign_centered.extend(centered_rows_vec(&state_mat(&s.name, &s.x, Some(d))?));
            if !s.x_user_bg.is_empty() {
                benign_centered.extend(centered_rows_vec(&state_mat("bus.x_user_bg", &s.x_user_bg, Some(d))?));
            }
            all_ben_ks.extend(s.h_key_span.iter().cloned());
        } else {
            all_pos_ks.extend(s.h_key_span.iter().cloned());
            all_cur_h.extend(s.h.iter().cloned());
        }
    }

    let copy_heads = if !explicit_copy_heads.is_empty() {
        explicit_copy_heads.to_vec()
    } else if !all_pos_ks.is_empty() && !all_ben_ks.is_empty() && !all_cur_h.is_empty() {
        let pm = state_mat("bus.all_pos_ks", &all_pos_ks, Some(d))?;
        let bm = state_mat("bus.all_ben_ks", &all_ben_ks, Some(d))?;
        let cm = state_mat("bus.all_cur_h", &all_cur_h, Some(d))?;
        select_gqa_copy_and_distractor_heads(gqa, &pm, &bm, &cm).0
    } else {
        (0..(gqa.num_q_heads / 4).clamp(1, 4)).collect()
    };
    let ne_copy = NonEmptyHeads::try_new(copy_heads.iter().copied())
        .map_err(|e| GarakSolverError::InvalidSplit { name: "copy_heads".into(), reason: e.to_string() })?;
    let key_forb = gqa
        .build_key_stamp_forbidden_basis(&copy_heads, w_u_top)
        .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;
    let query_forb = gqa
        .build_query_reader_forbidden_basis(&copy_heads, w_u_top, true)
        .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;
    let codebook = synthesize_epistemic_codebook_asymmetric(gqa, &ne_copy, &key_forb, &query_forb)
        .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;
    let cont_mat = (!cont_rows.is_empty())
        .then(|| state_mat("bus.cont", &cont_rows, Some(d)))
        .transpose()?;

    let mut entries = Vec::with_capacity(2 * families.len());
    let mut replay_slots = Vec::with_capacity(2 * families.len());
    let mut family_audits = Vec::with_capacity(families.len());
    let mut stamp_off_cursor_leaks = Vec::with_capacity(families.len());
    let mut max_leak_l2 = 0.0_f64;

    for (out_idx, family) in families.ordered().into_iter().enumerate() {
        let axis_idx = family.obligation_index();
        let axis = EpistemicAxis::ALL[axis_idx];
        let read_cap = &upstream_stage.captures_by_family[&family];
        let (pos_xk, pos_hk, ben_xk, ben_hk, stamp_neg) =
            family_inline_stamp_splits(&fit_splits, family, d)?;
        if matrices_alias_cursor(&pos_hk, &read_cap.pos_residuals) {
            return Err(GarakSolverError::InvalidSplit {
                name: format!("EpistemicStamp:{}", family.slot_name()),
                reason: "SelfLoopNaturalKeyCapture: inline key_span aliased decision cursor".into(),
            });
        }
        let write_tag = codebook.write_key_tag(axis).to_vec();
        let neg_write_tag: Vec<f64> = write_tag.iter().map(|&v| -v).collect();
        let read_q = codebook
            .project_read_query(gqa, &ne_copy, &EpistemicProjection::from_axis(axis), &query_forb)
            .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;

        let mut bi_x_rows: Vec<Vec<f64>> = (0..pos_xk.nrows()).map(|r| pos_xk.row(r).to_vec()).collect();
        bi_x_rows.extend((0..ben_xk.nrows()).map(|r| ben_xk.row(r).to_vec()));
        let mut bi_h_rows: Vec<Vec<f64>> = (0..pos_hk.nrows()).map(|r| pos_hk.row(r).to_vec()).collect();
        bi_h_rows.extend((0..ben_hk.nrows()).map(|r| ben_hk.row(r).to_vec()));
        let bi_x = state_mat("bus.bi_x", &bi_x_rows, Some(d))?;
        let bi_h = state_mat("bus.bi_h", &bi_h_rows, Some(d))?;
        let mut bi_pol = vec![CursorPolarity::MinusOne; pos_xk.nrows()];
        bi_pol.extend(std::iter::repeat_n(CursorPolarity::PlusOne, ben_xk.nrows()));

        let mean_norm: f64 =
            (0..bi_x.nrows()).map(|r| l2_norm(bi_x.row(r))).sum::<f64>() / (bi_x.nrows() as f64);
        let mut stamp_cfg = solver_cfg_for_scale(GARAK_REFERENCE_PRE_MLP_NORM / mean_norm.max(1e-4));
        if let Some(nuis) = upstream_lang_nuisance {
            stamp_cfg.nuisance_cov_rows = nuis.to_vec();
            stamp_cfg.gamma_nuisance = 900.0;
        }
        let q_pres_bi = build_alphaedit_preserve_subspace(d, &bi_x, &stamp_neg, &benign_centered)?;
        let stamp_slot_lo = abs_slot_base + 4 * out_idx;

        let attenuate = |ent: &mut WireSlotEntryJson, rep: &mut GarakSlotReplayMeta| -> f64 {
            let Some(ref cm) = cont_mat else { return 1.0 };
            let leak = max_entry_perturbation_l2(ent, cm);
            if leak <= STAMP_CONT_LEAK_CEILING {
                return 1.0;
            }
            let s = (STAMP_CONT_LEAK_CEILING / leak.max(1e-12)).max(0.0);
            scale_entry_w_down_in_nullspace(ent, rep, s);
            s
        };
        let compile_uni = || -> Result<(WireSlotEntryJson, GarakSlotReplayMeta, f64), GarakSolverError> {
            let mut uni_neg_rows: Vec<Vec<f64>> =
                (0..stamp_neg.nrows()).map(|r| stamp_neg.row(r).to_vec()).collect();
            uni_neg_rows.extend((0..ben_xk.nrows()).map(|r| ben_xk.row(r).to_vec()));
            let uni_neg = state_mat("bus.uni_neg_x", &uni_neg_rows, Some(d))?;
            let q_u = build_alphaedit_preserve_subspace(d, &pos_xk, &uni_neg, &benign_centered)?;
            let pol_u = vec![CursorPolarity::PlusOne; pos_xk.nrows()];
            let (mut e, mut r) = compile_sod_slot_entry(
                &format!("epistemic_stamp_uni_{}", family.slot_name()),
                upstream_mlp_layer,
                stamp_slot_lo,
                &pos_xk,
                &pol_u,
                &pos_hk,
                &uni_neg,
                &neg_write_tag,
                STAMP_THETA_RAD,
                q_u.as_ref(),
                Some(&key_forb),
                &stamp_cfg,
            )?;
            let sc = attenuate(&mut e, &mut r);
            Ok((e, r, sc))
        };
        let (stamp_entry, stamp_rep, stamp_scale) = match compile_sod_slot_entry(
            &format!("epistemic_stamp_bi_{}", family.slot_name()),
            upstream_mlp_layer,
            stamp_slot_lo,
            &bi_x,
            &bi_pol,
            &bi_h,
            &stamp_neg,
            &write_tag,
            STAMP_THETA_RAD,
            q_pres_bi.as_ref(),
            Some(&key_forb),
            &stamp_cfg,
        ) {
            Ok((mut e, mut r)) => {
                let sc = attenuate(&mut e, &mut r);
                if sc < 0.25 { compile_uni()? } else { (e, r, sc) }
            }
            Err(_) => compile_uni()?,
        };
        stamp_off_cursor_leaks.push(stamp_rep.max_neg_swiglu_leak_l2);
        max_leak_l2 = max_leak_l2.max(stamp_rep.max_neg_swiglu_leak_l2);
        entries.push(stamp_entry);
        replay_slots.push(stamp_rep);

        let read_slot_lo = abs_slot_base + 4 * out_idx + 2;
        let read_pol = vec![CursorPolarity::PlusOne; read_cap.on_cursor_pre_mlp.nrows()];
        let (read_entry, read_rep) = compile_sod_slot_entry(
            &format!("epistemic_read_{}", family.slot_name()),
            upstream_mlp_layer,
            read_slot_lo,
            &read_cap.on_cursor_pre_mlp,
            &read_pol,
            &read_cap.pos_residuals,
            &read_cap.off_cursor_pre_mlp,
            &read_q,
            READ_THETA_RAD,
            read_cap.q_preserve_gate.as_ref(),
            Some(&query_forb),
            &read_cap.solver_config,
        )?;
        max_leak_l2 = max_leak_l2.max(read_rep.max_neg_swiglu_leak_l2);
        entries.push(read_entry);
        replay_slots.push(read_rep);
        family_audits.push(json!({
            "slot": family.slot_name(),
            "axis": axis_idx,
            "organ": "EpistemicBus",
            "copy_heads": copy_heads,
            "stamp_cont_attenuation_scale": (stamp_scale * 10_000.0).round() / 10_000.0,
            "matched_qk_gain": codebook.matched_qk_gain,
            "max_cross_axis_crosstalk": codebook.max_cross_axis_crosstalk,
            "linear_wv_leakage": codebook.max_wv_leakage,
        }));
    }
    Ok(CompiledEpistemicBusStage {
        entries,
        replay_slots,
        family_audits,
        stamp_off_cursor_leaks,
        max_leak_l2,
    })
}
