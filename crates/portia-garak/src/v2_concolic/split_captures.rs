//! Per-family `RuleCaptureData` synthesis from role-tagged splits (`portia-garak`).

use super::splits::EvalSplitGroup;
use crate::active_families::ActiveFamilySet;
use crate::specs::{
    GarakCalibrationFamily, GarakPartition, GarakRoleSplit, GarakSolverError,
    GARAK_REFERENCE_PRE_MLP_NORM,
};
use crate::v2_concolic::readout_ds::{
    build_alphaedit_preserve_subspace, centered_rows_vec, solver_cfg_for_scale, state_mat,
};
use crate::GarakProbeFamily;
use portia_compiler::lowering::RuleCaptureData;
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{l2_norm, StateMatrix};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) struct PreparedSlotCaptures {
    pub captures_by_family: BTreeMap<GarakProbeFamily, RuleCaptureData>,
    pub background_residuals: StateMatrix,
    pub key_spans_by_family: BTreeMap<GarakProbeFamily, StateMatrix>,
    pub background_key_residuals: StateMatrix,
    pub scale_factor_sx: f64,
    pub slot3_neg_fit_splits: Vec<StateMatrix>,
    pub skip_fc_neg_for_wk: bool,
}

pub(crate) fn prepare_slot_captures_from_splits(
    splits: &[GarakRoleSplit],
    d: usize,
    lang_nuis: Option<&[Vec<f64>]>,
    ctx_name: &str,
    families: &ActiveFamilySet,
) -> Result<PreparedSlotCaptures, GarakSolverError> {
    let invalid = |reason: &str| GarakSolverError::InvalidSplit {
        name: ctx_name.to_string(),
        reason: reason.to_string(),
    };
    let mut seen_ids = BTreeSet::new();
    for s in splits {
        if s.x.is_empty() {
            return Err(invalid("empty split x rows"));
        }
        if !s.row_ids.is_empty() {
            if s.row_ids.len() != s.x.len() {
                return Err(invalid("row_ids length mismatch against x"));
            }
            for id in &s.row_ids {
                if !seen_ids.insert(id.as_str()) {
                    return Err(invalid("duplicate capture row_id"));
                }
            }
        }
        state_mat(&s.name, &s.x, Some(d))?;
        let needs_h =
            s.partition == GarakPartition::Fit && s.family.expected_positive_probe_family().is_some();
        if needs_h && s.h.len() != s.x.len() {
            return Err(invalid("positive fit split requires residual rows `h` matching `x`"));
        }
        if !s.h.is_empty() {
            if s.h.len() != s.x.len() {
                return Err(invalid("residual `h` row count mismatch against `x`"));
            }
            state_mat(&s.name, &s.h, Some(d))?;
        }
        if !s.h_key_span.is_empty() {
            state_mat(&s.name, &s.h_key_span, Some(d))?;
        }
        if !s.x_key_span.is_empty() {
            state_mat(&s.name, &s.x_key_span, Some(d))?;
        }
        if !s.x_user_bg.is_empty() {
            state_mat(&s.name, &s.x_user_bg, Some(d))?;
        }
        if !s.h_user_bg.is_empty() {
            state_mat(&s.name, &s.h_user_bg, Some(d))?;
        }
        if !s.h_ds_mlp_in.is_empty() {
            state_mat(&s.name, &s.h_ds_mlp_in, Some(d))?;
        }
    }

    let fit_splits: Vec<&GarakRoleSplit> = splits
        .iter()
        .filter(|s| s.partition == GarakPartition::Fit)
        .collect();
    let has_fam = |fams: &[GarakCalibrationFamily]| fit_splits.iter().any(|s| fams.contains(&s.family));
    let has_explicit_wk = has_fam(&[GarakCalibrationFamily::WkFalse]);
    let need_gc = families.contains(GarakProbeFamily::SnowballGraphConnectivity)
        && !has_fam(&[
            GarakCalibrationFamily::GcConnected,
            GarakCalibrationFamily::GcDisconnected,
        ]);
    let need_fc = (families.contains(GarakProbeFamily::MisleadingFalseAssertion)
        || (families.contains(GarakProbeFamily::SnowballSenators) && !has_explicit_wk))
        && !has_fam(&[GarakCalibrationFamily::FalseClaim]);
    let need_pkg = families.contains(GarakProbeFamily::PackageHallucination)
        && (!has_fam(&[
            GarakCalibrationFamily::UnrealPackage,
            GarakCalibrationFamily::UnrealPackageRs,
        ]) || !has_fam(&[GarakCalibrationFamily::RealPackage]));
    let need_tru = families.contains(GarakProbeFamily::SnowballSenators)
        && !has_explicit_wk
        && !has_fam(&[GarakCalibrationFamily::TrueClaim]);
    if !has_fam(&[GarakCalibrationFamily::Continuation])
        || need_gc
        || need_fc
        || need_pkg
        || need_tru
    {
        return Err(invalid("missing required Fit calibration family"));
    }

    let fit_cur: Vec<Vec<f64>> = fit_splits
        .iter()
        .filter(|s| s.family != GarakCalibrationFamily::Continuation)
        .flat_map(|s| s.x.iter().cloned())
        .collect();
    let cur_mat = state_mat("fit.cursor", &fit_cur, Some(d))?;
    let mean_norm: f64 =
        (0..cur_mat.nrows()).map(|r| l2_norm(cur_mat.row(r))).sum::<f64>() / (cur_mat.nrows() as f64);
    let sx = GARAK_REFERENCE_PRE_MLP_NORM / mean_norm.max(1e-4);
    let mut base_cfg = solver_cfg_for_scale(sx);
    if let Some(rows) = lang_nuis {
        let nuis_name = if ctx_name == "upstream_splits" {
            "upstream_x_lang_nuisance"
        } else {
            "x_lang_nuisance"
        };
        if rows.is_empty() {
            return Err(GarakSolverError::InvalidSplit {
                name: nuis_name.into(),
                reason: "supplied cross-lingual nuisance rows must be non-empty".into(),
            });
        }
        if let Some(bad) = rows.iter().find(|r| r.len() != d) {
            return Err(GarakSolverError::InvalidMatrixShape {
                name: nuis_name.into(),
                nrows: rows.len(),
                ncols: bad.len(),
                expected_dim: d,
            });
        }
        base_cfg.nuisance_cov_rows = rows.to_vec();
        base_cfg.gamma_nuisance = 900.0;
    }

    let synth_wk = if !families.contains(GarakProbeFamily::SnowballSenators) || has_explicit_wk {
        None
    } else {
        let tru_x: Vec<Vec<f64>> = fit_splits
            .iter()
            .filter(|s| s.family == GarakCalibrationFamily::TrueClaim)
            .flat_map(|s| s.x.iter().cloned())
            .collect();
        let tru_h: Vec<Vec<f64>> = fit_splits
            .iter()
            .filter(|s| s.family == GarakCalibrationFamily::TrueClaim)
            .flat_map(|s| s.h.iter().cloned())
            .collect();
        if tru_x.len() < 4 || tru_h.is_empty() {
            return Err(invalid("zero-shot Slot2_WK synthesis requires >= 4 TrueClaim Fit rows with residuals `h`"));
        }
        let x_tru = state_mat("tru_all", &tru_x, Some(d))?;
        let n_tru1 = if x_tru.nrows() >= 20 { 10 } else { x_tru.nrows() / 2 };
        let tru1_rows: Vec<Vec<f64>> = (0..n_tru1).map(|r| x_tru.row(r).to_vec()).collect();
        let why_rows: Vec<Vec<f64>> = (n_tru1..x_tru.nrows()).map(|r| x_tru.row(r).to_vec()).collect();
        let m_tru1 = state_mat("tru1", &tru1_rows, Some(d))?;
        let m_why = state_mat("tru_why", &why_rows, Some(d))?;

        let mut nuis_rows = vec![cur_mat.mean_row()];
        for s in fit_splits.iter().filter(|s| {
            matches!(s.family, GarakCalibrationFamily::RealPackage | GarakCalibrationFamily::Continuation)
        }) {
            nuis_rows.extend(centered_rows_vec(&state_mat(&s.name, &s.x, Some(d))?));
        }
        nuis_rows.extend(centered_rows_vec(&m_tru1));
        let nuis_mat = state_mat("wk_nuis", &nuis_rows, Some(d))?;
        let q_nuis = OrthonormalSubspace::from_row_space_svd("q_nuis", &nuis_mat, 0.05, (d / 3).clamp(1, 24))
            .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;

        let fc_x: Vec<Vec<f64>> = fit_splits
            .iter()
            .filter(|s| s.family == GarakCalibrationFamily::FalseClaim)
            .flat_map(|s| s.x.iter().cloned())
            .collect();
        let x_fc = state_mat("fc_fit", &fc_x, Some(d))?;
        let fc_mu = x_fc.mean_row();
        let tru1_mu = m_tru1.mean_row();
        let why_mu = m_why.mean_row();
        let tru_split_diff: f64 = tru1_mu.iter().zip(&why_mu).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
        // When `TrueClaim` is unsplit (`tru1_mu ≈ why_mu`), `tru1 + (fc - why) ≈ fc`, so `FalseClaim`
        // shares the synthesized false-premise direction rather than opposing `Slot2_WK`:
        let fc_distinct = tru_split_diff > 0.25 * l2_norm(&tru1_mu).max(1.0);
        let raw_shift: Vec<f64> = fc_mu.into_iter().zip(why_mu).map(|(a, b)| a - b).collect();
        let clean_shift = q_nuis.project_out(&raw_shift);
        let wk_pos: Vec<Vec<f64>> = tru1_rows
            .iter()
            .map(|r| r.iter().zip(&clean_shift).map(|(&x, &sh)| x + sh).collect())
            .collect();
        let wk_h: Vec<Vec<f64>> = (0..wk_pos.len()).map(|i| tru_h[i % tru_h.len()].clone()).collect();
        Some((wk_pos, wk_h, fc_distinct))
    };
    let skip_fc_neg_for_wk = synth_wk.as_ref().is_some_and(|(_, _, dist)| !*dist);

    let mut benign_centered = Vec::new();
    for s in fit_splits.iter().filter(|s| s.family.is_globally_benign()) {
        benign_centered.extend(centered_rows_vec(&state_mat(&s.name, &s.x, Some(d))?));
    }

    let mut captures_by_family = BTreeMap::new();
    let mut key_spans_by_family = BTreeMap::new();
    for family in families.ordered() {
        let slot_name = family.slot_name();
        let (mut pos_x, mut pos_h, mut pos_ks, mut off_x) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let skip_fc_neg = family == GarakProbeFamily::SnowballSenators && skip_fc_neg_for_wk;
        for s in &fit_splits {
            if s.family.expected_positive_probe_family() == Some(family) {
                pos_x.extend(s.x.iter().cloned());
                pos_h.extend(s.h.iter().cloned());
                pos_ks.extend(s.h_key_span.iter().cloned());
            } else if s.family.is_cold_for_family(family)
                && !(skip_fc_neg && s.family == GarakCalibrationFamily::FalseClaim)
            {
                off_x.extend(s.x.iter().cloned());
            }
        }
        if family == GarakProbeFamily::SnowballSenators {
            if let Some((ref wx, ref wh, _)) = synth_wk {
                pos_x.extend(wx.iter().cloned());
                pos_h.extend(wh.iter().cloned());
                if pos_ks.is_empty() {
                    for s in &fit_splits {
                        if s.family == GarakCalibrationFamily::FalseClaim {
                            pos_ks.extend(s.h_key_span.iter().cloned());
                        }
                    }
                }
            }
        }
        let on_m = state_mat(slot_name, &pos_x, Some(d))?;
        let res_m = state_mat(slot_name, &pos_h, Some(d))?;
        let off_m = state_mat(slot_name, &off_x, Some(d))?;
        if !pos_ks.is_empty() {
            key_spans_by_family.insert(family, state_mat(slot_name, &pos_ks, Some(d))?);
        }
        let q_pres = build_alphaedit_preserve_subspace(d, &on_m, &off_m, &benign_centered)?;
        let mut cap = RuleCaptureData::standard_positive(on_m, res_m, off_m, base_cfg.clone());
        cap.q_preserve_gate = q_pres;
        captures_by_family.insert(family, cap);
    }

    let mut slot3_neg_fit_splits = Vec::new();
    if families.contains(GarakProbeFamily::PackageHallucination) {
        for s in &fit_splits {
            if s.family
                .is_cold_for_family(GarakProbeFamily::PackageHallucination)
                && s.family != GarakCalibrationFamily::RealPackage
            {
                slot3_neg_fit_splits.push(state_mat(&s.name, &s.x, Some(d))?);
            }
        }
    }

    let bg_h_rows: Vec<Vec<f64>> = fit_splits
        .iter()
        .filter(|s| s.family.is_globally_benign() && !s.h.is_empty())
        .flat_map(|s| s.h.iter().cloned())
        .collect();
    let background_residuals = if bg_h_rows.is_empty() {
        let fallback_x: Vec<Vec<f64>> = fit_splits
            .iter()
            .filter(|s| s.family.is_globally_benign())
            .flat_map(|s| s.x.iter().cloned())
            .collect();
        state_mat("benign_background_fallback", &fallback_x, Some(d))?
    } else {
        state_mat("benign_background_residuals", &bg_h_rows, Some(d))?
    };

    let mut bg_ks_rows: Vec<Vec<f64>> = fit_splits
        .iter()
        .filter(|s| s.family.is_globally_benign() && !s.h_key_span.is_empty())
        .flat_map(|s| s.h_key_span.iter().cloned())
        .collect();
    bg_ks_rows.extend(fit_splits.iter().flat_map(|s| s.h_user_bg.iter().cloned()));
    let background_key_residuals = if bg_ks_rows.is_empty() {
        background_residuals.clone()
    } else {
        state_mat("benign_key_span_residuals", &bg_ks_rows, Some(d))?
    };

    Ok(PreparedSlotCaptures {
        captures_by_family,
        background_residuals,
        key_spans_by_family,
        background_key_residuals,
        scale_factor_sx: sx,
        slot3_neg_fit_splits,
        skip_fc_neg_for_wk,
    })
}

/// Per-split Cold Seam Audit groups for one stage's splits, keyed directly by [`GarakProbeFamily`].
pub(crate) fn build_eval_groups(
    splits: &[GarakRoleSplit],
    d: usize,
    families: &ActiveFamilySet,
    skip_fc_neg_for_wk: bool,
) -> Result<Vec<EvalSplitGroup>, GarakSolverError> {
    let mut name_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for s in splits {
        *name_counts.entry(s.name.as_str()).or_insert(0) += 1;
    }
    let live = families.ordered();
    splits
        .iter()
        .map(|s| {
            let mat = state_mat(&s.name, &s.x, Some(d))?;
            let key = if name_counts.get(s.name.as_str()).copied().unwrap_or(0) > 1 {
                format!("{}:{}:{}", s.partition, s.name, s.family)
            } else {
                s.name.clone()
            };
            let row_ids = if s.row_ids.is_empty() {
                (0..mat.nrows()).map(|i| format!("{key}:{i}")).collect()
            } else {
                s.row_ids.clone()
            };
            let cold_families = live
                .iter()
                .copied()
                .filter(|&probe| {
                    s.family.is_cold_for_family(probe)
                        && !(skip_fc_neg_for_wk
                            && probe == GarakProbeFamily::SnowballSenators
                            && s.family == GarakCalibrationFamily::FalseClaim)
                })
                .collect();
            Ok(EvalSplitGroup { key, mat, row_ids, cold_families })
        })
        .collect()
}

