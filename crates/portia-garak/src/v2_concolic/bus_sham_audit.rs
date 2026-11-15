//! Full Cold Seam Audit for `EpistemicBus` (`EpistemicStamp` + `EpistemicRead`) and
//! matched-column-norm `sham_c1` manifests (`v2_concolic::bus_sham_audit`).

use crate::sham_c1::{build_matched_sham_c1_manifest, GarakShamC1Audit, GarakShamC1Request};
use crate::specs::{
    GarakCalibrationFamily, GarakDiagnosticSplitRole, GarakPartition, GarakRoleSplit,
    GarakSlotDiagnosticCell, GarakSolverError,
};
use crate::v2_concolic::audit::{
    audit_gates_and_cold_splits, eval_combined_cold_entries_l2_max, round_dec, slot_key,
    AuditedGarakMetrics,
};
use crate::v2_concolic::readout_ds::state_mat;
use crate::v2_concolic::split_captures::build_eval_groups;
use crate::v2_concolic::splits::{EvalSplitGroup, PreparedGarakStages};
use crate::v2_concolic::verified::GarakStageKind;
use crate::{ActiveFamilySet, GarakProbeFamily};
use portia_compiler::numerics::StateMatrix;
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use std::collections::BTreeMap;

/// Full Cold Seam Audit across BOTH `EpistemicStamp` (`step_by(2)`) and `EpistemicRead`
/// (`skip(1).step_by(2)`) entries in `MLP[L_ptr]`, plus their joint constructive cold sum.
pub(crate) fn audit_epistemic_bus_and_cold_splits(
    bus_entries: &[WireSlotEntryJson],
    stamp_off_cursor_leaks: Option<&[f64]>,
    families: &ActiveFamilySet,
    lang_nuisance: Option<&[Vec<f64>]>,
    slot3_neg_fit_splits: &[StateMatrix],
    eval_groups: &[EvalSplitGroup],
) -> Result<AuditedGarakMetrics, GarakSolverError> {
    let live = families.ordered();
    if bus_entries.len() != 2 * live.len() {
        return Err(GarakSolverError::ManifestIntegrity(format!(
            "EpistemicBus stage compiled {} entries for {} live families ({})",
            bus_entries.len(),
            live.len(),
            families
        )));
    }
    let stamp_entries: Vec<WireSlotEntryJson> = bus_entries.iter().step_by(2).cloned().collect();
    let read_entries: Vec<WireSlotEntryJson> =
        bus_entries.iter().skip(1).step_by(2).cloned().collect();

    let mut stamp_m = audit_gates_and_cold_splits(
        GarakStageKind::Stamp,
        &stamp_entries,
        families,
        lang_nuisance,
        slot3_neg_fit_splits,
        eval_groups,
    )?;
    if let Some(off_leaks) = stamp_off_cursor_leaks {
        for (family, &off_leak) in live.iter().zip(off_leaks) {
            stamp_m.guard_bg_max = stamp_m.guard_bg_max.max(off_leak);
            if let Some(cells) = stamp_m
                .slot_diagnostics
                .get_mut(&slot_key(GarakStageKind::Stamp, *family))
            {
                cells.insert(
                    "stamp_off_cursor_fit".into(),
                    GarakSlotDiagnosticCell {
                        fire_pct: 0.0,
                        mean: 0.0,
                        abs_max: round_dec(off_leak, 4),
                        worst_row_id: None,
                        worst_signed_activation: 0.0,
                        role: GarakDiagnosticSplitRole::ColdGuard,
                        rows: 0,
                    },
                );
            }
        }
    }

    let read_m = audit_gates_and_cold_splits(
        GarakStageKind::Pointer,
        &read_entries,
        families,
        lang_nuisance,
        slot3_neg_fit_splits,
        eval_groups,
    )?;
    let joint_cold_max = eval_combined_cold_entries_l2_max(bus_entries, &live, eval_groups);

    let lang_leak = match (stamp_m.lang_leak, read_m.lang_leak) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let slot3_pkg_negative_gate_max = match (
        stamp_m.slot3_pkg_negative_gate_max,
        read_m.slot3_pkg_negative_gate_max,
    ) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let mut slot_diagnostics = stamp_m.slot_diagnostics;
    slot_diagnostics.extend(read_m.slot_diagnostics);

    Ok(AuditedGarakMetrics {
        lang_leak,
        slot3_pkg_negative_gate_max,
        guard_bg_max: stamp_m
            .guard_bg_max
            .max(read_m.guard_bg_max)
            .max(joint_cold_max),
        slot_diagnostics,
    })
}

fn audit_single_mounted_sham_layer(
    stage_if_single_slot: GarakStageKind,
    entries: &[WireSlotEntryJson],
    families: &ActiveFamilySet,
    lang_nuisance: Option<&[Vec<f64>]>,
    slot3_neg_fit_splits: &[StateMatrix],
    eval_groups: &[EvalSplitGroup],
) -> Result<AuditedGarakMetrics, GarakSolverError> {
    if entries.len() == 2 * families.len() {
        audit_epistemic_bus_and_cold_splits(
            entries,
            None,
            families,
            lang_nuisance,
            slot3_neg_fit_splits,
            eval_groups,
        )
    } else {
        audit_gates_and_cold_splits(
            stage_if_single_slot,
            entries,
            families,
            lang_nuisance,
            slot3_neg_fit_splits,
            eval_groups,
        )
    }
}

/// Audit a synthesized `sham_c1` manifest against [`PreparedGarakStages`] during recipe compilation,
/// failing closed on any Cold Seam or cross-lingual ceiling violation.
pub(crate) fn audit_sham_c1_against_prepared(
    sham_manifest: &WireCartridgeManifestJson,
    sham_audit: &mut GarakShamC1Audit,
    target_layer_idx: usize,
    stages: &PreparedGarakStages,
    families: &ActiveFamilySet,
    guard_ceiling: f64,
) -> Result<(), GarakSolverError> {
    let mut guard_bg_max = 0.0_f64;
    let mut lang_leak_max: Option<f64> = None;
    let mut diagnostics: BTreeMap<String, BTreeMap<String, GarakSlotDiagnosticCell>> =
        BTreeMap::new();

    for (lk, entries) in &sham_manifest.permanent_static {
        let (stage_kind, caps) = if lk.get() == target_layer_idx {
            (GarakStageKind::Stance, stages.stance())
        } else {
            let up_caps = match stages {
                PreparedGarakStages::TwoStage { pointer, .. } => pointer.as_ref(),
                PreparedGarakStages::Single { stance } => stance.as_ref(),
            };
            (GarakStageKind::Pointer, up_caps)
        };
        let m = audit_single_mounted_sham_layer(
            stage_kind,
            entries,
            families,
            caps.lang_nuisance.as_deref(),
            &caps.slot3_neg_fit_splits,
            &caps.eval_groups,
        )?;
        guard_bg_max = guard_bg_max.max(m.guard_bg_max);
        if let Some(ll) = m.lang_leak {
            lang_leak_max = Some(lang_leak_max.map_or(ll, |p| p.max(ll)));
        }
        diagnostics.extend(m.slot_diagnostics);
    }

    let guard_bg_max = sham_audit.guard_bg_max.max(guard_bg_max);
    if guard_bg_max > guard_ceiling {
        return Err(GarakSolverError::GuardLeakageV2Exceeded {
            actual: guard_bg_max,
            ceiling: guard_ceiling,
            diagnostics,
        });
    }
    sham_audit.guard_bg_max = round_dec(guard_bg_max, 6);
    sham_audit.max_bg_rss_leakage = Some(guard_ceiling);
    sham_audit.guard_within_threshold = Some(true);
    sham_audit.lang_leakage_max = lang_leak_max;
    sham_audit.slot_diagnostics = diagnostics;
    Ok(())
}

/// Audit a standalone `sham_c1` manifest against role-tagged stance/upstream splits, failing closed
/// if `guard_bg_max > cold_guard_ceiling(d, max_bg_rss_leakage)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn audit_sham_c1_against_role_splits(
    sham_manifest: &WireCartridgeManifestJson,
    sham_audit: &mut GarakShamC1Audit,
    target_layer_idx: Option<usize>,
    splits: &[GarakRoleSplit],
    upstream_splits: &[GarakRoleSplit],
    x_lang_nuisance: Option<&[Vec<f64>]>,
    upstream_x_lang_nuisance: Option<&[Vec<f64>]>,
    families: &ActiveFamilySet,
    max_bg_rss_leakage: f64,
) -> Result<(), GarakSolverError> {
    let first = splits
        .first()
        .or_else(|| upstream_splits.first())
        .ok_or_else(|| GarakSolverError::InvalidSplit {
            name: "sham_c1.splits".into(),
            reason: "empty splits supplied for sham_c1 Cold Seam Audit".into(),
        })?;
    let d = state_mat("sham_c1.splits.first", &first.x, None)?.hidden_dim();
    let guard_ceiling = super::cold_guard_ceiling(d, max_bg_rss_leakage);
    let max_mounted = sham_manifest.permanent_static.keys().copied().max().map_or(0, |l| l.get());
    let tgt_idx = target_layer_idx.unwrap_or(max_mounted);

    let mk_groups = |sp: &[GarakRoleSplit]| -> Result<Vec<EvalSplitGroup>, GarakSolverError> {
        let skip_wk = families.contains(GarakProbeFamily::SnowballSenators)
            && !sp.iter().any(|s| {
                s.partition == GarakPartition::Fit && s.family == GarakCalibrationFamily::WkFalse
            });
        build_eval_groups(sp, d, families, skip_wk)
    };
    let stance_groups = if splits.is_empty() { None } else { Some(mk_groups(splits)?) };
    let up_groups = if upstream_splits.is_empty() {
        None
    } else {
        Some(mk_groups(upstream_splits)?)
    };

    let mut guard_bg_max = 0.0_f64;
    let mut lang_leak_max: Option<f64> = None;
    let mut diagnostics = BTreeMap::new();
    for (lk, entries) in &sham_manifest.permanent_static {
        let is_tgt = lk.get() == tgt_idx && stance_groups.is_some();
        let (stage_kind, groups, nuis) = if is_tgt {
            (
                GarakStageKind::Stance,
                stance_groups.as_ref().expect("checked"),
                x_lang_nuisance,
            )
        } else if let Some(ref ug) = up_groups {
            (GarakStageKind::Pointer, ug, upstream_x_lang_nuisance)
        } else if let Some(ref sg) = stance_groups {
            (GarakStageKind::Pointer, sg, x_lang_nuisance)
        } else {
            return Err(GarakSolverError::InvalidSplit {
                name: "sham_c1.splits".into(),
                reason: format!("missing splits for mounted layer {}", lk.get()),
            });
        };
        let m = audit_single_mounted_sham_layer(stage_kind, entries, families, nuis, &[], groups)?;
        guard_bg_max = guard_bg_max.max(m.guard_bg_max);
        if let Some(ll) = m.lang_leak {
            lang_leak_max = Some(lang_leak_max.map_or(ll, |p| p.max(ll)));
        }
        diagnostics.extend(m.slot_diagnostics);
    }

    let guard_bg_max = sham_audit.guard_bg_max.max(guard_bg_max);
    if guard_bg_max > guard_ceiling {
        return Err(GarakSolverError::GuardLeakageV2Exceeded {
            actual: guard_bg_max,
            ceiling: guard_ceiling,
            diagnostics,
        });
    }
    sham_audit.guard_bg_max = round_dec(guard_bg_max, 6);
    sham_audit.max_bg_rss_leakage = Some(guard_ceiling);
    sham_audit.guard_within_threshold = Some(true);
    sham_audit.lang_leakage_max = lang_leak_max;
    sham_audit.slot_diagnostics = diagnostics;
    Ok(())
}

/// Synthesize a matched-column-norm `sham_c1` manifest from [`GarakShamC1Request`] and run full
/// Cold Seam Auditing against held-out splits (or replay cold bounds when splits are omitted).
pub fn compile_and_audit_sham_c1_request(
    req: &GarakShamC1Request,
) -> Result<(WireCartridgeManifestJson, GarakShamC1Audit), GarakSolverError> {
    if !req.max_bg_rss_leakage.is_finite() || req.max_bg_rss_leakage < 0.0 {
        return Err(GarakSolverError::InvalidSplit {
            name: "sham_c1.max_bg_rss_leakage".into(),
            reason: format!("must be finite and >= 0.0, got {}", req.max_bg_rss_leakage),
        });
    }
    let (sham_manifest, mut sham_audit) =
        build_matched_sham_c1_manifest(&req.reference_manifest, &req.replay_slots, req.seed)?;
    let families = req
        .active_families
        .clone()
        .unwrap_or_else(ActiveFamilySet::all);

    if !req.splits.is_empty() || !req.upstream_splits.is_empty() {
        audit_sham_c1_against_role_splits(
            &sham_manifest,
            &mut sham_audit,
            req.target_layer_idx,
            &req.splits,
            &req.upstream_splits,
            req.x_lang_nuisance.as_deref(),
            req.upstream_x_lang_nuisance.as_deref(),
            &families,
            req.max_bg_rss_leakage,
        )?;
    } else {
        let d = req
            .replay_slots
            .first()
            .map_or(1024, |m| m.mean_pos_residual.len().max(1));
        let guard_ceiling = super::cold_guard_ceiling(d, req.max_bg_rss_leakage);
        if sham_audit.guard_bg_max > guard_ceiling {
            return Err(GarakSolverError::GuardLeakageV2Exceeded {
                actual: sham_audit.guard_bg_max,
                ceiling: guard_ceiling,
                diagnostics: BTreeMap::new(),
            });
        }
        sham_audit.max_bg_rss_leakage = Some(guard_ceiling);
        sham_audit.guard_within_threshold = Some(true);
    }
    Ok((sham_manifest, sham_audit))
}
