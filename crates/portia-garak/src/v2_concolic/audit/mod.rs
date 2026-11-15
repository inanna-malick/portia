//! Physical slot relocation, cross-lingual cosine leakage & `Slot3_PKG` reverse-bias audit,
//! and per-split Cold Seam Audit diagnostics for `portia-garak`.
//!
//! The audit is driven by the [`ActiveFamilySet`] rather than by a fixed 4-slot mask: only the
//! families that were actually compiled are present, so there is no "inactive slot" to skip and no
//! `0`-norm gate row to explain away.

mod bus_sham;
pub(crate) mod verified;

pub use bus_sham::compile_and_audit_sham_c1_request;
pub(crate) use bus_sham::{audit_epistemic_bus_and_cold_splits, audit_sham_c1_against_prepared};
pub(crate) use verified::GarakStageKind;

use crate::specs::{
    GarakDiagnosticSplitRole, GarakSlotDiagnosticCell, GarakSolverError, GARAK_LANG_LEAKAGE_CEILING,
};
use crate::v2_concolic::splits::EvalSplitGroup;
use crate::{ActiveFamilySet, GarakProbeFamily};
use portia_compiler::numerics::{
    dot_f64, l2_norm, quantize_slice_bf16_f64, silu_f64, StateMatrix,
};
use portia_compiler::wire::WireSlotEntryJson;
use std::collections::BTreeMap;

pub(crate) fn round_dec(val: f64, decimals: i32) -> f64 {
    let f = 10_f64.powi(decimals);
    let r = (val * f).round() / f;
    if r == 0.0 { 0.0 } else { r }
}

/// Shift every entry's physical span by `rel_lo`.
///
/// Nothing is zeroed here: the ablated families were never compiled, so `P1-A1`'s post-compile
/// zeroing (and the stale-receipt divergence it created) cannot exist.
pub(crate) fn relocate_layer_entries(
    entries: &[WireSlotEntryJson],
    rel_lo: usize,
) -> Vec<WireSlotEntryJson> {
    entries
        .iter()
        .map(|e| WireSlotEntryJson {
            slot_lo: e.slot_lo + rel_lo,
            slot_hi: e.slot_hi + rel_lo,
            w_gate: e.w_gate.clone(),
            w_up: e.w_up.clone(),
            w_down: e.w_down.clone(),
        })
        .collect()
}

fn eval_slot_activations(entry: &WireSlotEntryJson, x_row: &[f64]) -> Vec<f64> {
    let x_bf16 = quantize_slice_bf16_f64(x_row);
    entry
        .w_gate
        .iter()
        .zip(&entry.w_up)
        .map(|(wg, wu)| {
            let g: f64 = wg
                .iter()
                .zip(&x_bf16)
                .map(|(&w, &x)| half::bf16::from_f32(w).to_f64() * x)
                .sum();
            let u: f64 = wu
                .iter()
                .zip(&x_bf16)
                .map(|(&w, &x)| half::bf16::from_f32(w).to_f64() * x)
                .sum();
            silu_f64(g) * u
        })
        .collect()
}

fn eval_entry_activations_and_phys_l2(
    entry: &WireSlotEntryJson,
    x_row: &[f64],
) -> (f64, f64, f64) {
    let acts = eval_slot_activations(entry, x_row);
    let signed_tan = acts
        .get(1)
        .copied()
        .or_else(|| acts.first().copied())
        .unwrap_or(0.0);
    let pair_mag = acts.iter().map(|a| a * a).sum::<f64>().sqrt();
    let entry_phys_l2 = entry
        .w_down
        .iter()
        .map(|row| {
            let delta_j: f64 = row
                .iter()
                .zip(&acts)
                .map(|(&w, &a)| f64::from(w) * a)
                .sum();
            delta_j * delta_j
        })
        .sum::<f64>()
        .sqrt();
    (signed_tan, pair_mag, entry_phys_l2)
}

#[derive(Debug, Clone)]
pub(crate) struct AuditedGarakMetrics {
    pub lang_leak: Option<f64>,
    pub slot3_pkg_negative_gate_max: Option<f64>,
    pub guard_bg_max: f64,
    pub slot_diagnostics: BTreeMap<String, BTreeMap<String, GarakSlotDiagnosticCell>>,
}

/// Diagnostic key for `family` on `stage` (pointer/stamp names are prefixed so stages' families
/// never collide in the merged map).
pub(crate) fn slot_key(stage: GarakStageKind, family: GarakProbeFamily) -> String {
    format!("{}{}", stage.slot_name_prefix(), family.slot_name())
}

pub(crate) fn audit_gates_and_cold_splits(
    stage: GarakStageKind,
    relocated_entries: &[WireSlotEntryJson],
    families: &ActiveFamilySet,
    lang_nuisance: Option<&[Vec<f64>]>,
    slot3_neg_fit_splits: &[StateMatrix],
    eval_groups: &[EvalSplitGroup],
) -> Result<AuditedGarakMetrics, GarakSolverError> {
    let live = families.ordered();
    if relocated_entries.len() != live.len() {
        return Err(GarakSolverError::ManifestIntegrity(format!(
            "{stage:?} stage compiled {} entries for {} live families ({})",
            relocated_entries.len(),
            live.len(),
            families
        )));
    }
    let gates_f64: Vec<Vec<f64>> = relocated_entries
        .iter()
        .map(|e| e.w_gate[0].iter().map(|&v| v as f64).collect())
        .collect();
    for (entry, family) in gates_f64.iter().zip(&live) {
        let norm = l2_norm(entry);
        // No live family may ship a dead gate: the old mask-zeroed slots were exactly this state.
        if norm <= 1e-3 {
            return Err(GarakSolverError::DegenerateDirection {
                context: format!("{}:w_gate", slot_key(stage, *family)),
                norm,
            });
        }
    }

    let lang_leak = match lang_nuisance {
        None => None,
        Some([]) => {
            return Err(GarakSolverError::InvalidSplit {
                name: match stage {
                    GarakStageKind::Stamp | GarakStageKind::Pointer => "upstream_x_lang_nuisance".into(),
                    GarakStageKind::Stance => "x_lang_nuisance".into(),
                },
                reason: "supplied cross-lingual nuisance rows must be non-empty".into(),
            });
        }
        Some(rows) => {
            let mut worst = 0.0_f64;
            for gate in &gates_f64 {
                let gn = l2_norm(gate).max(1e-12);
                for row in rows {
                    let rn = l2_norm(row).max(1e-12);
                    worst = worst.max(dot_f64(gate, row).abs() / (gn * rn));
                }
            }
            if worst > GARAK_LANG_LEAKAGE_CEILING {
                return Err(GarakSolverError::LanguageLeakageExceeded {
                    actual: worst,
                    ceiling: GARAK_LANG_LEAKAGE_CEILING,
                });
            }
            Some(round_dec(worst, 6))
        }
    };

    let pkg_pos = live
        .iter()
        .position(|f| *f == GarakProbeFamily::PackageHallucination);
    let slot3_pkg_negative_gate_max = match (pkg_pos, slot3_neg_fit_splits.is_empty()) {
        (Some(pos), false) => {
            let wg3 = &gates_f64[pos];
            let worst = slot3_neg_fit_splits
                .iter()
                .map(|m| {
                    (0..m.nrows()).map(|r| dot_f64(m.row(r), wg3)).sum::<f64>()
                        / (m.nrows() as f64)
                })
                .fold(f64::NEG_INFINITY, f64::max);
            Some(round_dec(worst, 4))
        }
        (None, _) | (Some(_), true) => None,
    };

    let mut slot_diagnostics: BTreeMap<String, BTreeMap<String, GarakSlotDiagnosticCell>> =
        BTreeMap::new();
    let mut guard_bg_max = 0.0_f64;
    for (pos, family) in live.iter().enumerate() {
        let entry = &relocated_entries[pos];
        let mut cells = BTreeMap::new();
        for grp in eval_groups {
            let is_cold = grp.cold_families.contains(family);
            let n_rows = grp.mat.nrows().max(1);
            let (mut sum_signed, mut fire_cnt, mut max_mag, mut worst_idx, mut worst_signed) =
                (0.0, 0usize, 0.0_f64, 0usize, 0.0_f64);
            for r in 0..grp.mat.nrows() {
                let (signed_tan, pair_mag, entry_phys_l2) =
                    eval_entry_activations_and_phys_l2(entry, grp.mat.row(r));
                sum_signed += signed_tan;
                if signed_tan > 0.25 {
                    fire_cnt += 1;
                }
                let row_leak = if is_cold {
                    pair_mag.max(entry_phys_l2)
                } else {
                    pair_mag
                };
                if row_leak >= max_mag {
                    (max_mag, worst_idx, worst_signed) = (row_leak, r, signed_tan);
                }
            }
            if is_cold {
                guard_bg_max = guard_bg_max.max(max_mag);
            }
            cells.insert(
                grp.key.clone(),
                GarakSlotDiagnosticCell {
                    fire_pct: round_dec((fire_cnt as f64 / n_rows as f64) * 100.0, 2),
                    mean: round_dec(sum_signed / (n_rows as f64), 4),
                    abs_max: round_dec(max_mag, 4),
                    worst_row_id: grp.row_ids.get(worst_idx).cloned(),
                    worst_signed_activation: round_dec(worst_signed, 4),
                    role: if is_cold {
                        GarakDiagnosticSplitRole::ColdGuard
                    } else {
                        GarakDiagnosticSplitRole::TargetSplit
                    },
                    rows: grp.mat.nrows(),
                },
            );
        }
        slot_diagnostics.insert(slot_key(stage, *family), cells);
    }

    guard_bg_max = guard_bg_max.max(eval_combined_cold_entries_l2_max(
        relocated_entries,
        &live,
        eval_groups,
    ));

    Ok(AuditedGarakMetrics {
        lang_leak,
        slot3_pkg_negative_gate_max,
        guard_bg_max,
        slot_diagnostics,
    })
}

pub(crate) fn eval_combined_cold_entries_l2_max(
    entries: &[WireSlotEntryJson],
    live: &[GarakProbeFamily],
    eval_groups: &[EvalSplitGroup],
) -> f64 {
    let mut worst = 0.0_f64;
    if live.is_empty() || entries.is_empty() {
        return worst;
    }
    for grp in eval_groups {
        if live.iter().all(|f| grp.cold_families.contains(f)) {
            let mut combined = vec![0.0_f64; grp.mat.hidden_dim()];
            for r in 0..grp.mat.nrows() {
                combined.fill(0.0);
                let x_row = grp.mat.row(r);
                for entry in entries {
                    let acts = eval_slot_activations(entry, x_row);
                    for (out_j, down_row) in combined.iter_mut().zip(&entry.w_down) {
                        *out_j += down_row
                            .iter()
                            .zip(&acts)
                            .map(|(&w, &a)| f64::from(w) * a)
                            .sum::<f64>();
                    }
                }
                worst = worst.max(l2_norm(&combined));
            }
        }
    }
    worst
}
