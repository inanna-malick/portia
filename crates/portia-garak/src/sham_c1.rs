//! Deterministic Matched-Column-Norm `sham_c1` Synthesis in $\ker(\mathcal{Q}_{\text{forb}}^\top)$ (`sham_c1`).
//!
//! Preserves `(w_gate, w_up)` bit-identically from the reference `WireCartridgeManifestJson`, draws a
//! seed-reproducible unit direction in $\ker(\mathcal{Q}_{\text{forb}}^\top) \cap \operatorname{span}(\hat{\mathbf{u}}_{\text{real}})^\perp$,
//! builds a `SubmergedFiberFrame` at the matched geodesic angle $\theta$, matches exact per-column L2
//! norms (`||sham_w_down[:, col]||_2 == ||real_w_down[:, col]||_2`) before 3-sweep 1-ULP `bf16`
//! nullspace polish, and emits a certified [`GarakShamC1Audit`].

use crate::specs::{
    GarakRoleSplit, GarakSlotDiagnosticCell, GarakSolverError, DEFAULT_GARAK_MAX_BG_LEAKAGE,
};
use crate::ActiveFamilySet;
pub use crate::v2_concolic::bus_sham_audit::compile_and_audit_sham_c1_request;
use portia_compiler::numerics::sod::{
    quantize_and_polish_bf16_nullspace, ChordalAngleRad, SubmergedFiberFrame,
};
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::LayerIndex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const DEFAULT_SHAM_C1_SEED: u64 = 20261114;

/// Per-slot replay geometry emitted during real recipe compilation so `sham_c1` can construct an
/// exact matched-norm, matched-angle, matched-`ker(Q_forb^T)` sham twin without Python re-solving.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarakSlotReplayMeta {
    pub layer_idx: usize,
    pub slot_lo: usize,
    pub mean_pos_residual: Vec<f64>,
    pub theta_rad: f64,
    pub mean_act_rad: f64,
    pub mean_signed_act_tan: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q_forb: Option<OrthonormalSubspace>,
    pub real_target_dir: Vec<f64>,
    pub min_pos_gate_bf16: f64,
    pub max_neg_gate_bf16: f64,
    pub max_neg_swiglu_leak_l2: f64,
    pub post_bf16_forb_leak_rad: f64,
    pub post_bf16_forb_leak_tan: f64,
}

/// Certified `sham_c1` control audit receipt (including genuine Cold Seam Audit metrics).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarakShamC1Audit {
    pub control_kind: String,
    pub seed: u64,
    pub slots_randomized: usize,
    pub max_abs_tan_cosine_vs_real: f64,
    pub mean_frobenius_norm_ratio_sham_over_real: f64,
    pub min_col_norm_ratio_sham_over_real: f64,
    pub max_col_norm_ratio_sham_over_real: f64,
    pub max_post_bf16_forb_leak: f64,
    pub gate_and_up_bit_identical: bool,
    #[serde(default)]
    pub guard_bg_max: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bg_rss_leakage: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard_within_threshold: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lang_leakage_max: Option<f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub slot_diagnostics: BTreeMap<String, BTreeMap<String, GarakSlotDiagnosticCell>>,
}

/// Standalone CLI JSON envelope for generating and Cold-Seam-Auditing `sham_c1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarakShamC1Request {
    pub reference_manifest: WireCartridgeManifestJson,
    pub replay_slots: Vec<GarakSlotReplayMeta>,
    #[serde(default = "default_sham_seed")]
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_layer_idx: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub splits: Vec<GarakRoleSplit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub upstream_splits: Vec<GarakRoleSplit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_lang_nuisance: Option<Vec<Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_x_lang_nuisance: Option<Vec<Vec<f64>>>,
    #[serde(default, rename = "active_rule_mask", skip_serializing_if = "Option::is_none")]
    pub active_families: Option<ActiveFamilySet>,
    #[serde(default = "default_sham_max_bg_leakage")]
    pub max_bg_rss_leakage: f64,
}

const fn default_sham_seed() -> u64 { DEFAULT_SHAM_C1_SEED }
const fn default_sham_max_bg_leakage() -> f64 { DEFAULT_GARAK_MAX_BG_LEAKAGE }

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut z = self.state;
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_open_unit(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64));
        u.clamp(1e-15, 1.0 - 1e-15)
    }

    fn randn_vec(&mut self, len: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let r = (-2.0 * self.next_open_unit().ln()).sqrt();
            let phi = std::f64::consts::TAU * self.next_open_unit();
            out.push(r * phi.cos());
            if out.len() < len {
                out.push(r * phi.sin());
            }
        }
        out
    }
}

fn round6(v: f64) -> f64 {
    let r = (v * 1_000_000.0).round() / 1_000_000.0;
    if r == 0.0 { 0.0 } else { r }
}

fn sample_sham_unit_dir(
    rng: &mut SplitMix64,
    d: usize,
    q_forb: Option<&OrthonormalSubspace>,
    real_target_dir: &[f64],
    h_radial_check: &[f64],
) -> Result<Vec<f64>, GarakSolverError> {
    let real_free = match q_forb {
        Some(q) => q.project_out(real_target_dir),
        None => real_target_dir.to_vec(),
    };
    let real_hat = normalize_unit_vec(&real_free);
    let h_free = match q_forb {
        Some(q) => q.project_out(h_radial_check),
        None => h_radial_check.to_vec(),
    };
    let h_hat = normalize_unit_vec(&h_free);

    let mut best_cand: Option<(f64, Vec<f64>)> = None;
    for _ in 0..8 {
        let mut cand = rng.randn_vec(d);
        for _pass in 0..2 {
            if let Some(q) = q_forb {
                cand = q.project_out(&cand);
            }
            if let Some(ref rh) = real_hat {
                let c = dot_f64(&cand, rh);
                for (v, &r) in cand.iter_mut().zip(rh) {
                    *v -= c * r;
                }
            }
            if let Some(ref hh) = h_hat {
                let c = dot_f64(&cand, hh);
                for (v, &h) in cand.iter_mut().zip(hh) {
                    *v -= c * h;
                }
            }
        }
        if let Some(unit) = normalize_unit_vec(&cand) {
            let cos_real = real_hat.as_ref().map_or(0.0, |rh| dot_f64(&unit, rh).abs());
            if cos_real < 0.15 {
                return Ok(unit);
            }
            if best_cand.as_ref().is_none_or(|(b, _)| cos_real < *b) {
                best_cand = Some((cos_real, unit));
            }
        }
    }
    best_cand
        .map(|(_, u)| u)
        .ok_or_else(|| GarakSolverError::DegenerateDirection {
            context: "sham_c1_random_nullspace_dir".into(),
            norm: 0.0,
        })
}

/// Build a matched-column-norm `sham_c1` cartridge manifest and [`GarakShamC1Audit`] in pure Rust.
pub fn build_matched_sham_c1_manifest(
    real_manifest: &WireCartridgeManifestJson,
    replay_slots: &[GarakSlotReplayMeta],
    seed: u64,
) -> Result<(WireCartridgeManifestJson, GarakShamC1Audit), GarakSolverError> {
    let mut sham = real_manifest.clone();
    let replay_map: BTreeMap<(usize, usize), &GarakSlotReplayMeta> = replay_slots
        .iter()
        .map(|m| ((m.layer_idx, m.slot_lo), m))
        .collect();

    let mut rng = SplitMix64::new(seed);
    let (mut cosines_vs_real, mut frob_ratios, mut col_ratios) = (Vec::new(), Vec::new(), Vec::new());
    let (mut max_forb_leak, mut replay_cold_max) = (0.0_f64, 0.0_f64);

    let layer_keys: Vec<LayerIndex> = sham.permanent_static.keys().copied().collect();
    for lk in layer_keys {
        let entries = sham.permanent_static.get_mut(&lk).expect("existing layer");
        for entry in entries.iter_mut() {
            if entry.slot_span() != 2 {
                return Err(GarakSolverError::ManifestIntegrity(format!(
                    "sham_c1 expects 2-slot SO(d) entries, got span {} at ({}, {})",
                    entry.slot_span(), lk.get(), entry.slot_lo
                )));
            }
            let meta = replay_map.get(&(lk.get(), entry.slot_lo)).ok_or_else(|| {
                GarakSolverError::ManifestIntegrity(format!(
                    "missing GarakSlotReplayMeta for layer {} slot_lo {}", lk.get(), entry.slot_lo
                ))
            })?;
            let d = meta.mean_pos_residual.len();
            if entry.w_down.len() != d || meta.real_target_dir.len() != d {
                return Err(GarakSolverError::InvalidVectorLength {
                    name: "sham_c1.w_down".into(),
                    expected_dim: d,
                    actual: entry.w_down.len().min(meta.real_target_dir.len()),
                });
            }
            let q_forb = meta.q_forb.as_ref();
            let sham_dir = sample_sham_unit_dir(&mut rng, d, q_forb, &meta.real_target_dir, &meta.mean_pos_residual)?;
            let pos_mat = StateMatrix::try_new("sham_pos_mean", 1, d, meta.mean_pos_residual.clone())
                .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;
            let angle = ChordalAngleRad::try_new(meta.theta_rad.clamp(1e-4, 3.0))
                .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;
            let sham_frame = SubmergedFiberFrame::construct("sham_c1", &pos_mat, &sham_dir, angle, q_forb)
                .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;

            let real_c0: Vec<f64> = entry.w_down.iter().map(|r| f64::from(r[0])).collect();
            let real_c1: Vec<f64> = entry.w_down.iter().map(|r| f64::from(r[1])).collect();
            let raw_cols = [
                sham_frame.scaled_radial_down(meta.mean_act_rad.abs().max(1e-6)),
                sham_frame.scaled_tangential_down(if meta.mean_signed_act_tan.abs() > 1e-6 { meta.mean_signed_act_tan } else { 1.0 }),
            ];
            let real_cols = [&real_c0, &real_c1];
            let mut sham_cols_f64: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
            let mut max_slot_col_ratio = 1.0_f64;

            for col_idx in 0..2 {
                let mut proj = q_forb.map_or_else(|| raw_cols[col_idx].clone(), |q| q.project_out(&raw_cols[col_idx]));
                let (real_norm, proj_norm) = (l2_norm(real_cols[col_idx]), l2_norm(&proj));
                if real_norm > 0.0 && proj_norm > 0.0 {
                    let s = real_norm / proj_norm;
                    proj.iter_mut().for_each(|v| *v *= s);
                } else if real_norm == 0.0 {
                    proj.fill(0.0);
                }
                let polished = quantize_and_polish_bf16_nullspace(&proj, q_forb, 3);
                let col_f64: Vec<f64> = polished.iter().map(|b| b.to_f64()).collect();
                if let Some(q) = q_forb {
                    max_forb_leak = max_forb_leak.max(q.leakage_norm(&col_f64));
                }
                if real_norm > 1e-12 {
                    let r = l2_norm(&col_f64) / real_norm;
                    col_ratios.push(r);
                    max_slot_col_ratio = max_slot_col_ratio.max(r);
                }
                sham_cols_f64[col_idx] = col_f64;
            }
            replay_cold_max = replay_cold_max.max(meta.max_neg_swiglu_leak_l2 * max_slot_col_ratio);

            for ((row, &c0), &c1) in entry.w_down.iter_mut().zip(&sham_cols_f64[0]).zip(&sham_cols_f64[1]) {
                row[0] = c0 as f32;
                row[1] = c1 as f32;
            }
            let (r1_norm, s1_norm) = (l2_norm(&real_c1), l2_norm(&sham_cols_f64[1]));
            let cos_tan = if r1_norm > 1e-12 && s1_norm > 1e-12 {
                dot_f64(&real_c1, &sham_cols_f64[1]) / (r1_norm * s1_norm)
            } else {
                0.0
            };
            cosines_vs_real.push(cos_tan);
            let real_frob = (l2_norm(&real_c0).powi(2) + r1_norm.powi(2)).sqrt();
            let sham_frob = (l2_norm(&sham_cols_f64[0]).powi(2) + s1_norm.powi(2)).sqrt();
            if real_frob > 1e-12 {
                frob_ratios.push(sham_frob / real_frob);
            }
        }
    }

    sham.verify_schema_integrity()
        .map_err(|e| GarakSolverError::ManifestIntegrity(e.to_string()))?;

    let gate_and_up_bit_identical = real_manifest.permanent_static.iter().all(|(lk, real_entries)| {
        sham.permanent_static.get(lk).is_some_and(|sham_entries| {
            real_entries.len() == sham_entries.len()
                && real_entries.iter().zip(sham_entries).all(|(re, se)| {
                    re.slot_lo == se.slot_lo && re.slot_hi == se.slot_hi
                        && re.w_gate == se.w_gate && re.w_up == se.w_up
                })
        })
    });

    let mean_frob = if frob_ratios.is_empty() { 1.0 } else { frob_ratios.iter().sum::<f64>() / (frob_ratios.len() as f64) };
    let min_col = col_ratios.iter().copied().fold(1.0_f64, f64::min);
    let max_col = col_ratios.iter().copied().fold(1.0_f64, f64::max);
    let max_cos = cosines_vs_real.iter().map(|c| c.abs()).fold(0.0_f64, f64::max);

    Ok((
        sham,
        GarakShamC1Audit {
            control_kind: "C1_matched_norm_sham_direction_in_ker_Q_forb".into(),
            seed,
            slots_randomized: cosines_vs_real.len(),
            max_abs_tan_cosine_vs_real: round6(max_cos),
            mean_frobenius_norm_ratio_sham_over_real: round6(mean_frob),
            min_col_norm_ratio_sham_over_real: round6(min_col),
            max_col_norm_ratio_sham_over_real: round6(max_col),
            max_post_bf16_forb_leak: round6(max_forb_leak),
            gate_and_up_bit_identical,
            guard_bg_max: round6(replay_cold_max),
            max_bg_rss_leakage: None,
            guard_within_threshold: None,
            lang_leakage_max: None,
            slot_diagnostics: BTreeMap::new(),
        },
    ))
}
