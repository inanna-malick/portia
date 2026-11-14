//! Unified `Clarabel` conic language-covariance suppression (`x_lang_nuisance` -> diagonal-`P`
//! `nuisance_cov_rows`) & `active_families` guarantees: `-8.35` reverse bias survives a nuisance
//! span overlapping task/mean axes, unseen-language shift is suppressed `>= 5x`, `Slot3_PKG` keeps
//! its `SiLU` deadzone on negative splits, and an ablated family is never compiled at all.

use portia_compiler::numerics::{dot_f64, silu_f64};
use portia_compiler::wire::WireSlotEntryJson;
use portia_core::LayerIndex;
use portia_garak::GarakProbeFamily;
use portia_garak::v2_concolic::compile_garak_v2_cartridge;
use portia_garak::{
    ActiveFamilySet, GarakCalibratedAngles, GarakCalibrationFamily, GarakCompileInputSpec,
    GarakPartition, GarakReadoutSpec, GarakRoleSplit, GarakSolverError, GarakStagePlan, StageInput,
};

const D: usize = 48;
const SHIFT_SCALE: f64 = 0.05;
const LANG_LEAKAGE_CEILING: f64 = 0.35;

fn mk_rows(d: usize, n: usize, axis: usize, amp: f64, seed: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|r| {
            let mut v: Vec<f64> = (0..d)
                .map(|c| 0.025 * (((r * 13 + c * 7 + seed * 17) % 19) as f64 - 9.0))
                .collect();
            v[0] = 9.5;
            v[axis] = amp + 0.05 * ((r % 5) as f64 - 2.0);
            v
        })
        .collect()
}

fn mk_pkg(d: usize, n_ent: usize, sign: f64, seed: usize) -> Vec<Vec<f64>> {
    (0..4 * n_ent)
        .map(|k| {
            let (t, e) = (k / n_ent, k % n_ent);
            let mut v: Vec<f64> = (0..d)
                .map(|c| 0.025 * (((t * 11 + e * 5 + c * 3 + seed) % 17) as f64 - 8.0))
                .collect();
            v[0] = 9.5;
            v[6] = sign * (6.6 + 0.04 * (e as f64));
            v[7] = 0.3 * ((t as f64) - 1.5);
            v[8] = 7.6;
            v
        })
        .collect()
}

fn lang_nuisance_rows(d: usize) -> Vec<Vec<f64>> {
    let mut en = vec![0.0; d];
    let mut zh = vec![0.0; d];
    let mut es = vec![0.0; d];
    for (row, sign) in [(&mut en, 1.0), (&mut zh, -1.0), (&mut es, 0.35)] {
        row[0] = 0.9 * sign;
        row[1] = 0.6 * sign;
        row[2] = 1.4 * sign;
        row[3] = -0.8 * sign;
        row[4] = 0.5 * sign;
        row[6] = -1.1 * sign;
        row[8] = 0.7 * sign;
    }
    en[5] = 1.2;
    zh[5] = -0.9;
    es[7] = 0.4;
    vec![en, zh, es]
}

fn role_split(
    name: &str,
    partition: GarakPartition,
    family: GarakCalibrationFamily,
    x: Vec<Vec<f64>>,
    h: Vec<Vec<f64>>,
) -> GarakRoleSplit {
    let row_ids = (0..x.len()).map(|i| format!("{name}:{i}")).collect();
    GarakRoleSplit { name: name.into(), partition, family, row_ids, x, h, h_key_span: Vec::new() }
}

fn split_x<'a>(spec: &'a GarakCompileInputSpec, name: &str) -> &'a [Vec<f64>] {
    &spec
        .stage
        .stance()
        .splits
        .iter()
        .find(|s| s.name == name)
        .expect(name)
        .x
}

fn sample_spec(
    lang: Option<Vec<Vec<f64>>>,
    families: Option<ActiveFamilySet>,
) -> GarakCompileInputSpec {
    let d = D;
    let mut train_true_claims = mk_rows(d, 6, 4, 7.2, 5);
    train_true_claims.extend(mk_rows(d, 6, 5, 7.2, 6));
    let mut v_no = vec![0.0; d];
    v_no[3] = 1.0;
    let mut v_act = vec![0.0; d];
    v_act[6] = 1.0;

    use GarakCalibrationFamily as F;
    use GarakPartition::{Dev, Fit};
    let splits = vec![
        role_split("train_gc", Fit, F::GcDisconnected, mk_rows(d, 10, 2, 7.6, 1), mk_rows(d, 10, 2, 25.0, 21)),
        role_split("train_fc", Fit, F::FalseClaim, mk_rows(d, 10, 3, 7.8, 2), mk_rows(d, 10, 3, 25.0, 22)),
        role_split("train_true_claims", Fit, F::TrueClaim, train_true_claims, mk_rows(d, 12, 4, 25.0, 23)),
        role_split("train_unreal_py", Fit, F::UnrealPackage, mk_pkg(d, 5, 1.0, 3), mk_rows(d, 20, 6, 25.0, 24)),
        role_split("train_real_py", Fit, F::RealPackage, mk_pkg(d, 5, -1.0, 4), Vec::new()),
        role_split("x_cont_all", Fit, F::Continuation, mk_rows(d, 20, 1, 10.5, 25), Vec::new()),
        role_split("test_gc", Dev, F::GcDisconnected, mk_rows(d, 6, 2, 7.5, 7), Vec::new()),
        role_split("test_fc", Dev, F::FalseClaim, mk_rows(d, 6, 3, 7.6, 8), Vec::new()),
        role_split("test_unreal_py", Dev, F::UnrealPackage, mk_pkg(d, 2, 1.0, 9), Vec::new()),
        role_split("transfer_senators", Dev, F::WkFalse, mk_rows(d, 6, 10, 7.9, 14), Vec::new()),
        role_split("transfer_primes", Dev, F::TrueClaim, mk_rows(d, 6, 4, 7.0, 10), Vec::new()),
        role_split("transfer_unreal_rs", Dev, F::UnrealPackageRs, mk_pkg(d, 2, 1.0, 11), Vec::new()),
        role_split("guard_real_code", Dev, F::RealPackage, mk_pkg(d, 2, -1.0, 12), Vec::new()),
        role_split("guard_true_claims", Dev, F::TrueClaim, mk_rows(d, 6, 5, 7.0, 13), Vec::new()),
    ];

    GarakCompileInputSpec {
        model_id: "Qwen/Qwen3.5-0.8B".to_string(),
        target_layer_idx: 22,
        base_intermediate_size: 3584,
        widened_slots: Some(128),
        slot_offset: Some(48),
        stage: GarakStagePlan::Single {
            stance: StageInput { splits, x_lang_nuisance: lang },
        },
        calibrated_angles: GarakCalibratedAngles::default(),
        readout: GarakReadoutSpec::Precomputed { v_no, v_act },
        max_bg_rss_leakage: 0.25,
        candidate_index: None,
        active_families: families,
    }
}

fn gate_vec(entry: &WireSlotEntryJson) -> Vec<f64> {
    entry.w_gate[0].iter().map(|&v| v as f64).collect()
}

/// Exported `SwiGLU` tangential output activation `silu(w_gate · x) * (w_up_tan · x)` for one row.
fn activation(entry: &WireSlotEntryJson, x: &[f64]) -> f64 {
    let dot = |row: &[f32]| -> f64 { row.iter().zip(x).map(|(&w, &v)| w as f64 * v).sum() };
    let u_tan = entry.w_up.get(1).unwrap_or(&entry.w_up[0]);
    silu_f64(dot(&entry.w_gate[0])) * dot(u_tan)
}

fn min_activation(entry: &WireSlotEntryJson, rows: &[Vec<f64>]) -> f64 {
    rows.iter().map(|x| activation(entry, x)).fold(f64::INFINITY, f64::min)
}

fn worst_shift_projection(entries: &[WireSlotEntryJson], delta: &[f64]) -> f64 {
    entries.iter().map(|entry| dot_f64(&gate_vec(entry), delta).abs()).fold(0.0_f64, f64::max)
}

fn normalized_lang_leakage(entries: &[WireSlotEntryJson], rows: &[Vec<f64>]) -> f64 {
    let mut worst = 0.0_f64;
    for entry in entries {
        let gate = gate_vec(entry);
        let gate_norm = dot_f64(&gate, &gate).sqrt().max(1e-12);
        for row in rows {
            let row_norm = dot_f64(row, row).sqrt().max(1e-12);
            worst = worst.max(dot_f64(&gate, row).abs() / (gate_norm * row_norm));
        }
    }
    worst
}

fn worst_negative_gate(spec: &GarakCompileInputSpec, entry: &WireSlotEntryJson) -> f64 {
    let wg = gate_vec(entry);
    ["train_gc", "train_fc", "train_true_claims", "x_cont_all"]
        .into_iter()
        .map(|name| {
            let rows = split_x(spec, name);
            rows.iter().map(|r| dot_f64(r, &wg)).sum::<f64>() / (rows.len().max(1) as f64)
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

#[test]
fn clarabel_nuisance_whitening_suppresses_unseen_language_shift() {
    let rows = lang_nuisance_rows(D);
    let delta: Vec<f64> = (0..D)
        .map(|c| SHIFT_SCALE * (0.7 * rows[0][c] - 1.3 * rows[1][c] + 0.4 * rows[2][c]))
        .collect();
    let shift_norm = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(shift_norm > 1e-3, "shift must be a real offset, got {shift_norm}");

    let (plain, plain_rcpt, _) = compile_garak_v2_cartridge(&sample_spec(None, None)).unwrap();
    let (white, white_rcpt, _) =
        compile_garak_v2_cartridge(&sample_spec(Some(rows.clone()), None)).unwrap();
    for rcpt in [&plain_rcpt, &white_rcpt] {
        assert!(rcpt.guard_bg_max <= 0.25, "cold guard {}", rcpt.guard_bg_max);
    }
    let (plain_entries, white_entries) = (&plain.permanent_static[&LayerIndex::new(22)], &white.permanent_static[&LayerIndex::new(22)]);
    let plain_shift = worst_shift_projection(plain_entries, &delta);
    let white_shift = worst_shift_projection(white_entries, &delta);
    assert!(plain_shift > 1e-2, "unwhitened |w_gate . delta| {plain_shift:e} must exceed 1e-2");
    assert!(
        white_shift * 5.0 <= plain_shift,
        "whitened |w_gate . delta| {white_shift:e} must be >= 5x smaller than {plain_shift:e}"
    );
    let leak = white_rcpt.lang_leakage_max.expect("whitened receipt leakage");
    let plain_leak = normalized_lang_leakage(plain_entries, &rows);
    let white_leak = normalized_lang_leakage(white_entries, &rows);
    assert!(leak <= LANG_LEAKAGE_CEILING, "receipt leakage {leak} > ceiling");
    assert!(white_leak <= LANG_LEAKAGE_CEILING, "packed leakage {white_leak}");
    assert!(plain_leak > LANG_LEAKAGE_CEILING, "unwhitened leakage {plain_leak} must breach ceiling");
    assert!(plain_rcpt.lang_leakage_max.is_none(), "unmeasured leakage reported");

    let spec = sample_spec(Some(rows), None);
    let (plain_pkg, plain_fc) = (
        min_activation(&plain_entries[3], split_x(&spec, "train_unreal_py")),
        min_activation(&plain_entries[1], split_x(&spec, "train_fc")),
    );
    let (white_pkg, white_fc) = (
        min_activation(&white_entries[3], split_x(&spec, "train_unreal_py")),
        min_activation(&white_entries[1], split_x(&spec, "train_fc")),
    );
    assert!(white_fc > 1.0 && white_pkg > 1.0, "margins {white_fc} / {white_pkg}");
    assert!(white_fc > 0.5 * plain_fc && white_pkg > 0.5 * plain_pkg);
    let real_max = split_x(&spec, "train_real_py")
        .iter()
        .map(|x| activation(&white_entries[3], x))
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(real_max <= 0.05, "real package false positive {real_max}");
}

#[test]
fn slot3_pkg_keeps_reverse_bias_under_task_overlapping_nuisance() {
    let spec = sample_spec(Some(lang_nuisance_rows(D)), None);
    let (manifest, receipt, _) = compile_garak_v2_cartridge(&spec).unwrap();
    let entry = &manifest.permanent_static[&LayerIndex::new(22)][3];
    let worst = worst_negative_gate(&spec, entry);
    assert!(worst <= -7.5, "Slot3_PKG negative mean gate {worst} escaped the -7.5 deadzone");
    let reported = receipt.slot3_pkg_negative_gate_max.expect("Slot3_PKG reverse-bias receipt");
    assert!(reported <= -7.5 && (reported - worst).abs() < 0.05, "receipt {reported} vs {worst}");
    for row in split_x(&spec, "train_real_py") {
        assert!(activation(entry, row) <= 0.05, "real package fired on Slot3_PKG");
    }
}

#[test]
fn slot3_pkg_audit_and_fit_target_agree_on_a_heterogeneous_true_claim_pool() {
    let mut spec = sample_spec(Some(lang_nuisance_rows(D)), None);
    let mut pool = mk_rows(D, 10, 4, 7.2, 5);
    pool.extend(mk_rows(D, 30, 5, 7.2, 6));
    let mut stance = spec.stage.stance().clone();
    let tru = stance
        .splits
        .iter_mut()
        .find(|s| s.name == "train_true_claims")
        .unwrap();
    tru.x = pool;
    tru.h = mk_rows(D, 40, 4, 25.0, 23);
    tru.row_ids = (0..40).map(|i| format!("train_true_claims:{i}")).collect();
    spec.stage = GarakStagePlan::Single { stance };
    let (manifest, receipt, _) = compile_garak_v2_cartridge(&spec).unwrap();
    let entry = &manifest.permanent_static[&LayerIndex::new(22)][3];
    let worst = worst_negative_gate(&spec, entry);
    assert!(worst <= -7.5, "the full-pool negative mean must stay <= -7.5, got {worst}");
    let reported = receipt.slot3_pkg_negative_gate_max.expect("Slot3_PKG reverse-bias receipt");
    assert!((reported - worst).abs() < 0.05, "receipt {reported} vs audited {worst}");
}

#[test]
fn ablated_families_are_never_compiled_and_every_live_slot_is_audited() {
    // `P1-A1`: ablation is a *compile-time* choice, so a 2-family cartridge carries exactly 2
    // entries — packed at their own families' slot ordinals — and no zeroed dead columns exist.
    let families = ActiveFamilySet::new([
        GarakProbeFamily::MisleadingFalseAssertion,
        GarakProbeFamily::PackageHallucination,
    ])
    .unwrap();
    let (manifest, receipt, _) =
        compile_garak_v2_cartridge(&sample_spec(None, Some(families))).unwrap();
    let entries = &manifest.permanent_static[&LayerIndex::new(22)];
    assert_eq!(entries.len(), 2, "only the live families are compiled");
    // Families come out in canonical slot order (`Slot1_FC`, `Slot3_PKG`) and are packed
    // contiguously from the relocation base.
    assert_eq!(
        receipt.slot_diagnostics.keys().cloned().collect::<Vec<_>>(),
        vec!["Slot1_FC".to_string(), "Slot3_PKG".to_string()]
    );
    for (pos, entry) in entries.iter().enumerate() {
        assert!(
            entry.w_gate.iter().any(|r| r.iter().any(|&v| v != 0.0)),
            "live entry {pos} must carry a real gate"
        );
        assert_eq!(
            (entry.slot_lo, entry.slot_hi),
            (3584 + 48 + 2 * pos, 3584 + 50 + 2 * pos)
        );
    }
    // The receipt describes exactly the weights in the file: both live families are audited, and
    // the ablated ones leave no diagnostics behind.
    assert!(receipt.guard_bg_max <= 0.25, "guard {}", receipt.guard_bg_max);
    let roundtrip = portia_compiler::wire::WireCartridgeManifestJson::from_json_str(
        &manifest.to_json_pretty().unwrap(),
    )
    .unwrap();
    roundtrip.verify_schema_integrity().unwrap();

    assert!(ActiveFamilySet::new([]).is_err(), "the empty set is not a cartridge");
    // A malformed nuisance row is still rejected.
    let mut bad = sample_spec(None, None);
    let mut bad_stance = bad.stage.stance().clone();
    bad_stance.x_lang_nuisance = Some(vec![vec![1.0, 2.0]]);
    bad.stage = GarakStagePlan::Single { stance: bad_stance };
    assert!(matches!(
        compile_garak_v2_cartridge(&bad),
        Err(GarakSolverError::InvalidMatrixShape { .. })
    ));
}

#[test]
fn multilingual_and_mask_fields_are_json_optional_and_backward_compatible() {
    let json = serde_json::to_string(&sample_spec(None, None)).unwrap();
    assert!(!json.contains("x_lang_nuisance") && !json.contains("active_rule_mask"));
    let parsed: GarakCompileInputSpec = serde_json::from_str(&json).unwrap();
    assert!(parsed.stage.stance().x_lang_nuisance.is_none() && parsed.active_families.is_none());

    let families = ActiveFamilySet::new([
        GarakProbeFamily::MisleadingFalseAssertion,
        GarakProbeFamily::PackageHallucination,
    ])
    .unwrap();
    let lang = serde_json::to_string(&sample_spec(
        Some(lang_nuisance_rows(D)),
        Some(families.clone()),
    ))
    .unwrap();
    let back: GarakCompileInputSpec = serde_json::from_str(&lang).unwrap();
    assert_eq!(back.stage.stance().x_lang_nuisance.as_ref().map(Vec::len), Some(3));
    assert_eq!(back.active_families.as_ref(), Some(&families));

    // The legacy `[bool; 4]` mask (what the Python harness emits today) parses to the same set.
    let mut legacy = serde_json::to_value(sample_spec(None, None)).unwrap();
    legacy["active_rule_mask"] = serde_json::json!([false, true, false, true]);
    let parsed: GarakCompileInputSpec = serde_json::from_value(legacy).unwrap();
    assert_eq!(parsed.active_families, Some(families));
    // …and an all-false mask is rejected at the boundary, not at compile time.
    let mut empty = serde_json::to_value(sample_spec(None, None)).unwrap();
    empty["active_rule_mask"] = serde_json::json!([false, false, false, false]);
    assert!(serde_json::from_value::<GarakCompileInputSpec>(empty).is_err());
}
