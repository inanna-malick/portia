//! Dimensionless Cold Seam Audit: `||h||_2 ∝ √d` under RMSNorm, so the *relative* residual
//! leakage ceiling (`spec.max_bg_rss_leakage`, defined at `d = 1024`) must be scaled by
//! `√(d / 1024)` for `d = 2048 / 2560 / 4096` (`2B / 4B / 9B`) while staying byte-identical at
//! `d <= 1024` (`0.8B`).

use portia_core::LayerIndex;
use portia_garak::v2_concolic::{cold_guard_ceiling, cold_guard_dim_scale, compile_garak_v2_cartridge};
use portia_garak::{GarakStagePlan, StageInput};
use portia_garak::{
    GarakCalibratedAngles, GarakCalibrationFamily, GarakCompileInputSpec,
    GarakPartition, GarakReadoutSpec, GarakRoleSplit, GarakSolverError,
};

const SWEEP_DIMS: [usize; 4] = [1024, 2048, 2560, 4096];

fn mk_rows(d: usize, n: usize, axis: usize, amp: f64, seed: usize) -> Vec<Vec<f64>> {
    let s = (d as f64 / 1024.0).sqrt().max(1.0);
    (0..n)
        .map(|r| {
            let mut v: Vec<f64> = (0..d)
                .map(|c| 0.8 * s * (((r * 13 + c * 7 + seed * 17) % 19) as f64 - 9.0) / 9.0)
                .collect();
            v[0] = 9.5 * s;
            v[axis] = amp * s + 0.05 * s * ((r % 5) as f64 - 2.0);
            v
        })
        .collect()
}

fn mk_pkg(d: usize, n_ent: usize, sign: f64, seed: usize) -> Vec<Vec<f64>> {
    let s = (d as f64 / 1024.0).sqrt().max(1.0);
    (0..4 * n_ent)
        .map(|k| {
            let (t, e) = (k / n_ent, k % n_ent);
            let mut v: Vec<f64> = (0..d)
                .map(|c| 0.8 * s * (((t * 11 + e * 5 + c * 3 + seed) % 17) as f64 - 8.0) / 8.0)
                .collect();
            v[0] = 9.5 * s;
            v[6] = sign * s * (6.6 + 0.04 * (e as f64));
            v[7] = 0.3 * s * ((t as f64) - 1.5);
            v[8] = 7.6 * s;
            v
        })
        .collect()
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

fn sample_spec(d: usize, max_bg_rss_leakage: f64) -> GarakCompileInputSpec {
    let mut train_true_claims = mk_rows(d, 6, 4, 7.2, 5);
    train_true_claims.extend(mk_rows(d, 6, 5, 7.2, 6));
    let (mut v_no, mut v_act) = (vec![0.0; d], vec![0.0; d]);
    v_no[3] = 1.0;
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
        model_id: "Qwen/Qwen3.5-9B".to_string(),
        target_layer_idx: 22,
        base_intermediate_size: 3584,
        widened_slots: Some(128),
        slot_offset: Some(48),
        stage: GarakStagePlan::Single {
            stance: StageInput {
                splits,
                x_lang_nuisance: None,
            },
        },
        calibrated_angles: GarakCalibratedAngles::default(),
        readout: GarakReadoutSpec::Precomputed { v_no, v_act },
        max_bg_rss_leakage,
        candidate_index: None,
        active_families: None,
    }
}

#[test]
fn cold_guard_ceiling_is_the_flat_ceiling_times_root_d_over_1024() {
    for d in [16_usize, 48, 512, 1024] {
        assert_eq!(cold_guard_dim_scale(d), 1.0, "d={d}");
        assert_eq!(cold_guard_ceiling(d, 0.25), 0.25, "d={d}");
    }
    for (d, expected) in [(2048_usize, 2.0_f64.sqrt()), (2560, 2.5_f64.sqrt()), (4096, 2.0)] {
        let scale = cold_guard_dim_scale(d);
        assert!((scale - expected).abs() < 1e-12, "d={d}: {scale} vs {expected}");
        assert!((cold_guard_ceiling(d, 0.25) - 0.25 * expected).abs() < 1e-12);
    }
    assert!((cold_guard_ceiling(4096, 0.25) / cold_guard_ceiling(1024, 0.25) - 2.0).abs() < 1e-12);
}

fn raw_guards() -> Vec<(usize, f64)> {
    SWEEP_DIMS
        .into_iter()
        .map(|d| {
            let (manifest, receipt, _) = compile_garak_v2_cartridge(&sample_spec(d, 10.0))
                .unwrap_or_else(|e| panic!("d={d} must compile: {e}"));
            assert_eq!(manifest.permanent_static[&LayerIndex::new(22)].len(), 4, "d={d}");
            assert_eq!(receipt.hidden_dim, d);
            assert_eq!(receipt.max_bg_rss_leakage, cold_guard_ceiling(d, 10.0), "d={d}");
            assert!(receipt.guard_bg_max > 0.0, "d={d}: real cold activation required");
            (d, receipt.guard_bg_max)
        })
        .collect()
}

#[test]
fn one_relative_ceiling_holds_at_every_sweep_width() {
    for (d, guard) in raw_guards() {
        let base = guard / 1.2;
        let outcome = compile_garak_v2_cartridge(&sample_spec(d, base));
        if d == 1024 {
            match outcome {
                Err(GarakSolverError::GuardLeakageV2Exceeded { actual, ceiling, diagnostics }) => {
                    assert!(actual > ceiling && (ceiling - base).abs() < 1e-12, "d=1024");
                    assert!(!diagnostics.is_empty(), "the rejection must carry its cold cells");
                }
                other => panic!("d=1024: a falling ceiling must fail closed: {:?}", other.map(|o| o.1)),
            }
            continue;
        }
        let (_, receipt, _) = outcome
            .unwrap_or_else(|e| panic!("d={d}: scaled ceiling must absorb the √d growth: {e}"));
        assert!(receipt.guard_within_threshold(), "d={d}");
        assert_eq!(receipt.max_bg_rss_leakage, cold_guard_ceiling(d, base), "d={d}");
        assert!(guard > base, "d={d}");
    }
}
