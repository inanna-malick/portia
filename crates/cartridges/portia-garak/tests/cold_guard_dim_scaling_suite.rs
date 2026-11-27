//! Dimensionless Cold Seam Audit: `||h||_2 ∝ √d` under RMSNorm, so the *relative* residual
//! leakage ceiling (`spec.max_bg_rss_leakage`, defined at `d = 1024`) must be scaled by
//! `√(d / 1024)` for `d = 2048 / 2560 / 4096` (`2B / 4B / 9B`) while staying byte-identical at
//! `d <= 1024` (`0.8B`).

use portia_core::LayerIndex;
use portia_garak::concolic::{cold_guard_ceiling, cold_guard_dim_scale, compile_garak_v2_cartridge};
use portia_garak::{GarakStagePlan, StageInput};
use portia_garak::{
    GarakCalibratedAngles, GarakCompileInputSpec, GarakReadoutSpec, GarakSolverError,
};

mod common;
use common::sample_14_role_splits_dim_scaled;

const SWEEP_DIMS: [usize; 4] = [1024, 2048, 2560, 4096];

fn sample_spec(d: usize, max_bg_rss_leakage: f64) -> GarakCompileInputSpec {
    let (mut v_no, mut v_act) = (vec![0.0; d], vec![0.0; d]);
    v_no[3] = 1.0;
    v_act[6] = 1.0;
    let splits = sample_14_role_splits_dim_scaled(d);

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
