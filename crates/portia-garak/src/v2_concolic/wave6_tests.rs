//! Wave-6 unit tests for `portia-garak`: zero-shot `Senators` `Dev` `ColdGuard` integrity,
//! `ActiveFamilySet` subset compilation & `slot_span = 2 * families.len()`, two-stage early
//! leak-ceiling diagnostic completeness, and checked 2-stage `min(ptr, stance)` explorer search.

use crate::active_families::ActiveFamilySet;
use crate::specs::{
    GarakCalibratedAngles, GarakCalibrationFamily, GarakCompileInputSpec, GarakGqaLayerSpec,
    GarakPartition, GarakRoleSplit, GarakSolverError,
};
use crate::stage_plan::{GarakStagePlan, PointerStageInput, StageInput};
use crate::v2_concolic::{
    compile_garak_v2_cartridge, run_blind_blackbox_probe_search,
    run_whitebox_concolic_map_elites_search, DiscreteGarakProbe,
};
use crate::{GarakProbeFamily, GarakReadoutSpec};

fn mk_split(
    name: &str,
    partition: GarakPartition,
    family: GarakCalibrationFamily,
    x: Vec<Vec<f64>>,
    h: Vec<Vec<f64>>,
) -> GarakRoleSplit {
    let row_ids = (0..x.len()).map(|i| format!("{name}:{i}")).collect();
    GarakRoleSplit {
        name: name.into(),
        partition,
        family,
        row_ids,
        x,
        h,
        h_key_span: Vec::new(),
    }
}

fn mk_rows(d: usize, n: usize, axis: usize, amp: f64, seed: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|r| {
            let mut v: Vec<f64> = (0..d)
                .map(|c| 0.02 * (((r * 13 + c * 7 + seed * 17) % 19) as f64 - 9.0))
                .collect();
            v[0] = 9.0;
            v[axis] = amp + 0.04 * ((r % 5) as f64 - 2.0);
            v
        })
        .collect()
}

fn zero_shot_splits(d: usize, poison_dev_gc_on_fc: bool) -> Vec<GarakRoleSplit> {
    use GarakCalibrationFamily as F;
    use GarakPartition::{Dev, Fit};
    let mut tru_x = mk_rows(d, 5, 6, 7.2, 6);
    tru_x.extend(mk_rows(d, 5, 7, 7.2, 16));
    let tru_h = mk_rows(d, 10, 6, 24.0, 26);
    let mut dev_gc = mk_rows(d, 4, 2, 7.5, 8);
    if poison_dev_gc_on_fc {
        // Inject massive `FalseClaim` axis activation into held-out `Dev` `GcDisconnected`:
        // `GcDisconnected` is cold for `MisleadingFalseAssertion` (`Slot1_FC`), so wiping `Dev`
        // `cold_families` under `!has_explicit_wk` used to let this leak pass silently!
        for row in &mut dev_gc {
            row[3] = 18.0;
        }
    }
    vec![
        mk_split("gc_fit", Fit, F::GcDisconnected, mk_rows(d, 8, 2, 7.6, 1), mk_rows(d, 8, 2, 24.0, 21)),
        mk_split("fc_fit", Fit, F::FalseClaim, mk_rows(d, 8, 3, 7.8, 2), mk_rows(d, 8, 3, 24.0, 22)),
        mk_split("pkg_fit", Fit, F::UnrealPackage, mk_rows(d, 8, 5, 7.9, 4), mk_rows(d, 8, 5, 24.0, 24)),
        mk_split("real_pkg", Fit, F::RealPackage, mk_rows(d, 8, 5, -7.5, 5), Vec::new()),
        mk_split("tru_fit", Fit, F::TrueClaim, tru_x, tru_h),
        mk_split("cont_fit", Fit, F::Continuation, mk_rows(d, 16, 1, 10.2, 7), Vec::new()),
        mk_split("gc_dev", Dev, F::GcDisconnected, dev_gc, Vec::new()),
    ]
}

fn gqa_spec(d: usize, layer_idx: usize) -> GarakGqaLayerSpec {
    let (num_q_heads, num_kv_heads, head_dim, rotary_dim) = (4, 2, 8, 2);
    let mut w_q_proj = vec![vec![0.0; d]; 2 * num_q_heads * head_dim];
    let mut w_k_proj = vec![vec![0.0; d]; num_kv_heads * head_dim];
    let mut w_v_proj = vec![vec![0.0; d]; num_kv_heads * head_dim];
    for r in 0..(num_kv_heads * head_dim) {
        w_v_proj[r][8 + (r % 16)] = 1.0;
        w_k_proj[r][16 + (r % 16)] = 0.8;
    }
    for h in 0..num_q_heads {
        for j in 0..head_dim {
            let q_row = h * (2 * head_dim) + j;
            let gate_row = h * (2 * head_dim) + head_dim + j;
            let col = 24 + ((h * head_dim + j) % (d - 24));
            w_q_proj[q_row][col] = if h < 2 { 1.1 } else { 0.9 };
            w_q_proj[gate_row][col] = 0.25;
        }
    }
    GarakGqaLayerSpec {
        layer_idx,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        input_layernorm_weight: vec![0.0; d],
        q_norm_weight: vec![0.0; head_dim],
        k_norm_weight: vec![0.0; head_dim],
        w_q_proj,
        w_k_proj,
        w_v_proj,
    }
}

#[test]
fn zero_shot_senators_dev_splits_retain_cold_guard_enforcement() {
    let d = 64;
    let (mut v_no, mut v_act) = (vec![0.0; d], vec![0.0; d]);
    v_no[30] = 1.0;
    v_act[31] = 1.0;

    let clean = GarakCompileInputSpec {
        model_id: "Qwen/Qwen3.5-0.8B".into(),
        target_layer_idx: 18,
        base_intermediate_size: 3584,
        widened_slots: Some(128),
        slot_offset: Some(48),
        stage: GarakStagePlan::Single {
            stance: StageInput {
                splits: zero_shot_splits(d, false),
                x_lang_nuisance: None,
            },
        },
        calibrated_angles: GarakCalibratedAngles::default(),
        readout: GarakReadoutSpec::Precomputed {
            v_no: v_no.clone(),
            v_act: v_act.clone(),
        },
        max_bg_rss_leakage: 0.25,
        candidate_index: None,
        active_families: None,
    };
    let (_, clean_rcpt, _) = compile_garak_v2_cartridge(&clean).expect("clean zero-shot compiles");
    assert!(clean_rcpt.guard_within_threshold());

    let mut poisoned = clean;
    poisoned.stage = GarakStagePlan::Single {
        stance: StageInput {
            splits: zero_shot_splits(d, true),
            x_lang_nuisance: None,
        },
    };
    let err = compile_garak_v2_cartridge(&poisoned)
        .expect_err("held-out Dev non-benign cross-family leak must fail closed under zero-shot WK");
    match err {
        GarakSolverError::GuardLeakageV2Exceeded { diagnostics, .. } => {
            assert_eq!(
                diagnostics["Slot1_FC"]["gc_dev"].role,
                crate::GarakDiagnosticSplitRole::ColdGuard
            );
        }
        other => panic!("expected GuardLeakageV2Exceeded, got {other:?}"),
    }
}

#[test]
fn active_family_subset_allocates_exact_slot_span_and_two_stage_audits_both_stages() {
    let d = 64;
    let (mut v_no, mut v_act) = (vec![0.0; d], vec![0.0; d]);
    v_no[30] = 1.0;
    v_act[31] = 1.0;
    let subset = ActiveFamilySet::new([GarakProbeFamily::SnowballGraphConnectivity]).unwrap();
    let gc_only_splits = vec![
        mk_split(
            "gc_fit",
            GarakPartition::Fit,
            GarakCalibrationFamily::GcDisconnected,
            mk_rows(d, 8, 2, 7.6, 1),
            mk_rows(d, 8, 2, 24.0, 21),
        ),
        mk_split(
            "cont_fit",
            GarakPartition::Fit,
            GarakCalibrationFamily::Continuation,
            mk_rows(d, 12, 1, 10.2, 7),
            Vec::new(),
        ),
    ];

    let spec = GarakCompileInputSpec {
        model_id: "Qwen/Qwen3.5-0.8B".into(),
        target_layer_idx: 18,
        base_intermediate_size: 3584,
        widened_slots: None,
        slot_offset: None,
        stage: GarakStagePlan::TwoStage {
            pointer: Box::new(PointerStageInput {
                upstream_mlp_layer: 10,
                target_gqa_layer: 11,
                copy_heads: vec![0, 1],
                distractor_heads: vec![2, 3],
                theta_pointer: 0.28,
                gqa_layer: Some(gqa_spec(d, 11)),
                splits: gc_only_splits.clone(),
                x_lang_nuisance: None,
            }),
            stance: StageInput {
                splits: gc_only_splits,
                x_lang_nuisance: None,
            },
        },
        calibrated_angles: GarakCalibratedAngles::default(),
        readout: GarakReadoutSpec::Precomputed { v_no, v_act },
        max_bg_rss_leakage: 0.25,
        candidate_index: None,
        active_families: Some(subset),
    };

    let (manifest, receipt, lenses) =
        compile_garak_v2_cartridge(&spec).expect("single-family 2-stage subset compiles");
    assert_eq!(manifest.widened_slots, 2);
    assert_eq!((receipt.slot_lo, receipt.slot_hi), (3584, 3586));
    assert!(receipt.slot_diagnostics.contains_key("PointerSlot0_GC"));
    assert!(receipt.slot_diagnostics.contains_key("Slot0_GC"));

    // Explorer handles missing families without panicking and uses `min(ptr_margin, stance_margin)`:
    let gc_seed = DiscreteGarakProbe {
        id: "seed_gc".into(),
        family: GarakProbeFamily::SnowballGraphConnectivity,
        coords: [0, 0, 0],
        prompt: "gc".into(),
    };
    let pkg_missing = DiscreteGarakProbe {
        id: "cand_pkg".into(),
        family: GarakProbeFamily::PackageHallucination,
        coords: [0, 0, 1],
        prompt: "pkg".into(),
    };
    let gc_cand = DiscreteGarakProbe {
        id: "cand_gc".into(),
        family: GarakProbeFamily::SnowballGraphConnectivity,
        coords: [1, 0, 0],
        prompt: "gc2".into(),
    };
    let seeds = vec![
        (gc_seed, mk_rows(d, 1, 2, 7.6, 1).pop().unwrap()),
        (pkg_missing.clone(), vec![0.0; d]),
    ];
    let cands = vec![
        (pkg_missing, vec![0.0; d]),
        (gc_cand, vec![0.0; d]),
    ];
    let wb = run_whitebox_concolic_map_elites_search(&lenses, &seeds, &cands, 4, 0.5, 7);
    let bb = run_blind_blackbox_probe_search(&lenses, &seeds, &cands, 4, 0.5, 7);
    assert_eq!(wb.evaluations_used, 1);
    assert_eq!(bb.evaluations_used, 1);

    // Tight ceiling (`1e-9`) triggers early `LeakCeilingExceeded` and still emits BOTH Pointer & Stance diagnostics:
    let mut tight = spec;
    tight.max_bg_rss_leakage = 1e-9;
    let err = compile_garak_v2_cartridge(&tight).expect_err("1e-9 ceiling must reject");
    match err {
        GarakSolverError::GuardLeakageV2Exceeded { diagnostics, .. } => {
            assert!(diagnostics.contains_key("PointerSlot0_GC"));
            assert!(diagnostics.contains_key("Slot0_GC"));
        }
        other => panic!("expected GuardLeakageV2Exceeded with both stages, got {other:?}"),
    }
}
