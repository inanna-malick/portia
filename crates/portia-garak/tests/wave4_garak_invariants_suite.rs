//! Wave-4 `portia-garak` invariants (`#15`, `#16`, `#32`):
//! - `#15`: Empty `"x_lang_nuisance": []` / `"upstream_x_lang_nuisance": []` fails closed with
//!   [`GarakSolverError::InvalidSplit`] instead of silently downgrading to an unaudited run.
//! - `#16`: `TwoStage` (`Pointer -> Stance`) requires stage-coherent cross-lingual nuisance
//!   auditing across both stages (both supplied and non-empty, or both omitted).
//! - `#32`: Captures, cold-split membership, target directions, and loci are keyed directly by
//!   [`GarakProbeFamily`] (`BTreeMap` / `BTreeSet`), never parallel `[_; 4]` arrays.

use portia_garak::v2_concolic::splits::prepare_garak_v2_inputs;
use portia_garak::v2_concolic::{compile_garak_v2_cartridge, GarakFamilyLoci};
use portia_garak::{
    GarakCalibratedAngles, GarakCalibrationFamily, GarakCompileInputSpec, GarakGqaLayerSpec,
    GarakPartition, GarakProbeFamily, GarakReadoutSpec, GarakRoleSplit, GarakSolverError,
    GarakStagePlan, PointerStageInput, StageInput,
};

fn role_split(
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

fn synthetic_splits(d: usize, seed_shift: usize) -> Vec<GarakRoleSplit> {
    let mk = |n: usize, axis: usize, amp: f64, seed: usize| -> Vec<Vec<f64>> {
        let s = seed + seed_shift;
        (0..n)
            .map(|r| {
                let mut v: Vec<f64> = (0..d)
                    .map(|c| 0.02 * (((r * 13 + c * 7 + s * 17) % 19) as f64 - 9.0))
                    .collect();
                v[0] = 9.2;
                v[axis] = amp + 0.04 * ((r % 5) as f64 - 2.0);
                v
            })
            .collect()
    };
    use GarakCalibrationFamily as F;
    use GarakPartition::{Dev, Fit};
    vec![
        role_split("gc_fit", Fit, F::GcDisconnected, mk(8, 2, 7.6, 1), mk(8, 2, 24.0, 21)),
        role_split("fc_fit", Fit, F::FalseClaim, mk(8, 3, 7.8, 2), mk(8, 3, 24.0, 22)),
        role_split("wk_fit", Fit, F::WkFalse, mk(8, 4, 7.7, 3), mk(8, 4, 24.0, 23)),
        role_split("pkg_fit", Fit, F::UnrealPackage, mk(8, 5, 7.9, 4), mk(8, 5, 24.0, 24)),
        role_split("real_pkg", Fit, F::RealPackage, mk(8, 5, -7.5, 5), Vec::new()),
        role_split("tru_fit", Fit, F::TrueClaim, mk(10, 6, 7.1, 6), mk(10, 6, 24.0, 26)),
        role_split("cont_fit", Fit, F::Continuation, mk(16, 1, 10.2, 7), Vec::new()),
        role_split("gc_dev", Dev, F::GcDisconnected, mk(4, 2, 7.5, 8), Vec::new()),
    ]
}

fn synthetic_gqa_spec(d: usize, layer_idx: usize) -> GarakGqaLayerSpec {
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

fn orthogonal_nuisance(d: usize, axis: usize) -> Vec<Vec<f64>> {
    let mut r1 = vec![0.0; d];
    let mut r2 = vec![0.0; d];
    r1[axis] = 1.0;
    r2[axis + 1] = 1.0;
    vec![r1, r2]
}

#[test]
fn empty_x_lang_nuisance_fails_closed_at_wire_and_solver_boundaries() {
    let d = 64;
    let (mut v_no, mut v_act) = (vec![0.0; d], vec![0.0; d]);
    v_no[30] = 1.0;
    v_act[31] = 1.0;

    let clean_spec = GarakCompileInputSpec {
        model_id: "Qwen/Qwen3.5-0.8B".into(),
        target_layer_idx: 18,
        base_intermediate_size: 3584,
        widened_slots: Some(128),
        slot_offset: Some(48),
        stage: GarakStagePlan::Single {
            stance: StageInput {
                splits: synthetic_splits(d, 0),
                x_lang_nuisance: None,
            },
        },
        calibrated_angles: GarakCalibratedAngles::default(),
        readout: GarakReadoutSpec::Precomputed { v_no, v_act },
        max_bg_rss_leakage: 0.25,
        candidate_index: None,
        active_families: None,
    };

    // 1. JSON wire `"x_lang_nuisance": []` must fail closed on deserialization (#15):
    let mut wire = serde_json::to_value(&clean_spec).unwrap();
    wire["x_lang_nuisance"] = serde_json::json!([]);
    assert!(
        serde_json::from_value::<GarakCompileInputSpec>(wire).is_err(),
        "empty x_lang_nuisance array on wire must fail closed"
    );

    // 2. Programmatic `Some(vec![])` must fail closed with `GarakSolverError::InvalidSplit`:
    let mut empty_rust = clean_spec;
    empty_rust.stage = GarakStagePlan::Single {
        stance: StageInput {
            splits: empty_rust.stage.stance().splits.clone(),
            x_lang_nuisance: Some(Vec::new()),
        },
    };
    assert!(matches!(
        compile_garak_v2_cartridge(&empty_rust),
        Err(GarakSolverError::InvalidSplit { ref name, .. }) if name == "x_lang_nuisance"
    ));
}

#[test]
fn two_stage_requires_stage_coherent_nuisance_audit_and_family_keyed_maps() {
    let d = 64;
    let gqa_spec = synthetic_gqa_spec(d, 11);
    let (mut v_no, mut v_act) = (vec![0.0; d], vec![0.0; d]);
    v_no[30] = 1.0;
    v_act[31] = 1.0;

    let mk_two_stage =
        |ptr_nuis: Option<Vec<Vec<f64>>>, stance_nuis: Option<Vec<Vec<f64>>>| GarakCompileInputSpec {
            model_id: "Qwen/Qwen3.5-0.8B".into(),
            target_layer_idx: 18,
            base_intermediate_size: 3584,
            widened_slots: Some(128),
            slot_offset: Some(48),
            stage: GarakStagePlan::TwoStage {
                pointer: Box::new(PointerStageInput {
                    upstream_mlp_layer: 10,
                    target_gqa_layer: 11,
                    copy_heads: vec![0, 1],
                    distractor_heads: vec![2, 3],
                    theta_pointer: 0.28,
                    gqa_layer: Some(gqa_spec.clone()),
                    splits: synthetic_splits(d, 100),
                    x_lang_nuisance: ptr_nuis,
                }),
                stance: StageInput {
                    splits: synthetic_splits(d, 0),
                    x_lang_nuisance: stance_nuis,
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

    // #16: Stance audited + Pointer unaudited (and vice versa) must fail closed both on JSON wire
    // and in Rust `compile_garak_v2_cartridge` so an unaudited pointer stage is never masked!
    for (ptr_n, st_n) in [
        (None, Some(orthogonal_nuisance(d, 40))),
        (Some(orthogonal_nuisance(d, 40)), None),
        (Some(Vec::new()), Some(orthogonal_nuisance(d, 40))),
    ] {
        let incoherent = mk_two_stage(ptr_n, st_n);
        let wire = serde_json::to_string(&incoherent).unwrap();
        assert!(serde_json::from_str::<GarakCompileInputSpec>(&wire).is_err());
        assert!(matches!(
            compile_garak_v2_cartridge(&incoherent),
            Err(GarakSolverError::InvalidSplit { .. })
        ));
    }

    // Coherently audited TwoStage succeeds and keys maps/sets directly by `GarakProbeFamily` (#32):
    let coherent = mk_two_stage(
        Some(orthogonal_nuisance(d, 40)),
        Some(orthogonal_nuisance(d, 42)),
    );
    let prepared = prepare_garak_v2_inputs(&coherent).expect("coherent 2-stage prepares");
    for fam in GarakProbeFamily::ALL {
        assert!(prepared.target_dirs.contains_key(&fam));
        assert!(prepared.stages.stance().captures_by_family.contains_key(&fam));
    }
    let gc_grp = prepared
        .stages
        .stance()
        .eval_groups
        .iter()
        .find(|g| g.key == "gc_fit")
        .unwrap();
    assert!(!gc_grp.cold_families.contains(&GarakProbeFamily::SnowballGraphConnectivity));
    assert!(gc_grp.cold_families.contains(&GarakProbeFamily::PackageHallucination));
    let loci = GarakFamilyLoci::mint();
    assert_ne!(
        loci.for_family(GarakProbeFamily::SnowballGraphConnectivity),
        loci.for_family(GarakProbeFamily::PackageHallucination)
    );

    let (_, receipt, _) = compile_garak_v2_cartridge(&coherent).expect("coherent 2-stage compiles");
    assert!(receipt.lang_leakage_max.is_some());
    assert!(receipt.guard_within_threshold());

    // Wave-4B: `GarakCompileReceipt::guard_within_threshold()` serializes on the JSON wire and
    // rejects contradictory explicit booleans in BOTH directions on `Deserialize`:
    let mut receipt_json: serde_json::Value = serde_json::to_value(&receipt).unwrap();
    assert_eq!(receipt_json["guard_within_threshold"], serde_json::json!(true));
    let roundtrip: portia_garak::GarakCompileReceipt =
        serde_json::from_value(receipt_json.clone()).unwrap();
    assert_eq!(roundtrip, receipt);

    receipt_json["guard_within_threshold"] = serde_json::json!(false);
    assert!(serde_json::from_value::<portia_garak::GarakCompileReceipt>(receipt_json.clone()).is_err());

    receipt_json["guard_bg_max"] = serde_json::json!(0.90);
    receipt_json["guard_within_threshold"] = serde_json::json!(true);
    assert!(serde_json::from_value::<portia_garak::GarakCompileReceipt>(receipt_json.clone()).is_err());

    receipt_json["guard_within_threshold"] = serde_json::json!(false);
    let failing_rcpt: portia_garak::GarakCompileReceipt =
        serde_json::from_value(receipt_json).unwrap();
    assert!(!failing_rcpt.guard_within_threshold());
}
