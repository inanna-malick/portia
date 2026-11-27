//! Calibration and receipt invariants for `portia-garak`:
//! - `#15`: Empty `"x_lang_nuisance": []` / `"upstream_x_lang_nuisance": []` fails closed with
//!   [`GarakSolverError::InvalidSplit`] instead of silently downgrading to an unaudited run.
//! - `#16`: `TwoStage` (`Pointer -> Stance`) requires stage-coherent cross-lingual nuisance
//!   auditing across both stages (both supplied and non-empty, or both omitted).
//! - `#32`: Captures, cold-split membership, target directions, and loci are keyed directly by
//!   [`GarakProbeFamily`] (`BTreeMap` / `BTreeSet`), never parallel `[_; 4]` arrays.

use portia_garak::concolic::splits::prepare_garak_v2_inputs;
use portia_garak::concolic::{compile_garak_v2_cartridge, GarakFamilyLoci};
use portia_garak::{
    GarakCalibratedAngles, GarakCompileInputSpec, GarakGqaLayerSpec, GarakProbeFamily,
    GarakReadoutSpec, GarakRoleSplit, GarakSolverError, GarakStagePlan, PointerStageInput,
    StageInput,
};

mod common;
use common::{synthetic_two_stage_gqa_spec, synthetic_two_stage_splits};

fn synthetic_splits(d: usize, seed_shift: usize) -> Vec<GarakRoleSplit> {
    synthetic_two_stage_splits(d, seed_shift, false)
}

fn synthetic_gqa_spec(d: usize, layer_idx: usize) -> GarakGqaLayerSpec {
    synthetic_two_stage_gqa_spec(d, layer_idx, false)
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

    // `GarakCompileReceipt::guard_within_threshold()` serializes on the JSON wire and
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
