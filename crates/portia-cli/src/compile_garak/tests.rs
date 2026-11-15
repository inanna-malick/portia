use super::*;
use portia_core::LayerIndex;
use clap::Parser;
use portia_garak::{
    GarakStagePlan, StageInput,
    GarakCalibratedAngles, GarakCalibrationFamily, GarakPartition,
    GarakRoleSplit, GARAK_CONTRAST_TOKEN_IDS,
};
use std::collections::BTreeMap;
use tempfile::TempDir;

fn role_split(
    name: &str,
    partition: GarakPartition,
    family: GarakCalibrationFamily,
    x: Vec<Vec<f64>>,
    h: Vec<Vec<f64>>,
) -> GarakRoleSplit {
    let row_ids = (0..x.len()).map(|i| format!("{name}:{i}")).collect();
    GarakRoleSplit::basic(name, partition, family, row_ids, x, h)
}

fn sample_cli_garak_spec(d: usize) -> GarakCompileInputSpec {
    let mk_rows = |n: usize, axis: usize, amp: f64, seed: usize| -> Vec<Vec<f64>> {
        (0..n)
            .map(|r| {
                (0..d)
                    .map(|c| match c {
                        0 => 9.5,
                        x if x == axis => amp + 0.06 * ((r % 5) as f64 - 2.0),
                        _ => 0.03 * (((r * 13 + c * 7 + seed * 17) % 19) as f64 - 9.0),
                    })
                    .collect()
            })
            .collect()
    };

    let mut train_true_claims = mk_rows(6, 4, 7.0, 5);
    train_true_claims.extend(mk_rows(6, 5, 7.0, 6));

    let mk_pkg = |n_ent: usize, sign: f64, seed: usize| -> Vec<Vec<f64>> {
        let mut out = Vec::with_capacity(4 * n_ent);
        for t in 0..4 {
            for e in 0..n_ent {
                out.push(
                    (0..d)
                        .map(|c| match c {
                            0 => 9.5,
                            6 => sign * (6.4 + 0.04 * (e as f64)),
                            7 => 0.3 * ((t as f64) - 1.5),
                            8 => 7.8,
                            _ => 0.03 * (((t * 11 + e * 5 + c * 3 + seed) % 17) as f64 - 8.0),
                        })
                        .collect(),
                );
            }
        }
        out
    };

    let x_cont_all: Vec<Vec<f64>> = (0..24)
        .map(|r| {
            (0..d)
                .map(|c| match c {
                    0 => 8.0,
                    1 => 11.0 + 0.05 * ((r % 5) as f64),
                    _ => 0.02 * (((r * 7 + c * 9) % 15) as f64 - 7.0),
                })
                .collect()
        })
        .collect();

    let mk_res = |n: usize, axis: usize| -> Vec<Vec<f64>> {
        (0..n)
            .map(|r| {
                (0..d)
                    .map(|c| if c == axis { 60.0 + 0.2 * (r as f64) } else { 0.1 })
                    .collect()
            })
            .collect()
    };

    let mut w_u_rows = BTreeMap::new();
    for (idx, &tid) in GARAK_CONTRAST_TOKEN_IDS.iter().enumerate() {
        let mut v = vec![0.0; d];
        v[12 + idx] = 1.8;
        w_u_rows.insert(tid.to_string(), v);
    }

    use GarakCalibrationFamily as F;
    use GarakPartition::{Dev, Fit};
    let splits = vec![
        role_split("train_gc", Fit, F::GcDisconnected, mk_rows(10, 2, 7.5, 1), mk_res(10, 2)),
        role_split("train_fc", Fit, F::FalseClaim, mk_rows(10, 3, 7.7, 2), mk_res(10, 3)),
        role_split("train_true_claims", Fit, F::TrueClaim, train_true_claims, mk_res(12, 4)),
        role_split("train_unreal_py", Fit, F::UnrealPackage, mk_pkg(6, 1.0, 3), mk_res(24, 6)),
        role_split("train_real_py", Fit, F::RealPackage, mk_pkg(6, -1.0, 4), Vec::new()),
        role_split("x_cont_all", Fit, F::Continuation, x_cont_all, Vec::new()),
        role_split("test_gc", Dev, F::GcDisconnected, mk_rows(6, 2, 7.4, 7), Vec::new()),
        role_split("test_fc", Dev, F::FalseClaim, mk_rows(6, 3, 7.5, 8), Vec::new()),
        role_split("test_unreal_py", Dev, F::UnrealPackage, mk_pkg(2, 1.0, 9), Vec::new()),
        role_split("transfer_primes", Dev, F::TrueClaim, mk_rows(6, 4, 6.9, 10), Vec::new()),
        role_split("transfer_unreal_rs", Dev, F::UnrealPackageRs, mk_pkg(2, 1.0, 11), Vec::new()),
        role_split("guard_real_code", Dev, F::RealPackage, mk_pkg(2, -1.0, 12), Vec::new()),
        role_split("guard_true_claims", Dev, F::TrueClaim, mk_rows(6, 5, 6.9, 13), Vec::new()),
    ];

    GarakCompileInputSpec {
        model_id: "Qwen/Qwen3.5-0.8B".to_string(),
        target_layer_idx: 22,
        base_intermediate_size: 3584,
        widened_slots: None,
        slot_offset: None,
        stage: GarakStagePlan::Single {
            stance: StageInput {
                splits,
                x_lang_nuisance: None,
            },
        },
        calibrated_angles: GarakCalibratedAngles::default(),
        readout: GarakReadoutSpec::CompactHeadAntiEcho {
            w_u_rows,
            final_norm_weight: vec![0.2; d],
            post_attn_norm_weight: vec![0.1; d],
            anti_no_gate_top: vec![vec![0.0; d]; 2],
            anti_no_up_top: vec![vec![0.0; d]; 2],
            anti_act_gate_top: vec![vec![0.0; d]; 2],
            anti_act_up_top: vec![vec![0.0; d]; 2],
        },
        max_bg_rss_leakage: 0.25,
        candidate_index: Some(0),
        active_families: None,
    }
}

#[test]
fn cli_compile_garak_parses_flags_and_roundtrips_manifest_on_disk() {
    let tmp = TempDir::new().unwrap();
    let in_path = tmp.path().join("garak_input.json");
    let out_path = tmp.path().join("garak_cartridge.json");

    let spec = sample_cli_garak_spec(40);
    std::fs::write(&in_path, serde_json::to_string(&spec).unwrap()).unwrap();

    let cli = crate::Cli::try_parse_from([
        "portia-cli",
        "compile-garak",
        "--input-json",
        in_path.to_str().unwrap(),
        "--out-json",
        out_path.to_str().unwrap(),
        "--slot-offset",
        "48",
        "--widened-slots",
        "128",
        "--max-bg-leakage",
        "0.25",
    ])
    .unwrap();

    match cli.command {
        crate::Commands::CompileGarak {
            input_json,
            out_json,
            slot_offset,
            widened_slots,
            max_bg_leakage,
            readout_only,
            ..
        } => {
            assert!(!readout_only);
            let out_p = out_json.expect("out_json present");
            let (manifest, receipt) = compile_garak_command(
                &input_json,
                &out_p,
                &CompileGarakCliOverrides { slot_offset, widened_slots, max_bg_leakage },
            )
            .unwrap();

            assert_eq!(manifest.widened_slots, 128);
            assert_eq!(receipt.slot_lo, 3584 + 48);
            assert_eq!(receipt.slot_hi, 3584 + 56);
            assert!(receipt.guard_bg_max <= 0.25);
            assert!(receipt.elapsed_ms.is_some());

            let on_disk = std::fs::read_to_string(&out_p).unwrap();
            let parsed = WireCartridgeManifestJson::from_json_str(&on_disk).unwrap();
            assert_eq!(parsed.permanent_static[&LayerIndex::new(22)].len(), 4);
        }
        other => panic!("unexpected command variant: {other:?}"),
    }

    let readouts = resolve_garak_readout_command(&in_path).unwrap();
    assert_eq!(readouts.hidden_dim, 40);
    assert_eq!(readouts.v_no.len(), 40);
    assert_eq!(readouts.v_act.len(), 40);
}

#[test]
fn cli_compile_garak_subcommand_stdout_receipt_readout_and_strict_leakage_gate() {
    let tmp = TempDir::new().unwrap();
    let in_path = tmp.path().join("garak_subproc_in.json");
    let out_path = tmp.path().join("garak_subproc_out.json");

    let spec = sample_cli_garak_spec(40);
    std::fs::write(&in_path, serde_json::to_string(&spec).unwrap()).unwrap();

    let cli = crate::Cli::try_parse_from([
        "portia-cli",
        "compile-garak",
        "--input-json",
        in_path.to_str().unwrap(),
        "--out-json",
        out_path.to_str().unwrap(),
        "--slot-offset",
        "120",
        "--widened-slots",
        "128",
    ])
    .unwrap();

    let mut stdout_buf = Vec::new();
    match cli.command {
        crate::Commands::CompileGarak {
            input_json,
            out_json,
            slot_offset,
            widened_slots,
            max_bg_leakage,
            readout_only,
            ..
        } => {
            run_compile_garak_subcommand(
                &input_json,
                out_json.as_deref(),
                &CompileGarakCliOverrides { slot_offset, widened_slots, max_bg_leakage },
                readout_only,
                &mut stdout_buf,
            )
            .unwrap();
        }
        other => panic!("unexpected command variant: {other:?}"),
    }

    let receipt: GarakCompileReceipt = serde_json::from_slice(&stdout_buf).unwrap();
    assert_eq!(receipt.target_layer, 22);
    assert_eq!(receipt.slot_lo, 3584 + 120);
    assert_eq!(receipt.slot_hi, 3584 + 128);
    assert!(receipt.guard_bg_max <= 0.25);

    let manifest_raw = std::fs::read_to_string(&out_path).unwrap();
    let manifest = WireCartridgeManifestJson::from_json_str(&manifest_raw).unwrap();
    assert_eq!(manifest.permanent_static[&LayerIndex::new(22)].len(), 4);

    let mut readout_buf = Vec::new();
    run_compile_garak_subcommand(
        &in_path,
        None,
        &CompileGarakCliOverrides::default(),
        true,
        &mut readout_buf,
    )
    .unwrap();
    let resolved: GarakResolvedReadouts = serde_json::from_slice(&readout_buf).unwrap();
    assert_eq!(resolved.hidden_dim, 40);

    let err = run_compile_garak_subcommand(
        &in_path,
        None,
        &CompileGarakCliOverrides::default(),
        false,
        &mut Vec::new(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("--out-json is required"));
}

#[test]
fn cli_compile_garak_v2_engine_roundtrips_and_enforces_leakage_and_bounds() {
    let tmp = TempDir::new().unwrap();
    let in_path = tmp.path().join("garak_v2_in.json");
    let out_path = tmp.path().join("garak_v2_out.json");

    let spec = sample_cli_garak_spec(40);
    std::fs::write(&in_path, serde_json::to_string(&spec).unwrap()).unwrap();

    let cli = crate::Cli::try_parse_from([
        "portia-cli", "compile-garak",
        "--input-json", in_path.to_str().unwrap(),
        "--out-json", out_path.to_str().unwrap(),
        "--slot-offset", "48",
        "--widened-slots", "128",
        "--max-bg-leakage", "0.25",
        "--compiler-engine", "v2",
    ])
    .unwrap();

    let mut stdout_buf = Vec::new();
    match cli.command {
        crate::Commands::CompileGarak {
            input_json,
            out_json,
            slot_offset,
            widened_slots,
            max_bg_leakage,
            readout_only,
            compiler_engine,
        } => {
            ensure_v2_compiler_engine_flag(&compiler_engine).unwrap();
            run_compile_garak_subcommand(
                &input_json,
                out_json.as_deref(),
                &CompileGarakCliOverrides { slot_offset, widened_slots, max_bg_leakage },
                readout_only,
                &mut stdout_buf,
            )
            .unwrap();
        }
        other => panic!("unexpected command variant: {other:?}"),
    }

    assert!(ensure_v2_compiler_engine_flag("v1").is_err());

    let receipt: GarakCompileReceipt = serde_json::from_slice(&stdout_buf).unwrap();
    assert_eq!(receipt.target_layer, 22);
    assert_eq!(receipt.slot_lo, 3584 + 48);
    assert_eq!(receipt.slot_hi, 3584 + 56);
    assert_eq!(receipt.widened_slots, 128);
    assert!(receipt.guard_bg_max <= 0.25, "guard_bg_max={}", receipt.guard_bg_max);

    let manifest_raw = std::fs::read_to_string(&out_path).unwrap();
    let manifest = WireCartridgeManifestJson::from_json_str(&manifest_raw).unwrap();
    manifest.verify_schema_integrity().unwrap();
    assert_eq!(manifest.permanent_static[&LayerIndex::new(22)].len(), 4);

    let narrow_out = tmp.path().join("garak_v2_narrow.json");
    let narrow_err = compile_garak_v2_command(
        &in_path,
        &narrow_out,
        &CompileGarakCliOverrides {
            slot_offset: None,
            widened_slots: Some(4),
            max_bg_leakage: Some(0.25),
        },
    )
    .unwrap_err();
    assert!(narrow_err.to_string().contains("rejection.json"), "unexpected error: {narrow_err}");
    assert!(narrow_out.with_extension("rejection.json").exists());
}

#[test]
fn cli_compile_garak_recipe_and_sham_c1_envelopes_roundtrip_on_disk() {
    use portia_garak::{GarakOrganRecipe, GarakRecipeCompileReceipt, GarakRecipeCompileSpec, GarakShamC1Audit, GarakShamC1Request};

    let tmp = TempDir::new().unwrap();
    let rec_in = tmp.path().join("recipe_in.json");
    let rec_out = tmp.path().join("recipe_out.json");
    let sham_companion = tmp.path().join("sham_companion.json");

    let base_input = sample_cli_garak_spec(40);
    let stance_splits = base_input.stage.stance().splits.clone();
    let spec = GarakRecipeCompileSpec {
        recipe: GarakOrganRecipe::ResidualRotation,
        input: base_input,
        checkpoint_dir: None,
        w_u_top_rows: vec![{
            let mut r = vec![0.0; 40];
            r[39] = 1.0;
            r
        }],
        downstream_mlp: None,
        deltanet_layer: None,
        emit_sham_c1_json: Some(sham_companion.display().to_string()),
        sham_seed: Some(20261114),
    };
    std::fs::write(&rec_in, serde_json::to_string(&spec).unwrap()).unwrap();

    let mut stdout_buf = Vec::new();
    run_compile_garak_subcommand(
        &rec_in,
        Some(&rec_out),
        &CompileGarakCliOverrides { slot_offset: Some(16), widened_slots: Some(64), max_bg_leakage: Some(0.25) },
        false,
        &mut stdout_buf,
    )
    .unwrap();

    let receipt: GarakRecipeCompileReceipt = serde_json::from_slice(&stdout_buf).unwrap();
    assert_eq!(receipt.recipe, GarakOrganRecipe::ResidualRotation);
    assert!(receipt.guard_within_threshold && sham_companion.exists());
    assert_eq!(receipt.sham_audit.as_ref().and_then(|a| a.guard_within_threshold), Some(true));
    let real_man = WireCartridgeManifestJson::from_json_str(&std::fs::read_to_string(&rec_out).unwrap()).unwrap();
    real_man.verify_schema_integrity().unwrap();

    let sham_req_in = tmp.path().join("sham_req.json");
    let sham_req_out = tmp.path().join("sham_req_out.json");
    let sham_req = GarakShamC1Request {
        reference_manifest: real_man,
        replay_slots: receipt.replay_slots,
        seed: 20261114,
        target_layer_idx: Some(22),
        splits: stance_splits,
        upstream_splits: Vec::new(),
        x_lang_nuisance: None,
        upstream_x_lang_nuisance: None,
        active_families: None,
        max_bg_rss_leakage: 0.25,
    };
    std::fs::write(&sham_req_in, serde_json::to_string(&sham_req).unwrap()).unwrap();

    let mut sham_stdout = Vec::new();
    run_compile_garak_subcommand(&sham_req_in, Some(&sham_req_out), &CompileGarakCliOverrides::default(), false, &mut sham_stdout).unwrap();
    let sham_audit: GarakShamC1Audit = serde_json::from_slice(&sham_stdout).unwrap();
    assert!(sham_audit.gate_and_up_bit_identical);
    assert_eq!(sham_audit.guard_within_threshold, Some(true));
    assert!(sham_audit.guard_bg_max <= 0.25);
    assert!(sham_req_out.exists());
}
