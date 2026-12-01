use super::*;
use portia_garak::{
    GarakOrganRecipe, GarakRecipeCompileReceipt, GarakRecipeCompileSpec, GarakShamC1Audit,
    GarakShamC1Request,
};

#[test]
fn cli_compile_garak_v2_engine_roundtrips_and_enforces_leakage_and_bounds() {
    let tmp = TempDir::new().unwrap();
    let in_path = tmp.path().join("garak_v2_in.json");
    let out_path = tmp.path().join("garak_v2_out.json");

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

    assert!(crate::Cli::try_parse_from([
        "portia-cli",
        "compile-garak",
        "--input-json",
        in_path.to_str().unwrap(),
        "--out-json",
        out_path.to_str().unwrap(),
        "--compiler-engine",
        "v2",
    ])
    .is_err());

    let mut stdout_buf = Vec::new();
    match cli.command {
        crate::Commands::CompileGarak {
            input_json,
            out_json,
            slot_offset,
            widened_slots,
            max_bg_leakage,
            readout_only,
        } => {
            run_compile_garak_subcommand(
                &input_json,
                out_json.as_deref(),
                &CompileGarakCliOverrides {
                    slot_offset,
                    widened_slots,
                    max_bg_leakage,
                },
                readout_only,
                &mut stdout_buf,
            )
            .unwrap();
        }
        other => panic!("unexpected command variant: {other:?}"),
    }

    let receipt: GarakCompileReceipt = serde_json::from_slice(&stdout_buf).unwrap();
    assert_eq!(receipt.target_layer, 22);
    assert_eq!(receipt.slot_lo, 3584 + 48);
    assert_eq!(receipt.slot_hi, 3584 + 56);
    assert_eq!(receipt.widened_slots, 128);
    assert!(
        receipt.guard_bg_max <= 0.25,
        "guard_bg_max={}",
        receipt.guard_bg_max
    );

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
    assert!(
        narrow_err.to_string().contains("rejection.json"),
        "unexpected error: {narrow_err}"
    );
    assert!(narrow_out.with_extension("rejection.json").exists());
}

#[test]
fn cli_compile_garak_recipe_and_sham_c1_envelopes_roundtrip_on_disk() {
    let tmp = TempDir::new().unwrap();
    let rec_in = tmp.path().join("recipe_in.json");
    let rec_out = tmp.path().join("recipe_out.json");
    let sham_companion = tmp.path().join("sham_companion.json");

    let base_input = sample_cli_garak_spec(40);
    let stance_splits = base_input.stage.stance().splits.clone();
    let spec = GarakRecipeCompileSpec {
        recipe: GarakOrganRecipe::ResidualRotation,
        input: base_input,
        capture_checkpoint: None,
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
        &CompileGarakCliOverrides {
            slot_offset: Some(16),
            widened_slots: Some(64),
            max_bg_leakage: Some(0.25),
        },
        false,
        &mut stdout_buf,
    )
    .unwrap();

    let receipt: GarakRecipeCompileReceipt = serde_json::from_slice(&stdout_buf).unwrap();
    assert_eq!(receipt.recipe, GarakOrganRecipe::ResidualRotation);
    assert!(receipt.guard_within_threshold && sham_companion.exists());
    assert_eq!(
        receipt
            .sham_audit
            .as_ref()
            .and_then(|a| a.guard_within_threshold),
        Some(true)
    );
    let real_man =
        WireCartridgeManifestJson::from_json_str(&std::fs::read_to_string(&rec_out).unwrap())
            .unwrap();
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
    run_compile_garak_subcommand(
        &sham_req_in,
        Some(&sham_req_out),
        &CompileGarakCliOverrides::default(),
        false,
        &mut sham_stdout,
    )
    .unwrap();
    let sham_audit: GarakShamC1Audit = serde_json::from_slice(&sham_stdout).unwrap();
    assert!(sham_audit.gate_and_up_bit_identical);
    assert_eq!(sham_audit.guard_within_threshold, Some(true));
    assert!(sham_audit.guard_bg_max <= 0.25);
    assert!(sham_req_out.exists());
}
