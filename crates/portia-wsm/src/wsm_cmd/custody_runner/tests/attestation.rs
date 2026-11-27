use super::*;

#[test]
fn row_b_plain_rejection_script_provenance_and_one_shot_arm_claim() {
    let tmp = tempfile::TempDir::new().unwrap();
    let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

    let bbh_code = wsm.join("bbh_generic/integrate/code");
    fs::create_dir_all(&bbh_code).unwrap();
    fs::write(bbh_code.join("eval_integ.py"), "import sys\nsys.exit(99)\n").unwrap();
    let bbh_compose_data = wsm.join("bbh_generic/integrate/data");
    fs::create_dir_all(&bbh_compose_data).unwrap();
    let mut compose_task_jsonl = String::new();
    for idx in 0..45usize {
        compose_task_jsonl.push_str(&format!(
            r#"{{"id":"compose_{idx:02}","family":"compose","question":"q_{idx}","answer":"(B)"}}"#
        ));
        compose_task_jsonl.push('\n');
    }
    fs::write(bbh_compose_data.join("compose.jsonl"), compose_task_jsonl).unwrap();

    fs::create_dir_all(custody.join("row_b_inputs")).unwrap();
    let row_b_gen = custody.join("row_b_inputs/compose_row_b.jsonl");
    let mut gen_lines = String::new();
    for idx in 0..45usize {
        gen_lines.push_str(&format!(
                r#"{{"task":"compose","idx":{idx},"out":"The answer is (B).","ntok":6,"finish":"stop"}}"#
            ));
        gen_lines.push('\n');
    }
    fs::write(&row_b_gen, gen_lines).unwrap();

    // B19: RowB with no cartridge, `--cartridge none`, or empty manifest fails closed before plain script launch.
    for bad_cart in [None, Some(PathBuf::from("none"))] {
        assert!(execute_custody_eval(&CustodyEvalConfig {
            wsm_repo_dir: wsm.clone(),
            checkpoint_dir: ckpt.clone(),
            custody_root: custody.clone(),
            campaign_id: "camp_b19".to_string(),
            arm_slug: "b19_plain_attempt".to_string(),
            suite: WsmSuiteKind::BbhCompose,
            row_kind: WsmEvalRowKind::RowBLarkSpanCartridge,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: None,
            row_a2_mux_generations_path: Some(row_b_gen.clone()),
            model_family: None,
            cartridge_path: bad_cart,
            register_mux_json_path: None,
            tensor_vm_bundle_dir: None,
            out_aggregate_json: None,
        })
        .is_err());
    }

    let empty_cart_path = tmp.path().join("empty_cart.json");
    let empty_cart = portia_compiler::wire::WireCartridgeManifestJson::default();
    fs::write(&empty_cart_path, serde_json::to_vec(&empty_cart).unwrap()).unwrap();
    assert!(execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm.clone(),
        checkpoint_dir: ckpt.clone(),
        custody_root: custody.clone(),
        campaign_id: "camp_b19".to_string(),
        arm_slug: "b19_empty_cart".to_string(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowBLarkSpanCartridge,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: None,
        row_a2_mux_generations_path: Some(row_b_gen.clone()),
        model_family: None,
        cartridge_path: Some(empty_cart_path),
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .is_err());

    // Direct `run_sealed_wsm_custody_arm_with_mux` without `row_b_bundle_audit.json` fails closed.
    let unattested_rb = preflight_untouched_wsm_runner(
        &wsm,
        &ckpt,
        &custody,
        "camp_b19",
        "b19_direct_bypass",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowBLarkSpanCartridge,
    )
    .unwrap();
    assert!(run_sealed_wsm_custody_arm_with_mux(&wsm, &unattested_rb, Some(&row_b_gen)).is_err());

    // Valid RowB manifest + attested generations succeeds and writes `row_b_bundle_audit.json`.
    let valid_cart_path = tmp.path().join("row_b_lark_cart.json");
    let valid_cart = portia_compiler::wire::WireCartridgeManifestJson {
        mode_grammars: BTreeMap::from([(
            portia_core::Mode::Result,
            portia_core::GrammarCartridgeSpec::LarkGrammar("start: \"(B)\"".to_string()),
        )]),
        ..Default::default()
    };
    fs::write(&valid_cart_path, serde_json::to_vec(&valid_cart).unwrap()).unwrap();

    let rb_report = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm.clone(),
        checkpoint_dir: ckpt.clone(),
        custody_root: custody.clone(),
        campaign_id: "camp_b19".to_string(),
        arm_slug: "b19_attested_arm".to_string(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowBLarkSpanCartridge,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: None,
        row_a2_mux_generations_path: Some(row_b_gen.clone()),
        model_family: None,
        cartridge_path: Some(valid_cart_path.clone()),
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("attested RowB arm must succeed");
    assert_eq!(rb_report.row_kind, WsmEvalRowKind::RowBLarkSpanCartridge);
    assert!((rb_report.primary_score_pct - 100.0).abs() < 1e-9);
    assert!(custody
        .join("runs/camp_b19/bbh_compose/b19_attested_arm.claim")
        .is_file());

    // C3 witness: finished logical arm cannot be allocated or evaluated a second time!
    let dup_err = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm.clone(),
        checkpoint_dir: ckpt.clone(),
        custody_root: custody.clone(),
        campaign_id: "camp_b19".to_string(),
        arm_slug: "b19_attested_arm".to_string(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowBLarkSpanCartridge,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: None,
        row_a2_mux_generations_path: Some(row_b_gen.clone()),
        model_family: None,
        cartridge_path: Some(valid_cart_path),
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .unwrap_err();
    assert!(dup_err.to_string().contains("non-resuming"), "{dup_err}");

    // A12 witness: mutating runner `.py` script after preflight fails closed before launch.
    let a2_preflight = preflight_untouched_wsm_runner(
        &wsm,
        &ckpt,
        &custody,
        "camp_a12",
        "a12_script_tamper",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA2BranchlessRuntimeMux,
    )
    .unwrap();
    fs::write(
        bbh_code.join("eval_integ.py"),
        "# tampered after preflight\nimport sys\nsys.exit(99)\n",
    )
    .unwrap();
    let tamper_err =
        run_sealed_wsm_custody_arm_with_mux(&wsm, &a2_preflight, Some(&row_b_gen)).unwrap_err();
    assert!(
        tamper_err.to_string().contains("runner scripts changed"),
        "{tamper_err}"
    );
}

#[test]
fn b12_row_a2_sealed_generation_attestation_and_external_import_flag() {
    let tmp = tempfile::TempDir::new().unwrap();
    let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

    let bbh_code = wsm.join("bbh_generic/integrate/code");
    fs::create_dir_all(&bbh_code).unwrap();
    fs::write(bbh_code.join("eval_integ.py"), "import sys\nsys.exit(99)\n").unwrap();
    let bbh_compose_data = wsm.join("bbh_generic/integrate/data");
    fs::create_dir_all(&bbh_compose_data).unwrap();
    let mut compose_task_jsonl = String::new();
    for idx in 0..45usize {
        compose_task_jsonl.push_str(&format!(
            r#"{{"id":"compose_{idx:02}","family":"compose","question":"q_{idx}","answer":"(B)"}}"#
        ));
        compose_task_jsonl.push('\n');
    }
    fs::write(bbh_compose_data.join("compose.jsonl"), compose_task_jsonl).unwrap();

    // 1. Live RowA2 arm (`row_a2_bundle_audit.json` present) missing `row_a2_generation_attestation.json`
    // MUST fail closed before scoring.
    let pf_missing = preflight_untouched_wsm_runner(
        &wsm,
        &ckpt,
        &custody,
        "camp_b12",
        "b12_missing_att",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA2BranchlessRuntimeMux,
    )
    .unwrap();
    let raw_ckpt_sha = pf_missing.checkpoint_or_bundle_sha256.clone();
    let mux_spec_sha = sha256_hex_str("mock_register_mux_spec_v1");
    let vm_bundle_sha = compute_tensor_vm_bundle_sha256(
        &sha256_hex_str("vm_manifest"),
        &sha256_hex_str("vm_tables"),
    );

    let rows_out: Vec<serde_json::Value> = (0..45usize)
        .map(|idx| {
            serde_json::json!({
                "task": "compose",
                "idx": idx,
                "out": "The answer is (B).",
                "ntok": 5,
                "finish": "stop",
            })
        })
        .collect();
    let gen_bytes = serde_json::to_vec(&serde_json::json!({ "rows": rows_out })).unwrap();
    let missing_gen_path = pf_missing.isolated_arm_dir.join("row_a2_compose_mux.json");
    write_sealed_file_mode_0600(&missing_gen_path, &gen_bytes).unwrap();
    write_sealed_file_mode_0600(
        &pf_missing.isolated_arm_dir.join("row_a2_bundle_audit.json"),
        &serde_json::to_vec_pretty(&serde_json::json!({
            "checkpoint_or_bundle_sha256": raw_ckpt_sha,
            "raw_checkpoint_sha256": raw_ckpt_sha,
            "cartridge_sha256": serde_json::Value::Null,
            "register_mux_sha256": mux_spec_sha,
            "tensor_vm_bundle_sha256": vm_bundle_sha,
        }))
        .unwrap(),
    )
    .unwrap();
    let miss_err = run_sealed_wsm_custody_arm_with_mux(&wsm, &pf_missing, Some(&missing_gen_path))
        .unwrap_err();
    assert!(
        miss_err
            .to_string()
            .contains(ROW_A2_GENERATION_ATTESTATION_FILENAME),
        "{miss_err}"
    );

    // 2. Sealed `0600` `row_a2_generation_attestation.json` passes `verify_sealed_row_a2_generation_attestation`
    // AND `run_sealed_wsm_custody_arm_with_mux` when live bundle audit is present.
    let pf_valid = preflight_untouched_wsm_runner(
        &wsm,
        &ckpt,
        &custody,
        "camp_b12",
        "b12_valid_att",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA2BranchlessRuntimeMux,
    )
    .unwrap();
    let valid_gen_path = pf_valid.isolated_arm_dir.join("row_a2_compose_mux.json");
    write_sealed_file_mode_0600(&valid_gen_path, &gen_bytes).unwrap();
    write_sealed_file_mode_0600(
        &pf_valid.isolated_arm_dir.join("row_a2_bundle_audit.json"),
        &serde_json::to_vec_pretty(&serde_json::json!({
            "checkpoint_or_bundle_sha256": raw_ckpt_sha,
            "raw_checkpoint_sha256": raw_ckpt_sha,
            "cartridge_sha256": serde_json::Value::Null,
            "register_mux_sha256": mux_spec_sha,
            "tensor_vm_bundle_sha256": vm_bundle_sha,
        }))
        .unwrap(),
    )
    .unwrap();
    let written_att = row_a2_mux::write_sealed_row_a2_generation_attestation(
        &pf_valid.isolated_arm_dir,
        WsmSuiteKind::BbhCompose,
        &RowA2AttestationInputs {
            checkpoint_sha256: &raw_ckpt_sha,
            cartridge_sha256: None,
            mux_spec_sha256: Some(&mux_spec_sha),
            tensor_vm_bundle_sha256: Some(&vm_bundle_sha),
        },
        &gen_bytes,
        45,
    )
    .unwrap();
    assert!(!written_att.grammar_used);
    assert!(!written_att.host_text_branching);
    assert!(written_att.single_pass_greedy);
    assert_eq!(written_att.item_count, 45);

    let verified_att = verify_sealed_row_a2_generation_attestation(
        &pf_valid.isolated_arm_dir,
        WsmSuiteKind::BbhCompose,
        &valid_gen_path,
        &raw_ckpt_sha,
        None,
        Some(&mux_spec_sha),
        Some(&vm_bundle_sha),
    )
    .unwrap();
    assert_eq!(verified_att, written_att);

    let verdicts =
        run_sealed_wsm_custody_arm_with_mux(&wsm, &pf_valid, Some(&valid_gen_path)).unwrap();
    assert_eq!(verdicts.len(), 45);
    let attested_agg = reduce_paired_custody_aggregates(
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        "b12_valid_att",
        &verdicts,
        &BTreeMap::new(),
        0.25,
    )
    .unwrap();
    assert!(!attested_agg.unattested_external_import);

    // 3. Falsify illegal flags (`grammar_used`, `host_text_branching`, `!single_pass_greedy`),
    // hash mismatches, item_count mismatch, and permissive file modes (`0644`).
    let att_file = pf_valid
        .isolated_arm_dir
        .join(ROW_A2_GENERATION_ATTESTATION_FILENAME);
    let overwrite_att = |mutated: &RowA2GenerationAttestation| {
        fs::write(&att_file, serde_json::to_vec_pretty(mutated).unwrap()).unwrap();
    };

    let mut bad = written_att.clone();
    bad.grammar_used = true;
    overwrite_att(&bad);
    assert!(verify_sealed_row_a2_generation_attestation(
        &pf_valid.isolated_arm_dir,
        WsmSuiteKind::BbhCompose,
        &valid_gen_path,
        &raw_ckpt_sha,
        None,
        Some(&mux_spec_sha),
        Some(&vm_bundle_sha),
    )
    .is_err());

    let mut bad = written_att.clone();
    bad.host_text_branching = true;
    overwrite_att(&bad);
    assert!(verify_sealed_row_a2_generation_attestation(
        &pf_valid.isolated_arm_dir,
        WsmSuiteKind::BbhCompose,
        &valid_gen_path,
        &raw_ckpt_sha,
        None,
        Some(&mux_spec_sha),
        Some(&vm_bundle_sha),
    )
    .is_err());

    let mut bad = written_att.clone();
    bad.single_pass_greedy = false;
    overwrite_att(&bad);
    assert!(verify_sealed_row_a2_generation_attestation(
        &pf_valid.isolated_arm_dir,
        WsmSuiteKind::BbhCompose,
        &valid_gen_path,
        &raw_ckpt_sha,
        None,
        Some(&mux_spec_sha),
        Some(&vm_bundle_sha),
    )
    .is_err());

    let mut bad = written_att.clone();
    bad.item_count = 44;
    overwrite_att(&bad);
    assert!(verify_sealed_row_a2_generation_attestation(
        &pf_valid.isolated_arm_dir,
        WsmSuiteKind::BbhCompose,
        &valid_gen_path,
        &raw_ckpt_sha,
        None,
        Some(&mux_spec_sha),
        Some(&vm_bundle_sha),
    )
    .is_err());

    let mut bad = written_att.clone();
    bad.generations_sha256 = sha256_hex_str("tampered_payload");
    overwrite_att(&bad);
    assert!(verify_sealed_row_a2_generation_attestation(
        &pf_valid.isolated_arm_dir,
        WsmSuiteKind::BbhCompose,
        &valid_gen_path,
        &raw_ckpt_sha,
        None,
        Some(&mux_spec_sha),
        Some(&vm_bundle_sha),
    )
    .is_err());

    overwrite_att(&written_att);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&att_file, fs::Permissions::from_mode(0o644)).unwrap();
        let perm_err = verify_sealed_row_a2_generation_attestation(
            &pf_valid.isolated_arm_dir,
            WsmSuiteKind::BbhCompose,
            &valid_gen_path,
            &raw_ckpt_sha,
            None,
            Some(&mux_spec_sha),
            Some(&vm_bundle_sha),
        )
        .unwrap_err();
        assert!(perm_err.to_string().contains("0600"), "{perm_err}");
    }
}
