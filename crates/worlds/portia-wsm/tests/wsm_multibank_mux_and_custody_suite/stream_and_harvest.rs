use super::*;

#[test]
fn test_1_wsm_stream_failure_token_handoff_model_family_chat_template_and_resume_guard() {
    let fx = shared_fixtures();
    let work = tempfile::tempdir().expect("create stream tempdir");

    let (cart_bytes, mux_spec) = build_row_a2_compose_mux_cartridge_and_spec("custom/qwen3");
    let cart_path = work.path().join("stream_mux_cart.json");
    fs::write(&cart_path, &cart_bytes).expect("write stream_mux_cart.json");
    let mux_bytes = serde_json::to_vec_pretty(&mux_spec).expect("serialize mux_spec");
    let mux_sha = sha256_hex_bytes(&mux_bytes);
    let mux_path = work.path().join("register_mux.json");
    fs::write(&mux_path, &mux_bytes).expect("write register_mux.json");

    // 1a. Plain copied Chat checkpoint (`chat_template` present, neither path nor `--model-family`
    //     specifies `"base"`): `failures.jsonl` MUST populate non-empty token arrays, stop ID,
    //     `active_bank`, and `register_mux_sha256`, with `prompt_token_ids[0] == 151644` (`<|im_start|>`).
    let chat_run_dir = work.path().join("stream_plain_chat");
    let chat_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([

            "stream",
            "--run-dir",
            chat_run_dir.to_str().expect("utf-8"),
            "--seed",
            "77",
            "--model",
            fx.plain_copied_chat_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--watch-cartridge",
            cart_path.to_str().expect("utf-8"),
            "--register-mux-json",
            mux_path.to_str().expect("utf-8"),
            "--max-items",
            "2",
        ])
        .output()
        .expect("run wsm stream on plain copied chat ckpt");
    assert!(
        chat_out.status.success(),
        "wsm stream on plain copied chat ckpt failed ({}):\nstdout:\n{}\nstderr:\n{}",
        chat_out.status,
        String::from_utf8_lossy(&chat_out.stdout),
        String::from_utf8_lossy(&chat_out.stderr),
    );

    let chat_ep0 = first_epoch_dir(&chat_run_dir);
    let chat_failures = read_jsonl_objects(&chat_ep0.join("failures.jsonl"));
    assert!(
        !chat_failures.is_empty(),
        "expected failed twin records in {}",
        chat_ep0.display()
    );
    for row in &chat_failures {
        for key in [
            "prompt_token_ids",
            "emitted_token_ids",
            "left_prompt_token_ids",
            "left_emitted_token_ids",
            "right_prompt_token_ids",
            "right_emitted_token_ids",
        ] {
            let arr = row
                .get(key)
                .and_then(serde_json::Value::as_array)
                .unwrap_or_else(|| panic!("missing token array `{key}` in failure row {row}"));
            assert!(
                !arr.is_empty(),
                "`{key}` in failures.jsonl must NEVER be empty, got {row}"
            );
        }
        assert_eq!(
            row["prompt_token_ids"][0].as_u64(),
            Some(u64::from(QWEN3_IM_START)),
            "chat_template presence in tokenizer_config.json must frame prompt as Chat (<|im_start|> = 151644): {row}"
        );
        assert!(
            row.get("raw_stop_token_id")
                .and_then(serde_json::Value::as_u64)
                .is_some(),
            "expected non-null `raw_stop_token_id` in failure row: {row}"
        );
        assert!(
            row.get("active_bank").is_some() && !row["active_bank"].is_null(),
            "expected `active_bank` in failure row: {row}"
        );
        assert_eq!(
            row.get("register_mux_sha256")
                .and_then(serde_json::Value::as_str),
            Some(mux_sha.as_str()),
            "expected `register_mux_sha256` matching --register-mux-json digest: {row}"
        );
    }

    // 1b. Plain copied Base checkpoint (`chat_template` absent in `tokenizer_config.json`, neither
    //     path nor `--model-family Qwen/Qwen3-0.6B` contains `"base"`): MUST detect Base framing
    //     (`prompt_token_ids[0] != 151644`).
    let raw_run_dir = work.path().join("stream_plain_notemplate");
    let raw_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([

            "stream",
            "--run-dir",
            raw_run_dir.to_str().expect("utf-8"),
            "--seed",
            "77",
            "--model",
            fx.plain_copied_raw_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--max-items",
            "1",
        ])
        .output()
        .expect("run wsm stream on plain copied no-chat_template ckpt");
    assert!(
        raw_out.status.success(),
        "wsm stream on plain no-template ckpt failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&raw_out.stdout),
        String::from_utf8_lossy(&raw_out.stderr),
    );
    let raw_ep0 = first_epoch_dir(&raw_run_dir);
    let raw_failures = read_jsonl_objects(&raw_ep0.join("failures.jsonl"));
    assert!(!raw_failures.is_empty());
    let first_tid = raw_failures[0]["prompt_token_ids"][0]
        .as_u64()
        .expect("non-empty prompt_token_ids on raw ckpt");
    assert_ne!(
        first_tid,
        u64::from(QWEN3_IM_START),
        "omitting chat_template in tokenizer_config.json must select raw Base prompt framing (got 151644)"
    );

    // 1c. `<run_dir>` resume guard: mismatched `seed`, `partition`, or `renderer_id` vs prior
    //     `epoch_manifest.json` MUST fail closed, while matching `(seed, partition, renderer_id)` resumes.
    for bad_args in [
        vec!["--seed", "9999", "--partition", "dev"],
        vec!["--seed", "77", "--partition", "fresh"],
        vec![
            "--seed",
            "77",
            "--partition",
            "dev",
            "--independent-renderer",
        ],
    ] {
        let mut cmd = Command::new(portia_lab_bin());
        cmd.env("PORTIA_DEVICE", "cpu").args([

            "stream",
            "--run-dir",
            raw_run_dir.to_str().expect("utf-8"),
            "--model",
            fx.plain_copied_raw_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--max-items",
            "1",
        ]);
        cmd.args(&bad_args);
        let bad_out = cmd.output().expect("run mismatched resume guard check");
        assert!(
            !bad_out.status.success(),
            "resuming {} with mismatched {:?} MUST fail closed, but exited 0",
            raw_run_dir.display(),
            bad_args
        );
    }

    let ok_resume = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([

            "stream",
            "--run-dir",
            raw_run_dir.to_str().expect("utf-8"),
            "--seed",
            "77",
            "--partition",
            "dev",
            "--model",
            fx.plain_copied_raw_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--max-items",
            "1",
        ])
        .output()
        .expect("run matching resume");
    assert!(
        ok_resume.status.success(),
        "matching (seed, partition, renderer_id) resume must succeed:\nstderr:\n{}",
        String::from_utf8_lossy(&ok_resume.stderr)
    );
    assert_eq!(
        read_jsonl_objects(&raw_run_dir.join("stream_index.jsonl")).len(),
        2,
        "matching resume must append epoch 1 to stream_index.jsonl"
    );
}

#[test]
fn test_2_wsm_bf16_gate_multibank_all_edited_layers_im_start_and_fp16_qualification() {
    let fx = shared_fixtures();
    let work = tempfile::tempdir().expect("create bf16-gate tempdir");

    // Background token batches MUST include `QWEN3_IM_START` (`151644`).
    let profile = portia_arch::model_identity::ResolvedStopProfile::from_checkpoint(
        Some(&fx.plain_copied_chat_ckpt), None, None,
        portia_arch::model_identity::RoleBoundaryRequirement::StopTokensOnly,
    ).unwrap();
    let bg_batches = default_live_bf16_background_prefixes(16, &profile).unwrap();
    assert!(
        bg_batches
            .iter()
            .flatten()
            .any(|&tid| tid == QWEN3_IM_START),
        "default_live_bf16_background_prefixes must include QWEN3_IM_START (151644)"
    );

    let silent_multibank_path = work.path().join("silent_2bank_native.json");
    fs::write(
        &silent_multibank_path,
        build_multibank_and_native_replace_cartridge_bytes("custom/qwen3", false),
    )
    .expect("write silent_2bank_native.json");

    let bank2_leaky_path = work.path().join("bank2_layer1_leaky.json");
    fs::write(
        &bank2_leaky_path,
        build_multibank_and_native_replace_cartridge_bytes("custom/qwen3", true),
    )
    .expect("write bank2_layer1_leaky.json");

    // 2a. Silent 2-bank + `permanent_static` + `native_slot_replacements` under `bfloat16`
    //     (omitting `--inspect-layer` to verify automatic union of layers `{0, 1}`):
    let bf16_ok_json = work.path().join("bf16_qualified_ok.json");
    let bf16_ok = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "bfloat16")
        .args([

            "bf16-gate",
            "--model",
            fx.plain_copied_raw_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--cartridge",
            silent_multibank_path.to_str().expect("utf-8"),
            "--num-prefixes",
            "16",
            "--allow-fp16-dev",
            "--out-json",
            bf16_ok_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run bf16-gate diagnostic_unverified_bf16");
    assert!(
        bf16_ok.status.success(),
        "silent 2-bank bf16-gate failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&bf16_ok.stdout),
        String::from_utf8_lossy(&bf16_ok.stderr),
    );
    let bf16_rep: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&bf16_ok_json).expect("read bf16_ok_json"))
            .expect("parse bf16_ok_json");
    assert_eq!(bf16_rep["gate_holds"].as_bool(), Some(true));
    assert_eq!(bf16_rep["compute_dtype"].as_str(), Some("bfloat16"));
    assert_eq!(
        bf16_rep["qualification_tier"].as_str(),
        Some("diagnostic_unverified_bf16")
    );
    let source_sha = sha256_hex_bytes(&fs::read(&silent_multibank_path).unwrap());
    assert_eq!(bf16_rep["cartridge_sha256"], source_sha);
    let mounted = &bf16_rep["native_overlay_mount"];
    assert_ne!(
        bf16_rep["worker_pid"].as_u64().unwrap(),
        mounted["worker_pid"].as_u64().unwrap()
    );
    let substrate = mounted["installed_sha256"].as_str().unwrap();
    assert!(portia_core::provenance::is_valid_sha256_hex(substrate));
    let overlay_sha = mounted["overlay_sha256"].as_str().unwrap();
    assert_ne!(overlay_sha, source_sha);
    assert_eq!(bf16_rep["exported_vs_mounted_max_abs_logit_diff"], 0.0);
    let layers: Vec<u64> = bf16_rep["inspect_layers"]
        .as_array()
        .expect("inspect_layers array")
        .iter()
        .filter_map(serde_json::Value::as_u64)
        .collect();
    assert_eq!(
        layers,
        vec![0, 1],
        "bf16-gate must union edited layers across permanent_static, banks, and native_slot_replacements"
    );
    let rep_str = serde_json::to_string(&bf16_rep).expect("stringify bf16_rep");
    assert!(
        rep_str.contains("Result") && rep_str.contains("Ask"),
        "multi-bank bf16-gate report must sweep and record both named banks (Result & Ask): {rep_str}"
    );

    // 2b. Bank 1 (`ModePayload:Result`, Layer 0) & `Base` are silent, ONLY Bank 2 (`ModePayload:Ask`,
    //     Layer 1) leaks -> MUST fail closed (`!status.success()`, `gate_holds == false`)!
    let bank2_bad_json = work.path().join("bf16_bank2_leaky.json");
    let bank2_bad = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "bfloat16")
        .args([

            "bf16-gate",
            "--model",
            fx.plain_copied_raw_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--cartridge",
            bank2_leaky_path.to_str().expect("utf-8"),
            "--num-prefixes",
            "16",
            "--out-json",
            bank2_bad_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run bf16-gate on Bank-2 leaky cartridge");
    assert!(
        !bank2_bad.status.success(),
        "bf16-gate MUST fail closed when Bank 2 leaks on Layer 1, but exited 0:\n{}",
        String::from_utf8_lossy(&bank2_bad.stdout)
    );
    let bank2_bad_rep: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&bank2_bad_json).expect("read bank2_bad_json"))
            .expect("parse bank2_bad_json");
    assert_eq!(bank2_bad_rep["gate_holds"].as_bool(), Some(false));
    let leaking_bank = serde_json::to_value(portia_core::CartridgeBank::ModePayload(
        portia_core::Mode::Ask,
    ))
    .unwrap();
    for bank in bank2_bad_rep["per_bank"].as_array().unwrap() {
        assert_eq!(bank["bank_holds"], bank["bank"] != leaking_bank);
    }
    assert_eq!(bank2_bad_rep["active_bank"], leaking_bank);

    // 2c. Worker running in `float16` (`PORTIA_DTYPE=float16`) WITHOUT `--allow-fp16-dev` MUST
    //     fail closed (`gate_holds == false`, non-zero exit) even on the silent diode cartridge!
    let fp16_reject_json = work.path().join("fp16_rejected.json");
    let fp16_reject = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "float16")
        .args([

            "bf16-gate",
            "--model",
            fx.plain_copied_raw_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--cartridge",
            silent_multibank_path.to_str().expect("utf-8"),
            "--num-prefixes",
            "16",
            "--out-json",
            fp16_reject_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run bf16-gate under float16 without --allow-fp16-dev");
    assert!(
        !fp16_reject.status.success(),
        "float16 worker without --allow-fp16-dev MUST fail closed, but exited 0:\n{}",
        String::from_utf8_lossy(&fp16_reject.stdout)
    );
    if fp16_reject_json.is_file() {
        let rej_val: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&fp16_reject_json).expect("read fp16_reject"))
                .expect("parse fp16_reject");
        assert_eq!(rej_val["gate_holds"].as_bool(), Some(false));
        assert_eq!(rej_val["compute_dtype"].as_str(), Some("float16"));
    }

    // 2d. Passing `--allow-fp16-dev` under `PORTIA_DTYPE=float16` succeeds on the silent cartridge
    //     and stamps `qualification_tier == "diagnostic_fp16"`.
    let fp16_dev_json = work.path().join("fp16_diagnostic.json");
    let fp16_dev = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "float16")
        .args([

            "bf16-gate",
            "--model",
            fx.plain_copied_raw_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--cartridge",
            silent_multibank_path.to_str().expect("utf-8"),
            "--num-prefixes",
            "16",
            "--allow-fp16-dev",
            "--out-json",
            fp16_dev_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run bf16-gate under float16 with --allow-fp16-dev");
    assert!(
        fp16_dev.status.success(),
        "bf16-gate --allow-fp16-dev failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&fp16_dev.stdout),
        String::from_utf8_lossy(&fp16_dev.stderr),
    );
    let fp16_dev_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&fp16_dev_json).expect("read fp16_dev_json"))
            .expect("parse fp16_dev_json");
    assert_eq!(fp16_dev_val["gate_holds"].as_bool(), Some(true));
    assert_eq!(fp16_dev_val["compute_dtype"].as_str(), Some("float16"));
    assert_eq!(
        fp16_dev_val["qualification_tier"].as_str(),
        Some("diagnostic_fp16")
    );
}

#[test]
fn test_3_wsm_cue_falsifier_censored_exclusion_and_equal_route_twin_skip() {
    let fx = shared_fixtures();
    let work = tempfile::tempdir().expect("create cue-falsifier tempdir");

    let sum_2x2 = |tbl: &serde_json::Value| -> u64 {
        [
            "both_correct",
            "cue_only_correct",
            "baseline_only_correct",
            "both_fail",
        ]
        .into_iter()
        .map(|k| tbl[k].as_u64().unwrap_or(0))
        .sum()
    };

    // Count how many of the 6 `DiscourseTwinRecipe` roots carry asymmetric routes (`supports_label_permutation()`).
    let expected_asymmetric_roots = (0..6_usize)
        .filter(|&idx| {
            let root_id = LatentRootId::new(
                CategoryPartition::InternalDev,
                CategoryDomainKind::Discourse,
                2026_1126_u64.wrapping_add(idx as u64),
                idx as u64,
            );
            let recipe = DiscourseTwinRecipe::ALL[idx % DiscourseTwinRecipe::ALL.len()];
            generate_discourse_twin_pair(root_id, recipe).supports_label_permutation()
        })
        .count() as u64;
    assert!(
        expected_asymmetric_roots < 6,
        "DiscourseTwinRecipe::ALL must include at least 1 equal-route (!supports_label_permutation) recipe"
    );

    // 3a. Unbounded loop checkpoint hits `LengthCapCensored` on every arm: `LengthCapCensored`
    //     items MUST be excluded from binary `2x2` survivor tables (sum == 0) while explicit
    //     `censored_count`, `stock_free_censored`, `valid_onset_censored`, `neutral_cue_censored` > 0!
    let censored_json = work.path().join("cue_censored.json");
    let censored_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([

            "cue-falsifier",
            "--model",
            fx.plain_copied_loop_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--roots",
            "6",
            "--out-json",
            censored_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run wsm cue-falsifier on loop ckpt");
    assert!(
        censored_out.status.success(),
        "cue-falsifier on loop ckpt failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&censored_out.stdout),
        String::from_utf8_lossy(&censored_out.stderr),
    );
    let cens_rep: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&censored_json).expect("read cue_censored.json"))
            .expect("parse cue_censored.json");
    assert_eq!(
        cens_rep["budget_exhausted_inconclusive"].as_bool(),
        Some(true)
    );
    assert_eq!(
        sum_2x2(&cens_rep["target_onset_vs_stock"]),
        0,
        "LengthCapCensored items must be excluded from target_onset_vs_stock 2x2 table: {cens_rep}"
    );
    assert_eq!(
        sum_2x2(&cens_rep["target_onset_vs_neutral"]),
        0,
        "LengthCapCensored items must be excluded from target_onset_vs_neutral 2x2 table: {cens_rep}"
    );
    assert_eq!(
        sum_2x2(&cens_rep["lookalike_onset_vs_stock"]),
        0,
        "LengthCapCensored items must be excluded from lookalike_onset_vs_stock 2x2 table: {cens_rep}"
    );
    for key in [
        "censored_count",
        "stock_free_censored",
        "valid_onset_censored",
        "neutral_cue_censored",
    ] {
        let c = cens_rep
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .unwrap_or_else(|| panic!("missing `{key}` in CueFalsifierReport: {cens_rep}"));
        assert!(
            c > 0,
            "expected `{key} > 0` on all-censored run, got 0 in {cens_rep}"
        );
    }

    // 3b. Clean-stopping checkpoint (`0` censored items): `!pair.supports_label_permutation()`
    //     equal-route twins MUST be skipped from target-vs-lookalike asymmetry tables.
    let clean_json = work.path().join("cue_clean.json");
    let clean_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([

            "cue-falsifier",
            "--model",
            fx.plain_copied_chat_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--roots",
            "6",
            "--out-json",
            clean_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run wsm cue-falsifier on clean-stop ckpt");
    assert!(
        clean_out.status.success(),
        "cue-falsifier on clean ckpt failed:\nstderr:\n{}",
        String::from_utf8_lossy(&clean_out.stderr)
    );
    let clean_rep: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&clean_json).expect("read cue_clean.json"))
            .expect("parse cue_clean.json");
    assert_eq!(clean_rep["stock_free_censored"].as_u64(), Some(0));
    assert_eq!(clean_rep["valid_onset_censored"].as_u64(), Some(0));
    assert_eq!(clean_rep["neutral_cue_censored"].as_u64(), Some(0));
    assert_eq!(
        sum_2x2(&clean_rep["target_onset_vs_stock"]),
        expected_asymmetric_roots,
        "equal-route (!supports_label_permutation) twins must be skipped from target_onset_vs_stock: {clean_rep}"
    );
    assert_eq!(
        sum_2x2(&clean_rep["lookalike_onset_vs_stock"]),
        expected_asymmetric_roots,
        "equal-route (!supports_label_permutation) twins must be skipped from lookalike_onset_vs_stock: {clean_rep}"
    );
}

#[test]
fn test_4_wsm_harvest_same_world_divergent_lanes_to_compile_roundtrip() {
    let fx = shared_fixtures();
    let work = tempfile::tempdir().expect("create harvest tempdir");
    let spec_json = work.path().join("harvested_category_v2_spec.json");
    let sidecar_st = work.path().join("harvested_activations.safetensors");

    let harvest_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "bfloat16")
        .args([

            "harvest",
            "--model",
            fx.plain_copied_chat_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--roots",
            "6",
            "--guard-roots", "2",
            "--lanes",
            "4",
            "--inspect-layer",
            "0",
            "--out-spec-json",
            spec_json.to_str().expect("utf-8"),
            "--out-sidecar-safetensors",
            sidecar_st.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run portia-lab wsm harvest");
    assert!(
        harvest_out.status.success(),
        "portia-lab wsm harvest failed ({}):\nstdout:\n{}\nstderr:\n{}",
        harvest_out.status,
        String::from_utf8_lossy(&harvest_out.stdout),
        String::from_utf8_lossy(&harvest_out.stderr),
    );
    assert!(
        spec_json.is_file(),
        "missing --out-spec-json at {}",
        spec_json.display()
    );
    assert!(
        sidecar_st.is_file(),
        "missing --out-sidecar-safetensors at {}",
        sidecar_st.display()
    );
    assert!(
        is_category_v2_compile_input(&spec_json).expect("inspect category_v2 compile input"),
        "harvested JSON must satisfy is_category_v2_compile_input"
    );

    let spec_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&spec_json).expect("read spec_json"))
            .expect("parse spec_json");
    let spec_str = serde_json::to_string(&spec_val).expect("stringify spec_val");
    assert!(
        spec_str.contains("pre_mlp_normalized"),
        "harvested spec must bind hook_point = PreMlpNormalized (`pre_mlp_normalized`): {spec_str}"
    );

    // Verify `SidecarBindingReceipt` digests match the emitted `.safetensors` sidecar on disk:
    assert!(spec_val.get("sidecar_bindings").is_none());
    let bindings = spec_val.pointer("/lowered_circuit_plan_v2/sidecar_bindings")
        .and_then(serde_json::Value::as_array)
        .expect("harvested spec must carry non-empty sidecar_bindings");
    assert!(!bindings.is_empty(), "sidecar_bindings must not be empty");
    let raw_sha = bindings[0]["raw_safetensors_sha256"]
        .as_str()
        .expect("raw_safetensors_sha256");
    let logical_sha = bindings[0]["logical_capture_sha256"]
        .as_str()
        .expect("logical_capture_sha256");
    bind_and_verify_activation_sidecar(&sidecar_st, Some(raw_sha), Some(logical_sha))
        .expect("SidecarBindingReceipt must verify harvested .safetensors sidecar");

    let (_, tensors) = bind_and_verify_activation_sidecar(&sidecar_st, Some(raw_sha), Some(logical_sha)).unwrap();
    let stage = "stochastic_rescue";
    use portia_compiler::{cartridge_compile::{category_v2::CategoryV2CompileInputSpec, gpu_fit::EvidenceFold},
        lowering::{DeflationBasis, SiblingForward}};
    let parsed: CategoryV2CompileInputSpec = serde_json::from_value(spec_val.clone()).unwrap();
    let physical = &parsed.options.fit_evidence.physical_histories;
    assert!(physical.rows[stage].iter().all(Option::is_some));
    for fold in [EvidenceFold::Fit, EvidenceFold::Guard] {
        assert!(physical.tapes.iter().any(|h| h.fold == fold
            && matches!(&h.intervention, Some(SiblingForward::Deflated(d)) if d.preceding_siblings > 0)));
    }
    let bases = DeflationBasis::resolve(&spec_json, &physical.tapes).unwrap();
    assert!(!bases.is_empty());
    assert_eq!(tensors["deflation_history_sha256"][0], physical.deflation_binding().unwrap().unwrap());
    let h = physical.tapes.iter().find(|h| matches!(h.intervention, Some(SiblingForward::Deflated(_)))).unwrap();
    let mut other = h.clone();
    other.intervention = Some(SiblingForward::Reference { reference_prompt_tokens: 1 });
    assert!(!h.same_requested_cursor(&other));
    let mut mixed = serde_json::to_value(h).unwrap();
    mixed["intervention"]["reference_prompt_tokens"] = serde_json::json!(1);
    assert!(serde_json::from_value::<portia_compiler::lowering::CaptureHistory>(mixed).is_err());
    let mut forged = parsed.clone();
    for h in &mut forged.options.fit_evidence.physical_histories.tapes {
        if let Some(SiblingForward::Deflated(d)) = h.intervention.as_mut() {
            d.preceding_siblings += 1;
            break;
        }
    }
    assert!(format!("{:#}", forged.validate_scoped_siblings(&spec_json).unwrap_err())
        .contains("deflation histories differ"));

    let pre_on = &tensors[&format!("{stage}.positive_residuals")];
    let pre_off = &tensors[&format!("{stage}.negative_residuals")];
    assert_eq!(pre_on, pre_off, "the intervention is downstream of the incoming residual");
    let post_on = &tensors[&format!("{stage}.positive_post_mlp_residuals")];
    let post_off = &tensors[&format!("{stage}.negative_post_mlp_residuals")];
    assert_eq!(post_on.len(), pre_on.len());
    assert_ne!(post_on, post_off, "the intervened decoder block must change the outgoing residual");
    let installed = portia_arch::wire::deployment::InstalledSubstrate::read(&fx.plain_copied_chat_ckpt).unwrap();
    assert_eq!(spec_val["checkpoint_revision"], format!("sha256:{}", installed.sha256));

    // Verify `sibling_pairs` paired PASS vs FAIL lanes on the same `CalibrationFit` world at `k_div`:
    let pairs = spec_val["sibling_pairs"]
        .as_array()
        .expect("harvested spec must include sibling_pairs");
    assert!(
        !pairs.is_empty(),
        "expected >= 1 divergent PASS vs FAIL same-world sibling pair"
    );
    for p in pairs {
        assert!(matches!(p["split"].as_str(), Some("calibration_fit" | "dev_guard")));
        assert!(p.get("k_div").and_then(serde_json::Value::as_u64).is_some());
    }

    // Verify `0`-pass roots (e.g. Reduction worlds where `"ok"` and `"I decline."` all fail) are
    // retained explicitly in harvest stdout or spec metadata!
    let combined_meta = format!(
        "{}\n{}",
        String::from_utf8_lossy(&harvest_out.stdout),
        spec_str
    );
    assert!(
        combined_meta.contains("zero_pass")
            || combined_meta.contains("0_pass")
            || combined_meta.contains("zero_pass_roots"),
        "harvest output/metadata must explicitly retain 0-pass roots: {combined_meta}"
    );

    let candidate = realize_native_category(&spec_json, TargetReadoutPolicy::ProductionCheckpointOnly,
        Some(&fx.plain_copied_chat_ckpt)).unwrap();
    assert!(candidate.widened_slots > 0 || candidate.native_replaced_slots > 0);
    candidate.manifest.verify_schema_integrity().unwrap();

    if let Some(bin_dir) = Path::new(portia_lab_bin()).parent() {
        let cli_bin = bin_dir.join("portia-cli");
        if cli_bin.is_file() {
            let request = work.path().join("fit-request.json");
            let cli_res = Command::new(&cli_bin)
                .args([
                    "compile",
                    "--input-json",
                    spec_json.to_str().expect("utf-8"),
                    "--compilation-mode", "wind-tunnel-rapid", "--fit-device", "cpu", "--emit-fit-request",
                    "--out-json",
                    request.to_str().expect("utf-8"),
                ])
                .output()
                .expect("run portia-cli compile on harvested spec");
            assert!(
                cli_res.status.success(),
                "portia-cli compile failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&cli_res.stdout),
                String::from_utf8_lossy(&cli_res.stderr),
            );
            let measured: portia_compiler::cartridge_compile::gpu_fit::FitRequest =
                serde_json::from_slice(&fs::read(request).unwrap()).unwrap();
            assert_eq!(measured.capture.sha256, raw_sha);
            assert!(!measured.stages.is_empty());
            let manifest = work.path().join("staged.json");
            let staged_result = Command::new(&cli_bin)
                .args(["compile", "--compilation-mode", "wind-tunnel-rapid", "--fit-device", "cpu"])
                .arg("--input-json").arg(&spec_json)
                .arg("--installed-checkpoint").arg(&fx.plain_copied_chat_ckpt)
                .arg("--out-json").arg(&manifest).output().unwrap();
            let run = fs::read_dir(work.path().join("staged.json.fit")).unwrap().next().unwrap().unwrap().path();
            let predecessor = run.join("stage-0-predecessors");
            let response = fs::read(predecessor.join("response.json")).unwrap_or_else(|e| panic!(
                "native WSM staged forward missing ({e}): {}", String::from_utf8_lossy(&staged_result.stderr)));
            let response: serde_json::Value = serde_json::from_slice(&response).unwrap();
            let measured = response["histories"].as_array().unwrap();
            for fold in ["fit","guard"] {
                assert!(measured.iter().any(|h| h["fold"] == fold && h["intervention"]["preceding_siblings"].as_u64().is_some()));
            }
            assert!(staged_result.status.success(), "WSM staged fit: {}", String::from_utf8_lossy(&staged_result.stderr));

        }
    }
}
