use super::*;

#[test]
fn test_a_wsm_harvest_fp16_compat_missing_ckpt_norm_kdiv1_guard_and_sentinel_preservation() {
    let tmp = tempfile::tempdir().expect("create harvest test tempdir");
    let ckpt_dir = tmp.path().join("snap_full_valid");
    CHECKPOINT.write(&ckpt_dir, Some(&NON_UNIT_NORM_WEIGHTS));

    let mock_py = tmp.path().join("mock_harvest_worker.py");
    write_mock_harvest_worker_py(&mock_py);

    let seed = 20_261_126_u64;
    let lookup_path = tmp.path().join("twin_lookup.json");
    fs::write(
        &lookup_path,
        serde_json::to_vec(&harvest_fixture::twin_prompt_lookup(
            &ckpt_dir, seed, 4, &[CategoryPartition::CalibrationFit], None,
        ))
            .expect("serialize twin lookup"),
    )
    .expect("write twin_lookup.json");

    let expected_bf16_compat = compute_snapshot_compatibility_key(
        &ckpt_dir,
        Some("fixture/tiny-qwen3-base"),
        ComputeDtype::Bfloat16,
        None,
    )
    .expect("bf16 snapshot compatibility key");
    let expected_fp16_compat = compute_snapshot_compatibility_key(
        &ckpt_dir,
        Some("fixture/tiny-qwen3-base"),
        ComputeDtype::Float16,
        None,
    )
    .expect("fp16 snapshot compatibility key");

    // `(a)(1)` `[control]` `Bfloat16` worker vs `[witness]` `Float16` worker (`provenance.dtype` & `measured_hello`):
    let ctrl_dir = tmp.path().join("a1_ctrl_bf16");
    fs::create_dir_all(&ctrl_dir).expect("mkdir a1_ctrl_bf16");
    let ctrl_out = Command::new(portia_lab_bin())
        .current_dir(&ctrl_dir)
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
        .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
        .env("MOCK_PROV_DTYPE", "torch.bfloat16")
        .args([

            "harvest",
            "--model",
            "fixture/tiny-qwen3-base",
            "--roots",
            "2",
            "--lanes",
            "2",
            "--inspect-layer",
            "0",
            "--seed",
            &seed.to_string(),
            "--out-spec-json",
            "spec.json",
            "--out-sidecar-safetensors",
            "sc.safetensors",
        ])
        .output()
        .expect("run bf16 control harvest");
    assert!(
        ctrl_out.status.success(),
        "bf16 control harvest failed:\nstderr:\n{}",
        String::from_utf8_lossy(&ctrl_out.stderr)
    );
    let ctrl_spec: CategoryV2CompileInputSpec =
        serde_json::from_slice(&fs::read(ctrl_dir.join("spec.json")).expect("read ctrl spec"))
            .expect("parse ctrl spec");
    let ctrl_compat = &ctrl_spec
        .plan
        .lowered()
        .topology
        .as_ref()
        .expect("ctrl topology")
        .compatibility;
    assert_eq!(ctrl_compat, &expected_bf16_compat);
    assert_eq!(ctrl_compat.compute_dtype(), ComputeDtype::Bfloat16);

    for (sub_label, prov_dtype, hello_dtype) in [
        ("fp16_via_prov_dtype", "torch.float16", ""),
        ("fp16_via_measured_hello", "torch.bfloat16", "float16"),
    ] {
        let fp16_dir = tmp.path().join(sub_label);
        fs::create_dir_all(&fp16_dir).expect("mkdir fp16_dir");
        let fp16_out = Command::new(portia_lab_bin())
            .current_dir(&fp16_dir)
            .env("PORTIA_WORKER_SCRIPT", &mock_py)
            .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
            .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
            .env("MOCK_PROV_DTYPE", prov_dtype)
            .env("MOCK_HELLO_DTYPE", hello_dtype)
            .args([

                "harvest",
                "--model",
                "fixture/tiny-qwen3-base",
                "--roots",
                "2",
                "--lanes",
                "2",
                "--inspect-layer",
                "0",
                "--seed",
                &seed.to_string(),
                "--out-spec-json",
                "spec.json",
                "--out-sidecar-safetensors",
                "sc.safetensors",
            ])
            .output()
            .expect("run fp16 witness harvest");
        assert!(
            fp16_out.status.success(),
            "fp16 harvest ({sub_label}) failed:\nstderr:\n{}",
            String::from_utf8_lossy(&fp16_out.stderr)
        );
        let fp16_spec_path = fp16_dir.join("spec.json");
        let fp16_spec: CategoryV2CompileInputSpec =
            serde_json::from_slice(&fs::read(&fp16_spec_path).expect("read fp16 spec"))
                .expect("parse fp16 spec");
        let fp16_compat = &fp16_spec
            .plan
            .lowered()
            .topology
            .as_ref()
            .expect("fp16 topology")
            .compatibility;
        assert_eq!(
            fp16_compat, &expected_fp16_compat,
            "{sub_label}: harvest compatibility key must stamp ComputeDtype::Float16"
        );
        assert_eq!(fp16_compat.compute_dtype(), ComputeDtype::Float16);

        let bundle_fp16 = realize_native_category(&fp16_spec_path, TargetReadoutPolicy::ProductionCheckpointOnly, Some(&ckpt_dir))
            .expect("realize FP16 harvest against installed fixture");
        assert_eq!(
            bundle_fp16
                .manifest
                .checkpoint_compatibility
                .as_ref()
                .map(|c| c.compute_dtype()),
            Some(ComputeDtype::Float16),
            "{sub_label}: compiled cartridge checkpoint_compatibility must carry Float16"
        );
    }

    let width_dir = tmp.path().join("wrong_width");
    fs::create_dir(&width_dir).unwrap();
    let wrong_width = Command::new(portia_lab_bin())
        .current_dir(&width_dir)
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
        .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
        .env("MOCK_HELLO_DTYPE", "float16")
        .env("MOCK_HELLO_MLP_WIDTH", "3072")
        .args([
            "harvest",
            "--model", "fixture/tiny-qwen3-base",
            "--roots", "2",
            "--lanes", "2",
            "--inspect-layer", "0",
            "--out-spec-json", "spec.json",
            "--out-sidecar-safetensors", "sc.safetensors",
        ])
        .output()
        .expect("run harvest against mismatched worker width");
    assert!(!wrong_width.status.success());
    assert!(String::from_utf8_lossy(&wrong_width.stderr).contains("installed checkpoint width"));
    assert!(!width_dir.join("sc.safetensors").exists());

    // `(a)(2)` `[witness]` Missing `model.norm.weight` OR missing snapshot `config.json` (even when
    // `measured_hello` is populated!) MUST fail closed rather than substituting `1.0`s or `"0".repeat(64)`:
    let ckpt_missing_norm = tmp.path().join("snap_missing_norm");
    CHECKPOINT.write(&ckpt_missing_norm, None);
    let ckpt_missing_cfg = tmp.path().join("snap_missing_config");
    CHECKPOINT.write(&ckpt_missing_cfg, Some(&NON_UNIT_NORM_WEIGHTS));
    fs::remove_file(ckpt_missing_cfg.join("config.json")).unwrap();

    for (bad_label, bad_ckpt, hello_dt) in [
        ("missing_norm_weight", &ckpt_missing_norm, ""),
        ("missing_config_json", &ckpt_missing_cfg, "bfloat16"),
    ] {
        let run_dir = tmp.path().join(bad_label);
        fs::create_dir_all(&run_dir).expect("mkdir bad ckpt run_dir");
        let bad_out = Command::new(portia_lab_bin())
            .current_dir(&run_dir)
            .env("PORTIA_WORKER_SCRIPT", &mock_py)
            .env("MOCK_RESOLVED_CKPT_DIR", bad_ckpt)
            .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
            .env("MOCK_HELLO_DTYPE", hello_dt)
            .args([

                "harvest",
                "--model",
                "fixture/tiny-qwen3-base",
                "--roots",
                "2",
                "--lanes",
                "2",
                "--inspect-layer",
                "0",
                "--seed",
                &seed.to_string(),
                "--out-spec-json",
                "spec.json",
                "--out-sidecar-safetensors",
                "sc.safetensors",
            ])
            .output()
            .expect("run bad ckpt harvest");
        assert!(
            !bad_out.status.success(),
            "wsm harvest MUST fail closed on {bad_label}, but exited 0"
        );
        assert!(
            !run_dir.join("spec.json").exists(),
            "failed harvest ({bad_label}) must not emit spec.json"
        );
        assert!(
            !run_dir.join("sc.safetensors").exists(),
            "failed harvest ({bad_label}) must not emit sc.safetensors"
        );
    }

    // `(a)(3)` `[control]` `k_div == 0` with only `prompt_end.{lid}` succeeds (via twin prompt_end),
    // whereas `[witness]` `k_div == 1` missing `pre_divergence` row MUST fail closed instead of
    // substituting `prompt_end.{lid}`!
    let k0_ctrl_dir = tmp.path().join("a3_ctrl_kdiv0_pe");
    fs::create_dir_all(&k0_ctrl_dir).expect("mkdir k0_ctrl_dir");
    let k0_ctrl_out = Command::new(portia_lab_bin())
        .current_dir(&k0_ctrl_dir)
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
        .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
        .env("MOCK_HARVEST_MODE", "kdiv0_prompt_end_only")
        .args([

            "harvest",
            "--model",
            "fixture/tiny-qwen3-base",
            "--roots",
            "2",
            "--lanes",
            "2",
            "--inspect-layer",
            "0",
            "--seed",
            &seed.to_string(),
            "--out-spec-json",
            "spec.json",
            "--out-sidecar-safetensors",
            "sc.safetensors",
        ])
        .output()
        .expect("run kdiv0 prompt_end control");
    assert!(
        k0_ctrl_out.status.success(),
        "k_div == 0 prompt_end control failed:\nstderr:\n{}",
        String::from_utf8_lossy(&k0_ctrl_out.stderr)
    );

    for k1_bad_mode in ["kdiv1_missing_pre_divergence", "kdiv1_lexical_missing_pre"] {
        let k1_dir = tmp.path().join(k1_bad_mode);
        fs::create_dir_all(&k1_dir).expect("mkdir k1_dir");
        let k1_out = Command::new(portia_lab_bin())
            .current_dir(&k1_dir)
            .env("PORTIA_WORKER_SCRIPT", &mock_py)
            .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
            .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
            .env("MOCK_HARVEST_MODE", k1_bad_mode)
            .args([

                "harvest",
                "--model",
                "fixture/tiny-qwen3-base",
                "--roots",
                "2",
                "--lanes",
                "2",
                "--inspect-layer",
                "0",
                "--seed",
                &seed.to_string(),
                "--out-spec-json",
                "spec.json",
                "--out-sidecar-safetensors",
                "sc.safetensors",
            ])
            .output()
            .expect("run kdiv1 missing pre_divergence witness");
        assert!(
            !k1_out.status.success(),
            "k_div == 1 missing pre_divergence ({k1_bad_mode}) MUST fail closed instead of falling back to prompt_end"
        );
    }

    // `(a)(4)` `[witness]` Failed harvests (`no_distinct_pairs` -> `pos_rows.is_empty()` AND
    // `canceling_zero_norm_r` -> `!pos_rows.is_empty()` with exact `norm_r == 0.0`) MUST NOT
    // overwrite a pre-existing `out_sidecar_safetensors` (or `out_spec_json`) sentinel file!
    let sentinel_sc_bytes = b"SENTINEL_EXISTING_SIDECAR_BYTES_2F4_DO_NOT_OVERWRITE";
    let sentinel_spec_bytes = br#"{"sentinel":"existing_spec_do_not_overwrite"}"#;
    for fail_mode in ["no_distinct_pairs", "canceling_zero_norm_r"] {
        let sentinel_dir = tmp.path().join(format!("a4_{fail_mode}"));
        fs::create_dir_all(&sentinel_dir).expect("mkdir sentinel_dir");
        let pre_sc = sentinel_dir.join("preexisting.safetensors");
        let pre_spec = sentinel_dir.join("preexisting_spec.json");
        fs::write(&pre_sc, sentinel_sc_bytes).expect("write sentinel sidecar");
        fs::write(&pre_spec, sentinel_spec_bytes).expect("write sentinel spec");

        let fail_out = Command::new(portia_lab_bin())
            .current_dir(&sentinel_dir)
            .env("PORTIA_WORKER_SCRIPT", &mock_py)
            .env("MOCK_RESOLVED_CKPT_DIR", &ckpt_dir)
            .env("MOCK_TWIN_LOOKUP_JSON", &lookup_path)
            .env("MOCK_HARVEST_MODE", fail_mode)
            .args([

                "harvest",
                "--model",
                "fixture/tiny-qwen3-base",
                "--roots",
                "2",
                "--lanes",
                "3",
                "--inspect-layer",
                "0",
                "--seed",
                &seed.to_string(),
                "--out-spec-json",
                "preexisting_spec.json",
                "--out-sidecar-safetensors",
                "preexisting.safetensors",
            ])
            .output()
            .expect("run failed harvest against sentinel sidecar");
        assert!(
            !fail_out.status.success(),
            "failed harvest ({fail_mode}) MUST exit non-zero"
        );
        assert_eq!(
            fs::read(&pre_sc).expect("read preexisting.safetensors").as_slice(),
            sentinel_sc_bytes,
            "failed harvest ({fail_mode}) overwrote pre-existing out_sidecar_safetensors sentinel!"
        );
        assert_eq!(
            fs::read(&pre_spec)
                .expect("read preexisting_spec.json")
                .as_slice(),
            sentinel_spec_bytes,
            "failed harvest ({fail_mode}) overwrote pre-existing out_spec_json sentinel!"
        );
    }
}
