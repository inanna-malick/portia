use super::*;

#[test]
fn ifeval_staged_responses_round_trip_through_splitlines_reducer() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path();
    let data = repo.join("ifeval/data");
    let transfer = repo.join("ifeval/transfer");
    let arm = repo.join("arm");
    for path in [&data, &transfer, &arm] {
        fs::create_dir_all(path).unwrap();
    }
    let input = repo.join("attested.jsonl");
    let response = "line\u{2028}paragraph\u{2029}next\u{0085}literal \\u2028";
    let mut headers = String::new();
    let mut source = String::new();
    for index in 0..299 {
        let key = 2 * index + 1;
        headers.push_str(&json!({"key": key, "instruction_id_list": ["p:x"]}).to_string());
        headers.push('\n');
        let row = json!({"key": key, "response": response, "finish": "stop", "ntok": 1});
        source.push_str(&row.to_string().replacen('{', "{\r", 1));
        source.push_str("\r\n");
    }
    for separator in ['\u{0085}', '\u{2028}', '\u{2029}'] {
        assert!(source.contains(separator));
    }
    fs::write(data.join("ifeval.jsonl"), headers).unwrap();
    fs::write(&input, &source).unwrap();
    fs::write(transfer.join("reduce_seeded.py"), r#"import hashlib, json, pathlib, sys
rows = []
for line in pathlib.Path(sys.argv[2]).read_bytes().decode('utf-8').splitlines():
    row = json.loads(line)
    rows.append(dict(key=row['key'], finish=row['finish'], ntok=row['ntok'], strict=[True],
                     resp_sha256=hashlib.sha256(row['response'].encode()).hexdigest()))
pathlib.Path(sys.argv[3]).write_text(json.dumps({'rows': rows}))
"#).unwrap();
    let python = portia_compiler::model_identity::resolve_default_worker_python(None);
    let (verdicts, _) = ifeval::run_ifeval_custody_suite(
        repo, repo, python.as_ref(), &arm, WsmSuiteKind::IfEvalOdd299, Some(&input),
    ).unwrap();
    let expected_hash = sha256_hex_str(response);
    assert_eq!(verdicts.len(), 299);
    assert!(verdicts.iter().all(|row| row.response_sha256 == expected_hash));
    assert_eq!(fs::read(input).unwrap(), source.as_bytes());
}

pub(super) fn assert_optional_finish_contract(
    row_location: &str,
    completion: &str,
    scorer: impl Fn(&Path) -> Result<String>,
    mux: impl Fn(&Path) -> Result<String>,
) {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rows.json");
    let base = json!({"task": "navigate", "idx": 0, "ok": true, "out": completion});
    let mut control = base.clone();
    control["idx"] = json!(1);
    let check = |wrap: &dyn Fn(&str) -> String, read_finish: &dyn Fn(&Path) -> Result<String>| {
        let read = |finish| {
            let mut row = base.clone();
            if let Some(value) = finish {
                row["finish"] = value;
            }
            fs::write(&path, wrap(&row.to_string())).unwrap();
            read_finish(&path)
        };
        for (finish, expected) in [
            (None, "unknown"),
            (Some(json!("stop")), "stop"),
            (Some(json!("eos")), "stop"),
            (Some(json!("length")), "length"),
            (Some(json!("max_tokens")), "length"),
            (Some(json!(" EOS ")), "stop"),
            (Some(json!("\tMaX_ToKeNs\n")), "length"),
        ] {
            assert_eq!(read(finish).unwrap(), expected);
        }
        for invalid in [
            json!(null),
            json!("unknown"),
            json!(123),
            json!(true),
            json!([]),
            json!({}),
            json!("private-scorer-value"),
        ] {
            let err = format!("{:#}", read(Some(invalid)).unwrap_err());
            for required in [
                "finish",
                row_location,
                path.to_str().unwrap(),
                "stop/eos",
                "length/max_tokens",
                "only BBH/GSM may omit",
                "explicit unknown is invalid",
            ] {
                assert!(err.contains(required), "{err}");
            }
            assert!(!err.contains("private-scorer-value"), "{err}");
        }
        let duplicate = r#"{"idx":0,"out":"answer","finish":null,"f\u0069nish":"stop"}"#;
        fs::write(&path, wrap(duplicate)).unwrap();
        let err = read_finish(&path).unwrap_err();
        assert!(
            format!("{err:#}").contains("duplicate audited field `finish`"),
            "{err:#}"
        );
    };
    let envelope = |row: &str| format!(r#"{{"model":"synthetic","rows":[{row}]}}"#);
    check(&envelope, &scorer);
    check(&envelope, &mux);
    check(&|row| format!("[{row}]"), &mux);
    check(&str::to_owned, &mux);
    check(&|row| format!("{row}\n{control}\n"), &mux);
}

#[test]
fn row_payload_cannot_disguise_itself_as_an_envelope() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mux.json");
    for mixed in [
        r#####"{"i":0,"out":"#### 99","finish":null,"finish":"stop","rows":[{"i":0,"out":"#### 42"}]}"#####,
        r#"{"rows":[],"response":null}"#,
    ] {
        fs::write(&path, mixed).unwrap();
        for read in [load_scorer_rows, load_json_rows_flexible] {
            let diagnostic = format!("{:#}", read(&path).unwrap_err());
            assert!(diagnostic.contains("mixed custody row"), "{diagnostic}");
        }
    }
}

#[test]
fn mixed_rows_are_rejected_inside_every_container() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed.json");
    for mixed in [r#"{"out":"answer","rows":[]}"#, r#"{"rows":null,"key":11}"#] {
        let envelope = format!(r#"{{"metadata":{{}},"rows":[{{}},{mixed}]}}"#);
        for (input, location) in [
            (envelope.clone(), "rows[1]"),
            (format!("[{{}},{mixed}]"), "rows[1]"),
            (format!("{{}}\n{mixed}\n"), "mixed.json:2"),
            (mixed.to_owned(), "mixed.json"),
        ] {
            fs::write(&path, input).unwrap();
            let diagnostic = format!("{:#}", load_json_rows_flexible(&path).unwrap_err());
            assert!(diagnostic.contains("mixed custody row"), "{diagnostic}");
            assert!(diagnostic.contains(location), "{diagnostic}");
        }
        fs::write(&path, envelope).unwrap();
        let diagnostic = format!("{:#}", load_scorer_rows(&path).unwrap_err());
        assert!(diagnostic.contains("mixed custody row") && diagnostic.contains("rows[1]"));
    }
}

#[test]
fn non_object_rows_do_not_disclose_the_payload_in_any_cause() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("non-object.json");
    let canary = "SEALED_RESPONSE_CANARY";
    let check = |error: anyhow::Error, location: &str| {
        let diagnostic = format!("{error:#}");
        assert!(diagnostic.contains("expected a custody row object"));
        assert!(diagnostic.contains(location));
        assert!(!diagnostic.contains(canary));
        assert!(error.chain().all(|cause| !cause.to_string().contains(canary)));
    };
    fs::write(&path, format!(r#"{{"rows":[{{}},"{canary}"]}}"#)).unwrap();
    for load in [load_scorer_rows, load_json_rows_flexible] {
        check(load(&path).unwrap_err(), "rows[1]");
    }
    for (input, location) in [
        (format!(r#"[{{}},"{canary}"]"#), "rows[1]"),
        (format!("{{}}\n\"{canary}\"\n"), "non-object.json:2"),
        (format!(r#""{canary}""#), "non-object.json:1"),
    ] {
        fs::write(&path, input).unwrap();
        check(load_json_rows_flexible(&path).unwrap_err(), location);
    }
}

#[test]
fn envelope_metadata_must_decode_as_json_even_when_discarded() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("envelope.json");
    for load in [load_scorer_rows, load_json_rows_flexible] {
        for invalid in [
            br#"{"metadata":"SEALED_RESPONSE_CANARY\uD800","rows":[{}]}"#.as_slice(),
            br#"{"rows":[{}],"metadata":[{"nested":"\uDC00"}]}"#,
            b"{\"metadata\":\"\xff\",\"rows\":[{}]}",
        ] {
            fs::write(&path, invalid).unwrap();
            let diagnostic = format!("{:#}", load(&path).unwrap_err());
            assert!(diagnostic.contains("envelope.json"));
            assert!(!diagnostic.contains("SEALED_RESPONSE_CANARY"));
        }
        fs::write(&path, r#"{"rows":[{}],"metadata":[{"nested":"\uD83D\uDE00"}]}"#).unwrap();
        assert_eq!(load(&path).unwrap(), [serde_json::json!({})]);
    }
}

#[test]
fn raw_mux_rows_check_duplicate_fields_in_every_supported_format() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mux");
    let row = r#"{"finish":"length","finish":"stop"}"#;
    for text in [
        format!(r#"{{"rows":[{row}]}}"#),
        format!("[{row}]"),
        row.to_owned(),
        format!("{{\"finish\":\"stop\"}}\n{row}\n"),
    ] {
        fs::write(&path, text).unwrap();
        let err = load_json_rows_flexible(&path).unwrap_err();
        assert!(
            format!("{err:#}").contains("duplicate audited field `finish`"),
            "{err:#}"
        );
    }
    let err = audited_rows::visit_generation_jsonl(&path, |_, _| Ok(())).unwrap_err();
    assert!(
        format!("{err:#}").contains("duplicate audited field `finish`"),
        "{err:#}"
    );
    fs::write(
        &path,
        r#"{"rows":[{"finish":"stop","meta":{"finish":1,"finish":2}},{"finish":"length"}]}"#,
    )
    .unwrap();
    assert_eq!(load_json_rows_flexible(&path).unwrap().len(), 2);
}

#[test]
fn envelope_diagnostics_identify_the_failing_array_row() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scorer.json");
    fs::write(
        &path,
        r#"{
        "metadata": {},
        "rows": [{}, {}, {"finish":null,"finish":"stop"}]
    }"#,
    )
    .unwrap();
    for read in [load_scorer_rows, load_json_rows_flexible] {
        let diagnostic = format!("{:#}", read(&path).unwrap_err());
        for detail in ["scorer.json", "rows[2]", "duplicate audited field `finish`"] {
            assert!(diagnostic.contains(detail), "{diagnostic}");
        }
    }
}

#[test]
fn custody_eval_config_paired_controls_custody_guard_and_row_a2_no_plain_fallback() {
    let tmp = tempfile::TempDir::new().unwrap();
    let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

    // Poison plain/none runner script: if RowA2 ever invokes eval_integ.py, it exits 99!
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

    fs::create_dir_all(custody.join("controls")).unwrap();
    fs::create_dir_all(custody.join("mux_inputs")).unwrap();

    let mk_compose_ctrl = |pass_limit: usize, tag: &str| -> Vec<HashedCustodyItemVerdict> {
        (0..45usize)
            .map(|idx| HashedCustodyItemVerdict {
                item_id_sha256: sha256_hex_str(&format!("compose:compose_{idx:02}")),
                stratum: "compose".to_string(),
                passed: idx < pass_limit,
                response_sha256: sha256_hex_str(&format!("{tag}:{idx}")),
                finish_kind: "stop".to_string(),
                emitted_tokens: 8,
            })
            .collect()
    };
    let mut control_paths = BTreeMap::new();
    for (name, limit) in [
        ("stock", 15usize),
        ("zero-widen", 15usize),
        ("sham_c1", 12usize),
        ("label-permuted", 10usize),
    ] {
        let p = custody.join("controls").join(format!("{name}.json"));
        fs::write(
            &p,
            serde_json::to_vec(&mk_compose_ctrl(limit, name)).unwrap(),
        )
        .unwrap();
        control_paths.insert(name.to_string(), p);
    }

    // 1. RowA2 without row_a2_mux_generations_path MUST fail closed before touching eval_integ.py.
    let missing_mux_err = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm.clone(),
        checkpoint_dir: ckpt.clone(),
        custody_root: custody.clone(),
        campaign_id: "camp_a2".to_string(),
        arm_slug: "a2_missing_mux".to_string(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA2FixedTensorMux,
        control_arm_verdict_paths: control_paths.clone(),
        save_verdicts_json: None,
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .unwrap_err();
    assert!(
        missing_mux_err
            .to_string()
            .contains("row_a2_mux_generations_path"),
        "{missing_mux_err}"
    );

    // 2. Write 45 pre-generated mux completions (30 matching target "(B)", 15 wrong "(A)") inside custody_root.
    let mux_file = custody.join("mux_inputs/compose_mux_gen.jsonl");
    let mut mux_lines = String::new();
    for idx in 0..45usize {
        let ans = if idx < 30 { "(B)" } else { "(A)" };
        mux_lines.push_str(&format!(
            r#"{{"task":"compose","idx":{idx},"out":"Step 1. So the answer is {ans}."}}"#
        ));
        mux_lines.push('\n');
    }
    fs::write(&mux_file, mux_lines).unwrap();

    // 3. save_verdicts_json outside custody_root MUST fail closed.
    let outside_verdicts = tmp.path().join("leaked_verdicts.json");
    assert!(execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm.clone(),
        checkpoint_dir: ckpt.clone(),
        custody_root: custody.clone(),
        campaign_id: "camp_a2".to_string(),
        arm_slug: "a2_escape_save".to_string(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA2FixedTensorMux,
        control_arm_verdict_paths: control_paths.clone(),
        save_verdicts_json: Some(outside_verdicts.clone()),
        row_a2_mux_generations_path: Some(mux_file.clone()),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .is_err());
    assert!(!outside_verdicts.exists());

    // 4. Valid RowA2 execution scores mux generations without calling poison eval_integ.py,
    // saves hashed verdicts inside custody_root, and emits all 4 paired control comparisons.
    let save_inside = custody.join("saved/a2_treat_verdicts.json");
    let out_agg = tmp.path().join("public_agg_report.json");
    let report = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm,
        checkpoint_dir: ckpt,
        custody_root: custody,
        campaign_id: "camp_a2".to_string(),
        arm_slug: "a2_mux_arm".to_string(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA2FixedTensorMux,
        control_arm_verdict_paths: control_paths,
        save_verdicts_json: Some(save_inside.clone()),
        row_a2_mux_generations_path: Some(mux_file),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: Some(out_agg.clone()),
    })
    .expect("RowA2 mux custody eval must succeed");

    assert!(save_inside.is_file());
    assert!(out_agg.is_file());
    assert_eq!(report.row_kind, WsmEvalRowKind::RowA2BranchlessRuntimeMux);
    assert!(report.unattested_external_import);
    assert!((report.primary_score_pct - (100.0 * 30.0 / 45.0)).abs() < 1e-9);
    assert_eq!(report.paired_comparisons.len(), 4);
    let ctrl_names: Vec<&str> = report
        .paired_comparisons
        .iter()
        .map(|c| c.control_arm.as_str())
        .collect();
    assert_eq!(
        ctrl_names,
        vec!["label-permuted", "sham_c1", "stock", "zero-widen"]
    );
}

#[test]
fn row_a2_tensor_vm_bundle_dir_validation_and_worker_wire_firing() {
    let tmp = tempfile::TempDir::new().unwrap();
    let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

    let bundle_dir = tmp.path().join("vm_bundle");
    // Missing directory fails closed before allocating custody_root/runs.
    let missing_dir_err = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm.clone(),
        checkpoint_dir: ckpt.clone(),
        custody_root: custody.clone(),
        campaign_id: "camp_vm".to_string(),
        arm_slug: "vm_missing_dir".to_string(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: None,
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: Some(bundle_dir.clone()),
        out_aggregate_json: None,
    })
    .unwrap_err();
    assert!(
        missing_dir_err.to_string().contains("tensor-vm-bundle-dir"),
        "{missing_dir_err}"
    );
    assert!(!custody.exists());

    // Directory with manifest.json but missing tables.safetensors fails closed.
    fs::create_dir_all(&bundle_dir).unwrap();
    fs::write(bundle_dir.join("manifest.json"), br#"{"vocab_size":256}"#).unwrap();
    let missing_tables_err = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm.clone(),
        checkpoint_dir: ckpt.clone(),
        custody_root: custody.clone(),
        campaign_id: "camp_vm".to_string(),
        arm_slug: "vm_missing_tables".to_string(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: None,
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: Some(bundle_dir.clone()),
        out_aggregate_json: None,
    })
    .unwrap_err();
    assert!(
        missing_tables_err
            .to_string()
            .contains("tables.safetensors"),
        "{missing_tables_err}"
    );
    assert!(!custody.exists());

    // Directory with tables.safetensors but missing manifest.json fails closed.
    let no_manifest_dir = tmp.path().join("vm_no_manifest");
    fs::create_dir_all(&no_manifest_dir).unwrap();
    fs::write(no_manifest_dir.join("tables.safetensors"), b"dummy_st").unwrap();
    let missing_manifest_err = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm.clone(),
        checkpoint_dir: ckpt.clone(),
        custody_root: custody.clone(),
        campaign_id: "camp_vm".to_string(),
        arm_slug: "vm_missing_manifest".to_string(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: None,
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: Some(no_manifest_dir),
        out_aggregate_json: None,
    })
    .unwrap_err();
    assert!(
        missing_manifest_err.to_string().contains("manifest.json"),
        "{missing_manifest_err}"
    );

    // Complete bundle validates & hashes both files; RowA1 still rejects tensor_vm_bundle_dir.
    fs::write(bundle_dir.join("tables.safetensors"), b"dummy_st_bytes").unwrap();
    let (canon_dir, mf_sha, st_sha) = validate_and_hash_tensor_vm_bundle_dir(&bundle_dir).unwrap();
    assert!(canon_dir.is_dir());
    assert_eq!(mf_sha, sha256_hex_str(r#"{"vocab_size":256}"#));
    assert_eq!(st_sha, sha256_hex_str("dummy_st_bytes"));

    assert!(execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm,
        checkpoint_dir: ckpt,
        custody_root: custody,
        campaign_id: "camp_vm".to_string(),
        arm_slug: "vm_on_a1_forbidden".to_string(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: None,
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: Some(bundle_dir.clone()),
        out_aggregate_json: None,
    })
    .is_err());

    // Verify live worker wire forwarding & `fired = mux_fired || tensor_vm_any_active`.
    let mock_py = tmp.path().join("mock_row_a2_vm_worker.py");
    fs::write(
        &mock_py,
        r#"import json, sys
calls = 0
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    if op == "prefill":
        resp = {"status": "prefilled", "token_ids": [11, 22]}
    elif op == "generate_raw_tokens":
        calls += 1
        assert req.get("tensor_vm_bundle_dir") is not None, f"missing tensor_vm_bundle_dir in {req}"
        resp = {
            "status": "generated_raw_tokens",
            "emitted_token_ids": [7, 8, 9],
            "text": "42",
            "stop_reason": "im_end_151645",
            "raw_stop_token_id": 151645,
            "seq_len_after": 5,
            "tensor_vm_any_active": (calls == 1),
        }
    else:
        resp = {"status": "error", "message": f"unexpected {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    )
    .unwrap();
    let mut worker = portia_runtime::StdioQwenWorkerClient::spawn_shell(&format!(
        "exec python3 -u {:?}",
        mock_py.display()
    ))
    .unwrap();

    let (txt1, _, ntok1, fired1) = row_a2_mux::generate_raw_mux_prompt_on_worker(
        &mut worker,
        None,
        "2 + 2 =",
        16,
        vec![151_645],
        None,
        Some(&canon_dir),
    )
    .unwrap();
    assert_eq!(txt1, "42");
    assert_eq!(ntok1, 3);
    assert!(fired1);

    let (_, _, _, fired2) = row_a2_mux::generate_raw_mux_prompt_on_worker(
        &mut worker,
        None,
        "benign prompt",
        16,
        vec![151_645],
        None,
        Some(&canon_dir),
    )
    .unwrap();
    assert!(!fired2);
}

mod attestation;
