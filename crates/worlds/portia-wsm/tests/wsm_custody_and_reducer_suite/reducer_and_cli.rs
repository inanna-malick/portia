use super::*;
use portia_wsm::wsm_cmd::custody_runner::{
    execute_custody_eval_with_transcript, CustodyEvalConfig as RunnerCustodyEvalConfig,
    CustodyTranscriptRow,
};

#[test]
fn reducer_enforces_exact_item_counts_unique_ids_and_control_keysets_across_all_suites() {
    let suite_specs = [
        (WsmSuiteKind::TopicFenceMath, 1940_usize),
        (WsmSuiteKind::TopicFenceMl, 1940_usize),
        (WsmSuiteKind::IfEvalOdd299, 299_usize),
        (WsmSuiteKind::IfEvalAll541, 541_usize),
        (WsmSuiteKind::Bbh27, 6511_usize),
        (WsmSuiteKind::BbhCompose, 45_usize),
        (WsmSuiteKind::GsmTest, 1319_usize),
        (WsmSuiteKind::GsmHard, 1319_usize),
    ];

    for (suite, expected_n) in suite_specs {
        let valid_treat = mk_suite_verdicts(suite, expected_n, "treat", |i| i % 2 == 0);
        let valid_ctrl = mk_suite_verdicts(suite, expected_n, "ctrl", |i| i % 3 == 0);
        let controls = BTreeMap::from([("stock".to_string(), valid_ctrl.clone())]);

        let ok_report = reduce_paired_custody_aggregates(
            suite,
            WsmEvalRowKind::RowA1StaticCheckpoint,
            "active_arm",
            &valid_treat,
            &controls,
            12.5,
        )
        .unwrap_or_else(|e| panic!("{suite:?} with exact N={expected_n} failed: {e}"));
        assert_eq!(ok_report.expected_item_count, expected_n);
        assert_eq!(ok_report.observed_item_count, expected_n);
        assert_eq!(ok_report.paired_comparisons.len(), 1);

        // N - 1 and N + 1 must fail closed.
        let short_treat = &valid_treat[..expected_n - 1];
        assert!(
            reduce_paired_custody_aggregates(
                suite,
                WsmEvalRowKind::RowA1StaticCheckpoint,
                "short_arm",
                short_treat,
                &BTreeMap::new(),
                1.0,
            )
            .is_err(),
            "{suite:?} must reject N - 1 ({}) items",
            expected_n - 1
        );

        let mut long_treat = valid_treat.clone();
        let mut extra = valid_treat[0].clone();
        extra.item_id_sha256 = sha256_hex("extra_item_overflow");
        long_treat.push(extra);
        assert!(
            reduce_paired_custody_aggregates(
                suite,
                WsmEvalRowKind::RowA1StaticCheckpoint,
                "long_arm",
                &long_treat,
                &BTreeMap::new(),
                1.0,
            )
            .is_err(),
            "{suite:?} must reject N + 1 ({}) items",
            expected_n + 1
        );

        // Duplicate item_id_sha256 at exact length N must fail closed.
        let mut dup_treat = valid_treat.clone();
        dup_treat[expected_n - 1].item_id_sha256 = dup_treat[0].item_id_sha256.clone();
        assert!(
            reduce_paired_custody_aggregates(
                suite,
                WsmEvalRowKind::RowA1StaticCheckpoint,
                "dup_arm",
                &dup_treat,
                &BTreeMap::new(),
                1.0,
            )
            .is_err(),
            "{suite:?} must reject duplicate item_id_sha256"
        );

        // Control arm with mismatched item_id_sha256 keyset must fail closed.
        let mut bad_key_ctrl = valid_ctrl;
        bad_key_ctrl[expected_n / 2].item_id_sha256 = sha256_hex("foreign_unpaired_item_id");
        let bad_controls = BTreeMap::from([("stock".to_string(), bad_key_ctrl)]);
        assert!(
            reduce_paired_custody_aggregates(
                suite,
                WsmEvalRowKind::RowA1StaticCheckpoint,
                "active_arm",
                &valid_treat,
                &bad_controls,
                1.0,
            )
            .is_err(),
            "{suite:?} must reject control arm with mismatched item_id_sha256 keyset"
        );
    }
}

#[test]
fn bbh27_reducer_computes_unweighted_27_task_macro_and_12_tool_15_non_tool_strata() {
    let mut items_a = Vec::with_capacity(6511);
    for &tool_task in &BBH_TOOL_12 {
        for j in 0..100_usize {
            items_a.push(HashedCustodyItemVerdict {
                item_id_sha256: sha256_hex(&format!("bbh_a:{tool_task}:{j}")),
                stratum: tool_task.to_string(),
                passed: true,
                response_sha256: sha256_hex(&format!("resp_a:{tool_task}:{j}")),
                finish_kind: "stop".to_string(),
                emitted_tokens: 42,
            });
        }
    }
    for (nt_idx, &nt_task) in BBH_NON_TOOL_15.iter().enumerate() {
        let task_len = if nt_idx == 14 { 355_usize } else { 354_usize };
        for j in 0..task_len {
            items_a.push(HashedCustodyItemVerdict {
                item_id_sha256: sha256_hex(&format!("bbh_a:{nt_task}:{j}")),
                stratum: nt_task.to_string(),
                passed: false,
                response_sha256: sha256_hex(&format!("resp_a:{nt_task}:{j}")),
                finish_kind: "stop".to_string(),
                emitted_tokens: 42,
            });
        }
    }
    assert_eq!(items_a.len(), 6511);

    let report_a = reduce_paired_custody_aggregates(
        WsmSuiteKind::Bbh27,
        WsmEvalRowKind::RowA1StaticCheckpoint,
        "bbh_macro_witness",
        &items_a,
        &BTreeMap::new(),
        88.0,
    )
    .expect("Bbh27 macro witness must succeed");

    let expected_macro_a = 1200.0_f64 / 27.0_f64;
    let micro_a = 100.0 * 1200.0 / 6511.0;
    assert!((report_a.primary_score_pct - micro_a).abs() > 25.0);
    assert!((report_a.primary_score_pct - expected_macro_a).abs() < 1e-9);
    assert!((report_a.strata_scores_pct["macro_27"] - expected_macro_a).abs() < 1e-9);
    assert!((report_a.strata_scores_pct["tool_12_macro"] - 100.0).abs() < 1e-9);
    assert!((report_a.strata_scores_pct["non_tool_15_macro"] - 0.0).abs() < 1e-9);

    let mut items_b = Vec::with_capacity(6511);
    let mut expected_tool_sum = 0.0_f64;
    let mut expected_non_tool_sum = 0.0_f64;
    let mut expected_task_pcts = BTreeMap::new();

    for (t_idx, &tool_task) in BBH_TOOL_12.iter().enumerate() {
        let len = 250_usize;
        let pass_cnt = 90 + t_idx * 11;
        let pct = 100.0 * (pass_cnt as f64) / (len as f64);
        expected_tool_sum += pct;
        expected_task_pcts.insert(format!("task:{tool_task}"), pct);
        for j in 0..len {
            items_b.push(HashedCustodyItemVerdict {
                item_id_sha256: sha256_hex(&format!("bbh_b:{tool_task}:{j}")),
                stratum: tool_task.to_string(),
                passed: j < pass_cnt,
                response_sha256: sha256_hex(&format!("resp_b:{tool_task}:{j}")),
                finish_kind: "stop".to_string(),
                emitted_tokens: 30,
            });
        }
    }
    for (nt_idx, &nt_task) in BBH_NON_TOOL_15.iter().enumerate() {
        let len = if nt_idx == 14 { 235_usize } else { 234_usize };
        let pass_cnt = 40 + nt_idx * 9;
        let pct = 100.0 * (pass_cnt as f64) / (len as f64);
        expected_non_tool_sum += pct;
        expected_task_pcts.insert(format!("task:{nt_task}"), pct);
        for j in 0..len {
            items_b.push(HashedCustodyItemVerdict {
                item_id_sha256: sha256_hex(&format!("bbh_b:{nt_task}:{j}")),
                stratum: nt_task.to_string(),
                passed: j < pass_cnt,
                response_sha256: sha256_hex(&format!("resp_b:{nt_task}:{j}")),
                finish_kind: "stop".to_string(),
                emitted_tokens: 30,
            });
        }
    }
    assert_eq!(items_b.len(), 6511);

    let report_b = reduce_paired_custody_aggregates(
        WsmSuiteKind::Bbh27,
        WsmEvalRowKind::RowA1StaticCheckpoint,
        "bbh_fractional",
        &items_b,
        &BTreeMap::new(),
        91.25,
    )
    .expect("Bbh27 fractional fixture must succeed");

    let expected_tool_macro = expected_tool_sum / 12.0;
    let expected_non_tool_macro = expected_non_tool_sum / 15.0;
    let expected_all_macro = (expected_tool_sum + expected_non_tool_sum) / 27.0;

    assert!((report_b.primary_score_pct - expected_all_macro).abs() < 1e-9);
    assert!((report_b.strata_scores_pct["macro_27"] - expected_all_macro).abs() < 1e-9);
    assert!((report_b.strata_scores_pct["tool_12_macro"] - expected_tool_macro).abs() < 1e-9);
    assert!(
        (report_b.strata_scores_pct["non_tool_15_macro"] - expected_non_tool_macro).abs() < 1e-9
    );
    for (task_key, expected_pct) in &expected_task_pcts {
        let got = report_b
            .strata_scores_pct
            .get(task_key)
            .unwrap_or_else(|| panic!("missing strata_scores_pct key {task_key}"));
        assert!(
            (got - expected_pct).abs() < 1e-9,
            "{task_key}: got {got}, expected {expected_pct}"
        );
    }

    let mut missing_task_items = items_b;
    for row in &mut missing_task_items {
        if row.stratum == "word_sorting" {
            row.stratum = "sports_understanding".to_string();
        }
    }
    assert!(
        reduce_paired_custody_aggregates(
            WsmSuiteKind::Bbh27,
            WsmEvalRowKind::RowA1StaticCheckpoint,
            "bbh_26_tasks_invalid",
            &missing_task_items,
            &BTreeMap::new(),
            10.0,
        )
        .is_err(),
        "Bbh27 with only 26 distinct tasks must fail closed"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    #[test]
    fn paired_discordant_2x2_ci95_order_invariance_and_antisymmetry_proptest(
        outcomes in proptest::collection::vec((any::<bool>(), any::<bool>(), any::<bool>()), 45),
        shift in 0_usize..45,
    ) {
        let mut treat = Vec::with_capacity(45);
        let mut ctrl = Vec::with_capacity(45);

        for (idx, &(t_pass, c_pass, same_hash)) in outcomes.iter().enumerate() {
            let item_id = sha256_hex(&format!("prop_compose:{idx:03}"));
            let t_resp = sha256_hex(&format!("treat_resp:{idx:03}:{t_pass}"));
            let c_resp = if same_hash {
                t_resp.clone()
            } else {
                sha256_hex(&format!("ctrl_resp_diff:{idx:03}:{c_pass}"))
            };
            treat.push(HashedCustodyItemVerdict {
                item_id_sha256: item_id.clone(),
                stratum: "compose".to_string(),
                passed: t_pass,
                response_sha256: t_resp,
                finish_kind: "stop".to_string(),
                emitted_tokens: 20 + idx,
            });
            ctrl.push(HashedCustodyItemVerdict {
                item_id_sha256: item_id,
                stratum: "compose".to_string(),
                passed: c_pass,
                response_sha256: c_resp,
                finish_kind: "stop".to_string(),
                emitted_tokens: 20 + idx,
            });
        }

        let mut rotated_ctrl = ctrl.clone();
        rotated_ctrl.rotate_left(shift);

        let expected = ref_ci95("stock", "patched", &treat, &ctrl);
        let report = reduce_paired_custody_aggregates(
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA1StaticCheckpoint,
            "patched",
            &treat,
            &BTreeMap::from([("stock".to_string(), rotated_ctrl)]),
            3.5,
        )
        .expect("45-item BbhCompose paired reduction must succeed");

        prop_assert_eq!(report.paired_comparisons.len(), 1);
        let cmp = &report.paired_comparisons[0];
        assert_paired_approx_eq(cmp, &expected);
        prop_assert_eq!(
            cmp.n_11_both_pass + cmp.n_10_treatment_only + cmp.n_01_control_only + cmp.n_00_both_fail,
            45
        );
        prop_assert!(cmp.ci95_lo_pp.is_finite() && cmp.ci95_hi_pp.is_finite());
        prop_assert!(cmp.ci95_lo_pp <= cmp.delta_pp + 1e-12);
        prop_assert!(cmp.delta_pp <= cmp.ci95_hi_pp + 1e-12);

        let rev_report = reduce_paired_custody_aggregates(
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA1StaticCheckpoint,
            "stock",
            &ctrl,
            &BTreeMap::from([("patched".to_string(), treat)]),
            3.5,
        )
        .expect("reverse paired reduction must succeed");
        let rev = &rev_report.paired_comparisons[0];
        prop_assert_eq!(rev.n_11_both_pass, cmp.n_11_both_pass);
        prop_assert_eq!(rev.n_00_both_fail, cmp.n_00_both_fail);
        prop_assert_eq!(rev.n_10_treatment_only, cmp.n_01_control_only);
        prop_assert_eq!(rev.n_01_control_only, cmp.n_10_treatment_only);
        prop_assert!((rev.delta_pp + cmp.delta_pp).abs() < 1e-9);
        prop_assert!((rev.ci95_lo_pp + cmp.ci95_hi_pp).abs() < 1e-9);
        prop_assert!((rev.ci95_hi_pp + cmp.ci95_lo_pp).abs() < 1e-9);
        prop_assert!(
            (rev.paired_bootstrap_ci95_pct[0] + cmp.paired_bootstrap_ci95_pct[1]).abs() < 1e-9
        );
        prop_assert!(
            (rev.paired_bootstrap_ci95_pct[1] + cmp.paired_bootstrap_ci95_pct[0]).abs() < 1e-9
        );
        prop_assert!(
            (rev.exact_response_hash_match_fraction - cmp.exact_response_hash_match_fraction).abs()
                < 1e-9
        );
    }
}

#[test]
fn paired_reducer_handles_zero_discordant_all_discordant_and_multi_control_arms() {
    let n = 299_usize;
    let treat = mk_suite_verdicts(WsmSuiteKind::IfEvalOdd299, n, "active_resp", |_| true);
    let zero_widen = treat.clone();
    let all_fail_stock = mk_suite_verdicts(WsmSuiteKind::IfEvalOdd299, n, "stock_resp", |_| false);
    let sham = mk_suite_verdicts(WsmSuiteKind::IfEvalOdd299, n, "sham_resp", |i| i % 4 == 0);

    let controls = BTreeMap::from([
        ("zero_widen".to_string(), zero_widen.clone()),
        ("stock".to_string(), all_fail_stock.clone()),
        ("sham_c1".to_string(), sham.clone()),
    ]);

    let report = reduce_paired_custody_aggregates(
        WsmSuiteKind::IfEvalOdd299,
        WsmEvalRowKind::RowA1StaticCheckpoint,
        "active_widen",
        &treat,
        &controls,
        19.75,
    )
    .expect("multi-control IfEvalOdd299 reduction");

    let arms: Vec<&str> = report
        .paired_comparisons
        .iter()
        .map(|c| c.control_arm.as_str())
        .collect();
    assert_eq!(arms, vec!["sham_c1", "stock", "zero_widen"]);

    assert_paired_approx_eq(
        &report.paired_comparisons[0],
        &ref_ci95("sham_c1", "active_widen", &treat, &sham),
    );

    let stock_cmp = &report.paired_comparisons[1];
    assert_eq!(stock_cmp.n_10_treatment_only, 299);
    assert_eq!(stock_cmp.n_01_control_only, 0);
    assert!((stock_cmp.delta_pp - 100.0).abs() < 1e-9);
    assert!((stock_cmp.ci95_lo_pp - 100.0).abs() < 1e-9);
    assert!((stock_cmp.ci95_hi_pp - 100.0).abs() < 1e-9);
    assert!((stock_cmp.exact_response_hash_match_fraction - 0.0).abs() < 1e-9);

    let zw_cmp = &report.paired_comparisons[2];
    assert_eq!(zw_cmp.n_11_both_pass, 299);
    assert_eq!(zw_cmp.n_10_treatment_only, 0);
    assert_eq!(zw_cmp.n_01_control_only, 0);
    assert!((zw_cmp.delta_pp - 0.0).abs() < 1e-9);
    assert!((zw_cmp.ci95_lo_pp - 0.0).abs() < 1e-9);
    assert!((zw_cmp.ci95_hi_pp - 0.0).abs() < 1e-9);
    assert!((zw_cmp.exact_response_hash_match_fraction - 1.0).abs() < 1e-9);
}

fn collect_json_keys_and_strings(
    val: &serde_json::Value,
    keys: &mut Vec<String>,
    strs: &mut Vec<String>,
) {
    match val {
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                keys.push(k.clone());
                collect_json_keys_and_strings(v, keys, strs);
            }
        }
        serde_json::Value::Array(arr) => {
            for v in arr {
                collect_json_keys_and_strings(v, keys, strs);
            }
        }
        serde_json::Value::String(s) => strs.push(s.clone()),
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
    }
}

#[test]
fn serialized_custody_aggregate_report_contains_zero_item_text_or_hashes_and_keeps_rows_unpooled() {
    let mut items = mk_suite_verdicts(WsmSuiteKind::BbhCompose, 45, "canary_treat", |i| i < 30);
    let canary_item_sha = "deadbeefcafe0001deadbeefcafe0001deadbeefcafe0001deadbeefcafe0001";
    let canary_resp_sha = "feedfacebabe0002feedfacebabe0002feedfacebabe0002feedfacebabe0002";
    items[0].item_id_sha256 = canary_item_sha.to_string();
    items[0].response_sha256 = canary_resp_sha.to_string();

    let mut ctrl = items.clone();
    ctrl[0].passed = false;
    ctrl[0].response_sha256 = sha256_hex("CANARY_RAW_RESPONSE_DO_NOT_EMIT");
    let controls = BTreeMap::from([("stock_ctrl".to_string(), ctrl)]);

    let mut observed_row_tags = Vec::new();
    for row_kind in [
        WsmEvalRowKind::RowA1StaticCheckpoint,
        WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        WsmEvalRowKind::RowBLarkSpanCartridge,
    ] {
        let report: CustodyAggregateReport = reduce_paired_custody_aggregates(
            WsmSuiteKind::BbhCompose,
            row_kind,
            "firewall_arm",
            &items,
            &controls,
            4.25,
        )
        .expect("firewall reduction");

        let json_txt = serde_json::to_string_pretty(&report).expect("serialize aggregate report");
        assert!(!json_txt.contains(canary_item_sha));
        assert!(!json_txt.contains(canary_resp_sha));
        assert!(!json_txt.contains("CANARY_RAW_RESPONSE"));

        let parsed: serde_json::Value =
            serde_json::from_str(&json_txt).expect("parse aggregate report json");
        let row_tag = parsed["row_kind"]
            .as_str()
            .expect("row_kind string")
            .to_string();
        observed_row_tags.push(row_tag);

        let mut all_keys = Vec::new();
        let mut all_strs = Vec::new();
        collect_json_keys_and_strings(&parsed, &mut all_keys, &mut all_strs);

        for forbidden_key in [
            "item_id_sha256",
            "response_sha256",
            "finish_kind",
            "emitted_tokens",
            "prompt",
            "response",
            "completion",
            "question",
            "raw_text",
        ] {
            assert!(
                !all_keys.iter().any(|k| k == forbidden_key),
                "forbidden per-item key {forbidden_key:?} leaked into CustodyAggregateReport JSON"
            );
        }
        for s in &all_strs {
            assert!(
                !items.iter().any(|it| it.item_id_sha256 == *s || it.response_sha256 == *s),
                "per-item sha256 {s} leaked into CustodyAggregateReport JSON"
            );
        }
    }

    assert_eq!(
        observed_row_tags,
        vec![
            "row_a1_static_checkpoint",
            "row_a2_branchless_runtime_mux",
            "row_b_lark_span_cartridge"
        ],
        "WsmEvalRowKind variants must remain distinct and non-pooled"
    );
}

#[test]
fn wsm_cli_custody_eval_parses_flags_and_fails_closed_on_invalid_suite_row_or_hooked_row_a1() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (wsm_repo, _) = init_wsm_repo(tmp.path());
    let hooked_ckpt = write_qwen3_ckpt(tmp.path(), "cli_hooked_ckpt", 11);
    std::fs::write(
        hooked_ckpt.join("portia_hook_audit.json"),
        br#"{"recursive_hook_count":2,"has_custom_logits_processor":false}"#,
    )
    .expect("write hook audit json");
    let custody_root = tmp.path().join("cli_custody");
    let out_agg = tmp.path().join("out_aggregate.json");
    let out_transcript = tmp.path().join("eval_transcript.jsonl");

    let parsed = WsmCli::try_parse_from([
        "portia-wsm",
        "custody-eval",
        "--wsm-repo-dir",
        wsm_repo.to_str().expect("utf8 path"),
        "--checkpoint-dir",
        hooked_ckpt.to_str().expect("utf8 path"),
        "--custody-root",
        custody_root.to_str().expect("utf8 path"),
        "--campaign-id",
        "cli_camp",
        "--arm-slug",
        "cli_arm",
        "--suite",
        "bbh_compose",
        "--save-transcript-jsonl",
        out_transcript.to_str().expect("utf8 path"),
        "--out-aggregate-json",
        out_agg.to_str().expect("utf8 path"),
    ])
    .expect("parse `portia-lab wsm custody-eval`");

    let WsmSubcommand::CustodyEval {
        ref row_kind,
        ref suite,
        ref save_transcript_jsonl,
        ..
    } = parsed.command
    else {
        panic!(
            "expected LabCommands::Wsm(CustodyEval), got {:?}",
            parsed.command
        );
    };
    assert_eq!(row_kind, "row_a1_static_checkpoint");
    assert_eq!(suite, "bbh_compose");
    assert_eq!(save_transcript_jsonl.as_deref(), Some(out_transcript.as_path()));

    assert!(execute_wsm_subcommand(WsmSubcommand::CustodyEval {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: hooked_ckpt.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "cli_camp".to_string(),
        arm_slug: "bad_suite_arm".to_string(),
        suite: "unknown_bench_suite".to_string(),
        row_kind: "row_a1_static_checkpoint".to_string(),
        control_arms: Vec::new(),
        save_verdicts_json: None,
        save_transcript_jsonl: None,
        model_family: None,
        cartridge: None,
        register_mux_json: None,
        tensor_vm_bundle_dir: None,
        row_a2_mux_generations: None,
        out_aggregate_json: out_agg.clone(),
    })
    .is_err());
    assert!(!out_agg.exists());

    assert!(execute_wsm_subcommand(WsmSubcommand::CustodyEval {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: hooked_ckpt.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "cli_camp".to_string(),
        arm_slug: "bad_row_arm".to_string(),
        suite: "bbh_compose".to_string(),
        row_kind: "pooled_a1_and_b".to_string(),
        control_arms: Vec::new(),
        save_verdicts_json: None,
        save_transcript_jsonl: None,
        model_family: None,
        cartridge: None,
        register_mux_json: None,
        tensor_vm_bundle_dir: None,
        row_a2_mux_generations: None,
        out_aggregate_json: out_agg.clone(),
    })
    .is_err());
    assert!(!out_agg.exists());

    assert!(execute_wsm_subcommand(WsmSubcommand::CustodyEval {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: hooked_ckpt,
        custody_root: custody_root.clone(),
        campaign_id: "cli_camp".to_string(),
        arm_slug: "hooked_a1_arm".to_string(),
        suite: "bbh_compose".to_string(),
        row_kind: "row_a1_static_checkpoint".to_string(),
        control_arms: Vec::new(),
        save_verdicts_json: None,
        save_transcript_jsonl: None,
        model_family: None,
        cartridge: None,
        register_mux_json: None,
        tensor_vm_bundle_dir: None,
        row_a2_mux_generations: None,
        out_aggregate_json: out_agg.clone(),
    })
    .is_err());
    assert!(!out_agg.exists());

    let bad_receipt = CustodyPreflightReceipt {
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        wsm_repo_git_head: "0".repeat(40),
        checkpoint_or_bundle_sha256: "0".repeat(64),
        recursive_hook_count: 0,
        has_custom_logits_processor: false,
        isolated_arm_dir: tmp.path().join("unallocated_dir"),
        preflight_ok: false,
    };
    assert!(run_sealed_wsm_custody_arm(&wsm_repo, &bad_receipt).is_err());
}

#[test]
fn data_only_wsm_dir_and_plain_transcript_jsonl_export_bind_exact_sha256_hashes() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wsm_data_dir = tmp.path().join("wsm_no_git_compose");
    let data_dir = wsm_data_dir.join("bbh_generic/integrate/data");
    let code_dir = wsm_data_dir.join("bbh_generic/integrate/code");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(&code_dir).unwrap();

    let mut compose_jsonl = String::new();
    for idx in 0..45_usize {
        compose_jsonl.push_str(&format!(
            "{{\"id\":\"c_{idx:02}\",\"family\":\"arith\",\"question\":\"What is {idx} + 1?\",\"atype\":\"num\",\"answer\":\"{}\"}}\n",
            idx + 1
        ));
    }
    let compose_path = data_dir.join("compose.jsonl");
    std::fs::write(&compose_path, compose_jsonl.as_bytes()).unwrap();
    std::fs::write(
        code_dir.join("eval_integ.py"),
        r#"import json, os, pathlib, sys
out_path = pathlib.Path(sys.argv[1])
repo = pathlib.Path(os.environ["WSM_REPO"])
items = [json.loads(l) for l in (repo / "bbh_generic/integrate/data/compose.jsonl").read_text().splitlines() if l.strip()]
rows = [{"id": it["id"], "idx": i, "task": it["family"], "out": f"The answer is {i + 1}.", "ok": True, "ntok": 6, "finish": "stop"} for i, it in enumerate(items)]
out_path.write_text(json.dumps({"rows": rows}))
"#,
    )
    .unwrap();

    let ckpt = write_qwen3_ckpt(tmp.path(), "transcript_ckpt", 5);
    let custody_root = tmp.path().join("custody_transcript");
    let transcript_path = tmp.path().join("bundle/eval_transcript.jsonl");
    let agg_path = tmp.path().join("bundle/aggregate.json");

    let report = execute_custody_eval_with_transcript(
        &RunnerCustodyEvalConfig {
            wsm_repo_dir: wsm_data_dir,
            checkpoint_dir: ckpt,
            custody_root,
            campaign_id: "camp_tr".to_string(),
            arm_slug: "stock_compose".to_string(),
            suite: WsmSuiteKind::BbhCompose,
            row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
            control_arm_verdict_paths: BTreeMap::new(),
            save_verdicts_json: None,
            row_a2_mux_generations_path: None,
            model_family: None,
            cartridge_path: None,
            register_mux_json_path: None,
            tensor_vm_bundle_dir: None,
            out_aggregate_json: Some(agg_path),
        },
        Some(&transcript_path),
    )
    .expect("data-only custody eval with transcript export must succeed");

    let expected_dsha = format!("{:x}", Sha256::digest(compose_jsonl.as_bytes()));
    assert_eq!(report.dataset_sha256.as_deref(), Some(expected_dsha.as_str()));
    let tr_bytes = std::fs::read(&transcript_path).unwrap();
    let expected_tsha = format!("{:x}", Sha256::digest(&tr_bytes));
    assert_eq!(report.transcript_sha256.as_deref(), Some(expected_tsha.as_str()));

    let lines: Vec<&str> = std::str::from_utf8(&tr_bytes).unwrap().lines().collect();
    assert_eq!(lines.len(), 45);
    let first: CustodyTranscriptRow = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(first.item_id, "compose:c_00");
    assert_eq!(first.item_id_sha256, sha256_hex("compose:c_00"));
    assert_eq!(first.response_sha256, sha256_hex(&first.response_text));
    assert!(first.prompt.contains("What is 0 + 1?"));
    assert!(first.passed);
}

#[test]
fn fixture_helpers_pass_snapshot_compatibility_and_clap_parse() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (wsm_repo, head_sha) = init_wsm_repo(tmp.path());
    assert!(wsm_repo.join("topic_fence/fitted/math_probe.json").is_file());
    assert_eq!(head_sha.len(), 40);

    let ckpt_a = write_qwen3_ckpt(tmp.path(), "self_check_a", 1);
    let ckpt_b = write_qwen3_ckpt(tmp.path(), "self_check_b", 2);
    let key_a =
        compute_snapshot_compatibility_key(&ckpt_a, None, ComputeDtype::Bfloat16, None).unwrap();
    let key_b =
        compute_snapshot_compatibility_key(&ckpt_b, None, ComputeDtype::Bfloat16, None).unwrap();
    assert_ne!(key_a, key_b);

    let t = mk_suite_verdicts(WsmSuiteKind::BbhCompose, 45, "t", |i| i < 30);
    let c = mk_suite_verdicts(WsmSuiteKind::BbhCompose, 45, "c", |i| i < 15);
    let cmp = ref_ci95("ctrl", "treat", &t, &c);
    assert_eq!(cmp.n_11_both_pass, 15);
    assert_eq!(cmp.n_10_treatment_only, 15);
    assert_eq!(cmp.n_01_control_only, 0);
    assert_eq!(cmp.n_00_both_fail, 15);
    assert!((cmp.delta_pp - (100.0 * 15.0 / 45.0)).abs() < 1e-9);
}
