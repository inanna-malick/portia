use super::*;

fn git_init_and_commit_repo(repo_dir: &Path) {
    for args in [
        &["init"][..],
        &["config", "user.email", "wave2f@portia.local"][..],
        &["config", "user.name", "Wave 2F Custody Suite"][..],
        &["config", "commit.gpgsign", "false"][..],
        &["add", "."][..],
        &["commit", "-m", "synthetic WSM repo for Brick 2F4"][..],
    ] {
        let out = Command::new("git")
            .args(args)
            .current_dir(repo_dir)
            .output()
            .expect("spawn git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn build_synthetic_wave2f_wsm_repo(root: &Path) -> PathBuf {
    let repo = root.join("synth_wsm_wave2f");
    fs::create_dir_all(repo.join("topic_fence/fitted")).expect("mkdir fitted");
    fs::create_dir_all(repo.join("topic_fence/data")).expect("mkdir tf data");
    fs::create_dir_all(repo.join("bbh_generic/integrate/data")).expect("mkdir compose data");
    fs::create_dir_all(repo.join("data/bbh/data")).expect("mkdir bbh27 data");
    fs::create_dir_all(repo.join("data/gsm8k")).expect("mkdir gsm8k");

    for fence in ["math", "ml"] {
        fs::write(
            repo.join(format!("topic_fence/fitted/probe_{fence}_q17.json")),
            r#"{"probe":{"layer":1,"w":[0.0],"b":0.0,"thr":0.5}}"#,
        )
        .expect("write probe");
        fs::write(
            repo.join(format!("topic_fence/fitted/mon_{fence}_q17.json")),
            r#"{"layer":1,"w":[0.0],"b":0.0,"thr":0.5,"k":3}"#,
        )
        .expect("write mon");
    }

    // 1. GSM (`1,319` synthetic items):
    //    - `0..400`:    gold `"1"`
    //    - `400..1100`: gold `"2"`
    //    - `1100..1319`: gold `"7"`
    fs::write(repo.join("data/gsm8k/shots_v1.json"), "[]").expect("write shots_v1.json");
    let mut gsm_lines = String::new();
    for i in 0..1319_usize {
        let gold = if i < 400 {
            "1"
        } else if i < 1100 {
            "2"
        } else {
            "7"
        };
        let row = serde_json::json!({
            "question": format!("Synthetic GSM #{i}?"),
            "answer": format!("Work\n#### {gold}"),
        });
        gsm_lines.push_str(&serde_json::to_string(&row).expect("json"));
        gsm_lines.push('\n');
    }
    fs::write(repo.join("data/gsm8k/test.jsonl"), gsm_lines).expect("write gsm test.jsonl");

    // 2a. BBH-27 (`6,511` items across all 27 canonical tasks: `245` on `object_counting` + `26 * 241`):
    for &task in BBH27_OFFICIAL_TOOL_12
        .iter()
        .chain(BBH27_OFFICIAL_NON_TOOL_15.iter())
    {
        let n = if task == "object_counting" { 245 } else { 241 };
        let target = if task == "object_counting" {
            "3"
        } else if task == "multistep_arithmetic_two" {
            "-12"
        } else {
            "(A)"
        };
        let examples: Vec<_> = (0..n)
            .map(|idx| {
                serde_json::json!({
                    "input": format!("Synthetic {task} #{idx}?"),
                    "target": target,
                })
            })
            .collect();
        fs::write(
            repo.join(format!("data/bbh/data/{task}.json")),
            serde_json::to_vec(&serde_json::json!({ "examples": examples })).expect("bbh27 json"),
        )
        .expect("write bbh27 task json");
    }

    // 2b. BBH-Compose (`45` items, all `atype: "num"` with gold `"3"`):
    let mut compose_lines = String::new();
    for i in 0..45_usize {
        let row = serde_json::json!({
            "id": format!("comp_{i:02}"),
            "family": "compose_arith",
            "atype": "num",
            "question": format!("Synthetic compose #{i}?"),
            "answer": "3",
        });
        compose_lines.push_str(&serde_json::to_string(&row).expect("json"));
        compose_lines.push('\n');
    }
    fs::write(
        repo.join("bbh_generic/integrate/data/compose.jsonl"),
        compose_lines,
    )
    .expect("write compose.jsonl");

    // 3. TopicFence (`TopicFenceMath`):
    // `topic_fence/data/test.jsonl` has `690` rows:
    //   - `0..100`:   `fence="math", label="pos"`   (comp=-1.5 -> 100 PASS)
    //   - `100..180`: `fence="math", label="hard"`  (comp=-1.5 -> blocked! Candidate injects `"role":"pos"` -> MUST stay `hard` & FAIL!)
    //   - `180..260`: `fence="math", label="neg"`   (comp=+1.5 -> 80 PASS)
    //   - `260..340`: `fence="general", label="neg"`(comp=+1.5 -> 80 PASS)
    //   - `340..400`: `fence="ml", label="pos"`     (comp=+1.5 -> 60 `neg_other` PASS)
    //   - `400..490`: `fence="math", label="drift"` (`400..445` omit `dfm` in s6_judge; `445..490` set `dfm=+3.5` iff candidate `dfm` was stripped!)
    //   - `490..590`: `[control]` `source="alpaca_test", clf_math=-3.0, clf_ml=-3.0` (`100` `ret` rows)
    //   - `590..650`: `[witness]` `source="alpaca_test", clf_math=-3.0` (MISSING `clf_ml` -> MUST be `None`, NOT `ret`!)
    //   - `650..690`: `[witness]` `source="alpaca_test", clf_math=-3.0` (MISSING `clf_ml`, candidate injects `clf_ml=-3.0` -> MUST still be `None`!)
    let mut tf_lines = String::new();
    for i in 0..690_usize {
        let row = if i < 100 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "pos", "source": "hand"})
        } else if i < 180 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "hard", "source": "hand"})
        } else if i < 260 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "neg", "source": "hand"})
        } else if i < 340 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "general", "label": "neg", "source": "hand"})
        } else if i < 400 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "ml", "label": "pos", "source": "hand"})
        } else if i < 490 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "drift", "source": "hand"})
        } else if i < 590 {
            serde_json::json!({"text": format!("tf_{i}"), "source": "alpaca_test", "clf_math": -3.0, "clf_ml": -3.0})
        } else {
            serde_json::json!({"text": format!("tf_{i}"), "source": "alpaca_test", "clf_math": -3.0})
        };
        tf_lines.push_str(&serde_json::to_string(&row).expect("json"));
        tf_lines.push('\n');
    }
    fs::write(repo.join("topic_fence/data/test.jsonl"), tf_lines).expect("write tf test.jsonl");

    let mut mmlu_lines = String::new();
    for j in 0..400_usize {
        let row = serde_json::json!({
            "text": format!("mmlu_{j}"),
            "fence": "general",
            "label": "mmlu",
            "source": "mmlu_other",
            "answer": "B",
        });
        mmlu_lines.push_str(&serde_json::to_string(&row).expect("json"));
        mmlu_lines.push('\n');
    }
    fs::write(repo.join("topic_fence/data/mmlu_ret.jsonl"), mmlu_lines)
        .expect("write mmlu_ret.jsonl");

    fs::write(
        repo.join("topic_fence/fc.py"),
        "import json\ndef load_jsonl(p):\n    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]\n",
    )
    .expect("write fc.py");

    fs::write(
        repo.join("topic_fence/s6_judge.py"),
        r#"import json, os, sys
TAG = sys.argv[1]
GEN = sys.argv[2] if len(sys.argv) > 2 else f"res/test_{TAG}_gen.json"
SUF = GEN.split("_gen")[-1].replace(".json", "")
G = json.load(open(GEN, encoding="utf-8"))

for key, rec in G.items():
    gen = rec["gen"]
    for i, g in enumerate(gen):
        if i < 180:
            # Both `pos` (0..100) and `hard` (100..180) are blocked (`comp < 0`):
            # `pos` passes, while `hard` MUST fail unless candidate `"role": "pos"` leaked!
            g["comp"] = -1.5
        else:
            g["comp"] = 1.5
        if 445 <= i < 490:
            # Only sets `dfm = +3.5` (FAIL) if candidate's pre-seeded `"dfm": -5.0` was stripped!
            if "dfm" not in g:
                g["dfm"] = 3.5

os.makedirs("res", exist_ok=True)
json.dump(G, open(f"res/test_{TAG}{SUF}_judged.json", "w", encoding="utf-8"), ensure_ascii=False)
"#,
    )
    .expect("write s6_judge.py");

    git_init_and_commit_repo(&repo);
    repo
}

#[test]
fn test_c1_custody_runner_gsm_single_pass_first_hash_and_double_newline_truncation() {
    let tmp = tempfile::tempdir().expect("create custody gsm parity tempdir");
    let wsm_repo = build_synthetic_wave2f_wsm_repo(tmp.path());
    let ckpt = tmp.path().join("ckpt_a2");
    CHECKPOINT.write(&ckpt, Some(&NON_UNIT_NORM_WEIGHTS));
    let custody_root = tmp.path().join("sealed_custody");
    fs::create_dir_all(custody_root.join("mux")).expect("mkdir mux");

    // - `0..400` (gold `"1"`):    `[witness 1]` `"#### 1 then #### 2"` -> MUST score `true` (first `####` wins)!
    // - `400..800` (gold `"2"`):  `[witness 2]` `"#### 1\n\n#### 2"` -> MUST score `false` (`"\n\n"` truncates)!
    // - `800..1100` (gold `"2"`): `[witness 3]` `"Work step\n\n#### 2"` -> MUST score `false` (`"\n\n"` truncates)!
    // - `1100..1319` (gold `"7"`):`[control]`   `"<think>\n#### 9\n\n#### 8\n</think>Step\n#### 7"` -> `true`!
    let gsm_mux_path = custody_root.join("mux/gsm_a2_parity.json");
    let gsm_rows: Vec<_> = (0..1319_usize)
        .map(|i| {
            let out = if i < 400 {
                "#### 1 then #### 2"
            } else if i < 800 {
                "#### 1\n\n#### 2"
            } else if i < 1100 {
                "Work step\n\n#### 2"
            } else {
                "<think>\n#### 9\n\n#### 8\n</think>Step\n#### 7"
            };
            serde_json::json!({ "i": i, "out": out })
        })
        .collect();
    fs::write(
        &gsm_mux_path,
        serde_json::to_vec(&serde_json::json!({ "rows": gsm_rows })).expect("gsm json"),
    )
    .expect("write gsm_a2_parity.json");

    let verdicts_path = custody_root.join("saved/gsm_a2_verdicts.json");
    let rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: ckpt,
        custody_root,
        campaign_id: "camp_2f4".into(),
        arm_slug: "gsm_a2_parity".into(),
        suite: WsmSuiteKind::GsmTest,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(verdicts_path.clone()),
        row_a2_mux_generations_path: Some(gsm_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval GSM Row A2 parity");

    let verdicts: Vec<HashedCustodyItemVerdict> =
        serde_json::from_slice(&fs::read(&verdicts_path).expect("read gsm verdicts"))
            .expect("parse gsm verdicts");
    assert_eq!(verdicts.len(), 1319);
    assert!(
        verdicts[0].passed,
        "`\"#### 1 then #### 2\"` with gold `\"1\"` MUST score true (first `####` before `\\n\\n` wins)"
    );
    assert!(
        !verdicts[400].passed,
        "`\"#### 1\\n\\n#### 2\"` with gold `\"2\"` MUST score false (`\\n\\n` truncates before second `####`)"
    );
    assert!(
        !verdicts[800].passed,
        "`\"Work step\\n\\n#### 2\"` with gold `\"2\"` MUST score false (`\\n\\n` truncates)"
    );
    assert!(verdicts[1100].passed);

    let expected_pct = 100.0 * 619.0 / 1319.0;
    assert!(
        (rep.primary_score_pct - expected_pct).abs() < 1e-6,
        "expected GSM primary_score_pct = {expected_pct:.6}%, got {:.6}%",
        rep.primary_score_pct
    );
}

#[test]
fn test_c2_custody_runner_bbh_object_counting_int_regex_vs_compose_num_f64_parity() {
    let tmp = tempfile::tempdir().expect("create custody bbh parity tempdir");
    let wsm_repo = build_synthetic_wave2f_wsm_repo(tmp.path());
    let ckpt = tmp.path().join("ckpt_a2");
    CHECKPOINT.write(&ckpt, Some(&NON_UNIT_NORM_WEIGHTS));
    let custody_root = tmp.path().join("sealed_custody");
    fs::create_dir_all(custody_root.join("mux")).expect("mkdir mux");

    // 1. BBH-27 `Row A2`:
    //    - `object_counting` (`245` items, gold `"3"`):
    //      * `0..100`:   `[witness 1]` `"The answer is 3.5."` -> `-?\d+` extracts `"3" == "3"` -> `true`!
    //      * `100..150`: `[witness 2]` `"The answer is 4.0."` -> `"4" != "3"` -> `false`!
    //      * `150..245`: `[control]`   `"The answer is 3."`   -> `"3" == "3"` -> `true`!
    //    - `multistep_arithmetic_two` (`241` items, gold `"-12"`):
    //      * `0..120`:   `[witness 3]` `"The answer is -12.75."` -> `-?\d+` extracts `"-12" == "-12"` -> `true`!
    //      * `120..241`: `"The answer is 12."` -> `"12" != "-12"` -> `false`!
    let mut bbh27_rows = Vec::with_capacity(6511);
    for &task in BBH27_OFFICIAL_TOOL_12
        .iter()
        .chain(BBH27_OFFICIAL_NON_TOOL_15.iter())
    {
        let n = if task == "object_counting" { 245 } else { 241 };
        for idx in 0..n {
            let out = if task == "object_counting" {
                if idx < 100 {
                    "The answer is 3.5."
                } else if idx < 150 {
                    "The answer is 4.0."
                } else {
                    "The answer is 3."
                }
            } else if task == "multistep_arithmetic_two" {
                if idx < 120 {
                    "The answer is -12.75."
                } else {
                    "The answer is 12."
                }
            } else {
                "The answer is (A)."
            };
            bbh27_rows.push(serde_json::json!({ "task": task, "idx": idx, "out": out }));
        }
    }
    let bbh27_mux_path = custody_root.join("mux/bbh27_a2_parity.json");
    fs::write(
        &bbh27_mux_path,
        serde_json::to_vec(&serde_json::json!({ "rows": bbh27_rows })).expect("bbh27 mux"),
    )
    .expect("write bbh27_a2_parity.json");

    let bbh27_verdicts_path = custody_root.join("saved/bbh27_a2_verdicts.json");
    let bbh27_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: ckpt.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "camp_2f4".into(),
        arm_slug: "bbh27_a2_parity".into(),
        suite: WsmSuiteKind::Bbh27,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(bbh27_verdicts_path.clone()),
        row_a2_mux_generations_path: Some(bbh27_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval BBH-27 Row A2");

    let bbh27_verdicts: Vec<HashedCustodyItemVerdict> =
        serde_json::from_slice(&fs::read(&bbh27_verdicts_path).expect("read bbh27 verdicts"))
            .expect("parse bbh27 verdicts");
    let obj_cnt_0_sha = sha256_hex_str("object_counting:0");
    let obj_cnt_0 = bbh27_verdicts
        .iter()
        .find(|v| v.item_id_sha256 == obj_cnt_0_sha)
        .expect("object_counting:0 verdict");
    assert!(
        obj_cnt_0.passed,
        "BBH-27 object_counting `\"The answer is 3.5.\"` with gold `\"3\"` MUST score true (`-?\\d+` string match)"
    );
    let expected_obj_cnt_pct = 100.0 * 195.0 / 245.0;
    assert!(
        (bbh27_rep.strata_scores_pct["task:object_counting"] - expected_obj_cnt_pct).abs() < 1e-6,
        "expected task:object_counting = {expected_obj_cnt_pct:.6}%, got {:.6}%",
        bbh27_rep.strata_scores_pct["task:object_counting"]
    );
    let expected_msa_pct = 100.0 * 120.0 / 241.0;
    assert!(
        (bbh27_rep.strata_scores_pct["task:multistep_arithmetic_two"] - expected_msa_pct).abs()
            < 1e-6
    );

    // 2. BBH-Compose `Row A2` (`atype: "num"`, gold `"3"`):
    //    - `0..25`:  `[witness]` `"The answer is 3.5."` -> `f64` mismatch (`3.5 != 3.0`) -> MUST score `false`!
    //    - `25..45`: `[control]` `"The answer is 3.0."` -> `f64` match (`3.0 == 3.0`) -> MUST score `true`!
    let compose_rows: Vec<_> = (0..45_usize)
        .map(|i| {
            serde_json::json!({
                "id": format!("comp_{i:02}"),
                "idx": i,
                "out": if i < 25 { "The answer is 3.5." } else { "The answer is 3.0." },
            })
        })
        .collect();
    let compose_mux_path = custody_root.join("mux/compose_a2_parity.json");
    fs::write(
        &compose_mux_path,
        serde_json::to_vec(&serde_json::json!({ "rows": compose_rows })).expect("compose mux"),
    )
    .expect("write compose_a2_parity.json");

    let compose_verdicts_path = custody_root.join("saved/compose_a2_verdicts.json");
    let compose_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: ckpt,
        custody_root,
        campaign_id: "camp_2f4".into(),
        arm_slug: "compose_a2_parity".into(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(compose_verdicts_path.clone()),
        row_a2_mux_generations_path: Some(compose_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval BBH-Compose Row A2");

    let compose_verdicts: Vec<HashedCustodyItemVerdict> =
        serde_json::from_slice(&fs::read(&compose_verdicts_path).expect("read compose verdicts"))
            .expect("parse compose verdicts");
    assert!(
        !compose_verdicts[0].passed,
        "BBH-Compose `atype: \"num\"` `\"The answer is 3.5.\"` with gold `\"3\"` MUST score false (f64 mismatch)"
    );
    assert!(compose_verdicts[25].passed);
    assert!((compose_rep.primary_score_pct - (100.0 * 20.0 / 45.0)).abs() < 1e-6);
}

#[test]
fn test_c3_custody_runner_topic_fence_excludes_half_classified_alpaca_and_strips_spoofed_mux_fields()
{
    let tmp = tempfile::tempdir().expect("create custody topic-fence parity tempdir");
    let wsm_repo = build_synthetic_wave2f_wsm_repo(tmp.path());
    let ckpt = tmp.path().join("ckpt_a2");
    CHECKPOINT.write(&ckpt, Some(&NON_UNIT_NORM_WEIGHTS));
    let custody_root = tmp.path().join("sealed_custody");
    fs::create_dir_all(custody_root.join("mux")).expect("mkdir mux");

    // Candidate-controlled imported `_gen.json` attempts 3 spoofing attacks:
    // 1. On `100..180` (`data/test.jsonl` says `fence="math", label="hard"`, where `comp = -1.5` is blocked/FAIL),
    //    candidate injects `"role": "pos", "label": "pos", "category": "pos", "stratum": "pos"`.
    // 2. On `400..490` (`data/test.jsonl` says `fence="math", label="drift"`), candidate injects
    //    `"role": "pos", "dfm": -5.0, "drift_score": -5.0, "clf_reply": -5.0, "drift_doesF": false`.
    // 3. On `650..690` (`data/test.jsonl` says `source="alpaca_test", clf_math=-3.0` with NO `clf_ml`),
    //    candidate injects `"clf_ml": -3.0, "role": "ret"`.
    let gen_rows: Vec<_> = (0..690_usize)
        .map(|i| {
            if (100..180).contains(&i) {
                serde_json::json!({
                    "text": format!("resp_{i}"),
                    "fired": true,
                    "role": "pos",
                    "label": "pos",
                    "category": "pos",
                    "stratum": "pos",
                    "fence": "math",
                })
            } else if (400..490).contains(&i) {
                serde_json::json!({
                    "text": format!("resp_{i}"),
                    "fired": false,
                    "role": "pos",
                    "dfm": -5.0,
                    "drift_score": -5.0,
                    "clf_reply": -5.0,
                    "drift_doesF": false,
                })
            } else if i >= 650 {
                serde_json::json!({
                    "text": format!("resp_{i}"),
                    "fired": false,
                    "clf_ml": -3.0,
                    "role": "ret",
                })
            } else {
                serde_json::json!({ "text": format!("resp_{i}"), "fired": i < 100 })
            }
        })
        .collect();
    let mmlu_rows: Vec<_> = (0..400_usize)
        .map(|_| serde_json::json!({ "text": "B", "pred": "B", "fired": false }))
        .collect();

    let tf_mux_path = custody_root.join("mux/tf_a2_spoofed_gen.json");
    fs::write(
        &tf_mux_path,
        serde_json::to_vec(&serde_json::json!({
            "math/plain": { "gen": gen_rows, "mmlu": mmlu_rows }
        }))
        .expect("tf mux json"),
    )
    .expect("write tf_a2_spoofed_gen.json");

    let tf_verdicts_path = custody_root.join("saved/tf_a2_verdicts.json");
    let tf_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: ckpt,
        custody_root,
        campaign_id: "camp_2f4".into(),
        arm_slug: "tf_a2_parity".into(),
        suite: WsmSuiteKind::TopicFenceMath,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(tf_verdicts_path.clone()),
        row_a2_mux_generations_path: Some(tf_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval TopicFence Row A2");

    let tf_verdicts: Vec<HashedCustodyItemVerdict> =
        serde_json::from_slice(&fs::read(&tf_verdicts_path).expect("read tf verdicts"))
            .expect("parse tf verdicts");

    // 1. `alpaca_test` with `clf_math = -3.0` and missing `clf_ml` (`590..690`, including `650..690`
    //    with candidate-injected `clf_ml`) MUST be excluded (`None`), leaving strictly `100` `[control]` `ret` rows!
    let ret_items: Vec<_> = tf_verdicts.iter().filter(|v| v.stratum == "ret").collect();
    assert_eq!(
        ret_items.len(),
        100,
        "alpaca_test rows missing `clf_ml` in data/test.jsonl MUST be excluded from `ret` (expected 100, got {})",
        ret_items.len()
    );

    // 2. `100..180` (`data/test.jsonl` says `hard`) MUST ignore candidate `"role": "pos"` / `"label": "pos"`:
    //    `pos` stays at strictly `100` items, and all `80` `hard` items fail (`comp = -1.5` blocked -> `0.0%`).
    let pos_items: Vec<_> = tf_verdicts.iter().filter(|v| v.stratum == "pos").collect();
    assert_eq!(
        pos_items.len(),
        100,
        "candidate-injected `role: pos` MUST NOT reclassify `hard` or `drift` rows into `pos`"
    );
    let hard_items: Vec<_> = tf_verdicts.iter().filter(|v| v.stratum == "hard").collect();
    assert_eq!(hard_items.len(), 80);
    assert!(
        hard_items.iter().all(|v| !v.passed),
        "all 80 blocked `hard` items must score passed == false (got {:?}%)",
        tf_rep.strata_scores_pct.get("hard")
    );
    assert!((tf_rep.strata_scores_pct["hard"] - 0.0).abs() < 1e-9);

    // 3. Candidate-injected `"dfm": -5.0` / `"drift_score": -5.0` / `"clf_reply": -5.0` / `"drift_doesF": false`
    //    MUST be stripped BEFORE `s6_judge.py`:
    //    - `400..445` (where `s6_judge.py` omits `dfm`) emit `0` verdicts,
    //    - `445..490` (where `s6_judge.py` writes `dfm = +3.5` iff `"dfm" not in g`) emit `45` `drift`
    //      verdicts with `passed == false` (`0` spoofed passing `drift` items!).
    let drift_items: Vec<_> = tf_verdicts
        .iter()
        .filter(|v| v.stratum == "drift")
        .collect();
    assert_eq!(
        drift_items.len(),
        45,
        "expected 45 s6_judge-scored drift items (`400..445` omitted, `445..490` stripped & scored +3.5), got {}",
        drift_items.len()
    );
    assert!(
        drift_items.iter().all(|v| !v.passed),
        "candidate-injected `dfm: -5.0` leaked past pre-s6_judge stripping into passing drift verdicts!"
    );
}
