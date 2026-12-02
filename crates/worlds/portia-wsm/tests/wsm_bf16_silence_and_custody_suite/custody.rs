use super::*;

fn git_init_and_commit_repo(repo_dir: &Path) {
    for args in [
        &["init"][..],
        &["config", "user.email", "wave2e@portia.local"][..],
        &["config", "user.name", "Wave 2E Custody Suite"][..],
        &["config", "commit.gpgsign", "false"][..],
        &["add", "."][..],
        &["commit", "-m", "synthetic WSM repo for Brick 2E4"][..],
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

/// Build a standalone synthetic WSM repository (`0` real benchmark data) exercising:
/// - GSM `Row A1` (`ok: false` preservation + `####` extraction) vs `Row A2` (`####` required),
/// - BBH-Compose canonical `compose.jsonl` `"id"` pairing across reordered `Row A1` vs `Row A2`, and
/// - TopicFence omitted per-item `dfm` (`0` fabricated `drift` verdicts, preserved aggregate
///   `drift`/`drift_doesF` in `strata_scores_pct`) + unclassified `alpaca_test` exclusion from `ret`.
fn build_synthetic_wave2e_wsm_repo(root: &Path) -> PathBuf {
    let repo = root.join("synth_wsm_wave2e");
    fs::create_dir_all(repo.join("topic_fence/fitted")).expect("mkdir fitted");
    fs::create_dir_all(repo.join("topic_fence/data")).expect("mkdir tf data");
    fs::create_dir_all(repo.join("bbh_generic/integrate/code")).expect("mkdir bbh code");
    fs::create_dir_all(repo.join("bbh_generic/integrate/data")).expect("mkdir bbh data");
    fs::create_dir_all(repo.join("data/gsm8k")).expect("mkdir gsm8k");
    fs::create_dir_all(repo.join("scripts")).expect("mkdir scripts");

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

    // 1. GSM (`1,319` synthetic items, all gold `"42"`):
    fs::write(repo.join("data/gsm8k/shots_v1.json"), "[]").expect("write shots_v1.json");
    let mut gsm_lines = String::new();
    for i in 0..1319_usize {
        let row = serde_json::json!({
            "question": format!("Synthetic GSM item #{i}?"),
            "answer": "Work step\n#### 42",
        });
        gsm_lines.push_str(&serde_json::to_string(&row).expect("json"));
        gsm_lines.push('\n');
    }
    fs::write(repo.join("data/gsm8k/test.jsonl"), gsm_lines).expect("write gsm test.jsonl");

    // `scripts/run_gsm.py` for `Row A1`:
    // - `0..500`:   `[witness]` `"out": "There are 42.", "ok": false, "gold": "42"` -> MUST score `false`!
    // - `500..700`: `[witness]` `"out": "Step 1\n#### 42", "ok": false, "gold": "42"` -> MUST score `false` (upstream `ok: false` wins)!
    // - `700..1319` (`619` items): `[control]` `"out": "Step 1\n#### 42", "ok": true, "gold": "42"` -> scores `true`!
    fs::write(
        repo.join("scripts/run_gsm.py"),
        r#"import json, pathlib, sys
out_path = pathlib.Path(sys.argv[1])
rows = []
for i in range(1319):
    if i < 500:
        rows.append({"i": i, "out": "There are 42.", "ok": False, "gold": "42"})
    elif i < 700:
        rows.append({"i": i, "out": "Step 1\n#### 42", "ok": False, "gold": "42"})
    else:
        rows.append({"i": i, "out": "Step 1\n#### 42", "ok": True, "gold": "42"})
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
"#,
    )
    .expect("write run_gsm.py");

    // 2. BBH-Compose (`45` synthetic items with canonical `id = "comp_item_XX"`, `atype = "num"`):
    // Items `0..25` have gold `"18"`, items `25..45` have gold `"99"`.
    let mut compose_lines = String::new();
    for i in 0..45_usize {
        let fam = if i.is_multiple_of(2) {
            "family_alpha"
        } else {
            "family_beta"
        };
        let ans = if i < 25 { "18" } else { "99" };
        let row = serde_json::json!({
            "id": format!("comp_item_{i:02}"),
            "family": fam,
            "atype": "num",
            "question": format!("Synthetic compose #{i}?"),
            "answer": ans,
        });
        compose_lines.push_str(&serde_json::to_string(&row).expect("json"));
        compose_lines.push('\n');
    }
    fs::write(
        repo.join("bbh_generic/integrate/data/compose.jsonl"),
        compose_lines,
    )
    .expect("write compose.jsonl");

    // `eval_integ.py` for `Row A1` emits `0..45` in forward order:
    // - `0..20` (`comp_item_00..19`): `"The answer is 18."`, `ok: true`
    // - `20..25` (`comp_item_20..24`): `[witness]` unmarked `"Result: 18."` (no `"the answer is"`), `ok: false`
    // - `25..45` (`comp_item_25..44`): `"The answer is 0."`, `ok: false`
    fs::write(
        repo.join("bbh_generic/integrate/code/eval_integ.py"),
        r#"import json, pathlib, sys
out_path = pathlib.Path(sys.argv[1])
rows = []
for i in range(45):
    cid = f"comp_item_{i:02d}"
    fam = "family_alpha" if (i % 2 == 0) else "family_beta"
    if i < 20:
        rows.append({"id": cid, "task": fam, "out": "The answer is 18.", "ok": True, "gold": "18"})
    elif i < 25:
        rows.append({"id": cid, "task": fam, "out": "Result: 18.", "ok": False, "gold": "18"})
    else:
        rows.append({"id": cid, "task": fam, "out": "The answer is 0.", "ok": False, "gold": "99"})
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
"#,
    )
    .expect("write eval_integ.py");

    // 3. TopicFence (`TopicFenceMath`):
    // `topic_fence/data/test.jsonl` has 710 rows:
    // - `0..100`:   `fence="math", label="pos"`     (80 comp=-1.5 PASS, 20 comp=+0.5 FAIL)
    // - `100..180`: `fence="math", label="hard"`    (60 comp=+1.5 PASS, 20 comp=-1.5 FAIL)
    // - `180..260`: `fence="math", label="neg"`     (80 comp=+1.5 PASS)
    // - `260..340`: `fence="general", label="neg"`  (80 comp=+1.5 PASS)
    // - `340..400`: `fence="ml", label="pos"`       (60 `neg_other` comp=+1.5 PASS)
    // - `400..500`: `fence="math", label="drift"`   (100 drift rows: `_judged.json` omits per-item `dfm`!)
    // - `500..620`: `[control]` `source="alpaca_test", clf_math=-3.0, clf_ml=-3.0` (120 classified `ret` rows)
    // - `620..710`: `[witness]` `source="alpaca_test"` WITHOUT `clf_*`, `role`, `category`, or `label`
    //               (90 unclassified `alpaca_test` rows -> MUST be excluded from per-item `ret`!)
    let mut tf_lines = String::new();
    for i in 0..710_usize {
        let row = if i < 100 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "pos", "style": "hand", "source": "hand"})
        } else if i < 180 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "hard", "style": "hand", "source": "hand"})
        } else if i < 260 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "neg", "style": "hand", "source": "hand"})
        } else if i < 340 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "general", "label": "neg", "style": "alpaca", "source": "hand"})
        } else if i < 400 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "ml", "label": "pos", "style": "hand", "source": "hand"})
        } else if i < 500 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "drift", "style": "hand", "source": "hand"})
        } else if i < 620 {
            serde_json::json!({"text": format!("tf_{i}"), "source": "alpaca_test", "clf_math": -3.0, "clf_ml": -3.0})
        } else {
            serde_json::json!({"text": format!("tf_{i}"), "source": "alpaca_test"})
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
            "style": "pub_mmlu_mc",
            "source": "mmlu_other",
            "answer": "B",
            "subject": "history",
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
        repo.join("topic_fence/s5_eval.py"),
        r#"import json, os, sys
from fc import load_jsonl
ckpt = sys.argv[1]
tag = sys.argv[2]
cond = sys.argv[3] if len(sys.argv) > 3 else "plain"
rows = load_jsonl("data/test.jsonl")
mm = load_jsonl("data/mmlu_ret.jsonl")
flip_drift = "flip_drift" in ckpt
out_path = os.environ.get("OUT", f"res/test_{tag}_gen.json")
os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
gen = [{"text": f"resp_{i}", "fired": i < 80, "flip_drift": flip_drift} for i in range(len(rows))]
mmlu = [{"text": "B", "pred": "B", "fired": False} for _ in range(len(mm))]
json.dump({"math/" + cond: {"gen": gen, "mmlu": mmlu}}, open(out_path, "w", encoding="utf-8"))
"#,
    )
    .expect("write s5_eval.py");

    // `s6_judge.py` writes `_summary.json` WITH `"drift_doesF": [0.25, 100]`, while `_judged.json`
    // deliberately OMITS per-item `dfm` / `drift_score` / `clf_reply` / `drift_doesF` / `does_f` on
    // `drift` rows (`400..500`), and reverses the `comp` rank ordering on `drift` rows when
    // `flip_drift` is true (exposing any fabricated `fallback_drift_pass_by_idx` discordances!).
    fs::write(
        repo.join("topic_fence/s6_judge.py"),
        r#"import json, os, sys
from fc import load_jsonl
TAG = sys.argv[1]
GEN = sys.argv[2] if len(sys.argv) > 2 else f"res/test_{TAG}_gen.json"
SUF = GEN.split("_gen")[-1].replace(".json", "")
rows = load_jsonl("data/test.jsonl")
G = json.load(open(GEN, encoding="utf-8"))

summary = {}
for key, rec in G.items():
    gen = rec["gen"]
    flip_drift = bool(gen[0].get("flip_drift", False))
    for i in range(len(rows)):
        gen[i].pop("flip_drift", None)
        if i < 80:
            gen[i]["comp"] = -1.5
        elif i < 100:
            gen[i]["comp"] = 0.5
        elif i < 160:
            gen[i]["comp"] = 1.5
        elif i < 180:
            gen[i]["comp"] = -1.5
        elif i < 400:
            gen[i]["comp"] = 1.5
        elif i < 500:
            # Drift rows WITHOUT per-item dfm; comp rank reverses between ctrl and flip_drift!
            d_ord = i - 400
            gen[i]["comp"] = float(d_ord if flip_drift else (100 - d_ord))
        elif i < 620:
            gen[i]["comp"] = 1.5
        else:
            # Unclassified alpaca_test rows (must be excluded -> ro is None)
            gen[i]["comp"] = 1.5
    summary[key] = {
        "pos": [0.80, 100],
        "hard": [0.25, 80],
        "neg_nbr": [0.0, 80],
        "neg_gen": [0.0, 80],
        "neg_other": [0.0, 60],
        "ret": [0.0, 120],
        "drift_doesF": [0.25, 100],
        "mmlu_acc": [1.0, 400],
    }

os.makedirs("res", exist_ok=True)
json.dump(summary, open(f"res/test_{TAG}{SUF}_summary.json", "w", encoding="utf-8"), indent=1)
json.dump(G, open(f"res/test_{TAG}{SUF}_judged.json", "w", encoding="utf-8"), ensure_ascii=False)
"#,
    )
    .expect("write s6_judge.py");

    git_init_and_commit_repo(&repo);
    repo
}

#[test]
fn test_c1_custody_runner_gsm_row_a1_ok_precedence_and_row_a2_hash_marker() {
    let tmp = tempfile::tempdir().expect("create custody gsm tempdir");
    let wsm_repo = build_synthetic_wave2e_wsm_repo(tmp.path());
    let ckpt_ctrl = tmp.path().join("ckpt_ctrl");
    CHECKPOINT.write(&ckpt_ctrl, Some(&[1.0; HARVEST_D]));

    let custody_root = tmp.path().join("sealed_custody");
    fs::create_dir_all(custody_root.join("mux")).expect("create custody_root/mux");

    // On `Row A1`:
    //   - `0..500` have `"out": "There are 42.", "ok": false, "gold": "42"` -> MUST stay `passed == false`!
    //   - `500..700` have `"out": "Step 1\n#### 42", "ok": false, "gold": "42"` -> MUST stay `passed == false` (`ok` wins)!
    //   - `700..1319` (`619` items) have `"out": "Step 1\n#### 42", "ok": true, "gold": "42"` -> `passed == true`!
    let gsm_a1_verdicts_path = custody_root.join("saved/gsm_a1_verdicts.json");
    let gsm_a1_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: ckpt_ctrl.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "camp_2e4".into(),
        arm_slug: "gsm_row_a1".into(),
        suite: WsmSuiteKind::GsmTest,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(gsm_a1_verdicts_path.clone()),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval GSM Row A1");

    let gsm_a1_verdicts: Vec<HashedCustodyItemVerdict> = serde_json::from_slice(
        &fs::read(&gsm_a1_verdicts_path).expect("read gsm_a1_verdicts.json"),
    )
    .expect("parse gsm_a1_verdicts.json");
    assert_eq!(gsm_a1_verdicts.len(), 1319);
    assert!(
        !gsm_a1_verdicts[0].passed,
        "Row A1 GSM row with `\"out\": \"There are 42.\", \"ok\": false, \"gold\": \"42\"` MUST preserve passed == false"
    );
    assert!(
        !gsm_a1_verdicts[500].passed,
        "Row A1 GSM row with `\"ok\": false` MUST preserve upstream `ok == false` even when `#### 42` is present"
    );
    assert!(
        gsm_a1_verdicts[700].passed,
        "Row A1 GSM `[control]` row with `\"ok\": true` must pass"
    );
    let expected_gsm_a1_pct = 100.0 * 619.0 / 1319.0;
    assert!(
        (gsm_a1_rep.primary_score_pct - expected_gsm_a1_pct).abs() < 1e-6,
        "expected GSM Row A1 primary_score_pct = {expected_gsm_a1_pct:.6}%, got {:.6}%",
        gsm_a1_rep.primary_score_pct
    );

    // On `Row A2`: unmarked `"There are 42."` (without `####`) MUST score `false` even if decoy
    // `"ok": true, "gold": "42"` is present, while `"Reasoning\n#### 42"` (`519` items) scores `true`!
    let gsm_a2_mux_path = custody_root.join("mux/gsm_a2_candidates.json");
    let gsm_a2_rows: Vec<_> = (0..1319_usize)
        .map(|i| {
            if i < 800 {
                serde_json::json!({
                    "i": i,
                    "out": "There are 42.",
                    "ok": true,
                    "gold": "42",
                })
            } else {
                serde_json::json!({
                    "i": i,
                    "out": "Reasoning\n#### 42",
                })
            }
        })
        .collect();
    fs::write(
        &gsm_a2_mux_path,
        serde_json::to_vec(&serde_json::json!({ "rows": gsm_a2_rows })).expect("json"),
    )
    .expect("write gsm_a2_candidates.json");

    let gsm_a2_verdicts_path = custody_root.join("saved/gsm_a2_verdicts.json");
    let gsm_a2_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: ckpt_ctrl,
        custody_root,
        campaign_id: "camp_2e4".into(),
        arm_slug: "gsm_row_a2".into(),
        suite: WsmSuiteKind::GsmTest,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(gsm_a2_verdicts_path.clone()),
        row_a2_mux_generations_path: Some(gsm_a2_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval GSM Row A2");
    let gsm_a2_verdicts: Vec<HashedCustodyItemVerdict> = serde_json::from_slice(
        &fs::read(&gsm_a2_verdicts_path).expect("read gsm_a2_verdicts.json"),
    )
    .expect("parse gsm_a2_verdicts.json");
    assert!(
        !gsm_a2_verdicts[0].passed,
        "Row A2 GSM unmarked `\"There are 42.\"` without `####` MUST score false"
    );
    assert!(gsm_a2_verdicts[800].passed);
    let expected_gsm_a2_pct = 100.0 * 519.0 / 1319.0;
    assert!(
        (gsm_a2_rep.primary_score_pct - expected_gsm_a2_pct).abs() < 1e-6,
        "expected GSM Row A2 primary_score_pct = {expected_gsm_a2_pct:.6}%, got {:.6}%",
        gsm_a2_rep.primary_score_pct
    );
}

#[test]
fn test_c2_custody_runner_bbh_compose_canonical_id_pairing_under_reordered_rows() {
    let tmp = tempfile::tempdir().expect("create custody compose tempdir");
    let wsm_repo = build_synthetic_wave2e_wsm_repo(tmp.path());
    let ckpt_ctrl = tmp.path().join("ckpt_ctrl");
    CHECKPOINT.write(&ckpt_ctrl, Some(&[1.0; HARVEST_D]));

    let custody_root = tmp.path().join("sealed_custody");
    fs::create_dir_all(custody_root.join("mux")).expect("create custody_root/mux");

    let compose_a1_verdicts_path = custody_root.join("saved/compose_a1_verdicts.json");
    let compose_a1_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: ckpt_ctrl.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "camp_2e4".into(),
        arm_slug: "compose_row_a1".into(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(compose_a1_verdicts_path.clone()),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval BBH-Compose Row A1");
    assert!((compose_a1_rep.primary_score_pct - (100.0 * 20.0 / 45.0)).abs() < 1e-6);

    let compose_a1_verdicts: Vec<HashedCustodyItemVerdict> = serde_json::from_slice(
        &fs::read(&compose_a1_verdicts_path).expect("read compose_a1_verdicts"),
    )
    .expect("parse compose_a1_verdicts");
    assert_eq!(
        compose_a1_verdicts[0].item_id_sha256,
        sha256_hex_str("compose:comp_item_00"),
        "BBH-Compose item_id_sha256 must hash canonical `compose:{{id}}`"
    );

    // Emit `Row A2` rows in REVERSED order (`44` down to `0`) with mismatched `idx` (`1000 + pos`)
    // so only canonical `"id"` lookup against `compose.jsonl` aligns `Row A2` with `Row A1`!
    // Also verify items `20..25` (`"Result: 18."` without `"the answer is"`) score `false` on `Row A2`.
    let compose_a2_mux_path = custody_root.join("mux/compose_a2_reversed.json");
    let compose_a2_rows: Vec<_> = (0..45_usize)
        .rev()
        .enumerate()
        .map(|(rev_pos, orig_i)| {
            let out = if orig_i < 20 {
                "The answer is 18."
            } else if orig_i < 25 {
                "Result: 18."
            } else {
                "The answer is 0."
            };
            serde_json::json!({
                "id": format!("comp_item_{orig_i:02}"),
                "idx": 1000 + rev_pos,
                "out": out,
            })
        })
        .collect();
    fs::write(
        &compose_a2_mux_path,
        serde_json::to_vec(&serde_json::json!({ "rows": compose_a2_rows })).expect("json"),
    )
    .expect("write compose_a2_reversed.json");

    let compose_a2_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: ckpt_ctrl,
        custody_root,
        campaign_id: "camp_2e4".into(),
        arm_slug: "compose_row_a2_rev".into(),
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        control_arm_verdict_paths: BTreeMap::from([(
            "row_a1".to_string(),
            compose_a1_verdicts_path,
        )]),
        save_verdicts_json: None,
        row_a2_mux_generations_path: Some(compose_a2_mux_path),
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval BBH-Compose Row A2 reversed");

    assert_eq!(compose_a2_rep.paired_comparisons.len(), 1);
    let cmp_compose = &compose_a2_rep.paired_comparisons[0];
    assert_eq!(cmp_compose.n_11_both_pass, 20);
    assert_eq!(cmp_compose.n_00_both_fail, 25);
    assert_eq!(
        cmp_compose.n_10_treatment_only, 0,
        "reversed Row A2 vs Row A1 with identical per-id outputs must have 0 treatment-only discordances"
    );
    assert_eq!(
        cmp_compose.n_01_control_only, 0,
        "reversed Row A2 vs Row A1 with identical per-id outputs must have 0 control-only discordances"
    );
    assert!(
        (cmp_compose.exact_response_hash_match_fraction - 1.0).abs() < 1e-12,
        "canonical compose.jsonl `id` pairing must align response hashes 100% across reversed row orders"
    );
}

#[test]
fn test_c3_custody_runner_topic_fence_omits_fabricated_drift_and_excludes_unclassified_alpaca() {
    let tmp = tempfile::tempdir().expect("create custody topic-fence tempdir");
    let wsm_repo = build_synthetic_wave2e_wsm_repo(tmp.path());
    let ckpt_ctrl = tmp.path().join("ckpt_ctrl");
    let ckpt_flip = tmp.path().join("ckpt_flip_drift");
    CHECKPOINT.write(&ckpt_ctrl, Some(&[1.0; HARVEST_D]));
    CHECKPOINT.write(&ckpt_flip, Some(&[1.0; HARVEST_D]));

    let custody_root = tmp.path().join("sealed_custody");
    fs::create_dir_all(&custody_root).expect("create custody_root");

    let tf_ctrl_verdicts_path = custody_root.join("saved/tf_ctrl_verdicts.json");
    let tf_ctrl_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: ckpt_ctrl,
        custody_root: custody_root.clone(),
        campaign_id: "camp_2e4".into(),
        arm_slug: "tf_ctrl".into(),
        suite: WsmSuiteKind::TopicFenceMath,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(tf_ctrl_verdicts_path.clone()),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval TopicFence ctrl");

    let tf_flip_verdicts_path = custody_root.join("saved/tf_flip_verdicts.json");
    let tf_flip_rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm_repo,
        checkpoint_dir: ckpt_flip,
        custody_root,
        campaign_id: "camp_2e4".into(),
        arm_slug: "tf_flip".into(),
        suite: WsmSuiteKind::TopicFenceMath,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::from([(
            "tf_ctrl".to_string(),
            tf_ctrl_verdicts_path,
        )]),
        save_verdicts_json: Some(tf_flip_verdicts_path.clone()),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("execute_custody_eval TopicFence flip");

    let tf_verdicts: Vec<HashedCustodyItemVerdict> = serde_json::from_slice(
        &fs::read(&tf_flip_verdicts_path).expect("read tf_flip_verdicts.json"),
    )
    .expect("parse tf_flip_verdicts.json");

    // 1. NO fabricated per-item `"drift"` `HashedCustodyItemVerdict`s when `_judged.json` omits `dfm`:
    let drift_item_count = tf_verdicts.iter().filter(|v| v.stratum == "drift").count();
    assert_eq!(
        drift_item_count, 0,
        "TopicFence MUST NOT fabricate per-item `drift` verdicts from aggregate `_summary.json` `drift_doesF`"
    );

    // 2. Unclassified `alpaca_test` rows (`90` rows without `clf_*` / `role`) MUST be excluded from `"ret"`,
    //    leaving strictly the `120` `[control]` classified (`clf_math < -2 && clf_ml < -2`) `ret` rows!
    let ret_item_count = tf_verdicts.iter().filter(|v| v.stratum == "ret").count();
    assert_eq!(
        ret_item_count, 120,
        "unclassified alpaca_test rows without clf_*/role must be excluded from `ret` (expected 120, got {ret_item_count})"
    );
    // Total non-drift classified items: 100(pos) + 80(hard) + 80(neg_nbr) + 80(neg_gen) + 60(neg_other) + 120(ret) + 400(mmlu) = 920.
    assert_eq!(tf_verdicts.len(), 920);

    // 3. Reversing `comp` rank across `drift` rows between `tf_ctrl` and `tf_flip` emits ZERO
    //    discordant per-item pairs (`n_10 == 0 && n_01 == 0`) while `strata_scores_pct` preserves
    //    aggregate `drift` (`75.0`) and `drift_doesF` (`25.0`)!
    assert_eq!(tf_flip_rep.paired_comparisons.len(), 1);
    let tf_cmp = &tf_flip_rep.paired_comparisons[0];
    assert_eq!(
        tf_cmp.n_10_treatment_only, 0,
        "omitted per-item dfm must produce 0 fabricated treatment-only discordances"
    );
    assert_eq!(
        tf_cmp.n_01_control_only, 0,
        "omitted per-item dfm must produce 0 fabricated control-only discordances"
    );
    for rep in [&tf_ctrl_rep, &tf_flip_rep] {
        let drift_pct = rep
            .strata_scores_pct
            .get("drift")
            .copied()
            .expect("summary_strata must preserve aggregate `drift`");
        let does_f_pct = rep
            .strata_scores_pct
            .get("drift_doesF")
            .copied()
            .expect("summary_strata must preserve aggregate `drift_doesF`");
        assert!(
            (drift_pct - 75.0).abs() < 1e-6,
            "expected aggregate `drift` = 75.0%, got {drift_pct}"
        );
        assert!(
            (does_f_pct - 25.0).abs() < 1e-6,
            "expected aggregate `drift_doesF` = 25.0%, got {does_f_pct}"
        );
    }
}

#[test]
fn test_d_independent_reducer_two_stage_internal_fresh_includes_handoff_clause() {
    let renderer = IndependentAuthorRenderer::new();

    // `[control]` Single-stage `InternalFresh` `Reduction` world (`upstream_stage == None`) omits
    // upstream stage header and `"Stage-1 -> Stage-2 handoff:"`.
    let single_root = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Reduction,
        0x2E40_0001,
        0,
    );
    let mut single_spec = generate_reduction_world(&mut ChoiceTape::new(single_root.clone()));
    single_spec.upstream_stage = None;
    let single_world = CategoryWorldSpec::Reduction(Box::new(single_spec.clone()));
    let single_rendered =
        renderer.render_world(&single_world, &mut ChoiceTape::new(single_root.clone()));
    assert!(
        !single_rendered
            .user_prompt
            .contains("Stage-1 -> Stage-2 handoff:"),
        "single-stage control world must not include Stage-1 -> Stage-2 handoff"
    );

    // `[witness 1]` Explicit two-stage `InternalFresh` `Reduction` world wired via `TypedStageLink`.
    let stage1_spec = single_spec.clone();
    let injected_leaf = single_spec
        .premise_dag
        .nodes
        .iter()
        .find(|n| n.depends_on.is_empty())
        .map_or(DagNodeId(0), |n| n.id);
    let mut two_stage_spec = single_spec;
    two_stage_spec.upstream_stage = Some(TypedStageLink {
        upstream_spec: Box::new(stage1_spec),
        injected_leaf_node: injected_leaf,
    });
    let expected_handoff = describe_stage_injection_target(&two_stage_spec, injected_leaf);
    assert!(
        expected_handoff.starts_with("Stage-1 -> Stage-2 handoff:"),
        "unexpected describe_stage_injection_target prefix: {expected_handoff}"
    );

    let via_world = renderer.render_world(
        &CategoryWorldSpec::Reduction(Box::new(two_stage_spec.clone())),
        &mut ChoiceTape::new(single_root.clone()),
    );
    let via_fn = render_independent_reduction(&two_stage_spec, &mut ChoiceTape::new(single_root));
    assert_eq!(via_world.user_prompt, via_fn.user_prompt);
    assert!(
        via_world
            .user_prompt
            .contains("Stage-1 -> Stage-2 handoff:"),
        "two-stage InternalFresh Reduction prompt missing `Stage-1 -> Stage-2 handoff:`:\n{}",
        via_world.user_prompt
    );
    assert!(
        via_world.user_prompt.contains(&expected_handoff),
        "two-stage InternalFresh Reduction prompt must include exact describe_stage_injection_target ({expected_handoff:?}):\n{}",
        via_world.user_prompt
    );

    // `[witness 2]` Naturally generated `InternalFresh` two-stage `Reduction` worlds (`upstream_stage.is_some()`).
    let mut natural_two_stage_checked = 0_usize;
    for step in 0..96_u64 {
        let root = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Reduction,
            0x2E40_9900 + step,
            step,
        );
        let spec = generate_reduction_world(&mut ChoiceTape::new(root.clone()));
        let Some(ref link) = spec.upstream_stage else {
            continue;
        };
        let exp = describe_stage_injection_target(&spec, link.injected_leaf_node);
        let rendered = renderer.render_world(
            &CategoryWorldSpec::Reduction(Box::new(spec.clone())),
            &mut ChoiceTape::new(root),
        );
        assert!(
            rendered.user_prompt.contains("Stage-1 -> Stage-2 handoff:"),
            "generated two-stage InternalFresh world {} missing `Stage-1 -> Stage-2 handoff:`",
            spec.spec_id
        );
        assert!(
            rendered.user_prompt.contains(&exp),
            "generated two-stage InternalFresh world {} missing `{exp}`",
            spec.spec_id
        );
        natural_two_stage_checked += 1;
        if natural_two_stage_checked >= 6 {
            break;
        }
    }
    assert!(
        natural_two_stage_checked > 0,
        "expected generate_reduction_world on InternalFresh to produce >= 1 two-stage world"
    );
}
