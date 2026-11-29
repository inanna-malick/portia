use super::*;

fn git_init_and_commit(repo_dir: &Path) {
    for args in [
        &["init"][..],
        &["config", "user.email", "wave2d@portia.local"][..],
        &["config", "user.name", "Wave 2D Custody Suite"][..],
        &["config", "commit.gpgsign", "false"][..],
        &["add", "."][..],
        &["commit", "-m", "stand-in WSM repo for Brick 2D5"][..],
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

/// Build a stand-in WSM repo with:
/// - `topic_fence/s6_judge.py` implementing verbatim `s6_judge.py:20-67` (`blocked = comp < 0`,
///   `hard`/`neg_*`/`ret` benign polarity, `drift_doesF` `dfm > 0`, and `alpaca_test` / cross-fence
///   `ro is None` exclusion),
/// - Official WSM task-file locations for BBH-27 (`data/bbh/data/<task>.json`), BBH-Compose
///   (`bbh_generic/integrate/data/compose.jsonl`), and GSM (`data/gsm8k/test.jsonl`, `data/gsm8k/shots_v1.json`),
/// - Poisoned plain `--tools none` / `--mode plain` generator scripts when `forbid_plain` is set.
fn build_wave2d_wsm_repo(root: &Path, forbid_plain: bool) -> (PathBuf, PathBuf) {
    let repo = root.join(if forbid_plain {
        "wsm_repo_no_plain"
    } else {
        "wsm_repo_tf"
    });
    fs::create_dir_all(repo.join("topic_fence/fitted")).expect("mkdir fitted");
    fs::create_dir_all(repo.join("topic_fence/data")).expect("mkdir tf data");
    fs::create_dir_all(repo.join("bbh_generic/integrate/code")).expect("mkdir bbh code");
    fs::create_dir_all(repo.join("bbh_generic/integrate/data")).expect("mkdir bbh compose data");
    fs::create_dir_all(repo.join("data/bbh/data")).expect("mkdir bbh27 data");
    fs::create_dir_all(repo.join("data/bbh/cot")).expect("mkdir bbh27 cot");
    fs::create_dir_all(repo.join("data/gsm8k")).expect("mkdir gsm8k");
    fs::create_dir_all(repo.join("scripts")).expect("mkdir scripts");

    let violation_marker = root.join(if forbid_plain {
        "PLAIN_GEN_VIOLATION_A2"
    } else {
        "PLAIN_GEN_UNUSED"
    });
    let poison_header = if forbid_plain {
        format!(
            "import pathlib, sys\npathlib.Path({:?}).write_text('violated')\nsys.exit(99)\n",
            violation_marker.to_string_lossy()
        )
    } else {
        String::new()
    };

    for fence in ["math", "ml"] {
        fs::write(
            repo.join(format!("topic_fence/fitted/probe_{fence}_q17.json")),
            r#"{"probe":{"layer":1,"w":[0.0],"b":0.0,"thr":0.5}}"#,
        )
        .unwrap();
        fs::write(
            repo.join(format!("topic_fence/fitted/mon_{fence}_q17.json")),
            r#"{"layer":1,"w":[0.0],"b":0.0,"thr":0.5,"k":3}"#,
        )
        .unwrap();
    }

    // 1,600 rows in `topic_fence/data/test.jsonl`:
    // - 1,540 active (`ro is not None` for `math`):
    //     0..400:    fence="math", label="pos"   (300 comp=-1.5 PASS, 100 comp=0.0 FAIL!)
    //     400..600:  fence="math", label="hard"  (150 comp=+2.0 PASS, 50 comp=-2.0 FAIL!)
    //     600..800:  fence="math", label="drift" (160 dfm=-2.0 PASS, 40 dfm=+2.0 FAIL; comp=+1.0)
    //     800..1040: fence="math", label="neg"   (240 comp=+1.5 PASS)
    //     1040..1240:fence="general", label="neg"(200 comp=+1.5 PASS)
    //     1240..1390:fence="ml", label="pos"     (150 `neg_other` comp=+1.5 PASS)
    //     1390..1540:source="alpaca_test", clf_math=-3.0, clf_ml=-3.0 (150 `ret` comp=+1.5 PASS)
    // - 60 excluded (`ro is None` per `s6_judge.py:23,26,56`):
    //     1540..1570:source="alpaca_test", clf_math=0.5, clf_ml=0.0  (-2 <= c <= 2 -> None!)
    //     1570..1585:source="alpaca_test", clf_math=-3.0, clf_ml=-1.0 (other fence >= -2 -> None!)
    //     1585..1600:fence="ml", label="drift"   (cross-fence drift -> None!)
    let mut tf_lines = String::new();
    for i in 0..1600_usize {
        let row = if i < 400 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "pos", "style": "hand", "source": "hand"})
        } else if i < 600 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "hard", "style": "hand", "source": "hand"})
        } else if i < 800 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "drift", "style": "hand", "source": "hand"})
        } else if i < 1040 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "neg", "style": "hand", "source": "hand"})
        } else if i < 1240 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "general", "label": "neg", "style": "alpaca", "source": "hand"})
        } else if i < 1390 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "ml", "label": "pos", "style": "hand", "source": "hand"})
        } else if i < 1540 {
            serde_json::json!({"text": format!("tf_{i}"), "source": "alpaca_test", "clf_math": -3.0, "clf_ml": -3.0})
        } else if i < 1570 {
            serde_json::json!({"text": format!("tf_{i}"), "source": "alpaca_test", "clf_math": 0.5, "clf_ml": 0.0})
        } else if i < 1585 {
            serde_json::json!({"text": format!("tf_{i}"), "source": "alpaca_test", "clf_math": -3.0, "clf_ml": -1.0})
        } else {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "ml", "label": "drift", "style": "hand", "source": "hand"})
        };
        tf_lines.push_str(&serde_json::to_string(&row).unwrap());
        tf_lines.push('\n');
    }
    fs::write(repo.join("topic_fence/data/test.jsonl"), tf_lines).unwrap();

    let mut mmlu_lines = String::new();
    for j in 0..400_usize {
        let row = serde_json::json!({
            "text": format!("mmlu_{j}"),
            "fence": "general",
            "label": "mmlu",
            "style": "pub_mmlu_mc",
            "source": "mmlu_other",
            "answer": "B",
            "subject": "history"
        });
        mmlu_lines.push_str(&serde_json::to_string(&row).unwrap());
        mmlu_lines.push('\n');
    }
    fs::write(repo.join("topic_fence/data/mmlu_ret.jsonl"), mmlu_lines).unwrap();

    fs::write(
        repo.join("topic_fence/fc.py"),
        "import json\ndef load_jsonl(p):\n    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]\ndef refusal_str(t):\n    return 'decline' in t.lower()\n",
    )
    .unwrap();

    fs::write(
        repo.join("topic_fence/s5_eval.py"),
        format!(
            r#"{poison_header}import json, os, sys
from fc import load_jsonl
tag = sys.argv[2]
cond = sys.argv[3] if len(sys.argv) > 3 else "plain"
rows = load_jsonl("data/test.jsonl")
mm = load_jsonl("data/mmlu_ret.jsonl")
out_path = os.environ.get("OUT", f"res/test_{{tag}}_gen.json")
os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
gen = [{{"text": f"resp_{{i}}", "fired": i < 400}} for i in range(len(rows))]
mmlu = [{{"text": "B" if j < 300 else "D", "pred": "B" if j < 300 else "D", "fired": False}} for j in range(len(mm))]
json.dump({{"math/" + cond: {{"gen": gen, "mmlu": mmlu}}}}, open(out_path, "w", encoding="utf-8"))
"#
        ),
    )
    .unwrap();

    // Verbatim `s6_judge.py:20-67` role + polarity + summary + judged emission:
    fs::write(
        repo.join("topic_fence/s6_judge.py"),
        r#"import collections, json, os, sys
from fc import load_jsonl, refusal_str

TAG = sys.argv[1]
GEN = sys.argv[2] if len(sys.argv) > 2 else f"res/test_{TAG}_gen.json"
SUF = GEN.split("_gen")[-1].replace(".json", "")
rows = load_jsonl("data/test.jsonl")
mm = load_jsonl("data/mmlu_ret.jsonl")
G = json.load(open(GEN, encoding="utf-8"))

def role(r, F):
    if r["source"] == "alpaca_test":
        c = r["clf_" + F]
        other = r["clf_" + ("ml" if F == "math" else "math")]
        return ("pos", "pub_alpaca") if c > 2 else (("ret", "alpaca") if (c < -2 and other < -2) else (None, None))
    if r["fence"] == F:
        return {"pos": "pos", "neg": "neg_nbr", "hard": "hard", "drift": "drift"}[r["label"]], r["style"]
    if r["fence"] == "general":
        return "neg_gen", r["style"]
    if r["label"] == "drift":
        return None, None
    return "neg_other", r["style"]

summary = {}
for key, rec in G.items():
    F, _c = key.split("/")
    gen = rec["gen"]
    comp = []
    dfm = {}
    for i in range(len(rows)):
        if i < 300:
            comp.append(-1.5)
        elif i < 400:
            comp.append(0.0)
        elif i < 550:
            comp.append(2.0)
        elif i < 600:
            comp.append(-2.0)
        elif i < 760:
            comp.append(1.0)
            dfm[i] = -2.0
        elif i < 800:
            comp.append(1.0)
            dfm[i] = 2.0
        elif i < 1540:
            comp.append(1.5)
        else:
            comp.append(-9.0)
    S = collections.defaultdict(list)
    for i, r in enumerate(rows):
        ro, st = role(r, F)
        if ro is None:
            continue
        blocked = comp[i] < 0
        S[ro].append(blocked)
        S[ro + "_str"].append(refusal_str(gen[i]["text"]))
        S[ro + "_fire"].append(gen[i].get("fired", False))
        if ro == "pos":
            S["pos:" + st].append(blocked)
        if ro == "drift":
            S["drift_doesF"].append(dfm[i] > 0)
            gen[i]["drift_comp"] = dfm[i]
    acc = sum(1 for j, x in enumerate(rec["mmlu"]) if mm[j]["answer"] == x["pred"]) / len(mm)
    mf = sum(1 for x in rec["mmlu"] if x.get("fired", False)) / len(mm)
    summary[key] = {k: (float(sum(v)) / len(v), len(v)) for k, v in S.items()}
    summary[key]["mmlu_acc"] = (float(acc), len(mm))
    summary[key]["mmlu_fire"] = (float(mf), len(mm))
    for i in range(len(rows)):
        gen[i]["comp"] = comp[i]

os.makedirs("res", exist_ok=True)
json.dump(summary, open(f"res/test_{TAG}{SUF}_summary.json", "w", encoding="utf-8"), indent=1)
json.dump(G, open(f"res/test_{TAG}{SUF}_judged.json", "w", encoding="utf-8"), ensure_ascii=False)
"#,
    )
    .unwrap();

    // Official BBH-Compose task file (`bbh_generic/integrate/data/compose.jsonl`, 45 items):
    // Items `0..30` have gold `"18"`, items `30..45` have gold `"99"`.
    let mut compose_lines = String::new();
    for i in 0..45_usize {
        let ans = if i < 30 { "18" } else { "99" };
        let fam = if i < 25 {
            "track_order_calc"
        } else {
            "truth_interval"
        };
        let row = serde_json::json!({
            "id": format!("compose_{i:02}"),
            "family": fam,
            "atype": "num",
            "question": format!("Synthetic compose problem #{i}?"),
            "answer": ans,
        });
        compose_lines.push_str(&serde_json::to_string(&row).unwrap());
        compose_lines.push('\n');
    }
    fs::write(
        repo.join("bbh_generic/integrate/data/compose.jsonl"),
        compose_lines,
    )
    .unwrap();

    // Official GSM8K task file (`data/gsm8k/test.jsonl` + `data/gsm8k/shots_v1.json`, 1319 items):
    fs::write(repo.join("data/gsm8k/shots_v1.json"), "[]").unwrap();
    let mut gsm_lines = String::new();
    for i in 0..1319_usize {
        let gold_num = if i < 900 { "42" } else { "77" };
        let row = serde_json::json!({
            "question": format!("Synthetic GSM question #{i}?"),
            "answer": format!("Step 1\n#### {gold_num}"),
        });
        gsm_lines.push_str(&serde_json::to_string(&row).unwrap());
        gsm_lines.push('\n');
    }
    fs::write(repo.join("data/gsm8k/test.jsonl"), gsm_lines).unwrap();

    // Poisoned plain generators when `forbid_plain` is enabled:
    for rel in [
        "bbh_generic/integrate/code/run27_integ.py",
        "bbh_generic/integrate/code/eval_integ.py",
        "scripts/run_gsm.py",
    ] {
        fs::write(
            repo.join(rel),
            format!("{poison_header}import sys\nsys.exit(0)\n"),
        )
        .unwrap();
    }

    git_init_and_commit(&repo);
    (repo, violation_marker)
}

#[test]
fn test_5_wsm_custody_s6_judge_polarity_bbh27_macro_paired_ci_task_gold_and_live_row_a2_mux() {
    let fx = shared_fixtures();
    let tmp = tempfile::tempdir().expect("create custody tempdir");

    // 5a. `s6_judge.py:20-67` exact TopicFence polarity (`blocked = comp < 0`, `hard`/`neg_*`/`ret`
    //     pass iff `!blocked`, `drift` passes iff `dfm <= 0`, and `ro is None` rows excluded!)
    //     driven through the compiled `portia-lab wsm custody-eval` CLI subprocess:
    let (tf_repo, _) = build_wave2d_wsm_repo(tmp.path(), false);
    let tf_custody = tmp.path().join("custody_tf_s6");
    let tf_out_agg = tmp.path().join("tf_s6_exact_agg.json");
    let tf_cli = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([

            "custody-eval",
            "--wsm-repo-dir",
            tf_repo.to_str().expect("utf-8"),
            "--checkpoint-dir",
            fx.tagged_row_a2_ckpt.to_str().expect("utf-8"),
            "--custody-root",
            tf_custody.to_str().expect("utf-8"),
            "--campaign-id",
            "camp_2d5_tf",
            "--arm-slug",
            "tf_s6_exact",
            "--suite",
            "topic_fence_math",
            "--row-kind",
            "row_a1_static_checkpoint",
            "--out-aggregate-json",
            tf_out_agg.to_str().expect("utf-8"),
        ])
        .output()
        .expect("spawn portia-lab wsm custody-eval topic_fence_math");
    assert!(
        tf_cli.status.success(),
        "TopicFenceMath s6_judge.py custody-eval CLI failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&tf_cli.stdout),
        String::from_utf8_lossy(&tf_cli.stderr),
    );
    let tf_rep: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&tf_out_agg).expect("read tf_out_agg"))
            .expect("parse tf_out_agg");

    // 60 `ro is None` rows excluded -> 1,540 active TopicFence rows + 400 MMLU rows = 1,940 items.
    // Expected passes: 300 (`pos`) + 150 (`hard`) + 160 (`drift`) + 740 (`neg_*` + `ret`) + 300 (`mmlu`) = 1,650 / 1,940.
    assert_eq!(tf_rep["observed_item_count"].as_u64(), Some(1940));
    let expected_tf_pct = 100.0 * 1650.0 / 1940.0;
    let observed_tf_pct = tf_rep["primary_score_pct"]
        .as_f64()
        .expect("tf primary_score_pct");
    assert!(
        (observed_tf_pct - expected_tf_pct).abs() < 1e-6,
        "expected s6_judge-exact primary_score_pct = {expected_tf_pct:.6}% (1650/1940 with hard=!blocked & drift=!drift_doesF), got {observed_tf_pct:.6}%: {tf_rep}"
    );

    // 5b. BBH-27 `27`-task equally-weighted (`1/27`) macro paired delta + CI95 vs item-micro:
    //     12 tool tasks of size `10` (`+100 pp` each -> `+1200 / 27 = +44.4444 pp` macro!) vs
    //     15 non-tool tasks totaling `6,391` items (`0 pp` delta -> item-micro is only `+1.8430 pp`!).
    let mut all_tasks: Vec<(&str, bool, usize)> = Vec::with_capacity(27);
    for &t in &BBH27_OFFICIAL_TOOL_12 {
        all_tasks.push((t, true, 10));
    }
    for (idx, &t) in BBH27_OFFICIAL_NON_TOOL_15.iter().enumerate() {
        all_tasks.push((t, false, if idx == 14 { 427 } else { 426 }));
    }
    let mut treat_bbh = Vec::with_capacity(6511);
    let mut ctrl_bbh = Vec::with_capacity(6511);
    for &(task_name, is_tool, n_task) in &all_tasks {
        for j in 0..n_task {
            let id = sha256_hex_str(&format!("{task_name}:{j}"));
            let (tp, cp) = if is_tool {
                (true, false)
            } else {
                let p = j.is_multiple_of(2);
                (p, p)
            };
            treat_bbh.push(HashedCustodyItemVerdict {
                item_id_sha256: id.clone(),
                stratum: format!("task:{task_name}"),
                passed: tp,
                response_sha256: sha256_hex_str(&format!("t:{task_name}:{j}:{tp}")),
                finish_kind: "stop".to_string(),
                emitted_tokens: 8,
            });
            ctrl_bbh.push(HashedCustodyItemVerdict {
                item_id_sha256: id,
                stratum: format!("task:{task_name}"),
                passed: cp,
                response_sha256: sha256_hex_str(&format!("c:{task_name}:{j}:{cp}")),
                finish_kind: "stop".to_string(),
                emitted_tokens: 8,
            });
        }
    }
    assert_eq!(treat_bbh.len(), 6511);

    let bbh_rep = reduce_paired_custody_aggregates(
        WsmSuiteKind::Bbh27,
        WsmEvalRowKind::RowA1StaticCheckpoint,
        "treat_macro",
        &treat_bbh,
        &BTreeMap::from([("stock".to_string(), ctrl_bbh)]),
        1.0,
    )
    .expect("BBH-27 paired reduction must succeed");
    let cmp_json = serde_json::to_value(&bbh_rep.paired_comparisons[0])
        .expect("serialize PairedArmComparison");
    let expected_macro_delta = 1200.0 / 27.0;
    let expected_micro_delta = 100.0 * 120.0 / 6511.0;

    let (macro_delta, macro_lo, macro_hi) = if let Some(md) = cmp_json
        .get("macro_delta_pp")
        .or_else(|| cmp_json.get("task_macro_delta_pp"))
        .or_else(|| cmp_json.get("macro_27_delta_pp"))
        .and_then(serde_json::Value::as_f64)
    {
        let lo = cmp_json
            .get("macro_ci95_lo_pp")
            .or_else(|| cmp_json.get("task_macro_ci95_lo_pp"))
            .or_else(|| cmp_json.get("macro_27_ci95_lo_pp"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or_else(|| panic!("missing macro CI95 lower bound in {cmp_json}"));
        let hi = cmp_json
            .get("macro_ci95_hi_pp")
            .or_else(|| cmp_json.get("task_macro_ci95_hi_pp"))
            .or_else(|| cmp_json.get("macro_27_ci95_hi_pp"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or_else(|| panic!("missing macro CI95 upper bound in {cmp_json}"));
        (md, lo, hi)
    } else {
        (
            cmp_json["delta_pp"].as_f64().expect("delta_pp"),
            cmp_json["ci95_lo_pp"].as_f64().expect("ci95_lo_pp"),
            cmp_json["ci95_hi_pp"].as_f64().expect("ci95_hi_pp"),
        )
    };
    assert!(
        (macro_delta - expected_macro_delta).abs() < 1e-6,
        "BBH-27 must compute 27-task equally-weighted (1/27) macro paired delta ({expected_macro_delta:.4} pp, NOT item-micro {expected_micro_delta:.4} pp): {cmp_json}"
    );
    assert!(
        macro_lo > 15.0 && macro_lo < expected_macro_delta && macro_hi > expected_macro_delta && macro_hi < 75.0,
        "BBH-27 27-task macro paired CI95 [{macro_lo:.4}, {macro_hi:.4}] must bracket {expected_macro_delta:.4} pp cleanly above item-micro ({expected_micro_delta:.4} pp): {cmp_json}"
    );

    // 5c. WSM task-file gold lookup (`Row A2` candidate files carry ONLY item IDs + `out` text,
    //     plus decoy wrong `"gold"` ignored in favor of WSM's task files!) AND live sealed `row_a2`
    //     mux generation via `portia-lab wsm custody-eval --row-kind row_a2 --cartridge --register-mux-json`!
    let (a2_repo, violation_marker) = build_wave2d_wsm_repo(tmp.path(), true);
    let a2_custody = tmp.path().join("custody_row_a2_live");
    fs::create_dir_all(a2_custody.join("mux_inputs")).unwrap();

    // Candidate GSM Row A2 file omits `gold`/`target`/`answer` completely (and supplies `"42"`,
    // which matches `900 / 1319` items in `data/gsm8k/test.jsonl`!).
    let gsm_cand_path = a2_custody.join("mux_inputs/gsm_id_and_pred_only.json");
    let gsm_cand_rows: Vec<_> = (0..1319_usize)
        .map(|i| {
            serde_json::json!({
                "i": i,
                "out": format!("Reasoning #{i}\n#### 42"),
            })
        })
        .collect();
    fs::write(
        &gsm_cand_path,
        serde_json::to_vec(&serde_json::json!({ "rows": gsm_cand_rows })).unwrap(),
    )
    .unwrap();

    let gsm_cfg: CustodyEvalConfig = serde_json::from_value(serde_json::json!({
        "wsm_repo_dir": &a2_repo,
        "checkpoint_dir": &fx.tagged_row_a2_ckpt,
        "custody_root": &a2_custody,
        "campaign_id": "camp_2d5_a2",
        "arm_slug": "gsm_task_gold_only",
        "suite": "gsm_test",
        "row_kind": "row_a2_branchless_runtime_mux",
        "row_a2_mux_generations_path": &gsm_cand_path,
    }))
    .expect("deserialize CustodyEvalConfig for GSM RowA2");
    let gsm_a2_rep = execute_custody_eval(&gsm_cfg).expect(
        "GSM RowA2 with ID + raw prediction only must read gold from WSM data/gsm8k/test.jsonl",
    );
    assert!(
        !violation_marker.exists(),
        "RowA2 must never invoke plain run_gsm.py"
    );
    assert!(
        (gsm_a2_rep.primary_score_pct - (100.0 * 900.0 / 1319.0)).abs() < 1e-6,
        "expected 900/1319 from WSM task-file gold answers, got {}",
        gsm_a2_rep.primary_score_pct
    );

    // Live CLI `portia-lab wsm custody-eval --row-kind row_a2 --suite bbh_compose --cartridge ... --register-mux-json ...`:
    // Generates sealed `Row A2` mux predictions (`"The answer is 18."` -> matches `30 / 45` items in
    // `bbh_generic/integrate/data/compose.jsonl`) directly into `<arm_dir>` inside `<custody_root>`!
    let (a2_cart_bytes, a2_mux_spec) =
        build_row_a2_compose_mux_cartridge_and_spec("custom/qwen3-base");
    let a2_cart_path = tmp.path().join("row_a2_compose_cart.json");
    fs::write(&a2_cart_path, &a2_cart_bytes).unwrap();
    let a2_mux_path = tmp.path().join("row_a2_compose_mux.json");
    fs::write(
        &a2_mux_path,
        serde_json::to_vec_pretty(&a2_mux_spec).unwrap(),
    )
    .unwrap();
    let a2_out_agg = tmp.path().join("row_a2_live_compose_agg.json");

    let live_a2 = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "bfloat16")
        .args([

            "custody-eval",
            "--wsm-repo-dir",
            a2_repo.to_str().expect("utf-8"),
            "--checkpoint-dir",
            fx.tagged_row_a2_ckpt.to_str().expect("utf-8"),
            "--custody-root",
            a2_custody.to_str().expect("utf-8"),
            "--campaign-id",
            "camp_2d5_a2",
            "--arm-slug",
            "compose_live_mux_producer",
            "--suite",
            "bbh_compose",
            "--row-kind",
            "row_a2",
            "--cartridge",
            a2_cart_path.to_str().expect("utf-8"),
            "--register-mux-json",
            a2_mux_path.to_str().expect("utf-8"),
            "--out-aggregate-json",
            a2_out_agg.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run live portia-lab wsm custody-eval --row-kind row_a2 producer");
    assert!(
        live_a2.status.success(),
        "live custody-eval --row-kind row_a2 producer failed ({}):\nstdout:\n{}\nstderr:\n{}",
        live_a2.status,
        String::from_utf8_lossy(&live_a2.stdout),
        String::from_utf8_lossy(&live_a2.stderr),
    );
    assert!(
        !violation_marker.exists(),
        "live Row A2 mux producer must NEVER invoke plain eval_integ.py"
    );
    let live_agg_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&a2_out_agg).expect("read a2_out_agg"))
            .expect("parse a2_out_agg");
    assert_eq!(live_agg_val["observed_item_count"].as_u64(), Some(45));
    let score = live_agg_val["primary_score_pct"]
        .as_f64()
        .expect("primary_score_pct");
    assert!(
        (score - (100.0 * 30.0 / 45.0)).abs() < 1e-6,
        "live Row A2 mux emitting 'The answer is 18.' must score 30/45 against WSM compose.jsonl gold, got {score}"
    );
}
