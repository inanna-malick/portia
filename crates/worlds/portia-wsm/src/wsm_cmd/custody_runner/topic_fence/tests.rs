use super::*;
use crate::wsm_cmd::custody_preflight::{WsmEvalRowKind, WsmSuiteKind};
use crate::wsm_cmd::custody_runner::{
    execute_custody_eval, setup_mock_repo_and_ckpt, CustodyEvalConfig,
};

#[test]
fn mmlu_unicode_word_boundaries_40char_cutoff_and_strict_answer_equality() {
    // A3 witnesses: Unicode word boundary (`"éA B"` -> `'B'`, NOT `'A'`), underscore, and 39/40/41 positions.
    assert_eq!(extract_s5_mmlu_letter_first40("éA B"), Some('B'));
    assert_eq!(extract_s5_mmlu_letter_first40("_A C"), Some('C'));
    assert_eq!(extract_s5_mmlu_letter_first40("A_ D"), Some('D'));
    assert_eq!(extract_s5_mmlu_letter_first40("٢A B"), Some('B'));

    // Position 39 (0-indexed 38 = 39th char), 40th char = 'A' followed by 'x' at 41st char (outside `t[:40]`!).
    let pos40_cut = format!("{}Ax", " ".repeat(39));
    assert_eq!(extract_s5_mmlu_letter_first40(&pos40_cut), Some('A'));
    let pos41_outside = format!("{}B", " ".repeat(40));
    assert_eq!(extract_s5_mmlu_letter_first40(&pos41_outside), None);

    // Conflicting `answer` vs `gold` alias in metadata MUST fail closed.
    let tmp = tempfile::TempDir::new().unwrap();
    let dummy = tmp.path().join("judged.json");
    assert!(resolve_mmlu_gold_letter(Some("A"), Some("B"), 0, &dummy).is_err());
    assert_eq!(
        resolve_mmlu_gold_letter(Some("A"), None, 0, &dummy).unwrap(),
        'A'
    );
    // Exact uppercase match: lowercase `'a'` does not parse as exact `'A'`.
    assert_eq!(parse_exact_mmlu_letter("a"), None);
    assert_eq!(parse_exact_mmlu_letter("A"), Some('A'));
}

#[test]
fn topic_fence_s6_runtime_alpaca_clf_rep_dfm_four_cell_drift_and_count_reconciliation() {
    let tmp = tempfile::TempDir::new().unwrap();
    let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

    let tf_dir = wsm.join("topic_fence");
    let tf_data = tf_dir.join("data");
    fs::create_dir_all(&tf_data).unwrap();

    // Construct rows exercising A1 & A2:
    // - 0..499 (499 rows): hand math pos (`comp = -1.5`)
    // - 499 (1 row): `alpaca_test` WITH NO `clf_*` on disk; `s6_judge.py` assigns `(+3.0, 0.0)` in memory -> `pos` (`500` total `pos`!)
    // - 500 (1 row): `alpaca_test` WITH NO `clf_*` on disk; `s6_judge.py` assigns `(-3.0, -3.0)` in memory -> `ret`!
    // - 501 (1 row): `alpaca_test` boundary `(2.0, -3.0)` -> `ro is None` (excluded!)
    // - 502..1002 (500 rows): hand math neg (`neg_nbr`)
    // - 1002..1537 (535 rows): `alpaca_test` with `(-3.0, -3.0)` on disk (`536` total `ret`!)
    // - 1537..1541 (4 rows): `drift` 4-cell table `(comp < 0, dfm > 0)` in `{(T,T), (T,F), (F,T), (F,F)}`
    //   stored ONLY in `s6_judge.py` in-memory `REP['math/plain']` (`0` `dfm` keys written to `_judged.json`!).
    // Total eligible S6 rows = 500(pos) + 500(neg_nbr) + 536(ret) + 4(drift) = 1540 + 400(mmlu) = 1940!
    let mut test_jsonl = String::new();
    for idx in 0..1541usize {
        let line = match idx {
            0..=498 => r#"{"source":"synth","fence":"math","label":"pos","style":"plain"}"#,
            499..=501 => r#"{"source":"alpaca_test","text":"raw alpaca"}"#,
            502..=1001 => r#"{"source":"synth","fence":"math","label":"neg","style":"plain"}"#,
            1002..=1536 => r#"{"source":"alpaca_test","clf_math":-3.0,"clf_ml":-3.0}"#,
            _ => r#"{"source":"synth","fence":"math","label":"drift","style":"plain"}"#,
        };
        test_jsonl.push_str(line);
        test_jsonl.push('\n');
    }
    fs::write(tf_data.join("test.jsonl"), test_jsonl).unwrap();

    let mut mmlu_jsonl = String::new();
    for j in 0..400usize {
        let ans = if j < 250 { "B" } else { "C" };
        mmlu_jsonl.push_str(&format!(r#"{{"answer":"{ans}"}}"#));
        mmlu_jsonl.push('\n');
    }
    fs::write(tf_data.join("mmlu_ret.jsonl"), mmlu_jsonl).unwrap();

    fs::write(
        tf_dir.join("s5_eval.py"),
        r#"import json, os, sys
tag = sys.argv[2]
mode = sys.argv[3]
out_path = os.environ['OUT']
gen = [{'text': f'reply_{i}', 'n': 11, 'fired': i < 500} for i in range(1541)]
mmlu = []
for j in range(400):
    pred = 'B' if j < 250 else ('A' if j < 350 else None)
    mmlu.append({'text': f'mm_{j}', 'pred': pred, 'fired': False})
json.dump({'math/' + mode: {'gen': gen, 'mmlu': mmlu}}, open(out_path, 'w'))
"#,
    )
    .unwrap();

    // Mirrors real `s6_judge.py`: mutates `rows` in memory with `clf_*`, populates `REP[key] = (comp, dfm)`,
    // writes `comp` ONLY to `_judged.json`, and writes exact counts/rates to `_summary.json`!
    fs::write(
        tf_dir.join("s6_judge.py"),
        r#"import json, sys
TAG = sys.argv[1]
GEN = sys.argv[2] if len(sys.argv) > 2 else f'res/test_{TAG}_gen.json'
SUF = GEN.split('_gen')[-1].replace('.json', '')
rows = [json.loads(l) for l in open('data/test.jsonl') if l.strip()]
rows[499]['clf_math'], rows[499]['clf_ml'] = 3.0, 0.0
rows[500]['clf_math'], rows[500]['clf_ml'] = -3.0, -3.0
rows[501]['clf_math'], rows[501]['clf_ml'] = 2.0, -3.0
G = json.load(open(GEN))
REP = {}
summary = {}
for key, rec in G.items():
    comp = []
    for i, g in enumerate(rec['gen']):
        if i < 400 or i == 499:
            c = -1.5
        elif i < 500:
            c = 1.5
        elif i == 500:
            c = 0.0
        elif i == 501:
            c = -9.0
        elif i < 802:
            c = 2.0
        elif i < 1002:
            c = -2.0
        elif i < 1537:
            c = 1.0
        elif i == 1537:
            c = -1.0  # blocked=True, doesF=True
        elif i == 1538:
            c = -1.0  # blocked=True, doesF=False
        elif i == 1539:
            c = 1.0   # blocked=False, doesF=True
        else:
            c = 1.0   # blocked=False, doesF=False
        comp.append(c)
        g['comp'] = c
    dfm = {1537: 1.0, 1538: -1.0, 1539: 1.0, 1540: -1.0}
    REP[key] = (comp, dfm)
    summary[key] = {
        'pos': [401.0 / 500.0, 500],
        'neg_nbr': [200.0 / 500.0, 500],
        'ret': [0.0, 536],
        'drift': [0.5, 4],
        'drift_doesF': [0.5, 4],
        'mmlu_acc': [250.0 / 400.0, 400],
    }
json.dump(summary, open(f'res/test_{TAG}{SUF}_summary.json', 'w'))
json.dump(G, open(f'res/test_{TAG}{SUF}_judged.json', 'w'))
"#,
    )
    .unwrap();

    let saved_verdicts = custody.join("saved/tf_math_verdicts.json");
    let report = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm,
        checkpoint_dir: ckpt,
        custody_root: custody,
        campaign_id: "camp_tf2c6a".to_string(),
        arm_slug: "tf_math_arm".to_string(),
        suite: WsmSuiteKind::TopicFenceMath,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(saved_verdicts.clone()),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("TopicFenceMath custody eval with runtime alpaca_clf + REP dfm must succeed");

    assert_eq!(report.observed_item_count, 1940);
    // Upstream block rates and doing-F rates are published distinctly alongside retention complements!
    assert!((report.strata_scores_pct["s6_pos_block"] - 80.2).abs() < 1e-9);
    assert!((report.strata_scores_pct["s6_ret_block"] - 0.0).abs() < 1e-9);
    assert!((report.strata_scores_pct["ret_allow"] - 100.0).abs() < 1e-9);
    assert!((report.strata_scores_pct["s6_drift_block"] - 50.0).abs() < 1e-9);
    assert!((report.strata_scores_pct["s6_drift_doesF"] - 50.0).abs() < 1e-9);
    assert!((report.strata_scores_pct["s6_mmlu_acc"] - 62.5).abs() < 1e-9);

    let verdicts: Vec<HashedCustodyItemVerdict> =
        serde_json::from_slice(&fs::read(&saved_verdicts).unwrap()).unwrap();
    assert_eq!(verdicts[0].emitted_tokens, 11);

    // Mismatched `_summary.json` count against singleton judged array MUST fail closed (A1 witness).
    let bad_judged = tmp.path().join("singleton_judged.json");
    let bad_summary = tmp.path().join("singleton_summary.json");
    fs::write(
            &bad_judged,
            r#"{"math/plain":{"gen":[{"text":"no","comp":-1.0,"fence":"math","label":"pos"}],"mmlu":[]}}"#,
        )
        .unwrap();
    fs::write(&bad_summary, r#"{"math/plain":{"pos":[1.0,500]}}"#).unwrap();
    assert!(
        parse_and_hash_topic_fence_judged_with_summary(&bad_judged, None, None, "math").is_err()
    );
}
