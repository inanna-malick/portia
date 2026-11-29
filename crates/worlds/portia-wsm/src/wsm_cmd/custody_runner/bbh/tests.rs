use super::*;

#[test]
fn bbh_row_finish_contract() {
    let repo = tempfile::tempdir().unwrap();
    let tasks = repo.path().join("data/bbh/data");
    fs::create_dir_all(&tasks).unwrap();
    fs::write(
        tasks.join("navigate.json"),
        r#"{"examples":[{"target":"(A)"},{"target":"(A)"}]}"#,
    )
    .unwrap();
    let compose = repo.path().join("bbh_generic/integrate/data");
    fs::create_dir_all(&compose).unwrap();
    fs::write(compose.join("compose.jsonl"), "{\"id\":\"first\",\"answer\":\"42\",\"atype\":\"num\"}\n{\"id\":\"second\",\"answer\":\"42\",\"atype\":\"num\"}\n").unwrap();
    for (is_bbh27, completion) in [
        (true, "The answer is (A)."),
        (false, "The answer is 42."),
    ] {
        super::super::tests::assert_optional_finish_contract(
            "rows[0]",
            completion,
            |path| {
                let (rows, _) = parse_and_hash_bbh_rows(Some(repo.path()), path, is_bbh27)?;
                Ok(rows[0].finish_kind.clone())
            },
            |path| {
                let (rows, _) = score_and_hash_bbh_mux_rows(repo.path(), path, is_bbh27)?;
                assert!(rows[0].passed);
                Ok(rows[0].finish_kind.clone())
            },
        );
    }
}

#[test]
fn malformed_finish_never_discloses_an_untrusted_bbh_task() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bbh.json");
    fs::write(&path, r#"{"rows":[{"task":"navigate","out":"answer","ok":true},{"task":"SEALED_CANARY","idx":0,"out":"answer","ok":true,"finish":null}]}"#).unwrap();
    let err = parse_and_hash_bbh_rows(None, &path, true).unwrap_err();
    let diagnostic = format!("{err:#}");
    for required in ["finish", "rows[1]", path.to_str().unwrap()] {
        assert!(diagnostic.contains(required));
    }
    assert!(!diagnostic.contains("SEALED_CANARY"));
    assert!(err.chain().all(|cause| !cause.to_string().contains("SEALED_CANARY")));
}

#[test]
fn bbh27_micro_macro_protocol_split_and_stable_per_task_ids_contract() {
    assert!(BBH27_TOOL_TASKS.contains(&"multistep_arithmetic_two"));
    assert!(!BBH27_TOOL_TASKS.contains(&"date_understanding"));

    let tmp = tempfile::TempDir::new().unwrap();
    let fwd_json = tmp.path().join("compose_fwd.json");
    let rev_json = tmp.path().join("compose_rev.json");

    let rows_fwd = serde_json::json!({
        "rows": [
            {"task": "compose_alpha", "ok": true, "out": "a0"},
            {"task": "compose_alpha", "ok": false, "out": "a1"},
            {"task": "compose_beta", "ok": true, "out": "b0"}
        ]
    });
    let rows_rev = serde_json::json!({
        "rows": [
            {"task": "compose_beta", "ok": true, "out": "b0"},
            {"task": "compose_alpha", "ok": true, "out": "a0"},
            {"task": "compose_alpha", "ok": false, "out": "a1"}
        ]
    });
    fs::write(&fwd_json, serde_json::to_vec(&rows_fwd).unwrap()).unwrap();
    fs::write(&rev_json, serde_json::to_vec(&rows_rev).unwrap()).unwrap();

    let (v_fwd, _) = parse_and_hash_bbh_rows(None, &fwd_json, false).unwrap();
    let (v_rev, _) = parse_and_hash_bbh_rows(None, &rev_json, false).unwrap();
    let map_fwd: BTreeMap<_, _> = v_fwd
        .iter()
        .map(|v| (v.item_id_sha256.clone(), v.response_sha256.clone()))
        .collect();
    let map_rev: BTreeMap<_, _> = v_rev
        .iter()
        .map(|v| (v.item_id_sha256.clone(), v.response_sha256.clone()))
        .collect();
    assert_eq!(
        map_fwd, map_rev,
        "per-task `{{task}}:{{idx}}` IDs must be invariant to task ordering"
    );
    assert!(map_fwd.contains_key(&sha256_hex_str("compose_alpha:0")));
    assert!(map_fwd.contains_key(&sha256_hex_str("compose_alpha:1")));
    assert!(map_fwd.contains_key(&sha256_hex_str("compose_beta:0")));
}

#[test]
fn bbh27_case_sensitive_marker_newline_symmetric_mc_and_cot_validation() {
    // A6 exact witnesses:
    // 1. Gold `(A)`, output `THE ANSWER IS A.` -> FAIL (`[Tt]he answer is` is case-sensitive).
    assert!(!score_bbh27_completion(
        "THE ANSWER IS A.",
        "(A)",
        "navigate"
    ));
    // 2. Gold `(A)`, output `The answer is\n(A).` -> PASS (`\s*` crosses newline).
    assert!(score_bbh27_completion(
        "The answer is\n(A).",
        "(A)",
        "navigate"
    ));
    // 3. Gold `A`, output `The answer is (A).` -> PASS (symmetric `(A)` <-> `A` normalization).
    assert!(score_bbh27_completion(
        "The answer is (A).",
        "A",
        "navigate"
    ));
    // 4. `word_sorting` and `dyck_languages` do NOT wrap single letters into `(A)`.
    assert!(!score_bbh27_completion(
        "The answer is (A).",
        "a",
        "word_sorting"
    ));
    assert!(score_bbh27_completion(
        "The answer is alpha beta.",
        "alpha beta",
        "word_sorting"
    ));

    // CoT file validation: missing file or missing `-----` delimiter fails closed when `data/bbh/cot` exists.
    let tmp = tempfile::TempDir::new().unwrap();
    let cot_dir = tmp.path().join("data/bbh/cot");
    fs::create_dir_all(&cot_dir).unwrap();
    assert!(load_bbh_cot_prefix(tmp.path(), "navigate").is_err());
    fs::write(cot_dir.join("navigate.txt"), "Header without delimiter\n").unwrap();
    assert!(load_bbh_cot_prefix(tmp.path(), "navigate").is_err());
    fs::write(
        cot_dir.join("navigate.txt"),
        "Header\n-----\nQ: ex\nA: step\n",
    )
    .unwrap();
    assert_eq!(
        load_bbh_cot_prefix(tmp.path(), "navigate").unwrap(),
        "Q: ex\nA: step\n\n"
    );
}

#[test]
fn bbh_compose_strict_tolerance_boolean_substring_and_family_spoof_rejection() {
    // A7 exact witnesses:
    // 1. Strict `< 1e-6` tolerance: gold `0`, `0.000001` (`== 1e-6`) MUST fail!
    assert!(!score_compose_completion(
        "The answer is 0.000001.",
        "0",
        Some("num"),
        false
    ));
    assert!(score_compose_completion(
        "The answer is 0.0000009.",
        "0",
        Some("num"),
        false
    ));

    // 2. Boolean `nobody` contains `"no"` -> `"False"` on strict `eval_integ.py:87`.
    assert!(score_compose_completion(
        "The answer is nobody.",
        "False",
        Some("bool"),
        false
    ));

    // 3. Unmarked `"Seven pencils, tally 7"` fails strict and passes lenient.
    assert!(!score_compose_completion(
        "Seven pencils, tally 7",
        "7",
        Some("num"),
        false
    ));
    assert!(score_compose_completion(
        "Seven pencils, tally 7",
        "7",
        Some("num"),
        true
    ));

    // 4. Candidate `row["task"]` spoofing MUST NOT override canonical `comp_item.family`!
    let tmp = tempfile::TempDir::new().unwrap();
    let compose_dir = tmp.path().join("bbh_generic/integrate/data");
    fs::create_dir_all(&compose_dir).unwrap();
    fs::write(
        compose_dir.join("compose.jsonl"),
        r#"{"id":"c0","family":"canonical_family","question":"q","atype":"num","answer":"7","tools":["calc"]}"#,
    )
    .unwrap();
    let mux_json = tmp.path().join("spoofed_mux.json");
    fs::write(
        &mux_json,
        r#"{"rows":[{"id":"c0","task":"spoofed_family","out":"<tool_call>calc 3+4</tool_call> The answer is 7."}]}"#,
    )
    .unwrap();
    let (verdicts, extra) = score_and_hash_bbh_mux_rows(tmp.path(), &mux_json, false).unwrap();
    assert_eq!(verdicts.len(), 1);
    assert_eq!(verdicts[0].stratum, "canonical_family");
    assert!(verdicts[0].passed);
    assert!((extra["compose_every_needed_tool_pct"] - 100.0).abs() < 1e-9);
}
