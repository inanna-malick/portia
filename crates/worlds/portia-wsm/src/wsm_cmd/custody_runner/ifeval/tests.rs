use super::*;
use crate::wsm_cmd::custody_preflight::WsmEvalRowKind;
use crate::wsm_cmd::custody_runner::{
    execute_custody_eval, setup_mock_repo_and_ckpt, CustodyEvalConfig,
};
use std::collections::BTreeMap;

#[test]
fn staging_rejects_duplicate_response_without_writing_output() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("import.jsonl");
    let output = dir.path().join("staged.jsonl");
    fs::write(
        &input,
        r#"{"key":11,"response":"first","response":"second","finish":"stop","ntok":1}"#,
    )
    .unwrap();
    let err = stage_ifeval_mux_generations(&input, &output, None, 1).unwrap_err();
    assert!(format!("{err:#}").contains("duplicate audited field `response`"));
    assert!(!output.exists());
}

#[test]
fn all541_rejects_duplicate_header_before_preparing_the_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("ifeval.jsonl");
    fs::write(
        &data,
        r#"{"key":1,"key":2,"instruction_id_list":["a"],"prompt":"x"}"#,
    )
    .unwrap();
    let err =
        visit_ifeval_dataset(&data, false, |_, _| panic!("invalid prompt prepared")).unwrap_err();
    assert!(format!("{err:#}").contains("duplicate field `key`"));
}

#[test]
fn dataset_headers_must_be_objects_even_when_unselected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("headers.jsonl");
    for (row, reason) in [
        (r#"[10,["p:x"]]"#, "expected IFEval dataset row object"),
        (r#"[11,["a"]]"#, "expected IFEval dataset row object"),
        (
            r#"{"key":10,"instruction_id_list":[],"instruction_id_list":["a"]}"#,
            "duplicate field `instruction_id_list`",
        ),
    ] {
        fs::write(&path, format!("\n{row}\n")).unwrap();
        for odd_only in [false, true] {
            let err = visit_ifeval_dataset(&path, odd_only, |_, _| panic!("invalid row selected"))
                .unwrap_err();
            let diagnostic = format!("{err:#}");
            assert!(
                diagnostic.contains("headers.jsonl:2") && diagnostic.contains(reason),
                "{diagnostic}"
            );
        }
    }
}

#[test]
fn dataset_field_errors_identify_the_field_without_the_payload() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("headers.jsonl");
    for (row, required) in [
        (
            r#"{"key":"SEALED_CANARY","instruction_id_list":["a"]}"#,
            "expected integer `key`",
        ),
        (
            r#"{"key":11,"instruction_id_list":"SEALED_CANARY"}"#,
            "`instruction_id_list` to be an array of strings",
        ),
        (
            r#"{"key":11,"instruction_id_list":[{"SEALED_CANARY":1}]}"#,
            "`instruction_id_list` to be an array of strings",
        ),
        (
            r#"{"key":11,"instruction_id_list":[]}"#,
            "empty `instruction_id_list` for selected IFEval key=11",
        ),
    ] {
        fs::write(&path, format!("\n{row}\n")).unwrap();
        for odd_only in [true, false] {
            let err = visit_ifeval_dataset(&path, odd_only, |_, _| panic!("invalid row selected"))
                .unwrap_err();
            let diagnostic = format!("{err:#}");
            assert!(diagnostic.contains("headers.jsonl:2") && diagnostic.contains(required));
            assert!(err
                .chain()
                .all(|cause| !cause.to_string().contains("SEALED_CANARY")));
        }
    }
}

#[test]
fn dataset_requires_exact_selected_key_count() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ifeval.jsonl");
    for (odd_only, expected) in [(false, 541), (true, 299)] {
        for observed in [expected - 1, expected, expected + 1] {
            let data: String = (0..observed)
                .map(|index| {
                    let key = 2 * index + 1;
                    format!("{{\"key\":{key},\"instruction_id_list\":[\"a\",\"b\"]}}\n")
                })
                .collect();
            fs::write(&path, data).unwrap();
            let result = visit_ifeval_dataset(&path, odd_only, |_, _| Ok(()));
            if observed == expected {
                let counts = result.unwrap();
                assert_eq!(counts.len(), expected);
                assert!(counts.values().all(|count| *count == 2));
            } else {
                let diagnostic = result.unwrap_err().to_string();
                assert!(diagnostic.contains(&format!("exactly {expected} selected keys")));
                assert!(diagnostic.contains(&format!("found {observed}")));
            }
        }
    }
}

#[test]
fn odd_import_audits_unselected_rows_before_staging() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("import.jsonl");
    let output = dir.path().join("staged.jsonl");
    let odd = BTreeMap::from([(11, 1)]);
    let selected = r#"{"response": "r", "key":11, "finish":" EOS "}"#;
    let unselected = r#"{"key":12,"response":"r","finish":"stop","finish":"length"}"#;
    fs::write(&input, format!("{selected}\n\n{unselected}\n")).unwrap();
    let err = stage_ifeval_mux_generations(&input, &output, Some(&odd), 1).unwrap_err();
    let diagnostic = format!("{err:#}");
    assert!(diagnostic.contains("import.jsonl:3"), "{diagnostic}");
    assert!(
        diagnostic.contains("duplicate audited field `finish`"),
        "{diagnostic}"
    );
    assert!(!output.exists());

    let discarded = r#"{"key":12,"response":"r"}"#;
    for (first, invalid, reason) in [
        (
            selected,
            r#"{"key":12,"response":"r","finish":null}"#,
            "invalid `finish`",
        ),
        (
            selected,
            r#"{"key":12,"response":"r","finish":"SEALED_CANARY"}"#,
            "invalid `finish`",
        ),
        (
            discarded,
            r#"{"key":11,"response":"r"}"#,
            "invalid `finish`",
        ),
        (
            selected,
            r#"{"key":"SEALED_CANARY","response":"r"}"#,
            "expected integer `key`",
        ),
    ] {
        fs::write(&input, format!("{first}\n\n{invalid}\n")).unwrap();
        let err = stage_ifeval_mux_generations(&input, &output, Some(&odd), 1).unwrap_err();
        let diagnostic = format!("{err:#}");
        assert!(diagnostic.contains("import.jsonl:3") && diagnostic.contains(reason));
        assert!(err
            .chain()
            .all(|cause| !cause.to_string().contains("SEALED_CANARY")));
        assert!(!output.exists());
    }

    fs::write(&input, format!("\u{2003}{selected}\u{a0}\n{discarded}\n")).unwrap();
    stage_ifeval_mux_generations(&input, &output, Some(&odd), 1).unwrap();
    assert_eq!(fs::read_to_string(output).unwrap(), format!("{selected}\n"));
}

#[test]
fn raw_ifeval_row_rejects_duplicate_fields_before_grading() {
    let dir = tempfile::tempdir().unwrap();
    let score = dir.path().join("score.json");
    let expected = BTreeMap::from([(
        11,
        ExpectedIfEvalRow {
            instruction_count: 1,
            finish_kind: "stop".into(),
            resp_sha256: sha256_hex_str(""),
            ntok: 1,
        },
    )]);
    let fields = r#""key":11,"strict":[true],"loose":[true],"finish":" EOS ","ntok":1,"resp_sha256":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855""#;
    fs::write(&score, format!(r#"{{"rows":[{{{fields}}}]}}"#)).unwrap();
    assert_eq!(
        parse_and_hash_ifeval_reduced(&score, expected.clone())
            .unwrap()
            .0[0]
            .finish_kind,
        "stop"
    );
    for (field, duplicate) in [
        ("ntok", r#""ntok":99"#),
        ("resp_sha256", r#""resp_sha256":"bad""#),
        ("finish", r#""finish":null"#),
        ("key", r#""key":99"#),
        ("strict", r#""strict":[]"#),
        ("loose", r#""loose":[false]"#),
    ] {
        fs::write(&score, format!(r#"{{"rows":[{{{duplicate},{fields}}}]}}"#)).unwrap();
        let err = parse_and_hash_ifeval_reduced(&score, expected.clone()).unwrap_err();
        assert!(
            format!("{err:#}").contains(&format!("duplicate audited field `{field}`")),
            "{err:#}"
        );
    }
}

#[test]
fn invalid_generation_counts_fail_before_reduction() {
    use serde_json::json;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("generation.jsonl");
    for invalid in [
        json!(null),
        json!(-1),
        json!(1.5),
        json!("SEALED"),
        json!(true),
        json!(0),
    ] {
        let row = json!({"key":11, "response":"SEALED", "finish":"length", "ntok":invalid});
        fs::write(&path, row.to_string()).unwrap();
        let err = audit_ifeval_generations(&path, BTreeMap::from([(11, 1)])).unwrap_err();
        let diagnostic = format!("{err:#}");
        assert!(diagnostic.contains("ntok") && !diagnostic.contains("SEALED"));
    }
}

#[test]
fn reducer_must_preserve_each_generated_finish_by_key() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let run = dir.path().join("generation.jsonl");
    let score = dir.path().join("score.json");
    let counts = BTreeMap::from([(11, 1), (12, 1)]);
    let length = r#"{"key":11,"finish":" MAX_TOKENS ","response":"🚀\nλ","ntok":2}"#;
    let stop = r#"{"key":12,"finish":"stop","response":"x","ntok":1}"#;
    for (rows, reason) in [
        (length.to_owned(), "missing IFEval generation key=12"),
        (
            format!("{length}\n{length}"),
            "repeated IFEval generation key=11",
        ),
        (
            format!("{length}\n{{\"key\":12}}"),
            "invalid `finish` in IFEval row key=12",
        ),
    ] {
        fs::write(&run, rows).unwrap();
        let err = audit_ifeval_generations(&run, counts.clone()).unwrap_err();
        assert!(format!("{err:#}").contains(reason), "{err:#}");
    }
    fs::write(&run, format!("{length}\n{stop}")).unwrap();
    let expected = audit_ifeval_generations(&run, counts).unwrap();
    let grade = |rows| {
        fs::write(&score, json!({"rows": rows}).to_string()).unwrap();
        parse_and_hash_ifeval_reduced(&score, expected.clone())
    };
    let row = |key: i64, finish: &str| {
        json!({"key":key, "strict":[true], "finish":finish,
            "ntok":if key == 11 { 2 } else { 1 }, "resp_sha256":sha256_hex_str(if key == 11 { "🚀\nλ" } else { "x" })})
    };
    for field in ["resp_sha256", "ntok"] {
        let mut changed = row(11, "length");
        changed[field] = row(12, "stop")[field].clone();
        assert_eq!(
            grade(vec![row(12, "stop"), changed])
                .unwrap_err()
                .to_string(),
            format!(
                "mismatched `{field}` for IFEval key_sha256={}",
                sha256_hex_str("ifeval:11")
            )
        );
    }
    let (verdicts, _) = grade(vec![row(12, " EOS "), row(11, "length")]).unwrap();
    assert_eq!(
        [&verdicts[0].finish_kind, &verdicts[1].finish_kind],
        ["stop", "length"]
    );
    for (rows, reason) in [
        (
            vec![row(11, "stop"), row(12, "length")],
            "expected length, observed stop",
        ),
        (vec![row(12, "stop")], "missing reduced IFEval row key=11"),
        (
            vec![row(11, "length"), row(11, "length")],
            "repeated reduced IFEval row key=11",
        ),
    ] {
        let diagnostic = format!("{:#}", grade(rows).unwrap_err());
        assert!(
            diagnostic.contains(reason) && diagnostic.contains("key=11"),
            "{diagnostic}"
        );
    }
}

#[test]
fn reduced_instruction_vectors_must_match_the_pinned_prompt() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let run = dir.path().join("generation.jsonl");
    fs::write(
        &run,
        r#"{"key":11,"finish":" EOS ","response":"x","ntok":5}"#,
    )
    .unwrap();
    let expected = audit_ifeval_generations(&run, BTreeMap::from([(11, 2)])).unwrap();
    let score = dir.path().join("score.json");
    let parse = |row| {
        fs::write(&score, serde_json::to_vec(&json!({"rows": [row]})).unwrap()).unwrap();
        parse_and_hash_ifeval_reduced(&score, expected.clone())
    };
    let valid = json!({"key": 11, "strict": [true, false], "finish": "stop",
                           "ntok": 5, "resp_sha256": sha256_hex_str("x")});
    assert!(parse(valid.clone()).is_ok());
    let mut bad_finish = valid.clone();
    bad_finish["finish"] = json!("private-scorer-value");
    let diagnostic = format!("{:#}", parse(bad_finish).unwrap_err());
    for required in [
        "key=11",
        score.to_str().unwrap(),
        super::super::FINISH_GUIDANCE,
    ] {
        assert!(diagnostic.contains(required), "{diagnostic}");
    }
    assert!(!diagnostic.contains("private-scorer-value"));
    for field in ["strict", "loose"] {
        let mut non_boolean = valid.clone();
        non_boolean[field] = json!([true, "SEALED_RESPONSE_CANARY"]);
        let diagnostic = format!("{:#}", parse(non_boolean).unwrap_err());
        assert!(diagnostic.contains(&format!("{field}[1]")) && diagnostic.contains("key=11"));
        assert!(!diagnostic.contains("SEALED_RESPONSE_CANARY"));
        for observed_len in [0, 1, 3] {
            let mut row = valid.clone();
            row[field] = json!(vec![true; observed_len]);
            let err = parse(row).unwrap_err().to_string();
            for required in [
                field,
                "key=11",
                "expected_inst_count=2",
                &format!("observed_len={observed_len}"),
            ] {
                assert!(err.contains(required), "{err}");
            }
        }
    }
    let mut malformed = valid.clone();
    malformed["loose"] = json!(false);
    assert!(parse(malformed)
        .unwrap_err()
        .to_string()
        .contains("non-array `loose`"));
    let mut unknown = valid;
    unknown["key"] = json!(12);
    let err = parse(unknown).unwrap_err().to_string();
    assert!(err.contains("unknown") && err.contains("key=12"), "{err}");
}

#[test]
fn ifeval_odd299_csv_keys_and_string_finish_contract() {
    let tmp = tempfile::TempDir::new().unwrap();
    let (wsm, ckpt, custody) = setup_mock_repo_and_ckpt(tmp.path());

    let data_dir = wsm.join("ifeval/data");
    let transfer_dir = wsm.join("ifeval/transfer");
    fs::create_dir_all(&data_dir).unwrap();
    fs::create_dir_all(&transfer_dir).unwrap();

    // 541 synthetic rows in ifeval.jsonl: 299 odd keys (1001, 1003, ..) + 242 even keys (2000, 2002, ..).
    let mut ifeval_jsonl = String::new();
    for i in 0..299usize {
        let k = 1001 + (i as i64) * 2;
        ifeval_jsonl.push_str(&format!(r#"{{"key":{k},"instruction_id_list":["p:x"]}}"#));
        ifeval_jsonl.push('\n');
    }
    for i in 0..242usize {
        let k = 2000 + (i as i64) * 2;
        ifeval_jsonl.push_str(&format!(r#"{{"key":{k},"instruction_id_list":["p:x"]}}"#));
        ifeval_jsonl.push('\n');
    }
    fs::write(data_dir.join("ifeval.jsonl"), ifeval_jsonl).unwrap();

    // Mock run_t.py mirrors WSM run_t.py:23 (`ks = set(map(int, a.keys.split(',')))`).
    fs::write(
            transfer_dir.join("run_t.py"),
            r#"import argparse, json
ap = argparse.ArgumentParser()
ap.add_argument('data'); ap.add_argument('out'); ap.add_argument('--mode', default='plain')
ap.add_argument('--bs', type=int, default=32); ap.add_argument('--max_new', type=int, default=2048)
ap.add_argument('--keys', default='')
a = ap.parse_args()
docs = [json.loads(l) for l in open(a.data) if l.strip()]
if a.keys:
    ks = set(map(int, a.keys.split(',')))
    docs = [d for d in docs if d['key'] in ks]
with open(a.out, 'w') as f:
    for idx, d in enumerate(docs):
        fin = 'stop' if idx % 3 != 0 else 'length'
        f.write(json.dumps({'key': d['key'], 'response': f'r_{d["key"]}', 'finish': fin, 'ntok': 25}) + '\n')
"#,
        )
        .unwrap();

    fs::write(
        transfer_dir.join("reduce_seeded.py"),
        r#"import hashlib, json, sys
docs = {json.loads(l)['key']: json.loads(l) for l in open(sys.argv[1]) if l.strip()}
rows = []
for l in open(sys.argv[2]):
    if not l.strip(): continue
    r = json.loads(l); k = int(r['key']); _ = docs[k]
    rows.append({
        'key': k,
        'strict': [r['finish'] == 'stop'],
        'finish': r['finish'],
        'ntok': r['ntok'],
        'resp_sha256': hashlib.sha256(r['response'].encode()).hexdigest(),
    })
json.dump({'n': len(rows), 'rows': rows}, open(sys.argv[3], 'w'))
"#,
    )
    .unwrap();

    let saved_verdicts_path = custody.join("verdicts/ifeval_odd299.json");
    let rep = execute_custody_eval(&CustodyEvalConfig {
        wsm_repo_dir: wsm,
        checkpoint_dir: ckpt,
        custody_root: custody.clone(),
        campaign_id: "camp_ifeval".to_string(),
        arm_slug: "stock_odd299".to_string(),
        suite: WsmSuiteKind::IfEvalOdd299,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        control_arm_verdict_paths: BTreeMap::new(),
        save_verdicts_json: Some(saved_verdicts_path.clone()),
        row_a2_mux_generations_path: None,
        model_family: None,
        cartridge_path: None,
        register_mux_json_path: None,
        tensor_vm_bundle_dir: None,
        out_aggregate_json: None,
    })
    .expect("IfEvalOdd299 custody eval must succeed");

    assert_eq!(rep.observed_item_count, 299);
    assert!(
        (rep.strata_scores_pct["ifeval_truncation_pct"] - (100.0 * 100.0 / 299.0)).abs() < 1e-9
    );
    let verdicts: Vec<HashedCustodyItemVerdict> =
        serde_json::from_slice(&fs::read(&saved_verdicts_path).unwrap()).unwrap();
    assert_eq!(verdicts.len(), 299);
    let len_count = verdicts
        .iter()
        .filter(|v| v.finish_kind == "length")
        .count();
    let stop_count = verdicts.iter().filter(|v| v.finish_kind == "stop").count();
    assert_eq!(len_count, 100);
    assert_eq!(stop_count, 199);

    // Boolean `finish` or `finish == "length"` with missing/zero `ntok` (C2 witness) must fail closed!
    let bad_score = tmp.path().join("bad_bool_finish.json");
    fs::write(
        &bad_score,
        r#"{"rows":[{"key":1001,"strict":[true],"finish":false,"ntok":10,"resp_sha256":"00"}]}"#,
    )
    .unwrap();
    let expected = BTreeMap::from([(
        1001,
        ExpectedIfEvalRow {
            instruction_count: 1,
            finish_kind: "length".into(),
            resp_sha256: "a".repeat(64),
            ntok: 10,
        },
    )]);
    assert!(parse_and_hash_ifeval_reduced(&bad_score, expected.clone()).is_err());

    let missing_ntok = tmp.path().join("missing_ntok.json");
    let sha64 = "a".repeat(64);
    fs::write(
            &missing_ntok,
            format!(r#"{{"rows":[{{"key":1001,"strict":[true],"finish":"length","resp_sha256":"{sha64}"}}]}}"#),
        )
        .unwrap();
    assert!(parse_and_hash_ifeval_reduced(&missing_ntok, expected).is_err());

    // A8 witnesses: `-Base` / template-less checkpoint rejected; non-`<think>` ChatML omits `<think>` suffix; Qwen3 Chat includes it.
    let doc = serde_json::json!({
        "system": "sys",
        "history": [{"role": "user", "content": "u0"}, {"role": "assistant", "content": "a0"}],
        "prompt": "final q"
    });
    let render = |dir: &Path| -> Result<String> {
        format_ifeval_doc(&doc, &CheckpointChatTemplateStyle::read(dir, None)?)
    };
    let base_ckpt = tmp.path().join("Qwen3-0.6B-Base");
    fs::create_dir_all(&base_ckpt).unwrap();
    assert!(render(&base_ckpt).is_err());

    let no_tmpl_ckpt = tmp.path().join("qwen_notmpl");
    fs::create_dir_all(&no_tmpl_ckpt).unwrap();
    fs::write(
        no_tmpl_ckpt.join("tokenizer_config.json"),
        r#"{"tokenizer_class":"Qwen2Tokenizer"}"#,
    )
    .unwrap();
    assert!(render(&no_tmpl_ckpt).is_err());

    let plain_chat_ckpt = tmp.path().join("qwen_chat_nothink");
    fs::create_dir_all(&plain_chat_ckpt).unwrap();
    fs::write(
            plain_chat_ckpt.join("tokenizer_config.json"),
            r#"{"chat_template":"{% for m in messages %}{{ '<|im_start|>' ~ m.role ~ '\\n' ~ m.content ~ '<|im_end|>\\n' }}{% endfor %}{{ '<|im_start|>assistant\\n' }}"}"#,
        )
        .unwrap();
    let plain_rendered =
        render(&plain_chat_ckpt).unwrap();
    assert!(plain_rendered.ends_with("<|im_start|>assistant\n"));
    assert!(!plain_rendered.contains("<think>"));

    let qwen3_chat_ckpt = tmp.path().join("qwen3_chat");
    fs::create_dir_all(&qwen3_chat_ckpt).unwrap();
    fs::write(
        qwen3_chat_ckpt.join("tokenizer_config.json"),
        r#"{"chat_template":"{% for m in messages %}{{ m.content }}{% endfor %}{{ '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}"}"#,
    )
    .unwrap();
    let qwen3_rendered =
        render(&qwen3_chat_ckpt).unwrap();
    assert!(qwen3_rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}

#[test]
fn phi_and_falcon_use_checkpoint_role_markers_whitespace_and_prefixes() {
    let tmp = tempfile::tempdir().unwrap();
    let phi = r#"{% for m in messages %}{{ '<|' ~ m.role ~ '|>' ~ m.content ~ '<|end|>' }}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}"#;
    let falcon = r#"{% for m in messages %}{{ '<|' ~ m.role ~ '|>\n' ~ m.content.strip() ~ eos_token ~ '\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}"#;
    let config = serde_json::json!({
        "eos_token": {"content": "<|endoftext|>"},
        "chat_template": [{"name":"default","template":phi}],
    });
    fs::write(tmp.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    let style = CheckpointChatTemplateStyle::read(tmp.path(), Some("microsoft/Phi-4-mini-instruct")).unwrap();
    let named = tmp.path().join("chat_templates");
    fs::create_dir(&named).unwrap();
    fs::write(named.join("tool_use.jinja"), "unused").unwrap();
    assert!(CheckpointChatTemplateStyle::read(tmp.path(), None).is_err());
    let doc = serde_json::json!({
        "system":"scope",
        "history":[{"role":"user","content":"A"},{"role":"assistant","content":"B"}],
        "prompt":"C",
    });
    assert_eq!(format_ifeval_doc(&doc, &style).unwrap(),
        "<|system|>scope<|end|><|user|>A<|end|><|assistant|>B<|end|><|user|>C<|end|><|assistant|>");
    assert_eq!(style.render_prompt("x", "Derivation: ").unwrap(), "<|user|>x<|end|><|assistant|>Derivation: ");

    fs::write(tmp.path().join("chat_template.jinja"), falcon).unwrap();
    let style = CheckpointChatTemplateStyle::read(tmp.path(), Some("tiiuae/Falcon3-3B-Instruct")).unwrap();
    assert_eq!(style.render_prompt(" A ", "Answer: ").unwrap(),
        "<|user|>\nA<|endoftext|>\n<|assistant|>\nAnswer: ");
}


#[test]
fn checkpoint_role_witness_uses_rendered_output_and_skips_rejected_optional_roles() {
    use portia_arch::model_identity::CheckpointChatTemplate;
    let src = r#"{# <|system|> #}{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('no system') }}{% endif %}{% if tools %}<|start_header_id|>{% endif %}{{ '<|' ~ m.role ~ '|>' ~ m.content }}{% endfor %}"#;
    let template = CheckpointChatTemplate::compile(src, None).unwrap();
    let surfaces = template.role_boundary_surfaces().unwrap();
    for marker in ["<|user|>", "<|assistant|>", "<|tool|>"] {
        assert!(surfaces.iter().any(|s| s.contains(marker)));
    }
    for absent in ["<|system|>", "<|start_header_id|>", "PortiaNeutralMessage"] {
        assert!(!surfaces.iter().any(|s| s.contains(absent)));
    }
}
