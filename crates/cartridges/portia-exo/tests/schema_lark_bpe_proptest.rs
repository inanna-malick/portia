//! `portia-exo::schema` verification suite (`13`-channel Special-Token ISA):
//! - Byte-0 `EXO_TOOL_DECLARE_JSON` exact catamorphism parity against `portia_core::exo::EXO_TOOL_DECLARE_XML`,
//! - Exhaustive `7! = 5,040` `rg` key-order permutations (`GrammarVerifier` + `parse_channel_payload` on direct `{...}`),
//! - All `13` `ExoChannel` opcodes `collapse_frames` key-permuted wire JSON round-trip (`null` optionals, `./` & trailing `/` paths, `OwnedPathSet` plain arrays, & straddled-BPE token-partition fuzzing),
//! - `L(FoldFluentLark) == L(parse_fold_program)` across single/double quotes, `\b`/`\f` escapes, `#` comments, trailing commas, and bracket slice syntax,
//! - Strict negative rejection (duplicate keys, missing required, unknown/XOR keys, lone UTF-16 surrogates, NUL, `old == new`, `lo > hi`, path traversal).

use portia_core::exo::ExoWireProfile::LegacyJson;
use lark_bpe_proptest::strategies::arb_token_partition_for_bytes;
use lark_bpe_proptest::{
    shannon_entropy_weighted_kl_from_logits, GrammarAuditSuite, GrammarUnderTest, GrammarVerifier,
    TokenLocusKind, TokenizerHarness,
};
use portia_core::proptest_support::arb_hostile_json_string;
use portia_exo::schema::{compile_fold_fluent_lark, sample_permuted_tool_wire_json};
use portia_exo::{
    all_exo_tool_schemas, compile_tool_unordered_lark, exo_tool_schema, parse_channel_payload,
    parse_fold_program, render_exo_tool_declare_json, ExoChannel, ExoToolCall, FoldRequest,
    ModelVisibleToolError, OwnedPathSet, PythonRequest, RgRequest, WorkspaceRelPath,
    EXO_TOOL_DECLARE_JSON,
};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

fn next_permutation<T: Ord>(slice: &mut [T]) -> bool {
    if slice.len() < 2 {
        return false;
    }
    let mut i = slice.len() - 1;
    while i > 0 && slice[i - 1] >= slice[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = slice.len() - 1;
    while slice[j] <= slice[i - 1] {
        j -= 1;
    }
    slice.swap(i - 1, j);
    slice[i..].reverse();
    true
}

fn arb_workspace_rel_path() -> BoxedStrategy<WorkspaceRelPath> {
    let seg = prop_oneof![
        "[a-zA-Z0-9_-]{1,10}",
        "\\.[a-zA-Z0-9_-]{1,8}",
        "[a-zA-Z0-9]{1,5} [a-zA-Z0-9_-]{1,5}\\.py",
        "mod_[\\u{00e9}\\u{03b1}\\u{03b2}a-z]{1,5}\\.rs",
    ];
    prop_oneof![
        1 => Just(WorkspaceRelPath::root_dot()),
        5 => proptest::collection::vec(seg, 1..=3).prop_map(|parts| {
            WorkspaceRelPath::new(parts.join("/")).unwrap_or_else(|_| WorkspaceRelPath::root_dot())
        }),
    ]
    .boxed()
}

fn arb_any_channel_wire() -> BoxedStrategy<(ExoChannel, String)> {
    proptest::strategy::Union::new(
        all_exo_tool_schemas()
            .into_iter()
            .map(|def| {
                let ch = def.channel;
                (
                    any::<u64>(),
                    proptest::collection::vec(arb_hostile_json_string(), 1..=4),
                )
                    .prop_map(move |(seed, pool)| {
                        (ch, sample_permuted_tool_wire_json(&def, seed, &pool))
                    })
                    .boxed()
            })
            .collect::<Vec<_>>(),
    )
    .boxed()
}

fn arb_fold_quoted_str() -> BoxedStrategy<String> {
    (arb_hostile_json_string(), any::<bool>())
        .prop_map(|(mut raw, single_quote)| {
            raw.retain(|c| c != '\0');
            if single_quote {
                let mut out = String::from("'");
                for ch in raw.chars() {
                    match ch {
                        '\\' => out.push_str("\\\\"),
                        '\'' => out.push_str("\\'"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        '\u{0008}' => out.push_str("\\b"),
                        '\u{000c}' => out.push_str("\\f"),
                        other => out.push(other),
                    }
                }
                out.push('\'');
                out
            } else {
                serde_json::to_string(&raw).unwrap()
            }
        })
        .boxed()
}

#[test]
fn exo_declare_json_and_three_way_schema_parity_invariants_hold() {
    let rendered = render_exo_tool_declare_json();
    assert_eq!(rendered, EXO_TOOL_DECLARE_JSON);
    assert_eq!(EXO_TOOL_DECLARE_JSON, portia_core::exo::EXO_TOOL_DECLARE_XML);

    let parsed_decl: Vec<serde_json::Value> =
        serde_json::from_str(&rendered).expect("valid declare JSON array");
    assert_eq!(parsed_decl.len(), 13);
    let by_name: BTreeMap<&str, &serde_json::Value> = parsed_decl
        .iter()
        .map(|v| (v["name"].as_str().unwrap(), v))
        .collect();

    // `fold` declares plain-text string parameters (matching `FoldFluentLark` at token 0), never `{"script":...}`.
    assert_eq!(by_name["fold"]["parameters"]["type"], "string");
    // Array `items`, enum hints, and `OwnedPathSet` `anyOf` are preserved in Byte-0 `EXO_TOOL_DECLARE_XML`.
    assert_eq!(
        by_name["commit"]["parameters"]["properties"]["verify_cmd"]["items"]["type"],
        "string"
    );
    let fork_params = &by_name["fork"]["parameters"]["properties"];
    assert!(fork_params["kind"]["enum"].as_array().is_some_and(|e| e.len() == 3));
    let sub_props = &fork_params["subtasks"]["items"]["properties"];
    assert!(sub_props["owned_paths"]["anyOf"]
        .as_array()
        .is_some_and(|a| a.len() == 3));
    assert!(sub_props["boot_mode"]["properties"]["mode"]["enum"]
        .as_array()
        .is_some_and(|m| m.len() == 2));

    for def in all_exo_tool_schemas() {
        let compiled = compile_tool_unordered_lark(&def).expect("Held-Karp Lark compile");
        assert!(
            !compiled.lark_source.contains("{0,"),
            "forbidden bounded counter unrolling in {} Lark:\n{}",
            def.channel,
            compiled.lark_source
        );
        assert!(
            !compiled.lark_source.contains("{\"name\":"),
            "15-token ISA Lark must start directly on JSON object without wrapper:\n{}",
            compiled.lark_source
        );
        if def.channel == ExoChannel::Rg {
            assert_eq!(compiled.subset_rule_count, 128);
        }
    }

    let fold_lark = compile_fold_fluent_lark();
    assert!(!fold_lark.lark_source.contains("{0,"));

    // Verify optional `null`, `./` & trailing `/` path normalization, `OwnedPathSet` plain arrays, and `Python` dict literal:
    let tok = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").expect("byte tok");
    for (ch, wire, check) in [
        (
            ExoChannel::Rg,
            r#"{"pat":"fn","path":"./src/sub/","glob":null,"max_hits":null,"offset":null,"case_insensitive":null,"context_lines":null}"#,
            1u8,
        ),
        (
            ExoChannel::Read,
            r#"{"path":"./","lo":null,"hi":20}"#,
            2u8,
        ),
        (
            ExoChannel::Fork,
            r#"{"kind":null,"subtasks":[{"name":"impl/a","role_stance":"implementer","boot_mode":null,"owned_paths":["./src/","tests"],"contract":"ok"}]}"#,
            3u8,
        ),
        (
            ExoChannel::Fork,
            r#"{"subtasks":[{"name":"rev/a","role_stance":"reviewer","owned_paths":"*","contract":"audit"}]}"#,
            4u8,
        ),
    ] {
        let lark = compile_tool_unordered_lark(&exo_tool_schema(ch))
            .unwrap()
            .lark_source;
        let verifier = GrammarVerifier::new(tok.clone(), GrammarUnderTest::Lark(lark)).unwrap();
        assert!(
            verifier.verify_string_greedy(wire).unwrap().is_accepted(),
            "Lark rejected valid {ch} wire: {wire}"
        );
        let decoded =
            parse_channel_payload(LegacyJson, ch, wire).expect("strict decode must match Lark");
        match (check, decoded) {
            (1, ExoToolCall::Rg(req)) => assert_eq!(req.path.as_str(), "src/sub"),
            (2, ExoToolCall::Read(req)) => {
                assert_eq!(req.spans.as_slice()[0].path.as_str(), ".");
                assert_eq!(req.spans.as_slice()[0].lo, None);
                assert_eq!(req.spans.as_slice()[0].hi, Some(20));
            }
            (3, ExoToolCall::Fork(req)) => {
                let expected: BTreeSet<WorkspaceRelPath> = ["src", "tests"]
                    .into_iter()
                    .map(|p| WorkspaceRelPath::new(p).unwrap())
                    .collect();
                assert_eq!(
                    req.subtasks.as_slice()[0].owned_paths,
                    OwnedPathSet::Prefixes(expected)
                );
            }
            (4, ExoToolCall::Fork(req)) => {
                assert_eq!(
                    req.subtasks.as_slice()[0].owned_paths,
                    OwnedPathSet::Unrestricted
                );
            }
            other => panic!("unexpected decoded variant: {other:?}"),
        }
    }

    // `Python` raw dict literal `{...}` without `"source"` is preserved verbatim as Python source!
    let raw_py_dict = r#"{"alpha": 1, "beta": [2, 3]}"#;
    assert_eq!(
        parse_channel_payload(LegacyJson, ExoChannel::Python, raw_py_dict)
            .expect("python raw dict"),
        ExoToolCall::Python(PythonRequest {
            source: raw_py_dict.to_string(),
            timeout_ms: None,
        })
    );
    assert_eq!(
        parse_channel_payload(
            LegacyJson,
            ExoChannel::Python,
            r#"{"source":"x = 42","timeout_ms":null}"#
        )
        .expect("python json"),
        ExoToolCall::Python(PythonRequest {
            source: "x = 42".to_string(),
            timeout_ms: None,
        })
    );
}

#[test]
fn fold_fluent_kleene_star_lark_and_first_unforced_locus_hold() {
    let tok = TokenizerHarness::synthetic_byte_bpe(
        &[
            b"{\"pat\":\"".to_vec(),
            b"ctx.".to_vec(),
            b"keep_goal()".to_vec(),
            b"keep_last_turns(".to_vec(),
            b".build()".to_vec(),
        ],
        b"<eos>",
    )
    .expect("tok");

    let fold_lark = compile_fold_fluent_lark().lark_source;
    let fold_verifier =
        GrammarVerifier::new(tok.clone(), GrammarUnderTest::Lark(fold_lark.clone())).unwrap();

    let must_accept = vec![
        "ctx.keep_goal().h2(\"Summary\", \"Fixed parser\").pin_file(\"./src/lib.rs\", 10, 40).trim_thinking(t0, \"explore\", \"isolated bug\").drop_sections_except(\"t1\", [\"plan\",]).keep_last_turns(2).build()".to_string(),
        "(ctx.keep_goal().h2(title='Plan', body='Done\\'s\\b\\f\\t').pin_file(path='pkg/a.py', lo=5, hi=25).keep_last_turns(keep_last=1).build()) # trailing comment".to_string(),
        "[kv=4820 turns=t0..=t4 collapsible=5]\n# comment line\nctx.keep_goal().trim_thinking(turn=t2, slug='dead_end', summary='pruned').keep_last_turns(turns=3).build()".to_string(),
        "[kv=28766 turns=t0..=t11 collapsible=12 dirty@HEAD=[src/a.rs, src/b.rs] neglected_clauses=[c12, c17, c18, c19, c25, c28, c29, c31]]\ndel ctx.t0..=t8\n".to_string(),
        "del ctx.t0..=t2; ctx.t3['./src/lib.rs'].slice(lo=1, hi=12); ctx.t3.trim_thinking('explore', 'short'); ctx.t4.drop_sections_except(['plan', 'diff',])".to_string(),
        "del ctx.before_last(turns=2)\ndel ctx.t3.thinking['scratch']\ndel ctx.t3.thinking[-2:]\ndel ctx.t4.thinking[:]".to_string(),
    ];
    let must_reject = vec![
        String::new(),
        "ctx.build()".to_string(),
        "ctx.keep_goal()".to_string(),
        "del ctx.goal".to_string(),
        "del ctx.system".to_string(),
        "del ctx.t0..=t2.thinking[\"plan\"]".to_string(),
        "ctx.pin_file(\"../escape.py\", 1, 5).build()".to_string(),
        "ctx.pin_file(\"a.py\", 0, 5).build()".to_string(),
        "ctx.keep_last_turns(-1).build()".to_string(),
        "ctx.trim_thinking(t0, \"   \", \"x\").build()".to_string(),
        r#"{"name":"fold","args":{"script":"ctx.keep_goal().build()"}}"#.to_string(),
    ];
    let fold_suite = GrammarAuditSuite {
        name: "fold_fluent_kleene_star_audit".into(),
        grammar: GrammarUnderTest::Lark(fold_lark),
        must_accept: must_accept.clone(),
        must_reject: must_reject.clone(),
        max_step_micros_budget: 100_000,
    };
    fold_verifier.verify_batch_suite(&fold_suite).unwrap();

    for valid in &must_accept {
        let call = parse_channel_payload(LegacyJson, ExoChannel::Fold, valid)
            .expect("fold channel payload");
        let ExoToolCall::Fold(req) = call else {
            panic!("expected ExoToolCall::Fold");
        };
        assert!(
            parse_fold_program(&req.script).is_ok(),
            "L(FoldFluentLark) must parse cleanly under parse_fold_program: {}",
            req.script
        );
    }
    for invalid in &must_reject {
        if let Ok(ExoToolCall::Fold(req)) =
            parse_channel_payload(LegacyJson, ExoChannel::Fold, invalid)
        {
            assert!(
                parse_fold_program(&req.script).is_err(),
                "invalid FoldFluentLark string must also fail parse_fold_program: {invalid}"
            );
        }
    }
    let json_fold = parse_channel_payload(
        LegacyJson,
        ExoChannel::Fold,
        r#"{"script":"ctx.keep_goal().keep_last_turns(0).build()"}"#,
    )
    .expect("permissive JSON fold payload");
    assert_eq!(
        json_fold,
        ExoToolCall::Fold(FoldRequest {
            script: "ctx.keep_goal().keep_last_turns(0).build()".to_string()
        })
    );

    let rg_lark = compile_tool_unordered_lark(&exo_tool_schema(ExoChannel::Rg))
        .unwrap()
        .lark_source;
    let rg_verifier = GrammarVerifier::new(tok, GrammarUnderTest::Lark(rg_lark)).unwrap();
    let rg_part = rg_verifier
        .classify_string_unforced(r#"{"pat":"alpha"}"#)
        .unwrap();
    assert!(!rg_part.choice_indices.is_empty());
    assert_eq!(
        rg_part.steps[rg_part.choice_indices[0]].kind,
        TokenLocusKind::UnforcedChoice
    );
    let rg_div = rg_verifier
        .first_unforced_divergence_strings(r#"{"pat":"alpha"}"#, r#"{"pat":"bravo"}"#)
        .unwrap()
        .expect("divergent rg trajectories must report FirstUnforcedLocus");
    assert!(rg_div.allowed_token_count >= 2);
    assert_ne!(rg_div.pass_token_id, rg_div.fail_token_id);

    let fold_div = fold_verifier
        .first_unforced_divergence_strings(
            "ctx.keep_goal().build()",
            "ctx.keep_last_turns(2).build()",
        )
        .unwrap()
        .expect("divergent fold builder trajectories must report FirstUnforcedLocus");
    assert!(fold_div.allowed_token_count >= 2);
    assert_ne!(fold_div.pass_token_id, fold_div.fail_token_id);

    let kl_unforced_only =
        shannon_entropy_weighted_kl_from_logits(&[(&[0.0, 0.0], &[1.5, -1.5])]).unwrap();
    let kl_with_forced_syntax = shannon_entropy_weighted_kl_from_logits(&[
        (&[0.0, f64::NEG_INFINITY], &[0.0, f64::NEG_INFINITY]),
        (&[0.0, 0.0], &[1.5, -1.5]),
        (&[f64::NEG_INFINITY, 0.0], &[f64::NEG_INFINITY, 0.0]),
    ])
    .unwrap();
    assert!(
        (kl_unforced_only.weighted_kl_nats - kl_with_forced_syntax.weighted_kl_nats).abs() < 1e-12
    );
    assert_eq!(kl_with_forced_syntax.active_unforced_steps, 1);
}

#[test]
fn exhaustive_rg_7_factorial_5040_key_permutations_accept_and_decode() {
    let rg_def = exo_tool_schema(ExoChannel::Rg);
    let rg_lark = compile_tool_unordered_lark(&rg_def).expect("rg lark");

    let field_atoms: [&str; 7] = [
        "\"pat\":\"fn\"",
        "\"path\":\"src/a.rs\"",
        "\"max_hits\":9",
        "\"offset\":4",
        "\"glob\":\"*.rs\"",
        "\"case_insensitive\":true",
        "\"context_lines\":2",
    ];
    let merges = vec![
        b"\"pat\"".to_vec(),
        b"\"path\"".to_vec(),
        b"\"max_hits\"".to_vec(),
        b"\"offset\"".to_vec(),
        b"\"glob\"".to_vec(),
        b"\"case_insensitive\"".to_vec(),
        b"\"context_lines\"".to_vec(),
        b"\"fn\"".to_vec(),
        b"\"src/a.rs\"".to_vec(),
        b"\"*.rs\"".to_vec(),
        b"true".to_vec(),
    ];
    let tok = TokenizerHarness::synthetic_byte_bpe(&merges, b"<eos>").expect("tok");

    let expected = ExoToolCall::Rg(RgRequest {
        pat: "fn".to_string(),
        path: WorkspaceRelPath::new("src/a.rs").unwrap(),
        max_hits: 9,
        offset: 4,
        glob: Some("*.rs".to_string()),
        case_insensitive: true,
        context_lines: 2,
    });

    let mut all_perms = Vec::with_capacity(5_040);
    let mut indices = [0usize, 1, 2, 3, 4, 5, 6];
    loop {
        all_perms.push(indices);
        if !next_permutation(&mut indices) {
            break;
        }
    }
    assert_eq!(all_perms.len(), 5_040);

    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .clamp(2, 64);
    let chunk_size = all_perms.len().div_ceil(workers);

    let prefix_tokens = tok.tokenize_str("{");
    let comma_tokens = tok.tokenize_str(",");
    let close_tokens = tok.tokenize_str("}");
    let atom_tokens: [Vec<u32>; 7] = field_atoms
        .iter()
        .map(|atom| tok.tokenize_str(atom))
        .collect::<Vec<_>>()
        .try_into()
        .expect("7 atom token vecs");

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for chunk in all_perms.chunks(chunk_size) {
            let tok_clone = tok.clone();
            let lark_src = rg_lark.lark_source.clone();
            let expected_ref = &expected;
            let atoms_ref = &field_atoms;
            let pfx_ref = &prefix_tokens;
            let comma_ref = &comma_tokens;
            let cls_ref = &close_tokens;
            let atom_tok_ref = &atom_tokens;
            handles.push(scope.spawn(move || {
                let verifier =
                    GrammarVerifier::new(tok_clone, GrammarUnderTest::Lark(lark_src)).expect("verifier");
                let mut verified = 0usize;
                let mut tok_buf = Vec::with_capacity(32);
                for perm in chunk {
                    tok_buf.clear();
                    tok_buf.extend_from_slice(pfx_ref);
                    for (pos, &idx) in perm.iter().enumerate() {
                        if pos > 0 {
                            tok_buf.extend_from_slice(comma_ref);
                        }
                        tok_buf.extend_from_slice(&atom_tok_ref[idx]);
                    }
                    tok_buf.extend_from_slice(cls_ref);

                    let verdict = verifier
                        .verify_token_sequence_canonical(&tok_buf)
                        .expect("verify_token_sequence_canonical");
                    assert!(
                        verdict.is_accepted(),
                        "7! permutation rejected: {perm:?} -> {verdict:?}"
                    );

                    let body: Vec<&str> = perm.iter().map(|&i| atoms_ref[i]).collect();
                    let wire = format!("{{{}}}", body.join(","));
                    let parsed =
                        parse_channel_payload(LegacyJson, ExoChannel::Rg, &wire).expect("parse_channel_payload");
                    assert_eq!(&parsed, expected_ref);
                    verified += 1;
                }
                verified
            }));
        }
        let total_verified: usize = handles.into_iter().map(|h| h.join().expect("worker")).sum();
        assert_eq!(total_verified, 5_040);
    });
}

#[test]
fn fold_pins_round_trip_through_mounted_read_grammar_and_parser() {
    use portia_core::exo::InklingPlainBpeTokens;
    use portia_exo::{evaluate_fold_program, ContextNode, ContextTree, FileSpanExcerpt, FoldExpr, FoldProgram, FoldStmt};

    let verifier = GrammarVerifier::new(
        TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap(),
        GrammarUnderTest::Lark(
            compile_tool_unordered_lark(&exo_tool_schema(ExoChannel::Read))
                .unwrap()
                .lark_source,
        ),
    )
    .unwrap();
    let root = ContextTree {
        label: ContextNode::RootSession,
        children: vec![],
    };
    for (input, accepted) in [
        (".", true),
        ("./src/a b.rs", true),
        (".hidden/..foo", true),
        ("src/a,β:\"b\\c.rs", true),
        ("src/a\tb", true),
        ("src/ file.rs", false),
        ("src/dir /file.rs", false),
        ("src/. bad", true),
        ("src/\tbad", false),
        ("./\u{a0}bad", false),
    ] {
        let literal = serde_json::Value::from(input).to_string();
        let program = parse_fold_program(&format!(
            "ctx.keep_goal().pin_file({literal}, 2, 3).build()"
        ));
        let path = WorkspaceRelPath::new(input).unwrap();
        let canonical = serde_json::Value::from(path.as_str()).to_string();
        let invoke = format!(r#"{{"spans":[{{"path":{canonical},"lo":2,"hi":3}}]}}"#);
        let grammar_ok = verifier
            .verify_string_greedy(&invoke)
            .unwrap()
            .is_accepted();
        let parsed = parse_channel_payload(LegacyJson, ExoChannel::Read, &invoke);
        assert_eq!(grammar_ok, accepted, "Read grammar: {invoke}");
        assert_eq!(parsed.is_ok(), accepted, "Read parser: {invoke}");
        assert_eq!(program.is_ok(), accepted, "Fold parser: {input}");
        if accepted {
            let program = program.unwrap();
            program.validate_pin_paths().unwrap();
            let mut emitted = Vec::new();
            evaluate_fold_program(
                &root,
                &program,
                |span| {
                    Ok(FileSpanExcerpt {
                        path: span.path.clone(),
                        lo: 0,
                        hi: 0,
                        total_lines: 0,
                        numbered_text: String::new(),
                        raw_text: String::new(),
                        no_final_newline: false,
                        first_lossy_line: None,
                        scope_breadcrumb: None,
                    })
                },
                |body| {
                    emitted.push(body.to_owned());
                    Ok(InklingPlainBpeTokens::empty())
                },
            )
            .unwrap();
            assert_eq!(emitted[0], invoke);
            let ExoToolCall::Read(req) = parsed.unwrap() else {
                panic!("expected Read")
            };
            assert_eq!(req.spans.as_slice()[0].path, path);
        } else {
            let persisted = FoldProgram {
                statements: vec![FoldStmt::RetentionChain {
                    steps: vec![FoldExpr::PinFile { path, lo: 2, hi: 3 }],
                }],
                ast_node_count: 1,
            };
            assert!(
                matches!(
                    persisted.validate_pin_paths(),
                    Err(ModelVisibleToolError::InvalidFoldScript { .. }
                        | ModelVisibleToolError::InvalidToolJson { .. })
                ),
                "{input}"
            );
        }
    }
}

#[test]
fn negative_rejection_covers_duplicates_missing_unknown_surrogates_and_noop_edits() {
    let tok = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").expect("byte tok");

    let rg_lark = compile_tool_unordered_lark(&exo_tool_schema(ExoChannel::Rg))
        .unwrap()
        .lark_source;
    let rg_verifier =
        GrammarVerifier::new(tok.clone(), GrammarUnderTest::Lark(rg_lark.clone())).unwrap();
    let rg_suite = GrammarAuditSuite {
        name: "rg_unordered_audit".into(),
        grammar: GrammarUnderTest::Lark(rg_lark),
        must_accept: vec![
            r#"{"pat":"foo"}"#.into(),
            r#"{"context_lines":3,"pat":"\\u003c","case_insensitive":false}"#.into(),
            r#"{"pat":"rocket:\ud83d\ude80","path":"./mod_\u03b1.rs"}"#.into(),
            r#"{"pat":"x","glob":null,"path":"tests/"}"#.into(),
        ],
        must_reject: vec![
            r#"{}"#.into(),
            r#"{"path":"."}"#.into(),
            r#"{"pat":null}"#.into(),
            r#"{"pat":"a","pat":"b"}"#.into(),
            r#"{"path":".","pat":"a","path":"src"}"#.into(),
            r#"{"pat":"a","unknown":1}"#.into(),
            r#"{"name":"rg","args":{"pat":"a"}}"#.into(),
            r#"{"pat":"\ud800"}"#.into(),
            r#"{"pat":"\udbff"}"#.into(),
            r#"{"pat":"\udc00"}"#.into(),
            r#"{"pat":"\ud800\u0041"}"#.into(),
            r#"{"pat":"\u0000"}"#.into(),
            r#"{"pat":"x","path":"../etc/passwd"}"#.into(),
            r#"{"pat":"x","path":"/etc/passwd"}"#.into(),
            r#"{"pat":"x","path":"\fa.py"}"#.into(),
            r#"{"pat":"x","path":"a.py\f"}"#.into(),
        ],
        max_step_micros_budget: 100_000,
    };
    rg_verifier.verify_batch_suite(&rg_suite).unwrap();

    for pat in ["^[a-z]+", "[a-z]+$", "^[a-z]+$"] {
        let custom_def = portia_exo::schema::ToolSchemaDef {
            channel: ExoChannel::Respond,
            description: "custom pattern test",
            args_schema: portia_exo::schema::SchemaNode::new(
                portia_exo::schema::JsonSchemaFrame::Object {
                    description: None,
                    properties: vec![portia_exo::schema::ObjectProperty {
                        name: "slug".into(),
                        description: None,
                        required: true,
                        schema: portia_exo::schema::SchemaNode::new(
                            portia_exo::schema::JsonSchemaFrame::String {
                                description: None,
                                min_length: None,
                                max_length: None,
                                pattern: Some(pat.to_string()),
                                enum_values: None,
                            },
                        ),
                    }],
                    min_properties: 1,
                    additional_properties: false,
                },
            ),
        };
        let custom_lark = compile_tool_unordered_lark(&custom_def).unwrap().lark_source;
        let v = GrammarVerifier::new(tok.clone(), GrammarUnderTest::Lark(custom_lark)).unwrap();
        assert!(v
            .verify_string_greedy(r#"{"slug":"alpha"}"#)
            .unwrap()
            .is_accepted());
        assert!(!v
            .verify_string_greedy(r#"{"slug":"123"}"#)
            .unwrap()
            .is_accepted());
    }

    let read_lark = compile_tool_unordered_lark(&exo_tool_schema(ExoChannel::Read))
        .unwrap()
        .lark_source;
    let read_verifier =
        GrammarVerifier::new(tok, GrammarUnderTest::Lark(read_lark)).unwrap();
    for bad_read in [
        r#"{}"#,
        r#"{"spans":[]}"#,
        r#"{"path":"a.py","spans":[{"path":"b.py"}]}"#,
        r#"{"path":"a.py","lo":0}"#,
    ] {
        assert!(!read_verifier.verify_string_greedy(bad_read).unwrap().is_accepted());
        assert!(parse_channel_payload(LegacyJson, ExoChannel::Read, bad_read).is_err());
    }

    assert!(matches!(
        parse_channel_payload(
            LegacyJson,
            ExoChannel::Edit,
            r#"{"path":"src/lib.rs","old":"same","new":"same"}"#
        ),
        Err(ModelVisibleToolError::NoOpEdit { .. })
    ));
    for (ch, bad_wire) in [
        (ExoChannel::Read, r#"{"path":"src/lib.rs","lo":20,"hi":10}"#),
        (ExoChannel::Rg, r#"{"pat":"a","pat":"b"}"#),
        (ExoChannel::Rewind, r#"{"to_turn":"t01","lesson":"bad zero"}"#),
        (ExoChannel::Commit, r#"{"verify_cmd":[],"message":"empty"}"#),
        (ExoChannel::Rg, r#"{"pat":"\ud800"}"#),
        (ExoChannel::Rg, r#"{"pat":"\u0000"}"#),
        (ExoChannel::Python, "   \n\t "),
        (ExoChannel::Python, r#"{"source":"x = 1","unknown":2}"#),
    ] {
        assert!(
            parse_channel_payload(LegacyJson, ch, bad_wire).is_err(),
            "expected strict rejection on ({ch}, {bad_wire})"
        );
    }
}

fn adversarial_straddle_tokenizer() -> TokenizerHarness {
    TokenizerHarness::synthetic_byte_bpe(
        &[
            b"\":\"".to_vec(),
            b"\": \"".to_vec(),
            b"\",\"".to_vec(),
            b"\", \"".to_vec(),
            b"\\ud83e".to_vec(),
            b"\\udd80\"".to_vec(),
            b"\\u003c".to_vec(),
            b"<|end_message|>".to_vec(),
            b"\"]}".to_vec(),
            b"}}".to_vec(),
            vec![0xce, 0xb1],
            vec![0xf0, 0x9f],
            vec![0xa6, 0x80],
        ],
        b"<eos>",
    )
    .expect("straddle tokenizer")
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 64,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn prop_all_13_exo_channels_roundtrip_under_grammar_and_parser(
        (channel, outbound_wire) in arb_any_channel_wire(),
    ) {
        static VERIFIERS: std::sync::OnceLock<BTreeMap<ExoChannel, GrammarVerifier>> =
            std::sync::OnceLock::new();
        let verifiers = VERIFIERS.get_or_init(|| {
            let tok = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();
            let mut map = BTreeMap::new();
            for def in all_exo_tool_schemas() {
                let lark = compile_tool_unordered_lark(&def).unwrap();
                let v = GrammarVerifier::new(
                    tok.clone(),
                    GrammarUnderTest::Lark(lark.lark_source),
                )
                .unwrap();
                map.insert(def.channel, v);
            }
            map
        });

        let verifier = verifiers.get(&channel).unwrap();
        let verdict = verifier.verify_string_greedy(&outbound_wire).unwrap();
        prop_assert!(
            verdict.is_accepted(),
            "GrammarVerifier rejected valid {} wire: {} -> {:?}",
            channel,
            outbound_wire,
            verdict
        );

        let decoded = parse_channel_payload(LegacyJson, channel, &outbound_wire)
            .map_err(|e| TestCaseError::fail(format!("decode failed on {outbound_wire}: {e}")))?;
        prop_assert_eq!(decoded.channel(), channel);
    }

    #[test]
    fn prop_straddled_bpe_token_partitions_accept_across_exo_grammars(
        (channel, full_wire, partition) in arb_any_channel_wire().prop_flat_map(|(ch, args_wire)| {
            let tok = adversarial_straddle_tokenizer();
            arb_token_partition_for_bytes(tok, args_wire.as_bytes().to_vec())
                .prop_map(move |partition| (ch, args_wire.clone(), partition))
        })
    ) {
        static STRADDLE_VERIFIERS: std::sync::OnceLock<BTreeMap<ExoChannel, GrammarVerifier>> =
            std::sync::OnceLock::new();
        let verifiers = STRADDLE_VERIFIERS.get_or_init(|| {
            let tok = adversarial_straddle_tokenizer();
            let mut map = BTreeMap::new();
            for def in all_exo_tool_schemas() {
                let lark = compile_tool_unordered_lark(&def).unwrap();
                let v = GrammarVerifier::new(
                    tok.clone(),
                    GrammarUnderTest::Lark(lark.lark_source),
                )
                .unwrap();
                map.insert(def.channel, v);
            }
            map
        });

        let verifier = verifiers.get(&channel).unwrap();
        let verdict = verifier
            .verify_string_under_partition(&full_wire, &partition)
            .unwrap();
        prop_assert!(
            verdict.is_accepted(),
            "straddled partition rejected on {}: {} -> {:?}",
            channel,
            full_wire,
            verdict
        );
    }

    #[test]
    fn prop_fold_fluent_lark_accepts_and_parses_across_straddled_bpe_partitions(
        (fold_wire, partition) in (
            (
                any::<bool>(),
                any::<bool>(),
                arb_fold_quoted_str(),
                arb_fold_quoted_str(),
                arb_workspace_rel_path(),
            ),
            (
                1usize..=120,
                1usize..=120,
                0usize..=5,
                prop::sample::select(vec!["", "k=", "keep_last=", "turns="]),
                any::<bool>(),
            ),
        ).prop_flat_map(|((with_hud, with_parens, title_w, body_w, path), (a, b, keep_k, kw_k, with_comment))| {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            let raw_p = if path.as_str() == "." { "./" } else { path.as_str() };
            let path_w = serde_json::to_string(raw_p).unwrap();
            let core = format!(
                "ctx.keep_goal().h2({title_w}, {body_w}).pin_file({path_w}, {lo}, {hi}).trim_thinking(t0, 'explore', {body_w}).drop_sections_except('t1', ['plan',]).keep_last_turns({kw_k}{keep_k}).build()"
            );
            let wrapped = if with_parens { format!("({core})") } else { core };
            let commented = if with_comment { format!("{wrapped} # fold note") } else { wrapped };
            let full = if with_hud {
                format!("[kv=2048 turns=t0..=t3 collapsible=4]\n{commented}")
            } else {
                commented
            };
            let tok = adversarial_straddle_tokenizer();
            arb_token_partition_for_bytes(tok, full.as_bytes().to_vec())
                .prop_map(move |part| (full.clone(), part))
        })
    ) {
        static FOLD_STRADDLE_VERIFIER: std::sync::OnceLock<GrammarVerifier> =
            std::sync::OnceLock::new();
        let verifier = FOLD_STRADDLE_VERIFIER.get_or_init(|| {
            let tok = adversarial_straddle_tokenizer();
            GrammarVerifier::new(
                tok,
                GrammarUnderTest::Lark(compile_fold_fluent_lark().lark_source),
            )
            .unwrap()
        });

        let verdict = verifier
            .verify_string_under_partition(&fold_wire, &partition)
            .unwrap();
        prop_assert!(
            verdict.is_accepted(),
            "FoldFluentLark rejected straddled partition: {} -> {:?}",
            fold_wire,
            verdict
        );

        let decoded = parse_channel_payload(LegacyJson, ExoChannel::Fold, &fold_wire)
            .map_err(|e| TestCaseError::fail(format!("fold payload decode failed: {e}")))?;
        let ExoToolCall::Fold(req) = decoded else {
            return Err(TestCaseError::fail("expected ExoToolCall::Fold"));
        };
        prop_assert!(
            parse_fold_program(&req.script).is_ok(),
            "parse_fold_program rejected FoldFluentLark string: {}",
            req.script
        );
    }
}
