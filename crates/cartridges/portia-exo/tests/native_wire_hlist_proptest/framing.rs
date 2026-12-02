use super::*;
use portia_core::exo::ExoWireProfile::LegacyJson;

#[test]
fn metadata_consumes_exactly_one_field_without_trimming() {
    use ExoChannel::{Escalate, Fork, MsgParent};
    let fork = |value: &str| {
        format!("# fork: helper\n## a | reviewer | cached_clone | prefixes\n# boot_trim_script: {value}\n~~~\ntask\n~~~")
    };
    for padding in [" ", "\t", "\r"] {
        rejects(MsgParent, &format!("# @exo symbol: \"x\"{padding}\nintent"));
        rejects(Escalate, &format!("# @exo option: \"x\"{padding}\nblocker"));
        rejects(Fork, &fork(&format!("\"del ctx.t1\"{padding}")));
    }
    rejects(Fork, &fork("ctx.keep_goal().build()\r"));
    for (field, expected) in [
        ("del ctx.t1 \t", "del ctx.t1 \t"),
        (r#""del ctx.t1\r""#, "del ctx.t1\r"),
    ] {
        let wire = fork(field);
        assert!(accepts(Fork, &wire));
        let ExoToolCall::Fork(batch) = NativeCodingToolset::decode_exo_call(Fork, &wire).unwrap()
        else {
            panic!()
        };
        assert_eq!(
            batch.subtasks.as_slice()[0].boot_mode,
            ForkBootMode::CachedClone {
                boot_trim_script: Some(expected.into())
            }
        );
    }
    let wire = "# @exo option:  x \t\nblocker";
    assert!(accepts(Escalate, wire));
    let ExoToolCall::Escalate(req) = NativeCodingToolset::decode_exo_call(Escalate, wire).unwrap()
    else {
        panic!()
    };
    assert_eq!(req.options.as_slice(), &[" x \t"]);
}

#[test]
fn native_encoder_rejects_a_blank_required_body_even_with_headers() {
    for call in [
        ExoToolCall::Python(PythonRequest { source: "\n".into(), timeout_ms: None }),
        ExoToolCall::Rewind(RewindRequest { to_turn: TurnId(3), lesson: " \t\u{2003}".into() }),
    ] {
        let error = NativeCodingToolset::encode_exo_call(&call).unwrap_err();
        assert!(error.to_string().contains("missing body"), "{error}");
    }
}

#[test]
fn default_fork_validates_every_trim_before_returning_the_batch() {
    let subtask = |name, script| serde_json::json!({"name":name,"role_stance":"reviewer","contract":"audit","boot_mode":{"mode":"cached_clone","boot_trim_script":script}});
    let batch = |second| {
        serde_json::json!({"subtasks":[subtask("first", "del ctx.t0"), subtask("second", second)]})
            .to_string()
    };
    let good = batch("ctx.keep_goal().build()");
    assert!(parse_channel_payload(LegacyJson, ExoChannel::Fork, &good).is_ok());
    for bad in [
        "[kv=12]\nctx.keep_goal().build()",
        "del ctx.t3..=t1",
        "ctx.not_a_method()",
        r#"ctx.keep_goal().pin_file("src/ file.rs", 1, 1).build()"#,
    ] {
        assert!(
            matches!(
                parse_channel_payload(LegacyJson, ExoChannel::Fork, &batch(bad)),
                Err(ModelVisibleToolError::InvalidFoldScript { detail }) if detail.contains("second")
            ),
            "{bad}"
        );
    }
}

#[test]
fn legacy_fork_replays_wildcard_arrays_but_never_promotes_tagged_prefixes() {
    use serde_json::json;
    let wire = |owned_paths| json!({"subtasks":[{"name":"child","role_stance":"reviewer","contract":"audit","owned_paths":owned_paths}]}).to_string();
    let decode = |scope| parse_channel_payload(LegacyJson, ExoChannel::Fork, &wire(scope));
    for wildcard in ["*", "./*/"] {
        let paths = json!(["src", wildcard]);
        let error = decode(json!({"kind":"prefixes", "paths":paths})).unwrap_err();
        assert!(error.to_string().contains("wildcard `*`"), "{error}");
    }
    for unrestricted in [json!("*"), json!(["."]), json!(["*"]), json!(["src", "*"]), json!(["./*/", "tests"]), json!({"kind":"unrestricted"})] {
        let payload = wire(unrestricted);
        assert!(legacy()[&ExoChannel::Fork].verify_string_greedy(&payload).unwrap().is_accepted());
        let ExoToolCall::Fork(batch) = parse_channel_payload(LegacyJson, ExoChannel::Fork, &payload).unwrap() else { panic!() };
        assert_eq!(batch.subtasks.as_slice()[0].owned_paths, OwnedPathSet::Unrestricted);
    }
    assert!(decode(json!(["*", "../outside"])).is_err());
    let valid = decode(json!({"kind":"prefixes", "paths":[".", "src"]})).unwrap();
    check::<LegacyJsonToolset>(&valid, ExoWireProfile::LegacyJson, legacy());
    let ExoToolCall::Fork(mut batch) = valid else { panic!() };
    let mut child = batch.subtasks.as_slice()[0].clone();
    let OwnedPathSet::Prefixes(paths) = &mut child.owned_paths else { panic!() };
    paths.insert(WorkspaceRelPath::new("*").unwrap());
    batch.subtasks = NonEmptyVec::singleton(child);
    assert!(LegacyJsonToolset::encode_exo_call(&ExoToolCall::Fork(batch)).is_err());
}

#[test]
fn fold_keyword_trivia_survives_legacy_json_round_trip() {
    use ExoChannel::Fold;
    for script in ["ctx.h2(title\n= 'Notes', body='ok').build()", "ctx.pin_file(file # path\r\n = 'a.rs', start\r=1, end\t=2).keep_last_turns(count # n\n=3).build()"] {
        let expected = ExoToolCall::Fold(FoldRequest {script:script.into()});
        for (profile, verifiers) in [(ExoWireProfile::LegacyJson, legacy()), (ExoWireProfile::NativeSympathetic, native())] {
            assert!(verifiers[&Fold].verify_string_greedy(script).unwrap().is_accepted());
            assert_eq!(parse_channel_payload(profile, Fold, script).unwrap(), expected);
        }
        let wrapped = serde_json::json!({"script":script}).to_string();
        let req = parse_channel_payload(LegacyJson, Fold, &wrapped).unwrap();
        assert_eq!(req, expected);
        assert_eq!(LegacyJsonToolset::encode_exo_call(&req).unwrap(), script);
    }
}

#[test]
fn full_read_and_edit_preserve_excerpt_bpe_ids_across_both_edges() {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(
        &[
            "\nfn ",
            "alpha",
            "() {\n    ",
            "work();\n",
            "}\n",
            "\n<<<<<<<",
            "=======",
            "\n>>>>>>>",
            "src/lib.rs",
            "[continuation: ",
        ]
        .map(|word| word.as_bytes().to_vec()),
        b"<eos>",
    )
    .unwrap();
    let source = "fn alpha() {\n    work();\n}";
    let read = format!("=== src/lib.rs (lines 1..3 of 4) ===\n{source}\n[continuation: path=src/lib.rs next_lo=4 total_lines=4]");
    let edit = NativeCodingToolset::encode_exo_call(&ExoToolCall::Edit(EditRequest {
        edits: NonEmptyVec::singleton(SingleFileEdit {
            path: WorkspaceRelPath::new("src/lib.rs").unwrap(),
            old: source.into(),
            new: "y".into(),
            replace_all: false,
        }),
    }))
    .unwrap();
    let measure = |wire: &str| {
        let start = wire.find(source).unwrap();
        let end = start + source.len();
        let tokens = tokenizer.tokenize_str(wire);
        let mut offset = 0;
        let mut overlap = Vec::new();
        for &id in &tokens {
            let next = offset + tokenizer.tok_env().tok_trie().token(id).len();
            if offset < end && start < next {
                overlap.push(id);
            }
            offset = next;
        }
        assert_eq!(offset, wire.len());
        assert_eq!(tokenizer.tok_env().tok_trie().token(overlap[0]), b"\nfn ");
        assert_eq!(
            tokenizer
                .tok_env()
                .tok_trie()
                .token(*overlap.last().unwrap()),
            b"}\n"
        );
        (tokens.len() - overlap.len(), overlap)
    };
    let (read_framing, read_ids) = measure(&read);
    let (edit_other, edit_ids) = measure(&edit);
    assert_eq!(read_ids, edit_ids);
    assert_eq!(read_ids.len(), 5);
    let edit_framing = edit_other - tokenizer.tokenize_str("y").len();
    eprintln!("excerpt: {} BPE tokens (including both boundary merges); framing: Read {read_framing}, Edit {edit_framing}", read_ids.len());
    assert_eq!((read_framing, edit_framing), (59, 5));
}
