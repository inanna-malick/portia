use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_core::exo::ExoWireProfile::LegacyJson;
use portia_core::GrammarCartridgeSpec;
use portia_exo::schema::wire_codec::ToolsetHList;
use portia_exo::*;
use proptest::prelude::*;
use std::{collections::BTreeMap, sync::OnceLock};

type Verifiers = BTreeMap<ExoChannel, GrammarVerifier>;

#[path = "native_wire_hlist_proptest/framing.rs"]
mod framing;

fn verifiers<B: ToolsetHList>(profile: ExoWireProfile) -> Verifiers {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(
        &[b"\n=======".to_vec(), b"\n## ".to_vec(), b"\":\"".to_vec()],
        b"<eos>",
    )
    .unwrap();
    let mut wires = BTreeMap::new();
    B::collect_compiled_wires(&mut wires).unwrap();
    assert_eq!(wires.len(), 13);
    let legal = LegalExoChannelSet::new(ExoChannel::ALL);
    build_exo_isa_branches(&legal, ExoBranchOptions { profile, ..Default::default() })
        .unwrap()
        .into_iter()
        .filter_map(|branch| {
            let channel = branch.channel;
            assert_eq!(branch.payload_grammar, wires[&channel].grammar);
            assert_eq!(
                matches!(wires[&channel].ast, schema::WireCodecAst::Unconstrained),
                branch.payload_grammar == GrammarCartridgeSpec::Unconstrained
            );
            let GrammarCartridgeSpec::LarkGrammar(grammar) = branch.payload_grammar else {
                assert_eq!(
                    (profile, channel),
                    (ExoWireProfile::LegacyJson, ExoChannel::Python)
                );
                assert_eq!(branch.payload_grammar, GrammarCartridgeSpec::Unconstrained);
                return None;
            };
            let verifier = GrammarVerifier::new(tokenizer.clone(), GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(grammar)))
                .unwrap_or_else(|err| panic!("{channel}: {err}"));
            Some((channel, verifier))
        })
        .collect()
}

fn native() -> &'static Verifiers {
    static NATIVE: OnceLock<Verifiers> = OnceLock::new();
    NATIVE.get_or_init(|| verifiers::<NativeCodingToolset>(ExoWireProfile::NativeSympathetic))
}

fn legacy() -> &'static Verifiers {
    static LEGACY: OnceLock<Verifiers> = OnceLock::new();
    LEGACY.get_or_init(|| verifiers::<LegacyJsonToolset>(ExoWireProfile::LegacyJson))
}

#[test]
fn retained_markdown_grammar_matches_foldable_sections_and_fenced_code() {
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(
        &[b"\n## ".to_vec(), b"```rs\n".to_vec(), b"\n```".to_vec()],
        b"<eos>",
    )
    .unwrap();
    let verifier = GrammarVerifier::new(
        tokenizer,
        GrammarUnderTest::Lark(MarkdownDoc::GENERATION_LARK.into()),
    )
    .unwrap();
    let source = "Preamble.\n## [plan] Inspect\n```rs\n## literal\n```\n### Follow up\nNext: read";
    let doc = MarkdownDoc::parse(source);
    assert_eq!(doc.sections.len(), 1);
    assert_eq!(doc.sections[0].subsections.len(), 1);
    assert_eq!(doc.next_action_footer, Some(ExoChannel::Read));
    assert!(verifier.verify_string_greedy(source).unwrap().is_accepted());
    for partial in [
        "## ",
        "####### invalid heading",
        "```rs\n## not an actual heading",
    ] {
        assert!(
            !verifier
                .verify_string_greedy(partial)
                .unwrap()
                .is_accepted(),
            "{partial:?}"
        );
    }
}

fn rejects(channel: ExoChannel, wire: &str) {
    assert!(
        !accepts(channel, wire),
        "grammar accepted {channel}: {wire:?}"
    );
    assert!(
        NativeCodingToolset::decode_exo_call(channel, wire).is_err(),
        "decoder accepted {channel}: {wire:?}"
    );
}

fn accepts(channel: ExoChannel, raw: &str) -> bool {
    native()[&channel]
        .verify_string_greedy(raw)
        .unwrap()
        .is_accepted()
}

fn check<B: ToolsetHList>(call: &ExoToolCall, profile: ExoWireProfile, verifiers: &Verifiers) {
    let wire = B::encode_exo_call(call).unwrap();
    let channel = call.channel();
    if let Some(verifier) = verifiers.get(&channel) {
        let verdict = verifier
            .verify_string_greedy(&wire)
            .unwrap_or_else(|err| panic!("{channel} {profile:?}: {err}"));
        assert!(
            verdict.is_accepted(),
            "{profile:?} {channel}: {wire:?}: {verdict:?}"
        );
    } else {
        assert_eq!(
            (profile, channel),
            (ExoWireProfile::LegacyJson, ExoChannel::Python)
        );
    }
    assert_eq!(&B::decode_exo_call(channel, &wire).unwrap(), call);
    assert_eq!(
        &parse_channel_payload(profile, channel, &wire).unwrap(),
        call
    );
}

fn body() -> impl Strategy<Value = String> {
    prop_oneof![
        "[a-zA-Z0-9][a-z -]{0,16}",
        "[^\\x00]{0,5}[^\\x00\\s][^\\x00]{0,6}",
        Just("# timeout_ms: nope\n# body\n".into()),
        Just("# @exo timeout_ms: 12\n".into()),
        Just("# @exo ---\n# @exo".into()),
        Just("\\\"%25\r\nverify: repeated\n".into()),
        Just("<<<<<<<\n========\n>>>>>>>>>\r\n~~~\n## next".into()),
        Just("# body".into()),
        Just("{\"source\":\"also valid Python\"}".into()),
        Just("'$(foo)' \"\\".into())
    ]
}

proptest! {
    #![proptest_config(ProptestConfig {cases: 32, failure_persistence: None, ..ProptestConfig::default()})]
    #[test]
    fn all_channels_round_trip_under_both_grammars(
        raw in body(), arg in body(), opt in any::<bool>(), flag in any::<bool>(),
        index in 1..1024usize, kind in 0..3usize, role in 0..4usize,
    ) {
        let path = WorkspaceRelPath::new("src/é a,%:b.rs").unwrap();
        let timeout_ms = opt.then_some(index as u64);
        let paths = if opt {vec![path.clone(), WorkspaceRelPath::root_dot()]} else {vec![]};
        let task = SubtaskSpec {name: "test_agent".into(), role_stance: ExoRoleStance::ALL[role],
            boot_mode: if opt {ForkBootMode::CachedClone {boot_trim_script: flag.then(|| format!("ctx.h2('Notes', {}).build()", serde_json::json!(arg)))}} else {ForkBootMode::DoorwayFresh},
            owned_paths: if flag {OwnedPathSet::Prefixes([path.clone()].into_iter().collect())} else {OwnedPathSet::Unrestricted}, contract: raw.clone(), effort: None};
        let edit = SingleFileEdit {path: path.clone(), old: raw.clone(), new: format!("{raw}\n"), replace_all: flag};
        let calls = [
            ExoToolCall::Read(ReadRequest {spans: NonEmptyVec::from_head_tail(LineSpanSpec {path: path.clone(), lo: opt.then_some(index), hi: flag.then_some(index+1)}, [LineSpanSpec {path: WorkspaceRelPath::root_dot(), lo: None, hi: None}])}),
            ExoToolCall::Rg(RgRequest {pat: raw.clone(), path: path.clone(), max_hits: index, offset: index-1, glob: opt.then(|| arg.clone()), case_insensitive: flag, context_lines: index}),
            ExoToolCall::Edit(EditRequest {edits: NonEmptyVec::from_head_tail(edit.clone(), [SingleFileEdit {old: String::new(), new: arg.clone(), ..edit}])}),
            ExoToolCall::Bash(BashRequest {cmd: raw.clone(), timeout_ms}),
            ExoToolCall::Python(PythonRequest {source: raw.clone(), timeout_ms}),
            ExoToolCall::Fold(FoldRequest {script: format!("ctx.keep_goal().keep_last_turns({index}).build()")}),
            ExoToolCall::Commit(CommitRequest {message: raw.clone(), verify_cmd: NonEmptyVec::from_head_tail("cargo".into(), ["test".into(), arg.clone()])}),
            ExoToolCall::Rewind(RewindRequest {to_turn: TurnId(index as u32), lesson: raw.clone()}),
            ExoToolCall::Fork(ForkRequest {kind: [ExoForkKind::Subtasks, ExoForkKind::Helper, ExoForkKind::Speculative][kind], subtasks: NonEmptyVec::from_head_tail(task.clone(), [SubtaskSpec {name:"worker_b".into(), contract: arg.clone(), ..task}])}),
            ExoToolCall::MsgSubagent(MsgSubagentRequest {to: NonEmptyVec::from_head_tail(ActorId::new("root/test_agent").unwrap(), [ActorId::root()]), directive: raw.clone(), grant_paths: paths.clone()}),
            ExoToolCall::MsgParent(MsgParentRequest {intent: raw.clone(), symbol: opt.then(|| raw.clone()), sig: flag.then(|| arg.clone()), blocking: flag}),
            ExoToolCall::Escalate(EscalateRequest {blocker: raw.clone(), options: NonEmptyVec::from_head_tail(arg.clone(), [raw.clone()])}),
            ExoToolCall::Respond(RespondRequest {summary: raw, changed_paths: paths}),
        ];
        for call in &calls {
            check::<NativeCodingToolset>(call, ExoWireProfile::NativeSympathetic, native());
            check::<LegacyJsonToolset>(call, ExoWireProfile::LegacyJson, legacy());
        }
    }

    #[test]
    fn native_decoders_are_total(raw in ".{0,128}") {
        for channel in ExoChannel::ALL { let _ = NativeCodingToolset::decode_exo_call(channel, &raw); }
    }
}

#[test]
fn bad_payloads_are_model_errors() {
    use ExoChannel::*;
    for (channel, raw) in [
        (Read, "src:0"),
        (Read, "a,b,c,d,e,f,g,h,i"),
        (Read, "a:3-1"),
        (Read, "../a"),
        (Read, "\"unfinished"),
        (Bash, "# @exo cwd: src\npwd"),
        (Bash, "# @exo timeout_ms: -1\npwd"),
        (Rg, "--unrecognized pattern"),
        (Rg, "-C 1 -C 2 p"),
        (Rg, "'unclosed"),
        (Rg, "-m 0 p"),
        (Edit, "a\n<<<<<<<\nx\n=======\ny\n>>>>>>>>"),
        (Commit, "subject\nverify: true"),
        (Fold, "ctx.not_a_method()"),
        (Fork, "# fork: helper\n"),
        (Rewind, "# @exo to_turn: t+1\nwhy"),
        (MsgParent, "# @exo blocking: yes\nhold"),
        (MsgSubagent, "# @exo to: ../me\nhello"),
        (Escalate, "no options"),
        (Respond, "# @exo changed_path: ../a\ntext"),
        (Python, "# @exo timeout_ms: 0\nx"),
    ] {
        assert!(
            NativeCodingToolset::decode_exo_call(channel, raw).is_err(),
            "{channel}: {raw}"
        );
    }
}

#[test]
fn fluent_fold_validates_the_mounted_language_without_losing_script_bytes() {
    use ExoChannel::Fold;
    let fold = |script: &str| {
        ExoToolCall::Fold(FoldRequest {
            script: script.into(),
        })
    };
    for script in [
        " ctx.keep_last_turns(0).build()\n",
        "ctx.h2('🌊', '海').build()",
    ] {
        assert!(accepts(Fold, script));
        for profile in [
            ExoWireProfile::LegacyJson,
            ExoWireProfile::NativeSympathetic,
        ] {
            assert_eq!(
                parse_channel_payload(profile, Fold, script).unwrap(),
                fold(script)
            );
        }
        assert_eq!(
            LegacyJsonToolset::encode_exo_call(&fold(script)).unwrap(),
            script
        );
    }
    for bad in [
        ";ctx.keep_goal().build()",
        "ctx.keep_last_turns(01).build()",
        "[kv=]\nctx.keep_goal().build()",
        r#"ctx.h2('a', '\u0💡').build()"#,
    ] {
        assert!(!accepts(Fold, bad), "{bad}");
        assert!(NativeCodingToolset::encode_exo_call(&fold(bad)).is_err());
        assert!(NativeCodingToolset::decode_exo_call(Fold, bad).is_err());
        let wrapper = serde_json::json!({"script":bad}).to_string();
        assert!(LegacyJsonToolset::decode_exo_call(Fold, &wrapper).is_err());
    }
    assert!(matches!(
        parse_fold_program(r#"ctx.h2('a', '\u0💡').build()"#),
        Err(ModelVisibleToolError::InvalidFoldScript { .. })
    ));
    let script = "ctx.keep_goal().build()";
    let banner = format!("[kv=12 dirty@a=[src/a.rs]]\n{script}");
    assert!(accepts(Fold, &banner));
    assert_eq!(
        NativeCodingToolset::decode_exo_call(Fold, &banner).unwrap(),
        fold(script)
    );
    assert!(NativeCodingToolset::encode_exo_call(&fold(&banner)).is_err());
    let wrapper = serde_json::json!({"script":script}).to_string();
    assert_eq!(
        parse_channel_payload(LegacyJson, Fold, &wrapper).unwrap(),
        fold(script)
    );
    assert!(NativeCodingToolset::decode_exo_call(Fold, &wrapper).is_err());
}

#[test]
fn path_fields_agree_on_bare_literals_and_quoted_paths() {
    use ExoChannel::*;
    for (wire, value) in [
        ("src/a%2Cb.rs", "src/a%2Cb.rs"),
        ("src/rate%3A.rs", "src/rate%3A.rs"),
        ("%😀", "%😀"),
        ("src/a b.rs", "src/a b.rs"),
        (r#"" src/a.rs ""#, " src/a.rs "),
        (r#""\"a,\\b:\n\tc""#, "\"a,\\b:\n\tc"),
    ] {
        let expected = WorkspaceRelPath::new(format!("./{value}/")).unwrap();
        assert_eq!(expected.as_str(), value);
        let wires = [
            (Read, format!("{wire}:1-3, src/z")), (Edit, format!("{wire}\n<<<<<<<\na\n=======\nb\n>>>>>>>")),
            (Respond, format!("# @exo changed_path: {wire}\nsummary")),
            (MsgSubagent, format!("# @exo to: root\n# @exo grant_path: {wire}\ntask")),
            (Fork, format!("# fork: helper\n## agent | implementer | doorway_fresh | prefixes\n# owned_path: {wire}\n~~~\ntask\n~~~")),
        ];
        for (channel, raw) in wires {
            assert!(accepts(channel, &raw), "{channel}: {raw}");
            let call = NativeCodingToolset::decode_exo_call(channel, &raw).unwrap();
            let path = match &call {
                ExoToolCall::Read(req) => &req.spans.as_slice()[0].path,
                ExoToolCall::Edit(req) => &req.edits.as_slice()[0].path,
                ExoToolCall::Respond(req) => &req.changed_paths[0],
                ExoToolCall::MsgSubagent(req) => &req.grant_paths[0],
                ExoToolCall::Fork(req) => {
                    let OwnedPathSet::Prefixes(paths) = &req.subtasks.as_slice()[0].owned_paths
                    else {
                        panic!()
                    };
                    paths.first().unwrap()
                }
                other => panic!("unexpected {}", other.channel()),
            };
            assert_eq!(path, &expected);
            assert_eq!(NativeCodingToolset::encode_exo_call(&call).unwrap(), raw);
        }
        let rg_wire = format!("pat {}", shlex::try_quote(value).unwrap());
        let ExoToolCall::Rg(rg) = NativeCodingToolset::decode_exo_call(Rg, &rg_wire).unwrap()
        else {
            panic!()
        };
        assert_eq!(rg.path, expected);
    }
}

#[test]
fn raw_comments_are_bodies_and_headers_cannot_stand_alone() {
    use ExoChannel::*;
    for channel in [Python, Bash] {
        for raw in [
            "# note: setup\n# still here",
            "# timeout_ms: 12\n",
            "# body",
        ] {
            assert!(accepts(channel, raw));
            let call = NativeCodingToolset::decode_exo_call(channel, raw).unwrap();
            assert_eq!(NativeCodingToolset::encode_exo_call(&call).unwrap(), raw);
        }
    }
    for (channel, headers) in [
        (Python, ""),
        (Bash, ""),
        (Bash, "# @exo timeout_ms: 12\n"),
        (Python, "# @exo timeout_ms: 12\n"),
        (Rewind, "# @exo to_turn: t3\n"),
        (Respond, "# @exo changed_path: x\n"),
        (MsgSubagent, "# @exo to: root\n"),
        (MsgParent, "# @exo symbol: x\n"),
        (Escalate, "# @exo option: x\n"),
    ] {
        for ending in ["", "# @exo ---\n", "# @exo bogus: x\n"] {
            let raw = format!("{headers}{ending}");
            assert!(!accepts(channel, &raw), "{channel}: {raw:?}");
            assert!(NativeCodingToolset::decode_exo_call(channel, &raw).is_err());
        }
        for separator in ["", "# @exo ---\n"] {
            for blank in ["\n", " \t\r\n\u{2003}"] {
                let raw = format!("{headers}{separator}{blank}");
                assert!(!accepts(channel, &raw), "{channel}: {raw:?}");
                let err = NativeCodingToolset::decode_exo_call(channel, &raw).unwrap_err();
                assert!(err.to_string().contains("missing body"), "{err}");
            }
            let padded = " \n\tcontent\u{2003}\n";
            let raw = format!("{headers}{separator}{padded}");
            assert!(accepts(channel, &raw), "{channel}: {raw:?}");
            let call = NativeCodingToolset::decode_exo_call(channel, &raw).unwrap();
            assert_eq!(NativeCodingToolset::encode_exo_call(&call).unwrap(), format!("{headers}{padded}"));
        }
        let raw = format!("{headers}# @exo ---\n# @exo wrong: untouched\n");
        assert!(accepts(channel, &raw));
        let call = NativeCodingToolset::decode_exo_call(channel, &raw).unwrap();
        assert_eq!(NativeCodingToolset::encode_exo_call(&call).unwrap(), raw);
    }
}

#[test]
fn rg_requires_a_pattern_after_flags_and_respects_quoted_arguments() {
    use ExoChannel::Rg;
    let error = NativeCodingToolset::decode_exo_call(Rg, "-needle").unwrap_err();
    assert!(error.to_string().contains("-- <pattern>"), "{error}");
    for raw in ["-i", "'-i'", "--", "-C '2'"] {
        assert!(!accepts(Rg, raw), "{raw}");
        assert!(NativeCodingToolset::decode_exo_call(Rg, raw).is_err());
    }
    for (raw, pat, context, insensitive) in [
        ("-C '2' pat", "pat", 2, false),
        ("-i needle", "needle", 0, true),
        ("-- -i", "-i", 0, false),
        ("-- -needle", "-needle", 0, false),
        ("-i -- '-C' src/lib.rs", "-C", 0, true),
    ] {
        assert!(accepts(Rg, raw), "{raw}");
        let call = NativeCodingToolset::decode_exo_call(Rg, raw).unwrap();
        let ExoToolCall::Rg(req) = &call else {
            panic!()
        };
        assert_eq!(
            (&*req.pat, req.context_lines, req.case_insensitive),
            (pat, context, insensitive)
        );
        let canonical = NativeCodingToolset::encode_exo_call(&call).unwrap();
        if pat.starts_with('-') {
            assert!(canonical.contains(&format!("-- {pat}")));
        }
        assert!(accepts(Rg, &canonical));
    }
}

#[test]
fn malformed_fences_and_headers_report_how_to_repair_the_wire() {
    let patch = "a\n<<<<<<<\na\n=======\nb\n>>>>>>>\nb\n<<<<<<<<\nc\n========\nd\n>>>>>>>";
    let msg = NativeCodingToolset::decode_exo_call(ExoChannel::Edit, patch)
        .unwrap_err()
        .to_string();
    assert!(
        msg.contains("hunk 2") && msg.contains("expected 8 '>'"),
        "{msg}"
    );
    let msg = NativeCodingToolset::decode_exo_call(ExoChannel::Python, "# @exo timeout_ms 12\nx")
        .unwrap_err()
        .to_string();
    assert!(
        msg.contains("# @exo key: value") && msg.contains("# @exo ---"),
        "{msg}"
    );
}

#[test]
fn fold_selectors_honor_turn_bounds_and_decoded_unicode_whitespace() {
    use ExoChannel::Fold;
    for (profile, verifiers) in [
        (ExoWireProfile::LegacyJson, legacy()),
        (ExoWireProfile::NativeSympathetic, native()),
    ] {
        for (script, valid) in [
            ("del ctx.t3. thinking['plan']", true),
            ("del ctx['t2'] . thinking['notes']", true),
            ("del ctx.t4294967295", true),
            ("del ctx.t4294967296", false),
            ("del ctx['t4294967296']", false),
            ("del ctx.t10000000000", false),
            (
                &format!("ctx.keep_last_turns({}).build()", usize::MAX),
                true,
            ),
            (
                &format!("ctx.keep_last_turns({}).build()", usize::MAX as u128 + 1),
                false,
            ),
            (&format!("del ctx.t1.thinking[{}]", isize::MIN), true),
            (
                &format!("del ctx.t1.thinking[{}]", isize::MAX as i128 + 1),
                false,
            ),
            (
                &format!("del ctx.t1.thinking[{}]", isize::MIN as i128 - 1),
                false,
            ),
            ("del ctx.t1.thinking['\u{2003}']", false),
            (r"del ctx.t1.thinking['\u2003']", false),
            (r#"del ctx.t1.thinking["\u00A0\t\u202F"]"#, false),
            (r"del ctx.t1.thinking['\u2003x']", true),
        ] {
            assert_eq!(
                verifiers[&Fold]
                    .verify_string_greedy(script)
                    .unwrap()
                    .is_accepted(),
                valid,
                "{script}"
            );
            let result = parse_channel_payload(profile, Fold, script);
            if valid {
                assert_eq!(
                    result.unwrap(),
                    ExoToolCall::Fold(FoldRequest {
                        script: script.into()
                    })
                );
            } else {
                assert!(result.is_err(), "{script}");
            }
        }
    }
}

#[test]
fn branch_produced_fold_hud_handles_delimiters_and_legacy_wrapper() {
    use ExoChannel::Fold;
    let brackets = "]".repeat(255);
    let paths = [
        "src/a%2Cb.rs",
        "src/rate%3A.rs",
        "src/a]b[%5B\r\nc.rs",
        "one,two",
        "routes/[id].tsx",
        "a\"b\\[c]",
        &brackets,
    ]
    .map(|path| WorkspaceRelPath::new(path).unwrap());
    let branch = build_exo_isa_branches(
        &LegalExoChannelSet::new([Fold]),
        ExoBranchOptions {
            fold_hud: Some(FoldHudTelemetry {
                uncommitted_dirty_paths: &paths,
                dirty_base_rev_short: Some("rev\0"),
                ..Default::default()
            }),
            ..Default::default()
        },
    )
    .unwrap()
    .pop()
    .unwrap();
    let hud = branch.prefill_hud_text.unwrap();
    assert!(hud.contains(r#"dirty@"rev\u0000"="#));
    assert!(
        hud.contains(
            r#"[src/a%2Cb.rs, src/rate%3A.rs, "src/a]b[%5B\r\nc.rs", "one,two", "routes/[id].tsx", "a\"b\\[c]", "#
        ),
        "{hud:?}"
    );
    assert!(hud.contains(&format!("\"{brackets}\"]")));
    assert_eq!(
        legacy()[&Fold].grammar(),
        &GrammarUnderTest::Lark(branch.payload_grammar.to_llguidance_lark().unwrap().into_owned())
    );
    let script = "\n  ctx.keep_goal().build()\n";
    let req = ExoToolCall::Fold(FoldRequest {
        script: script.into(),
    });
    for (profile, encoded, verifiers) in [
        (ExoWireProfile::LegacyJson, LegacyJsonToolset::encode_exo_call(&req), legacy()),
        (ExoWireProfile::NativeSympathetic, NativeCodingToolset::encode_exo_call(&req), native()),
    ] {
        let encoded = encoded.unwrap();
        for prefix in ["", &hud] {
            let wire = format!("{prefix}{encoded}");
            assert!(verifiers[&Fold].verify_string_greedy(&wire).unwrap().is_accepted());
            assert_eq!(parse_channel_payload(profile, Fold, &wire).unwrap(), req);
        }
    }
    let wrapper = format!("{hud}{}", serde_json::json!({"script": script}));
    assert_eq!(
        parse_channel_payload(LegacyJson, Fold, &wrapper).unwrap(),
        req
    );
    rejects(Fold, &wrapper);
    let commented = format!(
        "# before HUD\n{hud}\n  # between HUD and wrapper\n{}",
        serde_json::json!({"script":script})
    );
    assert_eq!(
        parse_channel_payload(LegacyJson, Fold, &commented).unwrap(),
        req
    );
    assert!(!legacy()[&Fold]
        .verify_string_greedy(&wrapper)
        .unwrap()
        .is_accepted());
    assert!(parse_channel_payload(
        LegacyJson,
        Fold,
        "[kv=12]\n{\"script\":\"ctx.not_a_method()\"}"
    )
    .is_err());
    for prefix in [
        "[kv=]",
        "[kv=12\n34]",
        "[kv=12\r34]",
        "[kv=[[[x]]] b]",
        "[kv=12]]",
    ] {
        let raw = format!("{prefix}\n{script}");
        rejects(Fold, &raw);
        assert!(parse_channel_payload(LegacyJson, Fold, &raw).is_err());
        let wrapped = format!("{prefix}\n{}", serde_json::json!({"script":script}));
        assert!(
            parse_channel_payload(LegacyJson, Fold, &wrapped).is_err(),
            "{wrapped}"
        );
    }
}

#[test]
fn commit_continuations_must_be_indented_even_inside_quotes() {
    use ExoChannel::Commit;
    for (wire, argv) in [
        ("subject\nverify: cargo\n test", vec!["cargo", "test"]),
        ("subject\nverify:  cargo test\t", vec!["cargo", "test"]),
        (
            "subject\nverify: # run tests\n cargo test # trailing",
            vec!["cargo", "test"],
        ),
        (
            "subject\nverify: cargo '#' 'x#y'",
            vec!["cargo", "#", "x#y"],
        ),
        (
            "subject\nverify: cargo test\\\n ing",
            vec!["cargo", "testing"],
        ),
        (
            "subject\nverify: cargo 'one\n  two'",
            vec!["cargo", "one\n two"],
        ),
    ] {
        assert!(accepts(Commit, wire), "{wire}");
        let ExoToolCall::Commit(req) = NativeCodingToolset::decode_exo_call(Commit, wire).unwrap()
        else {
            panic!()
        };
        assert_eq!(req.verify_cmd.as_slice(), argv);
    }
    for wire in [
        "subject\nverify: # run tests",
        "subject\nverify: \t ",
        "subject\nverify: \n # cargo test",
        "subject\nverify: cargo test #\0",
    ] {
        rejects(Commit, wire);
    }
    for wire in [
        "subject\nverify: cargo\ntest",
        "subject\nverify: cargo 'one\ntwo'",
        "subject\nverify: cargo\n\ttest",
    ] {
        rejects(Commit, wire);
        let err = NativeCodingToolset::decode_exo_call(Commit, wire).unwrap_err();
        assert!(err.to_string().contains("with a space"));
    }
}

#[test]
fn fork_section_attributes_follow_both_modes() {
    use ExoChannel::Fork;
    for boot in ["cached_clone", "doorway_fresh"] {
        for ownership in ["unrestricted", "prefixes"] {
            for trim in [false, true] {
                for owned in [false, true] {
                    let mut wire =
                        format!("# fork: helper\n## a | reviewer | {boot} | {ownership}\n");
                    if trim {
                        wire.push_str("# boot_trim_script: del ctx.t1\n");
                    }
                    if owned {
                        wire.push_str("# owned_path: src\n");
                    }
                    wire.push_str("~~~\nreview\n~~~");
                    let valid =
                        (!trim || boot == "cached_clone") && (!owned || ownership == "prefixes");
                    assert_eq!(accepts(Fork, &wire), valid, "{wire}");
                    assert_eq!(
                        NativeCodingToolset::decode_exo_call(Fork, &wire).is_ok(),
                        valid,
                        "{wire}"
                    );
                }
            }
        }
    }
}

#[test]
fn rg_comments_start_between_words_not_inside_arguments() {
    use ExoChannel::Rg;
    for wire in [
        "-g '#*.rs' -C '2' pat#hash # trailing ' quote",
        "# leading\n-g # glob below\n\\#*.rs --context \"2\" pat#hash # end\n",
        "-g '#*.rs' -C 2 'pat#hash' \t# no path",
    ] {
        assert!(accepts(Rg, wire), "{wire:?}");
        let ExoToolCall::Rg(req) = NativeCodingToolset::decode_exo_call(Rg, wire).unwrap() else {
            panic!()
        };
        assert_eq!(req.glob.as_deref(), Some("#*.rs"));
        assert_eq!(req.pat, "pat#hash");
        assert_eq!(req.context_lines, 2);
        assert_eq!(req.path, WorkspaceRelPath::root_dot());
    }
    for wire in [
        "# no pattern",
        "-C # no value",
        "-i # no pattern",
        "-m '#2' pat",
        "-C 2#suffix pat",
        "pat dir # comment\nextra",
    ] {
        rejects(Rg, wire);
    }
}

#[test]
fn fold_slice_trivia_and_path_segment_spaces_match_the_parser() {
    use ExoChannel::Fold;
    for (script, valid) in [
        (
            "del ctx.t1.thinking[ 1 # not ]:99\n : # also ]\n -2 # end\n ]",
            true,
        ),
        (
            "del ctx.t1.thinking[ # no lower bound\n : # no upper bound\n ]",
            true,
        ),
        ("del ctx.t1.thinking[-1 # index\n ]", true),
        ("del ctx.t1.thinking[-2:]", true),
        ("del ctx.t1.thinking[-02:]", false),
        ("del ctx.t1.thinking[+2:]", false),
        ("del ctx.t1.thinking[1 # no colon\n 2]", false),
        ("del ctx.t1.thinking[- # split number\n 2]", false),
        ("ctx.pin_file('dir / name.rs', 1, 2).build()", false),
        (r#"ctx.pin_file("a/ /b\u0020/c", 1, 2).build()"#, false),
        ("ctx.t1['dir/ file.rs'].slice(1, 2)", false),
        ("ctx.pin_file(' dir/file.rs', 1, 2).build()", false),
        (r"ctx.pin_file('dir/file.rs\u2003', 1, 2).build()", false),
        ("ctx.t1['dir/a b.rs'].slice(1, 2)", true),
        (r"ctx.pin_file('dir/\u002e./file.rs', 1, 2).build()", false),
    ] {
        assert_eq!(accepts(Fold, script), valid, "{script}");
        assert_eq!(parse_fold_program(script).is_ok(), valid, "{script}");
        for profile in [
            ExoWireProfile::LegacyJson,
            ExoWireProfile::NativeSympathetic,
        ] {
            let decoded = parse_channel_payload(profile, Fold, script);
            if valid {
                assert_eq!(
                    decoded.unwrap(),
                    ExoToolCall::Fold(FoldRequest {
                        script: script.into()
                    })
                );
            } else {
                assert!(decoded.is_err(), "{script}");
            }
        }
    }
}

#[test]
fn native_read_preserves_quoted_edges_but_legacy_paths_and_fold_reject_them() {
    use ExoChannel::{Fold, Read};
    let profile = ExoWireProfile::NativeSympathetic;
    for (wire_path, stored) in [
        (" src/lib.rs/", " src/lib.rs"),
        (" src/lib.rs", " src/lib.rs"),
        ("src/lib.rs ", "src/lib.rs "),
        (" src/lib.rs\t", " src/lib.rs\t"),
        ("./src /lib.rs", "src /lib.rs"),
        ("src/\u{2003}lib.rs", "src/\u{2003}lib.rs"),
    ] {
        let literal = serde_json::to_string(wire_path).unwrap();
        let read = format!("{literal}:1-2");
        assert!(accepts(Read, &read));
        let call = parse_channel_payload(profile, Read, &read).unwrap();
        let ExoToolCall::Read(req) = &call else {
            panic!()
        };
        let expected = &req.spans.as_slice()[0].path;
        assert_eq!(expected.as_str(), stored);
        check::<NativeCodingToolset>(&call, profile, native());
        assert!(LegacyJsonToolset::encode_exo_call(&call).is_err());
        let json = format!(r#"{{"path":{literal}}}"#);
        assert!(!legacy()[&Read].verify_string_greedy(&json).unwrap().is_accepted());
        assert!(parse_channel_payload(LegacyJson, Read, &json).is_err());
        let script =
            format!("ctx.pin_file({literal}, 1, 2).build(); ctx.t1[{literal}].slice(1, 2)");
        rejects(Fold, &script);
        assert!(parse_channel_payload(LegacyJson, Fold, &script).is_err());
        let wrapper = serde_json::json!({"script": script}).to_string();
        assert!(parse_channel_payload(LegacyJson, Fold, &wrapper).is_err());
        let fold = ExoToolCall::Fold(FoldRequest { script });
        assert!(LegacyJsonToolset::encode_exo_call(&fold).is_err());
        assert!(NativeCodingToolset::encode_exo_call(&fold).is_err());
    }
    for literal in [r#""./src/a b.rs/""#, r#""src\/a\u0020b.rs""#, r#""src/\u002e file""#] {
        let read = format!(r#"{{"path":{literal}}}"#);
        let fold = format!("ctx.pin_file({literal}, 1, 2).build()");
        for (channel, wire) in [(Read, read), (Fold, fold)] {
            assert!(legacy()[&channel].verify_string_greedy(&wire).unwrap().is_accepted(), "{wire}");
            let call = parse_channel_payload(LegacyJson, channel, &wire).unwrap();
            check::<LegacyJsonToolset>(&call, ExoWireProfile::LegacyJson, legacy());
        }
    }
}

#[test]
fn coordination_headers_require_bare_typed_values() {
    use ExoChannel::{MsgParent, MsgSubagent, Rewind};
    let profile = ExoWireProfile::NativeSympathetic;
    for (channel, key, value) in [
        (Rewind, "to_turn", "t3"),
        (MsgSubagent, "to", "root/sub"),
        (MsgParent, "blocking", "true"),
    ] {
        let bare = format!("# @exo {key}: {value}\nbody");
        assert!(accepts(channel, &bare));
        assert!(parse_channel_payload(profile, channel, &bare).is_ok());
        let quoted = format!("# @exo {key}: \"{value}\"\nbody");
        rejects(channel, &quoted);
        assert!(parse_channel_payload(profile, channel, &quoted).is_err());
    }
}

#[test]
fn fold_range_order_and_method_errors_are_parser_diagnostics() {
    use ExoChannel::Fold;
    let spaced = "del ctx.t1 \t..=t2";
    let expected = ExoToolCall::Fold(FoldRequest {
        script: spaced.into(),
    });
    assert_eq!(
        parse_channel_payload(
            LegacyJson,
            Fold,
            &serde_json::json!({"script":spaced}).to_string()
        )
        .unwrap(),
        expected
    );
    for (profile, verifiers) in [
        (ExoWireProfile::NativeSympathetic, native()),
        (ExoWireProfile::LegacyJson, legacy()),
    ] {
        let verify = |raw| {
            verifiers[&Fold]
                .verify_string_greedy(raw)
                .unwrap()
                .is_accepted()
        };
        assert!(verify(spaced));
        assert_eq!(
            parse_channel_payload(profile, Fold, spaced).unwrap(),
            expected
        );
        for (script, syntax_ok, diagnostic) in [
            (
                "ctx.pin_file('a.rs', 2, 1).build()",
                true,
                "inverted line bounds",
            ),
            ("del ctx.t3..=t2", true, "inverted turn delete range"),
            (
                "ctx.not_a_method().build()",
                false,
                "unknown fold retention method",
            ),
        ] {
            assert_eq!(verify(script), syntax_ok);
            let err = parse_channel_payload(profile, Fold, script).unwrap_err();
            assert!(err.to_string().contains(diagnostic), "{err}");
        }
    }
}

#[test]
fn native_metadata_is_literal_unless_quoted_and_timeout_is_bounded() {
    use ExoChannel::*;
    for value in ["Use 50%", "%0A", "100%", "quote: \" and slash: \\"] {
        let wire = format!("# @exo option: {value}\nblocker");
        assert!(accepts(Escalate, &wire));
        let ExoToolCall::Escalate(req) =
            NativeCodingToolset::decode_exo_call(Escalate, &wire).unwrap()
        else {
            panic!()
        };
        assert_eq!(req.options.as_slice(), &[value]);
        let wire = format!("# @exo symbol: {value}\nbody");
        assert!(accepts(MsgParent, &wire));
        let ExoToolCall::MsgParent(req) =
            NativeCodingToolset::decode_exo_call(MsgParent, &wire).unwrap()
        else {
            panic!()
        };
        assert_eq!(req.symbol.as_deref(), Some(value));
    }
    for invalid in [r#""bad\x""#, r#""\u0000""#, r#""\uD800""#, "\"\""] {
        rejects(MsgParent, &format!("# @exo symbol: {invalid}\nbody"));
    }
    for channel in [Bash, Python] {
        rejects(channel, "# @exo timeout_ms: 18446744073709551616\nx");
        let max = format!("# @exo timeout_ms: {}\nx", u64::MAX);
        assert!(accepts(channel, &max));
        assert!(NativeCodingToolset::decode_exo_call(channel, &max).is_ok());
        let comment = "# @exotic: setup\nx";
        let req = NativeCodingToolset::decode_exo_call(channel, comment).unwrap();
        assert!(accepts(channel, comment));
        assert_eq!(NativeCodingToolset::encode_exo_call(&req).unwrap(), comment);
    }
    assert!(
        LegacyJsonToolset::encode_exo_call(&ExoToolCall::Python(PythonRequest {
            source: "print(1)".into(),
            timeout_ms: Some(0)
        }))
        .is_err()
    );
    rejects(Read, "src/a.rs :1");
    let wire = r#""src/a.rs ":1"#;
    assert!(accepts(Read, wire));
    let ExoToolCall::Read(req) = NativeCodingToolset::decode_exo_call(Read, wire).unwrap() else {
        panic!()
    };
    assert_eq!(req.spans.as_slice()[0].path.as_str(), "src/a.rs ");
}

#[test]
fn rg_flags_are_checked_after_posix_quote_removal() {
    use ExoChannel::Rg;
    for wire in ["'-'i pat", "-'i' pat", "\\-i pat"] {
        assert!(accepts(Rg, wire), "{wire}");
        let ExoToolCall::Rg(req) = NativeCodingToolset::decode_exo_call(Rg, wire).unwrap() else {
            panic!()
        };
        assert!(req.case_insensitive);
        assert_eq!(req.pat, "pat");
    }
    let wire = "--off''set '2' needle";
    assert!(accepts(Rg, wire));
    let ExoToolCall::Rg(req) = NativeCodingToolset::decode_exo_call(Rg, wire).unwrap() else {
        panic!()
    };
    assert_eq!(req.offset, 2);
    for wire in [
        "-m 0 pat",
        "-m '00' pat",
        "-i -i pat",
        "-C '2' -C '3' needle",
        "-i --ignore-case pat",
    ] {
        rejects(Rg, wire);
    }
    let wire = "-F '<needle>'";
    assert!(accepts(Rg, wire));
    let ExoToolCall::Rg(req) = NativeCodingToolset::decode_exo_call(Rg, wire).unwrap() else {
        panic!()
    };
    let compiled = regex::Regex::new(&req.pat).unwrap();
    assert!(compiled.is_match("<needle>"));
    assert!(!compiled.is_match("needle"));
}

#[test]
fn fences_use_the_smallest_noncolliding_width_and_match_at_every_boundary() {
    use ExoChannel::{Edit, Fork};
    rejects(Edit, "a\n<<<<<<<<\nx\n========\ny\n>>>>>>>");
    rejects(Edit, "a\n<<<<<<<<\nx\n=======\ny\n>>>>>>>>");
    let header = "# fork: helper\n## a | reviewer | doorway_fresh | prefixes\n";
    rejects(Fork, &format!("{header}~~~~\ncontract\n~~~"));
    let body = format!("{}literal\n{}", "<".repeat(512), "=".repeat(9));
    let edit = ExoToolCall::Edit(EditRequest {
        edits: NonEmptyVec::from_head_tail(
            SingleFileEdit {
                path: WorkspaceRelPath::new("a").unwrap(),
                old: body.clone(),
                new: "y".into(),
                replace_all: false,
            },
            [],
        ),
    });
    let wire = NativeCodingToolset::encode_exo_call(&edit).unwrap();
    let framing_bytes = wire.len() - body.len() - "y".len();
    assert_eq!(framing_bytes, 1 + 5 + 3 * 7);
    check::<NativeCodingToolset>(&edit, ExoWireProfile::NativeSympathetic, native());
    let collision = "a\n<<<<<<<<\n<<<<<<<\n=========\n========\ny\n>>>>>>>>";
    assert!(accepts(Edit, collision));
    let req = NativeCodingToolset::decode_exo_call(Edit, collision).unwrap();
    assert_eq!(
        NativeCodingToolset::encode_exo_call(&req).unwrap(),
        collision
    );
    let contract = format!("{header}~~~~\n~~~\n~~~~~\n~~~~");
    assert!(accepts(Fork, &contract));
    let req = NativeCodingToolset::decode_exo_call(Fork, &contract).unwrap();
    assert_eq!(
        NativeCodingToolset::encode_exo_call(&req).unwrap(),
        contract
    );
}

#[test]
fn native_fork_rejects_a_mixed_trim_batch_before_dispatch() {
    let batch = "# fork: subtasks\n## first | reviewer | cached_clone | prefixes\n# boot_trim_script: ctx.keep_goal().build()\n~~~\nreview\n~~~\n## second | reviewer | cached_clone | prefixes\n# boot_trim_script: ctx.not_a_method()\n~~~\nreview\n~~~";
    let profile = ExoWireProfile::NativeSympathetic;
    assert!(parse_channel_payload(profile, ExoChannel::Fork, batch).is_err());
    for script in [
        "[kv=]\ndel ctx.t1",
        "[kv=12]\ndel ctx.t1",
        "del ctx.t1; [kv=12] del ctx.t2",
        ";del ctx.t1",
    ] {
        let header = serde_json::to_string(script).unwrap();
        assert!(
            parse_channel_payload(
                profile,
                ExoChannel::Fork,
                &batch.replace("ctx.not_a_method()", &header)
            )
            .is_err(),
            "{script}"
        );
        if script.contains("[kv=") {
            assert!(parse_fold_program(script).is_err());
        }
    }
    let good = batch.replace("ctx.not_a_method()", "del ctx.t3");
    let call = parse_channel_payload(profile, ExoChannel::Fork, &good).unwrap();
    check::<NativeCodingToolset>(&call, profile, native());
}

#[test]
fn profiles_and_reviewer_mount_the_expected_tools() {
    let legal = LegalExoChannelSet::new(ExoChannel::ALL);
    assert_eq!(ExoWireProfile::default(), ExoWireProfile::LegacyJson);
    assert_eq!(
        build_exo_isa_branches(
            &legal,
            ExoBranchOptions {
                profile: ExoWireProfile::LegacyJson,
                ..Default::default()
            }
        )
        .unwrap(),
        build_exo_isa_branches(&legal, ExoBranchOptions::default()).unwrap()
    );
    for branch in
        build_exo_isa_branches(&legal, ExoBranchOptions { profile: ExoWireProfile::NativeSympathetic, ..Default::default() })
            .unwrap()
    {
        assert!(matches!(
            branch.payload_grammar,
            GrammarCartridgeSpec::LarkGrammar(_)
        ));
    }
    for profile in [
        ExoWireProfile::LegacyJson,
        ExoWireProfile::NativeSympathetic,
        ExoWireProfile::TmlNativeBash,
        ExoWireProfile::TmlNativeTools,
    ] {
        let legend = render_byte0_legend_for_profile(profile);
        assert!(!legend.is_empty(), "{profile:?}");
        match profile {
            ExoWireProfile::LegacyJson => {
                assert_eq!(legend, portia_exo::EXO_TOOL_DECLARE_JSON);
                assert_eq!(legend, portia_core::exo::EXO_TOOL_DECLARE_XML);
                assert!(legend.starts_with('[') && legend.ends_with(']'));
            }
            ExoWireProfile::NativeSympathetic => {
                assert_eq!(legend.lines().count(), 13);
                assert!(!legend.contains("\"path\""));
            }
            ExoWireProfile::TmlNativeBash => {
                assert_eq!(legend, portia_core::exo::TML_NATIVE_BASH_TOOL_DECLARE_JSON);
                assert!(legend.starts_with('[') && legend.ends_with(']'));
            }
            ExoWireProfile::TmlNativeTools => {
                assert_eq!(legend, portia_core::exo::TML_NATIVE_TOOLS_TOOL_DECLARE_JSON);
                assert!(legend.starts_with('[') && legend.ends_with(']'));
            }
        }
    }
    let mut mounted = BTreeMap::new();
    ReviewerReadOnlyToolset::collect_compiled_wires(&mut mounted).unwrap();
    assert_eq!(mounted.len(), 8);
    for channel in [
        ExoChannel::Edit,
        ExoChannel::Commit,
        ExoChannel::Fork,
        ExoChannel::MsgSubagent,
        ExoChannel::Rewind,
    ] {
        assert!(!mounted.contains_key(&channel));
        assert!(ReviewerReadOnlyToolset::decode_exo_call(channel, "anything").is_err());
    }
}
