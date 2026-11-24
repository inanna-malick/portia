//! `portia-exo::schema` verification suite (`13`-channel Special-Token ISA):
//! - Byte-0 `EXO_TOOL_DECLARE_JSON` exact catamorphism parity against `portia_core::exo::EXO_TOOL_DECLARE_XML`,
//! - Exhaustive `7! = 5,040` `rg` key-order permutations (`GrammarVerifier` + `parse_channel_payload` on direct `{...}`),
//! - All `13` `ExoChannel` opcodes arbitrary key-permuted wire JSON round-trip & straddled-BPE token-partition fuzzing,
//! - Strict negative rejection (duplicate keys, missing required, unknown/XOR keys, lone UTF-16 surrogates, NUL, `old == new`, `lo > hi`, path traversal).

use lark_bpe_proptest::strategies::arb_token_partition_for_bytes;
use lark_bpe_proptest::{
    shannon_entropy_weighted_kl_from_logits, GrammarAuditSuite, GrammarUnderTest, GrammarVerifier,
    TokenLocusKind, TokenizerHarness,
};
use portia_core::proptest_support::arb_hostile_json_string;
use portia_exo::schema::compile_fold_fluent_lark;
use portia_exo::{
    all_exo_tool_schemas, compile_tool_unordered_lark, exo_tool_schema, parse_channel_payload,
    parse_fold_program, render_exo_tool_declare_json, ActorId, BashRequest, CommitRequest,
    EditRequest, EscalateRequest, ExoChannel, ExoForkKind, ExoRoleStance, ExoToolCall, FoldRequest,
    ForkBootMode, ForkRequest, LineSpanSpec, ModelVisibleToolError, MsgParentRequest,
    MsgSubagentRequest, NonEmptyVec, OwnedPathSet, PythonRequest, ReadRequest, RespondRequest,
    RewindRequest, RgRequest, SingleFileEdit, SubtaskSpec, TurnId, WorkspaceRelPath,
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

fn shuffle_pairs(mut pairs: Vec<String>, seed: u64, ws: &str) -> String {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    for idx in (1..pairs.len()).rev() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let pick = (state.wrapping_mul(0x2545_f491_4f6c_dd1d) as usize) % (idx + 1);
        pairs.swap(idx, pick);
    }
    format!("{{{ws}{}{ws}}}", pairs.join(&format!(",{ws}")))
}

fn arb_rel_path() -> BoxedStrategy<WorkspaceRelPath> {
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

fn arb_wire_str(nonempty: bool) -> BoxedStrategy<(String, String)> {
    let hostile = arb_hostile_json_string().prop_map(move |mut s| {
        s.retain(|c| c != '\0');
        if nonempty && s.is_empty() {
            s.push('k');
        }
        let wire = serde_json::to_string(&s).unwrap();
        (s, wire)
    });
    let escapes = prop_oneof![
        Just(("<xml>".to_string(), "\"\\u003cxml\\u003e\"".to_string())),
        Just((
            "crab:\u{1f980}".to_string(),
            "\"crab:\\ud83e\\udd80\"".to_string(),
        )),
        Just((
            "<|end_message|>".to_string(),
            "\"<|end_message|>\"".to_string(),
        )),
    ];
    prop_oneof![5 => hostile, 2 => escapes].boxed()
}

fn arb_line_span_and_wire() -> BoxedStrategy<(LineSpanSpec, String)> {
    (
        arb_rel_path(),
        prop::option::of(1usize..=500),
        prop::option::of(1usize..=500),
        any::<u64>(),
        prop::sample::select(vec!["", " "]),
    )
        .prop_map(|(path, raw_lo, raw_hi, seed, ws)| {
            let (lo, hi) = match (raw_lo, raw_hi) {
                (Some(a), Some(b)) if a > b => (Some(b), Some(a)),
                other => other,
            };
            let mut pairs = vec![format!(
                "\"path\":{ws}{}",
                serde_json::to_string(path.as_str()).unwrap()
            )];
            if let Some(l) = lo {
                pairs.push(format!("\"lo\":{ws}{l}"));
            }
            if let Some(h) = hi {
                pairs.push(format!("\"hi\":{ws}{h}"));
            }
            (
                LineSpanSpec { path, lo, hi },
                shuffle_pairs(pairs, seed, ws),
            )
        })
        .boxed()
}

fn arb_single_edit_and_wire() -> BoxedStrategy<(SingleFileEdit, String)> {
    (
        arb_rel_path(),
        arb_wire_str(false),
        arb_wire_str(false),
        prop::option::of(any::<bool>()),
        any::<u64>(),
        prop::sample::select(vec!["", " "]),
    )
        .prop_map(|(path, (old, old_w), (mut new, mut new_w), rep_opt, seed, ws)| {
            if old == new {
                new.push_str("_v2");
                new_w = serde_json::to_string(&new).unwrap();
            }
            let replace_all = rep_opt.unwrap_or(false);
            let mut pairs = vec![
                format!(
                    "\"path\":{ws}{}",
                    serde_json::to_string(path.as_str()).unwrap()
                ),
                format!("\"old\":{ws}{old_w}"),
                format!("\"new\":{ws}{new_w}"),
            ];
            if let Some(r) = rep_opt {
                pairs.push(format!("\"replace_all\":{ws}{r}"));
            }
            (
                SingleFileEdit {
                    path,
                    old,
                    new,
                    replace_all,
                },
                shuffle_pairs(pairs, seed, ws),
            )
        })
        .boxed()
}

/// Generates `(expected_call, direct_args_wire_json)` across all `13` `ExoChannel` opcodes with
/// arbitrary optional subsets and permuted JSON object keys.
fn arb_tool_call_and_args_wire() -> BoxedStrategy<(ExoToolCall, String)> {
    let read_strat = prop_oneof![
        arb_line_span_and_wire().prop_map(|(span, wire)| {
            (
                ExoToolCall::Read(ReadRequest {
                    spans: NonEmptyVec::singleton(span),
                }),
                wire,
            )
        }),
        proptest::collection::vec(arb_line_span_and_wire(), 1..=3).prop_map(|items| {
            let (spans, wires): (Vec<_>, Vec<_>) = items.into_iter().unzip();
            (
                ExoToolCall::Read(ReadRequest {
                    spans: NonEmptyVec::try_new(spans).unwrap(),
                }),
                format!("{{\"spans\":[{}]}}", wires.join(",")),
            )
        }),
    ];

    let rg_strat = (
        arb_wire_str(true),
        prop::option::of(arb_rel_path()),
        prop::option::of(1usize..=200),
        prop::option::of(0usize..=100),
        prop::option::of(arb_wire_str(true)),
        prop::option::of(any::<bool>()),
        prop::option::of(0usize..=10),
        any::<u64>(),
        prop::sample::select(vec!["", " "]),
    )
        .prop_map(
            |(
                (pat, pat_w),
                path_opt,
                hits_opt,
                off_opt,
                glob_opt,
                ci_opt,
                ctx_opt,
                seed,
                ws,
            )| {
                let mut pairs = vec![format!("\"pat\":{ws}{pat_w}")];
                if let Some(p) = &path_opt {
                    pairs.push(format!(
                        "\"path\":{ws}{}",
                        serde_json::to_string(p.as_str()).unwrap()
                    ));
                }
                if let Some(h) = hits_opt {
                    pairs.push(format!("\"max_hits\":{ws}{h}"));
                }
                if let Some(o) = off_opt {
                    pairs.push(format!("\"offset\":{ws}{o}"));
                }
                if let Some((_, gw)) = &glob_opt {
                    pairs.push(format!("\"glob\":{ws}{gw}"));
                }
                if let Some(ci) = ci_opt {
                    pairs.push(format!("\"case_insensitive\":{ws}{ci}"));
                }
                if let Some(c) = ctx_opt {
                    pairs.push(format!("\"context_lines\":{ws}{c}"));
                }
                let req = RgRequest {
                    pat,
                    path: path_opt.unwrap_or_else(WorkspaceRelPath::root_dot),
                    max_hits: hits_opt.unwrap_or(portia_exo::schema::defs::DEFAULT_RG_MAX_HITS),
                    offset: off_opt.unwrap_or(0),
                    glob: glob_opt.map(|(g, _)| g),
                    case_insensitive: ci_opt.unwrap_or(false),
                    context_lines: ctx_opt.unwrap_or(0),
                };
                (ExoToolCall::Rg(req), shuffle_pairs(pairs, seed, ws))
            },
        );

    let edit_strat = prop_oneof![
        arb_single_edit_and_wire().prop_map(|(ed, wire)| {
            (
                ExoToolCall::Edit(EditRequest {
                    edits: NonEmptyVec::singleton(ed),
                }),
                wire,
            )
        }),
        proptest::collection::vec(arb_single_edit_and_wire(), 1..=3).prop_map(|items| {
            let (edits, wires): (Vec<_>, Vec<_>) = items.into_iter().unzip();
            (
                ExoToolCall::Edit(EditRequest {
                    edits: NonEmptyVec::try_new(edits).unwrap(),
                }),
                format!("{{\"edits\":[{}]}}", wires.join(",")),
            )
        }),
    ];

    let bash_strat = (
        arb_wire_str(true),
        prop::option::of(1u64..=60_000),
        any::<u64>(),
        prop::sample::select(vec!["", " "]),
    )
        .prop_map(|((cmd, cmd_w), timeout_ms, seed, ws)| {
            let mut pairs = vec![format!("\"cmd\":{ws}{cmd_w}")];
            if let Some(ms) = timeout_ms {
                pairs.push(format!("\"timeout_ms\":{ws}{ms}"));
            }
            (
                ExoToolCall::Bash(BashRequest { cmd, timeout_ms }),
                shuffle_pairs(pairs, seed, ws),
            )
        });

    let python_strat = (
        arb_wire_str(true),
        prop::option::of(1u64..=60_000),
        any::<u64>(),
        prop::sample::select(vec!["", " "]),
    )
        .prop_map(|((source, src_w), timeout_ms, seed, ws)| {
            let mut pairs = vec![format!("\"source\":{ws}{src_w}")];
            if let Some(ms) = timeout_ms {
                pairs.push(format!("\"timeout_ms\":{ws}{ms}"));
            }
            (
                ExoToolCall::Python(PythonRequest { source, timeout_ms }),
                shuffle_pairs(pairs, seed, ws),
            )
        });

    let fold_strat = (arb_wire_str(true), prop::sample::select(vec!["", " "])).prop_map(
        |((script, script_w), ws)| {
            (
                ExoToolCall::Fold(FoldRequest { script }),
                format!("{{{ws}\"script\":{ws}{script_w}{ws}}}"),
            )
        },
    );

    let commit_strat = (
        proptest::collection::vec(arb_wire_str(true), 1..=3),
        arb_wire_str(true),
        any::<u64>(),
        prop::sample::select(vec!["", " "]),
    )
        .prop_map(|(argv, (message, msg_w), seed, ws)| {
            let (cmd_strs, cmd_wires): (Vec<_>, Vec<_>) = argv.into_iter().unzip();
            let pairs = vec![
                format!("\"verify_cmd\":{ws}[{}]", cmd_wires.join(",")),
                format!("\"message\":{ws}{msg_w}"),
            ];
            (
                ExoToolCall::Commit(CommitRequest {
                    message,
                    verify_cmd: NonEmptyVec::try_new(cmd_strs).unwrap(),
                }),
                shuffle_pairs(pairs, seed, ws),
            )
        });

    let rewind_strat = (
        0u32..=250,
        arb_wire_str(true),
        any::<u64>(),
        prop::sample::select(vec!["", " "]),
    )
        .prop_map(|(turn_idx, (lesson, lesson_w), seed, ws)| {
            let to_turn = TurnId(turn_idx);
            let pairs = vec![
                format!("\"to_turn\":{ws}\"{to_turn}\""),
                format!("\"lesson\":{ws}{lesson_w}"),
            ];
            (
                ExoToolCall::Rewind(RewindRequest { to_turn, lesson }),
                shuffle_pairs(pairs, seed, ws),
            )
        });

    let fork_strat = (
        prop::sample::select(vec![
            (ExoForkKind::Subtasks, "subtasks"),
            (ExoForkKind::Helper, "helper"),
            (ExoForkKind::Speculative, "speculative"),
        ]),
        prop::sample::select(ExoRoleStance::ALL.to_vec()),
        arb_rel_path(),
        arb_wire_str(true),
        any::<u64>(),
        prop::sample::select(vec!["", " "]),
    )
        .prop_map(|((kind, kind_s), stance, rel, (contract, contract_w), seed, ws)| {
            let mut pset = BTreeSet::new();
            pset.insert(rel.clone());
            let sub = SubtaskSpec {
                name: "impl/parser".to_string(),
                role_stance: stance,
                boot_mode: ForkBootMode::CachedClone {
                    boot_trim_script: None,
                },
                owned_paths: OwnedPathSet::Prefixes(pset),
                contract,
            };
            let sub_pairs = vec![
                format!("\"name\":{ws}\"impl/parser\""),
                format!("\"role_stance\":{ws}\"{}\"", stance.as_str()),
                format!("\"boot_mode\":{ws}{{\"mode\":\"cached_clone\"}}"),
                format!(
                    "\"owned_paths\":{ws}{{\"kind\":\"prefixes\",\"paths\":[{}]}}",
                    serde_json::to_string(rel.as_str()).unwrap()
                ),
                format!("\"contract\":{ws}{contract_w}"),
            ];
            let sub_wire = shuffle_pairs(sub_pairs, seed, ws);
            let outer_pairs = vec![
                format!("\"kind\":{ws}\"{kind_s}\""),
                format!("\"subtasks\":{ws}[{sub_wire}]"),
            ];
            (
                ExoToolCall::Fork(ForkRequest {
                    kind,
                    subtasks: NonEmptyVec::singleton(sub),
                }),
                shuffle_pairs(outer_pairs, seed.wrapping_add(7), ws),
            )
        });

    let msg_sub_strat = (
        arb_wire_str(true),
        prop::option::of(arb_rel_path()),
        any::<u64>(),
        prop::sample::select(vec!["", " "]),
    )
        .prop_map(|((directive, dir_w), grant_opt, seed, ws)| {
            let actor = ActorId::new("impl/parser").unwrap();
            let mut pairs = vec![
                format!("\"to\":{ws}[\"impl/parser\"]"),
                format!("\"directive\":{ws}{dir_w}"),
            ];
            let mut grant_paths = Vec::new();
            if let Some(gp) = grant_opt {
                pairs.push(format!(
                    "\"grant_paths\":{ws}[{}]",
                    serde_json::to_string(gp.as_str()).unwrap()
                ));
                grant_paths.push(gp);
            }
            (
                ExoToolCall::MsgSubagent(MsgSubagentRequest {
                    to: NonEmptyVec::singleton(actor),
                    directive,
                    grant_paths,
                }),
                shuffle_pairs(pairs, seed, ws),
            )
        });

    let msg_parent_strat = (
        arb_wire_str(true),
        prop::option::of(arb_wire_str(true)),
        prop::option::of(any::<bool>()),
        any::<u64>(),
        prop::sample::select(vec!["", " "]),
    )
        .prop_map(|((intent, int_w), sym_opt, block_opt, seed, ws)| {
            let mut pairs = vec![format!("\"intent\":{ws}{int_w}")];
            if let Some((_, sw)) = &sym_opt {
                pairs.push(format!("\"symbol\":{ws}{sw}"));
            }
            if let Some(b) = block_opt {
                pairs.push(format!("\"blocking\":{ws}{b}"));
            }
            (
                ExoToolCall::MsgParent(MsgParentRequest {
                    intent,
                    symbol: sym_opt.map(|(s, _)| s),
                    sig: None,
                    blocking: block_opt.unwrap_or(false),
                }),
                shuffle_pairs(pairs, seed, ws),
            )
        });

    let escalate_strat = (
        arb_wire_str(true),
        proptest::collection::vec(arb_wire_str(true), 1..=2),
        any::<u64>(),
        prop::sample::select(vec!["", " "]),
    )
        .prop_map(|((blocker, blk_w), opts, seed, ws)| {
            let (opt_strs, opt_wires): (Vec<_>, Vec<_>) = opts.into_iter().unzip();
            let pairs = vec![
                format!("\"blocker\":{ws}{blk_w}"),
                format!("\"options\":{ws}[{}]", opt_wires.join(",")),
            ];
            (
                ExoToolCall::Escalate(EscalateRequest {
                    blocker,
                    options: NonEmptyVec::try_new(opt_strs).unwrap(),
                }),
                shuffle_pairs(pairs, seed, ws),
            )
        });

    let respond_strat = (
        arb_wire_str(true),
        prop::option::of(proptest::collection::vec(arb_rel_path(), 0..=3)),
        any::<u64>(),
        prop::sample::select(vec!["", " "]),
    )
        .prop_map(|((summary, sum_w), paths_opt, seed, ws)| {
            let mut pairs = vec![format!("\"summary\":{ws}{sum_w}")];
            if let Some(paths) = &paths_opt {
                let p_wires: Vec<String> = paths
                    .iter()
                    .map(|p| serde_json::to_string(p.as_str()).unwrap())
                    .collect();
                pairs.push(format!("\"changed_paths\":{ws}[{}]", p_wires.join(",")));
            }
            (
                ExoToolCall::Respond(RespondRequest {
                    summary,
                    changed_paths: paths_opt.unwrap_or_default(),
                }),
                shuffle_pairs(pairs, seed, ws),
            )
        });

    prop_oneof![
        read_strat,
        rg_strat,
        edit_strat,
        bash_strat,
        python_strat,
        fold_strat,
        commit_strat,
        rewind_strat,
        fork_strat,
        msg_sub_strat,
        msg_parent_strat,
        escalate_strat,
        respond_strat,
    ]
    .boxed()
}

#[test]
fn exo_declare_json_and_lark_counter_invariants_hold() {
    assert_eq!(render_exo_tool_declare_json(), EXO_TOOL_DECLARE_JSON);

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
    assert!(
        !fold_lark.lark_source.contains("{0,"),
        "forbidden bounded counter unrolling in FoldFluentLark:\n{}",
        fold_lark.lark_source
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
        "ctx.keep_goal().h2(\"Summary\", \"Fixed parser\").pin_file(\"src/lib.rs\", 10, 40).trim_thinking(t0, \"explore\", \"isolated bug\").drop_sections_except(\"t1\", [\"plan\"]).keep_last_turns(2).build()".to_string(),
        "(ctx.keep_goal().h2(title=\"Plan\", body=\"Done\").pin_file(path=\"pkg/a.py\", lo=5, hi=25).keep_last_turns(keep_last=1).build())".to_string(),
        "[kv=4820 turns=t0..=t4 collapsible=5]\nctx.keep_goal().trim_thinking(turn=t2, slug=\"dead_end\", summary=\"pruned\").keep_last_turns(turns=3).build()".to_string(),
        "del ctx.t0..=t2; ctx.t3[\"src/lib.rs\"].slice(lo=1, hi=12); ctx.t3.trim_thinking(\"explore\", \"short\"); ctx.t4.drop_sections_except([\"plan\", \"diff\"])".to_string(),
        "del ctx.before_last(turns=2)\ndel ctx.t3.thinking[\"scratch\"]\ndel ctx.t3.thinking[-2:]\ndel ctx.t4.thinking[:]".to_string(),
    ];
    let must_reject = vec![
        String::new(),
        "ctx.build()".to_string(),
        "ctx.keep_goal()".to_string(),
        "del ctx.goal".to_string(),
        "del ctx.system".to_string(),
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
        must_reject,
        max_step_micros_budget: 100_000,
    };
    fold_verifier.verify_batch_suite(&fold_suite).unwrap();

    for valid in &must_accept {
        let call = parse_channel_payload(ExoChannel::Fold, valid).expect("fold channel payload");
        let ExoToolCall::Fold(req) = call else {
            panic!("expected ExoToolCall::Fold");
        };
        assert!(
            parse_fold_program(&req.script).is_ok(),
            "L(FoldFluentLark) must parse cleanly under parse_fold_program: {}",
            req.script
        );
    }
    let json_fold = parse_channel_payload(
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

    // Verify `FirstUnforcedLocus` on `Rg` (`{"pat":"alpha"}` vs `{"pat":"bravo"}`) and `Fold`!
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

    // Forced 1-token syntax steps (`[0.0, -inf]`) contribute exact zero weight to `\overline{KL}_H`.
    let kl_unforced_only =
        shannon_entropy_weighted_kl_from_logits(&[(&[0.0, 0.0], &[1.5, -1.5])]).unwrap();
    let kl_with_forced_syntax = shannon_entropy_weighted_kl_from_logits(&[
        (&[0.0, f64::NEG_INFINITY], &[0.0, f64::NEG_INFINITY]),
        (&[0.0, 0.0], &[1.5, -1.5]),
        (&[f64::NEG_INFINITY, 0.0], &[f64::NEG_INFINITY, 0.0]),
    ])
    .unwrap();
    assert!((kl_unforced_only.weighted_kl_nats - kl_with_forced_syntax.weighted_kl_nats).abs() < 1e-12);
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
                        parse_channel_payload(ExoChannel::Rg, &wire).expect("parse_channel_payload");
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
            r#"{"pat":"rocket:\ud83d\ude80","path":"mod_\u03b1.rs"}"#.into(),
        ],
        must_reject: vec![
            r#"{}"#.into(),
            r#"{"path":"."}"#.into(),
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
        GrammarVerifier::new(tok.clone(), GrammarUnderTest::Lark(read_lark)).unwrap();
    for bad_read in [
        r#"{}"#,
        r#"{"spans":[]}"#,
        r#"{"path":"a.py","spans":[{"path":"b.py"}]}"#,
        r#"{"path":"a.py","lo":0}"#,
    ] {
        assert!(!read_verifier.verify_string_greedy(bad_read).unwrap().is_accepted());
        assert!(parse_channel_payload(ExoChannel::Read, bad_read).is_err());
    }

    assert!(matches!(
        parse_channel_payload(
            ExoChannel::Edit,
            r#"{"path":"src/lib.rs","old":"same","new":"same"}"#
        ),
        Err(ModelVisibleToolError::NoOpEdit { .. })
    ));
    for (ch, bad_wire) in [
        (ExoChannel::Read, r#"{"path":"src/lib.rs","lo":20,"hi":10}"#),
        (ExoChannel::Rg, r#"{"pat":"a","pat":"b"}"#),
        (
            ExoChannel::Rewind,
            r#"{"to_turn":"t01","lesson":"bad zero"}"#,
        ),
        (
            ExoChannel::Commit,
            r#"{"verify_cmd":[],"message":"empty"}"#,
        ),
        (ExoChannel::Rg, r#"{"pat":"\ud800"}"#),
        (ExoChannel::Rg, r#"{"pat":"\u0000"}"#),
        (ExoChannel::Python, "   \n\t "),
    ] {
        assert!(
            parse_channel_payload(ch, bad_wire).is_err(),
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
        (expected_call, args_wire) in arb_tool_call_and_args_wire(),
        outer_ws in prop::sample::select(vec!["", " "]),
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

        let channel = expected_call.channel();
        let outbound_wire = format!("{outer_ws}{args_wire}{outer_ws}");
        let verifier = verifiers.get(&channel).unwrap();
        let verdict = verifier.verify_string_greedy(&outbound_wire).unwrap();
        prop_assert!(
            verdict.is_accepted(),
            "GrammarVerifier rejected valid {} wire: {} -> {:?}",
            channel,
            outbound_wire,
            verdict
        );

        let decoded = parse_channel_payload(channel, &outbound_wire)
            .map_err(|e| TestCaseError::fail(format!("decode failed on {outbound_wire}: {e}")))?;
        prop_assert_eq!(&decoded, &expected_call);
    }

    #[test]
    fn prop_straddled_bpe_token_partitions_accept_across_exo_grammars(
        (channel, full_wire, partition) in arb_tool_call_and_args_wire().prop_flat_map(|(call, args_wire)| {
            let tok = adversarial_straddle_tokenizer();
            arb_token_partition_for_bytes(tok, args_wire.as_bytes().to_vec())
                .prop_map(move |partition| (call.channel(), args_wire.clone(), partition))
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
            any::<bool>(),
            any::<bool>(),
            arb_wire_str(false),
            arb_wire_str(false),
            arb_rel_path(),
            1usize..=120,
            1usize..=120,
            0usize..=5,
            prop::sample::select(vec!["", "k=", "keep_last=", "turns="]),
        ).prop_flat_map(|(with_hud, with_parens, (_, title_w), (_, body_w), path, a, b, keep_k, kw_k)| {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            let path_w = serde_json::to_string(path.as_str()).unwrap();
            let core = format!(
                "ctx.keep_goal().h2({title_w}, {body_w}).pin_file({path_w}, {lo}, {hi}).trim_thinking(t0, \"explore\", {body_w}).keep_last_turns({kw_k}{keep_k}).build()"
            );
            let wrapped = if with_parens { format!("({core})") } else { core };
            let full = if with_hud {
                format!("[kv=2048 turns=t0..=t3 collapsible=4]\n{wrapped}")
            } else {
                wrapped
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

        let decoded = parse_channel_payload(ExoChannel::Fold, &fold_wire)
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
