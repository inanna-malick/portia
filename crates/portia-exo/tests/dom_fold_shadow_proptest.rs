//! Station 2 `dom` stateful model-based property suite (`ADR-08`, `ADR-12`):
//! - Stateful `ContextTree` vs. independent `Vec<ShadowTurn>` oracle proving `mutated_turn_ledger`
//!   invariance (`0` mutation amnesia!) across arbitrary `Fold` eDSL retention chains, single/range
//!   deletions, `before_last` crops, and `slice` lenses,
//! - `FramedWireTokens` `tml_v0` boundary integrity (`validate_framed_wire`, `0` control-token injection
//!   from hostile `<|end_message|>` / `<|unused_200054|>` file/summary strings),
//! - Exact `SnapshotReplayPlan` prefix/suffix conservation (`prefix_tokens ++ suffix_tokens == full_flattened_tape`),
//! - `parse_fold_program` negative rejection (`del ctx.goal`, inverted/zero/negative bounds, `> MAX_FOLD_AST_NODES`).

use portia_core::exo::{
    validate_framed_wire, ExoRoleEnvelope, FramedWireTokens, PlainBpeTokens, SnapshotId,
    INKLING_NATURAL_VOCAB_LIMIT, TOK_IMAGE_PLACEHOLDER,
};
use portia_core::hylo::RoseTree;
use portia_core::proptest_support::arb_hostile_tml_string;
use portia_core::{CartridgeBank, PenOwner, PrefillSegmentKind};
use portia_exo::{
    compute_snapshot_replay_plan, evaluate_fold_program, flatten_token_tape, mutated_turn_ledger,
    parse_fold_program, ContextNode, ContextTree, EditRequest, ExoTool, ExoToolCall,
    ExoToolOutcome, FileSpanExcerpt, LineSpanSpec, ModelVisibleToolError, MutationStamp,
    NonEmptyVec, ReadRequest, SingleFileEdit, TurnId, TurnRecordNode, WorkspaceRelPath,
    MAX_FOLD_AST_NODES,
};
use proptest::prelude::*;

/// Deterministic plain-BPE encoder mapping UTF-8 bytes into `[1 .. 257) < INKLING_NATURAL_VOCAB_LIMIT`.
fn synthetic_encode_plain(text: &str) -> Result<PlainBpeTokens, ModelVisibleToolError> {
    let ids: Vec<u32> = text.bytes().map(|b| u32::from(b) + 1).collect();
    PlainBpeTokens::try_new(ids).map_err(|e| ModelVisibleToolError::InvalidFoldScript {
        detail: e.to_string(),
    })
}

fn synthetic_pin_resolver(spec: &LineSpanSpec) -> Result<FileSpanExcerpt, ModelVisibleToolError> {
    let lo = spec.lo.unwrap_or(1);
    let hi = spec.hi.unwrap_or(lo + 4);
    if lo == 0 || lo > hi {
        return Err(ModelVisibleToolError::InvalidFoldScript {
            detail: format!("invalid pin bounds {lo}..={hi}"),
        });
    }
    let numbered_text = format!("{lo}: def stub_<|end_message|>():\n{hi}:     return 1");
    Ok(FileSpanExcerpt {
        path: spec.path.clone(),
        lo,
        hi,
        total_lines: hi + 10,
        numbered_text,
    })
}

fn escape_fold_str_lit(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    out.push('"');
    for ch in s.chars().filter(|&c| c != '\0') {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

#[derive(Debug, Clone)]
struct ShadowTurn {
    turn_id: TurnId,
    is_live: bool,
    mutation: Option<MutationStamp>,
}

#[derive(Debug, Clone)]
enum DomOp {
    AppendRead {
        path: WorkspaceRelPath,
        body: String,
    },
    AppendMutatingEdit {
        path: WorkspaceRelPath,
        summary: String,
    },
    FoldRetentionChain {
        include_keep_goal: bool,
        sections: Vec<(String, String)>,
        pins: Vec<(WorkspaceRelPath, usize, usize)>,
        keep_last: usize,
    },
    FoldDelSingle {
        pick_seed: usize,
    },
    FoldDelRange {
        a_seed: usize,
        b_seed: usize,
    },
    FoldDelBeforeLast {
        keep_last: usize,
    },
    FoldSliceLive {
        pick_seed: usize,
        path: WorkspaceRelPath,
        lo: usize,
        hi: usize,
    },
}

fn arb_rel_path() -> BoxedStrategy<WorkspaceRelPath> {
    prop::sample::select(vec![
        "src/lib.rs",
        "pkg/mod_a.py",
        ".env_cfg",
        "sub/foo bar.py",
        "crates/mod_\u{03b1}.rs",
    ])
    .prop_map(|s| WorkspaceRelPath::new(s).unwrap())
    .boxed()
}

fn arb_safe_fold_text() -> BoxedStrategy<String> {
    arb_hostile_tml_string()
        .prop_map(|mut s| {
            s.retain(|c| c != '\0');
            if s.is_empty() {
                s.push_str("note");
            }
            s
        })
        .boxed()
}

fn arb_dom_op() -> BoxedStrategy<DomOp> {
    prop_oneof![
        4 => (arb_rel_path(), arb_safe_fold_text())
            .prop_map(|(path, body)| DomOp::AppendRead { path, body }),
        4 => (arb_rel_path(), arb_safe_fold_text())
            .prop_map(|(path, summary)| DomOp::AppendMutatingEdit { path, summary }),
        3 => (
            any::<bool>(),
            proptest::collection::vec((arb_safe_fold_text(), arb_safe_fold_text()), 0..=2),
            proptest::collection::vec((arb_rel_path(), 1usize..=40, 1usize..=40), 0..=2),
            0usize..=4,
        )
            .prop_map(|(include_keep_goal, sections, raw_pins, keep_last)| {
                let pins = raw_pins
                    .into_iter()
                    .map(|(p, a, b)| if a <= b { (p, a, b) } else { (p, b, a) })
                    .collect();
                DomOp::FoldRetentionChain {
                    include_keep_goal,
                    sections,
                    pins,
                    keep_last,
                }
            }),
        2 => (0usize..64).prop_map(|pick_seed| DomOp::FoldDelSingle { pick_seed }),
        2 => (0usize..64, 0usize..64).prop_map(|(a_seed, b_seed)| DomOp::FoldDelRange { a_seed, b_seed }),
        2 => (0usize..=4).prop_map(|keep_last| DomOp::FoldDelBeforeLast { keep_last }),
        2 => (0usize..64, arb_rel_path(), 1usize..=50, 1usize..=50).prop_map(|(pick_seed, path, a, b)| {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            DomOp::FoldSliceLive {
                pick_seed,
                path,
                lo,
                hi,
            }
        }),
    ]
    .boxed()
}

fn initial_context_tree() -> ContextTree {
    let sys_label = synthetic_encode_plain("tool_declare").unwrap();
    let sys_xml = synthetic_encode_plain("[{\"name\":\"read\"}]").unwrap();
    let sys_tokens = FramedWireTokens::frame_system_xml(&sys_label, &sys_xml);

    let goal_plain = synthetic_encode_plain("Fix failing parser test without breaking API.").unwrap();
    let goal_tokens = FramedWireTokens::frame_role_text(ExoRoleEnvelope::User, &goal_plain);

    RoseTree {
        label: ContextNode::RootSession,
        children: vec![
            RoseTree {
                label: ContextNode::Byte0System {
                    wire_text: "<|message_system|>tool_declare<|content_xml|>...<|end_message|>"
                        .to_string(),
                    tokens: sys_tokens,
                    bank: CartridgeBank::Base,
                },
                children: Vec::new(),
            },
            RoseTree {
                label: ContextNode::UserGoal {
                    wire_text: "<|message_user|><|content_text|>Fix failing parser test<|end_message|>"
                        .to_string(),
                    tokens: goal_tokens,
                    bank: CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
                    post_goal_snapshot: Some(SnapshotId::new("snap_goal")),
                },
                children: Vec::new(),
            },
        ],
    }
}

fn make_turn_node(
    turn_id: TurnId,
    call: ExoToolCall,
    obs_body: &str,
    mutation_stamp: Option<MutationStamp>,
) -> TurnRecordNode {
    let tool = call.tool();
    let tool_name_bpe = synthetic_encode_plain(tool.as_str()).unwrap();
    let action_json = format!("{{\"name\":\"{}\",\"args\":{{}}}}", tool.as_str());
    let action_json_bpe = synthetic_encode_plain(&action_json).unwrap();
    let action_tokens =
        FramedWireTokens::frame_named_tool_invoke_json(true, &tool_name_bpe, &action_json_bpe)
            .seal_end_sampling();

    let obs_bpe = synthetic_encode_plain(obs_body).unwrap();
    let obs_tokens = FramedWireTokens::frame_named_tool_obs(&tool_name_bpe, &obs_bpe);

    TurnRecordNode {
        turn_id,
        pre_turn_snapshot: Some(SnapshotId::new(format!("pre_{turn_id}"))),
        post_turn_snapshot: Some(SnapshotId::new(format!("post_{turn_id}"))),
        thinking_stripped: true,
        call,
        action_wire_text: action_json,
        action_tokens,
        action_bank: CartridgeBank::ExoPayload(tool.to_exo_channel()),
        action_pen: PenOwner::PayloadPen,
        outcome: ExoToolOutcome::Ok {
            tool,
            rendered_wire_body: obs_body.to_string(),
            tracked_tree_mutated: mutation_stamp.is_some(),
            tracked_diff_nonempty_vs_base: mutation_stamp.is_some(),
            verification_passed: false,
            touched_paths: mutation_stamp
                .as_ref()
                .map(|m| m.touched_paths.clone().into_vec())
                .unwrap_or_default(),
        },
        obs_wire_text: obs_body.to_string(),
        obs_tokens,
        obs_bank: CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
        mutation_stamp,
    }
}

fn assert_tree_wire_integrity(tree: &ContextTree) {
    let tape = flatten_token_tape(tree);
    let flat_tokens: Vec<u32> = tape
        .spans
        .iter()
        .flat_map(|s| s.token_ids.iter().copied())
        .collect();
    assert_eq!(flat_tokens.len(), tape.total_tokens);
    assert!(!flat_tokens.contains(&TOK_IMAGE_PLACEHOLDER));
    assert!(
        validate_framed_wire(&flat_tokens).is_ok(),
        "flattened ContextTree wire violated tml_v0 framing"
    );

    for child in &tree.children {
        match &child.label {
            ContextNode::Byte0System { tokens, .. }
            | ContextNode::UserGoal { tokens, .. }
            | ContextNode::FoldedSection { tokens, .. }
            | ContextNode::PinnedFileExcerpt { tokens, .. } => {
                assert!(validate_framed_wire(tokens.as_slice()).is_ok());
            }
            ContextNode::TurnRecord(rec) => {
                assert!(validate_framed_wire(rec.action_tokens.as_slice()).is_ok());
                assert!(validate_framed_wire(rec.obs_tokens.as_slice()).is_ok());
            }
            ContextNode::MutationReceipt(stub) => {
                assert!(validate_framed_wire(stub.pre_encoded_tokens.as_slice()).is_ok());
            }
            ContextNode::RootSession | ContextNode::Tombstone(_) => {}
        }
    }
    let _ = INKLING_NATURAL_VOCAB_LIMIT;
}

#[test]
fn fold_parser_rejects_goal_deletion_bad_bounds_and_node_overflow() {
    for bad_script in [
        "",
        "   ; \n ; ",
        "del ctx.goal",
        "del ctx[\"goal\"]",
        "del ctx.system",
        "ctx.goal[\"a.py\"].slice(1, 10)",
        "ctx.build()",
        "ctx.keep_goal()",
        "ctx.unknown_op().build()",
        "ctx.pin_file(\"a.py\", 0, 10).build()",
        "ctx.pin_file(\"a.py\", 20, 10).build()",
        "ctx.pin_file(\"a.py\", -1, 10).build()",
        "ctx.pin_file(\"../escape.py\", 1, 10).build()",
        "ctx.keep_last_turns(-2).build()",
        "ctx.t1[\"a.py\"].slice(12, 4)",
        "del ctx.t5..=t2",
        "ctx.h2(\"unclosed, \"body\").build()",
    ] {
        assert!(
            matches!(
                parse_fold_program(bad_script),
                Err(ModelVisibleToolError::InvalidFoldScript { .. })
            ),
            "expected InvalidFoldScript for {bad_script:?}"
        );
    }

    // Exceed MAX_FOLD_AST_NODES = 256 (`1` chain stmt + `256` steps = `257` > `256`).
    let mut huge = String::from("ctx");
    for _ in 0..=MAX_FOLD_AST_NODES {
        huge.push_str(".keep_goal()");
    }
    huge.push_str(".build()");
    assert!(matches!(
        parse_fold_program(&huge),
        Err(ModelVisibleToolError::InvalidFoldScript { .. })
    ));

    // Statement lenses + fluent builder script parses cleanly.
    let valid = concat!(
        "del ctx.t4; ctx.t2[\"src/a.py\"].slice(1, 60);\n",
        "ctx.keep_goal().h2(\"Findings\", \"Parser bug in line 42\").pin_file(\"src/a.py\", 1, 60).keep_last_turns(2).build()"
    );
    let prog = parse_fold_program(valid).expect("valid fold script");
    assert_eq!(prog.statements.len(), 3);
    assert!(prog.ast_node_count <= MAX_FOLD_AST_NODES);
    let _ = ExoTool::Fold;
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 64,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn prop_context_tree_fold_preserves_mutation_ledger_framing_and_snapshot_conservation(
        ops in proptest::collection::vec(arb_dom_op(), 1..=18)
    ) {
        let mut tree = initial_context_tree();
        let mut shadow: Vec<ShadowTurn> = Vec::new();
        let mut next_turn_idx: u32 = 0;

        assert_tree_wire_integrity(&tree);

        for op in ops {
            match op {
                DomOp::AppendRead { path, body } => {
                    let tid = TurnId(next_turn_idx);
                    next_turn_idx += 1;
                    let call = ExoToolCall::Read(ReadRequest {
                        spans: NonEmptyVec::singleton(LineSpanSpec {
                            path,
                            lo: Some(1),
                            hi: Some(20),
                        }),
                    });
                    let node = make_turn_node(tid, call, &body, None);
                    tree.children.push(RoseTree {
                        label: ContextNode::TurnRecord(Box::new(node)),
                        children: Vec::new(),
                    });
                    shadow.push(ShadowTurn {
                        turn_id: tid,
                        is_live: true,
                        mutation: None,
                    });
                }
                DomOp::AppendMutatingEdit { path, summary } => {
                    let tid = TurnId(next_turn_idx);
                    next_turn_idx += 1;
                    let stamp = MutationStamp {
                        turn_id: tid,
                        jj_op_id: format!("op_{}", tid.0),
                        touched_paths: NonEmptyVec::singleton(path.clone()),
                        summary,
                    };
                    let call = ExoToolCall::Edit(EditRequest {
                        edits: NonEmptyVec::singleton(SingleFileEdit {
                            path,
                            old: "old".to_string(),
                            new: "new".to_string(),
                            replace_all: false,
                        }),
                    });
                    let node = make_turn_node(tid, call, "applied 1 edit", Some(stamp.clone()));
                    tree.children.push(RoseTree {
                        label: ContextNode::TurnRecord(Box::new(node)),
                        children: Vec::new(),
                    });
                    shadow.push(ShadowTurn {
                        turn_id: tid,
                        is_live: true,
                        mutation: Some(stamp),
                    });
                }
                fold_op => {
                    let script_opt: Option<String> = match fold_op {
                        DomOp::FoldRetentionChain {
                            include_keep_goal,
                            sections,
                            pins,
                            keep_last,
                        } => {
                            let mut chain = String::from("ctx");
                            let mut steps = 0usize;
                            if include_keep_goal {
                                chain.push_str(".keep_goal()");
                                steps += 1;
                            }
                            for (title, body) in &sections {
                                chain.push_str(&format!(
                                    ".h2({}, {})",
                                    escape_fold_str_lit(title),
                                    escape_fold_str_lit(body)
                                ));
                                steps += 1;
                            }
                            for (p, lo, hi) in &pins {
                                chain.push_str(&format!(
                                    ".pin_file({}, {lo}, {hi})",
                                    escape_fold_str_lit(p.as_str())
                                ));
                                steps += 1;
                            }
                            chain.push_str(&format!(".keep_last_turns({keep_last})"));
                            let _ = steps;
                            chain.push_str(".build()");

                            let live_indices: Vec<usize> = shadow
                                .iter()
                                .enumerate()
                                .filter(|(_, t)| t.is_live)
                                .map(|(i, _)| i)
                                .collect();
                            let prune_n = live_indices.len().saturating_sub(keep_last);
                            for &idx in &live_indices[..prune_n] {
                                shadow[idx].is_live = false;
                            }
                            Some(chain)
                        }
                        DomOp::FoldDelSingle { pick_seed } => {
                            if shadow.is_empty() {
                                None
                            } else {
                                let idx = pick_seed % shadow.len();
                                let tid = shadow[idx].turn_id;
                                shadow[idx].is_live = false;
                                Some(format!("del ctx.{tid}"))
                            }
                        }
                        DomOp::FoldDelRange { a_seed, b_seed } => {
                            if shadow.is_empty() {
                                None
                            } else {
                                let i1 = a_seed % shadow.len();
                                let i2 = b_seed % shadow.len();
                                let (lo_i, hi_i) = if i1 <= i2 { (i1, i2) } else { (i2, i1) };
                                let from = shadow[lo_i].turn_id;
                                let to = shadow[hi_i].turn_id;
                                for item in &mut shadow[lo_i..=hi_i] {
                                    item.is_live = false;
                                }
                                Some(format!("del ctx.{from}..={to}"))
                            }
                        }
                        DomOp::FoldDelBeforeLast { keep_last } => {
                            let live_indices: Vec<usize> = shadow
                                .iter()
                                .enumerate()
                                .filter(|(_, t)| t.is_live)
                                .map(|(i, _)| i)
                                .collect();
                            let prune_n = live_indices.len().saturating_sub(keep_last);
                            for &idx in &live_indices[..prune_n] {
                                shadow[idx].is_live = false;
                            }
                            Some(format!("del ctx.before_last({keep_last})"))
                        }
                        DomOp::FoldSliceLive {
                            pick_seed,
                            path,
                            lo,
                            hi,
                        } => {
                            let live: Vec<TurnId> = shadow
                                .iter()
                                .filter(|t| t.is_live)
                                .map(|t| t.turn_id)
                                .collect();
                            if live.is_empty() {
                                None
                            } else {
                                let tid = live[pick_seed % live.len()];
                                Some(format!(
                                    "ctx.{tid}[{}].slice({lo}, {hi})",
                                    escape_fold_str_lit(path.as_str())
                                ))
                            }
                        }
                        DomOp::AppendRead { .. } | DomOp::AppendMutatingEdit { .. } => None,
                    };

                    if let Some(script) = script_opt {
                        let before_tree = tree.clone();
                        let before_tape = flatten_token_tape(&before_tree);
                        let before_tokens: Vec<u32> = before_tape
                            .spans
                            .iter()
                            .flat_map(|s| s.token_ids.iter().copied())
                            .collect();

                        let prog = parse_fold_program(&script).map_err(|e| {
                            TestCaseError::fail(format!("parse_fold_program failed on {script:?}: {e}"))
                        })?;
                        let after_tree = evaluate_fold_program(
                            &before_tree,
                            &prog,
                            synthetic_pin_resolver,
                            synthetic_encode_plain,
                        )
                        .map_err(|e| {
                            TestCaseError::fail(format!("evaluate_fold_program failed on {script:?}: {e}"))
                        })?;

                        let plan = compute_snapshot_replay_plan(&before_tree, &after_tree)
                            .map_err(|e| {
                                TestCaseError::fail(format!("snapshot replay plan failed: {e}"))
                            })?;
                        let after_tape = flatten_token_tape(&after_tree);
                        let after_tokens: Vec<u32> = after_tape
                            .spans
                            .iter()
                            .flat_map(|s| s.token_ids.iter().copied())
                            .collect();

                        // Exact `SnapshotReplayPlan` prefix/suffix token conservation (`ADR-08`):
                        prop_assert!(plan.prefix_unchanged_tokens <= before_tokens.len());
                        let mut reconstructed =
                            before_tokens[..plan.prefix_unchanged_tokens].to_vec();
                        for span in &plan.suffix_spans {
                            reconstructed.extend_from_slice(&span.token_ids);
                        }
                        prop_assert_eq!(
                            reconstructed,
                            after_tokens,
                            "SnapshotReplayPlan prefix ++ suffix mismatch after script {:?}",
                            script
                        );

                        tree = after_tree;
                    }
                }
            }

            // Anti-Self-Amnesia Law (`0` mutation amnesia):
            let expected_mutations: Vec<MutationStamp> =
                shadow.iter().filter_map(|t| t.mutation.clone()).collect();
            let actual_mutations = mutated_turn_ledger(&tree);
            prop_assert_eq!(actual_mutations, expected_mutations);

            // Indestructible `UserGoal` & `Byte0System` + `FramedWireTokens` integrity:
            let has_sys = tree
                .children
                .iter()
                .any(|c| matches!(c.label, ContextNode::Byte0System { .. }));
            let has_goal = tree
                .children
                .iter()
                .any(|c| matches!(c.label, ContextNode::UserGoal { .. }));
            prop_assert!(has_sys, "Byte0System missing after fold");
            prop_assert!(has_goal, "UserGoal missing after fold");
            assert_tree_wire_integrity(&tree);
        }
    }
}
