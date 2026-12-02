//! `portia-exo::dom` stateful model-based property suite (`Context ⊥ VCS`):
//! - Stateful `ContextTree` vs. independent `Vec<ShadowTurn>` oracle proving live-turn retention
//!   with zero VCS-coupled receipt or tombstone stubs,
//! - `MarkdownDoc` / `BracketKey` / `ThinkingLensOp` round-trip and section-surgery verification,
//! - `FramedWireTokens` `15`-token ISA boundary integrity (`validate_framed_wire`, `0` control-token
//!   injection from hostile `<|end_message|>` / `<|unused_200054|>` file/summary strings),
//! - Exact `SnapshotReplayPlan` AND `Collar4SplicePlan` (`INKLING_COLLAR_TOKENS = 4`) token conservation.

use portia_core::exo::{
    validate_framed_wire, ExoChannel, ExoRoleEnvelope, ExoSpliceRegime, FramedWireTokens,
    InklingPlainBpeTokens, SnapshotId, INKLING_COLLAR_TOKENS, TOK_IMAGE_PLACEHOLDER,
};
use portia_core::hylo::RoseTree;
use portia_core::proptest_support::arb_hostile_tml_string;
use portia_core::{CartridgeBank, PenOwner, PrefillSegmentKind};
use portia_exo::dom::{
    parse_py_bracket_selector, resolve_py_index, resolve_py_slice, MarkdownSectionFrame,
    PyBracketSelector,
};
use portia_exo::{
    compute_collar4_splice_plan, compute_snapshot_replay_plan, evaluate_fold_program,
    flatten_token_tape, parse_fold_program, BracketKey, ContextNode, ContextTree, EditRequest,
    ExoToolCall, ExoToolOutcome, FileSpanExcerpt, LineSpanSpec, MarkdownDoc, ModelVisibleToolError,
    NonEmptyVec, ReadRequest, SingleFileEdit, ThinkingLensOp, TurnId, TurnRecordNode,
    WorkspaceRelPath, MAX_FOLD_AST_NODES,
};
use proptest::prelude::*;
use recursion::CollapsibleExt;

fn synthetic_encode_plain(text: &str) -> Result<InklingPlainBpeTokens, ModelVisibleToolError> {
    let ids: Vec<u32> = text.bytes().map(|b| u32::from(b) + 1).collect();
    InklingPlainBpeTokens::try_new(ids).map_err(|e| ModelVisibleToolError::InvalidFoldScript {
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
        raw_text: String::new(),
        no_final_newline: false,
        first_lossy_line: None,
        scope_breadcrumb: None,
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
}

#[derive(Debug, Clone)]
enum DomOp {
    AppendRead {
        path: WorkspaceRelPath,
        body: String,
    },
    AppendEdit {
        path: WorkspaceRelPath,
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
        4 => arb_rel_path().prop_map(|path| DomOp::AppendEdit { path }),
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

fn make_turn_node(turn_id: TurnId, call: ExoToolCall, obs_body: &str, mutated: bool) -> TurnRecordNode {
    let channel = call.channel();
    let tool_name_bpe = synthetic_encode_plain(channel.as_str()).unwrap();
    let cot_md = format!(
        "Orienting on {turn_id}.\n\n## [explore] Codebase Scan\nFirst note on {turn_id}.\n\nSecond note.\n\n## [plan] Action Plan\nExecute {}.",
        channel.as_str()
    );
    let cot_bpe = synthetic_encode_plain(&cot_md).unwrap();
    let action_json = "{}".to_string();
    let action_json_bpe = synthetic_encode_plain(&action_json).unwrap();
    let action_wire_text = format!(
        "<|message_model|><|content_thinking|>{cot_md}<|end_message|><|message_model|>{}{action_json}<|end_message|><|content_model_end_sampling|>",
        channel.token_str()
    );
    let action_tokens = FramedWireTokens::frame_model_thinking(&InklingPlainBpeTokens::empty(), &cot_bpe)
        .concat_framed(&FramedWireTokens::frame_exo_channel_invoke(
            true,
            channel,
            &action_json_bpe,
        ))
        .seal_end_sampling();

    let obs_bpe = synthetic_encode_plain(obs_body).unwrap();
    let obs_tokens = FramedWireTokens::frame_named_tool_obs(&tool_name_bpe, &obs_bpe);

    TurnRecordNode {
        turn_id,
        pre_turn_snapshot: Some(SnapshotId::new(format!("pre_{turn_id}"))),
        post_turn_snapshot: Some(SnapshotId::new(format!("post_{turn_id}"))),
        thinking_budget_forced: false,
        retained_thinking_md: Some(cot_md),
        raw_payload: action_json,
        call: Some(call),
        action_wire_text,
        action_tokens,
        action_bank: CartridgeBank::ExoPayload(channel),
        action_pen: PenOwner::PayloadPen,
        action_spans: Vec::new(),
        deflated_intervention: None,
        outcome: ExoToolOutcome::Ok {
            channel,
            rendered_wire_body: obs_body.to_string(),
            exit_code: None,
            tracked_tree_mutated: mutated,
            tracked_diff_nonempty_vs_base: mutated,
            verification_passed: false,
            touched_paths: Vec::new(),
        },
        obs_wire_text: obs_body.to_string(),
        obs_tokens,
        obs_bank: CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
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
            ContextNode::RootSession => {}
        }
    }
}

#[test]
fn markdown_doc_and_fold_parser_invariants_hold() {
    let raw_md = concat!(
        "Initial orient notes.\n\n",
        "## [explore] Codebase Scan\nFound bug in `src/lib.rs`.\n```rust\n## not_a_heading\n```\n\n",
        "## [plan] Fix Strategy\nUpdate line 42.\n\n",
        "Next: edit"
    );
    let doc = MarkdownDoc::parse(raw_md);
    assert_eq!(doc.preamble_markdown, "Initial orient notes.");
    assert_eq!(doc.sections.len(), 2);
    assert_eq!(
        doc.sections[0].bracket_key.as_ref().map(BracketKey::as_str),
        Some("explore")
    );
    assert_eq!(doc.next_action_footer, Some(ExoChannel::Edit));

    let compacted = doc.apply_lenses(&[
        ThinkingLensOp::DropPreamble,
        ThinkingLensOp::SummarizeSection {
            key: BracketKey::new("explore"),
            summary_markdown: "Bug isolated to `src/lib.rs:42`.".to_string(),
        },
        ThinkingLensOp::DropSection {
            key: BracketKey::new("plan"),
        },
    ]);
    assert!(compacted.preamble_markdown.is_empty());
    assert_eq!(compacted.sections.len(), 1);
    assert!(compacted.render().contains("Next: edit"));

    // Untouched lossless round-trip + nested `# / ## / ###` `MarkdownSectionFrame` + Python indexing + `BOOT_TRIM`:
    let nested_raw = "# Goal Root\nRoot para 1.\n\nRoot para 2.\n\n## [explore] Dead Ends\nTried X.\n\nTried Y.\n\n### Detail Leaf\nDeep leaf.\n\n## [plan] Final Plan\nKeep this.";
    let nested_doc = MarkdownDoc::parse(nested_raw);
    assert_eq!(nested_doc.render(), nested_raw);
    assert_eq!(nested_doc.sections.len(), 1);
    let node_count: usize = (&nested_doc.sections[0])
        .collapse_frames(|frame: MarkdownSectionFrame<usize>| 1 + frame.subsections.iter().sum::<usize>());
    assert_eq!(node_count, 4);

    assert_eq!(
        parse_py_bracket_selector("[-2:]"),
        Some(PyBracketSelector::Slice {
            lo: Some(-2),
            hi: None
        })
    );
    assert_eq!(resolve_py_index(4, -1), Some(3));
    assert_eq!(resolve_py_slice(4, Some(-2), None), (2, 4));
    assert_eq!(
        doc.get_section(-1).map(|s| s.slug.as_str()),
        Some("plan")
    );
    assert_eq!(doc.slice_sections(Some(-1), None).sections.len(), 1);
    assert_eq!(
        nested_doc.get_paragraph(Some("goal_root"), -1),
        Some("Root para 2.")
    );
    let slice_outcome = nested_doc.slice_paragraphs(Some("goal_root"), Some(0), Some(1));
    assert!(slice_outcome.was_applied());
    let sliced_paras = slice_outcome.into_inner();
    assert_eq!(sliced_paras.sections[0].paragraphs, vec!["Root para 1."]);

    let empty_preamble_doc = MarkdownDoc::parse("## [plan] Only Heading\nBody text.");
    let empty_preamble_slice = empty_preamble_doc.slice_paragraphs(None, Some(0), Some(1));
    assert!(
        !empty_preamble_slice.was_applied(),
        "empty 0..0 preamble must return DomEditOutcome::NoTargetMatched"
    );

    let boot_trimmed = nested_doc.trim_for_child_boot(&["plan", "explore"], &[("explore", "Pruned X/Y.")]);
    let boot_rendered = boot_trimmed.render();
    assert!(boot_rendered.contains("Pruned X/Y."));
    assert!(boot_rendered.contains("Keep this."));
    assert!(!boot_rendered.contains("Deep leaf."));

    // Verify `trim_thinking`, `drop_sections_except`, `del ctx.t0.thinking[...]`, AND exact
    // `Collar4SplicePlan` `TipOfPhaseExact` vs `InteriorCollaredSplice` regimes!
    let mut demo_tree = initial_context_tree();
    for idx in 0..3u32 {
        let tid = TurnId(idx);
        let call = ExoToolCall::Read(ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new("src/lib.rs").unwrap(),
                lo: Some(1),
                hi: Some(10),
            }),
        });
        demo_tree.children.push(RoseTree {
            label: ContextNode::TurnRecord(Box::new(make_turn_node(tid, call, "lines", false))),
            children: Vec::new(),
        });
    }
    let tip_prog = parse_fold_program(
        "ctx.keep_goal().h2(\"Summary\", \"condensed\").pin_file(\"src/lib.rs\", 1, 5).keep_last_turns(0).build()",
    )
    .unwrap();
    let tip_tree = evaluate_fold_program(
        &demo_tree,
        &tip_prog,
        synthetic_pin_resolver,
        synthetic_encode_plain,
    )
    .unwrap();
    let tip_splice = compute_collar4_splice_plan(&demo_tree, &tip_tree);
    assert_eq!(tip_splice.wire_spec.regime, ExoSpliceRegime::TipOfPhaseExact);
    assert_eq!(tip_splice.wire_spec.collar_tokens, 0);
    assert_eq!(
        tip_splice.wire_spec.new_suffix_start_token,
        tip_splice.new_total_tokens
    );

    let collar_prog = parse_fold_program(
        "ctx.keep_goal().h2(\"Summary\", \"condensed\").trim_thinking(t2, \"explore\", \"trimmed\").keep_last_turns(2).build(); del ctx.t1.thinking[\"plan\"]",
    )
    .unwrap();
    let collar_tree = evaluate_fold_program(
        &demo_tree,
        &collar_prog,
        synthetic_pin_resolver,
        synthetic_encode_plain,
    )
    .unwrap();
    assert_tree_wire_integrity(&collar_tree);

    let pure_keep1_prog = parse_fold_program(
        "ctx.keep_goal().h2(\"Summary\", \"condensed\").keep_last_turns(1).build()",
    )
    .unwrap();
    let pure_keep1_tree = evaluate_fold_program(
        &demo_tree,
        &pure_keep1_prog,
        synthetic_pin_resolver,
        synthetic_encode_plain,
    )
    .unwrap();
    let keep1_splice = compute_collar4_splice_plan(&demo_tree, &pure_keep1_tree);
    assert_eq!(
        keep1_splice.wire_spec.regime,
        ExoSpliceRegime::InteriorCollaredSplice
    );
    assert_eq!(keep1_splice.wire_spec.collar_tokens, INKLING_COLLAR_TOKENS);
    assert!(keep1_splice.wire_spec.new_suffix_start_token < keep1_splice.new_total_tokens);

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
        assert!(matches!(
            parse_fold_program(bad_script),
            Err(ModelVisibleToolError::InvalidFoldScript { .. })
        ));
    }

    let mut huge = String::from("ctx");
    for _ in 0..=MAX_FOLD_AST_NODES {
        huge.push_str(".keep_goal()");
    }
    huge.push_str(".build()");
    assert!(matches!(
        parse_fold_program(&huge),
        Err(ModelVisibleToolError::InvalidFoldScript { .. })
    ));
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 64,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn prop_context_tree_fold_enforces_context_perp_vcs_and_collar4_splice_conservation(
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
                    let node = make_turn_node(tid, call, &body, false);
                    tree.children.push(RoseTree {
                        label: ContextNode::TurnRecord(Box::new(node)),
                        children: Vec::new(),
                    });
                    shadow.push(ShadowTurn {
                        turn_id: tid,
                        is_live: true,
                    });
                }
                DomOp::AppendEdit { path } => {
                    let tid = TurnId(next_turn_idx);
                    next_turn_idx += 1;
                    let call = ExoToolCall::Edit(EditRequest {
                        edits: NonEmptyVec::singleton(SingleFileEdit {
                            path,
                            old: "old".to_string(),
                            new: "new".to_string(),
                            replace_all: false,
                        }),
                    });
                    let node = make_turn_node(tid, call, "applied 1 edit", true);
                    tree.children.push(RoseTree {
                        label: ContextNode::TurnRecord(Box::new(node)),
                        children: Vec::new(),
                    });
                    shadow.push(ShadowTurn {
                        turn_id: tid,
                        is_live: true,
                    });
                }
                fold_op => {
                    let retention_keep_last: Option<usize> = match &fold_op {
                        DomOp::FoldRetentionChain { keep_last, .. } => Some(*keep_last),
                        DomOp::AppendRead { .. }
                        | DomOp::AppendEdit { .. }
                        | DomOp::FoldDelSingle { .. }
                        | DomOp::FoldDelRange { .. }
                        | DomOp::FoldDelBeforeLast { .. }
                        | DomOp::FoldSliceLive { .. } => None,
                    };
                    let script_opt: Option<String> = match fold_op {
                        DomOp::FoldRetentionChain {
                            include_keep_goal,
                            sections,
                            pins,
                            keep_last,
                        } => {
                            let mut chain = String::from("ctx");
                            if include_keep_goal {
                                chain.push_str(".keep_goal()");
                            }
                            for (title, body) in &sections {
                                chain.push_str(&format!(
                                    ".h2({}, {})",
                                    escape_fold_str_lit(title),
                                    escape_fold_str_lit(body)
                                ));
                            }
                            for (p, lo, hi) in &pins {
                                chain.push_str(&format!(
                                    ".pin_file({}, {lo}, {hi})",
                                    escape_fold_str_lit(p.as_str())
                                ));
                            }
                            chain.push_str(&format!(".keep_last_turns({keep_last}).build()"));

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
                            let live: Vec<usize> = shadow
                                .iter()
                                .enumerate()
                                .filter(|(_, t)| t.is_live)
                                .map(|(i, _)| i)
                                .collect();
                            if live.is_empty() {
                                None
                            } else {
                                let idx = live[pick_seed % live.len()];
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
                        DomOp::AppendRead { .. } | DomOp::AppendEdit { .. } => None,
                    };

                    if let Some(script) = script_opt {
                        let before_tree = tree.clone();
                        let before_tape = flatten_token_tape(&before_tree);
                        let before_tokens: Vec<u32> = before_tape
                            .spans
                            .iter()
                            .flat_map(|s| s.token_ids.iter().copied())
                            .collect();

                        let prog = parse_fold_program(&script).unwrap();
                        let after_tree = evaluate_fold_program(
                            &before_tree,
                            &prog,
                            synthetic_pin_resolver,
                            synthetic_encode_plain,
                        )
                        .unwrap();

                        let snap_plan = compute_snapshot_replay_plan(&before_tree, &after_tree).unwrap();
                        let splice_plan = compute_collar4_splice_plan(&before_tree, &after_tree);
                        let after_tape = flatten_token_tape(&after_tree);
                        let after_tokens: Vec<u32> = after_tape
                            .spans
                            .iter()
                            .flat_map(|s| s.token_ids.iter().copied())
                            .collect();

                        let mut snap_reconstructed =
                            before_tokens[..snap_plan.prefix_unchanged_tokens].to_vec();
                        for span in &snap_plan.suffix_spans {
                            snap_reconstructed.extend_from_slice(&span.token_ids);
                        }
                        prop_assert_eq!(&snap_reconstructed, &after_tokens);

                        let keep_before = splice_plan
                            .wire_spec
                            .prefix_unchanged_tokens
                            .saturating_sub(splice_plan.wire_spec.collar_tokens);
                        let mut splice_reconstructed = before_tokens[..keep_before].to_vec();
                        for span in &splice_plan.replacement_spans {
                            splice_reconstructed.extend_from_slice(&span.token_ids);
                        }
                        prop_assert_eq!(&splice_reconstructed, &after_tokens);
                        prop_assert_eq!(
                            splice_plan.tokens_saved,
                            before_tokens.len().saturating_sub(after_tokens.len())
                        );
                        if let Some(keep_k) = retention_keep_last {
                            let retained_live = shadow.iter().filter(|t| t.is_live).count();
                            let is_noop_fold = before_tokens == after_tokens;
                            if keep_k == 0 || retained_live == 0 || is_noop_fold {
                                prop_assert_eq!(
                                    splice_plan.wire_spec.regime,
                                    ExoSpliceRegime::TipOfPhaseExact
                                );
                                prop_assert_eq!(splice_plan.wire_spec.collar_tokens, 0);
                                prop_assert_eq!(
                                    splice_plan.wire_spec.new_suffix_start_token,
                                    splice_plan.new_total_tokens
                                );
                            } else {
                                prop_assert_eq!(
                                    splice_plan.wire_spec.regime,
                                    ExoSpliceRegime::InteriorCollaredSplice
                                );
                                prop_assert_eq!(
                                    splice_plan.wire_spec.collar_tokens,
                                    INKLING_COLLAR_TOKENS
                                        .min(splice_plan.wire_spec.prefix_unchanged_tokens)
                                );
                                prop_assert!(
                                    splice_plan.wire_spec.new_suffix_start_token
                                        < splice_plan.new_total_tokens
                                );
                            }
                        }
                        if splice_plan.wire_spec.regime == ExoSpliceRegime::InteriorCollaredSplice {
                            prop_assert!(splice_plan.wire_spec.collar_tokens <= INKLING_COLLAR_TOKENS);
                        } else {
                            prop_assert_eq!(splice_plan.wire_spec.collar_tokens, 0);
                        }

                        tree = after_tree;
                    }
                }
            }

            let expected_live: Vec<TurnId> = shadow
                .iter()
                .filter(|t| t.is_live)
                .map(|t| t.turn_id)
                .collect();
            let actual_live: Vec<TurnId> = tree
                .children
                .iter()
                .filter_map(|c| match &c.label {
                    ContextNode::TurnRecord(rec) => Some(rec.turn_id),
                    ContextNode::RootSession
                    | ContextNode::Byte0System { .. }
                    | ContextNode::UserGoal { .. }
                    | ContextNode::FoldedSection { .. }
                    | ContextNode::PinnedFileExcerpt { .. } => None,
                })
                .collect();
            prop_assert_eq!(actual_live, expected_live);

            assert_tree_wire_integrity(&tree);
        }
    }

    #[test]
    fn prop_markdown_doc_lossless_roundtrip_on_untouched_thinking_markdown(
        raw in proptest::collection::vec(
            prop_oneof![
                Just("# Root Analysis".to_string()),
                Just("## [explore] Dead Ends".to_string()),
                Just("### Nested Detail".to_string()),
                Just("```rust\n## inside_fence\nNext: bash\n```".to_string()),
                Just("Next: edit".to_string()),
                arb_safe_fold_text(),
            ],
            0..=6
        ).prop_map(|blocks| blocks.join("\n\n"))
    ) {
        let parsed = MarkdownDoc::parse(&raw);
        prop_assert_eq!(parsed.render(), raw);
    }
}

#[tokio::test]
async fn turn_record_structured_thinking_exit_code_and_utf8_binary_edit_roundtrip() {
    use portia_exo::sandbox::{exec_edit, InProcessGuestPort, JjSandbox};
    use portia_exo::WorkspaceLease;

    // 1. `ExoToolOutcome::command_succeeded()` relies strictly on typed `exit_code` / `verification_passed`,
    //    never string-prefix matching on `rendered_wire_body`:
    let spoofed_fail = ExoToolOutcome::Ok {
        channel: ExoChannel::Bash,
        rendered_wire_body: "exit_code=Some(0) duration_ms=1\nspoofed".to_string(),
        exit_code: Some(1),
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: false,
        verification_passed: false,
        touched_paths: Vec::new(),
    };
    assert!(!spoofed_fail.command_succeeded());

    let mutating_exit_zero = ExoToolOutcome::Ok {
        channel: ExoChannel::Python,
        rendered_wire_body: "custom body without prefix".to_string(),
        exit_code: Some(0),
        tracked_tree_mutated: true,
        tracked_diff_nonempty_vs_base: true,
        verification_passed: false,
        touched_paths: Vec::new(),
    };
    assert!(mutating_exit_zero.command_succeeded());

    // 2. `TurnRecordNode` lens editing reads `retained_thinking_md` + `raw_payload` directly
    //    even if `action_wire_text` is empty (zero `<|content_thinking|>` tag scraping!):
    let mut node = make_turn_node(
        TurnId(0),
        ExoToolCall::Read(ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new("src/lib.rs").unwrap(),
                lo: Some(1),
                hi: Some(5),
            }),
        }),
        "1: fn f() {}",
        false,
    );
    node.action_wire_text.clear();
    node.retained_thinking_md = Some("## [explore] Scan\nInitial scan.\n\n## [plan] Plan\nRead file.".to_string());
    node.raw_payload = "{\"path\":\"src/lib.rs\"}".to_string();
    assert!(!node.is_thinking_stripped());

    let mut tree = initial_context_tree();
    tree.children.push(RoseTree {
        label: ContextNode::TurnRecord(Box::new(node)),
        children: Vec::new(),
    });

    let trim_prog = parse_fold_program("del ctx.t0.thinking[\"explore\"]").expect("parse del section");
    let trimmed_tree = evaluate_fold_program(
        &tree,
        &trim_prog,
        |_| unreachable!(),
        synthetic_encode_plain,
    )
    .expect("evaluate lens without action_wire_text scraping");
    let ContextNode::TurnRecord(ref updated_rec) = trimmed_tree.children[2].label else {
        panic!("expected TurnRecord");
    };
    assert!(!updated_rec.is_thinking_stripped());
    assert!(updated_rec
        .retained_thinking_md
        .as_deref()
        .is_some_and(|md| !md.contains("Initial scan") && md.contains("Read file.")));

    let strip_all_prog = parse_fold_program("del ctx.t0.thinking[\"plan\"]").expect("parse del plan");
    let stripped_tree = evaluate_fold_program(
        &trimmed_tree,
        &strip_all_prog,
        |_| unreachable!(),
        synthetic_encode_plain,
    )
    .expect("strip remaining section");
    let ContextNode::TurnRecord(ref stripped_rec) = stripped_tree.children[2].label else {
        panic!("expected TurnRecord");
    };
    assert!(stripped_rec.is_thinking_stripped());
    assert!(stripped_rec.retained_thinking_md.is_none());

    // 3. Verify `edit.rs` UTF-8 `match_indices` non-overlapping replacement AND non-UTF-8 binary buffer fallback!
    let tmp = tempfile::tempdir().expect("tempdir");
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws).expect("mkdir");
    std::process::Command::new("git")
        .args(["init", "-q"])
        .current_dir(&ws)
        .status()
        .expect("git init");
    std::process::Command::new("git")
        .args(["config", "user.email", "exo@local"])
        .current_dir(&ws)
        .status()
        .expect("git email");
    std::process::Command::new("git")
        .args(["config", "user.name", "exo"])
        .current_dir(&ws)
        .status()
        .expect("git name");
    std::fs::write(ws.join("overlap.txt"), b"aaaa\n").expect("write overlap.txt");
    // Non-UTF-8 prefix (`0xff 0xfe`) + ASCII marker so `std::str::from_utf8(haystack)` exercises binary `.windows()` fallback!
    std::fs::write(ws.join("binary.dat"), b"\xff\xfeaaaa\n").expect("write binary.dat");
    std::process::Command::new("git")
        .args(["add", "."])
        .current_dir(&ws)
        .status()
        .expect("git add");
    std::process::Command::new("git")
        .args(["commit", "-q", "-m", "init"])
        .current_dir(&ws)
        .status()
        .expect("git commit");

    let mut sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &ws).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("attach jj");

    exec_edit(
        &mut sb,
        &EditRequest {
            edits: NonEmptyVec::from_head_tail(
                SingleFileEdit {
                    path: WorkspaceRelPath::new("overlap.txt").unwrap(),
                    old: "aa".to_string(),
                    new: "b".to_string(),
                    replace_all: true,
                },
                [SingleFileEdit {
                    path: WorkspaceRelPath::new("binary.dat").unwrap(),
                    old: "aa".to_string(),
                    new: "b".to_string(),
                    replace_all: true,
                }],
            ),
        },
    )
    .await
    .expect("io")
    .expect("non-overlapping replace_all on UTF-8 and binary buffers");

    assert_eq!(std::fs::read(ws.join("overlap.txt")).unwrap(), b"bb\n");
    assert_eq!(std::fs::read(ws.join("binary.dat")).unwrap(), b"\xff\xfebb\n");

    // 4. Verify `pen_spans_to_replay_spans` multi-bank preservation AND causal preservation of
    //    `CachedClone` `<|message_parent|>` charters + `Parent`/`Child` mailbox envelopes across `Fold`!
    use portia_core::exo::{
        TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
    };
    use portia_core::relay::{PenSpanRecord, RelayPhase};
    use portia_core::ExoRoleStance;
    use portia_exo::pen_spans_to_replay_spans;

    let multi_spans = vec![
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 0,
            phase: RelayPhase::TurnOpenPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            text: "<|message_model|><|content_thinking|>".to_string(),
            token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 1,
            phase: RelayPhase::ThinkingBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ExoRole(ExoRoleStance::Implementer)),
            consumer_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            text: "## [plan] Step\nEdit.".to_string(),
            token_ids: synthetic_encode_plain("## [plan] Step\nEdit.").unwrap().into_vec(),
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 2,
            phase: RelayPhase::PostModePrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::ExoPlan(ExoChannel::Edit),
            text: "\n\n## Edit Plan\n".to_string(),
            token_ids: synthetic_encode_plain("\n\n## Edit Plan\n").unwrap().into_vec(),
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 3,
            phase: RelayPhase::PlanBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ExoPlan(ExoChannel::Edit)),
            consumer_bank: CartridgeBank::ExoPlan(ExoChannel::Edit),
            text: "Patch line 1.".to_string(),
            token_ids: synthetic_encode_plain("Patch line 1.").unwrap().into_vec(),
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 4,
            phase: RelayPhase::PostThinkingPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::OrientTrunk,
            text: "<|end_message|><|message_model|>".to_string(),
            token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 5,
            phase: RelayPhase::ModeLabel,
            pen: PenOwner::RouterPen,
            producer_bank: Some(CartridgeBank::OrientTrunk),
            consumer_bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
            text: "<|content_invoke_tool_edit|>".to_string(),
            token_ids: vec![ExoChannel::Edit.token_id()],
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 6,
            phase: RelayPhase::PayloadBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ExoPayload(ExoChannel::Edit)),
            consumer_bank: CartridgeBank::Base,
            text: "{}<|end_message|>".to_string(),
            token_ids: vec![124, 126, TOK_END_MESSAGE],
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 7,
            phase: RelayPhase::TurnComplete,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::Base,
            text: "<|content_model_end_sampling|>".to_string(),
            token_ids: vec![TOK_MODEL_END_SAMPLING],
        },
    ];
    let replay_spans = pen_spans_to_replay_spans(&multi_spans);
    let banks: Vec<CartridgeBank> = replay_spans.iter().map(|s| s.bank).collect();
    assert!(banks.contains(&CartridgeBank::ExoRole(ExoRoleStance::Implementer)));
    assert!(banks.contains(&CartridgeBank::ExoPlan(ExoChannel::Edit)));
    assert!(banks.contains(&CartridgeBank::OrientTrunk));
    assert!(banks.contains(&CartridgeBank::ExoPayload(ExoChannel::Edit)));
    assert_eq!(banks.last(), Some(&CartridgeBank::Base));

    let mut causal_tree = initial_context_tree();
    let read_call = ExoToolCall::Read(ReadRequest {
        spans: NonEmptyVec::singleton(LineSpanSpec {
            path: WorkspaceRelPath::new("src/lib.rs").unwrap(),
            lo: Some(1),
            hi: Some(5),
        }),
    });
    causal_tree.children.push(RoseTree {
        label: ContextNode::TurnRecord(Box::new(make_turn_node(
            TurnId(0),
            read_call.clone(),
            "parent turn 0",
            false,
        ))),
        children: Vec::new(),
    });
    let charter_tokens = FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::Parent,
        &synthetic_encode_plain("Subagent Charter").unwrap(),
    );
    causal_tree.children.push(RoseTree {
        label: ContextNode::UserGoal {
            wire_text: "Subagent Charter".to_string(),
            tokens: charter_tokens,
            bank: CartridgeBank::Base,
            post_goal_snapshot: None,
        },
        children: Vec::new(),
    });
    causal_tree.children.push(RoseTree {
        label: ContextNode::TurnRecord(Box::new(make_turn_node(
            TurnId(1),
            read_call.clone(),
            "child turn 1",
            false,
        ))),
        children: Vec::new(),
    });
    let directive_tokens = FramedWireTokens::frame_exo_role_obs(
        ExoRoleEnvelope::Parent,
        &synthetic_encode_plain("msg_parent_directive").unwrap(),
        &synthetic_encode_plain("granted src/extra.py").unwrap(),
    );
    causal_tree.children.push(RoseTree {
        label: ContextNode::FoldedSection {
            title: "parent:root".to_string(),
            markdown_body: "granted src/extra.py".to_string(),
            wire_text: "<|message_parent|>msg_parent_directive<|content_text|>granted src/extra.py<|end_message|>"
                .to_string(),
            tokens: directive_tokens,
            post_node_snapshot: None,
        },
        children: Vec::new(),
    });
    causal_tree.children.push(RoseTree {
        label: ContextNode::TurnRecord(Box::new(make_turn_node(
            TurnId(2),
            read_call,
            "child turn 2",
            false,
        ))),
        children: Vec::new(),
    });

    let fold_keep2 =
        parse_fold_program("ctx.keep_goal().h2(\"Compacted\", \"trimmed t0\").keep_last_turns(2).build()")
            .unwrap();
    let folded_causal = evaluate_fold_program(
        &causal_tree,
        &fold_keep2,
        synthetic_pin_resolver,
        synthetic_encode_plain,
    )
    .unwrap();
    let kinds: Vec<&str> = folded_causal
        .children
        .iter()
        .map(|c| match &c.label {
            ContextNode::Byte0System { .. } => "sys",
            ContextNode::UserGoal { wire_text, .. } if wire_text.contains("Subagent Charter") => {
                "child_charter"
            }
            ContextNode::UserGoal { .. } => "root_goal",
            ContextNode::FoldedSection { title, .. } if title == "Compacted" => "fold_h2",
            ContextNode::FoldedSection { title, .. } if title == "parent:root" => "parent_ipc",
            ContextNode::TurnRecord(r) if r.turn_id == TurnId(1) => "t1",
            ContextNode::TurnRecord(r) if r.turn_id == TurnId(2) => "t2",
            _ => "other",
        })
        .collect();
    assert_eq!(
        kinds,
        vec!["sys", "root_goal", "fold_h2", "child_charter", "t1", "parent_ipc", "t2"],
        "CachedClone charter and Parent IPC must stay in strict causal order across fold!"
    );
}

#[test]
fn anti_self_amnesia_fold_retains_mutating_receipts_across_multi_fold_and_section_alias() {
    use portia_exo::{BashRequest, CommitRequest};

    let mut tree = initial_context_tree();

    // t0: mutating Edit on `src/lib.rs`
    let t0_edit = make_turn_node(
        TurnId(0),
        ExoToolCall::Edit(EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/lib.rs").unwrap(),
                old: "old".to_string(),
                new: "new".to_string(),
                replace_all: false,
            }),
        }),
        "applied 1 edit to src/lib.rs",
        true,
    );
    // t1: non-mutating Read on `src/lib.rs` (must NOT emit a mutation receipt)
    let t1_read = make_turn_node(
        TurnId(1),
        ExoToolCall::Read(ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new("src/lib.rs").unwrap(),
                lo: Some(1),
                hi: Some(10),
            }),
        }),
        "1: new",
        false,
    );
    // t2: Commit sealing checkpoint
    let mut t2_commit = make_turn_node(
        TurnId(2),
        ExoToolCall::Commit(CommitRequest {
            message: "fix parser off-by-one".to_string(),
            verify_cmd: NonEmptyVec::singleton("pytest".to_string()),
        }),
        "sealed checkpoint t2",
        false,
    );
    if let ExoToolOutcome::Ok {
        ref mut verification_passed,
        ref mut tracked_diff_nonempty_vs_base,
        ..
    } = t2_commit.outcome
    {
        *verification_passed = true;
        *tracked_diff_nonempty_vs_base = true;
    }
    // t3: mutating Bash touching `src/gen.rs`
    let mut t3_bash = make_turn_node(
        TurnId(3),
        ExoToolCall::Bash(BashRequest {
            cmd: "python3 gen.py > src/gen.rs".to_string(),
            timeout_ms: None,
        }),
        "exit_code=Some(0)",
        true,
    );
    if let ExoToolOutcome::Ok {
        ref mut touched_paths,
        ..
    } = t3_bash.outcome
    {
        touched_paths.push(WorkspaceRelPath::new("src/gen.rs").unwrap());
    }

    for node in [t0_edit, t1_read, t2_commit, t3_bash] {
        tree.children.push(RoseTree {
            label: ContextNode::TurnRecord(Box::new(node)),
            children: Vec::new(),
        });
    }

    // Fold #1 via `.section(...)` alias pruning t0, t1, t2 while keeping t3:
    let fold1 = parse_fold_program(
        "ctx.keep_goal().section(\"Phase 1\", \"Parser patched\").keep_last_turns(1).build()",
    )
    .expect("parse .section(...) fold alias");
    let tree_after_fold1 =
        evaluate_fold_program(&tree, &fold1, synthetic_pin_resolver, synthetic_encode_plain)
            .expect("eval fold 1");
    assert_tree_wire_integrity(&tree_after_fold1);

    let fold1_markdowns: String = tree_after_fold1
        .children
        .iter()
        .filter_map(|c| match &c.label {
            ContextNode::FoldedSection { wire_text, .. } => Some(wire_text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        fold1_markdowns.contains("[t0 edit receipt:") && fold1_markdowns.contains("src/lib.rs"),
        "Fold #1 must retain indestructible t0 edit receipt, got:\n{fold1_markdowns}"
    );
    assert!(
        fold1_markdowns.contains("[t2 commit receipt:")
            && fold1_markdowns.contains("fix parser off-by-one"),
        "Fold #1 must retain indestructible t2 commit receipt, got:\n{fold1_markdowns}"
    );
    assert!(
        !fold1_markdowns.contains("[t1 read receipt:"),
        "non-mutating Read turn t1 must NOT emit a mutation receipt!"
    );

    // Fold #2 via `del ctx.t3` AND a subsequent `RetentionChain`: prior t0/t2 receipts + newly
    // pruned t3 mutating Bash receipt MUST survive both!
    let fold2_del = parse_fold_program("del ctx.t3").expect("parse del ctx.t3");
    let tree_after_del = evaluate_fold_program(
        &tree_after_fold1,
        &fold2_del,
        synthetic_pin_resolver,
        synthetic_encode_plain,
    )
    .expect("eval del ctx.t3");
    assert_tree_wire_integrity(&tree_after_del);

    let fold3_chain = parse_fold_program(
        "ctx.keep_goal().h2(\"Phase 2\", \"All clean\").keep_last_turns(0).build()",
    )
    .expect("parse fold 3");
    let tree_after_fold3 = evaluate_fold_program(
        &tree_after_del,
        &fold3_chain,
        synthetic_pin_resolver,
        synthetic_encode_plain,
    )
    .expect("eval fold 3");
    assert_tree_wire_integrity(&tree_after_fold3);

    let final_markdowns: String = tree_after_fold3
        .children
        .iter()
        .filter_map(|c| match &c.label {
            ContextNode::FoldedSection { wire_text, .. } => Some(wire_text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        final_markdowns.contains("[t0 edit receipt:")
            && final_markdowns.contains("[t2 commit receipt:")
            && final_markdowns.contains("[t3 bash receipt:")
            && final_markdowns.contains("src/gen.rs")
            && final_markdowns.contains("## Phase 1")
            && final_markdowns.contains("Parser patched")
            && final_markdowns.contains("## Phase 2")
            && final_markdowns.contains("All clean"),
        "All mutating turn receipts AND prior non-overwritten .h2/.section notes must survive multi-fold chains:\n{final_markdowns}"
    );

    // Fold #4: pin_file + overwriting "Phase 1" in-place -> verify 0 `<|exo_fold|>` tokens in
    // `FoldedSection` or `PinnedFileExcerpt`, and verify "Phase 1" updates cleanly without duplication!
    let fold4_pin = parse_fold_program(
        "ctx.keep_goal().h2(\"Phase 1\", \"Parser + pin updated\").pin_file(\"src/lib.rs\", 1, 5).keep_last_turns(0).build()",
    )
    .expect("parse fold 4");
    let tree_after_fold4 = evaluate_fold_program(
        &tree_after_fold3,
        &fold4_pin,
        synthetic_pin_resolver,
        synthetic_encode_plain,
    )
    .expect("eval fold 4");
    assert_tree_wire_integrity(&tree_after_fold4);

    let fold_tok = ExoChannel::Fold.token_id();
    let read_tok = ExoChannel::Read.token_id();
    let mut phase1_count = 0usize;
    let mut saw_pinned = false;
    for child in &tree_after_fold4.children {
        match &child.label {
            ContextNode::FoldedSection {
                title,
                markdown_body,
                tokens,
                ..
            } => {
                assert!(
                    !tokens.as_slice().contains(&fold_tok),
                    "FoldedSection `{title}` must NEVER contain `<|exo_fold|>` induction bait!"
                );
                if title == "Phase 1" {
                    phase1_count += 1;
                    assert!(markdown_body.contains("Parser + pin updated"));
                    assert!(!markdown_body.contains("Parser patched"));
                }
            }
            ContextNode::PinnedFileExcerpt { tokens, .. } => {
                saw_pinned = true;
                assert!(
                    !tokens.as_slice().contains(&fold_tok) && tokens.as_slice().contains(&read_tok),
                    "PinnedFileExcerpt must frame with ExoChannel::Read and zero `<|exo_fold|>` tokens!"
                );
            }
            _ => {}
        }
    }
    assert_eq!(phase1_count, 1, "overwritten .h2('Phase 1', ...) must update in place");
    assert!(saw_pinned, "expected PinnedFileExcerpt in tree_after_fold4");
}
