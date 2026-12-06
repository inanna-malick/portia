//! Deterministic episode, replay and HUD regressions for the Exo automaton.

use portia_core::exo::ExoWireProfile::LegacyJson;
use portia_core::exo::{
    ExoChannel, ExoRoleEnvelope, ExoSpliceRegime, FramedWireTokens, InklingPlainBpeTokens, SnapshotId,
    TmlReasoningEffort, Visit41DeflationWireSpec, INKLING_COLLAR_TOKENS,
};
use portia_core::hylo::RoseTree;
use portia_core::relay::protocol::{ExoIsaTurnAction, InklingExoIsaProtocol};
use portia_core::relay::CompletedRelayTurn;
use portia_core::{
    CartridgeBank, CoalgebraDomainEnv, EpisodeObservation, ExoRoleStance,
    PrefillSegmentKind, TurnStepDisposition,
};
use portia_exo::{
    advance, legal_channels, ContextNode, ExoActorRole, ExoEpisodeState,
    ExoEpistemicState, ExoToolOutcome, ExoTransitionEvent, ModelVisibleToolError,
    WorktreePosture,
};

fn encode_ascii_bytes(raw: &str) -> Result<InklingPlainBpeTokens, ModelVisibleToolError> {
    InklingPlainBpeTokens::try_new(raw.bytes().map(u32::from).collect()).map_err(|e| {
        ModelVisibleToolError::InvalidToolJson {
            detail: e.to_string(),
        }
    })
}

#[test]
fn episode_state_coalgebra_freeform_turn0_visit41_and_pending_replay_are_exact() {
    // Turn 0 ReadWrite opens Edit, Bash, Python, Commit, Fork immediately (zero workspace_observed nanny lock):
    let init_rw = ExoEpistemicState::default();
    let legal_t0 = legal_channels(&init_rw);
    for ch in [
        ExoChannel::Read,
        ExoChannel::Rg,
        ExoChannel::Edit,
        ExoChannel::Bash,
        ExoChannel::Python,
        ExoChannel::Commit,
        ExoChannel::Fork,
        ExoChannel::Escalate,
    ] {
        assert!(legal_t0.contains(ch), "{ch} must be open on Turn 0");
    }
    assert!(!legal_t0.contains(ExoChannel::Respond));
    assert!(!legal_t0.contains(ExoChannel::MsgParent));
    assert!(!legal_t0.contains(ExoChannel::MsgSubagent));
    assert!(!legal_t0.contains(ExoChannel::Fold));
    assert!(!legal_t0.contains(ExoChannel::Rewind));

    // Turn 0 (`turns_elapsed == 0`) seals Fold & Rewind even if counters are synthetic > 0,
    // and dirty postures seal Respond while keeping Fork open for 0-owned-path `Reviewer` forks:
    let synthetic_t0 = ExoEpistemicState {
        turns_elapsed: 0,
        collapsible_turns: 2,
        sealed_checkpoints_available: 1,
        posture: WorktreePosture::DirtyUnverified,
        ..ExoEpistemicState::default()
    };
    let legal_syn_t0 = legal_channels(&synthetic_t0);
    assert!(!legal_syn_t0.contains(ExoChannel::Fold));
    assert!(!legal_syn_t0.contains(ExoChannel::Rewind));
    assert!(legal_syn_t0.contains(ExoChannel::Fork));
    assert!(!legal_syn_t0.contains(ExoChannel::Respond));

    assert_eq!(
        TmlReasoningEffort::NONE.system_body(),
        "Thinking effort level: 0"
    );
    assert_eq!(
        TmlReasoningEffort::HIGH.system_body(),
        "Thinking effort level: 0.9"
    );
    assert_eq!(
        TmlReasoningEffort::XHigh099.system_body(),
        "Thinking effort level: 0.99"
    );
    let framed_eff =
        ExoEpisodeState::frame_effort_system_tokens(TmlReasoningEffort::NONE, encode_ascii_bytes)
            .expect("effort tokens");
    assert_eq!(framed_eff.as_slice()[0], ExoRoleEnvelope::System.token_id());

    let ok_obs = ExoToolOutcome::Ok {
        channel: ExoChannel::Fold,
        rendered_wire_body: "folded 3 turns".to_string(),
        exit_code: None,
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: false,
        verification_passed: false,
        touched_paths: Vec::new(),
    };
    let ok_chunk = ok_obs.format_wire_chunk().expect("ok wire chunk");
    assert_eq!(
        ok_chunk.as_str(),
        "<|message_tool|>fold<|content_text|>[t0 op=fold kv=0]\nfolded 3 turns<|end_message|>"
    );

    let goal_bpe = encode_ascii_bytes("fix bug").unwrap();
    let fold_bpe = encode_ascii_bytes("## Summary\ndone").unwrap();
    let tree = RoseTree {
        label: ContextNode::RootSession,
        children: vec![
            RoseTree {
                label: ContextNode::UserGoal {
                    wire_text: "goal".to_string(),
                    tokens: FramedWireTokens::frame_role_text(ExoRoleEnvelope::User, &goal_bpe),
                    bank: CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
                    post_goal_snapshot: Some(SnapshotId::new("snap_goal")),
                },
                children: Vec::new(),
            },
            RoseTree {
                label: ContextNode::FoldedSection {
                    title: "Summary".to_string(),
                    markdown_body: "done".to_string(),
                    wire_text: "## Summary\ndone".to_string(),
                    tokens: FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &fold_bpe),
                    post_node_snapshot: None,
                },
                children: Vec::new(),
            },
        ],
    };

    let deflator_template = Visit41DeflationWireSpec {
        gamma: 1.0,
        prior_whitened_vectors: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        rut_cosine_threshold: Some(0.85),
        ..Visit41DeflationWireSpec::default()
    };
    let mut ep_state = ExoEpisodeState::new(
        ExoEpistemicState {
            posture: WorktreePosture::VerifiedDiff,
            turns_elapsed: 3,
            consecutive_check_failures: 2,
            ..ExoEpistemicState::default()
        },
        tree,
    );
    ep_state.effort = TmlReasoningEffort::XHigh099;
    ep_state.visit41_deflator_template = Some(deflator_template.clone());

    let spec = ep_state.open_turn_spec(3).expect("open_turn_spec");
    assert_eq!(spec.orient_bank, CartridgeBank::OrientTrunk);
    assert_eq!(
        spec.role_stance_bank,
        CartridgeBank::ExoRole(ExoRoleStance::Implementer)
    );
    assert_eq!(spec.visit41_deflator, Some(deflator_template));
    assert!(spec.branches.iter().any(|b| b.channel == ExoChannel::Respond));

    let respond_turn = CompletedRelayTurn::<InklingExoIsaProtocol> {
        mode: ExoChannel::Respond,
        route: ExoChannel::Respond,
        thinking: String::new(),
        plan: String::new(),
        payload: r#"{"summary":"ok"}"#.to_string(),
        action: ExoIsaTurnAction {
            channel: ExoChannel::Respond,
            plan_section_md: None,
            raw_payload: r#"{"summary":"ok"}"#.to_string(),
            payload_truncated: false,
        },
        full_wire_text: String::new(),
        spans: Vec::new(),
    };
    assert_eq!(
        ep_state.classify_turn(&respond_turn, 3),
        TurnStepDisposition::YieldToPrompt
    );

    let demand = ep_state
        .take_pending_snapshot_replay(&ok_obs)
        .expect("pending fold replay demand");
    assert_eq!(demand.snapshot_id, SnapshotId::new("snap_goal"));
    assert!(!demand.suffix_spans.is_empty());
    assert!(ep_state.take_pending_snapshot_replay(&ok_obs).is_none());

    // Pure-tail rollback (`suffix_spans == []`) on `keep_last_turns(0)`:
    let pure_tail_script =
        portia_exo::parse_fold_program("ctx.keep_goal().keep_last_turns(0).build()")
            .expect("parse pure-tail fold");
    let tree_with_read = {
        let mut t = ep_state.context_tree.clone();
        let act_bpe = encode_ascii_bytes("{\"path\":\"a.py\"}").unwrap();
        let obs_bpe = encode_ascii_bytes("ok").unwrap();
        let tool_bpe = encode_ascii_bytes("read").unwrap();
        t.children.push(RoseTree {
            label: ContextNode::TurnRecord(Box::new(portia_exo::TurnRecordNode {
                turn_id: portia_exo::TurnId(0),
                pre_turn_snapshot: Some(SnapshotId::new("pre_t0")),
                post_turn_snapshot: Some(SnapshotId::new("post_t0")),
                thinking_budget_forced: false,
                retained_thinking_md: None,
                raw_payload: "{\"path\":\"a.py\"}".to_string(),
                call: Some(portia_exo::ExoToolCall::Read(portia_exo::ReadRequest {
                    spans: portia_exo::NonEmptyVec::singleton(portia_exo::LineSpanSpec {
                        path: portia_exo::WorkspaceRelPath::new("a.py").unwrap(),
                        lo: Some(1),
                        hi: Some(5),
                    }),
                })),
                action_wire_text: "{\"path\":\"a.py\"}".to_string(),
                action_tokens: FramedWireTokens::frame_exo_channel_invoke(
                    true,
                    ExoChannel::Read,
                    &act_bpe,
                )
                .seal_end_sampling(),
                action_bank: CartridgeBank::ExoPayload(ExoChannel::Read),
                action_pen: portia_core::PenOwner::PayloadPen,
                action_spans: Vec::new(),
                deflated_intervention: None,
                outcome: ok_obs.clone(),
                obs_wire_text: "ok".to_string(),
                obs_tokens: FramedWireTokens::frame_named_tool_obs(&tool_bpe, &obs_bpe),
                obs_bank: CartridgeBank::Base,
            })),
            children: Vec::new(),
        });
        t
    };
    let after_pure_tail = portia_exo::evaluate_fold_program(
        &tree_with_read,
        &pure_tail_script,
        |_spec| unreachable!(),
        encode_ascii_bytes,
    )
    .expect("eval pure-tail fold");
    let mut pure_tail_ep = ExoEpisodeState::new(
        advance(
            ExoEpistemicState {
                turns_elapsed: 1,
                collapsible_turns: 1,
                ..ExoEpistemicState::default()
            },
            &ExoTransitionEvent::FoldCompleted {
                remaining_collapsible_turns: 0,
            },
        )
        .expect("advance fold"),
        after_pure_tail,
    );
    let pure_demand = pure_tail_ep
        .take_pending_snapshot_replay(&ok_obs)
        .expect("pure-tail fold MUST emit ReplayFromSnapshotDemand");
    assert_eq!(pure_demand.snapshot_id, SnapshotId::new("snap_goal"));
    assert!(pure_demand.suffix_spans.is_empty());
    assert!(pure_tail_ep.take_pending_snapshot_replay(&ok_obs).is_none());

    // Verify `apply_fold_program` + `take_pending_kv_splice` (`TipOfPhaseExact` vs `InteriorCollaredSplice`),
    // live `[kv=...]` HUD injection on `Fold`, and default `Visit41DeflationWireSpec` arming!
    let mut splice_ep = ExoEpisodeState::new(
        ExoEpistemicState {
            turns_elapsed: 2,
            collapsible_turns: 2,
            consecutive_check_failures: 2,
            ..ExoEpistemicState::default()
        },
        tree_with_read.clone(),
    );
    let turn_spec_with_fold = splice_ep.open_turn_spec(2).expect("open_turn_spec");
    assert_eq!(
        turn_spec_with_fold.visit41_deflator,
        Some(Visit41DeflationWireSpec::default())
    );
    let fold_branch = turn_spec_with_fold
        .branches
        .iter()
        .find(|b| b.channel == ExoChannel::Fold)
        .expect("Fold branch open");
    assert!(fold_branch
        .prefill_hud_text
        .as_deref()
        .is_some_and(|hud| hud.starts_with("[kv=") && hud.contains("turns=t0")));
    assert!(fold_branch
        .plan_gear_shift
        .as_ref()
        .is_some_and(|g| g.arm_visit41_deflator));

    let keep1_prog = portia_exo::parse_fold_program(
        "ctx.keep_goal().h2(\"Done\", \"verified\").keep_last_turns(1).build()",
    )
    .expect("parse keep1");
    let collar_plan = splice_ep
        .apply_fold_program(&keep1_prog, |_spec| unreachable!(), encode_ascii_bytes)
        .expect("apply_fold_program");
    assert_eq!(
        collar_plan.wire_spec.regime,
        ExoSpliceRegime::InteriorCollaredSplice
    );
    assert_eq!(collar_plan.wire_spec.collar_tokens, INKLING_COLLAR_TOKENS);
    splice_ep.epistemic = advance(
        splice_ep.epistemic,
        &ExoTransitionEvent::FoldCompleted {
            remaining_collapsible_turns: 1,
        },
    )
    .expect("advance fold completed");
    let kv_splice = splice_ep
        .take_pending_kv_splice(&ok_obs)
        .expect("pending SpliceKvSlotDemand");
    assert_eq!(kv_splice.splice, collar_plan.wire_spec);
    assert_eq!(kv_splice.replacement_spans, collar_plan.replacement_spans);
    assert!(splice_ep.take_pending_kv_splice(&ok_obs).is_none());
}

#[test]
fn dirty_fold_hud_surfaces_uncommitted_paths_preserves_across_keep0_fold_and_clears_on_commit_rewind_clean()
{
    use portia_exo::{
        format_fold_kv_hud, parse_channel_payload, BashRequest, CommitRequest, EditRequest,
        ExoToolCall, NonEmptyVec, PythonRequest, RewindRequest, SingleFileEdit, WorkspaceRelPath,
    };

    let sys_bpe = encode_ascii_bytes("sys").expect("bpe");
    let goal_bpe = encode_ascii_bytes("fix parser").expect("bpe");
    let act_bpe = encode_ascii_bytes("{\"edits\":[]}").expect("bpe");
    let tool_bpe = encode_ascii_bytes("edit").expect("bpe");
    let obs_bpe = encode_ascii_bytes("edited").expect("bpe");

    let tree = RoseTree {
        label: ContextNode::RootSession,
        children: vec![
            RoseTree {
                label: ContextNode::Byte0System {
                    wire_text: "sys".to_string(),
                    tokens: FramedWireTokens::frame_system_xml(&sys_bpe, &sys_bpe),
                    bank: CartridgeBank::Base,
                },
                children: Vec::new(),
            },
            RoseTree {
                label: ContextNode::UserGoal {
                    wire_text: "fix parser".to_string(),
                    tokens: FramedWireTokens::frame_role_text(ExoRoleEnvelope::User, &goal_bpe),
                    bank: CartridgeBank::Base,
                    post_goal_snapshot: Some(SnapshotId::new("snap_0")),
                },
                children: Vec::new(),
            },
            RoseTree {
                label: ContextNode::TurnRecord(Box::new(portia_exo::TurnRecordNode {
                    turn_id: portia_exo::TurnId(0),
                    pre_turn_snapshot: Some(SnapshotId::new("snap_0")),
                    post_turn_snapshot: Some(SnapshotId::new("snap_1")),
                    thinking_budget_forced: false,
                    retained_thinking_md: None,
                    raw_payload: "{\"edits\":[]}".to_string(),
                    call: Some(ExoToolCall::Edit(EditRequest {
                        edits: NonEmptyVec::singleton(SingleFileEdit {
                            path: WorkspaceRelPath::new("src/parser.rs").expect("path"),
                            old: "a".to_string(),
                            new: "b".to_string(),
                            replace_all: false,
                        }),
                    })),
                    action_wire_text: String::new(),
                    action_tokens: FramedWireTokens::frame_exo_channel_invoke(
                        true,
                        ExoChannel::Edit,
                        &act_bpe,
                    )
                    .seal_end_sampling(),
                    action_bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
                    action_pen: portia_core::PenOwner::PayloadPen,
                    action_spans: Vec::new(),
                    deflated_intervention: None,
                    outcome: ExoToolOutcome::Ok {
                        channel: ExoChannel::Edit,
                        rendered_wire_body: "edited".to_string(),
                        exit_code: None,
                        tracked_tree_mutated: true,
                        tracked_diff_nonempty_vs_base: true,
                        verification_passed: false,
                        touched_paths: vec![WorkspaceRelPath::new("src/parser.rs").expect("path")],
                    },
                    obs_wire_text: "edited".to_string(),
                    obs_tokens: FramedWireTokens::frame_named_tool_obs(&tool_bpe, &obs_bpe),
                    obs_bank: CartridgeBank::Base,
                })),
                children: Vec::new(),
            },
        ],
    };

    let mut ep = ExoEpisodeState::new(
        ExoEpistemicState {
            turns_elapsed: 1,
            collapsible_turns: 1,
            posture: WorktreePosture::DirtyUnverified,
            ..ExoEpistemicState::default()
        },
        tree,
    );

    // Initially clean HUD (`0` `dirty@` suffix).
    let clean_hud = format_fold_kv_hud(portia_exo::FoldHudTelemetry { context_tree: Some(&ep.context_tree), turns_elapsed: 1, collapsible_turns: 1, ..Default::default() });
    assert!(!clean_hud.contains("dirty@"), "clean HUD must omit dirty@: {clean_hud}");

    // 1. `Edit` on `src/parser.rs` records `dirty@a1b2c3d4=[src/parser.rs]`.
    let edit_call = ExoToolCall::Edit(EditRequest {
        edits: NonEmptyVec::singleton(SingleFileEdit {
            path: WorkspaceRelPath::new("src/parser.rs").expect("path"),
            old: "a".to_string(),
            new: "b".to_string(),
            replace_all: false,
        }),
    });
    let edit_ok = ExoToolOutcome::Ok {
        channel: ExoChannel::Edit,
        rendered_wire_body: "edited".to_string(),
        exit_code: None,
        tracked_tree_mutated: true,
        tracked_diff_nonempty_vs_base: true,
        verification_passed: false,
        touched_paths: vec![WorkspaceRelPath::new("src/parser.rs").expect("path")],
    };
    ep.update_uncommitted_dirty_state(
        Some(&edit_call),
        &edit_ok,
        WorktreePosture::DirtyUnverified,
        Some("a1b2c3d4e5f67890"),
    );
    assert_eq!(ep.dirty_base_rev_short.as_deref(), Some("a1b2c3d4"));
    assert_eq!(
        ep.uncommitted_dirty_paths,
        vec![WorkspaceRelPath::new("src/parser.rs").expect("path")]
    );

    // 2. Mutating `Bash` touching `src/lexer.rs` + `src/parser.rs` merges sorted & deduplicated paths.
    let bash_call = ExoToolCall::Bash(BashRequest {
        cmd: "sed -i 's/x/y/' src/lexer.rs".to_string(),
        timeout_ms: None,
    });
    let bash_ok = ExoToolOutcome::Ok {
        channel: ExoChannel::Bash,
        rendered_wire_body: "ok".to_string(),
        exit_code: Some(0),
        tracked_tree_mutated: true,
        tracked_diff_nonempty_vs_base: true,
        verification_passed: true,
        touched_paths: vec![
            WorkspaceRelPath::new("src/parser.rs").expect("path"),
            WorkspaceRelPath::new("src/lexer.rs").expect("path"),
        ],
    };
    ep.update_uncommitted_dirty_state(
        Some(&bash_call),
        &bash_ok,
        WorktreePosture::DirtyUnverified,
        Some("99999999deadbeef"),
    );
    assert_eq!(
        ep.dirty_base_rev_short.as_deref(),
        Some("a1b2c3d4"),
        "dirty_base_rev_short must pin the initial clean base commit"
    );
    assert_eq!(
        ep.uncommitted_dirty_paths,
        vec![
            WorkspaceRelPath::new("src/lexer.rs").expect("path"),
            WorkspaceRelPath::new("src/parser.rs").expect("path"),
        ]
    );

    // 3. `open_turn_spec` injects `dirty@a1b2c3d4=[src/lexer.rs, src/parser.rs]` into `Fold` HUD,
    //    and `parse_channel_payload(LegacyJson, ExoChannel::Fold, ...)` strips the nested brackets cleanly!
    let spec = ep.open_turn_spec(1).expect("open_turn_spec");
    let fold_hud = spec
        .branches
        .iter()
        .find(|b| b.channel == ExoChannel::Fold)
        .and_then(|b| b.prefill_hud_text.as_deref())
        .expect("Fold HUD");
    assert!(
        fold_hud.contains("dirty@a1b2c3d4=[src/lexer.rs, src/parser.rs]]\n"),
        "unexpected Fold HUD: {fold_hud}"
    );
    let raw_fold_with_hud = format!(
        "{fold_hud}ctx.keep_goal().h2(\"WIP\", \"parser + lexer in progress\").keep_last_turns(0).build()"
    );
    let ExoToolCall::Fold(parsed_fold_req) =
        parse_channel_payload(LegacyJson, ExoChannel::Fold, &raw_fold_with_hud)
            .expect("strip nested dirty HUD")
    else {
        panic!("expected Fold call");
    };

    // 4. `keep_last_turns(0)` `Fold` drops Turn 0 from `ContextTree` (`dom/` stays 100% VCS-decoupled!),
    //    while `ep.uncommitted_dirty_paths` retains awareness of uncommitted working-tree edits!
    let fold_prog = portia_exo::parse_fold_program(&parsed_fold_req.script).expect("parse fold");
    let _ = ep
        .apply_fold_program(&fold_prog, |_spec| unreachable!(), encode_ascii_bytes)
        .expect("apply keep_last_turns(0)");
    assert!(
        !ep.context_tree
            .children
            .iter()
            .any(|c| matches!(c.label, ContextNode::TurnRecord(_))),
        "keep_last_turns(0) must fold away all TurnRecord nodes"
    );
    let fold_ok = ExoToolOutcome::Ok {
        channel: ExoChannel::Fold,
        rendered_wire_body: "folded".to_string(),
        exit_code: None,
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: true,
        verification_passed: false,
        touched_paths: Vec::new(),
    };
    let fold_call = ExoToolCall::Fold(parsed_fold_req);
    ep.update_uncommitted_dirty_state(
        Some(&fold_call),
        &fold_ok,
        WorktreePosture::DirtyUnverified,
        Some("a1b2c3d4"),
    );
    assert_eq!(ep.uncommitted_dirty_paths.len(), 2);

    // 5. `Commit`, `Rewind`, and reverting to `Clean` each clear `uncommitted_dirty_paths`.
    let commit_call = ExoToolCall::Commit(CommitRequest {
        message: "seal parser + lexer".to_string(),
        verify_cmd: NonEmptyVec::singleton("cargo".to_string()),
    });
    let commit_ok = ExoToolOutcome::Ok {
        channel: ExoChannel::Commit,
        rendered_wire_body: "committed".to_string(),
        exit_code: None,
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: true,
        verification_passed: true,
        touched_paths: Vec::new(),
    };
    ep.update_uncommitted_dirty_state(
        Some(&commit_call),
        &commit_ok,
        WorktreePosture::VerifiedDiff,
        Some("a1b2c3d4"),
    );
    assert!(ep.uncommitted_dirty_paths.is_empty());
    assert!(ep.dirty_base_rev_short.is_none());

    // Mutate via `Python`, then clear via `Rewind`!
    let py_call = ExoToolCall::Python(PythonRequest {
        source: "open('src/ast.rs', 'w').write('// wip')\n".to_string(),
        timeout_ms: None,
    });
    let py_ok = ExoToolOutcome::Ok {
        channel: ExoChannel::Python,
        rendered_wire_body: "ok".to_string(),
        exit_code: Some(0),
        tracked_tree_mutated: true,
        tracked_diff_nonempty_vs_base: true,
        verification_passed: true,
        touched_paths: vec![WorkspaceRelPath::new("src/ast.rs").expect("path")],
    };
    ep.update_uncommitted_dirty_state(
        Some(&py_call),
        &py_ok,
        WorktreePosture::DirtyUnverified,
        Some("cafebabe1234"),
    );
    assert_eq!(ep.dirty_base_rev_short.as_deref(), Some("cafebabe"));
    assert_eq!(ep.uncommitted_dirty_paths.len(), 1);

    let rewind_call = ExoToolCall::Rewind(RewindRequest {
        to_turn: portia_exo::TurnId(0),
        lesson: "discard ast spike".to_string(),
    });
    let rewind_ok = ExoToolOutcome::Ok {
        channel: ExoChannel::Rewind,
        rendered_wire_body: "rewound".to_string(),
        exit_code: None,
        tracked_tree_mutated: true,
        tracked_diff_nonempty_vs_base: true,
        verification_passed: true,
        touched_paths: Vec::new(),
    };
    ep.update_uncommitted_dirty_state(
        Some(&rewind_call),
        &rewind_ok,
        WorktreePosture::VerifiedDiff,
        Some("cafebabe1234"),
    );
    assert!(ep.uncommitted_dirty_paths.is_empty());
    assert!(ep.dirty_base_rev_short.is_none());

    // 6. Verify `ContextPressure` (`Normal -> SoftHighWater -> HardFoldRequired -> cooldown`),
    //    `has_suspended_children` `Fork` seal, and `force_visit41_deflator` Turn-1+ arming!
    use portia_exo::{classify_context_pressure, ContextPressure};
    assert_eq!(
        classify_context_pressure(10_000, 3, 3, 0, 24_576, 32_768),
        ContextPressure::Normal
    );
    assert_eq!(
        classify_context_pressure(26_000, 3, 3, 0, 24_576, 32_768),
        ContextPressure::SoftHighWater
    );
    assert_eq!(
        classify_context_pressure(33_000, 3, 3, 0, 24_576, 32_768),
        ContextPressure::HardFoldRequired
    );
    // `consecutive_folds >= 1` cools `>= hard` down to `SoftHighWater` so the actor never deadlocks!
    assert_eq!(
        classify_context_pressure(33_000, 3, 3, 1, 24_576, 32_768),
        ContextPressure::SoftHighWater
    );

    let hard_state = ExoEpistemicState {
        turns_elapsed: 4,
        collapsible_turns: 3,
        posture: WorktreePosture::VerifiedDiff,
        sealed_checkpoints_available: 1,
        actor_role: ExoActorRole::Subagent,
        context_pressure: ContextPressure::HardFoldRequired,
        ..ExoEpistemicState::default()
    };
    let hard_legal = legal_channels(&hard_state);
    assert!(hard_legal.contains(ExoChannel::Fold));
    assert!(hard_legal.contains(ExoChannel::Escalate));
    assert!(hard_legal.contains(ExoChannel::Rewind));
    assert!(hard_legal.contains(ExoChannel::Respond));
    assert!(hard_legal.contains(ExoChannel::MsgParent));
    for sealed_in_hard in [
        ExoChannel::Read,
        ExoChannel::Rg,
        ExoChannel::Edit,
        ExoChannel::Bash,
        ExoChannel::Python,
        ExoChannel::Commit,
        ExoChannel::Fork,
    ] {
        assert!(
            !hard_legal.contains(sealed_in_hard),
            "{sealed_in_hard} MUST be sealed at H=0 in HardFoldRequired"
        );
    }

    let suspended_sup = ExoEpistemicState {
        has_suspended_children: true,
        active_children: 1,
        ..ExoEpistemicState::default()
    };
    assert!(
        !legal_channels(&suspended_sup).contains(ExoChannel::Fork),
        "Fork MUST be sealed while a child is SuspendedOnParent"
    );

    ep.force_visit41_deflator = true;
    ep.visit41_deflator_template = Some(Visit41DeflationWireSpec::default());
    ep.epistemic.consecutive_check_failures = 0;
    ep.epistemic.turns_elapsed = 1;
    let forced_spec = ep.open_turn_spec(1).expect("open_turn_spec forced deflator");
    assert!(
        forced_spec.visit41_deflator.is_some(),
        "force_visit41_deflator must arm visit41_deflator on Turn 1+ even with 0 check failures"
    );
}
