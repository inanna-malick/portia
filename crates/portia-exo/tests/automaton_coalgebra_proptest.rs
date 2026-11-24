//! `portia-exo::automaton` coalgebra stateful property suite (`15`-token ISA & freeform coding):
//! - Freeform Turn-0 coding (`Edit`, `Bash`, `Python`, `Commit`, `Fork` open on Turn 0 with zero
//!   `workspace_observed` nanny locks),
//! - Topological seals (`MsgParent` iff `Subagent`, `MsgSubagent` iff `active_children > 0`,
//!   `Respond` iff `VerifiedDiff && active_children == 0` in `ReadWrite`),
//! - `Visit-41` QR-deflation arming when `consecutive_check_failures >= 2`,
//! - `ExoEpisodeState` `CoalgebraDomainEnv<InklingExoIsaProtocol>` (`open_turn_spec`,
//!   `classify_turn`, `take_pending_snapshot_replay` idempotence, and `0.99` effort conditioning).

use portia_core::exo::{
    ExoChannel, ExoRoleEnvelope, ExoSpliceRegime, FramedWireTokens, PlainBpeTokens, SnapshotId,
    TmlReasoningEffort, Visit41DeflationWireSpec, INKLING_COLLAR_TOKENS,
};
use portia_core::hylo::RoseTree;
use portia_core::relay::protocol::{ExoIsaTurnAction, InklingExoIsaProtocol};
use portia_core::relay::CompletedRelayTurn;
use portia_core::{
    CartridgeBank, CoalgebraDomainEnv, EpisodeObservation, ExoRoleStance, GrammarCartridgeSpec,
    PrefillSegmentKind, TurnStepDisposition,
};
use portia_exo::{
    advance, build_exo_isa_branches, legal_channels, ContextNode, ExoActorRole, ExoEpisodeState,
    ExoEpistemicState, ExoToolOutcome, ExoTransitionEvent, ModelVisibleToolError,
    SessionAccessMode, WorktreePosture,
};
use proptest::prelude::*;

#[derive(Debug, Clone)]
struct ShadowEpistemicOracle {
    access_mode: SessionAccessMode,
    actor_role: ExoActorRole,
    active_children: u32,
    posture: WorktreePosture,
    turns_elapsed: u32,
    mutation_epoch: u64,
    sealed_checkpoints: u32,
    collapsible_turns: u32,
    consecutive_folds: u32,
    consecutive_check_failures: u32,
    pending_kv_rollback: bool,
}

impl ShadowEpistemicOracle {
    fn from_init(access_mode: SessionAccessMode, actor_role: ExoActorRole) -> Self {
        Self {
            access_mode,
            actor_role,
            active_children: 0,
            posture: WorktreePosture::Clean,
            turns_elapsed: 0,
            mutation_epoch: 0,
            sealed_checkpoints: 0,
            collapsible_turns: 0,
            consecutive_folds: 0,
            consecutive_check_failures: 0,
            pending_kv_rollback: false,
        }
    }

    fn expected_can_rewind(&self) -> bool {
        self.access_mode == SessionAccessMode::ReadWrite
            && self.turns_elapsed >= 1
            && self.sealed_checkpoints > 0
    }

    fn expected_can_fold(&self) -> bool {
        self.turns_elapsed >= 1 && self.collapsible_turns > 0 && self.consecutive_folds == 0
    }

    fn expected_can_fork(&self) -> bool {
        self.access_mode == SessionAccessMode::ReadWrite && !self.posture.is_dirty()
    }

    fn expected_can_msg_subagent(&self) -> bool {
        self.active_children > 0
    }

    fn expected_can_msg_parent(&self) -> bool {
        self.actor_role == ExoActorRole::Subagent
    }

    fn expected_can_respond(&self) -> bool {
        match self.access_mode {
            SessionAccessMode::ReadOnly => self.active_children == 0,
            SessionAccessMode::ReadWrite => {
                self.posture == WorktreePosture::VerifiedDiff && self.active_children == 0
            }
        }
    }
}

fn arb_transition_event() -> BoxedStrategy<ExoTransitionEvent> {
    let ch_choice = prop::sample::select(ExoChannel::ALL.to_vec());
    let restored_posture = prop::sample::select(vec![
        WorktreePosture::Clean,
        WorktreePosture::VerifiedDiff,
        WorktreePosture::DirtyUnverified,
        WorktreePosture::DirtyCheckFailed,
        WorktreePosture::IntegrationUnverified,
    ]);
    prop_oneof![
        2 => Just(ExoTransitionEvent::ReadCompleted),
        2 => Just(ExoTransitionEvent::RgCompleted),
        3 => any::<bool>().prop_map(|tracked_diff_nonempty_vs_base| ExoTransitionEvent::EditApplied {
            tracked_diff_nonempty_vs_base,
        }),
        3 => (any::<bool>(), any::<bool>(), any::<bool>()).prop_map(
            |(exit_ok, tracked_tree_mutated_during_cmd, tracked_diff_nonempty_vs_base)| {
                ExoTransitionEvent::BashCompleted {
                    exit_ok,
                    tracked_tree_mutated_during_cmd,
                    tracked_diff_nonempty_vs_base,
                }
            }
        ),
        3 => (any::<bool>(), any::<bool>(), any::<bool>()).prop_map(
            |(exit_ok, tracked_tree_mutated_during_cmd, tracked_diff_nonempty_vs_base)| {
                ExoTransitionEvent::PythonCompleted {
                    exit_ok,
                    tracked_tree_mutated_during_cmd,
                    tracked_diff_nonempty_vs_base,
                }
            }
        ),
        2 => (0u32..=6).prop_map(|remaining_collapsible_turns| ExoTransitionEvent::FoldCompleted {
            remaining_collapsible_turns,
        }),
        2 => (any::<bool>(), 0u32..=5).prop_map(
            |(tracked_diff_nonempty_vs_base, sealed_checkpoints_available)| {
                ExoTransitionEvent::CommitSealed {
                    tracked_diff_nonempty_vs_base,
                    sealed_checkpoints_available,
                }
            }
        ),
        2 => (restored_posture, 0u32..=4, 0u32..=6).prop_map(
            |(restored_posture, sealed_checkpoints_available, remaining_collapsible_turns)| {
                ExoTransitionEvent::RewindRestored {
                    restored_posture,
                    sealed_checkpoints_available,
                    remaining_collapsible_turns,
                }
            }
        ),
        2 => (0u32..=3).prop_map(|spawned_children| ExoTransitionEvent::ForkSpawned {
            spawned_children,
        }),
        2 => (0u32..=2, any::<bool>()).prop_map(
            |(remaining_active_children, tracked_diff_nonempty_vs_base)| {
                ExoTransitionEvent::SubagentIntegrated {
                    remaining_active_children,
                    tracked_diff_nonempty_vs_base,
                }
            }
        ),
        1 => Just(ExoTransitionEvent::MsgSubagentSent),
        1 => Just(ExoTransitionEvent::MsgParentSent),
        1 => Just(ExoTransitionEvent::Escalated),
        2 => Just(ExoTransitionEvent::RespondSubmitted),
        3 => ch_choice.prop_map(|channel| ExoTransitionEvent::ModelVisibleError { channel }),
    ]
    .boxed()
}

fn encode_ascii_bytes(raw: &str) -> Result<PlainBpeTokens, ModelVisibleToolError> {
    PlainBpeTokens::try_new(raw.bytes().map(u32::from).collect()).map_err(|e| {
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
    // and dirty postures (`DirtyUnverified | DirtyCheckFailed`) seal Fork & Respond:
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
    assert!(!legal_syn_t0.contains(ExoChannel::Fork));
    assert!(!legal_syn_t0.contains(ExoChannel::Respond));

    assert_eq!(
        ExoEpisodeState::effort_system_body(TmlReasoningEffort::NONE),
        "Thinking effort level: 0"
    );
    assert_eq!(
        ExoEpisodeState::effort_system_body(TmlReasoningEffort::HIGH),
        "Thinking effort level: 0.9"
    );
    assert_eq!(
        ExoEpisodeState::effort_system_body(TmlReasoningEffort::XHigh099),
        "Thinking effort level: 0.99"
    );
    let framed_eff =
        ExoEpisodeState::frame_effort_system_tokens(TmlReasoningEffort::NONE, encode_ascii_bytes)
            .expect("effort tokens");
    assert_eq!(framed_eff.as_slice()[0], ExoRoleEnvelope::System.token_id());

    let ok_obs = ExoToolOutcome::Ok {
        channel: ExoChannel::Fold,
        rendered_wire_body: "folded 3 turns".to_string(),
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: false,
        verification_passed: false,
        touched_paths: Vec::new(),
    };
    let ok_chunk = ok_obs.format_wire_chunk().expect("ok wire chunk");
    assert_eq!(
        ok_chunk.as_str(),
        "<|message_tool|>fold<|content_text|>folded 3 turns<|end_message|>"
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
    let mut ep_state = ExoEpisodeState {
        epistemic: ExoEpistemicState {
            posture: WorktreePosture::VerifiedDiff,
            turns_elapsed: 3,
            consecutive_check_failures: 2,
            ..ExoEpistemicState::default()
        },
        context_tree: tree,
        effort: TmlReasoningEffort::XHigh099,
        strip_completed_thinking_from_kv: false,
        visit41_deflator_template: Some(deflator_template.clone()),
        clause_token_spans: Vec::new(),
        uncommitted_dirty_paths: Vec::new(),
        dirty_base_rev_short: None,
    };

    let spec = ep_state.open_turn_spec(3).expect("open_turn_spec");
    assert_eq!(spec.orient_bank, CartridgeBank::OrientTrunk);
    assert_eq!(
        spec.role_stance_bank,
        CartridgeBank::ExoRole(ExoRoleStance::Implementer)
    );
    assert!(!spec.strip_completed_thinking_from_kv);
    assert_eq!(spec.visit41_deflator, Some(deflator_template));
    assert!(spec.branches.iter().any(|b| b.channel == ExoChannel::Respond));

    let respond_turn = CompletedRelayTurn::<InklingExoIsaProtocol> {
        mode: ExoChannel::Respond,
        route: ExoChannel::Respond,
        plan: String::new(),
        payload: r#"{"summary":"ok"}"#.to_string(),
        action: ExoIsaTurnAction {
            channel: ExoChannel::Respond,
            plan_section_md: None,
            raw_payload: r#"{"summary":"ok"}"#.to_string(),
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
                thinking_stripped: false,
                call: portia_exo::ExoToolCall::Read(portia_exo::ReadRequest {
                    spans: portia_exo::NonEmptyVec::singleton(portia_exo::LineSpanSpec {
                        path: portia_exo::WorkspaceRelPath::new("a.py").unwrap(),
                        lo: Some(1),
                        hi: Some(5),
                    }),
                }),
                action_wire_text: "{\"path\":\"a.py\"}".to_string(),
                action_tokens: FramedWireTokens::frame_exo_channel_invoke(
                    true,
                    ExoChannel::Read,
                    &act_bpe,
                )
                .seal_end_sampling(),
                action_bank: CartridgeBank::ExoPayload(ExoChannel::Read),
                action_pen: portia_core::PenOwner::PayloadPen,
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

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 64,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn prop_automaton_seals_and_clean_posture_invariants_hold(
        access_mode in prop::sample::select(vec![
            SessionAccessMode::ReadWrite,
            SessionAccessMode::ReadOnly,
        ]),
        actor_role in prop::sample::select(vec![
            ExoActorRole::RootSupervisor,
            ExoActorRole::Subagent,
        ]),
        role_stance in prop::sample::select(ExoRoleStance::ALL.to_vec()),
        events in proptest::collection::vec(arb_transition_event(), 1..=32),
    ) {
        let mut state = ExoEpistemicState {
            access_mode,
            actor_role,
            role_stance,
            ..ExoEpistemicState::default()
        };
        let mut shadow = ShadowEpistemicOracle::from_init(access_mode, actor_role);

        for ev in events {
            let legal = legal_channels(&state);
            prop_assert!(!legal.is_empty());
            prop_assert!(legal.contains(ExoChannel::Read));
            prop_assert!(legal.contains(ExoChannel::Rg));
            prop_assert!(legal.contains(ExoChannel::Escalate));
            prop_assert_eq!(
                legal.contains(ExoChannel::Edit),
                access_mode == SessionAccessMode::ReadWrite
            );
            prop_assert_eq!(legal.contains(ExoChannel::Rewind), shadow.expected_can_rewind());
            prop_assert_eq!(legal.contains(ExoChannel::Fold), shadow.expected_can_fold());
            prop_assert_eq!(legal.contains(ExoChannel::Fork), shadow.expected_can_fork());
            prop_assert_eq!(
                legal.contains(ExoChannel::MsgSubagent),
                shadow.expected_can_msg_subagent()
            );
            prop_assert_eq!(
                legal.contains(ExoChannel::MsgParent),
                shadow.expected_can_msg_parent()
            );
            prop_assert_eq!(legal.contains(ExoChannel::Respond), shadow.expected_can_respond());

            let arm_failures = state.consecutive_check_failures >= 2;
            let branches =
                build_exo_isa_branches(&legal, arm_failures)
                    .expect("build_exo_isa_branches");
            let unique_chs: std::collections::BTreeSet<ExoChannel> =
                branches.iter().map(|b| b.channel).collect();
            prop_assert_eq!(unique_chs.len(), branches.len());
            for b in &branches {
                let expects_gear = matches!(
                    b.channel,
                    ExoChannel::Fork
                        | ExoChannel::Fold
                        | ExoChannel::Rewind
                        | ExoChannel::Commit
                        | ExoChannel::MsgParent
                        | ExoChannel::MsgSubagent
                );
                prop_assert_eq!(b.plan_gear_shift.is_some(), expects_gear);
                if let Some(gear) = &b.plan_gear_shift {
                    prop_assert_eq!(gear.plan_bank, CartridgeBank::ExoPlan(b.channel));
                    prop_assert_eq!(
                        gear.arm_visit41_deflator,
                        arm_failures || b.channel == ExoChannel::Rewind
                    );
                }
                prop_assert_eq!(b.prefill_hud_text.is_some(), b.channel == ExoChannel::Fold);
                if b.channel == ExoChannel::Python {
                    prop_assert!(matches!(b.payload_grammar, GrammarCartridgeSpec::Unconstrained));
                } else {
                    prop_assert!(matches!(b.payload_grammar, GrammarCartridgeSpec::LarkGrammar(_)));
                }
            }

            let pre_posture = state.posture;
            let res = advance(state.clone(), &ev);

            match &ev {
                ExoTransitionEvent::ReadCompleted | ExoTransitionEvent::RgCompleted => {
                    let next = res.expect("Read/Rg always legal");
                    shadow.turns_elapsed += 1;
                    shadow.collapsible_turns += 1;
                    shadow.consecutive_folds = 0;
                    shadow.pending_kv_rollback = false;
                    state = next;
                }
                ExoTransitionEvent::EditApplied {
                    tracked_diff_nonempty_vs_base,
                } => {
                    if shadow.access_mode == SessionAccessMode::ReadOnly {
                        prop_assert!(res.is_err());
                    } else {
                        let next = res.expect("Edit legal in ReadWrite");
                        shadow.posture = if *tracked_diff_nonempty_vs_base {
                            WorktreePosture::DirtyUnverified
                        } else {
                            WorktreePosture::Clean
                        };
                        shadow.turns_elapsed += 1;
                        shadow.mutation_epoch += 1;
                        shadow.collapsible_turns += 1;
                        shadow.consecutive_folds = 0;
                        shadow.pending_kv_rollback = false;
                        state = next;
                    }
                }
                ExoTransitionEvent::BashCompleted {
                    exit_ok,
                    tracked_tree_mutated_during_cmd,
                    tracked_diff_nonempty_vs_base,
                }
                | ExoTransitionEvent::PythonCompleted {
                    exit_ok,
                    tracked_tree_mutated_during_cmd,
                    tracked_diff_nonempty_vs_base,
                } => {
                    if shadow.access_mode == SessionAccessMode::ReadOnly {
                        prop_assert!(res.is_err());
                    } else {
                        let next = res.expect("Bash/Python legal in ReadWrite");
                        shadow.posture = if !*tracked_diff_nonempty_vs_base {
                            WorktreePosture::Clean
                        } else if !*exit_ok {
                            WorktreePosture::DirtyCheckFailed
                        } else if *tracked_tree_mutated_during_cmd {
                            WorktreePosture::DirtyUnverified
                        } else {
                            WorktreePosture::VerifiedDiff
                        };
                        if *exit_ok {
                            shadow.consecutive_check_failures = 0;
                        } else {
                            shadow.consecutive_check_failures += 1;
                        }
                        if *tracked_tree_mutated_during_cmd {
                            shadow.mutation_epoch += 1;
                        }
                        shadow.turns_elapsed += 1;
                        shadow.collapsible_turns += 1;
                        shadow.consecutive_folds = 0;
                        shadow.pending_kv_rollback = false;
                        state = next;
                    }
                }
                ExoTransitionEvent::FoldCompleted {
                    remaining_collapsible_turns,
                } => {
                    if !shadow.expected_can_fold() {
                        prop_assert!(res.is_err());
                    } else {
                        let next = res.expect("Fold legal");
                        shadow.turns_elapsed += 1;
                        shadow.mutation_epoch += 1;
                        shadow.collapsible_turns = *remaining_collapsible_turns;
                        shadow.consecutive_folds += 1;
                        shadow.pending_kv_rollback = true;
                        prop_assert!(!legal_channels(&next).contains(ExoChannel::Fold));
                        state = next;
                    }
                }
                ExoTransitionEvent::CommitSealed {
                    tracked_diff_nonempty_vs_base,
                    sealed_checkpoints_available,
                } => {
                    if shadow.access_mode == SessionAccessMode::ReadOnly
                        || *sealed_checkpoints_available == 0
                    {
                        prop_assert!(res.is_err());
                    } else {
                        let next = res.expect("Commit legal in ReadWrite");
                        shadow.posture = if *tracked_diff_nonempty_vs_base {
                            WorktreePosture::VerifiedDiff
                        } else {
                            WorktreePosture::Clean
                        };
                        shadow.sealed_checkpoints = *sealed_checkpoints_available;
                        shadow.consecutive_check_failures = 0;
                        shadow.turns_elapsed += 1;
                        shadow.mutation_epoch += 1;
                        shadow.collapsible_turns += 1;
                        shadow.consecutive_folds = 0;
                        shadow.pending_kv_rollback = false;
                        state = next;
                    }
                }
                ExoTransitionEvent::RewindRestored {
                    restored_posture,
                    sealed_checkpoints_available,
                    remaining_collapsible_turns,
                } => {
                    let bad_posture = matches!(
                        restored_posture,
                        WorktreePosture::DirtyUnverified
                            | WorktreePosture::DirtyCheckFailed
                            | WorktreePosture::IntegrationUnverified
                    );
                    if !shadow.expected_can_rewind() || bad_posture {
                        prop_assert!(res.is_err());
                    } else {
                        let next = res.expect("Rewind legal");
                        shadow.posture = *restored_posture;
                        shadow.sealed_checkpoints = *sealed_checkpoints_available;
                        shadow.collapsible_turns = *remaining_collapsible_turns;
                        shadow.consecutive_check_failures = 0;
                        shadow.turns_elapsed += 1;
                        shadow.mutation_epoch += 1;
                        shadow.consecutive_folds = 0;
                        shadow.pending_kv_rollback = true;
                        state = next;
                    }
                }
                ExoTransitionEvent::ForkSpawned { spawned_children } => {
                    if !shadow.expected_can_fork() || *spawned_children == 0 {
                        prop_assert!(res.is_err());
                    } else {
                        let next = res.expect("Fork legal in ReadWrite");
                        shadow.active_children += *spawned_children;
                        shadow.turns_elapsed += 1;
                        shadow.mutation_epoch += 1;
                        shadow.collapsible_turns += 1;
                        shadow.consecutive_folds = 0;
                        shadow.pending_kv_rollback = false;
                        state = next;
                    }
                }
                ExoTransitionEvent::SubagentIntegrated {
                    remaining_active_children,
                    tracked_diff_nonempty_vs_base,
                } => {
                    let next = res.expect("SubagentIntegrated");
                    shadow.active_children = *remaining_active_children;
                    if *tracked_diff_nonempty_vs_base {
                        shadow.posture = WorktreePosture::IntegrationUnverified;
                    }
                    shadow.mutation_epoch += 1;
                    shadow.pending_kv_rollback = false;
                    state = next;
                }
                ExoTransitionEvent::MsgSubagentSent => {
                    if !shadow.expected_can_msg_subagent() {
                        prop_assert!(res.is_err());
                    } else {
                        let next = res.expect("MsgSubagent legal");
                        shadow.turns_elapsed += 1;
                        shadow.collapsible_turns += 1;
                        shadow.consecutive_folds = 0;
                        shadow.pending_kv_rollback = false;
                        state = next;
                    }
                }
                ExoTransitionEvent::MsgParentSent => {
                    if !shadow.expected_can_msg_parent() {
                        prop_assert!(res.is_err());
                    } else {
                        let next = res.expect("MsgParent legal");
                        shadow.turns_elapsed += 1;
                        shadow.collapsible_turns += 1;
                        shadow.consecutive_folds = 0;
                        shadow.pending_kv_rollback = false;
                        state = next;
                    }
                }
                ExoTransitionEvent::Escalated => {
                    let next = res.expect("Escalated always legal");
                    shadow.turns_elapsed += 1;
                    shadow.consecutive_folds = 0;
                    shadow.pending_kv_rollback = false;
                    state = next;
                }
                ExoTransitionEvent::RespondSubmitted => {
                    if !shadow.expected_can_respond() {
                        prop_assert!(res.is_err());
                    } else {
                        let next = res.expect("Respond legal");
                        shadow.turns_elapsed += 1;
                        shadow.consecutive_folds = 0;
                        shadow.pending_kv_rollback = false;
                        state = next;
                    }
                }
                ExoTransitionEvent::ModelVisibleError { channel } => {
                    let next = res.expect("ModelVisibleError always recoverable");
                    if pre_posture == WorktreePosture::Clean {
                        prop_assert_eq!(next.posture, WorktreePosture::Clean);
                    }
                    if matches!(
                        channel,
                        ExoChannel::Commit | ExoChannel::Bash | ExoChannel::Python
                    ) {
                        shadow.consecutive_check_failures += 1;
                        if shadow.access_mode == SessionAccessMode::ReadWrite
                            && shadow.posture != WorktreePosture::Clean
                        {
                            shadow.posture = WorktreePosture::DirtyCheckFailed;
                        }
                    }
                    shadow.turns_elapsed += 1;
                    shadow.collapsible_turns += 1;
                    if *channel != ExoChannel::Fold {
                        shadow.consecutive_folds = 0;
                    }
                    shadow.pending_kv_rollback = false;
                    state = next;
                }
            }

            prop_assert_eq!(state.posture, shadow.posture);
            prop_assert_eq!(state.active_children, shadow.active_children);
            prop_assert_eq!(state.turns_elapsed, shadow.turns_elapsed);
            prop_assert_eq!(state.mutation_epoch, shadow.mutation_epoch);
            prop_assert_eq!(state.sealed_checkpoints_available, shadow.sealed_checkpoints);
            prop_assert_eq!(state.collapsible_turns, shadow.collapsible_turns);
            prop_assert_eq!(state.consecutive_folds, shadow.consecutive_folds);
            prop_assert_eq!(
                state.consecutive_check_failures,
                shadow.consecutive_check_failures
            );
            prop_assert_eq!(state.pending_kv_rollback, shadow.pending_kv_rollback);
        }
    }
}
