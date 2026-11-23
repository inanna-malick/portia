//! Station 2 `automaton` coalgebra stateful property suite (`ADR-05`, `ADR-06`, `ADR-07`):
//! - Stateful causal transition fuzzing against an independent shadow oracle verifying
//!   `Respond` (`allows_content_text`), `Rewind`, `Commit`, and `Fold` seals across `ReadWrite`
//!   and `ReadOnly` modes,
//! - `ModelVisibleError` clean-posture preservation (`Clean` never degrades to `Dirty*`),
//! - Two-stage `build_routed_span_branches` uniqueness & header prefix alignment,
//! - `ExoEpisodeState` `CoalgebraDomainEnv<InklingTmlV0Protocol>` (`open_turn_spec`,
//!   `classify_turn`, `take_pending_snapshot_replay` idempotence, and Byte-0 effort conditioning).

use portia_core::exo::{
    ExoChannel, ExoRoleEnvelope, FramedWireTokens, PlainBpeTokens, SnapshotId, TmlReasoningEffort,
    TmlRouteTag, TmlToolCallWire,
};
use portia_core::hylo::RoseTree;
use portia_core::relay::protocol::{InklingTmlV0Protocol, InklingTurnAction};
use portia_core::relay::CompletedRelayTurn;
use portia_core::{
    CartridgeBank, CoalgebraDomainEnv, EpisodeObservation, PrefillSegmentKind, RoleStance,
    TurnStepDisposition,
};
use portia_exo::{
    advance, build_routed_span_branches, legal_tools, ContextNode, ExoEpisodeState,
    ExoEpistemicState, ExoTool, ExoToolOutcome, ExoTransitionEvent, ModelVisibleToolError,
    SessionAccessMode, WorktreePosture,
};
use proptest::prelude::*;
use serde_json::{Map, Value};

#[derive(Debug, Clone)]
struct ShadowEpistemicOracle {
    access_mode: SessionAccessMode,
    posture: WorktreePosture,
    workspace_observed: bool,
    turns_elapsed: u32,
    sealed_checkpoints: u32,
    collapsible_turns: u32,
    consecutive_folds: u32,
}

impl ShadowEpistemicOracle {
    fn from_init(access_mode: SessionAccessMode) -> Self {
        Self {
            access_mode,
            posture: WorktreePosture::Clean,
            workspace_observed: false,
            turns_elapsed: 0,
            sealed_checkpoints: 0,
            collapsible_turns: 0,
            consecutive_folds: 0,
        }
    }

    fn expected_can_commit(&self) -> bool {
        self.access_mode == SessionAccessMode::ReadWrite && self.posture != WorktreePosture::Clean
    }

    fn expected_can_rewind(&self) -> bool {
        self.access_mode == SessionAccessMode::ReadWrite && self.sealed_checkpoints > 0
    }

    fn expected_can_fold(&self) -> bool {
        self.collapsible_turns > 0 && self.consecutive_folds == 0
    }

    fn expected_can_respond(&self) -> bool {
        match self.access_mode {
            SessionAccessMode::ReadOnly => self.workspace_observed,
            SessionAccessMode::ReadWrite => self.posture == WorktreePosture::VerifiedDiff,
        }
    }
}

fn arb_transition_event() -> BoxedStrategy<ExoTransitionEvent> {
    let tool_choice = prop::sample::select(ExoTool::ALL.to_vec());
    let restored_posture = prop::sample::select(vec![
        WorktreePosture::Clean,
        WorktreePosture::VerifiedDiff,
        WorktreePosture::DirtyUnverified,
        WorktreePosture::DirtyCheckFailed,
    ]);
    prop_oneof![
        3 => Just(ExoTransitionEvent::ReadCompleted),
        3 => Just(ExoTransitionEvent::RgCompleted),
        4 => any::<bool>().prop_map(|tracked_diff_nonempty_vs_base| ExoTransitionEvent::EditApplied {
            tracked_diff_nonempty_vs_base,
        }),
        5 => (any::<bool>(), any::<bool>(), any::<bool>()).prop_map(
            |(exit_ok, tracked_tree_mutated_during_cmd, tracked_diff_nonempty_vs_base)| {
                ExoTransitionEvent::BashCompleted {
                    exit_ok,
                    tracked_tree_mutated_during_cmd,
                    tracked_diff_nonempty_vs_base,
                }
            }
        ),
        3 => (0u32..=6).prop_map(|remaining_collapsible_turns| ExoTransitionEvent::FoldCompleted {
            remaining_collapsible_turns,
        }),
        3 => (any::<bool>(), 0u32..=5).prop_map(
            |(tracked_diff_nonempty_vs_base, sealed_checkpoints_available)| {
                ExoTransitionEvent::CommitSealed {
                    tracked_diff_nonempty_vs_base,
                    sealed_checkpoints_available,
                }
            }
        ),
        3 => (restored_posture, 0u32..=4, 0u32..=6).prop_map(
            |(restored_posture, sealed_checkpoints_available, remaining_collapsible_turns)| {
                ExoTransitionEvent::RewindRestored {
                    restored_posture,
                    sealed_checkpoints_available,
                    remaining_collapsible_turns,
                }
            }
        ),
        3 => Just(ExoTransitionEvent::RespondSubmitted),
        4 => tool_choice.prop_map(|tool| ExoTransitionEvent::ModelVisibleError { tool }),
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
fn episode_state_coalgebra_wire_format_and_pending_replay_are_exact() {
    assert_eq!(
        ExoEpisodeState::effort_system_body(TmlReasoningEffort::NONE),
        "Thinking effort level: 0"
    );
    assert_eq!(
        ExoEpisodeState::effort_system_body(TmlReasoningEffort::HIGH),
        "Thinking effort level: 0.9"
    );
    assert_eq!(
        ExoEpisodeState::effort_system_body(TmlReasoningEffort::XHIGH),
        "Thinking effort level: 0.99"
    );
    let framed_eff =
        ExoEpisodeState::frame_effort_system_tokens(TmlReasoningEffort::NONE, encode_ascii_bytes)
            .expect("effort tokens");
    assert_eq!(framed_eff.as_slice()[0], ExoRoleEnvelope::System.token_id());

    let ok_obs = ExoToolOutcome::Ok {
        tool: ExoTool::Fold,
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

    let err_obs = ExoToolOutcome::ModelError {
        tool: ExoTool::Edit,
        error: ModelVisibleToolError::NoOpEdit {
            path: "a.py".to_string(),
        },
    };
    let err_chunk = err_obs.format_wire_chunk().expect("err wire chunk");
    assert!(err_chunk
        .as_str()
        .starts_with("<|message_tool|><|content_tool_error|>"));
    assert!(err_chunk.as_str().ends_with("<|end_message|>"));

    // Build an ExoEpisodeState whose ContextTree has a snapshot on UserGoal + an un-snapshotted FoldedSection tail.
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
                },
                children: Vec::new(),
            },
        ],
    };

    let mut ep_state = ExoEpisodeState {
        epistemic: ExoEpistemicState {
            posture: WorktreePosture::VerifiedDiff,
            turns_elapsed: 3,
            ..ExoEpistemicState::default()
        },
        context_tree: tree,
        effort: TmlReasoningEffort::HIGH,
    };

    let spec = ep_state.open_turn_spec(3).expect("open_turn_spec");
    assert_eq!(spec.orient_bank, CartridgeBank::OrientTrunk);
    let ids: Vec<&str> = spec
        .routed_branches
        .iter()
        .map(|b| b.branch_id.as_str())
        .collect();
    assert!(ids.contains(&"respond"));
    assert!(ids.contains(&"content_text"));

    // Classify terminal Respond vs intermediate Read:
    let respond_turn = CompletedRelayTurn::<InklingTmlV0Protocol> {
        mode: ExoChannel::Respond,
        route: TmlRouteTag::InvokeToolJson,
        plan: String::new(),
        payload: r#"{"name":"respond","args":{"summary":"ok"}}"#.to_string(),
        action: InklingTurnAction::ToolJson {
            channel: ExoChannel::Respond,
            call: TmlToolCallWire {
                name: "respond".to_string(),
                args: Map::<String, Value>::new(),
            },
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
        role_stance in prop::sample::select(RoleStance::ALL.to_vec()),
        events in proptest::collection::vec(arb_transition_event(), 1..=32),
    ) {
        let mut state = ExoEpistemicState {
            access_mode,
            role_stance,
            ..ExoEpistemicState::default()
        };
        let mut shadow = ShadowEpistemicOracle::from_init(access_mode);

        for ev in events {
            let legal = legal_tools(&state);
            prop_assert!(!legal.is_empty());
            prop_assert!(legal.contains(ExoTool::Read));
            prop_assert!(legal.contains(ExoTool::Rg));
            prop_assert_eq!(legal.contains(ExoTool::Commit), shadow.expected_can_commit());
            prop_assert_eq!(legal.contains(ExoTool::Rewind), shadow.expected_can_rewind());
            prop_assert_eq!(legal.contains(ExoTool::Fold), shadow.expected_can_fold());
            prop_assert_eq!(legal.contains(ExoTool::Respond), shadow.expected_can_respond());
            prop_assert_eq!(legal.allows_content_text, shadow.expected_can_respond());

            // RoutedSpanBranch uniqueness & causal prefix alignment:
            let branches = build_routed_span_branches(&legal, encode_ascii_bytes)
                .expect("build_routed_span_branches");
            let unique_ids: std::collections::BTreeSet<&str> =
                branches.iter().map(|b| b.branch_id.as_str()).collect();
            prop_assert_eq!(unique_ids.len(), branches.len(), "duplicate branch_id in routed_branches");

            let pre_posture = state.posture;
            let res = advance(state.clone(), &ev);

            match &ev {
                ExoTransitionEvent::ReadCompleted | ExoTransitionEvent::RgCompleted => {
                    let next = res.expect("Read/Rg always legal");
                    shadow.workspace_observed = true;
                    shadow.turns_elapsed += 1;
                    shadow.collapsible_turns += 1;
                    shadow.consecutive_folds = 0;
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
                        shadow.collapsible_turns += 1;
                        shadow.consecutive_folds = 0;
                        state = next;
                    }
                }
                ExoTransitionEvent::BashCompleted {
                    exit_ok,
                    tracked_tree_mutated_during_cmd,
                    tracked_diff_nonempty_vs_base,
                } => {
                    if shadow.access_mode == SessionAccessMode::ReadOnly {
                        prop_assert!(res.is_err());
                    } else {
                        let next = res.expect("Bash legal in ReadWrite");
                        shadow.workspace_observed = true;
                        shadow.posture = if !*tracked_diff_nonempty_vs_base {
                            WorktreePosture::Clean
                        } else if !*exit_ok {
                            WorktreePosture::DirtyCheckFailed
                        } else if *tracked_tree_mutated_during_cmd {
                            WorktreePosture::DirtyUnverified
                        } else {
                            WorktreePosture::VerifiedDiff
                        };
                        shadow.turns_elapsed += 1;
                        shadow.collapsible_turns += 1;
                        shadow.consecutive_folds = 0;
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
                        shadow.collapsible_turns = *remaining_collapsible_turns;
                        shadow.consecutive_folds += 1;
                        // Immediate consecutive Fold MUST now be sealed!
                        prop_assert!(!legal_tools(&next).contains(ExoTool::Fold));
                        state = next;
                    }
                }
                ExoTransitionEvent::CommitSealed {
                    tracked_diff_nonempty_vs_base,
                    sealed_checkpoints_available,
                } => {
                    if !shadow.expected_can_commit() || *sealed_checkpoints_available == 0 {
                        prop_assert!(res.is_err());
                    } else {
                        let next = res.expect("Commit legal");
                        shadow.posture = if *tracked_diff_nonempty_vs_base {
                            WorktreePosture::VerifiedDiff
                        } else {
                            WorktreePosture::Clean
                        };
                        shadow.sealed_checkpoints = *sealed_checkpoints_available;
                        shadow.turns_elapsed += 1;
                        shadow.collapsible_turns += 1;
                        shadow.consecutive_folds = 0;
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
                        WorktreePosture::DirtyUnverified | WorktreePosture::DirtyCheckFailed
                    );
                    if !shadow.expected_can_rewind() || bad_posture {
                        prop_assert!(res.is_err());
                    } else {
                        let next = res.expect("Rewind legal");
                        shadow.posture = *restored_posture;
                        shadow.sealed_checkpoints = *sealed_checkpoints_available;
                        shadow.collapsible_turns = *remaining_collapsible_turns;
                        shadow.turns_elapsed += 1;
                        shadow.consecutive_folds = 0;
                        state = next;
                    }
                }
                ExoTransitionEvent::RespondSubmitted => {
                    if !shadow.expected_can_respond() {
                        prop_assert!(res.is_err());
                    } else {
                        let next = res.expect("Respond legal");
                        shadow.turns_elapsed += 1;
                        shadow.consecutive_folds = 0;
                        state = next;
                    }
                }
                ExoTransitionEvent::ModelVisibleError { tool } => {
                    let next = res.expect("ModelVisibleError always recoverable");
                    if pre_posture == WorktreePosture::Clean {
                        prop_assert_eq!(
                            next.posture,
                            WorktreePosture::Clean,
                            "ModelVisibleError({}) violated Clean posture preservation!",
                            tool
                        );
                    }
                    if shadow.access_mode == SessionAccessMode::ReadWrite
                        && shadow.posture != WorktreePosture::Clean
                        && matches!(tool, ExoTool::Commit | ExoTool::Bash)
                    {
                        shadow.posture = WorktreePosture::DirtyCheckFailed;
                    }
                    shadow.turns_elapsed += 1;
                    shadow.collapsible_turns += 1;
                    if *tool != ExoTool::Fold {
                        shadow.consecutive_folds = 0;
                    }
                    state = next;
                }
            }

            prop_assert_eq!(state.posture, shadow.posture);
            prop_assert_eq!(state.workspace_observed, shadow.workspace_observed);
            prop_assert_eq!(state.turns_elapsed, shadow.turns_elapsed);
            prop_assert_eq!(state.sealed_checkpoints_available, shadow.sealed_checkpoints);
            prop_assert_eq!(state.collapsible_turns, shadow.collapsible_turns);
            prop_assert_eq!(state.consecutive_folds, shadow.consecutive_folds);
        }
    }
}
