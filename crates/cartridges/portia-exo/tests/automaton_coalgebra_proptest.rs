//! `portia-exo::automaton` coalgebra stateful property suite (`15`-token ISA & freeform coding):
//! - Freeform Turn-0 coding (`Edit`, `Bash`, `Python`, `Commit`, `Fork` open on Turn 0 with zero
//!   `workspace_observed` nanny locks),
//! - Topological seals (`MsgParent` iff `Subagent`, `MsgSubagent` iff `active_children > 0`,
//!   `Respond` iff `VerifiedDiff && active_children == 0` in `ReadWrite`),
//! - `Visit-41` QR-deflation arming when `consecutive_check_failures >= 2`,
//! - `ExoEpisodeState` `CoalgebraDomainEnv<InklingExoIsaProtocol>` (`open_turn_spec`,
//!   `classify_turn`, `take_pending_snapshot_replay` idempotence, and `0.99` effort conditioning).

use portia_core::exo::ExoChannel;
use portia_core::exo::ExoWireProfile::LegacyJson;
use portia_core::hylo::RoseTree;
use portia_core::{CartridgeBank, ExoRoleStance, GrammarCartridgeSpec};
use portia_exo::{
    advance, build_exo_isa_branches, legal_channels, ContextNode, ExoActorRole, ExoEpisodeState,
    ExoEpistemicState, ExoToolOutcome, ExoTransitionEvent,
    SessionAccessMode, WorktreePosture,
};
use proptest::prelude::*;

#[derive(Debug, Clone)]
struct ShadowEpistemicOracle {
    access_mode: SessionAccessMode,
    actor_role: ExoActorRole,
    has_writable_paths: bool,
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
    fn from_init(
        access_mode: SessionAccessMode,
        actor_role: ExoActorRole,
        has_writable_paths: bool,
    ) -> Self {
        Self {
            access_mode,
            actor_role,
            has_writable_paths,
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

    fn expected_can_edit_or_commit(&self) -> bool {
        self.access_mode == SessionAccessMode::ReadWrite && self.has_writable_paths
    }

    fn expected_can_rewind(&self) -> bool {
        self.expected_can_edit_or_commit()
            && self.turns_elapsed >= 1
            && self.sealed_checkpoints > 0
    }

    fn expected_can_fold(&self) -> bool {
        self.turns_elapsed >= 1 && self.collapsible_turns > 0 && self.consecutive_folds == 0
    }

    fn expected_can_fork(&self) -> bool {
        self.expected_can_edit_or_commit()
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
                if self.active_children != 0 {
                    return false;
                }
                if !self.has_writable_paths && self.actor_role == ExoActorRole::Subagent {
                    self.turns_elapsed >= 1
                } else {
                    self.posture == WorktreePosture::VerifiedDiff
                        || (self.actor_role == ExoActorRole::Subagent
                            && self.has_writable_paths
                            && self.posture == WorktreePosture::Clean
                            && self.turns_elapsed >= 1
                            && self.consecutive_check_failures == 0)
                }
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
        3 => (
            any::<bool>(),
            any::<bool>(),
            proptest::option::of(-1i32..=2),
        )
            .prop_map(
                |(tracked_tree_mutated_during_cmd, tracked_diff_nonempty_vs_base, exit_code)| {
                    ExoTransitionEvent::BashCompleted {
                        tracked_tree_mutated_during_cmd,
                        tracked_diff_nonempty_vs_base,
                        exit_code,
                    }
                },
            ),
        3 => (any::<bool>(), any::<bool>()).prop_map(
            |(tracked_tree_mutated_during_cmd, tracked_diff_nonempty_vs_base)| {
                ExoTransitionEvent::PythonCompleted {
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
        has_writable_paths in any::<bool>(),
        role_stance in prop::sample::select(ExoRoleStance::ALL.to_vec()),
        events in proptest::collection::vec(arb_transition_event(), 1..=32),
    ) {
        let mut state = ExoEpistemicState {
            access_mode,
            actor_role,
            role_stance,
            has_writable_paths,
            ..ExoEpistemicState::default()
        };
        let mut shadow =
            ShadowEpistemicOracle::from_init(access_mode, actor_role, has_writable_paths);

        for ev in events {
            let legal = legal_channels(&state);
            prop_assert!(!legal.is_empty());
            prop_assert!(legal.contains(ExoChannel::Read));
            prop_assert!(legal.contains(ExoChannel::Rg));
            prop_assert!(legal.contains(ExoChannel::Escalate));
            prop_assert_eq!(
                legal.contains(ExoChannel::Edit),
                shadow.expected_can_edit_or_commit()
            );
            prop_assert_eq!(
                legal.contains(ExoChannel::Commit),
                shadow.expected_can_edit_or_commit()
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
                build_exo_isa_branches(&legal, portia_exo::ExoBranchOptions { arm_visit41_deflator: arm_failures, ..Default::default() })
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
                    if !shadow.expected_can_edit_or_commit() {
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
                    tracked_tree_mutated_during_cmd,
                    tracked_diff_nonempty_vs_base,
                    exit_code: _,
                }
                | ExoTransitionEvent::PythonCompleted {
                    tracked_tree_mutated_during_cmd,
                    tracked_diff_nonempty_vs_base,
                } => {
                    if shadow.access_mode == SessionAccessMode::ReadOnly {
                        prop_assert!(res.is_err());
                    } else {
                        let next = res.expect("ordinary command legal in ReadWrite");
                        if *tracked_tree_mutated_during_cmd {
                            shadow.posture = if *tracked_diff_nonempty_vs_base {
                                WorktreePosture::DirtyUnverified
                            } else {
                                WorktreePosture::Clean
                            };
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
                    if !shadow.expected_can_edit_or_commit()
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
                        WorktreePosture::DirtyCheckFailed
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
                    if *channel == ExoChannel::Commit {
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

    #[test]
    fn prop_uncommitted_dirty_paths_sorted_deduped_and_fold_hud_parses(
        ops in proptest::collection::vec(
            (
                0u8..6u8,
                proptest::collection::vec(
                    prop::sample::select(vec![
                        "src/lib.rs",
                        "src/parser.rs",
                        "src/dom/mod.rs",
                        "tests/spec.rs",
                    ]),
                    1..=3,
                ),
                "[0-9a-f]{8,16}",
            ),
            1..=24,
        )
    ) {
        use portia_exo::{
            format_fold_kv_hud, parse_channel_payload, BashRequest, CommitRequest, EditRequest,
            ExoToolCall, FoldRequest, NonEmptyVec, RewindRequest, SingleFileEdit, WorkspaceRelPath,
        };

        let mut ep = ExoEpisodeState::new(
            ExoEpistemicState::default(),
            RoseTree {
                label: ContextNode::RootSession,
                children: Vec::new(),
            },
        );
        let mut shadow_paths: std::collections::BTreeSet<WorkspaceRelPath> =
            std::collections::BTreeSet::new();
        let mut shadow_rev: Option<String> = None;

        for (kind, raw_paths, rev_hex) in ops {
            let paths: Vec<WorkspaceRelPath> = raw_paths
                .iter()
                .map(|p| WorkspaceRelPath::new(*p).expect("valid rel path"))
                .collect();

            match kind {
                0 => {
                    // Mutating Edit
                    let call = ExoToolCall::Edit(EditRequest {
                        edits: NonEmptyVec::singleton(SingleFileEdit {
                            path: paths[0].clone(),
                            old: "x".to_string(),
                            new: "y".to_string(),
                            replace_all: false,
                        }),
                    });
                    let out = ExoToolOutcome::Ok {
                        channel: ExoChannel::Edit,
                        rendered_wire_body: "ok".to_string(),
                        exit_code: None,
                        tracked_tree_mutated: true,
                        tracked_diff_nonempty_vs_base: true,
                        verification_passed: false,
                        touched_paths: paths.clone(),
                    };
                    if shadow_rev.is_none() {
                        shadow_rev = Some(rev_hex.chars().take(8).collect());
                    }
                    for p in &paths {
                        shadow_paths.insert(p.clone());
                    }
                    ep.update_uncommitted_dirty_state(
                        Some(&call),
                        &out,
                        WorktreePosture::DirtyUnverified,
                        Some(&rev_hex),
                    );
                }
                1 => {
                    // Mutating Bash
                    let call = ExoToolCall::Bash(BashRequest {
                        cmd: "touch x".to_string(),
                        timeout_ms: None,
                    });
                    let out = ExoToolOutcome::Ok {
                        channel: ExoChannel::Bash,
                        rendered_wire_body: "ok".to_string(),
                        exit_code: Some(0),
                        tracked_tree_mutated: true,
                        tracked_diff_nonempty_vs_base: true,
                        verification_passed: true,
                        touched_paths: paths.clone(),
                    };
                    if shadow_rev.is_none() {
                        shadow_rev = Some(rev_hex.chars().take(8).collect());
                    }
                    for p in &paths {
                        shadow_paths.insert(p.clone());
                    }
                    ep.update_uncommitted_dirty_state(
                        Some(&call),
                        &out,
                        WorktreePosture::DirtyUnverified,
                        Some(&rev_hex),
                    );
                }
                2 => {
                    // Non-mutating Fold preserves dirty set
                    let call = ExoToolCall::Fold(FoldRequest {
                        script: "ctx.keep_goal().keep_last_turns(0).build()".to_string(),
                    });
                    let out = ExoToolOutcome::Ok {
                        channel: ExoChannel::Fold,
                        rendered_wire_body: "folded".to_string(),
                        exit_code: None,
                        tracked_tree_mutated: false,
                        tracked_diff_nonempty_vs_base: !shadow_paths.is_empty(),
                        verification_passed: false,
                        touched_paths: Vec::new(),
                    };
                    let posture = if shadow_paths.is_empty() {
                        WorktreePosture::Clean
                    } else {
                        WorktreePosture::DirtyUnverified
                    };
                    ep.update_uncommitted_dirty_state(Some(&call), &out, posture, Some(&rev_hex));
                }
                3 => {
                    // Commit clears dirty set
                    let call = ExoToolCall::Commit(CommitRequest {
                        message: "seal".to_string(),
                        verify_cmd: NonEmptyVec::singleton("true".to_string()),
                    });
                    let out = ExoToolOutcome::Ok {
                        channel: ExoChannel::Commit,
                        rendered_wire_body: "sealed".to_string(),
                        exit_code: None,
                        tracked_tree_mutated: false,
                        tracked_diff_nonempty_vs_base: true,
                        verification_passed: true,
                        touched_paths: Vec::new(),
                    };
                    shadow_paths.clear();
                    shadow_rev = None;
                    ep.update_uncommitted_dirty_state(
                        Some(&call),
                        &out,
                        WorktreePosture::VerifiedDiff,
                        Some(&rev_hex),
                    );
                }
                4 => {
                    // Rewind clears dirty set
                    let call = ExoToolCall::Rewind(RewindRequest {
                        to_turn: portia_exo::TurnId(0),
                        lesson: "rewind".to_string(),
                    });
                    let out = ExoToolOutcome::Ok {
                        channel: ExoChannel::Rewind,
                        rendered_wire_body: "rewound".to_string(),
                        exit_code: None,
                        tracked_tree_mutated: true,
                        tracked_diff_nonempty_vs_base: true,
                        verification_passed: true,
                        touched_paths: Vec::new(),
                    };
                    shadow_paths.clear();
                    shadow_rev = None;
                    ep.update_uncommitted_dirty_state(
                        Some(&call),
                        &out,
                        WorktreePosture::VerifiedDiff,
                        Some(&rev_hex),
                    );
                }
                _ => {
                    // Clean posture clears dirty set
                    let out = ExoToolOutcome::Ok {
                        channel: ExoChannel::Bash,
                        rendered_wire_body: "clean".to_string(),
                        exit_code: Some(0),
                        tracked_tree_mutated: true,
                        tracked_diff_nonempty_vs_base: false,
                        verification_passed: true,
                        touched_paths: Vec::new(),
                    };
                    shadow_paths.clear();
                    shadow_rev = None;
                    ep.update_uncommitted_dirty_state(
                        None,
                        &out,
                        WorktreePosture::Clean,
                        Some(&rev_hex),
                    );
                }
            }

            let expected_vec: Vec<WorkspaceRelPath> = shadow_paths.iter().cloned().collect();
            prop_assert_eq!(&ep.uncommitted_dirty_paths, &expected_vec);
            prop_assert_eq!(&ep.dirty_base_rev_short, &shadow_rev);

            let hud = format_fold_kv_hud(portia_exo::FoldHudTelemetry {
                context_tree: Some(&ep.context_tree),
                turns_elapsed: 1,
                collapsible_turns: 1,
                uncommitted_dirty_paths: &ep.uncommitted_dirty_paths,
                dirty_base_rev_short: ep.dirty_base_rev_short.as_deref(),
                ..Default::default()
            });
            prop_assert_eq!(hud.contains("dirty@"), !expected_vec.is_empty());
            let payload_with_hud =
                format!("{hud}ctx.keep_goal().h2(\"S\", \"ok\").keep_last_turns(0).build()");
            prop_assert!(parse_channel_payload(LegacyJson, ExoChannel::Fold, &payload_with_hud).is_ok());
        }
    }
}
