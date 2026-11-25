//! Pure prompt-free (`∀prompt` Free Theorem) freeform `legal_channels` & `advance` coalgebra
//! equations (`0` I/O, `user_prompt` structurally absent, `0` Turn-0 `Edit` nanny locks).

use super::{
    ContextPressure, ExoActorRole, ExoEpistemicState, ExoTransitionEvent, LegalExoChannelSet,
    SessionAccessMode, WorktreePosture,
};
use crate::error::HarnessInternalError;
use crate::types::{
    is_explicit_bash_verification_cmd, is_explicit_python_verification_source, ExoToolCall,
    ExoToolOutcome,
};
use portia_core::exo::ExoChannel;

/// Compute the admissible [`ExoChannel`] opcodes for `state`:
/// - Freeform coding in `ReadWrite`: `Read, Rg, Bash, Python, Escalate` (plus `Edit, Commit` and
///   non-dirty `Fork` when `state.has_writable_paths`) are open from Turn 0 (`0` `workspace_observed`
///   nanny locks),
/// - Seals `Edit, Commit, Rewind, Fork` when `!state.has_writable_paths` (e.g. a 0-owned-path `Reviewer`)
///   or `ReadOnly`, and seals `Fork` when `state.posture.is_dirty()`,
/// - Seals `Fold` when `turns_elapsed == 0 || collapsible_turns == 0 || consecutive_folds >= 1`,
/// - Seals `Rewind` when `turns_elapsed == 0 || sealed_checkpoints_available == 0` (or `!has_writable_paths`),
/// - Seals `MsgSubagent` when `active_children == 0`,
/// - Seals `MsgParent` when `actor_role != Subagent`,
/// - Allows `Respond` (when `active_children == 0`):
///   * in `ReadOnly`: immediately,
///   * in `ReadWrite` for a 0-write-lease `Subagent` (`!has_writable_paths`): once `turns_elapsed >= 1`
///     regardless of `DirtyUnverified` / `DirtyCheckFailed` so `Reviewer`s can report failing tests,
///   * in `ReadWrite` for a writable `Subagent`: at `VerifiedDiff`, OR at `Clean` once
///     `turns_elapsed >= 1 && consecutive_check_failures == 0`,
///   * in `ReadWrite` for `RootSupervisor`: strictly at `VerifiedDiff`.
#[must_use]
pub fn legal_channels(state: &ExoEpistemicState) -> LegalExoChannelSet {
    let can_fold =
        state.turns_elapsed >= 1 && state.collapsible_turns > 0 && state.consecutive_folds == 0;
    let can_rewind = state.access_mode == SessionAccessMode::ReadWrite
        && state.has_writable_paths
        && state.turns_elapsed >= 1
        && state.sealed_checkpoints_available > 0
        && !state.has_suspended_children;

    if state.context_pressure == ContextPressure::HardFoldRequired && can_fold {
        let mut hard_channels = Vec::with_capacity(6);
        hard_channels.push(ExoChannel::Fold);
        hard_channels.push(ExoChannel::Escalate);
        if can_rewind {
            hard_channels.push(ExoChannel::Rewind);
        }
        if state.can_respond_cleanly() {
            hard_channels.push(ExoChannel::Respond);
        }
        if state.actor_role == ExoActorRole::Subagent {
            hard_channels.push(ExoChannel::MsgParent);
        }
        if state.has_suspended_children {
            hard_channels.push(ExoChannel::MsgSubagent);
        }
        return LegalExoChannelSet::new(hard_channels);
    }

    let mut channels = Vec::with_capacity(13);
    channels.push(ExoChannel::Read);
    channels.push(ExoChannel::Rg);
    channels.push(ExoChannel::Escalate);

    if can_fold {
        channels.push(ExoChannel::Fold);
    }
    if state.active_children > 0 {
        channels.push(ExoChannel::MsgSubagent);
    }
    if state.actor_role == ExoActorRole::Subagent {
        channels.push(ExoChannel::MsgParent);
    }

    match state.access_mode {
        SessionAccessMode::ReadOnly => {
            if state.can_respond_cleanly() {
                channels.push(ExoChannel::Respond);
            }
        }
        SessionAccessMode::ReadWrite => {
            channels.push(ExoChannel::Bash);
            channels.push(ExoChannel::Python);
            if state.has_writable_paths {
                channels.push(ExoChannel::Edit);
                channels.push(ExoChannel::Commit);
                if !state.has_suspended_children {
                    channels.push(ExoChannel::Fork);
                }
                if can_rewind {
                    channels.push(ExoChannel::Rewind);
                }
            }
            if state.can_respond_cleanly() {
                channels.push(ExoChannel::Respond);
            }
        }
    }

    LegalExoChannelSet::new(channels)
}

fn apply_shell_or_python_completion(
    mut state: ExoEpistemicState,
    channel: ExoChannel,
    is_verification_cmd: bool,
    exit_ok: bool,
    tracked_tree_mutated_during_cmd: bool,
    tracked_diff_nonempty_vs_base: bool,
) -> Result<ExoEpistemicState, HarnessInternalError> {
    let legal = legal_channels(&state);
    if !legal.contains(channel) {
        return Err(HarnessInternalError::InvalidStateTransition {
            detail: format!(
                "{channel} completion rejected in access_mode={:?}",
                state.access_mode
            ),
        });
    }
    if !tracked_diff_nonempty_vs_base {
        state.posture = WorktreePosture::Clean;
        if is_verification_cmd {
            if exit_ok {
                state.consecutive_check_failures = 0;
            } else {
                state.consecutive_check_failures =
                    state.consecutive_check_failures.saturating_add(1);
            }
        }
    } else if tracked_tree_mutated_during_cmd {
        if is_verification_cmd {
            state.posture = if exit_ok {
                WorktreePosture::DirtyUnverified
            } else {
                WorktreePosture::DirtyCheckFailed
            };
            if exit_ok {
                state.consecutive_check_failures = 0;
            } else {
                state.consecutive_check_failures =
                    state.consecutive_check_failures.saturating_add(1);
            }
        } else {
            state.posture = WorktreePosture::DirtyUnverified;
        }
    } else if is_verification_cmd {
        state.posture = if exit_ok {
            WorktreePosture::VerifiedDiff
        } else {
            WorktreePosture::DirtyCheckFailed
        };
        if exit_ok {
            state.consecutive_check_failures = 0;
        } else {
            state.consecutive_check_failures = state.consecutive_check_failures.saturating_add(1);
        }
    } else if state.posture == WorktreePosture::Clean {
        state.posture = WorktreePosture::DirtyUnverified;
    }

    if tracked_tree_mutated_during_cmd {
        state.mutation_epoch = state.mutation_epoch.saturating_add(1);
    }
    state.turns_elapsed = state.turns_elapsed.saturating_add(1);
    state.collapsible_turns = state.collapsible_turns.saturating_add(1);
    state.consecutive_folds = 0;
    state.pending_kv_rollback = false;
    Ok(state)
}

/// Pure causal state transition advancing `state` across `event`.
pub fn advance(
    mut state: ExoEpistemicState,
    event: &ExoTransitionEvent,
) -> Result<ExoEpistemicState, HarnessInternalError> {
    let legal = legal_channels(&state);

    match event {
        ExoTransitionEvent::ReadCompleted | ExoTransitionEvent::RgCompleted => {
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.collapsible_turns = state.collapsible_turns.saturating_add(1);
            state.consecutive_folds = 0;
            state.pending_kv_rollback = false;
            Ok(state)
        }
        ExoTransitionEvent::EditApplied {
            tracked_diff_nonempty_vs_base,
        } => {
            if !legal.contains(ExoChannel::Edit) {
                return Err(HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "EditApplied rejected in access_mode={:?}",
                        state.access_mode
                    ),
                });
            }
            state.posture = if *tracked_diff_nonempty_vs_base {
                WorktreePosture::DirtyUnverified
            } else {
                WorktreePosture::Clean
            };
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.mutation_epoch = state.mutation_epoch.saturating_add(1);
            state.collapsible_turns = state.collapsible_turns.saturating_add(1);
            state.consecutive_folds = 0;
            state.pending_kv_rollback = false;
            Ok(state)
        }
        ExoTransitionEvent::BashCompleted {
            exit_ok,
            tracked_tree_mutated_during_cmd,
            tracked_diff_nonempty_vs_base,
        } => apply_shell_or_python_completion(
            state,
            ExoChannel::Bash,
            true,
            *exit_ok,
            *tracked_tree_mutated_during_cmd,
            *tracked_diff_nonempty_vs_base,
        ),
        ExoTransitionEvent::ExploratoryBashCompleted {
            exit_ok,
            tracked_tree_mutated_during_cmd,
            tracked_diff_nonempty_vs_base,
        } => apply_shell_or_python_completion(
            state,
            ExoChannel::Bash,
            false,
            *exit_ok,
            *tracked_tree_mutated_during_cmd,
            *tracked_diff_nonempty_vs_base,
        ),
        ExoTransitionEvent::PythonCompleted {
            exit_ok,
            tracked_tree_mutated_during_cmd,
            tracked_diff_nonempty_vs_base,
        } => apply_shell_or_python_completion(
            state,
            ExoChannel::Python,
            true,
            *exit_ok,
            *tracked_tree_mutated_during_cmd,
            *tracked_diff_nonempty_vs_base,
        ),
        ExoTransitionEvent::ExploratoryPythonCompleted {
            exit_ok,
            tracked_tree_mutated_during_cmd,
            tracked_diff_nonempty_vs_base,
        } => apply_shell_or_python_completion(
            state,
            ExoChannel::Python,
            false,
            *exit_ok,
            *tracked_tree_mutated_during_cmd,
            *tracked_diff_nonempty_vs_base,
        ),
        ExoTransitionEvent::FoldCompleted {
            remaining_collapsible_turns,
        } => {
            if !legal.contains(ExoChannel::Fold) {
                return Err(HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "FoldCompleted rejected when turns_elapsed={} collapsible_turns={} consecutive_folds={}",
                        state.turns_elapsed, state.collapsible_turns, state.consecutive_folds
                    ),
                });
            }
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.mutation_epoch = state.mutation_epoch.saturating_add(1);
            state.collapsible_turns = *remaining_collapsible_turns;
            state.consecutive_folds = state.consecutive_folds.saturating_add(1);
            state.context_pressure = ContextPressure::Normal;
            state.pending_kv_rollback = true;
            Ok(state)
        }
        ExoTransitionEvent::CommitSealed {
            tracked_diff_nonempty_vs_base,
            sealed_checkpoints_available,
        } => {
            if !legal.contains(ExoChannel::Commit) {
                return Err(HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "CommitSealed rejected when access_mode={:?} posture={:?}",
                        state.access_mode, state.posture
                    ),
                });
            }
            if *sealed_checkpoints_available == 0 {
                return Err(HarnessInternalError::InvalidStateTransition {
                    detail: "CommitSealed requires sealed_checkpoints_available >= 1".to_string(),
                });
            }
            state.posture = if *tracked_diff_nonempty_vs_base {
                WorktreePosture::VerifiedDiff
            } else {
                WorktreePosture::Clean
            };
            state.sealed_checkpoints_available = *sealed_checkpoints_available;
            state.consecutive_check_failures = 0;
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.mutation_epoch = state.mutation_epoch.saturating_add(1);
            state.collapsible_turns = state.collapsible_turns.saturating_add(1);
            state.consecutive_folds = 0;
            state.pending_kv_rollback = false;
            Ok(state)
        }
        ExoTransitionEvent::RewindRestored {
            restored_posture,
            sealed_checkpoints_available,
            remaining_collapsible_turns,
        } => {
            if !legal.contains(ExoChannel::Rewind) {
                return Err(HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "RewindRestored rejected when access_mode={:?} turns_elapsed={} sealed_checkpoints_available={}",
                        state.access_mode, state.turns_elapsed, state.sealed_checkpoints_available
                    ),
                });
            }
            if matches!(
                restored_posture,
                WorktreePosture::DirtyUnverified
                    | WorktreePosture::DirtyCheckFailed
                    | WorktreePosture::IntegrationUnverified
            ) {
                return Err(HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "RewindRestored cannot restore unverified posture {restored_posture:?} from a sealed checkpoint"
                    ),
                });
            }
            state.posture = *restored_posture;
            state.sealed_checkpoints_available = *sealed_checkpoints_available;
            state.collapsible_turns = *remaining_collapsible_turns;
            state.consecutive_check_failures = 0;
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.mutation_epoch = state.mutation_epoch.saturating_add(1);
            state.consecutive_folds = 0;
            state.context_pressure = ContextPressure::Normal;
            state.pending_kv_rollback = true;
            Ok(state)
        }
        ExoTransitionEvent::ForkSpawned { spawned_children } => {
            if !legal.contains(ExoChannel::Fork) || *spawned_children == 0 {
                return Err(HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "ForkSpawned({spawned_children}) rejected in access_mode={:?} posture={:?}",
                        state.access_mode, state.posture
                    ),
                });
            }
            state.active_children = state.active_children.saturating_add(*spawned_children);
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.mutation_epoch = state.mutation_epoch.saturating_add(1);
            state.collapsible_turns = state.collapsible_turns.saturating_add(1);
            state.consecutive_folds = 0;
            state.pending_kv_rollback = false;
            Ok(state)
        }
        ExoTransitionEvent::SubagentIntegrated {
            remaining_active_children,
            tracked_diff_nonempty_vs_base,
        } => {
            state.active_children = *remaining_active_children;
            if *tracked_diff_nonempty_vs_base {
                state.posture = WorktreePosture::IntegrationUnverified;
            }
            state.mutation_epoch = state.mutation_epoch.saturating_add(1);
            state.pending_kv_rollback = false;
            Ok(state)
        }
        ExoTransitionEvent::MsgSubagentSent => {
            if !legal.contains(ExoChannel::MsgSubagent) {
                return Err(HarnessInternalError::InvalidStateTransition {
                    detail: "MsgSubagentSent rejected when active_children == 0".to_string(),
                });
            }
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.collapsible_turns = state.collapsible_turns.saturating_add(1);
            state.consecutive_folds = 0;
            state.pending_kv_rollback = false;
            Ok(state)
        }
        ExoTransitionEvent::MsgParentSent => {
            if !legal.contains(ExoChannel::MsgParent) {
                return Err(HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "MsgParentSent rejected when actor_role={:?}",
                        state.actor_role
                    ),
                });
            }
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.collapsible_turns = state.collapsible_turns.saturating_add(1);
            state.consecutive_folds = 0;
            state.pending_kv_rollback = false;
            Ok(state)
        }
        ExoTransitionEvent::Escalated => {
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.consecutive_folds = 0;
            state.pending_kv_rollback = false;
            Ok(state)
        }
        ExoTransitionEvent::RespondSubmitted => {
            if !legal.contains(ExoChannel::Respond) {
                return Err(HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "RespondSubmitted rejected when access_mode={:?} posture={:?} active_children={}",
                        state.access_mode, state.posture, state.active_children
                    ),
                });
            }
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.consecutive_folds = 0;
            state.pending_kv_rollback = false;
            Ok(state)
        }
        ExoTransitionEvent::ModelVisibleError { channel } => {
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.collapsible_turns = state.collapsible_turns.saturating_add(1);
            if *channel != ExoChannel::Fold {
                state.consecutive_folds = 0;
            }
            state.pending_kv_rollback = false;
            if matches!(
                channel,
                ExoChannel::Commit | ExoChannel::Bash | ExoChannel::Python
            ) {
                state.consecutive_check_failures =
                    state.consecutive_check_failures.saturating_add(1);
            }
            // Clean-posture preservation: `Clean` (and `ReadOnly`) never transitions to `Dirty*` on error.
            if state.access_mode == SessionAccessMode::ReadWrite
                && state.posture != WorktreePosture::Clean
                && matches!(
                    channel,
                    ExoChannel::Commit | ExoChannel::Bash | ExoChannel::Python
                )
            {
                state.posture = WorktreePosture::DirtyCheckFailed;
            }
            Ok(state)
        }
    }
}

/// Convert a parsed [`ExoToolCall`] (or `None` when payload parsing bounced) and its execution
/// [`ExoToolOutcome`] into the canonical [`ExoTransitionEvent`], gating `Bash` and `Python`
/// strictly behind [`is_explicit_bash_verification_cmd`] and
/// [`is_explicit_python_verification_source`].
#[must_use]
pub fn outcome_to_transition_event(
    call: Option<&ExoToolCall>,
    outcome: &ExoToolOutcome,
    sealed_checkpoints: u32,
    collapsible_turns: u32,
) -> ExoTransitionEvent {
    match (call, outcome) {
        (_, ExoToolOutcome::ModelError { channel: ch, .. }) => {
            ExoTransitionEvent::ModelVisibleError { channel: *ch }
        }
        (None, ExoToolOutcome::Ok { channel: ch, .. }) => {
            ExoTransitionEvent::ModelVisibleError { channel: *ch }
        }
        (
            Some(parsed_call),
            ExoToolOutcome::Ok {
                tracked_tree_mutated,
                tracked_diff_nonempty_vs_base,
                verification_passed,
                ..
            },
        ) => match parsed_call {
            ExoToolCall::Read(_) => ExoTransitionEvent::ReadCompleted,
            ExoToolCall::Rg(_) => ExoTransitionEvent::RgCompleted,
            ExoToolCall::Edit(_) => ExoTransitionEvent::EditApplied {
                tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
            },
            ExoToolCall::Bash(req) => {
                if is_explicit_bash_verification_cmd(&req.cmd) {
                    ExoTransitionEvent::BashCompleted {
                        exit_ok: outcome.command_succeeded(),
                        tracked_tree_mutated_during_cmd: *tracked_tree_mutated,
                        tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
                    }
                } else {
                    ExoTransitionEvent::ExploratoryBashCompleted {
                        exit_ok: outcome.command_succeeded(),
                        tracked_tree_mutated_during_cmd: *tracked_tree_mutated,
                        tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
                    }
                }
            }
            ExoToolCall::Python(req) => {
                if is_explicit_python_verification_source(&req.source) {
                    ExoTransitionEvent::PythonCompleted {
                        exit_ok: outcome.command_succeeded(),
                        tracked_tree_mutated_during_cmd: *tracked_tree_mutated,
                        tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
                    }
                } else {
                    ExoTransitionEvent::ExploratoryPythonCompleted {
                        exit_ok: outcome.command_succeeded(),
                        tracked_tree_mutated_during_cmd: *tracked_tree_mutated,
                        tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
                    }
                }
            }
            ExoToolCall::Fold(_) => ExoTransitionEvent::FoldCompleted {
                remaining_collapsible_turns: collapsible_turns,
            },
            ExoToolCall::Commit(_) => ExoTransitionEvent::CommitSealed {
                tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
                sealed_checkpoints_available: sealed_checkpoints,
            },
            ExoToolCall::Rewind(_) => ExoTransitionEvent::RewindRestored {
                restored_posture: if !*tracked_diff_nonempty_vs_base {
                    WorktreePosture::Clean
                } else if *verification_passed {
                    WorktreePosture::VerifiedDiff
                } else {
                    WorktreePosture::DirtyUnverified
                },
                sealed_checkpoints_available: sealed_checkpoints,
                remaining_collapsible_turns: collapsible_turns,
            },
            ExoToolCall::Fork(req) => ExoTransitionEvent::ForkSpawned {
                spawned_children: u32::try_from(req.subtasks.as_slice().len()).unwrap_or(1),
            },
            ExoToolCall::MsgSubagent(_) => ExoTransitionEvent::MsgSubagentSent,
            ExoToolCall::MsgParent(_) => ExoTransitionEvent::MsgParentSent,
            ExoToolCall::Escalate(_) => ExoTransitionEvent::Escalated,
            ExoToolCall::Respond(_) => ExoTransitionEvent::RespondSubmitted,
        },
    }
}
