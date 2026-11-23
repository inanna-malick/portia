//! Pure prompt-free (`∀prompt` Free Theorem) `legal_tools` & `advance` coalgebra equations
//! (`ADR-07`: `0` I/O, `user_prompt` structurally absent).

use super::{
    ExoEpistemicState, ExoTransitionEvent, LegalExoToolSet, SessionAccessMode, WorktreePosture,
};
use crate::error::HarnessInternalError;
use crate::types::ExoTool;

/// Compute the admissible Wave-1 tools for `state` (`ADR-07`):
/// - Seals `Commit` when `posture == Clean` or `access_mode == ReadOnly`,
/// - Seals `Rewind` when `sealed_checkpoints_available == 0` (or `access_mode == ReadOnly`),
/// - Seals `Fold` when `collapsible_turns == 0 || consecutive_folds >= 1`,
/// - Seals `Respond` (and `<|content_text|>`) in `ReadWrite` until `posture == VerifiedDiff`,
///   and in `ReadOnly` until `workspace_observed`.
#[must_use]
pub fn legal_tools(state: &ExoEpistemicState) -> LegalExoToolSet {
    let mut tools = Vec::with_capacity(8);
    tools.push(ExoTool::Read);
    tools.push(ExoTool::Rg);

    let can_fold = state.collapsible_turns > 0 && state.consecutive_folds == 0;
    if can_fold {
        tools.push(ExoTool::Fold);
    }

    let allows_content_text = match state.access_mode {
        SessionAccessMode::ReadOnly => {
            if state.workspace_observed {
                tools.push(ExoTool::Respond);
            }
            state.workspace_observed
        }
        SessionAccessMode::ReadWrite => {
            tools.push(ExoTool::Edit);
            tools.push(ExoTool::Bash);
            if state.posture != WorktreePosture::Clean {
                tools.push(ExoTool::Commit);
            }
            if state.sealed_checkpoints_available > 0 {
                tools.push(ExoTool::Rewind);
            }
            let verified = state.posture == WorktreePosture::VerifiedDiff;
            if verified {
                tools.push(ExoTool::Respond);
            }
            verified
        }
    };

    LegalExoToolSet::new(tools, allows_content_text)
}

/// Pure causal state transition advancing `state` across `event`.
pub fn advance(
    mut state: ExoEpistemicState,
    event: &ExoTransitionEvent,
) -> Result<ExoEpistemicState, HarnessInternalError> {
    let legal = legal_tools(&state);

    match event {
        ExoTransitionEvent::ReadCompleted | ExoTransitionEvent::RgCompleted => {
            state.workspace_observed = true;
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.collapsible_turns = state.collapsible_turns.saturating_add(1);
            state.consecutive_folds = 0;
            state.pending_kv_rollback = false;
            Ok(state)
        }
        ExoTransitionEvent::EditApplied {
            tracked_diff_nonempty_vs_base,
        } => {
            if !legal.contains(ExoTool::Edit) {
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
        } => {
            if !legal.contains(ExoTool::Bash) {
                return Err(HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "BashCompleted rejected in access_mode={:?}",
                        state.access_mode
                    ),
                });
            }
            state.workspace_observed = true;
            state.posture = if !*tracked_diff_nonempty_vs_base {
                WorktreePosture::Clean
            } else if !*exit_ok {
                WorktreePosture::DirtyCheckFailed
            } else if *tracked_tree_mutated_during_cmd {
                WorktreePosture::DirtyUnverified
            } else {
                WorktreePosture::VerifiedDiff
            };
            if *tracked_tree_mutated_during_cmd {
                state.mutation_epoch = state.mutation_epoch.saturating_add(1);
            }
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.collapsible_turns = state.collapsible_turns.saturating_add(1);
            state.consecutive_folds = 0;
            state.pending_kv_rollback = false;
            Ok(state)
        }
        ExoTransitionEvent::FoldCompleted {
            remaining_collapsible_turns,
        } => {
            if !legal.contains(ExoTool::Fold) {
                return Err(HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "FoldCompleted rejected when collapsible_turns={} consecutive_folds={}",
                        state.collapsible_turns, state.consecutive_folds
                    ),
                });
            }
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.mutation_epoch = state.mutation_epoch.saturating_add(1);
            state.collapsible_turns = *remaining_collapsible_turns;
            state.consecutive_folds = state.consecutive_folds.saturating_add(1);
            state.pending_kv_rollback = true;
            Ok(state)
        }
        ExoTransitionEvent::CommitSealed {
            tracked_diff_nonempty_vs_base,
            sealed_checkpoints_available,
        } => {
            if !legal.contains(ExoTool::Commit) {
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
            if !legal.contains(ExoTool::Rewind) {
                return Err(HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "RewindRestored rejected when access_mode={:?} sealed_checkpoints_available={}",
                        state.access_mode, state.sealed_checkpoints_available
                    ),
                });
            }
            if matches!(
                restored_posture,
                WorktreePosture::DirtyUnverified | WorktreePosture::DirtyCheckFailed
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
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.mutation_epoch = state.mutation_epoch.saturating_add(1);
            state.consecutive_folds = 0;
            state.pending_kv_rollback = true;
            Ok(state)
        }
        ExoTransitionEvent::RespondSubmitted => {
            if !legal.contains(ExoTool::Respond) {
                return Err(HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "RespondSubmitted rejected when access_mode={:?} posture={:?} workspace_observed={}",
                        state.access_mode, state.posture, state.workspace_observed
                    ),
                });
            }
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.consecutive_folds = 0;
            state.pending_kv_rollback = false;
            Ok(state)
        }
        ExoTransitionEvent::ModelVisibleError { tool } => {
            state.turns_elapsed = state.turns_elapsed.saturating_add(1);
            state.collapsible_turns = state.collapsible_turns.saturating_add(1);
            if *tool != ExoTool::Fold {
                state.consecutive_folds = 0;
            }
            state.pending_kv_rollback = false;
            // Clean-posture preservation: `Clean` (and `ReadOnly`) never transitions to `Dirty*` on error.
            if state.access_mode == SessionAccessMode::ReadWrite
                && state.posture != WorktreePosture::Clean
                && matches!(tool, ExoTool::Commit | ExoTool::Bash)
            {
                state.posture = WorktreePosture::DirtyCheckFailed;
            }
            Ok(state)
        }
    }
}
