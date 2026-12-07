//! Turn-completion DOM record assembly, workspace posture revalidation, sandbox `Rewind`
//! tree projection, and Parent-Hub `SupervisorMailboxMsg` / recoverable-fork wire formatting.

use super::telemetry_and_basis::PenSpanWindow;
use crate::automaton::WorktreePosture;
use crate::dom::algebra::{build_pinned_file_excerpt, pinned_read_span};
use crate::dom::{pen_spans_to_replay_spans, ContextNode, ContextTree, TurnRecordNode};
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::sandbox::{
    GuestExecPort, JjSandbox, ObservationBudgeter, MAX_OBSERVATION_BYTES,
    MAX_SINGLE_READ_LINE_BYTES,
};
use crate::scheduler::boot::{encode_plain_internal, read_pin_excerpt};
use crate::scheduler::bpe_encoder::PlainBpeEncoder;
use crate::scheduler::{SchedulerError, SupervisorMailboxMsg};
use crate::types::{
    normalize_exo_wire_body, ExoToolCall, ExoToolOutcome,
    TurnId, WorkspaceRelPath,
};
use portia_core::exo::{ExoChannel, ExoRoleEnvelope, FramedWireTokens, SnapshotId};
use portia_core::hylo::RoseTree;
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;
use portia_core::relay::protocol::InklingExoIsaProtocol;
use portia_core::relay::{CompletedRelayTurn, PenSpanRecord, RelayPhase};
use portia_core::{CartridgeBank, PenOwner, PrefillSegmentKind};

/// Only the tree observed in the active workspace can carry a sealed verification.
pub(super) fn revalidate_posture<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    digest: &crate::sandbox::TrackedTreeDigest,
    posture: &mut WorktreePosture,
) {
    if *posture == WorktreePosture::VerifiedDiff && !sandbox.has_verification_for(digest) {
        *posture = if digest.non_empty_vs_base {
            WorktreePosture::DirtyUnverified
        } else {
            WorktreePosture::Clean
        };
    }
}

pub(super) fn build_pen_span_windows(spans: &[PenSpanRecord]) -> Vec<PenSpanWindow> {
    let mut cursor = 0usize;
    let mut out = Vec::with_capacity(spans.len());
    for span in spans {
        let lo = cursor;
        let hi = lo.saturating_add(span.token_ids.len());
        cursor = hi;
        out.push(PenSpanWindow {
            step_index: span.step_index,
            thinking_budget_forced: span.thinking_budget_forced,
            phase: span.phase,
            pen: span.pen,
            producer_bank: span.producer_bank,
            consumer_bank: span.consumer_bank,
            token_lo: lo,
            token_hi: hi,
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_turn_record_for_completed(
    turn_id: TurnId,
    kv_seq_len: usize,
    pre_turn_snapshot: Option<SnapshotId>,
    post_turn_snapshot: Option<SnapshotId>,
    completed: &CompletedRelayTurn<InklingExoIsaProtocol>,
    deflated_intervention: Option<ExoDeflatedTurnInterventionSpec>,
    call: Option<ExoToolCall>,
    outcome: ExoToolOutcome,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<TurnRecordNode, HarnessInternalError> {
    let has_retained_thinking = completed.spans.iter().any(|s| {
        matches!(
            s.phase,
            RelayPhase::ThinkingBody
                | RelayPhase::PostModePrefill
                | RelayPhase::PlanBody
                | RelayPhase::PostThinkingPrefill
        )
    });
    let retained_thinking_md = if has_retained_thinking {
        let span_cot: String = completed
            .spans
            .iter()
            .filter(|s| {
                matches!(
                    s.phase,
                    RelayPhase::ThinkingBody | RelayPhase::PostModePrefill | RelayPhase::PlanBody
                )
            })
            .map(|s| s.text.strip_suffix("<|end_message|>").unwrap_or(&s.text))
            .collect();
        if span_cot.is_empty() {
            Some(completed.plan.clone())
        } else {
            Some(span_cot)
        }
    } else {
        None
    };
    let raw_payload = completed.action.raw_payload.clone();
    let action_wire_text = if completed.full_wire_text.is_empty() {
        completed.payload.clone()
    } else {
        completed.full_wire_text.clone()
    };
    let raw_span_tokens: Vec<u32> = completed
        .spans
        .iter()
        .flat_map(|s| s.token_ids.iter().copied())
        .collect();
    let action_tokens = FramedWireTokens::try_from_validated(raw_span_tokens)
        .map_err(HarnessInternalError::TokenFraming)?;
    let action_bank = completed
        .spans
        .iter()
        .find(|s| s.phase == RelayPhase::PayloadBody)
        .and_then(|s| s.producer_bank)
        .unwrap_or(CartridgeBank::ExoPayload(completed.mode));

    let plate24b_body = outcome.format_plate24b_payload(turn_id, kv_seq_len);
    let body_bpe = encode_plain_internal(bpe_encoder, &plate24b_body)?;
    let tool_name_bpe = encode_plain_internal(bpe_encoder, completed.mode.as_str())?;
    let obs_tokens = match &outcome {
        ExoToolOutcome::Ok { .. } => {
            FramedWireTokens::frame_named_tool_obs(&tool_name_bpe, &body_bpe)
        }
        ExoToolOutcome::ModelError { .. } => {
            FramedWireTokens::frame_named_tool_error(&tool_name_bpe, &body_bpe)
        }
    };
    let obs_wire_text = plate24b_body;

    let action_spans = pen_spans_to_replay_spans(&completed.spans);

    Ok(TurnRecordNode {
        turn_id,
        pre_turn_snapshot,
        post_turn_snapshot,
        retained_thinking_md,
        thinking_budget_forced: completed
            .spans
            .iter()
            .any(|span| span.thinking_budget_forced),
        raw_payload,
        call,
        action_wire_text,
        action_tokens,
        action_bank,
        action_pen: PenOwner::PayloadPen,
        action_spans,
        deflated_intervention,
        outcome,
        obs_wire_text,
        obs_tokens,
        obs_bank: CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
    })
}

fn rewind_nodes(tree: &ContextTree) -> impl Iterator<Item = (&ContextTree, bool)> {
    let prefix_len = tree.children.iter()
        .rposition(|child| matches!(child.label, ContextNode::UserGoal { .. }))
        .map_or(0, |idx| idx + 1);
    tree.children.iter().enumerate().map(move |(idx, child)| (child, idx < prefix_len))
}

fn refresh_pin(owner: Option<crate::dom::PinOwner>, before_charter: bool) -> bool {
    match owner {
        Some(crate::dom::PinOwner::CurrentActor) => true,
        Some(crate::dom::PinOwner::Ancestor) => false,
        None => !before_charter,
    }
}

fn rewind_keeps_subtree(child: &ContextTree, before_charter: bool, to_turn: TurnId) -> bool {
    match &child.label {
        ContextNode::TurnRecord(rec) => before_charter || rec.turn_id <= to_turn,
        ContextNode::PinnedFileExcerpt { owner, .. } => !refresh_pin(*owner, before_charter),
        ContextNode::RootSession
        | ContextNode::Byte0System { .. }
        | ContextNode::UserGoal { .. }
        | ContextNode::FoldedSection { .. } => true,
    }
}

pub(super) fn validate_rewind(
    tree: &ContextTree,
    to_turn: TurnId,
) -> Result<(), ModelVisibleToolError> {
    for (child, before_charter) in rewind_nodes(tree) {
        if rewind_keeps_subtree(child, before_charter, to_turn)
            && super::tree_has_any_deflated_turn(child)
        {
            return Err(ModelVisibleToolError::IllegalToolCall {
                tool: ExoChannel::Rewind.as_str().into(),
                detail: "Rewind cannot retain a recorded deflation intervention in its prefix"
                    .into(),
            });
        }
        if let ContextNode::PinnedFileExcerpt { path, owner, .. } = &child.label {
            if !refresh_pin(*owner, before_charter) { continue; }
            crate::schema::lark_algebra::validate_read_pin_path(path).map_err(|_| {
                ModelVisibleToolError::IllegalToolCall {
                    tool: ExoChannel::Rewind.as_str().into(),
                    detail: format!("cannot refresh pin {:?} with Read; Fold without re-pinning that path, then retry Rewind", path.as_str()),
                }
            })?;
        }
    }
    Ok(())
}

pub(super) async fn rewind_tree_to_turn_in_sandbox<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    tree: &ContextTree,
    to_turn: TurnId,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<(ContextTree, String), HarnessInternalError> {
    let mut pin_notices = String::new();
    let before_children = &tree.children;
    let mut after_children = Vec::with_capacity(before_children.len());

    for (child, before_charter) in rewind_nodes(tree) {
        match &child.label {
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::FoldedSection { .. } => {
                after_children.push(child.clone());
            }
            ContextNode::TurnRecord(_) => {
                if rewind_keeps_subtree(child, before_charter, to_turn) {
                    after_children.push(child.clone());
                }
            }
            ContextNode::PinnedFileExcerpt {
                path,
                lo,
                hi,
                requested_bounds,
                owner,
                post_node_snapshot,
                ..
            } => {
                if !refresh_pin(*owner, before_charter) {
                    if owner.is_none() {
                        pin_notices.push_str(&format!("\nhistorical pin {:?}: ownership unknown; not refreshed", path.as_str()));
                    }
                    after_children.push(child.clone());
                    continue;
                }
                let (start, end) = requested_bounds.unwrap_or(((*lo).max(1), (*hi).max(1)));
                let requested = pinned_read_span(path.clone(), start, end);
                let excerpt = match read_pin_excerpt(sandbox, &requested).await? {
                    Ok(excerpt) => excerpt,
                    Err(reason) => {
                        pin_notices.push_str(&format!("\ndropped pin {:?}: {reason}", path.as_str()));
                        continue;
                    }
                };
                after_children.push(RoseTree {
                    label: build_pinned_file_excerpt(
                        requested, excerpt, post_node_snapshot.clone(), |body| bpe_encoder.encode_plain(body),
                    ).map_err(|err| HarnessInternalError::InvalidStateTransition {
                        detail: format!("could not frame refreshed pin `{path}`: {err}"),
                    })?,
                    children: Vec::new(),
                });
            }
        }
    }

    let first_diff = before_children
        .iter()
        .zip(after_children.iter())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| before_children.len().min(after_children.len()));

    for child in after_children.iter_mut().skip(first_diff) {
        crate::dom::snapshot_cursor::invalidate_node_snapshots(&mut child.label, false);
    }

    if first_diff == after_children.len() {
        let next_cropped_pre = before_children.get(first_diff).and_then(|c| match &c.label {
            ContextNode::TurnRecord(rec) => rec.pre_turn_snapshot.clone(),
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::FoldedSection { .. }
            | ContextNode::PinnedFileExcerpt { .. } => None,
        });
        if let (Some(pre_snap), Some(last_child)) = (next_cropped_pre, after_children.last_mut()) {
            match &mut last_child.label {
                ContextNode::TurnRecord(last_rec) => {
                    if last_rec.post_turn_snapshot.is_none() {
                        last_rec.post_turn_snapshot = Some(pre_snap);
                    }
                }
                ContextNode::FoldedSection {
                    post_node_snapshot, ..
                }
                | ContextNode::PinnedFileExcerpt {
                    post_node_snapshot, ..
                } => {
                    if post_node_snapshot.is_none() {
                        *post_node_snapshot = Some(pre_snap);
                    }
                }
                ContextNode::RootSession
                | ContextNode::Byte0System { .. }
                | ContextNode::UserGoal { .. } => {}
            }
        }
    }

    Ok((RoseTree {
        label: ContextNode::RootSession,
        children: after_children,
    }, pin_notices))
}

pub(super) fn format_mailbox_envelope(msg: &SupervisorMailboxMsg) -> (ExoRoleEnvelope, String, String, String) {
    let (role, title, tag, raw_body) = match msg {
        SupervisorMailboxMsg::FromParent {
            from,
            directive,
            granted_paths,
        } => {
            let mut body = format!("[from supervisor `{from}`]\n{}", directive.trim());
            if !granted_paths.is_empty() {
                let joined = granted_paths
                    .iter()
                    .map(WorkspaceRelPath::as_str)
                    .collect::<Vec<_>>()
                    .join(", ");
                body.push_str(&format!("\ngranted_paths: [{joined}]"));
            }
            (
                ExoRoleEnvelope::Parent,
                format!("parent:{from}"),
                "msg_parent_directive".to_string(),
                body,
            )
        }
        SupervisorMailboxMsg::FromChild { child, request } => {
            let mut body = format!(
                "[from subagent `{child}` blocking={}]\nintent: {}",
                request.blocking,
                request.intent.trim()
            );
            if let Some(sym) = &request.symbol {
                body.push_str(&format!("\nsymbol: {sym}"));
            }
            if let Some(sig) = &request.sig {
                body.push_str(&format!("\nsig: {sig}"));
            }
            (
                ExoRoleEnvelope::Child,
                format!("child:{child}"),
                "msg_child_request".to_string(),
                body,
            )
        }
        SupervisorMailboxMsg::ChildCompleted {
            child,
            summary,
            merged_paths,
            jj_commit_id,
        } => {
            let paths_txt = if merged_paths.is_empty() {
                "[]".to_string()
            } else {
                merged_paths
                    .iter()
                    .map(WorkspaceRelPath::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let body = format!(
                "[subagent `{child}` integrated commit={jj_commit_id} paths={paths_txt}]\n{}",
                summary.trim()
            );
            (
                ExoRoleEnvelope::Child,
                format!("child_done:{child}"),
                "child_completed".to_string(),
                body,
            )
        }
        SupervisorMailboxMsg::ChildEscalated { child, escalation } => {
            let opts = escalation.options.as_slice().join(" | ");
            let body = format!(
                "[subagent `{child}` escalated]\nblocker: {}\noptions: {opts}",
                escalation.blocker.trim()
            );
            (
                ExoRoleEnvelope::Child,
                format!("child_escalated:{child}"),
                "child_escalated".to_string(),
                body,
            )
        }
        SupervisorMailboxMsg::ChildMergeConflict {
            children,
            conflicted_paths,
        } => {
            let paths_txt = if conflicted_paths.is_empty() {
                "[]".to_string()
            } else {
                conflicted_paths
                    .iter()
                    .map(WorkspaceRelPath::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let commits_txt = children
                .iter()
                .map(|(cid, sha, _)| format!("{cid}={sha}"))
                .collect::<Vec<_>>()
                .join(", ");
            let summaries_txt = children
                .iter()
                .map(|(cid, sha, summary)| format!("- `{cid}` (commit `{sha}`): {}", summary.trim()))
                .collect::<Vec<_>>()
                .join("\n");
            let body = format!(
                "[octo-merge conflict — parent workspace rewound cleanly; conflicted_paths=[{paths_txt}]; unmerged_commits=[{commits_txt}]]\nInspect unmerged child commits (e.g. `jj show <commit>`) or apply changes manually before running checks:\n{summaries_txt}"
            );
            (
                ExoRoleEnvelope::Child,
                "child_merge_conflict".to_string(),
                "child_merge_conflict".to_string(),
                body,
            )
        }
    };
    let budgeted = ObservationBudgeter::budget_inline_text(
        &raw_body,
        MAX_OBSERVATION_BYTES.saturating_sub(256),
        MAX_SINGLE_READ_LINE_BYTES,
    );
    (role, title, tag, normalize_exo_wire_body(&budgeted))
}

pub(super) fn format_recoverable_fork_error(err: &SchedulerError) -> String {
    match err {
        SchedulerError::OverlappingOwnedPaths { left, right, path } => format!(
            "{err}; assign disjoint `owned_paths` prefixes to `{left}` and `{right}` (collided on `{path}`) or use `kind: \"speculative\"`"
        ),
        SchedulerError::DuplicateActor { actor } => format!(
            "{err}; choose a fresh subtask `name` not already spawned under `{actor}`"
        ),
        SchedulerError::MaxForkFanoutExceeded { .. } | SchedulerError::MaxTreeDepthExceeded { .. } => {
            format!("{err}; reduce subtask fanout/depth or execute the remaining steps directly")
        }
        SchedulerError::InvalidBootTrim { .. }
        | SchedulerError::DirtyParentWritableFork { .. }
        | SchedulerError::LeaseAttenuationViolation { .. } => err.to_string(),
        SchedulerError::UnknownActor { .. }
        | SchedulerError::DeadlockedActors { .. }
        | SchedulerError::IntegrationConflict { .. }
        | SchedulerError::Harness(_)
        | SchedulerError::ThinkingBudgetAborted { .. }
        | SchedulerError::ActorNotRunnableForInjection { .. }
        | SchedulerError::NoRunnableActorForInjection
        | SchedulerError::GuidedTurnRejected(_)
        | SchedulerError::Runtime(_) => err.to_string(),
    }
}

#[tokio::test]
async fn legacy_empty_bounds_do_not_widen_while_explicit_whole_file_does() {
    use super::tests::{attach_test_sandbox, init_tiny_git_repo};
    use crate::scheduler::BytePlusOneBpeEncoder;
    use crate::types::FileSpanExcerpt;

    let tmp = tempfile::tempdir().unwrap();
    init_tiny_git_repo(tmp.path());
    let sandbox = attach_test_sandbox(&tmp).await;
    let path = WorkspaceRelPath::new("src/lib.rs").unwrap();
    let encoder = BytePlusOneBpeEncoder;
    let empty = FileSpanExcerpt {
        path: path.clone(), lo: 0, hi: 0, total_lines: 0, numbered_text: String::new(),
        raw_text: String::new(), no_final_newline: false, first_lossy_line: None, scope_breadcrumb: None,
    };
    let pin = build_pinned_file_excerpt(pinned_read_span(path.clone(), 0, 0), empty, None, |body| encoder.encode_plain(body)).unwrap();
    std::fs::write(tmp.path().join(path.as_str()), "first\nsecond\nthird\n").unwrap();
    for (requested, bounds, text) in [
        (None, (1, 1), "     1\tfirst"),
        (Some((0, 0)), (0, 0), "     1\tfirst\n     2\tsecond\n     3\tthird"),
    ] {
        let mut saved = serde_json::to_value(&pin).unwrap();
        if requested.is_none() {
            saved.as_object_mut().unwrap().remove("owner");
            saved.as_object_mut().unwrap().remove("requested_bounds");
        }
        let tree = ContextTree { label: ContextNode::RootSession, children: vec![RoseTree {
            label: serde_json::from_value(saved).unwrap(), children: vec![],
        }] };
        let (refreshed, notices) = rewind_tree_to_turn_in_sandbox(&sandbox, &tree, TurnId(0), &encoder).await.unwrap();
        let ContextNode::PinnedFileExcerpt { requested_bounds, numbered_excerpt, .. } = &refreshed.children[0].label else { panic!("expected refreshed pin") };
        assert_eq!(*requested_bounds, Some(bounds));
        assert_eq!(numbered_excerpt, text);
        assert!(notices.is_empty());
    }
}
