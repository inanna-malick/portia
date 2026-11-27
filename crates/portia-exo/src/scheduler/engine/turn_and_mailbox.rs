//! Turn-completion DOM record assembly, workspace posture revalidation, sandbox `Rewind`
//! tree projection, and Parent-Hub `SupervisorMailboxMsg` / recoverable-fork wire formatting.

use super::telemetry_and_basis::PenSpanWindow;
use crate::automaton::WorktreePosture;
use crate::dom::{pen_spans_to_replay_spans, ContextNode, ContextTree, TurnRecordNode};
use crate::error::HarnessInternalError;
use crate::sandbox::{
    GuestExecPort, GuestOp, GuestOpReply, JjSandbox, ObservationBudgeter, MAX_OBSERVATION_BYTES,
    MAX_SINGLE_READ_LINE_BYTES,
};
use crate::scheduler::boot::encode_plain_internal;
use crate::scheduler::bpe_encoder::PlainBpeEncoder;
use crate::scheduler::{SchedulerError, SupervisorMailboxMsg};
use crate::types::{
    normalize_exo_wire_body, ExoToolCall, ExoToolOutcome, LineSpanSpec, NonEmptyVec, ReadRequest,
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
    let obs_tokens = match &outcome {
        ExoToolOutcome::Ok { .. } => {
            FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &body_bpe)
        }
        ExoToolOutcome::ModelError { .. } => FramedWireTokens::frame_tool_error(&body_bpe),
    };
    let obs_wire_text = plate24b_body;

    let action_spans = pen_spans_to_replay_spans(&completed.spans);

    Ok(TurnRecordNode {
        turn_id,
        pre_turn_snapshot,
        post_turn_snapshot,
        retained_thinking_md,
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

pub(super) async fn rewind_tree_to_turn_in_sandbox<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    tree: &ContextTree,
    to_turn: TurnId,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<ContextTree, HarnessInternalError> {
    let before_children = &tree.children;
    let last_charter_idx = before_children
        .iter()
        .rposition(|c| matches!(c.label, ContextNode::UserGoal { .. }))
        .unwrap_or(0);
    let mut after_children = Vec::with_capacity(before_children.len());

    for (idx, child) in before_children.iter().enumerate() {
        if idx <= last_charter_idx {
            after_children.push(child.clone());
            continue;
        }
        match &child.label {
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::FoldedSection { .. } => {
                after_children.push(child.clone());
            }
            ContextNode::TurnRecord(rec) => {
                if rec.turn_id <= to_turn {
                    after_children.push(child.clone());
                }
            }
            ContextNode::PinnedFileExcerpt {
                path,
                lo,
                hi,
                numbered_excerpt,
                post_node_snapshot,
                ..
            } => {
                let rd = sandbox
                    .exec_active_guest_op(GuestOp::Read(ReadRequest {
                        spans: NonEmptyVec::singleton(LineSpanSpec {
                            path: path.clone(),
                            lo: Some(*lo),
                            hi: Some(*hi),
                        }),
                    }))
                    .await?;
                if let GuestOpReply::ReadDone { excerpts, .. } = rd {
                    if let Some(excerpt) = excerpts.into_iter().next() {
                        let wire_text = normalize_exo_wire_body(&format!(
                            "[pinned {}:{}-{} (of {})]\n{}",
                            excerpt.path,
                            excerpt.lo,
                            excerpt.hi,
                            excerpt.total_lines,
                            excerpt.numbered_text
                        ));
                        let unchanged = excerpt.path == *path
                            && excerpt.lo == *lo
                            && excerpt.hi == *hi
                            && excerpt.numbered_text == *numbered_excerpt;
                        let invoke_bpe = encode_plain_internal(
                            bpe_encoder,
                            &format!(
                                "ctx.pin_file({:?}, {}, {}).build()",
                                excerpt.path.as_str(),
                                excerpt.lo,
                                excerpt.hi
                            ),
                        )?;
                        let obs_bpe = encode_plain_internal(
                            bpe_encoder,
                            &format!("[t0 op=read kv=pinned]\n{wire_text}"),
                        )?;
                        let tokens = FramedWireTokens::frame_exo_channel_invoke(
                            true,
                            ExoChannel::Fold,
                            &invoke_bpe,
                        )
                        .seal_end_sampling()
                        .concat_framed(&FramedWireTokens::frame_role_text(
                            ExoRoleEnvelope::Tool,
                            &obs_bpe,
                        ));
                        after_children.push(RoseTree {
                            label: ContextNode::PinnedFileExcerpt {
                                path: excerpt.path,
                                lo: excerpt.lo,
                                hi: excerpt.hi,
                                numbered_excerpt: excerpt.numbered_text,
                                wire_text,
                                tokens,
                                post_node_snapshot: if unchanged {
                                    post_node_snapshot.clone()
                                } else {
                                    None
                                },
                            },
                            children: Vec::new(),
                        });
                    }
                }
            }
        }
    }

    let first_diff = before_children
        .iter()
        .zip(after_children.iter())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| before_children.len().min(after_children.len()));

    for child in after_children.iter_mut().skip(first_diff) {
        match &mut child.label {
            ContextNode::TurnRecord(rec) => {
                rec.pre_turn_snapshot = None;
                rec.post_turn_snapshot = None;
            }
            ContextNode::FoldedSection {
                post_node_snapshot, ..
            }
            | ContextNode::PinnedFileExcerpt {
                post_node_snapshot, ..
            } => {
                *post_node_snapshot = None;
            }
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. } => {}
        }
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

    Ok(RoseTree {
        label: ContextNode::RootSession,
        children: after_children,
    })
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
        SchedulerError::DirtyParentWritableFork { .. }
        | SchedulerError::LeaseAttenuationViolation { .. } => err.to_string(),
        SchedulerError::UnknownActor { .. }
        | SchedulerError::DeadlockedActors { .. }
        | SchedulerError::IntegrationConflict { .. }
        | SchedulerError::Harness(_)
        | SchedulerError::Runtime(_) => err.to_string(),
    }
}
