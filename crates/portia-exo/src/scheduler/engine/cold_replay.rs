//! Cold-slot `ContextTree` KV reconstruction (including `ReplayDeflatedTurn` per-lane
//! `Visit-41` intervention replay), span coalescing/slicing, initial `EpisodeReplayTape`
//! seeding, and `PreparedActorTurn` staging.

use crate::automaton::ExoEpisodeState;
use crate::dom::{flatten_token_tape, ContextNode, ContextTree};
use crate::scheduler::boot::extract_clause_token_spans;
use crate::scheduler::bpe_encoder::PlainBpeEncoder;
use crate::scheduler::{ActorNodeId, SchedulerError};
use crate::types::{ActorId, ExoToolOutcome};
use portia_core::exo::{KvSlotId, ReplaySuffixSpan, SnapshotId};
use portia_core::machine::PrefillReply;
use portia_core::relay::protocol::ExoIsaTurnRequestSpec;
use portia_core::{ExoRoleStance, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner};
use portia_runtime::{
    CaptureRequest, EpisodeReplayTape, RecordedEffectReply, RuntimeError, WorkerFatalError,
    WorkerTransport,
};
use std::collections::BTreeMap;

pub(super) fn initial_replay_tape_for_episode(
    episode: &ExoEpisodeState,
) -> EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState> {
    let boot_tokens: Vec<u32> = flatten_token_tape(&episode.context_tree)
        .spans
        .into_iter()
        .flat_map(|s| s.token_ids)
        .collect();
    let mut tape = EpisodeReplayTape::new();
    tape.0.push(RecordedEffectReply::Prefill(PrefillReply {
        token_ids: boot_tokens,
        captured_layers: BTreeMap::new(),
        captured_sites: BTreeMap::new(),
    }));
    tape
}

pub(super) struct PreparedActorTurn {
    pub(super) actor_id: ActorNodeId,
    pub(super) parent_actor_id: Option<ActorId>,
    pub(super) kv_slot: KvSlotId,
    pub(super) turn_idx_u32: u32,
    pub(super) role_stance: ExoRoleStance,
    pub(super) pre_turn_episode_state: ExoEpisodeState,
    pub(super) pre_digest_op_id: String,
    pub(super) pre_digest_commit_id: String,
    pub(super) pre_snap: Option<SnapshotId>,
    pub(super) post_snap: Option<SnapshotId>,
    pub(super) turn_spec: ExoIsaTurnRequestSpec,
}

pub(super) fn coalesce_replay_spans(raw: &[ReplaySuffixSpan]) -> Vec<ReplaySuffixSpan> {
    let mut coalesced: Vec<ReplaySuffixSpan> = Vec::with_capacity(raw.len());
    for span in raw {
        if span.token_ids.is_empty() {
            continue;
        }
        if let Some(last) = coalesced.last_mut() {
            if last.bank == span.bank && last.pen == span.pen {
                last.token_ids.extend_from_slice(&span.token_ids);
                continue;
            }
        }
        coalesced.push(span.clone());
    }
    coalesced
}

pub(super) fn slice_replay_spans_from_token_offset(
    spans: &[ReplaySuffixSpan],
    skip_tokens: usize,
) -> Vec<ReplaySuffixSpan> {
    let mut remaining_skip = skip_tokens;
    let mut tail = Vec::new();
    for span in spans {
        if remaining_skip >= span.token_ids.len() {
            remaining_skip -= span.token_ids.len();
            continue;
        }
        if remaining_skip > 0 {
            tail.push(ReplaySuffixSpan {
                bank: span.bank,
                pen: span.pen,
                token_ids: span.token_ids[remaining_skip..].to_vec(),
            });
            remaining_skip = 0;
        } else {
            tail.push(span.clone());
        }
    }
    coalesce_replay_spans(&tail)
}

pub(super) fn prefill_replay_span_or_fallback<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    span: &ReplaySuffixSpan,
    disposition: KvPrefillDisposition,
) -> Result<(), SchedulerError> {
    if span.token_ids.is_empty() {
        return Ok(());
    }
    match worker.prefill_token_batches(
        span.bank,
        span.pen,
        std::slice::from_ref(&span.token_ids),
        disposition,
    ) {
        Ok(()) => Ok(()),
        Err(RuntimeError::WorkerFatal(WorkerFatalError::UnsupportedTokenBatchReplay)) => {
            worker.prefill(
                span.bank,
                span.pen,
                LotlNormalizedWireChunk::from_user_prompt_envelope(format!(
                    "<replay_span len={}>",
                    span.token_ids.len()
                )),
                disposition,
                &CaptureRequest::none(),
            )?;
            Ok(())
        }
        Err(other) => Err(other.into()),
    }
}

pub(super) fn tree_has_any_deflated_turn(tree: &ContextTree) -> bool {
    if let ContextNode::TurnRecord(ref rec) = tree.label {
        if rec.deflated_intervention.is_some() {
            return true;
        }
    }
    tree.children.iter().any(tree_has_any_deflated_turn)
}

pub(super) fn tree_has_deflated_turn_from_offset(tree: &ContextTree, token_offset: usize) -> bool {
    let mut cursor = 0usize;
    for child in &tree.children {
        let node_tokens = flatten_token_tape(child).total_tokens;
        let node_end = cursor.saturating_add(node_tokens);
        if let ContextNode::TurnRecord(ref rec) = child.label {
            if rec.deflated_intervention.is_some() && node_end > token_offset {
                return true;
            }
        } else if tree_has_any_deflated_turn(child) && node_end > token_offset {
            return true;
        }
        cursor = node_end;
    }
    false
}

pub(super) fn cold_replay_context_tree_on_selected_slot<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    tree: &ContextTree,
) -> Result<(), SchedulerError> {
    if !tree_has_any_deflated_turn(tree) {
        let tape = flatten_token_tape(tree);
        let coalesced_spans = coalesce_replay_spans(&tape.spans);
        worker.reset_session()?;
        for (idx, span) in coalesced_spans.iter().enumerate() {
            let disp = if idx == 0 {
                KvPrefillDisposition::ResetSessionKv
            } else {
                KvPrefillDisposition::AppendIntraTurnKv
            };
            prefill_replay_span_or_fallback(worker, span, disp)?;
        }
        return Ok(());
    }

    worker.reset_session()?;
    let mut flushed_any = false;
    let mut pending_spans: Vec<ReplaySuffixSpan> = Vec::new();

    for child in &tree.children {
        match &child.label {
            ContextNode::TurnRecord(rec) if rec.deflated_intervention.is_some() => {
                let coalesced = coalesce_replay_spans(&pending_spans);
                pending_spans.clear();
                for span in &coalesced {
                    let disp = if !flushed_any {
                        KvPrefillDisposition::ResetSessionKv
                    } else {
                        KvPrefillDisposition::AppendIntraTurnKv
                    };
                    prefill_replay_span_or_fallback(worker, span, disp)?;
                    flushed_any = true;
                }

                if let Some(ref interv) = rec.deflated_intervention {
                    let action_spans = if !rec.action_spans.is_empty() {
                        rec.action_spans.clone()
                    } else {
                        vec![ReplaySuffixSpan {
                            bank: rec.action_bank,
                            pen: rec.action_pen,
                            token_ids: rec.action_tokens.as_slice().to_vec(),
                        }]
                    };
                    let _ = worker.replay_deflated_turn(
                        action_spans,
                        interv.clone(),
                        rec.post_turn_snapshot.clone(),
                    )?;
                    flushed_any = true;
                }

                if !rec.obs_tokens.as_slice().is_empty() {
                    pending_spans.push(ReplaySuffixSpan {
                        bank: rec.obs_bank,
                        pen: PenOwner::HarnessPen,
                        token_ids: rec.obs_tokens.as_slice().to_vec(),
                    });
                }
            }
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::TurnRecord(_)
            | ContextNode::FoldedSection { .. }
            | ContextNode::PinnedFileExcerpt { .. } => {
                pending_spans.extend(flatten_token_tape(child).spans);
            }
        }
    }

    let trailing = coalesce_replay_spans(&pending_spans);
    for span in &trailing {
        let disp = if !flushed_any {
            KvPrefillDisposition::ResetSessionKv
        } else {
            KvPrefillDisposition::AppendIntraTurnKv
        };
        prefill_replay_span_or_fallback(worker, span, disp)?;
        flushed_any = true;
    }
    Ok(())
}

pub(super) fn infer_goal_clause_spans_if_empty(
    state: &mut ExoEpisodeState,
    bpe_encoder: &dyn PlainBpeEncoder,
) {
    if !state.clause_token_spans.is_empty() {
        return;
    }
    let mut prefix_len = 0usize;
    for child in &state.context_tree.children {
        match &child.label {
            ContextNode::Byte0System { tokens, .. } => {
                prefix_len = prefix_len.saturating_add(tokens.len());
            }
            ContextNode::UserGoal {
                wire_text, tokens, ..
            } => {
                state.clause_token_spans = extract_clause_token_spans(
                    prefix_len.saturating_add(2),
                    wire_text,
                    bpe_encoder,
                );
                let _ = tokens;
                return;
            }
            ContextNode::RootSession
            | ContextNode::TurnRecord(_)
            | ContextNode::FoldedSection { .. }
            | ContextNode::PinnedFileExcerpt { .. } => {
                prefix_len = prefix_len.saturating_add(flatten_token_tape(child).total_tokens);
            }
        }
    }
}
