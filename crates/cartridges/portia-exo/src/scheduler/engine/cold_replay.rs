//! Cold-slot `ContextTree` KV reconstruction (including `ReplayDeflatedTurn` per-lane
//! `Visit-41` intervention replay), span coalescing/slicing, initial `EpisodeReplayTape`
//! seeding, and `PreparedActorTurn` staging.

use crate::automaton::ExoEpisodeState;
use crate::dom::snapshot_cursor::{coalesce_replay_spans, linearize_dom_tree};
use crate::dom::{flatten_token_tape, ContextNode, ContextTree};
use crate::scheduler::boot::extract_clause_token_spans;
use crate::scheduler::bpe_encoder::PlainBpeEncoder;
use crate::scheduler::{ActorNodeId, SchedulerError};
use crate::types::{ActorId, ExoToolOutcome};
use portia_core::exo::{KvSlotId, ReplaySuffixSpan, SnapshotId};
use portia_core::machine::PrefillReply;
use portia_core::relay::protocol::ExoIsaTurnRequestSpec;
use portia_core::{ExoRoleStance, KvPrefillDisposition};
use portia_runtime::{EpisodeReplayTape, RecordedEffectReply, WorkerTransport};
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
        qwen_thinking_tokens: None,
        model_family: None,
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

pub(super) fn prefill_replay_span<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    span: &ReplaySuffixSpan,
    disposition: KvPrefillDisposition,
) -> Result<(), SchedulerError> {
    if span.token_ids.is_empty() {
        return Ok(());
    }
    worker.prefill_token_batches(
        span.bank,
        span.pen,
        std::slice::from_ref(&span.token_ids),
        disposition,
    )?;
    Ok(())
}

#[must_use]
pub fn tree_has_any_deflated_turn(tree: &ContextTree) -> bool {
    if let ContextNode::TurnRecord(ref rec) = tree.label {
        if rec.deflated_intervention.is_some() {
            return true;
        }
    }
    tree.children.iter().any(tree_has_any_deflated_turn)
}

pub(super) fn plan_fold_splice(
    before: &ContextTree,
    after: &ContextTree,
) -> Result<crate::dom::Collar4SplicePlan, crate::ModelVisibleToolError> {
    let reject = || {
        crate::ModelVisibleToolError::InvalidFoldScript {
        detail: "Fold cannot replay a retained deflation intervention; remove the intervened turn and its affected prefix before splicing".to_owned(),
    }
    };
    if tree_has_any_deflated_turn(after) {
        return Err(reject());
    }
    let splice = crate::dom::compute_collar4_splice_plan(before, after);
    if tree_has_any_deflated_turn(before) {
        let wire = linearize_dom_tree(before);
        if wire.deflated_actions.first().is_some_and(|first| {
            wire.segments[..first.segments.start]
                .iter()
                .map(|span| span.token_ids.len())
                .sum::<usize>()
                < splice.wire_spec.prefix_unchanged_tokens
        }) {
            return Err(reject());
        }
    }
    Ok(splice)
}

/// Rebuild the selected slot from an empty session, replaying recorded interventions in order.
pub fn cold_replay_context_tree_on_selected_slot<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    tree: &ContextTree,
) -> Result<usize, SchedulerError> {
    crate::dom::validate_tree_turn_span_consistency(tree).map_err(replay_error)?;
    let wire = linearize_dom_tree(tree);
    worker.reset_session()?;
    let mut tokens_replayed = 0;
    let mut cursor = 0;
    let first_intervened_boundary = wire.deflated_actions.first().map(|action| action.segments.end);
    let mut checkpoints = wire
        .checkpoints
        .into_iter()
        .filter(|(end, _)| first_intervened_boundary.is_some_and(|boundary| *end >= boundary))
        .peekable();
    let mut actions = wire.deflated_actions.into_iter();
    loop {
        let action = actions.next();
        let boundary = action
            .as_ref()
            .map_or(wire.segments.len(), |action| action.segments.start);
        while let Some((end, snapshot)) = checkpoints.next_if(|(end, _)| *end <= boundary) {
            prefill_plain_spans(worker, &wire.segments[cursor..end], &mut tokens_replayed)?;
            cursor = end;
            let tip = portia_core::exo::Collar4SpliceWireSpec {
                regime: portia_core::exo::ExoSpliceRegime::TipOfPhaseExact,
                prefix_unchanged_tokens: tokens_replayed,
                old_suffix_start_token: tokens_replayed,
                new_suffix_start_token: tokens_replayed,
                collar_tokens: 0,
            };
            let saved = worker.splice_kv_slot(tip, Vec::new(), Some(snapshot))?;
            if saved.seq_len_after != tokens_replayed {
                return Err(replay_error(format!(
                    "snapshot expected cursor {tokens_replayed}, worker returned {}",
                    saved.seq_len_after
                )));
            }
        }
        prefill_plain_spans(
            worker,
            &wire.segments[cursor..boundary],
            &mut tokens_replayed,
        )?;
        let Some(action) = action else { break };
        cursor = action.segments.end;
        let spans = &wire.segments[action.segments];
        let reply = worker.replay_deflated_turn(spans.to_vec(), action.intervention, None)?;
        tokens_replayed += spans.iter().map(|span| span.token_ids.len()).sum::<usize>();
        if reply.seq_len_after != tokens_replayed {
            return Err(replay_error(format!(
                "deflated turn {} expected cursor {tokens_replayed}, worker returned {}",
                action.turn_id.to_slug(),
                reply.seq_len_after
            )));
        }
    }
    Ok(tokens_replayed)
}

fn replay_error(detail: String) -> SchedulerError {
    SchedulerError::Harness(crate::error::HarnessInternalError::InvalidStateTransition { detail })
}

pub(crate) fn coalesce_plain_spans_by_resolved_bank(
    spans: &[ReplaySuffixSpan],
    bank_policy: &portia_core::relay::BankResolutionPolicy,
) -> Vec<ReplaySuffixSpan> {
    let mut out: Vec<ReplaySuffixSpan> = Vec::new();
    for span in spans {
        if span.token_ids.is_empty() {
            continue;
        }
        let resolved_bank = bank_policy.resolve(span.bank);
        if let Some(last) = out.last_mut() {
            if last.bank == resolved_bank {
                last.token_ids.extend_from_slice(&span.token_ids);
                continue;
            }
        }
        out.push(ReplaySuffixSpan {
            bank: resolved_bank,
            pen: span.pen,
            token_ids: span.token_ids.clone(),
        });
    }
    out
}

fn prefill_plain_spans<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    spans: &[ReplaySuffixSpan],
    tokens_replayed: &mut usize,
) -> Result<(), SchedulerError> {
    let bank_policy = worker.bank_resolution_policy();
    for span in coalesce_plain_spans_by_resolved_bank(spans, &bank_policy) {
        let disposition = if *tokens_replayed == 0 {
            KvPrefillDisposition::ResetSessionKv
        } else {
            KvPrefillDisposition::AppendIntraTurnKv
        };
        prefill_replay_span(worker, &span, disposition)?;
        *tokens_replayed += span.token_ids.len();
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
