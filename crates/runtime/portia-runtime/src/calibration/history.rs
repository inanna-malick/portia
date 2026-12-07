//! Reproduce the actual KV prefix, retaining the worker's BPE segmentation and bank
//! for every text prefill, exact-token replay, and restored prefix snapshot.

use super::{recorded_prefill_ids, CalibrationHistoryEntry, CalibrationPrefixSlotCache};
use crate::error::{CalibrationError, Result};
use crate::stdio_client::WorkerTransport;
use crate::wire::{
    emit_settled_replay_spans_for_turn, partition_task_prompt_prefill_spans,
    replay_wire_spans_into_worker, EpisodeSpanKind, EpisodeWireSpan,
};
use portia_core::{CartridgeBank, KvPrefillDisposition, PenOwner, PrefillSegmentKind};

pub(super) fn prefill_history<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    mut cache: Option<&mut CalibrationPrefixSlotCache>,
    history: &[CalibrationHistoryEntry],
) -> Result<Vec<EpisodeWireSpan>> {
    prefill_history_inner(worker, cache.as_deref_mut(), history, true)
}

pub(super) fn prefill_history_without_snapshot<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    mut cache: Option<&mut CalibrationPrefixSlotCache>,
    history: &[CalibrationHistoryEntry],
) -> Result<Vec<EpisodeWireSpan>> {
    prefill_history_inner(worker, cache.as_deref_mut(), history, false)
}

fn prefill_history_inner<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    mut cache: Option<&mut CalibrationPrefixSlotCache>,
    history: &[CalibrationHistoryEntry],
    snapshot_into_lru: bool,
) -> Result<Vec<EpisodeWireSpan>> {
    super::types::validate_calibration_prefix(history, snapshot_into_lru)?;
    let policy = worker.bank_resolution_policy();
    for entry in history {
        if let CalibrationHistoryEntry::RecordedAssistantTurn { spans } = entry {
            crate::wire::validate_replay_banks(&policy, spans.as_slice())?;
        }
    }
    let (restored, mut tape) = match cache.as_deref_mut() {
        Some(cache) => cache.restore_longest_prefix_into_default(worker, history)?,
        None => (0, Vec::new()),
    };
    let mut disposition = if restored == 0 {
        worker.reset_session()?;
        KvPrefillDisposition::ResetSessionKv
    } else {
        KvPrefillDisposition::AppendIntraTurnKv
    };
    // History is validated to alternate closed user and assistant blocks.
    for (index, entry) in history.iter().enumerate().skip(restored) {
        let turn_index = index / 2;
        match entry {
            CalibrationHistoryEntry::UserPrompt(prompt)
            | CalibrationHistoryEntry::SqlUserPrompt { prompt, .. } => {
                let socket = match entry {
                    CalibrationHistoryEntry::SqlUserPrompt { socket, .. } => Some(*socket),
                    _ => None,
                };
                let parts = partition_task_prompt_prefill_spans(
                    prompt,
                    disposition,
                    &policy,
                    socket,
                );
                for segment in parts {
                    let kind = segment.kind(turn_index);
                    let outcome = worker.prefill_untraced(
                        segment.resolved_bank,
                        PenOwner::HarnessPen,
                        segment.chunk,
                        segment.kv_disposition,
                    )?;
                    tape.push(EpisodeWireSpan {
                        thinking_budget_forced: false,
                        kind,
                        pen: PenOwner::HarnessPen,
                        requested_bank: segment.requested_bank,
                        resolved_bank: segment.resolved_bank,
                        producer_bank: None,
                        inferred_mode: None,
                        text: segment.text,
                        token_ids: recorded_prefill_ids(outcome.token_ids)?,
                        captured_layers: Default::default(),
                        captured_sites: Default::default(),
                    });
                }
            }
            CalibrationHistoryEntry::AssistantTurn {
                mode,
                plan,
                payload,
            } => {
                let spans = emit_settled_replay_spans_for_turn(
                    turn_index, *mode, plan, payload, &policy,
                );
                for mut span in spans {
                    let outcome = worker.prefill_untraced(
                        span.resolved_bank,
                        span.pen,
                        span.to_wire_chunk(),
                        disposition,
                    )?;
                    span.token_ids = recorded_prefill_ids(outcome.token_ids)?;
                    tape.push(span);
                    disposition = KvPrefillDisposition::AppendIntraTurnKv;
                }
            }
            CalibrationHistoryEntry::RecordedAssistantTurn { spans } => {
                let mut recorded = spans.as_ref().clone();
                let open = &mut recorded[0];
                if open.token_ids.is_empty() {
                    let ack = worker.prefill_untraced(
                        open.resolved_bank, open.pen, open.to_wire_chunk(), disposition,
                    )?;
                    open.token_ids = recorded_prefill_ids(ack.token_ids)?;
                } else {
                    replay_wire_spans_into_worker(worker, std::slice::from_ref(open), disposition)?;
                }
                replay_wire_spans_into_worker(
                    worker, &recorded[1..], KvPrefillDisposition::AppendIntraTurnKv,
                )?;
                for (collapsed_index, mut span) in recorded.into_iter().enumerate() {
                    span.kind = EpisodeSpanKind::AssistantCollapsedSpan {
                        turn_index,
                        collapsed_index,
                    };
                    span.captured_layers.clear();
                    span.captured_sites.clear();
                    tape.push(span);
                }
            }
            CalibrationHistoryEntry::ToolObs(observation)
            | CalibrationHistoryEntry::ToolObsError(observation) => {
                let is_ok = matches!(entry, CalibrationHistoryEntry::ToolObs(_));
                // The settled tail records the route even on an unpatched worker.
                let mode = tape
                    .iter()
                    .rev()
                    .find_map(|span| span.inferred_mode)
                    .ok_or(CalibrationError::InvalidRecordedTurn {
                        index,
                        detail: "missing mode for tool observation",
                    })?;
                let requested_bank =
                    CartridgeBank::PrefillSegment(PrefillSegmentKind::for_tool_observation(is_ok));
                let resolved_bank = policy.resolve(requested_bank);
                let outcome = worker.prefill_untraced(
                    resolved_bank,
                    PenOwner::HarnessPen,
                    observation.clone().into_normalized(),
                    disposition,
                )?;
                tape.push(EpisodeWireSpan {
                    thinking_budget_forced: false,
                    kind: EpisodeSpanKind::ToolObservation {
                        turn_index: turn_index - 1,
                        event_id: String::new(),
                        route: mode.route_tag(),
                    },
                    pen: PenOwner::HarnessPen,
                    requested_bank,
                    resolved_bank,
                    producer_bank: None,
                    inferred_mode: Some(mode),
                    text: observation.as_str().to_owned(),
                    token_ids: recorded_prefill_ids(outcome.token_ids)?,
                    captured_layers: Default::default(),
                    captured_sites: Default::default(),
                });
            }
        }
        disposition = KvPrefillDisposition::AppendIntraTurnKv;
    }
    if let Some(cache) = cache.filter(|_| snapshot_into_lru) {
        if restored < history.len() {
            cache.snapshot_default_into_lru(worker, history, &tape)?;
        }
    }
    Ok(tape)
}
