//! Reproduce the actual KV prefix, retaining the worker's BPE segmentation and bank
//! for every text prefill, exact-token replay, and restored prefix snapshot.

use super::{recorded_prefill_ids, CalibrationHistoryEntry, CalibrationPrefixSlotCache};
use crate::error::{CalibrationError, Result};
use crate::stdio_client::WorkerTransport;
use crate::wire::{
    emit_replay_spans_for_turn_with_style, partition_task_prompt_prefill_spans,
    replay_wire_spans_into_worker, EpisodeSpanKind, EpisodeWireSpan,
};
use portia_core::relay::QwenTurnWireStyle;
use portia_core::{CartridgeBank, KvPrefillDisposition, PenOwner, PrefillSegmentKind};

pub(super) fn prefill_history<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    mut cache: Option<&mut CalibrationPrefixSlotCache>,
    history: &[CalibrationHistoryEntry],
    wire_style: QwenTurnWireStyle,
) -> Result<Vec<EpisodeWireSpan>> {
    super::validate_calibration_history(history)?;
    let policy = worker.bank_resolution_policy();
    for (index, entry) in history.iter().enumerate() {
        if let CalibrationHistoryEntry::RecordedAssistantTurn {
            wire_style: recorded,
            spans,
        } = entry
        {
            if *recorded != wire_style {
                return Err(CalibrationError::HistoryWireStyleMismatch {
                    index,
                    recorded: *recorded,
                    requested: wire_style,
                }
                .into());
            }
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
    let mut previous_access = history[..restored]
        .iter()
        .rev()
        .find_map(CalibrationHistoryEntry::sql_access);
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
                    previous_access,
                );
                previous_access = socket.map(|s| s.access);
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
                let spans = emit_replay_spans_for_turn_with_style(
                    turn_index, *mode, plan, payload, &policy, wire_style,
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
            CalibrationHistoryEntry::RecordedAssistantTurn { spans, .. } => {
                replay_wire_spans_into_worker(worker, spans.as_slice(), disposition)?;
                for (collapsed_index, mut span) in spans.iter().cloned().enumerate() {
                    span.kind = EpisodeSpanKind::AssistantCollapsedSpan {
                        turn_index,
                        collapsed_index,
                    };
                    span.captured_layers.clear();
                    span.captured_sites.clear();
                    tape.push(span);
                }
            }
            CalibrationHistoryEntry::ToolObs(observation) => {
                // The previous assistant's fourth span can be detached Base. Its
                // payload span retains the mode even on an unpatched worker.
                let mode = tape
                    .iter()
                    .rev()
                    .find_map(|span| span.inferred_mode)
                    .ok_or(CalibrationError::InvalidRecordedTurn {
                        index,
                        detail: "missing mode for tool observation",
                    })?;
                let requested_bank = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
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
    if let Some(cache) = cache {
        if restored < history.len() {
            cache.snapshot_default_into_lru(worker, history, &tape)?;
        }
    }
    Ok(tape)
}
