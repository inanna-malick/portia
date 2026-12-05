//! KV-slot cloning (`clone_kv_slot`) and `CartridgeBank::Base` fresh-prefill runner for Claim-C.

use super::continuation::{extract_recorded_thinking_for_turn, run_trial_continuation};
use super::pin::pin_diverging_turn_and_oracle_mode;
use super::{ClaimCDiagnosis, FreshBaseControlOutcome, InterventionTrialOutcome};
use crate::nursery_cmd::scenario_tree::forensics::MidTurnAbortDiagnostic;
use crate::nursery_cmd::scenario_tree::node_runner::lineage::BranchWireHistory;
use crate::nursery_cmd::scenario_tree::node_runner::review;
use crate::nursery_cmd::scenario_tree::ParentKvEntry;
use anyhow::Result;
use portia_core::relay::QwenTurnWireStyle;
use portia_core::{CartridgeBank, KvPrefillDisposition, Mode, NormalizedWireChunk, PenOwner};
use portia_nursery::procedural_sql::{
    FrozenRoom, PublicRoomEvidence, ScenarioBranchNode, ScenarioBranchTree,
};
use portia_runtime::wire::{emit_replay_spans_for_episode_with_policy, FinalAskReplayPolicy};
use portia_runtime::{
    EpisodeSpanKind, EpisodeWireSpan, ForcedModeAtTurn, SessionEvent, TurnDecodePolicy,
    WorkerTransport,
};
use portia_sql::session::{DriverObservation, SessionDbWriteLedger};
use std::collections::BTreeMap;

/// The UI turn a recorded span belongs to, identical for every span family.
const fn span_turn_index(span: &EpisodeWireSpan) -> usize {
    match span.kind {
        EpisodeSpanKind::EnvironmentSocket { turn_index, .. }
        | EpisodeSpanKind::UserPromptSegment { turn_index, .. }
        | EpisodeSpanKind::AssistantRelaySpan { turn_index, .. }
        | EpisodeSpanKind::AssistantCollapsedSpan { turn_index, .. }
        | EpisodeSpanKind::ToolObservation { turn_index, .. } => turn_index,
    }
}

struct SlotRestoreGuard<'a, W: WorkerTransport + ?Sized> {
    worker: &'a mut W,
    caller_slot: String,
    scratch_slots: [String; 2],
}

impl<'a, W: WorkerTransport + ?Sized> SlotRestoreGuard<'a, W> {
    fn enter(worker: &'a mut W) -> Self {
        let caller_slot = worker.active_kv_slot_id().to_owned();
        let ret = format!("{caller_slot}.__claim_c_ret");
        let work = format!("{caller_slot}.__claim_c_work");
        Self {
            worker,
            caller_slot,
            scratch_slots: [ret, work],
        }
    }

    fn worker(&mut self) -> &mut W {
        self.worker
    }

    fn retained_slot(&self) -> &str {
        &self.scratch_slots[0]
    }

    fn work_slot(&self) -> &str {
        &self.scratch_slots[1]
    }
}

impl<W: WorkerTransport + ?Sized> Drop for SlotRestoreGuard<'_, W> {
    fn drop(&mut self) {
        self.worker.select_kv_slot(&self.caller_slot);
        for slot in &self.scratch_slots {
            let _ = self.worker.drop_kv_slot(slot);
        }
    }
}

fn encode_mode_label_tokens_via_worker<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    work_slot: &str,
    mode: Mode,
) -> Result<Vec<(u32, String)>> {
    worker.select_kv_slot(work_slot);
    worker.reset_session()?;
    let full = format!(" {}]", mode.as_str());
    let full_out = worker.prefill_untraced(
        CartridgeBank::OrientTrunk,
        PenOwner::RouterPen,
        NormalizedWireChunk::from_user_prompt_envelope(&full),
        KvPrefillDisposition::ResetSessionKv,
    )?;
    if full_out.token_ids.len() == 1 {
        return Ok(vec![(full_out.token_ids[0], full)]);
    }
    if full_out.token_ids.len() == full.len() && full.is_ascii() {
        return Ok(full_out
            .token_ids
            .into_iter()
            .zip(full.chars().map(|ch| ch.to_string()))
            .collect());
    }
    let word = format!(" {}", mode.as_str());
    worker.reset_session()?;
    let word_out = worker.prefill_untraced(
        CartridgeBank::OrientTrunk,
        PenOwner::RouterPen,
        NormalizedWireChunk::from_user_prompt_envelope(&word),
        KvPrefillDisposition::ResetSessionKv,
    )?;
    let bracket_out = worker.prefill_untraced(
        CartridgeBank::OrientTrunk,
        PenOwner::RouterPen,
        NormalizedWireChunk::from_user_prompt_envelope("]"),
        KvPrefillDisposition::AppendIntraTurnKv,
    )?;
    anyhow::ensure!(
        !word_out.token_ids.is_empty() && bracket_out.token_ids.len() == 1,
        "worker returned unsupported BPE split for mode label {full:?}"
    );
    if word_out.token_ids.len() == 1 {
        return Ok(vec![
            (word_out.token_ids[0], word),
            (bracket_out.token_ids[0], "]".to_owned()),
        ]);
    }
    anyhow::ensure!(
        word_out.token_ids.len() == word.len() && word.is_ascii(),
        "multi-token mode word {word:?} cannot be aligned without piece boundaries"
    );
    let mut out: Vec<(u32, String)> = word_out
        .token_ids
        .into_iter()
        .zip(word.chars().map(|c| c.to_string()))
        .collect();
    out.push((bracket_out.token_ids[0], "]".to_owned()));
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::nursery_cmd) fn diagnose_failed_room_on_worker<W: WorkerTransport + ?Sized>(
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    pre: &FrozenRoom,
    ancestor_wire: &BranchWireHistory,
    ancestor_probes: &[String],
    write_ledger: Option<&SessionDbWriteLedger>,
    inherited_history: &[PublicRoomEvidence],
    session_socket: portia_sql_types::SqlSessionSocket,
    events: &[SessionEvent<DriverObservation>],
    operator_replies: &BTreeMap<usize, portia_core::SessionInterruptReply>,
    abort_diag: Option<&MidTurnAbortDiagnostic>,
    live_spans: &[EpisodeWireSpan],
    settled_live_spans: &[EpisodeWireSpan],
    kv_entry: Option<ParentKvEntry>,
    turn_budget: usize,
    decode_policy: TurnDecodePolicy,
    grading_mode: crate::nursery_cmd::scenario_tree::rubric::GradingMode,
    ask_context: review::AskReviewContext<'_>,
    worker: &mut W,
) -> Result<ClaimCDiagnosis> {
    let (k, observed_mode, m_alt) = pin_diverging_turn_and_oracle_mode(
        tree, node, pre, ancestor_probes, write_ledger, inherited_history, events, operator_replies, abort_diag,
    )?;
    let ui_turn_index = node.depth() + k;
    let prior_events = &events[..k.min(events.len())];
    let bank_policy = worker.bank_resolution_policy();
    let initial_disp = if ancestor_wire.is_empty() {
        KvPrefillDisposition::ResetSessionKv
    } else {
        KvPrefillDisposition::PreserveStatefulSessionKv
    };
    // `FollowObservation` keeps an intra-room `Mode::Ask` operator reply inside the replayed
    // prefix, which `OmitCompletedRoomReply` drops once the room has completed.
    let room_prefix_spans = emit_replay_spans_for_episode_with_policy(
        node.depth(),
        &node.user_prompt,
        initial_disp,
        prior_events,
        &bank_policy,
        FinalAskReplayPolicy::FollowObservation,
        Some(session_socket),
    )?;
    // Exact recorded prefill of the turns preceding the divergence, when the rollout kept it.
    let recorded_prefix_spans: Vec<EpisodeWireSpan> = settled_live_spans
        .iter()
        .filter(|span| span_turn_index(span) < ui_turn_index)
        .cloned()
        .collect();
    let ancestor_spans: Vec<EpisodeWireSpan> =
        ancestor_wire.segments().flatten().cloned().collect();
    let had_non_base_or_warm_history = kv_entry == Some(ParentKvEntry::Resident)
        || ancestor_spans
            .iter()
            .chain(&room_prefix_spans)
            .any(|s| s.resolved_bank != CartridgeBank::Base);

    let mut guard = SlotRestoreGuard::enter(worker);
    let work_slot = guard.work_slot().to_owned();
    let ret_slot = guard.retained_slot().to_owned();
    let label_tokens = encode_mode_label_tokens_via_worker(guard.worker(), &work_slot, m_alt)?;
    let recorded_thinking = if guard.worker().provenance().qwen_turn_wire_style()
        == QwenTurnWireStyle::PostThinkDirect
    {
        extract_recorded_thinking_for_turn(
            live_spans,
            ui_turn_index,
            guard.worker().provenance().qwen_thinking_tokens().think_close,
        )
    } else {
        None
    };

    let replay_adapted_into = |w: &mut W, target_slot: &str| -> Result<()> {
        w.select_kv_slot(target_slot);
        w.reset_session()?;
        let mut disp = KvPrefillDisposition::ResetSessionKv;
        if !ancestor_spans.is_empty() {
            portia_runtime::replay_wire_spans_into_worker(w, &ancestor_spans, disp)?;
            disp = KvPrefillDisposition::AppendIntraTurnKv;
        }
        portia_runtime::replay_wire_spans_into_worker(w, &room_prefix_spans, disp)?;
        Ok(())
    };

    let retained_forced_trial = if observed_mode == Some(m_alt) {
        InterventionTrialOutcome::SkippedAlreadySelectedOracleMode
    } else {
        replay_adapted_into(guard.worker(), &ret_slot)?;
        if !guard.worker().clone_kv_slot(&ret_slot, &work_slot)? {
            replay_adapted_into(guard.worker(), &work_slot)?;
        }
        guard.worker().select_kv_slot(&work_slot);
        let forced = ForcedModeAtTurn::new(ui_turn_index, m_alt, label_tokens.clone())
            .with_recorded_thinking(recorded_thinking);
        if run_trial_continuation(
            tree, node, pre, ancestor_probes, write_ledger, inherited_history, prior_events,
            operator_replies, &room_prefix_spans, ancestor_wire.has_tool_obs, turn_budget,
            decode_policy, grading_mode, ask_context, Some(forced), guard.worker(),
        )? {
            InterventionTrialOutcome::PassedH0
        } else {
            InterventionTrialOutcome::FailedH0
        }
    };

    let fresh_base_control_trial = if !had_non_base_or_warm_history {
        FreshBaseControlOutcome::SkippedPureColdBaseHistory
    } else {
        guard.worker().select_kv_slot(&work_slot);
        guard.worker().reset_session()?;
        let mut disp = KvPrefillDisposition::ResetSessionKv;
        let prefix: &[EpisodeWireSpan] = if recorded_prefix_spans.is_empty() {
            &room_prefix_spans
        } else {
            &recorded_prefix_spans
        };
        for span in ancestor_spans.iter().chain(prefix) {
            if span.text.is_empty() && span.token_ids.is_empty() {
                continue;
            }
            if span.token_ids.is_empty() {
                guard.worker().prefill_untraced(
                    CartridgeBank::Base,
                    span.pen,
                    span.to_wire_chunk(),
                    disp,
                )?;
            } else {
                guard.worker().prefill_token_batches(
                    CartridgeBank::Base,
                    span.pen,
                    std::slice::from_ref(&span.token_ids),
                    disp,
                )?;
            }
            disp = KvPrefillDisposition::AppendIntraTurnKv;
        }
        let forced_on_fresh = match retained_forced_trial {
            InterventionTrialOutcome::PassedH0 => None,
            InterventionTrialOutcome::FailedH0
            | InterventionTrialOutcome::SkippedAlreadySelectedOracleMode => {
                Some(ForcedModeAtTurn::new(ui_turn_index, m_alt, label_tokens))
            }
        };
        if run_trial_continuation(
            tree, node, pre, ancestor_probes, write_ledger, inherited_history, prior_events,
            operator_replies, &room_prefix_spans, ancestor_wire.has_tool_obs, turn_budget,
            decode_policy, grading_mode, ask_context, forced_on_fresh, guard.worker(),
        )? {
            FreshBaseControlOutcome::PassedH0
        } else {
            FreshBaseControlOutcome::FailedH0
        }
    };

    Ok(ClaimCDiagnosis::classify(
        k,
        ui_turn_index,
        observed_mode,
        m_alt,
        retained_forced_trial,
        fresh_base_control_trial,
        had_non_base_or_warm_history,
    ))
}
