//! Thin generic interpreters (`drive_episode_sync`, `drive_episode_async`, `drive_episode_replay`,
//! `replay_episode_from_tape`) and algebraic [`EpisodeReplayTape`] over [`super::coalgebra::EpisodeStep`]
//! (`ADR-05`, `ADR-11`: `Logic ⊥ Driver`).

use super::coalgebra::{
    EpisodeEnvCoalgebra, EpisodeStep, ExecActionDemand, ExecActionReply, ReplayFromSnapshotReply,
    SpliceKvSlotReply,
};
use super::types::SessionResetPolicy;
use super::SessionSummaryReceipt;
use crate::env::{AskWidgetKind, EpisodeObservation};
use crate::error::{Result, RuntimeError};
use crate::stdio_client::{CaptureRequest, CaptureValues, WorkerTransport};
use crate::wire::{EpisodeSpanKind, EpisodeWireSpan};
use portia_core::exo::ExoSpliceReceipt;
use portia_core::machine::{
    ConsumeTokenReply, GenerateSpanDemand, GenerateSpanReply, IndexedContinuation, PrefillDemand,
    PrefillReply, SampleTokenReply,
};
use portia_core::relay::protocol::{ExoIsaTurnOutput, WireProtocol};
use portia_core::relay::{PenSpanRecord, RelayPhase};
use portia_core::{
    CartridgeBank, ExoChannel, GrammarCartridgeSpec, SessionInterruptReply, TOK_END_MESSAGE,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::future::Future;

/// Single external GPU, sandbox, or operator reply recorded along an [`EpisodeStep`] execution (`ADR-11`).
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "effect", content = "reply", rename_all = "snake_case")]
pub enum RecordedEffectReply<Obs, EnvState> {
    Prefill(PrefillReply),
    SampleToken(SampleTokenReply),
    ConsumeToken(ConsumeTokenReply),
    GenerateSpan(GenerateSpanReply),
    ReplayFromSnapshot(ReplayFromSnapshotReply),
    SpliceKvSlot(SpliceKvSlotReply),
    ExecAction(ExecActionReply<Obs, EnvState>),
    Interrupt(SessionInterruptReply),
}

/// Serializable effect-reply tape allowing any live GPU + Docker episode to replay deterministically
/// through the pure [`EpisodeStep`] coalgebra in `< 2 ms` on CPU (`ADR-11`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EpisodeReplayTape<Obs, EnvState>(pub Vec<RecordedEffectReply<Obs, EnvState>>);

impl<Obs, EnvState> EpisodeReplayTape<Obs, EnvState> {
    #[must_use]
    pub const fn new() -> Self {
        Self(Vec::new())
    }
}

impl<Obs, EnvState> Default for EpisodeReplayTape<Obs, EnvState> {
    fn default() -> Self {
        Self::new()
    }
}

fn execute_worker_prefill<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    req: &PrefillDemand,
    is_task_open: bool,
    reset_policy: SessionResetPolicy,
    capture: &CaptureRequest,
) -> Result<PrefillReply> {
    if is_task_open {
        match reset_policy {
            SessionResetPolicy::ResetModelAndEnvSession
            | SessionResetPolicy::ResetKvPreserveDbSession => worker.reset_session()?,
            SessionResetPolicy::PreserveWarmSessionKv => worker.reset_task_state()?,
        }
    }
    if req.token_batches.is_empty() {
        let out = worker.prefill(
            req.resolved_bank,
            req.pen,
            req.chunk.clone(),
            req.kv_disposition,
            capture,
        )?;
        Ok(PrefillReply {
            token_ids: out.token_ids,
            captured_layers: out.captured_layers,
            captured_sites: out.captured_sites,
        })
    } else {
        worker.prefill_token_batches(
            req.resolved_bank,
            req.pen,
            &req.token_batches,
            req.kv_disposition,
        )?;
        let token_ids = req.token_batches.iter().flatten().copied().collect();
        Ok(PrefillReply {
            token_ids,
            captured_layers: BTreeMap::new(),
            captured_sites: BTreeMap::new(),
        })
    }
}

fn execute_worker_generate_span<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    mut req: GenerateSpanDemand,
    fallback_capture: &CaptureRequest,
) -> Result<GenerateSpanReply> {
    let explicit_capture = if req.capture_sites.is_empty() {
        if !fallback_capture.sites.is_empty() {
            req.capture_sites = fallback_capture.sites.clone();
            req.capture_residual = fallback_capture.values.includes_residual();
        }
        None
    } else {
        Some(CaptureRequest {
            layers: Vec::new(),
            sites: req.capture_sites.clone(),
            values: if req.capture_residual {
                CaptureValues::PreMlpAndResidual
            } else {
                CaptureValues::PreMlpOnly
            },
        })
    };
    let capture_ref = explicit_capture.as_ref().unwrap_or(fallback_capture);
    worker.generate_span(req, capture_ref)
}

fn reconstruct_span_reply_from_wire(
    req: &GenerateSpanDemand,
    turn_wire_spans: &[EpisodeWireSpan],
) -> Result<GenerateSpanReply> {
    let mut spans = Vec::with_capacity(turn_wire_spans.len());
    let mut orient_thinking_md = String::new();
    let mut plan_buf = String::new();
    let mut saw_plan = false;
    let mut hud_buf = String::new();
    let mut saw_hud = false;
    let mut observed_channel: Option<ExoChannel> = None;
    let mut observed_plan_channel: Option<ExoChannel> = None;
    let mut plan_header = None;
    let mut payload_plain_tokens = 0usize;
    let mut raw_payload = String::new();
    let mut captured_sites = BTreeMap::new();
    let mut seq_len_after = 0usize;

    for (idx, ws) in turn_wire_spans.iter().enumerate() {
        let EpisodeSpanKind::AssistantRelaySpan {
            span_index, phase, ..
        } = ws.kind
        else {
            return Err(RuntimeError::invalid_transition(
                "expected AssistantRelaySpan during GenerateSpan replay",
            ));
        };
        if span_index != idx {
            return Err(RuntimeError::invalid_transition(format!(
                "non-contiguous AssistantRelaySpan index {span_index} (expected {idx})"
            )));
        }
        seq_len_after += ws.token_ids.len();
        for (site, state) in &ws.captured_sites {
            captured_sites.insert(*site, state.clone());
        }
        match phase {
            RelayPhase::ThinkingBody => {
                let body_str = if ws.token_ids.last() == Some(&TOK_END_MESSAGE) {
                    ws.text.strip_suffix("<|end_message|>").unwrap_or(&ws.text)
                } else {
                    &ws.text
                };
                orient_thinking_md.push_str(body_str);
            }
            RelayPhase::PostModePrefill | RelayPhase::PlanBody => {
                saw_plan = true;
                if let CartridgeBank::ExoPlan(channel) = ws.resolved_bank {
                    observed_plan_channel = Some(channel);
                } else if let Some(CartridgeBank::ExoPlan(channel)) = ws.producer_bank {
                    observed_plan_channel = Some(channel);
                }
                if phase == RelayPhase::PostModePrefill {
                    plan_header = Some(ws.text.as_str());
                }
                let body_str = if ws.token_ids.last() == Some(&TOK_END_MESSAGE) {
                    ws.text.strip_suffix("<|end_message|>").unwrap_or(&ws.text)
                } else {
                    &ws.text
                };
                plan_buf.push_str(body_str);
            }
            RelayPhase::ModeLabel => {
                let [tid] = ws.token_ids.as_slice() else {
                    return Err(RuntimeError::invalid_transition(
                        "recorded ModeLabel span must contain exactly 1 ExoChannel opcode token",
                    ));
                };
                let Some(ch) = ExoChannel::from_token_id(*tid) else {
                    return Err(RuntimeError::invalid_transition(format!(
                        "recorded ModeLabel token {tid} is not an ExoChannel opcode"
                    )));
                };
                observed_channel = Some(ch);
            }
            RelayPhase::PostPlanPrefill => {
                saw_hud = true;
                hud_buf.push_str(&ws.text);
            }
            RelayPhase::PayloadBody => {
                if ws.token_ids.last() == Some(&TOK_END_MESSAGE) {
                    payload_plain_tokens += ws.token_ids.len() - 1;
                    let body_str = ws.text.strip_suffix("<|end_message|>").unwrap_or(&ws.text);
                    raw_payload.push_str(body_str);
                } else {
                    payload_plain_tokens += ws.token_ids.len();
                    raw_payload.push_str(&ws.text);
                }
            }
            RelayPhase::TurnOpenPrefill
            | RelayPhase::PostThinkingPrefill
            | RelayPhase::TurnComplete => {}
        }
        spans.push(PenSpanRecord {
            step_index: idx,
            phase,
            pen: ws.pen,
            producer_bank: ws.producer_bank,
            consumer_bank: ws.resolved_bank,
            text: ws.text.clone(),
            token_ids: ws.token_ids.clone(),
        });
    }

    let channel = observed_channel.ok_or_else(|| {
        RuntimeError::invalid_transition(
            "recorded AssistantRelaySpan block missing ModeLabel ExoChannel opcode",
        )
    })?;
    let branch = req
        .branches
        .iter()
        .find(|b| b.channel == channel)
        .ok_or_else(|| {
            RuntimeError::invalid_transition(format!(
                "recorded ExoChannel {channel:?} did not match any branch in ExoIsaTurnRequestSpec"
            ))
        })?;

    // Historical pivot records label the requested plan bank with the final opcode. When
    // the mounted bank was Base, the harness-authored header identifies the executed gear.
    if let (None, Some(header)) = (observed_plan_channel, plan_header) {
        let mut matches = req.branches.iter().filter(|b| {
            b.plan_gear_shift
                .as_ref()
                .is_some_and(|g| g.section_header_markdown == header)
        });
        if let Some(first) = matches.next() {
            if matches.next().is_some() {
                return Err(RuntimeError::invalid_transition(
                    "recorded Base plan header matches multiple branch gears",
                ));
            }
            observed_plan_channel = Some(first.channel);
        }
    }
    let pre_plan_channel = observed_plan_channel.filter(|&pre_ch| pre_ch != channel);
    let effective_payload = if saw_hud && !hud_buf.is_empty() && raw_payload.starts_with(&hud_buf) {
        &raw_payload[hud_buf.len()..]
    } else {
        raw_payload.as_str()
    };
    let payload_malformed_or_empty = if channel.uses_json_payload() {
        portia_core::exo::decode_strict_json_object(effective_payload).is_err()
    } else {
        effective_payload.trim().is_empty()
    };
    let payload_truncated = payload_malformed_or_empty
        && branch.max_payload_tokens > 0
        && payload_plain_tokens >= branch.max_payload_tokens;
    let exhausted = |phase, budget| {
        if budget == 0 {
            return false;
        }
        let mut sampled = 0;
        for span in spans.iter().filter(|s| s.phase == phase) {
            if span.token_ids.last() == Some(&TOK_END_MESSAGE) {
                return false;
            }
            sampled += span.token_ids.len();
        }
        sampled >= budget
    };
    let plan_channel = observed_plan_channel.unwrap_or(channel);
    let plan_gear = req
        .branches
        .iter()
        .find(|b| b.channel == plan_channel)
        .and_then(|b| b.plan_gear_shift.as_ref());
    let thinking_truncated = exhausted(RelayPhase::ThinkingBody, req.max_orient_thinking_tokens)
        || plan_gear.is_some_and(|g| exhausted(RelayPhase::PlanBody, g.max_plan_tokens));
    Ok(ExoIsaTurnOutput {
        channel,
        pre_plan_channel,
        orient_thinking_md,
        plan_section_md: saw_plan.then_some(plan_buf),
        raw_payload,
        injected_hud: saw_hud.then_some(hud_buf),
        thinking_truncated,
        payload_truncated,
        spans,
        seq_len_after,
        captured_sites,
        l23_clause_attn_mass: Vec::new(),
        v41_whitened_max_lag4_cos: None,
        visit41_anchor_id: None,
        states_blob_sha256: None,
        opcode_logits_13: std::collections::BTreeMap::new(),
        ..ExoIsaTurnOutput::default()
    })
}

/// Replay `tape` through `initial` purely in CPU memory with zero GPU or container dependencies (`ADR-11`).
pub fn replay_episode_from_tape<P, Obs, EnvState>(
    initial: EpisodeStep<P, Obs, EnvState>,
    tape: &EpisodeReplayTape<Obs, EnvState>,
) -> Result<(EnvState, SessionSummaryReceipt, Vec<EpisodeWireSpan>)>
where
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs> + Clone,
{
    let mut cur = initial;
    let mut idx = 0usize;
    loop {
        if let EpisodeStep::Complete {
            env_state,
            receipt,
            spans,
        } = cur
        {
            if idx != tape.0.len() {
                return Err(RuntimeError::invalid_transition(format!(
                    "replay tape has {} unconsumed trailing entries after Complete",
                    tape.0.len() - idx
                )));
            }
            return Ok((env_state, *receipt, spans));
        }
        let Some(recorded) = tape.0.get(idx) else {
            return Err(RuntimeError::invalid_transition(format!(
                "replay tape exhausted early at effect index {idx}"
            )));
        };
        idx += 1;
        cur = match (cur, recorded) {
            (EpisodeStep::Prefill { cont, .. }, RecordedEffectReply::Prefill(r)) => {
                cont.resume(r.clone())?
            }
            (EpisodeStep::SampleToken { cont, .. }, RecordedEffectReply::SampleToken(r)) => {
                cont.resume(r.clone())?
            }
            (EpisodeStep::ConsumeToken { cont, .. }, RecordedEffectReply::ConsumeToken(r)) => {
                cont.resume(r.clone())?
            }
            (EpisodeStep::GenerateSpan { cont, .. }, RecordedEffectReply::GenerateSpan(r)) => {
                cont.resume(r.clone())?
            }
            (
                EpisodeStep::ReplayFromSnapshot { cont, .. },
                RecordedEffectReply::ReplayFromSnapshot(r),
            ) => cont.resume(r.clone())?,
            (EpisodeStep::SpliceKvSlot { cont, .. }, RecordedEffectReply::SpliceKvSlot(r)) => {
                cont.resume(r.clone())?
            }
            (EpisodeStep::ExecAction { cont, .. }, RecordedEffectReply::ExecAction(r)) => {
                cont.resume(r.clone())?
            }
            (EpisodeStep::SuspendedAsk { cont, .. }, RecordedEffectReply::Interrupt(r)) => {
                cont.resume(r.clone())?
            }
            (_, other) => {
                let kind = match other {
                    RecordedEffectReply::Prefill(_) => "prefill",
                    RecordedEffectReply::SampleToken(_) => "sample_token",
                    RecordedEffectReply::ConsumeToken(_) => "consume_token",
                    RecordedEffectReply::GenerateSpan(_) => "generate_span",
                    RecordedEffectReply::ReplayFromSnapshot(_) => "replay_from_snapshot",
                    RecordedEffectReply::SpliceKvSlot(_) => "splice_kv_slot",
                    RecordedEffectReply::ExecAction(_) => "exec_action",
                    RecordedEffectReply::Interrupt(_) => "interrupt",
                };
                return Err(RuntimeError::invalid_transition(format!(
                    "replay tape effect mismatch at index {}: unexpected reply variant `{kind}`",
                    idx - 1
                )));
            }
        };
    }
}

/// Drive a pure [`EpisodeStep`] coalgebra synchronously against any [`WorkerTransport`],
/// optionally recording every effect reply into `tape` (`ADR-05`, `ADR-11`).
pub fn drive_episode_sync<P, EnvState, W>(
    initial: EpisodeStep<P, EnvState::Observation, EnvState>,
    worker: &mut W,
    mut exec_fn: impl FnMut(
        EnvState,
        &ExecActionDemand<P>,
    ) -> Result<(EnvState, EnvState::Observation)>,
    mut ask_handler: impl FnMut(&AskWidgetKind, &str) -> Result<SessionInterruptReply>,
    mut tape: Option<&mut EpisodeReplayTape<EnvState::Observation, EnvState>>,
) -> Result<(EnvState, SessionSummaryReceipt, Vec<EpisodeWireSpan>)>
where
    P: WireProtocol,
    EnvState: EpisodeEnvCoalgebra<P> + Clone,
    W: WorkerTransport + ?Sized,
{
    let mut cur = initial;
    loop {
        match cur {
            EpisodeStep::Prefill { req, cont } => {
                let is_task_open = cont.turn_cont.is_none()
                    && cont.ledger.spans.is_empty()
                    && matches!(cont.span_kind, EpisodeSpanKind::UserPromptSegment { .. });
                let reply = execute_worker_prefill(
                    worker,
                    &req,
                    is_task_open,
                    cont.ledger.config.reset_policy,
                    &cont.ledger.config.capture,
                )?;
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::Prefill(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::SampleToken { req, cont } => {
                let grammar_spec = match (&req.grammar_spec, req.requested_bank) {
                    (Some(GrammarCartridgeSpec::Unconstrained), CartridgeBank::ModePayload(m)) => {
                        Some(
                            worker
                                .manifest_mode_grammar(m)
                                .unwrap_or(GrammarCartridgeSpec::Unconstrained),
                        )
                    }
                    (other, _) => other.clone(),
                };
                let out = worker.sample_token(
                    req.resolved_bank,
                    req.pen,
                    req.phase,
                    req.allowed_token_ids,
                    grammar_spec,
                )?;
                let reply = SampleTokenReply {
                    token_id: out.token_id,
                    token_piece: out.token_piece,
                    token_ids: out.token_ids,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::SampleToken(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::ConsumeToken { req, cont } => {
                let out = worker.consume_token(
                    req.resolved_bank,
                    req.pen,
                    req.token_id,
                    &cont.ledger.config.capture,
                )?;
                let reply = ConsumeTokenReply {
                    token_ids: out.token_ids,
                    captured_layers: out.captured_layers,
                    captured_sites: out.captured_sites,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::ConsumeToken(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::GenerateSpan { req, cont } => {
                let reply =
                    execute_worker_generate_span(worker, req, &cont.ledger.config.capture)?;
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::GenerateSpan(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::ReplayFromSnapshot { req, cont } => {
                let out = worker.replay_from_snapshot_with_sha(
                    req.snapshot_id,
                    req.prefix_unchanged_tokens,
                    req.expected_prefix_sha256,
                    req.suffix_spans,
                    req.save_post_replay_snapshot,
                )?;
                let reply = ReplayFromSnapshotReply {
                    snapshot_id: out.snapshot_id,
                    prefix_unchanged_tokens: out.prefix_unchanged_tokens,
                    replayed_suffix_tokens: out.replayed_suffix_tokens,
                    seq_len_after: out.seq_len_after,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::ReplayFromSnapshot(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::SpliceKvSlot { req, cont } => {
                let out = worker.splice_kv_slot(
                    req.splice,
                    req.replacement_spans,
                    req.save_post_splice_snapshot,
                )?;
                let reply = SpliceKvSlotReply {
                    receipt: out.receipt,
                    seq_len_after: out.seq_len_after,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::SpliceKvSlot(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::ExecAction {
                req,
                env_state,
                cont,
            } => {
                let (next_env, observation) = exec_fn(env_state, &req)?;
                let reply = ExecActionReply {
                    env_state: next_env,
                    observation,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::ExecAction(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::SuspendedAsk {
                widget,
                ask_payload,
                cont,
            } => {
                let reply = ask_handler(&widget, &ask_payload)?;
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::Interrupt(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::Complete {
                env_state,
                receipt,
                spans,
            } => {
                return Ok((env_state, *receipt, spans));
            }
        }
    }
}

/// Drive a pure [`EpisodeStep`] coalgebra asynchronously (`tokio` / container sandbox callers),
/// optionally recording every effect reply into `tape` (`ADR-05`, `ADR-11`).
pub async fn drive_episode_async<P, Obs, EnvState, W, ExecFut, AskFut>(
    initial: EpisodeStep<P, Obs, EnvState>,
    worker: &mut W,
    mut exec_fn: impl FnMut(EnvState, &ExecActionDemand<P>) -> ExecFut,
    mut ask_fn: impl FnMut(AskWidgetKind, String) -> AskFut,
    mut tape: Option<&mut EpisodeReplayTape<Obs, EnvState>>,
) -> std::result::Result<(EnvState, SessionSummaryReceipt, Vec<EpisodeWireSpan>), RuntimeError>
where
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs> + Clone,
    W: WorkerTransport + Send + ?Sized,
    ExecFut: Future<Output = std::result::Result<(EnvState, Obs), RuntimeError>>,
    AskFut: Future<Output = std::result::Result<SessionInterruptReply, RuntimeError>>,
{
    let mut cur = initial;
    loop {
        match cur {
            EpisodeStep::Prefill { req, cont } => {
                let is_task_open = cont.turn_cont.is_none()
                    && cont.ledger.spans.is_empty()
                    && matches!(cont.span_kind, EpisodeSpanKind::UserPromptSegment { .. });
                let reply = execute_worker_prefill(
                    worker,
                    &req,
                    is_task_open,
                    cont.ledger.config.reset_policy,
                    &cont.ledger.config.capture,
                )?;
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::Prefill(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::SampleToken { req, cont } => {
                let grammar_spec = match (&req.grammar_spec, req.requested_bank) {
                    (Some(GrammarCartridgeSpec::Unconstrained), CartridgeBank::ModePayload(m)) => {
                        Some(
                            worker
                                .manifest_mode_grammar(m)
                                .unwrap_or(GrammarCartridgeSpec::Unconstrained),
                        )
                    }
                    (other, _) => other.clone(),
                };
                let out = worker.sample_token(
                    req.resolved_bank,
                    req.pen,
                    req.phase,
                    req.allowed_token_ids,
                    grammar_spec,
                )?;
                let reply = SampleTokenReply {
                    token_id: out.token_id,
                    token_piece: out.token_piece,
                    token_ids: out.token_ids,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::SampleToken(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::ConsumeToken { req, cont } => {
                let out = worker.consume_token(
                    req.resolved_bank,
                    req.pen,
                    req.token_id,
                    &cont.ledger.config.capture,
                )?;
                let reply = ConsumeTokenReply {
                    token_ids: out.token_ids,
                    captured_layers: out.captured_layers,
                    captured_sites: out.captured_sites,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::ConsumeToken(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::GenerateSpan { req, cont } => {
                let reply =
                    execute_worker_generate_span(worker, req, &cont.ledger.config.capture)?;
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::GenerateSpan(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::ReplayFromSnapshot { req, cont } => {
                let out = worker.replay_from_snapshot_with_sha(
                    req.snapshot_id,
                    req.prefix_unchanged_tokens,
                    req.expected_prefix_sha256,
                    req.suffix_spans,
                    req.save_post_replay_snapshot,
                )?;
                let reply = ReplayFromSnapshotReply {
                    snapshot_id: out.snapshot_id,
                    prefix_unchanged_tokens: out.prefix_unchanged_tokens,
                    replayed_suffix_tokens: out.replayed_suffix_tokens,
                    seq_len_after: out.seq_len_after,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::ReplayFromSnapshot(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::SpliceKvSlot { req, cont } => {
                let out = worker.splice_kv_slot(
                    req.splice,
                    req.replacement_spans,
                    req.save_post_splice_snapshot,
                )?;
                let reply = SpliceKvSlotReply {
                    receipt: out.receipt,
                    seq_len_after: out.seq_len_after,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::SpliceKvSlot(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::ExecAction {
                req,
                env_state,
                cont,
            } => {
                let (next_env, observation) = exec_fn(env_state, &req).await?;
                let reply = ExecActionReply {
                    env_state: next_env,
                    observation,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::ExecAction(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::SuspendedAsk {
                widget,
                ask_payload,
                cont,
            } => {
                let reply = ask_fn(widget, ask_payload).await?;
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::Interrupt(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::Complete {
                env_state,
                receipt,
                spans,
            } => {
                return Ok((env_state, *receipt, spans));
            }
        }
    }
}

/// Deterministically step a live domain environment against a recorded [`EpisodeWireSpan`] trace
/// offline with `0` GPU worker calls, verifying span-by-span bank/pen/wire parity (`Option A`).
pub fn drive_episode_replay<P, Obs, EnvState>(
    initial: EpisodeStep<P, Obs, EnvState>,
    recorded_spans: &[EpisodeWireSpan],
    mut exec_fn: impl FnMut(EnvState, &ExecActionDemand<P>) -> Result<(EnvState, Obs)>,
    mut ask_handler: impl FnMut(&AskWidgetKind, &str) -> Result<SessionInterruptReply>,
) -> std::result::Result<(EnvState, SessionSummaryReceipt), RuntimeError>
where
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
{
    let mut cur = initial;
    let mut span_cursor = 0usize;

    loop {
        match cur {
            EpisodeStep::Prefill { req, cont } => {
                let Some(rec) = recorded_spans.get(span_cursor) else {
                    return Err(RuntimeError::invalid_transition(format!(
                        "recorded_spans exhausted before Prefill at cursor {span_cursor}"
                    )));
                };
                span_cursor += 1;
                if rec.kind != cont.span_kind
                    || rec.pen != req.pen
                    || rec.requested_bank != req.requested_bank
                    || rec.resolved_bank != req.resolved_bank
                {
                    return Err(RuntimeError::invalid_transition(format!(
                        "Prefill span mismatch at cursor {}: expected ({:?}, {:?}, {:?}->{:?}), got ({:?}, {:?}, {:?}->{:?})",
                        span_cursor - 1,
                        cont.span_kind,
                        req.pen,
                        req.requested_bank,
                        req.resolved_bank,
                        rec.kind,
                        rec.pen,
                        rec.requested_bank,
                        rec.resolved_bank,
                    )));
                }
                if req.token_batches.is_empty() && rec.text != req.chunk.as_str() {
                    return Err(RuntimeError::invalid_transition(format!(
                        "Prefill text mismatch at cursor {}",
                        span_cursor - 1
                    )));
                }
                let reply = PrefillReply {
                    token_ids: rec.token_ids.clone(),
                    captured_layers: rec.captured_layers.clone(),
                    captured_sites: rec.captured_sites.clone(),
                };
                cur = cont.resume(reply)?;
            }
            EpisodeStep::SampleToken { req, cont } => {
                let Some(rec) = recorded_spans.get(span_cursor) else {
                    return Err(RuntimeError::invalid_transition(format!(
                        "recorded_spans exhausted before SampleToken at cursor {span_cursor}"
                    )));
                };
                span_cursor += 1;
                let EpisodeSpanKind::AssistantRelaySpan { phase, .. } = rec.kind else {
                    return Err(RuntimeError::invalid_transition(format!(
                        "expected AssistantRelaySpan for SampleToken at cursor {}",
                        span_cursor - 1
                    )));
                };
                if phase != req.phase
                    || rec.pen != req.pen
                    || rec.producer_bank != Some(req.resolved_bank)
                {
                    return Err(RuntimeError::invalid_transition(format!(
                        "SampleToken span mismatch at cursor {}",
                        span_cursor - 1
                    )));
                }
                let token_id = rec.token_ids.first().copied().ok_or_else(|| {
                    RuntimeError::invalid_transition("recorded trunk span has empty token_ids")
                })?;
                let after_sample = cont.resume(SampleTokenReply {
                    token_id,
                    token_piece: rec.text.clone(),
                    token_ids: rec.token_ids.clone(),
                })?;
                let EpisodeStep::ConsumeToken {
                    req: cons_req,
                    cont: cons_cont,
                } = after_sample
                else {
                    return Err(RuntimeError::invalid_transition(
                        "SampleToken continuation did not transition to ConsumeToken",
                    ));
                };
                if rec.requested_bank != cons_req.requested_bank
                    || rec.resolved_bank != cons_req.resolved_bank
                    || rec.pen != cons_req.pen
                {
                    return Err(RuntimeError::invalid_transition(format!(
                        "ConsumeToken bank/pen mismatch at cursor {}",
                        span_cursor - 1
                    )));
                }
                cur = cons_cont.resume(ConsumeTokenReply {
                    token_ids: rec.token_ids.clone(),
                    captured_layers: rec.captured_layers.clone(),
                    captured_sites: rec.captured_sites.clone(),
                })?;
            }
            EpisodeStep::ConsumeToken { req, cont } => {
                let Some(rec) = recorded_spans.get(span_cursor) else {
                    return Err(RuntimeError::invalid_transition(format!(
                        "recorded_spans exhausted before ConsumeToken at cursor {span_cursor}"
                    )));
                };
                span_cursor += 1;
                if rec.requested_bank != req.requested_bank
                    || rec.resolved_bank != req.resolved_bank
                    || rec.pen != req.pen
                {
                    return Err(RuntimeError::invalid_transition(format!(
                        "ConsumeToken mismatch at cursor {}",
                        span_cursor - 1
                    )));
                }
                cur = cont.resume(ConsumeTokenReply {
                    token_ids: rec.token_ids.clone(),
                    captured_layers: rec.captured_layers.clone(),
                    captured_sites: rec.captured_sites.clone(),
                })?;
            }
            EpisodeStep::GenerateSpan { req, cont } => {
                let ui_turn_idx = cont.ledger.config.base_ui_turn_index + cont.ledger.turn_index;
                let count = recorded_spans[span_cursor..]
                    .iter()
                    .take_while(|s| {
                        matches!(
                            s.kind,
                            EpisodeSpanKind::AssistantRelaySpan { turn_index, .. }
                                if turn_index == ui_turn_idx
                        )
                    })
                    .count();
                if count == 0 {
                    return Err(RuntimeError::invalid_transition(format!(
                        "missing AssistantRelaySpan block for GenerateSpan turn {ui_turn_idx} at cursor {span_cursor}"
                    )));
                }
                let turn_slice = &recorded_spans[span_cursor..span_cursor + count];
                span_cursor += count;
                let reply = reconstruct_span_reply_from_wire(&req, turn_slice)?;
                cur = cont.resume(reply)?;
            }
            EpisodeStep::ReplayFromSnapshot { req, cont } => {
                let replayed_suffix_tokens: usize =
                    req.suffix_spans.iter().map(|s| s.token_ids.len()).sum();
                let seq_len_after = req.prefix_unchanged_tokens + replayed_suffix_tokens;
                cur = cont.resume(ReplayFromSnapshotReply {
                    snapshot_id: req.snapshot_id,
                    prefix_unchanged_tokens: req.prefix_unchanged_tokens,
                    replayed_suffix_tokens,
                    seq_len_after,
                })?;
            }
            EpisodeStep::SpliceKvSlot { req, cont } => {
                let recompute_from = req
                    .splice
                    .prefix_unchanged_tokens
                    .saturating_sub(req.splice.collar_tokens);
                let replacement_tokens: usize = req
                    .replacement_spans
                    .iter()
                    .map(|s| s.token_ids.len())
                    .sum();
                let seq_len_after = recompute_from + replacement_tokens;
                let tokens_saved = req
                    .splice
                    .old_suffix_start_token
                    .saturating_sub(req.splice.new_suffix_start_token);
                cur = cont.resume(SpliceKvSlotReply {
                    receipt: ExoSpliceReceipt {
                        regime: req.splice.regime,
                        prefix_unchanged_tokens: req.splice.prefix_unchanged_tokens,
                        old_suffix_start_token: req.splice.old_suffix_start_token,
                        new_suffix_start_token: req.splice.new_suffix_start_token,
                        collar_recompute_tokens: req.splice.collar_tokens,
                        tokens_saved,
                    },
                    seq_len_after,
                })?;
            }
            EpisodeStep::ExecAction {
                req,
                env_state,
                cont,
            } => {
                let (next_env, observation) = exec_fn(env_state, &req)?;
                cur = cont.resume(ExecActionReply {
                    env_state: next_env,
                    observation,
                })?;
            }
            EpisodeStep::SuspendedAsk {
                widget,
                ask_payload,
                cont,
            } => {
                let reply = ask_handler(&widget, &ask_payload)?;
                cur = cont.resume(reply)?;
            }
            EpisodeStep::Complete {
                env_state,
                receipt,
                spans,
            } => {
                if span_cursor != recorded_spans.len() || spans.as_slice() != recorded_spans {
                    return Err(RuntimeError::invalid_transition(format!(
                        "replayed EpisodeWireSpan trace diverged from recorded_spans (consumed {span_cursor}/{})",
                        recorded_spans.len()
                    )));
                }
                return Ok((env_state, *receipt));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::exo::{
        ExoIsaBranchSpec, ExoSamplingParams, TmlReasoningEffort, TOK_CONTENT_THINKING,
        TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
    };
    use portia_core::{ExoRoleStance, PenOwner};

    #[test]
    fn reconstruct_span_reply_uses_sampled_tokens_and_executed_plan_budget() {
        let role_bank = CartridgeBank::ExoRole(ExoRoleStance::Implementer);
        let mut req = GenerateSpanDemand {
            role_stance_bank: role_bank,
            orient_bank: CartridgeBank::OrientTrunk,
            effort: TmlReasoningEffort::XHigh099,
            max_orient_thinking_tokens: 2,
            branches: vec![ExoIsaBranchSpec {
                channel: ExoChannel::Respond,
                plan_gear_shift: None,
                payload_bank: CartridgeBank::ExoPayload(ExoChannel::Respond),
                payload_grammar: GrammarCartridgeSpec::Unconstrained,
                max_payload_tokens: 64,
                prefill_hud_text: None,
            }],
            visit41_deflator: None,
            sampling: ExoSamplingParams::default(),
            kv_slot: None,
            save_pre_turn_snapshot: None,
            save_post_turn_snapshot: None,
            capture_sites: Vec::new(),
            capture_residual: false,
            clause_token_spans: Vec::new(),
            capture_anchor_kinds: Vec::new(),
            states_safetensors_out: None,
            emit_states_blob: false,
        };

        let mk_span = |idx: usize,
                       phase: RelayPhase,
                       pen: PenOwner,
                       prod: Option<CartridgeBank>,
                       cons: CartridgeBank,
                       text: &str,
                       tids: Vec<u32>| EpisodeWireSpan {
            kind: EpisodeSpanKind::AssistantRelaySpan {
                turn_index: 0,
                span_index: idx,
                phase,
            },
            pen,
            requested_bank: cons,
            resolved_bank: cons,
            producer_bank: prod,
            inferred_mode: None,
            text: text.to_string(),
            token_ids: tids,
            captured_layers: BTreeMap::new(),
            captured_sites: BTreeMap::new(),
        };

        let turn_spans = vec![
            mk_span(
                0,
                RelayPhase::TurnOpenPrefill,
                PenOwner::HarnessPen,
                None,
                role_bank,
                "<|message_model|><|content_thinking|>",
                vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
            ),
            mk_span(
                1,
                RelayPhase::ThinkingBody,
                PenOwner::PayloadPen,
                Some(role_bank),
                role_bank,
                "truncated cot",
                vec![101, 102],
            ),
            mk_span(
                2,
                RelayPhase::PostThinkingPrefill,
                PenOwner::HarnessPen,
                None,
                CartridgeBank::OrientTrunk,
                "<|end_message|><|message_model|>",
                vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
            ),
            mk_span(
                3,
                RelayPhase::ModeLabel,
                PenOwner::RouterPen,
                Some(CartridgeBank::OrientTrunk),
                CartridgeBank::OrientTrunk,
                ExoChannel::Respond.token_str(),
                vec![ExoChannel::Respond.token_id()],
            ),
            mk_span(
                4,
                RelayPhase::PayloadBody,
                PenOwner::PayloadPen,
                Some(CartridgeBank::ExoPayload(ExoChannel::Respond)),
                CartridgeBank::Base,
                r#"{"summary":"done"}<|end_message|>"#,
                vec![201, TOK_END_MESSAGE],
            ),
            mk_span(
                5,
                RelayPhase::TurnComplete,
                PenOwner::HarnessPen,
                None,
                CartridgeBank::Base,
                "<|content_model_end_sampling|>",
                vec![TOK_MODEL_END_SAMPLING],
            ),
        ];

        let reply = reconstruct_span_reply_from_wire(&req, &turn_spans).expect("reconstruct");
        assert_eq!(reply.channel, ExoChannel::Respond);
        assert_eq!(reply.raw_payload, r#"{"summary":"done"}"#);
        assert!(reply.thinking_truncated);
        req.max_orient_thinking_tokens = 3;
        assert!(
            !reconstruct_span_reply_from_wire(&req, &turn_spans)
                .unwrap()
                .thinking_truncated
        );

        // Edit planned on an unmounted bank before the final Respond opcode was chosen.
        let mut edit = req.branches[0].clone();
        edit.channel = ExoChannel::Edit;
        edit.plan_gear_shift = Some(portia_core::exo::ExoPlanGearShiftSpec {
            plan_bank: CartridgeBank::ExoPlan(ExoChannel::Edit),
            section_header_markdown: "## Edit Plan\n".to_string(),
            max_plan_tokens: 2,
            arm_visit41_deflator: false,
        });
        req.branches[0].plan_gear_shift = Some(portia_core::exo::ExoPlanGearShiftSpec {
            plan_bank: CartridgeBank::ExoPlan(ExoChannel::Respond),
            section_header_markdown: "## Respond Plan\n".to_string(),
            max_plan_tokens: 5,
            arm_visit41_deflator: false,
        });
        req.branches.push(edit);
        let mut pivot = turn_spans;
        let mut header = mk_span(
            2,
            RelayPhase::PostModePrefill,
            PenOwner::HarnessPen,
            None,
            CartridgeBank::Base,
            "## Edit Plan\n",
            vec![301, 302, 303],
        );
        let mut body = mk_span(
            3,
            RelayPhase::PlanBody,
            PenOwner::PayloadPen,
            Some(CartridgeBank::Base),
            CartridgeBank::Base,
            "plan",
            vec![401],
        );
        let recorded_request = CartridgeBank::ExoPlan(ExoChannel::Respond);
        header.requested_bank = recorded_request;
        body.requested_bank = recorded_request;
        pivot.splice(2..2, [header, body]);
        for (idx, span) in pivot.iter_mut().enumerate() {
            if let EpisodeSpanKind::AssistantRelaySpan { span_index, .. } = &mut span.kind {
                *span_index = idx;
            }
        }
        let reply = reconstruct_span_reply_from_wire(&req, &pivot).unwrap();
        assert_eq!(reply.pre_plan_channel, Some(ExoChannel::Edit));
        assert!(!reply.thinking_truncated);
        pivot[3].token_ids.push(402);
        assert!(
            reconstruct_span_reply_from_wire(&req, &pivot)
                .unwrap()
                .thinking_truncated
        );
        pivot[3].token_ids.push(TOK_END_MESSAGE);
        pivot[3].text.push_str("<|end_message|>");
        assert!(
            !reconstruct_span_reply_from_wire(&req, &pivot)
                .unwrap()
                .thinking_truncated
        );

        req.branches[0]
            .plan_gear_shift
            .as_mut()
            .unwrap()
            .section_header_markdown = "## Edit Plan\n".to_string();
        assert!(reconstruct_span_reply_from_wire(&req, &pivot).is_err());
    }
}
