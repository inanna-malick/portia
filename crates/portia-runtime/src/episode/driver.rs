//! Thin generic interpreters (`drive_episode_sync`, `drive_episode_async`, `drive_episode_replay`,
//! `replay_episode_from_tape`) and algebraic [`EpisodeReplayTape`] over [`super::coalgebra::EpisodeStep`]
//! (`ADR-05`, `ADR-11`: `Logic ⊥ Driver`).

use super::coalgebra::{
    EpisodeEnvCoalgebra, EpisodeStep, ExecActionDemand, ExecActionReply, ReplayFromSnapshotReply,
};
use super::types::SessionResetPolicy;
use super::SessionSummaryReceipt;
use crate::env::{AskWidgetKind, EpisodeObservation};
use crate::error::{Result, RuntimeError};
use crate::stdio_client::{CaptureRequest, CaptureValues, WorkerTransport};
use crate::wire::{EpisodeSpanKind, EpisodeWireSpan};
use portia_core::exo::{RoutedSpanBranch, TmlRouteTag, TmlToolCallWire};
use portia_core::machine::{
    ConsumeTokenReply, GenerateSpanDemand, GenerateSpanReply, IndexedContinuation, PrefillDemand,
    PrefillReply, SampleTokenReply,
};
use portia_core::relay::protocol::{InklingSpanTurnOutput, WireProtocol};
use portia_core::relay::{PenSpanRecord, RelayPhase};
use portia_core::{
    CartridgeBank, ExoChannel, GrammarCartridgeSpec, SessionInterruptReply, TOK_CONTENT_TEXT,
    TOK_END_MESSAGE, TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT, TOK_MODEL_END_SAMPLING,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::future::Future;

/// Single external GPU, sandbox, or operator reply recorded along an [`EpisodeStep`] execution (`ADR-11`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "effect", content = "reply", rename_all = "snake_case")]
pub enum RecordedEffectReply<Obs, EnvState> {
    Prefill(PrefillReply),
    SampleToken(SampleTokenReply),
    ConsumeToken(ConsumeTokenReply),
    GenerateSpan(GenerateSpanReply),
    ReplayFromSnapshot(ReplayFromSnapshotReply),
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
            SessionResetPolicy::ResetModelAndEnvSession => worker.reset_session()?,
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
    req: GenerateSpanDemand,
    fallback_capture: &CaptureRequest,
) -> Result<GenerateSpanReply> {
    let explicit_capture = if req.capture_sites.is_empty() {
        None
    } else {
        Some(CaptureRequest {
            layers: Vec::new(),
            sites: req.capture_sites,
            values: if req.capture_residual {
                CaptureValues::PreMlpAndResidual
            } else {
                CaptureValues::PreMlpOnly
            },
        })
    };
    let capture_ref = explicit_capture.as_ref().unwrap_or(fallback_capture);
    let out = worker.generate_span(
        req.orient_bank,
        req.thinking_phase,
        req.routed_branches,
        req.temperature,
        req.seed,
        req.save_pre_turn_snapshot,
        req.save_post_turn_snapshot,
        capture_ref,
    )?;
    Ok(InklingSpanTurnOutput {
        selected_branch_id: out.selected_branch_id,
        thinking_token_ids: out.thinking_token_ids,
        thinking_text: out.thinking_text,
        thinking_truncated: out.thinking_truncated,
        thinking_stripped_from_kv: out.thinking_stripped_from_kv,
        header_token_ids: out.header_token_ids,
        payload_token_ids: out.payload_token_ids,
        payload_text: out.payload_text,
        close_token_ids: out.close_token_ids,
        seq_len_after: out.seq_len_after,
        spans: out.spans,
        captured_sites: out.captured_sites,
    })
}

fn reconstruct_span_reply_from_wire(
    req: &GenerateSpanDemand,
    turn_wire_spans: &[EpisodeWireSpan],
) -> Result<GenerateSpanReply> {
    let mut spans = Vec::with_capacity(turn_wire_spans.len());
    let mut thinking_token_ids = Vec::new();
    let mut thinking_text = String::new();
    let mut has_thinking_spans = false;
    let mut mode_label_tokens = Vec::new();
    let mut payload_token_ids = Vec::new();
    let mut raw_payload_text = String::new();
    let mut close_token_ids = Vec::new();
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
                has_thinking_spans = true;
                thinking_token_ids.extend_from_slice(&ws.token_ids);
                thinking_text.push_str(&ws.text);
            }
            RelayPhase::PostThinkingPrefill => {
                has_thinking_spans = true;
            }
            RelayPhase::ModeLabel => {
                mode_label_tokens.extend_from_slice(&ws.token_ids);
            }
            RelayPhase::PayloadBody => {
                if ws.token_ids.last() == Some(&TOK_END_MESSAGE) {
                    payload_token_ids.extend_from_slice(&ws.token_ids[..ws.token_ids.len() - 1]);
                    close_token_ids.push(TOK_END_MESSAGE);
                    let body_str = ws
                        .text
                        .strip_suffix(TmlRouteTag::InvokeToolJson.close_token_str())
                        .unwrap_or(&ws.text);
                    raw_payload_text.push_str(body_str);
                } else {
                    payload_token_ids.extend_from_slice(&ws.token_ids);
                    raw_payload_text.push_str(&ws.text);
                }
            }
            RelayPhase::TurnComplete => {
                if ws.token_ids.as_slice() == [TOK_MODEL_END_SAMPLING] {
                    close_token_ids.push(TOK_MODEL_END_SAMPLING);
                }
            }
            RelayPhase::TurnOpenPrefill
            | RelayPhase::PostModePrefill
            | RelayPhase::PlanBody
            | RelayPhase::PostPlanPrefill => {}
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

    let route_pos = mode_label_tokens
        .iter()
        .position(|&t| {
            matches!(
                t,
                TOK_CONTENT_TEXT | TOK_INVOKE_TOOL_JSON | TOK_INVOKE_TOOL_TEXT
            )
        })
        .ok_or_else(|| {
            RuntimeError::invalid_transition(
                "recorded ModeLabel span missing tml_v0 route opener token",
            )
        })?;
    let route = match mode_label_tokens[route_pos] {
        TOK_CONTENT_TEXT => TmlRouteTag::ContentText,
        TOK_INVOKE_TOOL_JSON => TmlRouteTag::InvokeToolJson,
        TOK_INVOKE_TOOL_TEXT => TmlRouteTag::InvokeToolText,
        _ => unreachable!(),
    };
    let header_after_route = &mode_label_tokens[route_pos + 1..];

    let matches_branch = |b: &RoutedSpanBranch| -> bool {
        if b.route != route {
            return false;
        }
        if !b.header_token_ids.is_empty() && b.header_token_ids.as_slice() != header_after_route {
            return false;
        }
        match route {
            TmlRouteTag::ContentText | TmlRouteTag::InvokeToolText => true,
            TmlRouteTag::InvokeToolJson => {
                let cand = if b.header_prefix_text.is_empty()
                    || raw_payload_text.starts_with(&b.header_prefix_text)
                {
                    raw_payload_text.clone()
                } else {
                    format!("{}{}", b.header_prefix_text, raw_payload_text)
                };
                let Ok(call) = TmlToolCallWire::parse_strict(&cand) else {
                    return false;
                };
                match ExoChannel::parse_flexible(&call.name) {
                    Some(ch) => match ExoChannel::parse_flexible(&b.branch_id) {
                        Some(exp) => ch == exp,
                        None => true,
                    },
                    None => false,
                }
            }
        }
    };

    let selected_branch = req
        .routed_branches
        .iter()
        .find(|b| matches_branch(b))
        .ok_or_else(|| {
            RuntimeError::invalid_transition(
                "recorded AssistantRelaySpan block did not match any routed branch",
            )
        })?;

    let payload_text = if selected_branch.header_prefix_text.is_empty()
        || raw_payload_text.starts_with(&selected_branch.header_prefix_text)
    {
        raw_payload_text
    } else {
        format!("{}{}", selected_branch.header_prefix_text, raw_payload_text)
    };

    let thinking_truncated = req
        .thinking_phase
        .as_ref()
        .is_some_and(|tp| tp.strip_completed_thinking_from_kv && has_thinking_spans);
    let thinking_stripped_from_kv = req.thinking_phase.is_some() && !has_thinking_spans;
    Ok(InklingSpanTurnOutput {
        selected_branch_id: selected_branch.branch_id.clone(),
        thinking_token_ids,
        thinking_text,
        thinking_truncated,
        thinking_stripped_from_kv,
        header_token_ids: mode_label_tokens,
        payload_token_ids,
        payload_text,
        close_token_ids,
        seq_len_after,
        spans,
        captured_sites,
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
                let out = worker.replay_from_snapshot(
                    req.snapshot_id,
                    req.prefix_unchanged_tokens,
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
                let out = worker.replay_from_snapshot(
                    req.snapshot_id,
                    req.prefix_unchanged_tokens,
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
        ThinkingSpanSpec, TmlReasoningEffort, TOK_CONTENT_THINKING, TOK_MESSAGE_MODEL,
    };
    use portia_core::{PenOwner, RoleStance};

    #[test]
    fn reconstruct_span_reply_preserves_truncated_thinking_under_strip_policy() {
        let req = GenerateSpanDemand {
            orient_bank: CartridgeBank::OrientTrunk,
            thinking_phase: Some(ThinkingSpanSpec {
                bank: CartridgeBank::RoleStance(RoleStance::Implementer),
                effort: TmlReasoningEffort::HIGH,
                max_tokens: 32,
                strip_completed_thinking_from_kv: true,
            }),
            routed_branches: vec![RoutedSpanBranch {
                branch_id: "content_text".to_string(),
                route: TmlRouteTag::ContentText,
                header_prefix_text: String::new(),
                header_token_ids: Vec::new(),
                payload_bank: CartridgeBank::Base,
                grammar_spec: GrammarCartridgeSpec::Unconstrained,
                max_payload_tokens: 64,
            }],
            temperature: None,
            seed: None,
            save_pre_turn_snapshot: None,
            save_post_turn_snapshot: None,
            capture_sites: Vec::new(),
            capture_residual: false,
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

        let role_bank = CartridgeBank::RoleStance(RoleStance::Implementer);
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
                "<|content_text|>",
                vec![TOK_CONTENT_TEXT],
            ),
            mk_span(
                4,
                RelayPhase::PayloadBody,
                PenOwner::PayloadPen,
                Some(CartridgeBank::Base),
                CartridgeBank::Base,
                "done<|end_message|>",
                vec![201, TOK_END_MESSAGE],
            ),
            mk_span(
                5,
                RelayPhase::TurnComplete,
                PenOwner::HarnessPen,
                None,
                CartridgeBank::Base,
                "<|model_end_sampling|>",
                vec![TOK_MODEL_END_SAMPLING],
            ),
        ];

        let reply = reconstruct_span_reply_from_wire(&req, &turn_spans).expect("reconstruct");
        assert!(reply.thinking_truncated);
        assert!(!reply.thinking_stripped_from_kv);
    }
}
