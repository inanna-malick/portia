//! Active and settled five-span `RelayMachine` replay (`emit_active_replay_spans_for_turn`, `emit_replay_spans_for_episode`,
//! `replay_wire_spans_into_worker`, `fast_forward_turn_in_env`).

use super::partition_task_prompt_prefill_spans;
use super::spans::{EpisodeSpanKind, EpisodeWireSpan};

use crate::env::{EpisodeObservation, EpistemicDomainEnv};
use crate::episode::SessionEvent;
use crate::error::{ReplayError, Result, RuntimeError};
use crate::stdio_client::WorkerTransport;
use portia_core::coords::{LayerMap, SiteMap};
use portia_core::relay::protocol::QwenChatMlProtocol;
use portia_core::relay::{
    format_settled_assistant_turn_spec, verify_single_pen_schedule, BankResolutionPolicy,
    CompletedRelayTurn, PenSpanRecord, RelayPhase, TypedTurnAction, POST_THINK_MODE_OPEN_FRAMING,
    POST_THINK_TURN_OPEN_PREFILL, SETTLED_TURN_OPEN_MODE_FRAMING, TURN_CLOSE_SUFFIX,
};
use portia_core::{CartridgeBank, KvPrefillDisposition, Mode, PenOwner, PrefillSegmentKind};

pub const ACTIVE_ASSISTANT_TURN_SPAN_COUNT: usize = 5;
pub const SETTLED_ASSISTANT_TURN_SPAN_COUNT: usize = 5;

#[derive(Clone, Copy)]
pub(crate) enum AssistantTurnView {
    Active,
    Settled,
}

impl AssistantTurnView {
    fn spans(
        self,
        turn_index: usize,
        mode: Mode,
        policy: &BankResolutionPolicy,
        text: [String; 5],
    ) -> [EpisodeWireSpan; 5] {
        use CartridgeBank::{Base, ModePayload, ModePlan, OrientTrunk, ThinkingStance};
        use PenOwner::{HarnessPen, PayloadPen, RouterPen};

        let [opening, header] = match self {
            Self::Active => [
                (PayloadPen, ThinkingStance, Some(ThinkingStance), None),
                (HarnessPen, OrientTrunk, Some(OrientTrunk), None),
            ],
            Self::Settled => [
                (HarnessPen, Base, None, None),
                (RouterPen, OrientTrunk, Some(OrientTrunk), None),
            ],
        };
        let schedule = [
            opening,
            header,
            (PayloadPen, ModePlan(mode), Some(ModePlan(mode)), Some(mode)),
            (
                PayloadPen,
                ModePayload(mode),
                Some(ModePayload(mode)),
                Some(mode),
            ),
            (HarnessPen, Base, None, Some(mode)),
        ];
        let mut text = text;
        std::array::from_fn(|collapsed_index| {
            let (pen, requested_bank, producer, inferred_mode) = schedule[collapsed_index];
            EpisodeWireSpan {
                kind: EpisodeSpanKind::AssistantCollapsedSpan {
                    turn_index,
                    collapsed_index,
                },
                pen,
                requested_bank,
                resolved_bank: policy.resolve(requested_bank),
                producer_bank: producer.map(|bank| policy.resolve(bank)),
                inferred_mode,
                text: std::mem::take(&mut text[collapsed_index]),
                thinking_budget_forced: false,
                token_ids: Vec::new(),
                captured_layers: LayerMap::new(),
                captured_sites: SiteMap::new(),
            }
        })
    }
}

#[must_use]
pub fn emit_settled_replay_spans_for_turn(
    turn_index: usize,
    mode: Mode,
    plan_line: &str,
    payload: &str,
    policy: &BankResolutionPolicy,
) -> [EpisodeWireSpan; SETTLED_ASSISTANT_TURN_SPAN_COUNT] {
    let spec = format_settled_assistant_turn_spec(mode, plan_line, payload);
    AssistantTurnView::Settled.spans(
        turn_index,
        mode,
        policy,
        [
            spec.settled_open,
            spec.mode_label,
            spec.plan_span,
            spec.payload_span,
            spec.close_span,
        ],
    )
}

#[must_use]
pub fn emit_active_replay_spans_for_turn(
    turn_index: usize,
    mode: Mode,
    thinking: &str,
    plan_line: &str,
    payload: &str,
    policy: &BankResolutionPolicy,
) -> [EpisodeWireSpan; ACTIVE_ASSISTANT_TURN_SPAN_COUNT] {
    let spec = format_settled_assistant_turn_spec(mode, plan_line, payload);
    AssistantTurnView::Active.spans(
        turn_index,
        mode,
        policy,
        [
            format!("{POST_THINK_TURN_OPEN_PREFILL}{thinking}</think>"),
            format!("{POST_THINK_MODE_OPEN_FRAMING}{}", spec.mode_label),
            spec.plan_span,
            spec.payload_span,
            spec.close_span,
        ],
    )
}

pub fn emit_replay_spans_for_completed_turn(
    turn_index: usize,
    turn: &CompletedRelayTurn,
    policy: &BankResolutionPolicy,
) -> Result<[EpisodeWireSpan; ACTIVE_ASSISTANT_TURN_SPAN_COUNT]> {
    fold_recorded_turn(
        AssistantTurnView::Active,
        turn_index,
        turn.mode,
        &turn.spans,
        policy,
    )
}

pub fn fold_settled_turn_from_recorded_spans(
    turn_index: usize,
    mode: Mode,
    records: &[PenSpanRecord],
    policy: &BankResolutionPolicy,
) -> Result<[EpisodeWireSpan; SETTLED_ASSISTANT_TURN_SPAN_COUNT]> {
    fold_recorded_turn(
        AssistantTurnView::Settled,
        turn_index,
        mode,
        records,
        policy,
    )
}

pub(crate) fn fold_recorded_turn(
    view: AssistantTurnView,
    turn_index: usize,
    mode: Mode,
    records: &[PenSpanRecord],
    policy: &BankResolutionPolicy,
) -> Result<[EpisodeWireSpan; 5]> {
    verify_single_pen_schedule(records, portia_sql_types::lexer::sql_has_unclosed_quote)?;
    if !records.first().is_some_and(|record| {
        record.phase == RelayPhase::TurnOpenPrefill && record.text == POST_THINK_TURN_OPEN_PREFILL
    }) || !records.last().is_some_and(|record| {
        record.phase == RelayPhase::TurnComplete && record.text == TURN_CLOSE_SUFFIX
    }) {
        return Err(RuntimeError::invalid_transition(
            "recorded turn lacks its opening or closing prefill",
        ));
    }
    let label: String = records
        .iter()
        .filter(|record| record.phase == RelayPhase::ModeLabel)
        .map(|record| record.text.as_str())
        .collect();
    let recorded_mode = label
        .split_once(']')
        .map(|(label, _)| portia_core::bpe::heal_mode_label_buffer(label))
        .transpose()?;
    if recorded_mode != Some(mode) {
        return Err(RuntimeError::invalid_transition(format!(
            "recorded mode label disagrees with {mode:?}"
        )));
    }
    let mut spans = view.spans(turn_index, mode, policy, Default::default());
    if matches!(view, AssistantTurnView::Settled) {
        spans[0].text = SETTLED_TURN_OPEN_MODE_FRAMING.to_owned();
    }
    for (i, record) in records.iter().enumerate() {
        use RelayPhase::*;
        let index = match record.phase {
            TurnOpenPrefill | ThinkingBody => 0,
            PostThinkingPrefill => 1,
            ModeLabel => {
                1 + usize::from(
                    record
                        .text
                        .split_once(']')
                        .is_some_and(|(_, tail)| !tail.is_empty()),
                )
            }
            PostModePrefill | PlanBody => 2,
            PostPlanPrefill => 3,
            PayloadBody if records.get(i + 1).is_some_and(|r| r.phase == PayloadBody) => 3,
            PayloadBody | TurnComplete => 4,
        };
        let expected = if index == 0 {
            policy.resolve(CartridgeBank::ThinkingStance)
        } else {
            spans[index].resolved_bank
        };
        let producer = record
            .requested_producer_bank(mode)
            .map(|bank| policy.resolve(bank));
        if !record.text.is_empty() && record.token_ids.is_empty() {
            return Err(RuntimeError::invalid_transition(format!(
                "missing token IDs for nonempty record {i} ({:?})", record.phase
            )));
        }
        if expected != record.consumer_bank || producer != record.producer_bank {
            return Err(RuntimeError::invalid_transition(format!(
                "record {i} ({:?}) has producer {:?} and consumer {:?}; expected {producer:?} and {expected:?}",
                record.phase, record.producer_bank, record.consumer_bank
            )));
        }
        if matches!(view, AssistantTurnView::Settled)
            && matches!(
                record.phase,
                TurnOpenPrefill | ThinkingBody | PostThinkingPrefill
            )
        {
            continue;
        }
        let span = &mut spans[index];
        span.thinking_budget_forced |= record.thinking_budget_forced;
        span.text.push_str(&record.text);
        span.token_ids.extend_from_slice(&record.token_ids);
    }
    Ok(spans)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinalAskReplayPolicy {
    FollowObservation,
    OmitCompletedRoomReply,
}

/// Emit the full multi-turn replay span sequence (user prompt segments + 5 assistant spans per
/// turn + `<tool_response>` spans on non-yielding turns) for `beam_tree` or warm-session replay.
pub fn emit_replay_spans_for_episode<Obs: EpisodeObservation>(
    base_turn_index: usize,
    user_prompt: &str,
    initial_disposition: KvPrefillDisposition,
    events: &[SessionEvent<Obs>],
    bank_policy: &BankResolutionPolicy,
) -> Result<Vec<EpisodeWireSpan>> {
    emit_replay_spans_for_episode_with_policy(base_turn_index, user_prompt, initial_disposition, events,
        bank_policy, FinalAskReplayPolicy::FollowObservation, None)
}

pub fn emit_replay_spans_for_episode_with_policy<Obs: EpisodeObservation>(
    base_turn_index: usize,
    user_prompt: &str,
    initial_disposition: KvPrefillDisposition,
    events: &[SessionEvent<Obs>],
    bank_policy: &BankResolutionPolicy,
    final_ask: FinalAskReplayPolicy,
    sql: Option<portia_sql_types::SqlSessionSocket>,
) -> Result<Vec<EpisodeWireSpan>> {
    let prompt_parts =
        partition_task_prompt_prefill_spans(user_prompt, initial_disposition, bank_policy, sql);
    let mut out = Vec::with_capacity(prompt_parts.len() + events.len() * 6);
    for seg in prompt_parts {
        out.push(EpisodeWireSpan {
            thinking_budget_forced: false,
            kind: seg.kind(base_turn_index),
            pen: PenOwner::HarnessPen,
            requested_bank: seg.requested_bank,
            resolved_bank: seg.resolved_bank,
            producer_bank: None,
            inferred_mode: None,
            text: seg.text,
            token_ids: Vec::new(),
            captured_layers: LayerMap::new(),
            captured_sites: SiteMap::new(),
        });
    }

    for (idx, ev) in events.iter().enumerate() {
        let turn_idx = crate::episode::checked_ui_turn_index(base_turn_index, idx)?;
        if ev.observation.mode() != ev.mode {
            return Err(RuntimeError::invalid_transition(format!(
                "observation mode mismatch at UI turn {turn_idx}: event {:?}, observation {:?}",
                ev.mode, ev.observation.mode()
            )));
        }
        if ev.route != ev.mode.route_tag() {
            return Err(RuntimeError::invalid_transition(format!("route mismatch at UI turn {turn_idx}")));
        }
        let obs_chunk = ev.observation.format_wire_chunk().map_err(RuntimeError::DomainEnv)?;
        let is_last = idx + 1 == events.len();
        let chat_continuation = ev.observation.is_chat_continuation();
        if ev.mode == Mode::Ask && chat_continuation && !is_last {
            return Err(RuntimeError::invalid_transition(format!(
                "trailing event after yielded Ask at UI turn {turn_idx}"
            )));
        }
        if matches!(ev.mode, Mode::Result | Mode::Abstain) && !is_last {
            return Err(RuntimeError::invalid_transition(format!("trailing event after {:?} at UI turn {turn_idx}", ev.mode)));
        }
        out.extend(emit_settled_replay_spans_for_turn(
            turn_idx,
            ev.mode,
            &ev.plan,
            &ev.payload,
            bank_policy,
        ));
        let yielded_without_obs = is_last
            && (!ev.continues_with_tool_observation()
                || (ev.mode == Mode::Ask
                    && final_ask == FinalAskReplayPolicy::OmitCompletedRoomReply));
        if !yielded_without_obs {
            let req = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
            let res = bank_policy.resolve(req);
            out.push(EpisodeWireSpan {
                thinking_budget_forced: false,
                kind: EpisodeSpanKind::ToolObservation {
                    turn_index: turn_idx,
                    event_id: ev.observation.event_id().to_string(),
                    route: ev.route,
                },
                pen: PenOwner::HarnessPen,
                requested_bank: req,
                resolved_bank: res,
                producer_bank: None,
                inferred_mode: Some(ev.observation.mode()),
                text: obs_chunk.into_string(),
                token_ids: Vec::new(),
                captured_layers: LayerMap::new(),
                captured_sites: SiteMap::new(),
            });
        }
    }
    Ok(out)
}

/// Replay a slice of [`EpisodeWireSpan`]s into `worker` (`past_key_values` + DeltaNet state).
pub fn replay_wire_spans_into_worker<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    spans: &[EpisodeWireSpan],
    initial_disposition: KvPrefillDisposition,
) -> Result<()> {
    if spans.is_empty() {
        if initial_disposition.should_reset_kv() {
            worker.reset_session()?;
        } else {
            worker.reset_task_state()?;
        }
        return Ok(());
    }
    let mut disp = initial_disposition;
    let policy = worker.bank_resolution_policy();
    validate_replay_banks(&policy, spans)?;
    crate::stdio_client::with_frontier_active(worker, |worker| {
        let mut remaining = spans;
        while let Some((span, rest)) = remaining.split_first() {
            if span.token_ids.is_empty() && span.text.is_empty() {
                remaining = rest;
                continue;
            }
            let bank = policy.resolve(span.requested_bank);
            if span.token_ids.is_empty() {
                worker.prefill_untraced(bank, span.pen, span.to_wire_chunk(), disp)?;
                remaining = rest;
            } else {
                let count = 1 + rest.iter().take_while(|next| {
                    !next.token_ids.is_empty()
                        && next.pen == span.pen
                        && policy.resolve(next.requested_bank) == bank
                }).count();
                let (run, tail) = remaining.split_at(count);
                let batches = run.iter().map(|s| s.token_ids.clone()).collect::<Vec<_>>();
                worker.prefill_token_batches(bank, span.pen, &batches, disp)?;
                remaining = tail;
            }
            disp = KvPrefillDisposition::AppendIntraTurnKv;
        }
        Ok(())
    })
}

pub(crate) fn validate_replay_banks(policy: &BankResolutionPolicy, spans: &[EpisodeWireSpan]) -> Result<()> {
    for span in spans.iter().filter(|span| !span.token_ids.is_empty()) {
        if policy.resolve(span.requested_bank) != span.resolved_bank {
            return Err(RuntimeError::invalid_transition(format!(
                "worker cannot reproduce recorded bank {:?} for {:?}", span.resolved_bank, span.kind
            )));
        }
    }
    Ok(())
}

/// Advance `env` by one deterministic fast-forward step (`oracle_capture_repl` trajectory helper)
/// and return `(SessionEvent, replay_spans)` with strict ChatML alternation preserved.
#[allow(clippy::too_many_arguments)]
pub fn fast_forward_turn_in_env<E: EpistemicDomainEnv<QwenChatMlProtocol> + ?Sized>(
    env: &mut E,
    turn_index: usize,
    mode: Mode,
    plan: &str,
    payload: &str,
    ask_reply: Option<&portia_core::SessionInterruptReply>,
    bank_policy: &BankResolutionPolicy,
) -> Result<(SessionEvent<E::Observation>, Vec<EpisodeWireSpan>)> {
    let legal = env.legal_modes().map_err(RuntimeError::from_env_error)?;
    if !legal.as_slice().contains(&mode) {
        return Err(ReplayError::IllegalFastForwardMode {
            mode,
            payload: payload.to_string(),
            legal: legal.as_slice().to_vec(),
        }
        .into());
    }
    let action = TypedTurnAction::parse_for_mode(mode, payload)?;
    let obs = env.execute_action(&action, &mut |_q| {
        ask_reply
            .cloned()
            .ok_or_else(|| Box::new(ReplayError::MissingInterruptReply) as _)
    });
    if !obs.is_ok() {
        return Err(ReplayError::FastForwardActionFailed {
            mode,
            payload: payload.to_string(),
            detail: obs.error_message().map(str::to_string),
        }
        .into());
    }
    let mut spans = emit_settled_replay_spans_for_turn(
        turn_index, mode, plan, payload, bank_policy,
    ).to_vec();
    if !matches!(mode, Mode::Result | Mode::Abstain) && !obs.is_chat_continuation() {
        let obs_chunk = obs.format_wire_chunk().map_err(RuntimeError::DomainEnv)?;
        let req = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
        let res = bank_policy.resolve(req);
        spans.push(EpisodeWireSpan {
            thinking_budget_forced: false,
            kind: EpisodeSpanKind::ToolObservation {
                turn_index,
                event_id: obs.event_id().to_string(),
                route: mode.route_tag(),
            },
            pen: PenOwner::HarnessPen,
            requested_bank: req,
            resolved_bank: res,
            producer_bank: None,
            inferred_mode: Some(obs.mode()),
            text: obs_chunk.into_string(),
            token_ids: Vec::new(),
            captured_layers: LayerMap::new(),
            captured_sites: SiteMap::new(),
        });
    }
    let event = SessionEvent {
        mode,
        route: mode.route_tag(),
        thinking: String::new(),
        plan: plan.trim_end_matches(['\r', '\n']).to_owned(),
        payload: payload.to_string(),
        action,
        observation: obs,
        ask_widget: None,
    };
    Ok((event, spans))
}
