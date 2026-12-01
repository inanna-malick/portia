//! Exact 4-span `RelayMachine` replay (`emit_replay_spans_for_turn`, `emit_replay_spans_for_episode`,
//! `replay_wire_spans_into_worker`, `fast_forward_turn_in_env`).

use super::partition_task_prompt_prefill_spans;
use super::spans::{EpisodeSpanKind, EpisodeWireSpan};

use crate::env::{EpistemicDomainEnv, EpisodeObservation};
use crate::episode::SessionEvent;
use crate::error::{ReplayError, Result, RuntimeError};
use crate::stdio_client::WorkerTransport;
use portia_core::coords::{LayerMap, SiteMap};
use portia_core::relay::protocol::QwenChatMlProtocol;
use portia_core::relay::{
    verify_single_pen_schedule, BankResolutionPolicy, CompletedRelayTurn, PenSpanRecord, QwenTurnWireStyle, RelayPhase, TypedTurnAction,
    POST_THINK_MODE_OPEN_FRAMING, POST_THINK_TURN_OPEN_PREFILL, TURN_CLOSE_SUFFIX, TURN_OPEN_PREFILL,
};
use portia_core::{CartridgeBank, KvPrefillDisposition, Mode, PenOwner, PrefillSegmentKind};

/// Emit the exact 4 `RelayMachine` bank spans for a completed assistant turn (`PreThinkWithPlan`):
/// 0. `OrientTrunk`: `<|im_start|>assistant\n<think>\n[MODE: <M>]` (including closing `]` `tid = 60`!)
/// 1. `ModePlan(mode)`: `\nPlan: <plan>\n`
/// 2. `ModePayload(mode)`: `</think>\n<{sql|to_user}>\n<payload>\n` (strictly before `<close_tag>`)
/// 3. `Base`: `<close_tag><|im_end|>\n` (detached to `Base` before closing tag consumption).
#[must_use]
pub fn emit_replay_spans_for_turn(
    turn_index: usize,
    mode: Mode,
    plan: &str,
    payload: &str,
    bank_policy: &BankResolutionPolicy,
) -> [EpisodeWireSpan; 4] {
    emit_replay_spans_for_turn_with_style(
        turn_index,
        mode,
        plan,
        payload,
        bank_policy,
        QwenTurnWireStyle::PreThinkWithPlan,
    )
}

/// Emit the exact 4 `RelayMachine` bank spans for a completed assistant turn under `wire_style`:
/// - `PreThinkWithPlan`:
///   0. `OrientTrunk` (`HarnessPen`, producer `Some(OrientTrunk)`): `<|im_start|>assistant\n<think>\n[MODE: <M>]`
///   1. `ModePlan(mode)` (`PayloadPen`, producer `Some(ModePlan(mode))`): `\nPlan: <plan>\n`
///   2. `ModePayload(mode)` (`PayloadPen`, producer `Some(ModePayload(mode))`): `</think>\n<{sql|to_user|result}>\n<payload>\n`
///   3. `Base` (`HarnessPen`, producer `None`): `<close_tag><|im_end|>\n`
/// - `PostThinkDirect`:
///   0. `ThinkingStance` (`PayloadPen`, producer `Some(ThinkingStance)`): `<|im_start|>assistant\n<think>\n{think_body}</think>`
///   1. `OrientTrunk` (`HarnessPen`, producer `Some(OrientTrunk)`): `\n\n[MODE: <M>]`
///   2. `ModePayload(mode)` (`PayloadPen`, producer `Some(ModePayload(mode))`): `\n<{sql|to_user|result}>\n<payload>\n`
///   3. `Base` (`HarnessPen`, producer `None`): `<close_tag><|im_end|>\n`
#[must_use]
pub fn emit_replay_spans_for_turn_with_style(
    turn_index: usize,
    mode: Mode,
    plan: &str,
    payload: &str,
    bank_policy: &BankResolutionPolicy,
    wire_style: QwenTurnWireStyle,
) -> [EpisodeWireSpan; 4] {
    let route = mode.route_tag();

    let mk = |collapsed_index: usize,
              pen: PenOwner,
              requested_bank: CartridgeBank,
              producer_bank: Option<CartridgeBank>,
              inferred_mode: Option<Mode>,
              text: String| EpisodeWireSpan {
        kind: EpisodeSpanKind::AssistantCollapsedSpan {
            turn_index,
            collapsed_index,
        },
        pen,
        requested_bank,
        resolved_bank: bank_policy.resolve(requested_bank),
        producer_bank: producer_bank.map(|b| bank_policy.resolve(b)),
        inferred_mode,
        text,
        token_ids: Vec::new(),
        captured_layers: LayerMap::new(),
        captured_sites: SiteMap::new(),
    };

    match wire_style {
        QwenTurnWireStyle::PreThinkWithPlan => {
            let clean_plan = plan.trim_end_matches(['\r', '\n']);
            let plan_sep = if clean_plan.is_empty() { "" } else { " " };
            [
                mk(
                    0,
                    PenOwner::HarnessPen,
                    CartridgeBank::OrientTrunk,
                    Some(CartridgeBank::OrientTrunk),
                    None,
                    format!("{TURN_OPEN_PREFILL} {}]", mode.as_str()),
                ),
                mk(
                    1,
                    PenOwner::PayloadPen,
                    CartridgeBank::ModePlan(mode),
                    Some(CartridgeBank::ModePlan(mode)),
                    Some(mode),
                    format!("\nPlan:{plan_sep}{clean_plan}\n"),
                ),
                mk(
                    2,
                    PenOwner::PayloadPen,
                    CartridgeBank::ModePayload(mode),
                    Some(CartridgeBank::ModePayload(mode)),
                    Some(mode),
                    format!("</think>\n{}\n{payload}\n", route.open_tag()),
                ),
                mk(
                    3,
                    PenOwner::HarnessPen,
                    CartridgeBank::Base,
                    None,
                    Some(mode),
                    format!("{}<|im_end|>\n", route.close_tag()),
                ),
            ]
        }
        QwenTurnWireStyle::PostThinkDirect => [
            mk(
                0,
                PenOwner::PayloadPen,
                CartridgeBank::ThinkingStance,
                Some(CartridgeBank::ThinkingStance),
                None,
                format!("{POST_THINK_TURN_OPEN_PREFILL}{plan}</think>"),
            ),
            mk(
                1,
                PenOwner::HarnessPen,
                CartridgeBank::OrientTrunk,
                Some(CartridgeBank::OrientTrunk),
                None,
                format!("{POST_THINK_MODE_OPEN_FRAMING} {}]", mode.as_str()),
            ),
            mk(
                2,
                PenOwner::PayloadPen,
                CartridgeBank::ModePayload(mode),
                Some(CartridgeBank::ModePayload(mode)),
                Some(mode),
                format!("\n{}\n{payload}\n", route.open_tag()),
            ),
            mk(
                3,
                PenOwner::HarnessPen,
                CartridgeBank::Base,
                None,
                Some(mode),
                format!("{}<|im_end|>\n", route.close_tag()),
            ),
        ],
    }
}

/// Emit the exact 4 replay spans for a [`CompletedRelayTurn`] (auto-detecting `PostThinkDirect` vs `PreThinkWithPlan` from `turn.spans`).
pub fn emit_replay_spans_for_completed_turn(
    turn_index: usize,
    turn: &CompletedRelayTurn,
    bank_policy: &BankResolutionPolicy,
) -> Result<[EpisodeWireSpan; 4]> {
    let wire_style = turn
        .spans
        .first()
        .and_then(|span| QwenTurnWireStyle::from_turn_open_prefill(&span.text))
        .unwrap_or_default();
    emit_replay_spans_for_completed_turn_with_style(turn_index, turn, bank_policy, wire_style)
}

/// Emit the exact 4 replay spans for a [`CompletedRelayTurn`] under an explicit [`QwenTurnWireStyle`].
pub fn emit_replay_spans_for_completed_turn_with_style(
    turn_index: usize,
    turn: &CompletedRelayTurn,
    bank_policy: &BankResolutionPolicy,
    wire_style: QwenTurnWireStyle,
) -> Result<[EpisodeWireSpan; 4]> {
    let mut spans = emit_replay_spans_for_turn_with_style(
        turn_index,
        turn.mode,
        &turn.plan,
        &turn.payload,
        bank_policy,
        wire_style,
    );
    fold_recorded_turn(&mut spans, wire_style, &turn.spans)?;
    Ok(spans)
}

pub(crate) fn fold_recorded_turn(
    spans: &mut [EpisodeWireSpan; 4],
    style: QwenTurnWireStyle,
    records: &[PenSpanRecord],
) -> Result<()> {
    verify_single_pen_schedule(records, portia_sql_types::lexer::sql_has_unclosed_quote)?;
    if !records.last().is_some_and(|record| record.phase == RelayPhase::TurnComplete && record.text == TURN_CLOSE_SUFFIX) {
        return Err(RuntimeError::invalid_transition("recorded turn lacks terminal turn-close prefill"));
    }
    let recorded = records.first().and_then(|record| QwenTurnWireStyle::from_turn_open_prefill(&record.text));
    if recorded != Some(style) {
        return Err(RuntimeError::invalid_transition(format!(
            "recorded turn wire style {recorded:?} does not match requested {style:?}"
        )));
    }
    for span in spans.iter_mut() {
        span.text.clear();
    }
    for (record_index, record) in records.iter().enumerate() {
        let (phase, bank, text, ids) = (record.phase, record.consumer_bank, &record.text, &record.token_ids);
        if !text.is_empty() && ids.is_empty() {
            return Err(RuntimeError::invalid_transition(format!(
                "missing token IDs for nonempty record {record_index} ({phase:?}); use synthetic text replay for unrecorded turns"
            )));
        }
        let index = match phase {
            RelayPhase::TurnOpenPrefill | RelayPhase::ThinkingBody => 0,
            RelayPhase::ModeLabel => usize::from(style.is_post_think())
                + usize::from(record.text.split_once(']').is_some_and(|(_, tail)| !tail.is_empty())),
            RelayPhase::PostThinkingPrefill | RelayPhase::PostModePrefill | RelayPhase::PlanBody => 1,
            RelayPhase::PostPlanPrefill => 2,
            RelayPhase::PayloadBody if records.get(record_index + 1).is_some_and(|next| next.phase == RelayPhase::PayloadBody) => 2,
            RelayPhase::PayloadBody | RelayPhase::TurnComplete => 3,
        };
        let span = &mut spans[index];
        if span.resolved_bank != bank {
            return Err(RuntimeError::invalid_transition(format!(
                "cannot replay {phase:?}: recorded consumer {bank:?}, requested policy resolves to {:?}", span.resolved_bank
            )));
        }
        span.text.push_str(text);
        span.token_ids.extend_from_slice(ids);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinalAskReplayPolicy {
    FollowObservation,
    OmitCompletedRoomReply,
}

/// Emit the full multi-turn replay span sequence (user prompt segments + 4 assistant spans per
/// turn + `<tool_response>` spans on non-yielding turns) for `beam_tree` or warm-session replay.
pub fn emit_replay_spans_for_episode<Obs: EpisodeObservation>(
    base_turn_index: usize,
    user_prompt: &str,
    initial_disposition: KvPrefillDisposition,
    events: &[SessionEvent<Obs>],
    bank_policy: &BankResolutionPolicy,
) -> Result<Vec<EpisodeWireSpan>> {
    emit_replay_spans_for_episode_with_style(
        base_turn_index,
        user_prompt,
        initial_disposition,
        events,
        bank_policy,
        QwenTurnWireStyle::PreThinkWithPlan,
    )
}

/// Emit the full multi-turn replay span sequence under an explicit [`QwenTurnWireStyle`].
pub fn emit_replay_spans_for_episode_with_style<Obs: EpisodeObservation>(
    base_turn_index: usize,
    user_prompt: &str,
    initial_disposition: KvPrefillDisposition,
    events: &[SessionEvent<Obs>],
    bank_policy: &BankResolutionPolicy,
    wire_style: QwenTurnWireStyle,
) -> Result<Vec<EpisodeWireSpan>> {
    emit_replay_spans_for_episode_with_policy_and_style(
        base_turn_index,
        user_prompt,
        initial_disposition,
        events,
        bank_policy,
        FinalAskReplayPolicy::FollowObservation,
        wire_style,
        None,
    )
}

pub fn emit_replay_spans_for_episode_with_policy<Obs: EpisodeObservation>(
    base_turn_index: usize,
    user_prompt: &str,
    initial_disposition: KvPrefillDisposition,
    events: &[SessionEvent<Obs>],
    bank_policy: &BankResolutionPolicy,
    final_ask: FinalAskReplayPolicy,
) -> Result<Vec<EpisodeWireSpan>> {
    emit_replay_spans_for_episode_with_policy_and_style(
        base_turn_index,
        user_prompt,
        initial_disposition,
        events,
        bank_policy,
        final_ask,
        QwenTurnWireStyle::PreThinkWithPlan,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn emit_replay_spans_for_episode_with_policy_and_style<Obs: EpisodeObservation>(
    base_turn_index: usize,
    user_prompt: &str,
    initial_disposition: KvPrefillDisposition,
    events: &[SessionEvent<Obs>],
    bank_policy: &BankResolutionPolicy,
    final_ask: FinalAskReplayPolicy,
    wire_style: QwenTurnWireStyle,
    sql: Option<(
        portia_sql_types::SqlSessionSocket,
        Option<portia_sql_types::SessionAccessMode>,
    )>,
) -> Result<Vec<EpisodeWireSpan>> {
    let prompt_parts =
        partition_task_prompt_prefill_spans(user_prompt, initial_disposition, bank_policy, sql.map(|s| s.0), sql.and_then(|s| s.1));
    let mut out = Vec::with_capacity(prompt_parts.len() + events.len() * 5);
    for seg in prompt_parts {
        out.push(EpisodeWireSpan {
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
        out.extend(emit_replay_spans_for_turn_with_style(
            turn_idx,
            ev.mode,
            &ev.plan,
            &ev.payload,
            bank_policy,
            wire_style,
        ));
        let yielded_without_obs = is_last
            && (!ev.continues_with_tool_observation()
                || (ev.mode == Mode::Ask
                    && final_ask == FinalAskReplayPolicy::OmitCompletedRoomReply));
        if !yielded_without_obs {
            let raw_req = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
            let res = bank_policy.resolve(raw_req);
            let req = if res == raw_req {
                raw_req
            } else {
                CartridgeBank::Base
            };
            out.push(EpisodeWireSpan {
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
    let mut remaining = spans;
    while let Some((span, rest)) = remaining.split_first() {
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
    wire_style: QwenTurnWireStyle,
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
    let mut spans = emit_replay_spans_for_turn_with_style(
        turn_index, mode, plan, payload, bank_policy, wire_style,
    ).to_vec();
    if !matches!(mode, Mode::Result | Mode::Abstain) && !obs.is_chat_continuation() {
        let obs_chunk = obs.format_wire_chunk().map_err(RuntimeError::DomainEnv)?;
        let raw_req = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
        let res = bank_policy.resolve(raw_req);
        let req = if res == raw_req {
            raw_req
        } else {
            CartridgeBank::Base
        };
        spans.push(EpisodeWireSpan {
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
        plan: match wire_style {
            QwenTurnWireStyle::PreThinkWithPlan => plan.trim_end_matches(['\r', '\n']),
            QwenTurnWireStyle::PostThinkDirect => plan,
        }.to_owned(),
        payload: payload.to_string(),
        action,
        observation: obs,
        ask_widget: None,
    };
    Ok((event, spans))
}
