//! Streaming relay span recording and context-window ledger methods for [`super::TwoPaneTuiState`].

use super::{
    AnnotatedContextSpan, ContextSpanKind, InteractionItem, PaneScrollViewport,
    PenScheduleVerification, TwoPaneTuiState,
};
use crate::trace::tokens::{estimate_token_count, extract_control_token_badges};
use portia_core::relay::{CompletedRelayTurn, PenSpanRecord, RelayStreamEvent, TypedTurnAction};
use portia_core::{CartridgeBank, Mode, PenOwner, RouteTag};
use portia_sql::DriverObservation;
use portia_sql::ResultPayload;

fn extract_result_payload(turn: &CompletedRelayTurn) -> Option<ResultPayload> {
    match &turn.action {
        TypedTurnAction::SubmitResult { payload, .. } => Some(payload.clone()),
        TypedTurnAction::ProbeSchema { .. }
        | TypedTurnAction::ReadQuery { .. }
        | TypedTurnAction::AskUser { .. }
        | TypedTurnAction::WriteMutation { .. }
        | TypedTurnAction::AbstainTask { .. } => None,
    }
}

impl TwoPaneTuiState {
    pub(crate) fn push_context_span(
        &mut self,
        kind: ContextSpanKind,
        pen: PenOwner,
        producer_bank: Option<CartridgeBank>,
        consumer_bank: CartridgeBank,
        raw_text: String,
        token_ids: Vec<u32>,
    ) {
        let transition = match self.last_mounted_bank {
            Some(prev) if prev != consumer_bank => {
                self.cartridge_switch_count += 1;
                Some((prev, consumer_bank))
            }
            Some(_) | None => None,
        };
        self.last_mounted_bank = Some(consumer_bank);

        let token_count = if token_ids.is_empty() {
            estimate_token_count(&raw_text)
        } else {
            token_ids.len()
        };
        let token_start = self.total_context_tokens;
        let token_end = token_start + token_count;
        self.total_context_tokens = token_end;

        let control_badges = extract_control_token_badges(
            self.model_scale_spec().architecture_profile,
            &raw_text,
            &token_ids,
            kind.clone(),
        );
        let global_span_index = self.context_spans.len();
        self.context_spans.push(AnnotatedContextSpan {
            global_span_index,
            kind,
            pen,
            producer_bank,
            consumer_bank,
            cartridge_transition: transition,
            token_start,
            token_end,
            token_ids,
            raw_text,
            control_badges,
        });
    }

    pub fn record_user_prompt_segments(
        &mut self,
        turn_index: usize,
        schema_header: &str,
        user_prompt: &str,
        segments: Vec<(CartridgeBank, String, Vec<u32>)>,
    ) {
        self.interactions.push(InteractionItem::UserPrompt {
            turn_index,
            schema_header: schema_header.to_string(),
            user_text: user_prompt.to_string(),
        });
        for (bank, seg_text, token_ids) in segments {
            let kind = if portia_sql_types::SqlSessionSocket::strip_system_envelope(&seg_text)
                .is_some_and(|(_, rest)| rest.is_empty())
            {
                ContextSpanKind::EnvironmentSocket { turn_index }
            } else {
                ContextSpanKind::UserPromptEnvelope { turn_index }
            };
            self.push_context_span(kind, PenOwner::HarnessPen, None, bank, seg_text, token_ids);
        }
    }

    pub fn record_user_prompt_envelope(
        &mut self,
        turn_index: usize,
        schema_header: &str,
        user_prompt: &str,
        full_envelope: &str,
        token_ids: Vec<u32>,
    ) {
        self.record_user_prompt_segments(
            turn_index,
            schema_header,
            user_prompt,
            vec![(CartridgeBank::Base, full_envelope.to_string(), token_ids)],
        );
    }

    pub fn record_completed_relay_turn(&mut self, turn_index: usize, turn: &CompletedRelayTurn) {
        let single_pen_ok = portia_core::relay::verify_single_pen_schedule(
            &turn.spans,
            portia_sql_types::lexer::sql_has_unclosed_quote,
        )
        .is_ok();
        self.interactions.push(InteractionItem::AssistantTurn {
            turn_index,
            mode: turn.mode,
            route: turn.route,
            thinking: turn.thinking.clone(),
            plan: turn.plan.clone(),
            payload: turn.payload.clone(),
            result: extract_result_payload(turn),
            single_pen_verified: PenScheduleVerification::from_check(single_pen_ok),
        });
        for (idx, span) in turn.spans.iter().enumerate() {
            self.record_pen_span_record(turn_index, idx, span);
        }
    }

    pub fn begin_streaming_assistant_turn(&mut self, turn_index: usize) {
        self.undecided_turn = Some(turn_index);
        self.interactions.push(InteractionItem::AssistantTurn {
            turn_index,
            mode: Mode::Read,
            route: RouteTag::ToDatabase,
            thinking: String::new(),
            plan: String::new(),
            payload: String::new(),
            result: None,
            single_pen_verified: PenScheduleVerification::Pending,
        });
        self.left_viewport = PaneScrollViewport::new_follow_tail();
        self.right_viewport = PaneScrollViewport::new_follow_tail();
    }

    pub fn apply_relay_stream_event(&mut self, turn_index: usize, event: &RelayStreamEvent) {
        match event {
            RelayStreamEvent::HarnessPrefillSpan { span } => {
                self.record_pen_span_record(turn_index, span.step_index, span);
            }
            RelayStreamEvent::TrunkTokenStepped {
                selected_mode,
                span,
                thinking_so_far,
                plan_so_far,
                payload_so_far,
                ..
            } => {
                self.record_pen_span_record(turn_index, span.step_index, span);
                if selected_mode.is_some() && self.undecided_turn == Some(turn_index) {
                    self.undecided_turn = None;
                }
                if let Some(InteractionItem::AssistantTurn {
                    mode,
                    route,
                    thinking,
                    plan,
                    payload,
                    ..
                }) = self.interactions.iter_mut().rev().find(|item| {
                    matches!(
                        item,
                        InteractionItem::AssistantTurn {
                            turn_index: idx,
                            ..
                        } if *idx == turn_index
                    )
                }) {
                    if let Some(m) = selected_mode {
                        *mode = *m;
                        *route = m.route_tag();
                    }
                    *thinking = thinking_so_far.clone();
                    *plan = plan_so_far.trim().to_string();
                    *payload = payload_so_far.trim().to_string();
                }
            }
        }
        self.left_viewport = PaneScrollViewport::new_follow_tail();
        self.right_viewport = PaneScrollViewport::new_follow_tail();
    }

    pub fn finalize_streaming_assistant_turn(
        &mut self,
        turn_index: usize,
        turn: &CompletedRelayTurn,
    ) {
        if self.undecided_turn == Some(turn_index) {
            self.undecided_turn = None;
        }
        let single_pen_ok = portia_core::relay::verify_single_pen_schedule(
            &turn.spans,
            portia_sql_types::lexer::sql_has_unclosed_quote,
        )
        .is_ok();
        let verification = PenScheduleVerification::from_check(single_pen_ok);
        let parsed_result = extract_result_payload(turn);
        if let Some(InteractionItem::AssistantTurn {
            mode,
            route,
            thinking,
            plan,
            payload,
            result,
            single_pen_verified,
            ..
        }) = self.interactions.iter_mut().rev().find(|item| {
            matches!(
                item,
                InteractionItem::AssistantTurn {
                    turn_index: idx,
                    ..
                } if *idx == turn_index
            )
        }) {
            *mode = turn.mode;
            *route = turn.route;
            *thinking = turn.thinking.clone();
            *plan = turn.plan.clone();
            *payload = turn.payload.clone();
            *result = parsed_result;
            *single_pen_verified = verification;
        } else {
            self.interactions.push(InteractionItem::AssistantTurn {
                turn_index,
                mode: turn.mode,
                route: turn.route,
                thinking: turn.thinking.clone(),
                plan: turn.plan.clone(),
                payload: turn.payload.clone(),
                result: parsed_result,
                single_pen_verified: verification,
            });
        }

        for (idx, span) in turn.spans.iter().enumerate() {
            let already_recorded = self.context_spans.iter().any(|s| {
                matches!(
                    s.kind,
                    ContextSpanKind::RelayPenSpan {
                        turn_index: t_idx,
                        span_index: s_idx,
                        ..
                    } if t_idx == turn_index && s_idx == idx
                )
            });
            if !already_recorded {
                self.record_pen_span_record(turn_index, idx, span);
            }
        }
        self.left_viewport = PaneScrollViewport::new_follow_tail();
        self.right_viewport = PaneScrollViewport::new_follow_tail();
    }

    pub fn record_pen_span_record(
        &mut self,
        turn_index: usize,
        span_index: usize,
        span: &PenSpanRecord,
    ) {
        self.push_context_span(
            ContextSpanKind::RelayPenSpan {
                turn_index,
                span_index,
                phase: span.phase,
            },
            span.pen,
            span.producer_bank,
            span.consumer_bank,
            span.text.clone(),
            span.token_ids.clone(),
        );
    }

    pub fn record_observation_with_bank(
        &mut self,
        turn_index: usize,
        route: RouteTag,
        obs: &DriverObservation,
        bank: CartridgeBank,
        wire_chunk: &str,
        token_ids: Vec<u32>,
    ) {
        self.interactions.push(InteractionItem::Observation {
            turn_index,
            observation: obs.clone(),
        });
        self.push_context_span(
            ContextSpanKind::ToolResponseEnvelope {
                turn_index,
                event_id: obs.event_id.clone(),
                route,
            },
            PenOwner::HarnessPen,
            None,
            bank,
            wire_chunk.to_string(),
            token_ids,
        );
    }

    pub fn record_observation(
        &mut self,
        turn_index: usize,
        route: RouteTag,
        obs: &DriverObservation,
        wire_chunk: &str,
        token_ids: Vec<u32>,
    ) {
        self.record_observation_with_bank(
            turn_index,
            route,
            obs,
            CartridgeBank::Base,
            wire_chunk,
            token_ids,
        );
    }
}
