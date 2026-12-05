//! Phase-specific trunk-token transitions (`ModeLabel`, `PlanBody`, `PayloadBody`) and turn
//! finalization (`into_completed_turn`) for [`super::RelayMachine<QwenChatMlProtocol>`].

use super::protocol::QwenChatMlProtocol;
use super::scanners::find_any_close_tag_outside_literals;
use super::{
    verify_single_pen_schedule, CompletedRelayTurn, PenSpanRecord, RelayMachine, RelayPhase,
    TypedTurnAction, POST_MODE_FRAMING, POST_THINK_MODE_OPEN_FRAMING, TURN_CLOSE_SUFFIX,
};
use crate::bpe::{
    heal_delimiter_crossing, heal_mode_label_buffer, is_valid_mode_label_prefix,
};
use crate::{CartridgeBank, CoreProtocolError, PenOwner};

impl RelayMachine<QwenChatMlProtocol> {
    pub(super) fn step_thinking_body_token(
        &mut self,
        token_id: u32,
        token_piece: &str,
    ) -> Result<PenSpanRecord, CoreProtocolError> {
        self.state.thinking_tokens.validate_close_piece(token_id, token_piece)?;
        self.record_thinking_piece(vec![token_id], token_piece.to_owned(), false)
    }

    /// The worker already consumed this open body at the end of a raw decode batch.
    pub fn step_open_thinking_span(&mut self, ids: Vec<u32>, text: String) -> Result<PenSpanRecord, CoreProtocolError> {
        if ids.is_empty() || self.state.thinking_tokens.checked_emitted_body(&text, &ids)?.is_some() {
            return Err(CoreProtocolError::BoundaryViolation("expected an open, nonempty batch of thinking tokens".into()));
        }
        self.record_thinking_piece(ids, text, false)
    }

    /// Plan a deterministic single-token consume on the same bank as the sampled thought.
    pub fn force_thinking_close(&mut self) -> Result<PenSpanRecord, CoreProtocolError> {
        self.record_thinking_piece(vec![self.state.thinking_tokens.think_close], "</think>".into(), true)
    }

    fn record_thinking_piece(&mut self, ids: Vec<u32>, text: String, forced: bool) -> Result<PenSpanRecord, CoreProtocolError> {
        if self.state.phase != RelayPhase::ThinkingBody {
            return Err(CoreProtocolError::BoundaryViolation("thinking consume outside ThinkingBody".into()));
        }
        let mut candidate = self.state.thinking_buf.clone();
        candidate.push_str(&text);
        if let Some(body) = self.state.thinking_tokens.checked_body(&candidate, &ids)? {
            self.state.thinking_buf = body.to_owned();
            self.state.pending_harness_prefill = POST_THINK_MODE_OPEN_FRAMING.to_owned();
            self.state.phase = RelayPhase::PostThinkingPrefill;
        } else {
            self.state.thinking_buf = candidate;
        }
        let bank = self.resolve_bank(CartridgeBank::ThinkingStance);
        self.state.full_wire_text.push_str(&text);
        let record = PenSpanRecord {
            thinking_budget_forced: forced,
            step_index: self.state.spans.len(),
            phase: RelayPhase::ThinkingBody,
            pen: if forced { PenOwner::HarnessPen } else { PenOwner::PayloadPen },
            producer_bank: (!forced).then_some(bank),
            consumer_bank: bank,
            text,
            token_ids: ids,
        };
        self.state.spans.push(record.clone());
        Ok(record)
    }

    /// Record a batched 1-RTT `ThinkingBody` span (`<think>` body + closing `"</think>"`) under
    /// [`CartridgeBank::ThinkingStance`] and advance directly to [`RelayPhase::PostThinkingPrefill`]
    /// without consuming any of the router opener.
    pub fn step_thinking_body_span(
        &mut self,
        mut token_ids: Vec<u32>,
        text_before_close: &str,
        close_token_id: Option<u32>,
        close_piece: &str,
    ) -> Result<PenSpanRecord, CoreProtocolError> {
        if self.state.phase != RelayPhase::ThinkingBody {
            return Err(CoreProtocolError::SinglePenViolation {
                step: self.state.spans.len(),
                detail: format!(
                    "step_thinking_body_span called in phase {:?} (expected ThinkingBody)",
                    self.state.phase
                ),
            });
        }
        let tokens = self.state.thinking_tokens;
        if !matches!((close_token_id, close_piece), (None, ""))
            && (close_token_id, close_piece) != (Some(tokens.think_close), "</think>")
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "invalid separate thinking close ({close_token_id:?}, {close_piece:?}); expected ({}, </think>)", tokens.think_close
            )));
        }
        let span_text = format!("{text_before_close}{close_piece}");
        let mut candidate = self.state.thinking_buf.clone();
        candidate.push_str(&span_text);
        let Some(_) = tokens.checked_emitted_body(&candidate, &token_ids)?
        else {
            return Err(CoreProtocolError::BoundaryViolation(
                "step_thinking_body_span requires closing </think> delimiter".to_string(),
            ));
        };

        token_ids.extend(close_token_id);
        self.record_thinking_piece(token_ids, span_text, false)
    }

    /// Record a 1-or-more-BPE `ModeLabel` span under [`CartridgeBank::OrientTrunk`].
    pub fn step_router_mode_span(
        &mut self,
        token_ids: Vec<u32>,
        token_piece: &str,
    ) -> Result<PenSpanRecord, CoreProtocolError> {
        if self.state.phase != RelayPhase::ModeLabel {
            return Err(CoreProtocolError::SinglePenViolation {
                step: self.state.spans.len(),
                detail: format!(
                    "step_router_mode_span called in phase {:?} (expected ModeLabel)",
                    self.state.phase
                ),
            });
        }
        if token_ids.is_empty() {
            return Err(CoreProtocolError::BoundaryViolation(
                "ModeLabel span requires at least one token ID".to_string(),
            ));
        }
        let mut candidate = self.state.mode_buf.clone();
        candidate.push_str(token_piece);
        let orient_bank = self.resolve_bank(CartridgeBank::OrientTrunk);

        let consumer_bank = if let Some((label, _)) = candidate.split_once(']') {
            let mode = heal_mode_label_buffer(label)?;
            if let Some(legal) = &self.state.legal_modes {
                if !legal.contains(&mode) {
                    return Err(CoreProtocolError::IllegalModeForState { mode, legal: legal.clone() });
                }
            }
            let style = self.state.wire_style;
            let split = heal_delimiter_crossing(&candidate, "]", POST_MODE_FRAMING)?
                .expect("candidate contains closing bracket");
            self.state.selected_mode = Some(mode);
            self.state.mode_buf = split.head_before_delimiter;
            self.state.pending_harness_prefill = split.remaining_framing_to_prefill;
            self.state.phase = RelayPhase::PostModePrefill;
            self.resolve_bank(style.mode_label_consumer(mode, token_piece))
        } else {
            if !is_valid_mode_label_prefix(&candidate) {
                return Err(CoreProtocolError::InvalidModeLabel(candidate));
            }
            self.state.mode_buf = candidate;
            orient_bank
        };
        let record = PenSpanRecord {
            thinking_budget_forced: false,
            step_index: self.state.spans.len(),
            phase: RelayPhase::ModeLabel,
            pen: PenOwner::RouterPen,
            producer_bank: Some(orient_bank),
            consumer_bank,
            text: token_piece.to_string(),
            token_ids,
        };
        self.state.full_wire_text.push_str(token_piece);
        self.state.spans.push(record.clone());
        Ok(record)
    }

    pub(super) fn step_router_mode_token(
        &mut self,
        token_id: u32,
        token_piece: &str,
    ) -> Result<PenSpanRecord, CoreProtocolError> {
        self.step_router_mode_span(vec![token_id], token_piece)
    }

    /// Record a 1-or-more-BPE `PlanBody` span under [`CartridgeBank::ModePlan`].
    pub fn step_payload_plan_span(
        &mut self,
        token_ids: Vec<u32>,
        token_piece: &str,
    ) -> Result<PenSpanRecord, CoreProtocolError> {
        if self.state.phase != RelayPhase::PlanBody {
            return Err(CoreProtocolError::SinglePenViolation {
                step: self.state.spans.len(),
                detail: format!(
                    "step_payload_plan_span called in phase {:?} (expected PlanBody)",
                    self.state.phase
                ),
            });
        }
        if token_ids.is_empty() {
            return Err(CoreProtocolError::BoundaryViolation(
                "PlanBody span requires at least one token ID".to_string(),
            ));
        }
        let mode = self
            .state
            .selected_mode
            .expect("selected_mode must be set in PlanBody");
        let bank = self.resolve_bank(CartridgeBank::ModePlan(mode));
        let upcoming_framing = format!("{}\n", mode.route_tag().open_tag());

        let mut candidate = self.state.plan_buf.clone();
        candidate.push_str(token_piece);

        if let Some(split) = heal_delimiter_crossing(&candidate, "\n", &upcoming_framing)? {
            if split.head_before_delimiter.trim().is_empty() {
                return Err(CoreProtocolError::BoundaryViolation(
                    "empty Plan: line is not permitted".to_string(),
                ));
            }
            let clean_plan = split
                .head_before_delimiter
                .strip_prefix(' ')
                .unwrap_or(&split.head_before_delimiter)
                .to_string();
            self.state.plan_buf = clean_plan;

            let record = PenSpanRecord {
                thinking_budget_forced: false,
                step_index: self.state.spans.len(),
                phase: RelayPhase::PlanBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(bank),
                consumer_bank: bank,
                text: token_piece.to_string(),
                token_ids,
            };
            self.state.full_wire_text.push_str(token_piece);
            self.state.spans.push(record.clone());

            self.state.pending_harness_prefill = split.remaining_framing_to_prefill;
            self.state.phase = if self.state.pending_harness_prefill.is_empty() {
                RelayPhase::PayloadBody
            } else {
                RelayPhase::PostPlanPrefill
            };
            return Ok(record);
        }

        self.state.plan_buf = candidate;
        let record = PenSpanRecord {
            thinking_budget_forced: false,
            step_index: self.state.spans.len(),
            phase: RelayPhase::PlanBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(bank),
            consumer_bank: bank,
            text: token_piece.to_string(),
            token_ids,
        };
        self.state.full_wire_text.push_str(token_piece);
        self.state.spans.push(record.clone());
        Ok(record)
    }

    pub(super) fn step_payload_plan_token(
        &mut self,
        token_id: u32,
        token_piece: &str,
    ) -> Result<PenSpanRecord, CoreProtocolError> {
        self.step_payload_plan_span(vec![token_id], token_piece)
    }

    pub(super) fn step_payload_body_token(
        &mut self,
        token_id: u32,
        token_piece: &str,
    ) -> Result<PenSpanRecord, CoreProtocolError> {
        let mode = self
            .state
            .selected_mode
            .expect("selected_mode must be set in PayloadBody");
        let bank = self.resolve_bank(CartridgeBank::ModePayload(mode));

        let mut candidate = self.state.payload_buf.clone();
        candidate.push_str(token_piece);

        let mut completed = false;
        if let Some((tag_pos, matched_tag)) =
            find_any_close_tag_outside_literals(&candidate, mode, mode.route_tag(), self.state.inside_data_literal.0)
        {
            let after_tag = &candidate[tag_pos + matched_tag.len()..];
            if !after_tag.is_empty() {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "trailing bytes {:?} after closing route tag {}",
                    after_tag, matched_tag
                )));
            }
            let body_only = candidate[..tag_pos]
                .strip_suffix('\n')
                .unwrap_or(&candidate[..tag_pos])
                .to_string();
            if body_only.trim().is_empty() {
                return Err(CoreProtocolError::BoundaryViolation(
                    "empty payload body before closing route tag".to_string(),
                ));
            }
            self.state.payload_buf = body_only;
            completed = true;
        } else {
            self.state.payload_buf = candidate;
        }

        self.state.full_wire_text.push_str(token_piece);
        let consumer_bank = if completed { CartridgeBank::Base } else { bank };

        let record = PenSpanRecord {
            thinking_budget_forced: false,
            step_index: self.state.spans.len(),
            phase: RelayPhase::PayloadBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(bank),
            consumer_bank,
            text: token_piece.to_string(),
            token_ids: vec![token_id],
        };
        self.state.spans.push(record.clone());

        if completed {
            self.state.pending_harness_prefill = TURN_CLOSE_SUFFIX.to_string();
            self.state.phase = RelayPhase::TurnComplete;
        }

        Ok(record)
    }

    /// Finalize the turn once `RelayPhase::TurnComplete` is reached (flushing `<|im_end|>\n` if still pending).
    pub fn into_completed_turn(
        mut self,
        encode_fn: impl FnOnce(&str) -> Vec<u32>,
    ) -> Result<CompletedRelayTurn<QwenChatMlProtocol>, CoreProtocolError> {
        if self.state.phase != RelayPhase::TurnComplete {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "cannot finalize turn in incomplete phase {:?}",
                self.state.phase
            )));
        }
        let _ = self.flush_harness_prefill(encode_fn)?;
        verify_single_pen_schedule(&self.state.spans, self.state.inside_data_literal.0)?;
        let mode = self
            .state
            .selected_mode
            .expect("completed turn must have mode");
        let action = TypedTurnAction::parse_for_mode(mode, &self.state.payload_buf)?;
        Ok(CompletedRelayTurn {
            mode,
            route: mode.route_tag(),
            thinking: self.state.thinking_buf,
            plan: self.state.plan_buf,
            payload: self.state.payload_buf,
            action,
            full_wire_text: self.state.full_wire_text,
            spans: self.state.spans,
        })
    }
}
