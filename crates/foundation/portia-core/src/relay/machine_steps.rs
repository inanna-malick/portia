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
    QWEN3_EOS_ENDOFTEXT, QWEN3_IM_END, QWEN3_IM_START, TOKEN_IM_END, TOKEN_IM_START,
};
use crate::{CartridgeBank, CoreProtocolError, PenOwner};

const QWEN35_EOS_ENDOFTEXT: u32 = 248_044;

fn is_forbidden_thinking_stop_id(token_id: u32) -> bool {
    matches!(
        token_id,
        TOKEN_IM_END
            | QWEN35_EOS_ENDOFTEXT
            | TOKEN_IM_START
            | QWEN3_IM_END
            | QWEN3_EOS_ENDOFTEXT
            | QWEN3_IM_START
    )
}

fn contains_forbidden_thinking_stop_text(text: &str) -> bool {
    text.contains("<|im_end|>") || text.contains("<|endoftext|>") || text.contains("<|im_start|>")
}

impl RelayMachine<QwenChatMlProtocol> {
    pub(super) fn step_thinking_body_token(
        &mut self,
        token_id: u32,
        token_piece: &str,
    ) -> Result<PenSpanRecord, CoreProtocolError> {
        if is_forbidden_thinking_stop_id(token_id) || contains_forbidden_thinking_stop_text(token_piece) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "unclosed <think> in ThinkingBody: stop token ({token_id}, {token_piece:?}) emitted before </think>"
            )));
        }
        let base_bank = self.resolve_bank(CartridgeBank::Base);
        let mut candidate = self.state.plan_buf.clone();
        candidate.push_str(token_piece);

        if let Some(split) =
            heal_delimiter_crossing(&candidate, "</think>", POST_THINK_MODE_OPEN_FRAMING)?
        {
            self.state.plan_buf = split.head_before_delimiter;
            let record = PenSpanRecord {
                step_index: self.state.spans.len(),
                phase: RelayPhase::ThinkingBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(base_bank),
                consumer_bank: base_bank,
                text: token_piece.to_string(),
                token_ids: vec![token_id],
            };
            self.state.full_wire_text.push_str(token_piece);
            self.state.spans.push(record.clone());
            self.state.pending_harness_prefill = split.remaining_framing_to_prefill;
            self.state.phase = if self.state.pending_harness_prefill.is_empty() {
                RelayPhase::ModeLabel
            } else {
                RelayPhase::PostThinkingPrefill
            };
            return Ok(record);
        }

        self.state.plan_buf = candidate;
        let record = PenSpanRecord {
            step_index: self.state.spans.len(),
            phase: RelayPhase::ThinkingBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(base_bank),
            consumer_bank: base_bank,
            text: token_piece.to_string(),
            token_ids: vec![token_id],
        };
        self.state.full_wire_text.push_str(token_piece);
        self.state.spans.push(record.clone());
        Ok(record)
    }

    /// Record a batched 1-RTT `ThinkingBody` span (`<think>` body + closing `"</think>"`) under
    /// [`CartridgeBank::Base`] and advance directly to [`RelayPhase::PostThinkingPrefill`]
    /// (or [`RelayPhase::ModeLabel`] if `POST_THINK_MODE_OPEN_FRAMING` was fully straddled).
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
        if token_ids.iter().copied().any(is_forbidden_thinking_stop_id)
            || close_token_id.is_some_and(is_forbidden_thinking_stop_id)
            || contains_forbidden_thinking_stop_text(text_before_close)
            || contains_forbidden_thinking_stop_text(close_piece)
        {
            return Err(CoreProtocolError::BoundaryViolation(
                "unclosed <think> in ThinkingBody: stop token emitted before </think>".to_string(),
            ));
        }
        if let Some(close_tid) = close_token_id {
            token_ids.push(close_tid);
        }
        let span_text = format!("{text_before_close}{close_piece}");
        let mut candidate = self.state.plan_buf.clone();
        candidate.push_str(&span_text);
        let Some(split) =
            heal_delimiter_crossing(&candidate, "</think>", POST_THINK_MODE_OPEN_FRAMING)?
        else {
            return Err(CoreProtocolError::BoundaryViolation(
                "step_thinking_body_span requires closing </think> delimiter".to_string(),
            ));
        };

        let base_bank = self.resolve_bank(CartridgeBank::Base);
        self.state.plan_buf = split.head_before_delimiter;
        let record = PenSpanRecord {
            step_index: self.state.spans.len(),
            phase: RelayPhase::ThinkingBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(base_bank),
            consumer_bank: base_bank,
            text: span_text.clone(),
            token_ids,
        };
        self.state.full_wire_text.push_str(&span_text);
        self.state.spans.push(record.clone());
        self.state.pending_harness_prefill = split.remaining_framing_to_prefill;
        self.state.phase = if self.state.pending_harness_prefill.is_empty() {
            RelayPhase::ModeLabel
        } else {
            RelayPhase::PostThinkingPrefill
        };
        Ok(record)
    }

    pub(super) fn step_router_mode_token(
        &mut self,
        token_id: u32,
        token_piece: &str,
    ) -> Result<PenSpanRecord, CoreProtocolError> {
        let mut candidate = self.state.mode_buf.clone();
        candidate.push_str(token_piece);
        let orient_bank = self.resolve_bank(CartridgeBank::OrientTrunk);

        if self.state.wire_style.is_post_think() {
            if let Some(bracket_pos) = candidate.find(']') {
                let mode = heal_mode_label_buffer(&candidate[..bracket_pos])?;
                if let Some(legal) = self.state.legal_modes.as_ref() {
                    if !legal.contains(&mode) {
                        return Err(CoreProtocolError::IllegalModeForState {
                            mode,
                            legal: legal.clone(),
                        });
                    }
                }
                let upcoming_framing = format!("\n{}\n", mode.route_tag().open_tag());
                let split = heal_delimiter_crossing(&candidate, "]", &upcoming_framing)?
                    .expect("closing bracket already located in candidate");
                self.state.selected_mode = Some(mode);
                self.state.mode_buf = split.head_before_delimiter;

                let record = PenSpanRecord {
                    step_index: self.state.spans.len(),
                    phase: RelayPhase::ModeLabel,
                    pen: PenOwner::RouterPen,
                    producer_bank: Some(orient_bank),
                    consumer_bank: orient_bank,
                    text: token_piece.to_string(),
                    token_ids: vec![token_id],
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
        } else if let Some(split) = heal_delimiter_crossing(&candidate, "]", POST_MODE_FRAMING)? {
            let mode = heal_mode_label_buffer(&split.head_before_delimiter)?;
            if let Some(legal) = self.state.legal_modes.as_ref() {
                if !legal.contains(&mode) {
                    return Err(CoreProtocolError::IllegalModeForState {
                        mode,
                        legal: legal.clone(),
                    });
                }
            }
            self.state.selected_mode = Some(mode);
            self.state.mode_buf = split.head_before_delimiter;

            let record = PenSpanRecord {
                step_index: self.state.spans.len(),
                phase: RelayPhase::ModeLabel,
                pen: PenOwner::RouterPen,
                producer_bank: Some(orient_bank),
                consumer_bank: orient_bank,
                text: token_piece.to_string(),
                token_ids: vec![token_id],
            };
            self.state.full_wire_text.push_str(token_piece);
            self.state.spans.push(record.clone());

            self.state.pending_harness_prefill = split.remaining_framing_to_prefill;
            self.state.phase = if self.state.pending_harness_prefill.is_empty() {
                RelayPhase::PlanBody
            } else {
                RelayPhase::PostModePrefill
            };
            return Ok(record);
        }

        if !is_valid_mode_label_prefix(&candidate) {
            return Err(CoreProtocolError::InvalidModeLabel(candidate));
        }

        self.state.mode_buf = candidate;
        let record = PenSpanRecord {
            step_index: self.state.spans.len(),
            phase: RelayPhase::ModeLabel,
            pen: PenOwner::RouterPen,
            producer_bank: Some(orient_bank),
            consumer_bank: orient_bank,
            text: token_piece.to_string(),
            token_ids: vec![token_id],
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
        let mode = self
            .state
            .selected_mode
            .expect("selected_mode must be set in PlanBody");
        let bank = self.resolve_bank(CartridgeBank::ModePlan(mode));
        let upcoming_framing = format!("</think>\n{}\n", mode.route_tag().open_tag());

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
            let (wire_piece, recorded_tid) = if split.healed_double_newline {
                let piece = token_piece
                    .find('\n')
                    .map_or(token_piece, |first_nl| &token_piece[..=first_nl]);
                let tid = if token_id == crate::bpe::TOKEN_DOUBLE_NEWLINE && piece == "\n" {
                    crate::bpe::TOKEN_NEWLINE
                } else {
                    token_id
                };
                (piece, tid)
            } else {
                (token_piece, token_id)
            };

            let record = PenSpanRecord {
                step_index: self.state.spans.len(),
                phase: RelayPhase::PlanBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(bank),
                consumer_bank: bank,
                text: wire_piece.to_string(),
                token_ids: vec![recorded_tid],
            };
            self.state.full_wire_text.push_str(wire_piece);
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
            step_index: self.state.spans.len(),
            phase: RelayPhase::PlanBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(bank),
            consumer_bank: bank,
            text: token_piece.to_string(),
            token_ids: vec![token_id],
        };
        self.state.full_wire_text.push_str(token_piece);
        self.state.spans.push(record.clone());
        Ok(record)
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
        let mut wire_piece = token_piece;
        if let Some((tag_pos, matched_tag)) =
            find_any_close_tag_outside_literals(&candidate, mode, mode.route_tag())
        {
            let after_tag = &candidate[tag_pos + matched_tag.len()..];
            if !after_tag.trim().is_empty() {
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
            if !after_tag.is_empty() && token_piece.len() >= after_tag.len() {
                wire_piece = &token_piece[..token_piece.len() - after_tag.len()];
            }
            self.state.payload_buf = body_only;
            completed = true;
        } else {
            self.state.payload_buf = candidate;
        }

        self.state.full_wire_text.push_str(wire_piece);
        let consumer_bank = if completed { CartridgeBank::Base } else { bank };

        let record = PenSpanRecord {
            step_index: self.state.spans.len(),
            phase: RelayPhase::PayloadBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(bank),
            consumer_bank,
            text: wire_piece.to_string(),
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
        verify_single_pen_schedule(&self.state.spans)?;
        let mode = self
            .state
            .selected_mode
            .expect("completed turn must have mode");
        let action = TypedTurnAction::parse_for_mode(mode, &self.state.payload_buf)?;
        Ok(CompletedRelayTurn {
            mode,
            route: mode.route_tag(),
            plan: self.state.plan_buf,
            payload: self.state.payload_buf,
            action,
            full_wire_text: self.state.full_wire_text,
            spans: self.state.spans,
        })
    }
}
