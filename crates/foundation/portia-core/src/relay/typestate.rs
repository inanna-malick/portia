//! Test-only typestate Single-Pen turn cursors (`TurnAtOpenPrefill` .. `TurnAtPayloadBody`)
//! and span-schedule invariant verifier (`verify_single_pen_schedule`).

#[cfg(test)]
use super::{CompletedRelayTurn, RelayMachine};
use super::{
    PenSpanRecord, QwenTurnWireStyle, RelayPhase, POST_MODE_FRAMING,
    POST_THINK_MODE_OPEN_FRAMING,
};
use crate::bpe::{heal_delimiter_crossing, heal_mode_label_buffer};
use crate::{CartridgeBank, CoreProtocolError, Mode, PenOwner};

#[cfg(test)]
pub(super) struct TurnAtOpenPrefill {
    machine: RelayMachine,
}
#[cfg(test)]
pub(super) struct TurnAtThinkingBody {
    machine: RelayMachine,
}
#[cfg(test)]
pub(super) struct TurnAtPostThinkingPrefill {
    machine: RelayMachine,
}
#[cfg(test)]
pub(super) struct TurnAtRouterDecision {
    machine: RelayMachine,
}
#[cfg(test)]
pub(super) struct TurnAtPostModePrefill {
    machine: RelayMachine,
    mode: Mode,
}
#[cfg(test)]
pub(super) struct TurnAtPlanBody {
    machine: RelayMachine,
    mode: Mode,
}
#[cfg(test)]
pub(super) struct TurnAtPostPlanPrefill {
    machine: RelayMachine,
    mode: Mode,
}
#[cfg(test)]
pub(super) struct TurnAtPayloadBody {
    machine: RelayMachine,
    mode: Mode,
}

#[cfg(test)]
impl Default for TurnAtOpenPrefill {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
impl TurnAtOpenPrefill {
    pub fn new() -> Self {
        Self { machine: RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote) }
    }

    pub fn harness_open(
        mut self,
        encode_fn: impl FnOnce(&str) -> Vec<u32>,
    ) -> Result<TurnAtThinkingBody, CoreProtocolError> {
        self.machine.flush_harness_prefill(encode_fn)?;
        Ok(TurnAtThinkingBody { machine: self.machine })
    }
}

#[cfg(test)]
impl TurnAtThinkingBody {
    pub fn thinking_body(mut self, text: &str) -> Result<TurnAtPostThinkingPrefill, CoreProtocolError> {
        let close = crate::bpe::QwenThinkingTokens::QWEN35.think_close;
        let ids = if text.is_empty() { Vec::new() } else { vec![99] };
        self.machine.step_thinking_body_span(ids, text, Some(close), "</think>")?;
        Ok(TurnAtPostThinkingPrefill { machine: self.machine })
    }
}

#[cfg(test)]
impl TurnAtPostThinkingPrefill {
    pub fn harness_mode_open(
        mut self,
        encode_fn: impl FnOnce(&str) -> Vec<u32>,
    ) -> Result<TurnAtRouterDecision, CoreProtocolError> {
        self.machine.flush_harness_prefill(encode_fn)?;
        Ok(TurnAtRouterDecision { machine: self.machine })
    }
}

#[cfg(test)]
impl TurnAtRouterDecision {
    /// `RouterPen` selects `mode` (`" <MODE>]"`) under `OrientTrunk` and hands the pen to `HarnessPen`.
    pub fn router_select(mut self, mode: Mode) -> Result<TurnAtPostModePrefill, CoreProtocolError> {
        let first_tid = 100;
        let chunk = format!(" {}]", mode.as_str());
        self.machine.step_trunk_token(first_tid, &chunk)?;
        Ok(TurnAtPostModePrefill { machine: self.machine, mode })
    }
}

#[cfg(test)]
impl TurnAtPostModePrefill {
    /// `HarnessPen` (`H = 0`) fast-forwards `\nPlan:` under `ModePlan(self.mode)` (falling back to `Base`).
    pub fn harness_plan_header(
        mut self,
        encode_fn: impl FnOnce(&str) -> Vec<u32>,
    ) -> Result<TurnAtPlanBody, CoreProtocolError> {
        self.machine.flush_harness_prefill(encode_fn)?;
        Ok(TurnAtPlanBody { machine: self.machine, mode: self.mode })
    }
}

#[cfg(test)]
impl TurnAtPlanBody {
    /// `PayloadPen` emits the single-line `Plan:` text ending in `\n` under `ModePlan(self.mode)`.
    pub fn payload_plan(
        mut self,
        plan_token_id: u32,
        plan_line: &str,
    ) -> Result<TurnAtPostPlanPrefill, CoreProtocolError> {
        let with_nl = if plan_line.ends_with('\n') {
            plan_line.to_string()
        } else {
            format!("{}\n", plan_line)
        };
        self.machine.step_trunk_token(plan_token_id, &with_nl)?;
        Ok(TurnAtPostPlanPrefill { machine: self.machine, mode: self.mode })
    }
}

#[cfg(test)]
impl TurnAtPostPlanPrefill {
    /// `HarnessPen` (`H = 0`) fast-forwards the selected route opener under `ModePayload(self.mode)`.
    pub fn harness_route_open(
        mut self,
        encode_fn: impl FnOnce(&str) -> Vec<u32>,
    ) -> Result<TurnAtPayloadBody, CoreProtocolError> {
        self.machine.flush_harness_prefill(encode_fn)?;
        Ok(TurnAtPayloadBody { machine: self.machine, mode: self.mode })
    }
}

#[cfg(test)]
impl TurnAtPayloadBody {
    /// `PayloadPen` emits the payload body and closing route tag (`</sql>`, `</to_user>`, or `</result>`),
    /// and `HarnessPen` seals `<|im_end|>\n` under `CartridgeBank::Base`, returning a verified [`CompletedRelayTurn`].
    pub fn payload_body(
        mut self,
        body_token_id: u32,
        payload_body_without_close_tag: &str,
        encode_close_fn: impl FnOnce(&str) -> Vec<u32>,
    ) -> Result<CompletedRelayTurn, CoreProtocolError> {
        let close_tag = self.mode.route_tag().close_tag();
        let full_chunk = format!("{}\n{}", payload_body_without_close_tag.trim_end(), close_tag);
        self.machine.step_trunk_token(body_token_id, &full_chunk)?;
        self.machine.into_completed_turn(encode_close_fn)
    }
}

fn violation(step: usize, detail: impl Into<String>) -> CoreProtocolError {
    CoreProtocolError::SinglePenViolation {
        step,
        detail: detail.into(),
    }
}

/// Verify pen ownership, framing, phase order and bank handoffs on a Qwen turn.
pub fn verify_single_pen_schedule(spans: &[PenSpanRecord], inside_data_literal: fn(&str) -> bool) -> Result<(), CoreProtocolError> {
    if spans.is_empty() {
        return Err(violation(0, "empty span schedule"));
    }

    let style = QwenTurnWireStyle::from_turn_open_prefill(&spans[0].text)
        .ok_or_else(|| violation(0, "unknown turn opener"))?;
    let mut plan_text = String::new();
    let mut plan_prefill = None;
    let mut route_prefill = None;

    let mut prev_phase: Option<RelayPhase> = None;
    let mut turn_mode: Option<Mode> = None;
    let mut thinking_text = String::new();
    let mut mode_label_text = String::new();
    let mut payload_closed = false;
    let mut payload_text = String::new();

    for (idx, span) in spans.iter().enumerate() {
        if span.thinking_budget_forced && !(span.phase == RelayPhase::ThinkingBody
            && span.pen == PenOwner::HarnessPen && span.producer_bank.is_none()
            && span.text == "</think>" && span.token_ids.len() == 1) {
            return Err(violation(idx, "invalid forced Post thinking close"));
        }
        if span.step_index != idx {
            return Err(violation(idx, format!("non-contiguous step_index {}", span.step_index)));
        }

        let legal_transition = matches!(
            (prev_phase, span.phase),
            (None, RelayPhase::TurnOpenPrefill)
                | (Some(RelayPhase::TurnOpenPrefill), RelayPhase::ThinkingBody)
                | (Some(RelayPhase::ThinkingBody), RelayPhase::ThinkingBody | RelayPhase::PostThinkingPrefill)
                | (Some(RelayPhase::PostThinkingPrefill), RelayPhase::ModeLabel)
                | (Some(RelayPhase::ModeLabel), RelayPhase::ModeLabel | RelayPhase::PostModePrefill)
                | (Some(RelayPhase::PostModePrefill), RelayPhase::PlanBody)
                | (Some(RelayPhase::PlanBody), RelayPhase::PlanBody | RelayPhase::PostPlanPrefill)
                | (Some(RelayPhase::PostPlanPrefill), RelayPhase::PayloadBody)
                | (Some(RelayPhase::PayloadBody), RelayPhase::PayloadBody | RelayPhase::TurnComplete)
        ) || (prev_phase == Some(RelayPhase::PlanBody)
            && span.phase == RelayPhase::PayloadBody && route_prefill.as_deref() == Some(""));
        if !legal_transition {
            return Err(violation(
                idx,
                format!("illegal phase transition {:?} -> {:?} at step {idx}", prev_phase, span.phase),
            ));
        }

        match span.phase {
            RelayPhase::TurnOpenPrefill => {
                let valid_bank = matches!(span.consumer_bank, CartridgeBank::ThinkingStance | CartridgeBank::Base);
                if span.pen != PenOwner::HarnessPen || span.producer_bank.is_some() || !valid_bank {
                    return Err(violation(idx, format!("invalid TurnOpenPrefill span: {span:?}")));
                }
            }
            RelayPhase::ThinkingBody => {
                if thinking_text.ends_with("</think>") {
                    return Err(violation(idx, "ThinkingBody after exact </think> close"));
                }
                if !matches!(span.consumer_bank, CartridgeBank::ThinkingStance | CartridgeBank::Base)
                    || (!span.thinking_budget_forced && (span.pen != PenOwner::PayloadPen
                        || span.producer_bank != Some(span.consumer_bank)))
                {
                    return Err(violation(idx, format!("invalid ThinkingBody span: {span:?}")));
                }
                thinking_text.push_str(&span.text);
            }
            RelayPhase::PostThinkingPrefill => {
                if span.pen != PenOwner::HarnessPen
                    || span.text != POST_THINK_MODE_OPEN_FRAMING
                    || span.producer_bank.is_some()
                    || !matches!(span.consumer_bank, CartridgeBank::OrientTrunk | CartridgeBank::Base)
                {
                    return Err(violation(
                        idx,
                        format!("invalid PostThinkingPrefill span: {span:?}"),
                    ));
                }
            }
            RelayPhase::ModeLabel => {
                if span.pen != PenOwner::RouterPen
                    || !matches!(span.producer_bank, Some(CartridgeBank::OrientTrunk | CartridgeBank::Base))
                {
                    return Err(violation(idx, format!("invalid ModeLabel span: {span:?}")));
                }
                if mode_label_text.contains(']') {
                    return Err(violation(idx, "ModeLabel continues after closing bracket"));
                }
                mode_label_text.push_str(&span.text);
                let requested = if let Some(split) = heal_delimiter_crossing(&mode_label_text, "]", POST_MODE_FRAMING)? {
                    let mode = heal_mode_label_buffer(&split.head_before_delimiter)?;
                    turn_mode = Some(mode);
                    plan_prefill = Some(split.remaining_framing_to_prefill);
                    style.mode_label_consumer(mode, &span.text)
                } else {
                    CartridgeBank::OrientTrunk
                };
                let valid_consumer = if requested == CartridgeBank::OrientTrunk {
                    Some(span.consumer_bank) == span.producer_bank
                } else {
                    span.consumer_bank == requested || span.consumer_bank == CartridgeBank::Base
                };
                if !valid_consumer {
                    return Err(violation(idx, "invalid mode label consume bank"));
                }
            }
            RelayPhase::PostModePrefill => {
                if plan_prefill.as_deref() != Some(span.text.as_str()) {
                    return Err(violation(idx, "invalid plan header framing"));
                }
                if span.pen != PenOwner::HarnessPen || span.producer_bank.is_some() {
                    return Err(violation(idx, format!("invalid PostModePrefill span: {span:?}")));
                }
                match span.consumer_bank {
                    CartridgeBank::ModePlan(m) if Some(m) == turn_mode => {}
                    CartridgeBank::Base => {}
                    other => return Err(violation(idx, format!("invalid PostModePrefill bank {other:?}"))),
                }
            }
            RelayPhase::PlanBody => {
                if route_prefill.is_some() {
                    return Err(violation(idx, "PlanBody continues after closing newline"));
                }
                plan_text.push_str(&span.text);
                let route = turn_mode.expect("PostModePrefill decoded the mode").route_tag();
                if let Some(split) = heal_delimiter_crossing(&plan_text, "\n", &format!("{}\n", route.open_tag()))? {
                    if split.head_before_delimiter.trim().is_empty() {
                        return Err(violation(idx, "empty plan line"));
                    }
                    route_prefill = Some(split.remaining_framing_to_prefill);
                }
                if span.pen != PenOwner::PayloadPen || span.producer_bank != Some(span.consumer_bank) {
                    return Err(violation(idx, format!("invalid PlanBody span: {span:?}")));
                }
                match span.consumer_bank {
                    CartridgeBank::ModePlan(m) if Some(m) == turn_mode => {}
                    CartridgeBank::Base => {}
                    other => return Err(violation(idx, format!("invalid PlanBody bank {other:?}"))),
                }
            }
            RelayPhase::PostPlanPrefill => {
                if route_prefill.as_deref() != Some(span.text.as_str()) || span.text.is_empty() {
                    return Err(violation(idx, "invalid route opener after plan line"));
                }
                if span.pen != PenOwner::HarnessPen || span.producer_bank.is_some() {
                    return Err(violation(idx, format!("invalid PostPlanPrefill span: {span:?}")));
                }
                match span.consumer_bank {
                    CartridgeBank::ModePayload(m) if Some(m) == turn_mode => {}
                    CartridgeBank::Base => {}
                    other => return Err(violation(idx, format!("invalid PostPlanPrefill bank {other:?}"))),
                }
            }
            RelayPhase::PayloadBody => {
                if payload_closed || span.pen != PenOwner::PayloadPen {
                    return Err(violation(idx, format!("invalid PayloadBody span: {span:?}")));
                }
                let prod = match span.producer_bank {
                    Some(CartridgeBank::ModePayload(m)) if Some(m) == turn_mode => CartridgeBank::ModePayload(m),
                    Some(CartridgeBank::Base) => CartridgeBank::Base,
                    other => return Err(violation(idx, format!("invalid PayloadBody producer {other:?}"))),
                };
                payload_text.push_str(&span.text);
                let mode = turn_mode.expect("PostModePrefill decoded the mode");
                if let Some((pos, tag)) = super::scanners::find_any_close_tag_outside_literals(
                    &payload_text, mode, mode.route_tag(), inside_data_literal,
                ) {
                    if pos + tag.len() != payload_text.len() || payload_text[..pos].trim().is_empty() {
                        return Err(violation(idx, "invalid payload body or trailing bytes after route close"));
                    }
                    payload_closed = true;
                }
                let expected_consumer = if payload_closed { CartridgeBank::Base } else { prod };
                if span.consumer_bank != expected_consumer {
                    return Err(violation(idx, format!("PayloadBody consumer mismatch: {span:?}")));
                }
            }
            RelayPhase::TurnComplete => {
                if span.pen != PenOwner::HarnessPen
                    || span.producer_bank.is_some()
                    || span.text != super::TURN_CLOSE_SUFFIX
                    || span.consumer_bank != CartridgeBank::Base
                {
                    return Err(violation(idx, format!("invalid TurnComplete span: {span:?}")));
                }
            }
        }
        prev_phase = Some(span.phase);
    }

    if !matches!(prev_phase, Some(RelayPhase::PayloadBody | RelayPhase::TurnComplete)) {
        return Err(violation(
            spans.len() - 1,
            format!("incomplete schedule terminating in {prev_phase:?}"),
        ));
    }
    if crate::bpe::exact_thinking_body(&thinking_text)
        .map_err(|e| violation(1, e.to_string()))?
        .is_none()
    {
        return Err(violation(1, "ThinkingBody missing closing </think> delimiter"));
    }
    if !payload_closed {
        return Err(violation(spans.len() - 1, "PayloadBody missing closing route tag"));
    }
    Ok(())
}
