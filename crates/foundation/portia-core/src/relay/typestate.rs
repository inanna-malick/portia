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

    /// `HarnessPen` (`H = 0`) prefills `<|im_start|>assistant\n<think>\n[MODE:` under `OrientTrunk`.
    pub fn harness_open(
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
    /// `HarnessPen` (`H = 0`) fast-forwards the selected route opener after `</think>\n` under `ModePayload(self.mode)`.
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

fn lock_or_verify_turn_mode(
    turn_mode: &mut Option<Mode>,
    candidate: Mode,
    step: usize,
    source: &str,
) -> Result<(), CoreProtocolError> {
    if let Some(existing) = *turn_mode {
        if existing != candidate {
            return Err(violation(
                step,
                format!("inconsistent Mode at {source}: expected {existing:?}, got {candidate:?}"),
            ));
        }
    } else {
        *turn_mode = Some(candidate);
    }
    Ok(())
}

fn decode_mode_from_label_spans(
    mode_label_text: &str,
    is_post_think: bool,
    step: usize,
) -> Result<Mode, CoreProtocolError> {
    if is_post_think {
        if let Some(bracket_pos) = mode_label_text.find(']') {
            if let Ok(mode) = heal_mode_label_buffer(&mode_label_text[..bracket_pos]) {
                let upcoming = format!("\n{}\n", mode.route_tag().open_tag());
                if heal_delimiter_crossing(mode_label_text, "]", &upcoming)
                    .ok()
                    .flatten()
                    .is_some()
                {
                    return Ok(mode);
                }
            }
        }
    } else if let Ok(Some(split)) = heal_delimiter_crossing(mode_label_text, "]", POST_MODE_FRAMING)
    {
        if let Ok(mode) = heal_mode_label_buffer(&split.head_before_delimiter) {
            return Ok(mode);
        }
    }
    let trimmed = mode_label_text.trim().trim_end_matches(']').trim();
    heal_mode_label_buffer(trimmed)
        .or_else(|_| {
            Mode::parse_flexible(&trimmed.to_ascii_uppercase())
                .ok_or_else(|| violation(step, format!("invalid ModeLabel text {mode_label_text:?}")))
        })
}

/// Verify the Single-Pen handoff law and complete turn-phase DFA across a recorded span trace:
/// 1. Exact legal phase DFA transitions for either disjoint Qwen wire framing:
///    - `PreThinkWithPlan`: `TurnOpenPrefill (OrientTrunk) -> ModeLabel+ -> PostModePrefill (1) -> PlanBody* -> PostPlanPrefill (1) -> PayloadBody+ -> TurnComplete?`
///    - `PostThinkDirect`: `TurnOpenPrefill (ThinkingStance) -> ThinkingBody+ (ThinkingStance) -> PostThinkingPrefill (OrientTrunk) -> ModeLabel+ (OrientTrunk) -> PostPlanPrefill (ModePayload) -> PayloadBody+ -> TurnComplete?`
/// 2. Consistent `Mode` across the entire turn (`ModeLabel`, `PostModePrefill`/`PlanBody`, `PostPlanPrefill`/`PayloadBody`).
/// 3. Requested and resolved bank invariants at every phase, rejecting hybrid/malformed mixtures.
pub fn verify_single_pen_schedule(spans: &[PenSpanRecord], inside_data_literal: fn(&str) -> bool) -> Result<(), CoreProtocolError> {
    if spans.is_empty() {
        return Err(violation(0, "empty span schedule"));
    }

    let style = QwenTurnWireStyle::from_turn_open_prefill(&spans[0].text)
        .ok_or_else(|| violation(0, "unknown turn opener"))?;
    let is_post_think = style.is_post_think();

    let mut prev_phase: Option<RelayPhase> = None;
    let mut turn_mode: Option<Mode> = None;
    let mut thinking_text = String::new();
    let mut mode_label_text = String::new();
    let mut mode_label_last_step = 0usize;
    let mut mode_label_verified = false;
    let mut payload_detached_to_base = false;
    let mut payload_text = String::new();

    for (idx, span) in spans.iter().enumerate() {
        if span.thinking_budget_forced && !(is_post_think && span.phase == RelayPhase::ThinkingBody
            && span.pen == PenOwner::HarnessPen && span.producer_bank.is_none()
            && span.text == "</think>" && matches!(span.token_ids.as_slice(),
                [crate::bpe::TOKEN_THINK_CLOSE] | [crate::bpe::QWEN3_THINK_CLOSE])) {
            return Err(violation(idx, "invalid forced Post thinking close"));
        }
        if span.step_index != idx {
            return Err(violation(idx, format!("non-contiguous step_index {}", span.step_index)));
        }

        let legal_transition = if is_post_think && prev_phase == Some(RelayPhase::TurnOpenPrefill) {
            span.phase == RelayPhase::ThinkingBody
        } else if is_post_think {
            matches!(
                (prev_phase, span.phase),
                (None, RelayPhase::TurnOpenPrefill)
                    | (
                        Some(RelayPhase::ThinkingBody),
                        RelayPhase::ThinkingBody | RelayPhase::PostThinkingPrefill
                    )
                    | (Some(RelayPhase::PostThinkingPrefill), RelayPhase::ModeLabel)
                    | (
                        Some(RelayPhase::ModeLabel),
                        RelayPhase::ModeLabel | RelayPhase::PostPlanPrefill
                    )
                    | (Some(RelayPhase::PostPlanPrefill), RelayPhase::PayloadBody)
                    | (
                        Some(RelayPhase::PayloadBody),
                        RelayPhase::PayloadBody | RelayPhase::TurnComplete
                    )
            )
        } else {
            matches!(
                (prev_phase, span.phase),
                (None, RelayPhase::TurnOpenPrefill)
                    | (Some(RelayPhase::TurnOpenPrefill), RelayPhase::ModeLabel)
                    | (
                        Some(RelayPhase::ModeLabel),
                        RelayPhase::ModeLabel | RelayPhase::PostModePrefill
                    )
                    | (
                        Some(RelayPhase::PostModePrefill),
                        RelayPhase::PlanBody | RelayPhase::PostPlanPrefill
                    )
                    | (
                        Some(RelayPhase::PlanBody),
                        RelayPhase::PlanBody | RelayPhase::PostPlanPrefill
                    )
                    | (Some(RelayPhase::PostPlanPrefill), RelayPhase::PayloadBody)
                    | (
                        Some(RelayPhase::PayloadBody),
                        RelayPhase::PayloadBody | RelayPhase::TurnComplete
                    )
            )
        };
        if !legal_transition {
            return Err(violation(
                idx,
                format!("illegal phase transition {:?} -> {:?} at step {idx}", prev_phase, span.phase),
            ));
        }

        if prev_phase == Some(RelayPhase::ModeLabel)
            && span.phase != RelayPhase::ModeLabel
            && !mode_label_verified
        {
            let decoded =
                decode_mode_from_label_spans(&mode_label_text, is_post_think, mode_label_last_step)?;
            lock_or_verify_turn_mode(&mut turn_mode, decoded, mode_label_last_step, "ModeLabel")?;
            mode_label_verified = true;
        }

        match span.phase {
            RelayPhase::TurnOpenPrefill => {
                let valid_bank = if is_post_think {
                    matches!(span.consumer_bank, CartridgeBank::ThinkingStance | CartridgeBank::Base)
                } else {
                    matches!(span.consumer_bank, CartridgeBank::OrientTrunk | CartridgeBank::Base)
                };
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
                mode_label_text.push_str(&span.text);
                mode_label_last_step = idx;
            }
            RelayPhase::PostModePrefill => {
                if span.pen != PenOwner::HarnessPen || span.producer_bank.is_some() {
                    return Err(violation(idx, format!("invalid PostModePrefill span: {span:?}")));
                }
                match span.consumer_bank {
                    CartridgeBank::ModePlan(m) => {
                        lock_or_verify_turn_mode(&mut turn_mode, m, idx, "PostModePrefill")?;
                    }
                    CartridgeBank::Base => {}
                    other => return Err(violation(idx, format!("invalid PostModePrefill bank {other:?}"))),
                }
            }
            RelayPhase::PlanBody => {
                if span.pen != PenOwner::PayloadPen || span.producer_bank != Some(span.consumer_bank) {
                    return Err(violation(idx, format!("invalid PlanBody span: {span:?}")));
                }
                match span.consumer_bank {
                    CartridgeBank::ModePlan(m) => {
                        lock_or_verify_turn_mode(&mut turn_mode, m, idx, "PlanBody")?;
                    }
                    CartridgeBank::Base => {}
                    other => return Err(violation(idx, format!("invalid PlanBody bank {other:?}"))),
                }
            }
            RelayPhase::PostPlanPrefill => {
                if span.pen != PenOwner::HarnessPen || span.producer_bank.is_some() {
                    return Err(violation(idx, format!("invalid PostPlanPrefill span: {span:?}")));
                }
                match span.consumer_bank {
                    CartridgeBank::ModePayload(m) => {
                        lock_or_verify_turn_mode(&mut turn_mode, m, idx, "PostPlanPrefill")?;
                    }
                    CartridgeBank::Base => {}
                    other => return Err(violation(idx, format!("invalid PostPlanPrefill bank {other:?}"))),
                }
            }
            RelayPhase::PayloadBody => {
                if payload_detached_to_base || span.pen != PenOwner::PayloadPen {
                    return Err(violation(idx, format!("invalid PayloadBody span: {span:?}")));
                }
                let prod = match span.producer_bank {
                    Some(CartridgeBank::ModePayload(m)) => {
                        lock_or_verify_turn_mode(&mut turn_mode, m, idx, "PayloadBody")?;
                        CartridgeBank::ModePayload(m)
                    }
                    Some(CartridgeBank::Base) => CartridgeBank::Base,
                    other => return Err(violation(idx, format!("invalid PayloadBody producer {other:?}"))),
                };
                if span.consumer_bank != prod && span.consumer_bank != CartridgeBank::Base {
                    return Err(violation(idx, format!("PayloadBody consumer mismatch: {span:?}")));
                }
                if prod != CartridgeBank::Base && span.consumer_bank == CartridgeBank::Base {
                    payload_detached_to_base = true;
                }
                payload_text.push_str(&span.text);
            }
            RelayPhase::TurnComplete => {
                if span.pen != PenOwner::HarnessPen
                    || span.producer_bank.is_some()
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
    if is_post_think {
        let closed_think =
            crate::bpe::exact_thinking_body(&thinking_text)
                .map_err(|e| violation(1, e.to_string()))?
                .is_some();
        if !closed_think {
            return Err(violation(1, "ThinkingBody missing closing </think> delimiter"));
        }
    }
    let resolved_mode = turn_mode
        .ok_or_else(|| violation(spans.len() - 1, "schedule completed without a resolved Mode"))?;
    if !super::has_completed_close_tag_outside_literals(&payload_text, resolved_mode, inside_data_literal) {
        return Err(violation(
            spans.len() - 1,
            "PayloadBody missing closing route tag",
        ));
    }

    for (idx, span) in spans.iter().enumerate() {
        let (req_prod, req_cons) = (
            span.requested_producer_bank(resolved_mode),
            span.requested_consumer_bank(resolved_mode, style, inside_data_literal),
        );
        let ok = match span.phase {
            RelayPhase::TurnOpenPrefill => {
                let expected_cons = if is_post_think {
                    CartridgeBank::ThinkingStance
                } else {
                    CartridgeBank::OrientTrunk
                };
                req_prod.is_none() && req_cons == expected_cons
            }
            RelayPhase::ThinkingBody => {
                is_post_think
                    && req_prod == (!span.thinking_budget_forced).then_some(CartridgeBank::ThinkingStance)
                    && req_cons == CartridgeBank::ThinkingStance
            }
            RelayPhase::PostThinkingPrefill => {
                is_post_think && req_prod.is_none() && req_cons == CartridgeBank::OrientTrunk
            }
            RelayPhase::ModeLabel => {
                req_prod == Some(CartridgeBank::OrientTrunk)
                    && (span.consumer_bank == req_cons || span.consumer_bank == CartridgeBank::Base)
                    && (req_cons != CartridgeBank::OrientTrunk || Some(span.consumer_bank) == span.producer_bank)
            }
            RelayPhase::PostModePrefill => {
                !is_post_think
                    && req_prod.is_none()
                    && req_cons == CartridgeBank::ModePlan(resolved_mode)
            }
            RelayPhase::PlanBody => {
                !is_post_think
                    && req_prod == Some(CartridgeBank::ModePlan(resolved_mode))
                    && req_cons == CartridgeBank::ModePlan(resolved_mode)
            }
            RelayPhase::PostPlanPrefill => {
                req_prod.is_none() && req_cons == CartridgeBank::ModePayload(resolved_mode)
            }
            RelayPhase::PayloadBody => {
                req_prod == Some(CartridgeBank::ModePayload(resolved_mode))
                    && (matches!(req_cons, CartridgeBank::ModePayload(m) if m == resolved_mode)
                        || req_cons == CartridgeBank::Base)
            }
            RelayPhase::TurnComplete => req_prod.is_none() && req_cons == CartridgeBank::Base,
        };
        if !ok {
            return Err(violation(idx, format!("requested bank mismatch at {:?}", span.phase)));
        }
    }
    Ok(())
}
