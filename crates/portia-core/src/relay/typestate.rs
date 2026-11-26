//! Test-only typestate Single-Pen turn cursors (`TurnAtOpenPrefill` .. `TurnAtPayloadBody`)
//! and span-schedule invariant verifier (`verify_single_pen_schedule`).

#[cfg(test)]
use super::{CompletedRelayTurn, RelayMachine};
use super::{PenSpanRecord, RelayPhase, POST_MODE_FRAMING};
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
        Self { machine: RelayMachine::new() }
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
        let first_tid = mode.qwen35_first_token_id();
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

fn decode_mode_from_label_spans(mode_label_text: &str, step: usize) -> Result<Mode, CoreProtocolError> {
    if let Ok(Some(split)) = heal_delimiter_crossing(mode_label_text, "]", POST_MODE_FRAMING) {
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
/// 1. Exact legal phase DFA transitions:
///    `TurnOpenPrefill` (step 0) `-> ModeLabel+ -> PostModePrefill` (1) `-> PlanBody* -> PostPlanPrefill` (1)
///    `-> PayloadBody+` (followed by at most one trailing `TurnComplete` seal span).
/// 2. Consistent `Mode` across the entire turn (`ModeLabel`, `PostModePrefill`/`PlanBody`, `PostPlanPrefill`/`PayloadBody`).
/// 3. Requested and resolved bank invariants at every phase.
pub fn verify_single_pen_schedule(spans: &[PenSpanRecord]) -> Result<(), CoreProtocolError> {
    if spans.is_empty() {
        return Err(violation(0, "empty span schedule"));
    }

    let mut prev_phase: Option<RelayPhase> = None;
    let mut turn_mode: Option<Mode> = None;
    let mut mode_label_text = String::new();
    let mut mode_label_last_step = 0usize;
    let mut mode_label_verified = false;
    let mut payload_detached_to_base = false;
    let mut payload_text = String::new();

    for (idx, span) in spans.iter().enumerate() {
        if span.step_index != idx {
            return Err(violation(idx, format!("non-contiguous step_index {}", span.step_index)));
        }

        let legal_transition = matches!(
            (prev_phase, span.phase),
            (None, RelayPhase::TurnOpenPrefill)
                | (Some(RelayPhase::TurnOpenPrefill), RelayPhase::ModeLabel)
                | (Some(RelayPhase::ModeLabel), RelayPhase::ModeLabel | RelayPhase::PostModePrefill)
                | (Some(RelayPhase::PostModePrefill), RelayPhase::PlanBody | RelayPhase::PostPlanPrefill)
                | (Some(RelayPhase::PlanBody), RelayPhase::PlanBody | RelayPhase::PostPlanPrefill)
                | (Some(RelayPhase::PostPlanPrefill), RelayPhase::PayloadBody)
                | (Some(RelayPhase::PayloadBody), RelayPhase::PayloadBody | RelayPhase::TurnComplete)
        );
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
            let decoded = decode_mode_from_label_spans(&mode_label_text, mode_label_last_step)?;
            lock_or_verify_turn_mode(&mut turn_mode, decoded, mode_label_last_step, "ModeLabel")?;
            mode_label_verified = true;
        }

        match span.phase {
            RelayPhase::TurnOpenPrefill => {
                if span.pen != PenOwner::HarnessPen
                    || span.producer_bank.is_some()
                    || !matches!(span.consumer_bank, CartridgeBank::OrientTrunk | CartridgeBank::Base)
                {
                    return Err(violation(idx, format!("invalid TurnOpenPrefill span: {span:?}")));
                }
            }
            RelayPhase::ModeLabel => {
                if span.pen != PenOwner::RouterPen
                    || span.producer_bank != Some(span.consumer_bank)
                    || !matches!(span.consumer_bank, CartridgeBank::OrientTrunk | CartridgeBank::Base)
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
            RelayPhase::ThinkingBody | RelayPhase::PostThinkingPrefill => {
                return Err(violation(
                    idx,
                    format!("{:?} is valid only on InklingExoIsaProtocol", span.phase),
                ));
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
    let resolved_mode = turn_mode
        .ok_or_else(|| violation(spans.len() - 1, "schedule completed without a resolved Mode"))?;
    if !super::has_completed_close_tag_outside_literals(&payload_text, resolved_mode) {
        return Err(violation(
            spans.len() - 1,
            "PayloadBody missing closing route tag",
        ));
    }

    for (idx, span) in spans.iter().enumerate() {
        let (req_prod, req_cons) = (
            span.requested_producer_bank(resolved_mode),
            span.requested_consumer_bank(resolved_mode),
        );
        let ok = match span.phase {
            RelayPhase::TurnOpenPrefill => req_prod.is_none() && req_cons == CartridgeBank::OrientTrunk,
            RelayPhase::ModeLabel => {
                req_prod == Some(CartridgeBank::OrientTrunk) && req_cons == CartridgeBank::OrientTrunk
            }
            RelayPhase::PostModePrefill => {
                req_prod.is_none() && req_cons == CartridgeBank::ModePlan(resolved_mode)
            }
            RelayPhase::PlanBody => {
                req_prod == Some(CartridgeBank::ModePlan(resolved_mode))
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
            RelayPhase::ThinkingBody | RelayPhase::PostThinkingPrefill => false,
        };
        if !ok {
            return Err(violation(idx, format!("requested bank mismatch at {:?}", span.phase)));
        }
    }
    Ok(())
}
