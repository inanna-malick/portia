use super::*;

impl WireProtocol for InklingExoIsaProtocol {
    type ModeId = ExoChannel;
    type Route = ExoChannel;
    type Action = ExoIsaTurnAction;
    type TurnSpec = ExoIsaTurnRequestSpec;
    type State = InklingExoRelayState;
    type PayloadSyntax = ();
    fn bind_data_syntax(_: fn(&str) -> bool) {}

    const DISPATCH_STYLE: RelayDispatchStyle = RelayDispatchStyle::SpanRpcRelay;

    fn begin_turn_coalgebra(
        bank_resolution: BankResolutionPolicy,
        spec: &Self::TurnSpec,
        _thinking_tokens: Option<crate::bpe::QwenThinkingTokens>,
        _syntax: (),
    ) -> TurnCoalgebraStep<Self> {
        let resolved_spec = ExoIsaTurnRequestSpec {
            role_stance_bank: bank_resolution.resolve(spec.role_stance_bank),
            orient_bank: bank_resolution.resolve(spec.orient_bank),
            branches: spec
                .branches
                .iter()
                .map(|b| ExoIsaBranchSpec {
                    plan_gear_shift: b.plan_gear_shift.as_ref().map(|g| ExoPlanGearShiftSpec {
                        plan_bank: bank_resolution.resolve(g.plan_bank),
                        ..g.clone()
                    }),
                    payload_bank: bank_resolution.resolve(b.payload_bank),
                    ..b.clone()
                })
                .collect(),
            ..spec.clone()
        };
        let state = InklingExoRelayState {
            bank_resolution,
            spec: Some(spec.clone()),
            spans: Vec::new(),
        };
        TurnCoalgebraStep::GenerateSpan {
            req: resolved_spec,
            cont: TurnSpanCont {
                state,
                spec: spec.clone(),
            },
        }
    }

    fn verify_pen_schedule(spans: &[PenSpanRecord], _syntax: ()) -> Result<(), CoreProtocolError> {
        Self::verify_pen_schedule(spans)
    }

    fn resume_span_coalgebra(
        state: Self::State,
        spec: Self::TurnSpec,
        reply: GenerateSpanReply,
    ) -> Result<TurnCoalgebraStep<Self>, CoreProtocolError> {
        let completed = Self::finalize_span_output(&state.bank_resolution, &spec, reply)?;
        Ok(TurnCoalgebraStep::Complete(completed))
    }

    fn current_span_count(state: &Self::State) -> usize {
        state.spans.len()
    }

    fn route_as_span_route(route: Self::Route) -> RouteTag {
        match route {
            ExoChannel::Respond | ExoChannel::Escalate | ExoChannel::MsgParent => RouteTag::ToInquirer,
            ExoChannel::Fork
            | ExoChannel::Bash
            | ExoChannel::Rewind
            | ExoChannel::MsgSubagent
            | ExoChannel::Read
            | ExoChannel::Rg
            | ExoChannel::Edit
            | ExoChannel::Commit
            | ExoChannel::Fold
            | ExoChannel::Python => RouteTag::ToDatabase,
        }
    }
}

impl InklingExoIsaProtocol {
    pub(crate) fn initial_state(bank_resolution: BankResolutionPolicy) -> InklingExoRelayState {
        InklingExoRelayState {
            bank_resolution,
            spec: None,
            spans: Vec::new(),
        }
    }

    pub fn verify_pen_schedule(spans: &[PenSpanRecord]) -> Result<(), CoreProtocolError> {
        if spans.is_empty() {
            return Err(span_violation(0, "empty InklingExoIsaProtocol span schedule"));
        }

        let mut prev_phase: Option<RelayPhase> = None;
        let mut opened_thinking = false;
        let mut closed_thinking = false;
        let mut thinking_bank_locked: Option<CartridgeBank> = None;
        let mut plan_bank_locked: Option<CartridgeBank> = None;
        let mut payload_producer_locked: Option<CartridgeBank> = None;
        let mut payload_detached_to_base = false;
        let mut mode_label_forms: Vec<spans::ModeLabelForm> = Vec::new();
        let mut all_tokens: Vec<u32> = Vec::new();

        for (idx, span) in spans.iter().enumerate() {
            if span.thinking_budget_forced
                && (span.phase != RelayPhase::PostThinkingPrefill
                    || !opened_thinking
                    || closed_thinking
                    || span.token_ids != [TOK_END_MESSAGE, TOK_MESSAGE_MODEL])
            {
                return Err(span_violation(idx, "invalid Inkling forced thinking close"));
            }
            if span.step_index != idx {
                return Err(span_violation(
                    idx,
                    format!("non-contiguous step_index {} at step {idx}", span.step_index),
                ));
            }
            check_no_forbidden_tokens(&span.token_ids, idx, "span.token_ids")?;

            let last_mode_is_tml = mode_label_forms
                .last()
                .copied()
                .is_some_and(spans::ModeLabelForm::is_tml_v0);
            let legal_transition = matches!(
                (prev_phase, span.phase),
                (None, RelayPhase::TurnOpenPrefill)
                    | (
                        Some(RelayPhase::TurnOpenPrefill),
                        RelayPhase::ThinkingBody
                            | RelayPhase::PostModePrefill
                            | RelayPhase::PostThinkingPrefill
                            | RelayPhase::ModeLabel
                    )
                    | (
                        Some(RelayPhase::ThinkingBody),
                        RelayPhase::ThinkingBody
                            | RelayPhase::PostModePrefill
                            | RelayPhase::PlanBody
                            | RelayPhase::PostThinkingPrefill
                    )
                    | (
                        Some(RelayPhase::PostModePrefill),
                        RelayPhase::PlanBody | RelayPhase::PostThinkingPrefill
                    )
                    | (
                        Some(RelayPhase::PlanBody),
                        RelayPhase::PlanBody | RelayPhase::PostThinkingPrefill
                    )
                    | (Some(RelayPhase::PostThinkingPrefill), RelayPhase::ModeLabel)
                    | (
                        Some(RelayPhase::ModeLabel),
                        RelayPhase::PostPlanPrefill | RelayPhase::PayloadBody
                    )
                    | (Some(RelayPhase::PostPlanPrefill), RelayPhase::PayloadBody)
                    | (
                        Some(RelayPhase::PayloadBody),
                        RelayPhase::PayloadBody | RelayPhase::TurnComplete
                    )
            ) || (prev_phase == Some(RelayPhase::ModeLabel)
                && span.phase == RelayPhase::TurnComplete
                && last_mode_is_tml)
                || (prev_phase == Some(RelayPhase::PayloadBody)
                    && span.phase == RelayPhase::ModeLabel
                    && payload_detached_to_base
                    && last_mode_is_tml);
            if !legal_transition {
                return Err(span_violation(
                    idx,
                    format!(
                        "illegal InklingExoIsaProtocol phase transition {:?} -> {:?} at step {idx}",
                        prev_phase, span.phase
                    ),
                ));
            }

            match span.phase {
                RelayPhase::TurnOpenPrefill => {
                    if span.pen != PenOwner::HarnessPen || span.producer_bank.is_some() {
                        return Err(span_violation(
                            idx,
                            format!("invalid TurnOpenPrefill span: {span:?}"),
                        ));
                    }
                    match span.token_ids.as_slice() {
                        [TOK_MESSAGE_MODEL] => {
                            if !matches!(
                                span.consumer_bank,
                                CartridgeBank::OrientTrunk | CartridgeBank::Base
                            ) {
                                return Err(span_violation(
                                    idx,
                                    format!(
                                        "invalid TurnOpenPrefill consumer_bank {:?} for non-thinking open",
                                        span.consumer_bank
                                    ),
                                ));
                            }
                            opened_thinking = false;
                        }
                        [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING, rest @ ..] => {
                            check_all_plain_tokens(rest, idx, "TurnOpenPrefill")?;
                            if !matches!(
                                span.consumer_bank,
                                CartridgeBank::ExoRole(_)
                                    | CartridgeBank::ExoPlan(_)
                                    | CartridgeBank::OrientTrunk
                                    | CartridgeBank::Base
                            ) {
                                return Err(span_violation(
                                    idx,
                                    format!(
                                        "invalid TurnOpenPrefill consumer_bank {:?} for thinking open",
                                        span.consumer_bank
                                    ),
                                ));
                            }
                            if matches!(
                                span.consumer_bank,
                                CartridgeBank::ExoRole(_) | CartridgeBank::ExoPlan(_)
                            ) {
                                thinking_bank_locked = Some(span.consumer_bank);
                            }
                            opened_thinking = true;
                        }
                        other => {
                            return Err(span_violation(
                                idx,
                                format!("invalid TurnOpenPrefill token_ids {other:?}"),
                            ));
                        }
                    }
                }
                RelayPhase::ThinkingBody => {
                    if !opened_thinking || closed_thinking {
                        return Err(span_violation(
                            idx,
                            "ThinkingBody emitted when <|content_thinking|> is not open",
                        ));
                    }
                    if span.pen != PenOwner::PayloadPen || span.token_ids.is_empty() {
                        return Err(span_violation(
                            idx,
                            format!("invalid ThinkingBody span: {span:?}"),
                        ));
                    }
                    let Some(prod) = span.producer_bank else {
                        return Err(span_violation(idx, "ThinkingBody missing producer_bank"));
                    };
                    if !matches!(
                        prod,
                        CartridgeBank::ExoRole(_) | CartridgeBank::OrientTrunk | CartridgeBank::Base
                    ) {
                        return Err(span_violation(
                            idx,
                            format!("invalid ThinkingBody producer_bank {prod:?}"),
                        ));
                    }
                    if let Some(prev_tb) = thinking_bank_locked {
                        if prod != prev_tb {
                            return Err(span_violation(
                                idx,
                                format!("inconsistent ThinkingBody bank: expected {prev_tb:?}, got {prod:?}"),
                            ));
                        }
                    } else {
                        thinking_bank_locked = Some(prod);
                    }
                    if span.token_ids.last().copied() == Some(TOK_END_MESSAGE) {
                        check_all_plain_tokens(
                            &span.token_ids[..span.token_ids.len() - 1],
                            idx,
                            "ThinkingBody",
                        )?;
                        if !matches!(
                            span.consumer_bank,
                            CartridgeBank::OrientTrunk | CartridgeBank::Base
                        ) {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "ThinkingBody closing TOK_END_MESSAGE must detach consumer_bank to OrientTrunk or Base, got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                        closed_thinking = true;
                    } else {
                        if span.consumer_bank != prod {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "non-closing ThinkingBody span must keep consumer_bank == producer_bank ({prod:?}), got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                        check_all_plain_tokens(&span.token_ids, idx, "ThinkingBody")?;
                    }
                }
                RelayPhase::PostModePrefill => {
                    if !opened_thinking
                        || closed_thinking
                        || span.pen != PenOwner::HarnessPen
                        || span.producer_bank.is_some()
                        || span.token_ids.is_empty()
                        || !matches!(
                            span.consumer_bank,
                            CartridgeBank::ExoPlan(_) | CartridgeBank::Base
                        )
                    {
                        return Err(span_violation(
                            idx,
                            format!("invalid intra-CoT PostModePrefill span: {span:?}"),
                        ));
                    }
                    plan_bank_locked = Some(span.consumer_bank);
                    check_all_plain_tokens(&span.token_ids, idx, "PostModePrefill")?;
                }
                RelayPhase::PlanBody => {
                    if !opened_thinking
                        || closed_thinking
                        || span.pen != PenOwner::PayloadPen
                        || span.token_ids.is_empty()
                    {
                        return Err(span_violation(idx, format!("invalid PlanBody span: {span:?}")));
                    }
                    let Some(prod) = span.producer_bank else {
                        return Err(span_violation(idx, "PlanBody missing producer_bank"));
                    };
                    if !matches!(prod, CartridgeBank::ExoPlan(_) | CartridgeBank::Base) {
                        return Err(span_violation(
                            idx,
                            format!("invalid PlanBody producer_bank {prod:?}"),
                        ));
                    }
                    if let Some(prev_pb) = plan_bank_locked {
                        if prod != prev_pb {
                            return Err(span_violation(
                                idx,
                                format!("inconsistent PlanBody bank: expected {prev_pb:?}, got {prod:?}"),
                            ));
                        }
                    } else {
                        plan_bank_locked = Some(prod);
                    }
                    if span.token_ids.last().copied() == Some(TOK_END_MESSAGE) {
                        check_all_plain_tokens(&span.token_ids[..span.token_ids.len() - 1], idx, "PlanBody")?;
                        if !matches!(
                            span.consumer_bank,
                            CartridgeBank::OrientTrunk | CartridgeBank::Base
                        ) {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "PlanBody closing TOK_END_MESSAGE must detach consumer_bank to OrientTrunk or Base, got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                        closed_thinking = true;
                    } else {
                        if span.consumer_bank != prod {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "non-closing PlanBody span must keep consumer_bank == producer_bank ({prod:?}), got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                        check_all_plain_tokens(&span.token_ids, idx, "PlanBody")?;
                    }
                }
                RelayPhase::PostThinkingPrefill => {
                    if !opened_thinking {
                        return Err(span_violation(
                            idx,
                            "PostThinkingPrefill emitted without retained thinking open",
                        ));
                    }
                    if span.pen != PenOwner::HarnessPen
                        || span.producer_bank.is_some()
                        || !matches!(
                            span.consumer_bank,
                            CartridgeBank::OrientTrunk | CartridgeBank::Base
                        )
                    {
                        return Err(span_violation(
                            idx,
                            format!("invalid PostThinkingPrefill span: {span:?}"),
                        ));
                    }
                    if closed_thinking {
                        if span.token_ids.as_slice() != [TOK_MESSAGE_MODEL] {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "invalid PostThinkingPrefill token_ids {:?} after closed thinking (expected [200001])",
                                    span.token_ids
                                ),
                            ));
                        }
                    } else {
                        if !matches!(
                            span.token_ids.as_slice(),
                            [TOK_END_MESSAGE, TOK_MESSAGE_MODEL] | [TOK_END_MESSAGE]
                        ) {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "invalid PostThinkingPrefill token_ids {:?} (expected [200010, 200001] or [200010])",
                                    span.token_ids
                                ),
                            ));
                        }
                        closed_thinking = true;
                    }
                }
                RelayPhase::ModeLabel => {
                    if opened_thinking && !closed_thinking {
                        return Err(span_violation(
                            idx,
                            "ModeLabel reached before PostThinkingPrefill closed <|content_thinking|>",
                        ));
                    }
                    if span.pen != PenOwner::RouterPen
                        || !matches!(
                            span.producer_bank,
                            Some(CartridgeBank::OrientTrunk | CartridgeBank::Base)
                        )
                        || !matches!(
                            span.consumer_bank,
                            CartridgeBank::OrientTrunk | CartridgeBank::ExoPayload(_) | CartridgeBank::Base
                        )
                        || span.token_ids.is_empty()
                    {
                        return Err(span_violation(idx, format!("invalid ModeLabel span: {span:?}")));
                    }
                    let is_subsequent = !mode_label_forms.is_empty();
                    let form = spans::classify_mode_label_tokens(&span.token_ids, is_subsequent)
                        .map_err(|msg| span_violation(idx, format!("{msg}: {span:?}")))?;
                    if is_subsequent {
                        payload_detached_to_base = false;
                        payload_producer_locked = None;
                    }
                    mode_label_forms.push(form);
                }
                RelayPhase::PostPlanPrefill => {
                    if span.pen != PenOwner::HarnessPen
                        || span.producer_bank.is_some()
                        || span.token_ids.is_empty()
                        || !matches!(
                            span.consumer_bank,
                            CartridgeBank::ExoPayload(_) | CartridgeBank::Base
                        )
                    {
                        return Err(span_violation(
                            idx,
                            format!("invalid PostPlanPrefill HUD span: {span:?}"),
                        ));
                    }
                    check_all_plain_tokens(&span.token_ids, idx, "PostPlanPrefill")?;
                }
                RelayPhase::PayloadBody => {
                    if payload_detached_to_base {
                        return Err(span_violation(
                            idx,
                            "PayloadBody span emitted after consumer_bank already detached to Base on TOK_END_MESSAGE",
                        ));
                    }
                    if span.pen != PenOwner::PayloadPen || span.token_ids.is_empty() {
                        return Err(span_violation(idx, format!("invalid PayloadBody span: {span:?}")));
                    }
                    let Some(prod) = span.producer_bank else {
                        return Err(span_violation(idx, "PayloadBody span missing producer_bank"));
                    };
                    if !matches!(prod, CartridgeBank::ExoPayload(_) | CartridgeBank::Base) {
                        return Err(span_violation(
                            idx,
                            format!("invalid PayloadBody producer_bank {prod:?}"),
                        ));
                    }
                    if let Some(prev_prod) = payload_producer_locked {
                        if prod != prev_prod {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "inconsistent PayloadBody producer_bank: expected {prev_prod:?}, got {prod:?}"
                                ),
                            ));
                        }
                    } else {
                        payload_producer_locked = Some(prod);
                    }

                    let last_tok = *span.token_ids.last().expect("checked non-empty above");
                    let body_prefix = &span.token_ids[..span.token_ids.len() - 1];
                    check_all_plain_tokens(body_prefix, idx, "PayloadBody")?;

                    if last_tok == TOK_END_MESSAGE {
                        if span.consumer_bank != CartridgeBank::Base {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "PayloadBody closing TOK_END_MESSAGE (200010) must detach consumer_bank to Base, got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                        payload_detached_to_base = true;
                    } else {
                        if last_tok >= INKLING_NATURAL_VOCAB_LIMIT {
                            return Err(span_violation(
                                idx,
                                format!("unexpected control token {last_tok} inside PayloadBody"),
                            ));
                        }
                        if span.consumer_bank != prod {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "non-closing PayloadBody span must keep consumer_bank == producer_bank ({prod:?}), got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                    }
                }
                RelayPhase::TurnComplete => {
                    if span.pen != PenOwner::HarnessPen
                        || span.producer_bank.is_some()
                        || span.consumer_bank != CartridgeBank::Base
                    {
                        return Err(span_violation(
                            idx,
                            format!("invalid TurnComplete span (expected HarnessPen -> Base): {span:?}"),
                        ));
                    }
                    if payload_detached_to_base {
                        if span.token_ids.as_slice() != [TOK_MODEL_END_SAMPLING] {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "invalid TurnComplete token_ids {:?} after PayloadBody TOK_END_MESSAGE (expected [200006])",
                                    span.token_ids
                                ),
                            ));
                        }
                    } else if span.token_ids.as_slice() == [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING] {
                        payload_detached_to_base = true;
                    } else {
                        return Err(span_violation(
                            idx,
                            format!(
                                "TurnComplete must either follow PayloadBody TOK_END_MESSAGE -> Base with [200006] or detach HarnessPen with [200010, 200006], got {:?}",
                                span.token_ids
                            ),
                        ));
                    }
                }
            }

            all_tokens.extend_from_slice(&span.token_ids);
            prev_phase = Some(span.phase);
        }

        if prev_phase != Some(RelayPhase::TurnComplete) {
            return Err(span_violation(
                spans.len() - 1,
                format!(
                    "InklingExoIsaProtocol span schedule must terminate in TurnComplete, ended in {prev_phase:?}"
                ),
            ));
        }

        if mode_label_forms.is_empty() {
            return Err(span_violation(
                0,
                "ModeLabel span missing from InklingExoIsaProtocol schedule",
            ));
        }
        if mode_label_forms.len() > 1
            && !mode_label_forms
                .iter()
                .copied()
                .all(spans::ModeLabelForm::is_tml_v0)
        {
            return Err(span_violation(
                0,
                format!("multiple ModeLabel spans are legal only on tml_v0 frames, got {mode_label_forms:?}"),
            ));
        }

        validate_framed_wire(&all_tokens).map_err(|err| span_violation(spans.len() - 1, err.to_string()))?;

        Ok(())
    }

}
