//! `RelayMachine<P>` runtime state automaton implementing `HarnessPen -> RouterPen -> PayloadPen`
//! across `QwenChatMlProtocol` (token-stepped) and `InklingExoIsaProtocol` (Option C 1-RTT span RPC).

use super::protocol::qwen_chatml::QwenRelayState;
use super::protocol::{
    ExoIsaTurnOutput, ExoIsaTurnRequestSpec, InklingExoIsaProtocol, QwenChatMlProtocol,
    WireProtocol,
};
use super::{
    BankResolutionPolicy, CompletedRelayTurn, GrammarCartridgeSpec, NonEmptyLiterals,
    PayloadGrammarAutomaton, PenSpanRecord, PlannedTrunkStep, QwenTurnWireStyle, RelayPhase,
    SpanCartridge, PLAN_BODY_SINGLE_LINE_LARK,
};
use crate::{CartridgeBank, CoreProtocolError, Mode, PenOwner};

/// Deterministic `HarnessPen -> RouterPen -> PayloadPen` state machine parameterized over
/// `P: WireProtocol` (defaulting to [`QwenChatMlProtocol`]).
#[derive(Debug, Clone, PartialEq)]
pub struct RelayMachine<P: WireProtocol = QwenChatMlProtocol> {
    pub(super) state: P::State,
}

impl RelayMachine<InklingExoIsaProtocol> {
    /// Construct an `InklingExoIsaProtocol` relay bound to `bank_resolution` and `spec`.
    #[must_use]
    pub fn new_inkling(
        bank_resolution: BankResolutionPolicy,
        spec: ExoIsaTurnRequestSpec,
    ) -> Self {
        let mut s = InklingExoIsaProtocol::initial_state(bank_resolution);
        s.spec = Some(spec);
        Self { state: s }
    }

    /// Complete an `InklingExoIsaProtocol` Option C span turn from `output`.
    pub fn complete_span_turn(
        self,
        output: ExoIsaTurnOutput,
    ) -> Result<CompletedRelayTurn<InklingExoIsaProtocol>, CoreProtocolError> {
        let spec = self.state.spec.ok_or_else(|| {
            CoreProtocolError::BoundaryViolation(
                "InklingExoIsaProtocol turn finalized without bound ExoIsaTurnRequestSpec"
                    .to_string(),
            )
        })?;
        InklingExoIsaProtocol::finalize_span_output(&self.state.bank_resolution, &spec, output)
    }
}

impl RelayMachine<QwenChatMlProtocol> {
    pub fn new(inside_data_literal: fn(&str) -> bool) -> Self {
        Self::with_bank_resolution(BankResolutionPolicy::default(), inside_data_literal)
    }

    /// Construct a [`RelayMachine`] with an explicit [`BankResolutionPolicy`].
    #[must_use]
    pub fn with_bank_resolution(bank_resolution: BankResolutionPolicy, inside_data_literal: fn(&str) -> bool) -> Self {
        Self { state: QwenRelayState::with_bank_resolution(bank_resolution, inside_data_literal) }
    }

    /// Construct a [`RelayMachine`] with an explicit [`BankResolutionPolicy`] and [`QwenTurnWireStyle`].
    #[must_use]
    pub fn with_wire_style(
        bank_resolution: BankResolutionPolicy,
        wire_style: QwenTurnWireStyle,
        inside_data_literal: fn(&str) -> bool,
    ) -> Self {
        Self::for_qwen_turn(bank_resolution, wire_style, crate::bpe::QwenThinkingTokens::QWEN35, inside_data_literal)
    }

    pub fn for_qwen_turn(
        bank_resolution: BankResolutionPolicy,
        wire_style: QwenTurnWireStyle,
        thinking_tokens: crate::bpe::QwenThinkingTokens,
        inside_data_literal: fn(&str) -> bool,
    ) -> Self {
        Self { state: QwenRelayState::with_wire_style(bank_resolution, wire_style, thinking_tokens, inside_data_literal) }
    }

    /// Plan a payload from the acknowledged route opener to its close. Each token passes
    /// through the same literal-aware boundary and bank transition as a live sampled token.
    pub fn payload_token_schedule<'a>(
        mode: Mode,
        bank_resolution: BankResolutionPolicy,
        tokens: impl IntoIterator<Item = (u32, &'a str)>,
        inside_data_literal: fn(&str) -> bool,
    ) -> Result<Vec<PenSpanRecord>, CoreProtocolError> {
        let mut machine = Self::with_bank_resolution(bank_resolution, inside_data_literal);
        machine.state.phase = RelayPhase::PayloadBody;
        machine.state.selected_mode = Some(mode);
        machine.state.pending_harness_prefill.clear();
        for (id, piece) in tokens {
            machine.step_trunk_token(id, piece)?;
        }
        if machine.phase() != RelayPhase::TurnComplete {
            return Err(CoreProtocolError::BoundaryViolation(
                "payload token stream did not close its route".to_owned(),
            ));
        }
        Ok(machine.state.spans)
    }

    /// Return the active [`QwenTurnWireStyle`] bound onto this turn relay.
    #[must_use]
    pub const fn wire_style(&self) -> QwenTurnWireStyle {
        self.state.wire_style
    }

    /// Borrow the currently bound [`BankResolutionPolicy`].
    #[must_use]
    pub fn bank_resolution(&self) -> &BankResolutionPolicy {
        &self.state.bank_resolution
    }

    /// Resolve a `requested` [`CartridgeBank`] through the bound [`BankResolutionPolicy`].
    #[must_use]
    pub fn resolve_bank(&self, requested: CartridgeBank) -> CartridgeBank {
        self.state.bank_resolution.resolve(requested)
    }

    /// Bind the admissible mode set for the current turn from the mounted
    /// [`PayloadGrammarAutomaton::legal_modes`] (`[MODE:` router decision).
    pub fn bind_legal_modes<G: PayloadGrammarAutomaton + ?Sized>(
        &mut self,
        grammar: &G,
    ) -> &mut Self {
        self.state.legal_modes = Some(grammar.legal_modes());
        self
    }

    /// The bound admissible mode set (`None` until [`Self::bind_legal_modes`] runs).
    pub fn bound_legal_modes(&self) -> Option<&[Mode]> {
        self.state.legal_modes.as_deref()
    }

    /// [`Self::step_trunk_token`] under `grammar`'s admissible-mode set.
    pub fn step_trunk_token_under_grammar<G: PayloadGrammarAutomaton + ?Sized>(
        &mut self,
        token_id: u32,
        token_piece: &str,
        grammar: &G,
    ) -> Result<PenSpanRecord, CoreProtocolError> {
        self.bind_legal_modes(grammar);
        self.step_trunk_token(token_id, token_piece)
    }

    /// [`Self::plan_sampled_trunk_token`] under `grammar`'s admissible-mode set.
    pub fn plan_sampled_trunk_token_under_grammar<G: PayloadGrammarAutomaton + ?Sized>(
        &mut self,
        token_id: u32,
        token_piece: &str,
        grammar: &G,
    ) -> Result<PlannedTrunkStep, CoreProtocolError> {
        self.bind_legal_modes(grammar);
        self.plan_sampled_trunk_token(token_id, token_piece)
    }

    pub fn phase(&self) -> RelayPhase {
        self.state.phase
    }

    pub fn selected_mode(&self) -> Option<Mode> {
        self.state.selected_mode
    }

    pub fn plan_buf(&self) -> &str {
        &self.state.plan_buf
    }

    pub fn payload_buf(&self) -> &str {
        &self.state.payload_buf
    }

    /// Return the active [`SpanCartridge`] (`(weight_bank, grammar_spec)`) at the current phase.
    pub fn active_span_cartridge<G: PayloadGrammarAutomaton + ?Sized>(
        &self,
        grammar: &G,
    ) -> SpanCartridge {
        let weight_bank = self.active_cartridge_bank();
        let grammar_spec = match self.state.phase {
            RelayPhase::ModeLabel => {
                let mut literals = grammar
                    .legal_modes()
                    .into_iter()
                    .flat_map(|m| {
                        let label = format!(" {}]", m.as_str());
                        // Qwen3's ] + newline is a single token (921).
                        let straddled = (self.state.thinking_tokens.think_close == crate::bpe::QWEN3_THINK_CLOSE)
                            .then(|| format!("{label}\n"));
                        std::iter::once(label).chain(straddled)
                    });
                match literals.next() {
                    None => GrammarCartridgeSpec::Unconstrained,
                    Some(first) => GrammarCartridgeSpec::LiteralSet(
                        NonEmptyLiterals::from_nonempty(first, literals),
                    ),
                }
            }
            RelayPhase::PlanBody => {
                GrammarCartridgeSpec::LarkGrammar(PLAN_BODY_SINGLE_LINE_LARK.to_string())
            }
            RelayPhase::PayloadBody => self
                .state
                .selected_mode
                .map(|mode| grammar.grammar_cartridge_spec(mode))
                .unwrap_or(GrammarCartridgeSpec::Unconstrained),
            RelayPhase::ThinkingBody
            | RelayPhase::PostThinkingPrefill
            | RelayPhase::TurnOpenPrefill
            | RelayPhase::PostModePrefill
            | RelayPhase::PostPlanPrefill
            | RelayPhase::TurnComplete => GrammarCartridgeSpec::Unconstrained,
        };
        SpanCartridge::new(weight_bank, grammar_spec)
    }

    /// Which pen exclusively holds the cursor (`|ActivePen(t)| == 1`) right now.
    pub fn active_pen(&self) -> PenOwner {
        match self.state.phase {
            RelayPhase::PostThinkingPrefill
            | RelayPhase::TurnOpenPrefill
            | RelayPhase::PostModePrefill
            | RelayPhase::PostPlanPrefill
            | RelayPhase::TurnComplete => PenOwner::HarnessPen,
            RelayPhase::ModeLabel => PenOwner::RouterPen,
            RelayPhase::ThinkingBody | RelayPhase::PlanBody | RelayPhase::PayloadBody => {
                PenOwner::PayloadPen
            }
        }
    }

    /// Canonical requested [`CartridgeBank`] for the current phase before manifest resolution.
    #[must_use]
    pub fn active_requested_cartridge_bank(&self) -> CartridgeBank {
        match self.state.phase {
            RelayPhase::TurnOpenPrefill => {
                if self.state.wire_style.is_post_think() {
                    CartridgeBank::Base
                } else {
                    CartridgeBank::OrientTrunk
                }
            }
            RelayPhase::PostThinkingPrefill | RelayPhase::ModeLabel => CartridgeBank::OrientTrunk,
            RelayPhase::ThinkingBody => {
                if self.state.wire_style.is_post_think() {
                    CartridgeBank::Base
                } else {
                    let mode = self
                        .state
                        .selected_mode
                        .expect("selected_mode must be locked before ModePlan ThinkingBody");
                    CartridgeBank::ModePlan(mode)
                }
            }
            RelayPhase::PostModePrefill | RelayPhase::PlanBody => {
                let mode = self
                    .state
                    .selected_mode
                    .expect("selected_mode must be locked before PostModePrefill / PlanBody");
                CartridgeBank::ModePlan(mode)
            }
            RelayPhase::PostPlanPrefill | RelayPhase::PayloadBody => {
                let mode = self
                    .state
                    .selected_mode
                    .expect("selected_mode must be locked before PostPlanPrefill / PayloadBody");
                CartridgeBank::ModePayload(mode)
            }
            RelayPhase::TurnComplete => CartridgeBank::Base,
        }
    }

    /// Resolved [`CartridgeBank`] mounted in the model rack at the current phase under [`Self::bank_resolution`].
    #[must_use]
    pub fn active_cartridge_bank(&self) -> CartridgeBank {
        self.resolve_bank(self.active_requested_cartridge_bank())
    }

    /// Consume the pending `H = 0` `HarnessPen` prefill chunk and advance to the next phase.
    pub fn flush_harness_prefill(
        &mut self,
        encode_fn: impl FnOnce(&str) -> Vec<u32>,
    ) -> Result<Option<PenSpanRecord>, CoreProtocolError> {
        if self.active_pen() != PenOwner::HarnessPen || self.state.pending_harness_prefill.is_empty()
        {
            return Ok(None);
        }
        let text = std::mem::take(&mut self.state.pending_harness_prefill);
        let token_ids = encode_fn(&text);
        let consumer_bank = self.active_cartridge_bank();
        let phase_at_record = self.state.phase;

        let record = PenSpanRecord {
            step_index: self.state.spans.len(),
            phase: phase_at_record,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank,
            text: text.clone(),
            token_ids,
        };
        self.state.full_wire_text.push_str(&text);
        self.state.spans.push(record.clone());

        self.state.phase = match self.state.phase {
            RelayPhase::TurnOpenPrefill => {
                if self.state.wire_style.is_post_think() {
                    RelayPhase::ThinkingBody
                } else {
                    RelayPhase::ModeLabel
                }
            }
            RelayPhase::PostThinkingPrefill => RelayPhase::ModeLabel,
            RelayPhase::PostModePrefill => RelayPhase::PlanBody,
            RelayPhase::PostPlanPrefill => RelayPhase::PayloadBody,
            RelayPhase::TurnComplete => RelayPhase::TurnComplete,
            RelayPhase::ThinkingBody
            | RelayPhase::ModeLabel
            | RelayPhase::PlanBody
            | RelayPhase::PayloadBody => {
                self.state.phase
            }
        };

        Ok(Some(record))
    }

    /// Plan the exact `consume_bank` handoff for a newly sampled trunk token (`RouterPen` or
    /// `PayloadPen`) **before** the runtime worker forwards `token_id` into `past_key_values`.
    pub fn plan_sampled_trunk_token(
        &mut self,
        token_id: u32,
        token_piece: &str,
    ) -> Result<PlannedTrunkStep, CoreProtocolError> {
        let (requested_producer_bank, span) = match self.state.phase {
            RelayPhase::ThinkingBody => (
                CartridgeBank::Base,
                self.step_thinking_body_token(token_id, token_piece)?,
            ),
            RelayPhase::ModeLabel => (
                CartridgeBank::OrientTrunk,
                self.step_router_mode_token(token_id, token_piece)?,
            ),
            RelayPhase::PlanBody => {
                let mode = self
                    .state
                    .selected_mode
                    .expect("selected_mode must be set in PlanBody");
                (
                    CartridgeBank::ModePlan(mode),
                    self.step_payload_plan_token(token_id, token_piece)?,
                )
            }
            RelayPhase::PayloadBody => {
                let mode = self
                    .state
                    .selected_mode
                    .expect("selected_mode must be set in PayloadBody");
                (
                    CartridgeBank::ModePayload(mode),
                    self.step_payload_body_token(token_id, token_piece)?,
                )
            }
            RelayPhase::PostThinkingPrefill
            | RelayPhase::TurnOpenPrefill
            | RelayPhase::PostModePrefill
            | RelayPhase::PostPlanPrefill
            | RelayPhase::TurnComplete => {
                return Err(CoreProtocolError::SinglePenViolation {
                    step: self.state.spans.len(),
                    detail: format!(
                        "plan_sampled_trunk_token called in phase {:?} owned by {:?}",
                        self.state.phase,
                        self.active_pen()
                    ),
                });
            }
        };
        let producer_bank = span
            .producer_bank
            .expect("trunk token step must always record producer_bank");
        let consume_bank = span.consumer_bank;
        let requested_consume_bank = if self.state.phase == RelayPhase::TurnComplete {
            CartridgeBank::Base
        } else if let (RelayPhase::ModeLabel, Some(mode)) = (span.phase, self.state.selected_mode) {
            self.state.wire_style.mode_label_consumer(mode, &span.text)
        } else {
            requested_producer_bank
        };
        Ok(PlannedTrunkStep {
            requested_producer_bank,
            producer_bank,
            requested_consume_bank,
            consume_bank,
            phase_after: self.state.phase,
            span,
        })
    }

    pub fn step_trunk_token(
        &mut self,
        token_id: u32,
        token_piece: &str,
    ) -> Result<PenSpanRecord, CoreProtocolError> {
        self.plan_sampled_trunk_token(token_id, token_piece)
            .map(|planned| planned.span)
    }
}
