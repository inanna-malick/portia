//! `RelayMachine` runtime state automaton implementing `HarnessPen -> RouterPen -> PayloadPen`.

use super::{
    BankResolutionPolicy, GrammarCartridgeSpec, NonEmptyLiterals, PayloadGrammarAutomaton,
    PenSpanRecord, PlannedTrunkStep, RelayPhase, SpanCartridge, PLAN_BODY_SINGLE_LINE_LARK,
    TURN_OPEN_PREFILL,
};
use crate::{CartridgeBank, CoreProtocolError, Mode, PenOwner};

/// Deterministic `HarnessPen -> RouterPen -> PayloadPen` state machine.
#[derive(Debug, Clone)]
pub struct RelayMachine {
    pub(super) phase: RelayPhase,
    pub(super) selected_mode: Option<Mode>,
    pub(super) mode_buf: String,
    pub(super) plan_buf: String,
    pub(super) payload_buf: String,
    pub(super) pending_harness_prefill: String,
    pub(super) full_wire_text: String,
    pub(super) spans: Vec<PenSpanRecord>,
    /// Admissible-mode gate for the **current** router decision, bound from the mounted
    /// [`PayloadGrammarAutomaton::legal_modes`] (`None` = unbound, i.e. no gate).
    pub(super) legal_modes: Option<Vec<Mode>>,
    /// Authoritative bank-availability and fallback resolution policy for this turn.
    pub(super) bank_resolution: BankResolutionPolicy,
}

impl Default for RelayMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl RelayMachine {
    pub fn new() -> Self {
        Self::with_bank_resolution(BankResolutionPolicy::default())
    }

    /// Construct a [`RelayMachine`] with an explicit [`BankResolutionPolicy`].
    #[must_use]
    pub fn with_bank_resolution(bank_resolution: BankResolutionPolicy) -> Self {
        Self {
            phase: RelayPhase::TurnOpenPrefill,
            selected_mode: None,
            mode_buf: String::new(),
            plan_buf: String::new(),
            payload_buf: String::new(),
            pending_harness_prefill: TURN_OPEN_PREFILL.to_string(),
            full_wire_text: String::new(),
            spans: Vec::new(),
            legal_modes: None,
            bank_resolution,
        }
    }

    /// Borrow the currently bound [`BankResolutionPolicy`].
    #[must_use]
    pub fn bank_resolution(&self) -> &BankResolutionPolicy {
        &self.bank_resolution
    }

    /// Resolve a `requested` [`CartridgeBank`] through the bound [`BankResolutionPolicy`].
    #[must_use]
    pub fn resolve_bank(&self, requested: CartridgeBank) -> CartridgeBank {
        self.bank_resolution.resolve(requested)
    }

    /// Bind the admissible mode set for the current turn from the mounted
    /// [`PayloadGrammarAutomaton::legal_modes`] (`[MODE:` router decision).
    pub fn bind_legal_modes<G: PayloadGrammarAutomaton + ?Sized>(
        &mut self,
        grammar: &G,
    ) -> &mut Self {
        self.legal_modes = Some(grammar.legal_modes());
        self
    }

    /// The bound admissible mode set (`None` until [`Self::bind_legal_modes`] runs).
    pub fn bound_legal_modes(&self) -> Option<&[Mode]> {
        self.legal_modes.as_deref()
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
        self.phase
    }

    pub fn selected_mode(&self) -> Option<Mode> {
        self.selected_mode
    }

    pub fn plan_buf(&self) -> &str {
        &self.plan_buf
    }

    pub fn payload_buf(&self) -> &str {
        &self.payload_buf
    }

    /// Return the active [`SpanCartridge`] (`(weight_bank, grammar_spec)`) at the current phase.
    pub fn active_span_cartridge<G: PayloadGrammarAutomaton + ?Sized>(
        &self,
        grammar: &G,
    ) -> SpanCartridge {
        let weight_bank = self.active_cartridge_bank();
        let grammar_spec = match self.phase {
            RelayPhase::ModeLabel => {
                let mut literals = grammar
                    .legal_modes()
                    .into_iter()
                    .map(|m| format!(" {}]", m.as_str()));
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
                .selected_mode
                .map(|m| if m == Mode::Result { crate::ResultPayload::span_grammar() } else { grammar.grammar_cartridge_spec(m) })
                .unwrap_or(GrammarCartridgeSpec::Unconstrained),
            RelayPhase::TurnOpenPrefill
            | RelayPhase::PostModePrefill
            | RelayPhase::PostPlanPrefill
            | RelayPhase::TurnComplete => GrammarCartridgeSpec::Unconstrained,
        };
        SpanCartridge::new(weight_bank, grammar_spec)
    }

    /// Which pen exclusively holds the cursor (`|ActivePen(t)| == 1`) right now.
    pub fn active_pen(&self) -> PenOwner {
        match self.phase {
            RelayPhase::TurnOpenPrefill
            | RelayPhase::PostModePrefill
            | RelayPhase::PostPlanPrefill
            | RelayPhase::TurnComplete => PenOwner::HarnessPen,
            RelayPhase::ModeLabel => PenOwner::RouterPen,
            RelayPhase::PlanBody | RelayPhase::PayloadBody => PenOwner::PayloadPen,
        }
    }

    /// Canonical requested [`CartridgeBank`] for the current phase before manifest resolution.
    #[must_use]
    pub fn active_requested_cartridge_bank(&self) -> CartridgeBank {
        match self.phase {
            RelayPhase::TurnOpenPrefill | RelayPhase::ModeLabel => CartridgeBank::OrientTrunk,
            RelayPhase::PostModePrefill | RelayPhase::PlanBody => {
                let mode = self
                    .selected_mode
                    .expect("selected_mode must be locked before PostModePrefill / PlanBody");
                CartridgeBank::ModePlan(mode)
            }
            RelayPhase::PostPlanPrefill | RelayPhase::PayloadBody => {
                let mode = self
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
        if self.active_pen() != PenOwner::HarnessPen || self.pending_harness_prefill.is_empty() {
            return Ok(None);
        }
        let text = std::mem::take(&mut self.pending_harness_prefill);
        let token_ids = encode_fn(&text);
        let consumer_bank = self.active_cartridge_bank();
        let phase_at_record = self.phase;

        let record = PenSpanRecord {
            step_index: self.spans.len(),
            phase: phase_at_record,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank,
            text: text.clone(),
            token_ids,
        };
        self.full_wire_text.push_str(&text);
        self.spans.push(record.clone());

        self.phase = match self.phase {
            RelayPhase::TurnOpenPrefill => RelayPhase::ModeLabel,
            RelayPhase::PostModePrefill => RelayPhase::PlanBody,
            RelayPhase::PostPlanPrefill => RelayPhase::PayloadBody,
            RelayPhase::TurnComplete => RelayPhase::TurnComplete,
            RelayPhase::ModeLabel | RelayPhase::PlanBody | RelayPhase::PayloadBody => self.phase,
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
        let (requested_producer_bank, span) = match self.phase {
            RelayPhase::ModeLabel => (
                CartridgeBank::OrientTrunk,
                self.step_router_mode_token(token_id, token_piece)?,
            ),
            RelayPhase::PlanBody => {
                let mode = self
                    .selected_mode
                    .expect("selected_mode must be set in PlanBody");
                (
                    CartridgeBank::ModePlan(mode),
                    self.step_payload_plan_token(token_id, token_piece)?,
                )
            }
            RelayPhase::PayloadBody => {
                let mode = self
                    .selected_mode
                    .expect("selected_mode must be set in PayloadBody");
                (
                    CartridgeBank::ModePayload(mode),
                    self.step_payload_body_token(token_id, token_piece)?,
                )
            }
            RelayPhase::TurnOpenPrefill
            | RelayPhase::PostModePrefill
            | RelayPhase::PostPlanPrefill
            | RelayPhase::TurnComplete => {
                return Err(CoreProtocolError::SinglePenViolation {
                    step: self.spans.len(),
                    detail: format!(
                        "plan_sampled_trunk_token called in phase {:?} owned by {:?}",
                        self.phase,
                        self.active_pen()
                    ),
                });
            }
        };
        let producer_bank = span
            .producer_bank
            .expect("trunk token step must always record producer_bank");
        let consume_bank = span.consumer_bank;
        let requested_consume_bank = if self.phase == RelayPhase::TurnComplete {
            CartridgeBank::Base
        } else {
            requested_producer_bank
        };
        Ok(PlannedTrunkStep {
            requested_producer_bank,
            producer_bank,
            requested_consume_bank,
            consume_bank,
            phase_after: self.phase,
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
