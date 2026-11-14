//! `RelayMachine` runtime state automaton implementing `HarnessPen -> RouterPen -> PayloadPen`.

use super::scanners::find_any_close_tag_outside_literals;
use super::{
    json_has_unclosed_string, sql_has_unclosed_quote, verify_single_pen_schedule, BankMount,
    BankResolutionPolicy, CompletedRelayTurn, GrammarCartridgeSpec, NonEmptyLiterals,
    PayloadGrammarAutomaton, PenSpanRecord, PlannedTrunkStep, RelayPhase, SpanCartridge,
    TypedTurnAction, PLAN_BODY_SINGLE_LINE_LARK, POST_MODE_FRAMING, TURN_CLOSE_SUFFIX,
    TURN_OPEN_PREFILL,
};
use crate::bpe::{heal_delimiter_crossing, heal_mode_label_buffer, is_valid_mode_label_prefix};
use crate::{CartridgeBank, CoreProtocolError, Mode, PenOwner};

/// Deterministic `HarnessPen -> RouterPen -> PayloadPen` state machine.
#[derive(Debug, Clone)]
pub struct RelayMachine {
    phase: RelayPhase,
    selected_mode: Option<Mode>,
    mode_buf: String,
    plan_buf: String,
    payload_buf: String,
    pending_harness_prefill: String,
    full_wire_text: String,
    spans: Vec<PenSpanRecord>,
    /// Admissible-mode gate for the **current** router decision, bound from the mounted
    /// [`PayloadGrammarAutomaton::legal_modes`] (`None` = unbound, i.e. no gate).
    ///
    /// Mode legality is a `RelayMachine` concern: without this gate the router accepts any of the
    /// seven lexically valid labels ([`is_valid_mode_label_prefix`]) and a sealed mode would reach
    /// [`PayloadGrammarAutomaton::grammar_cartridge_spec`], whose infallible signature cannot
    /// report the refusal. With it, a sealed mode fails closed at the mode boundary as
    /// [`CoreProtocolError::IllegalModeForState`].
    ///
    /// Binding is **opt-in** ([`Self::bind_legal_modes`] /
    /// [`Self::step_trunk_token_under_grammar`]): a caller that leaves it unbound keeps the legacy
    /// lexical-only acceptance, in which case mode legality still relies on the sampler's
    /// `LiteralSet` and on `grammar_cartridge_spec` being fail-closed for sealed modes.
    legal_modes: Option<Vec<Mode>>,
    /// Authoritative bank-availability and fallback resolution policy for this turn.
    bank_resolution: BankResolutionPolicy,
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

    /// Bind the authoritative [`BankResolutionPolicy`] for this turn so [`Self::active_cartridge_bank`],
    /// [`Self::active_span_cartridge`], [`Self::flush_harness_prefill`], and
    /// [`Self::plan_sampled_trunk_token`] resolve banks from a single source of truth.
    pub fn bind_bank_resolution(&mut self, policy: BankResolutionPolicy) -> &mut Self {
        self.bank_resolution = policy;
        self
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
    ///
    /// Once bound, [`Self::step_trunk_token`] rejects any router-emitted mode outside this set with
    /// [`CoreProtocolError::IllegalModeForState`] **before** `selected_mode` is locked, so neither
    /// the payload grammar trait method (infallible) nor the payload span is ever reached.
    pub fn bind_legal_modes<G: PayloadGrammarAutomaton + ?Sized>(&mut self, grammar: &G) -> &mut Self {
        self.legal_modes = Some(grammar.legal_modes());
        self
    }

    /// The bound admissible mode set (`None` until [`Self::bind_legal_modes`] runs).
    pub fn bound_legal_modes(&self) -> Option<&[Mode]> {
        self.legal_modes.as_deref()
    }

    /// [`Self::step_trunk_token`] under `grammar`'s admissible-mode set: identical except that a
    /// router decision outside `grammar.legal_modes()` fails closed with a typed error.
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

    /// Return the active [`SpanCartridge`] (`(weight_bank, grammar_spec)`) at the current phase across
    /// **all three** trunk-generated phases (`ModeLabel`, `PlanBody`, and `PayloadBody`), and
    /// `Unconstrained` on deterministic `HarnessPen` prefill phases.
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
                    Some(first) => {
                        GrammarCartridgeSpec::LiteralSet(NonEmptyLiterals::from_nonempty(first, literals))
                    }
                }
            }
            RelayPhase::PlanBody => {
                GrammarCartridgeSpec::LarkGrammar(PLAN_BODY_SINGLE_LINE_LARK.to_string())
            }
            RelayPhase::PayloadBody => self
                .selected_mode
                .map(|m| grammar.grammar_cartridge_spec(m))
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
    ///
    /// `PostModePrefill` (`\nPlan:`) and `PlanBody` request [`CartridgeBank::ModePlan`], which
    /// [`Self::active_cartridge_bank`] resolves to `ModePlan(mode)` when mounted in the manifest
    /// and falls back to [`CartridgeBank::Base`] when absent.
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

    /// `(requested, resolved)` [`BankMount`] at the current phase.
    #[must_use]
    pub fn active_bank_mount(&self) -> BankMount {
        self.bank_resolution
            .resolve_mount(self.active_requested_cartridge_bank())
    }

    /// True if `PayloadPen` is currently inside an unclosed single-quoted SQL literal or
    /// double-quoted JSON string inside `<sql>` / `<to_user>`, so control tags like `</sql>` or
    /// `<|im_end|>` appearing inside literals must be treated as source data, not stop tags.
    pub fn control_tokens_are_source(&self) -> bool {
        if self.phase != RelayPhase::PayloadBody {
            return false;
        }
        let Some(mode) = self.selected_mode else {
            return false;
        };
        match mode {
            Mode::Probe | Mode::Read | Mode::Write => sql_has_unclosed_quote(&self.payload_buf),
            Mode::Result | Mode::Abstain => json_has_unclosed_string(&self.payload_buf),
            Mode::Ask => false,
        }
    }

    /// Consume the pending `H = 0` `HarnessPen` prefill chunk (updating KV/DeltaNet state under
    /// `self.active_cartridge_bank()`) and advance to the next `RouterPen` or `PayloadPen` phase.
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
            other => other,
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
            other => {
                return Err(CoreProtocolError::SinglePenViolation {
                    step: self.spans.len(),
                    detail: format!(
                        "plan_sampled_trunk_token called in phase {:?} owned by {:?}",
                        other,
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

    fn step_router_mode_token(
        &mut self,
        token_id: u32,
        token_piece: &str,
    ) -> Result<PenSpanRecord, CoreProtocolError> {
        let mut candidate = self.mode_buf.clone();
        candidate.push_str(token_piece);
        let orient_bank = self.resolve_bank(CartridgeBank::OrientTrunk);

        if let Some(split) = heal_delimiter_crossing(&candidate, "]", POST_MODE_FRAMING)? {
            let mode = heal_mode_label_buffer(&split.head_before_delimiter)?;
            // Legal-model gate: a mode sealed for the current epistemic state must fail **here**, at
            // the mode boundary, before `selected_mode` is locked and before any payload grammar is
            // queried. Everything below (`PostPlanPrefill`, `PayloadBody`) assumes legality.
            if let Some(legal) = self.legal_modes.as_ref() {
                if !legal.contains(&mode) {
                    return Err(CoreProtocolError::IllegalModeForState {
                        mode,
                        legal: legal.clone(),
                    });
                }
            }
            self.selected_mode = Some(mode);
            self.mode_buf = split.head_before_delimiter;

            let record = PenSpanRecord {
                step_index: self.spans.len(),
                phase: RelayPhase::ModeLabel,
                pen: PenOwner::RouterPen,
                producer_bank: Some(orient_bank),
                // `]` (`tid = 60`) is consumed under resolved `OrientTrunk`, switching banks on `\n` (`tid = 198`).
                consumer_bank: orient_bank,
                text: token_piece.to_string(),
                token_ids: vec![token_id],
            };
            self.full_wire_text.push_str(token_piece);
            self.spans.push(record.clone());

            self.pending_harness_prefill = split.remaining_framing_to_prefill;
            self.phase = if self.pending_harness_prefill.is_empty() {
                RelayPhase::PlanBody
            } else {
                RelayPhase::PostModePrefill
            };
            return Ok(record);
        }

        if !is_valid_mode_label_prefix(&candidate) {
            return Err(CoreProtocolError::InvalidModeLabel(candidate));
        }

        self.mode_buf = candidate;
        let record = PenSpanRecord {
            step_index: self.spans.len(),
            phase: RelayPhase::ModeLabel,
            pen: PenOwner::RouterPen,
            producer_bank: Some(orient_bank),
            consumer_bank: orient_bank,
            text: token_piece.to_string(),
            token_ids: vec![token_id],
        };
        self.full_wire_text.push_str(token_piece);
        self.spans.push(record.clone());
        Ok(record)
    }

    fn step_payload_plan_token(
        &mut self,
        token_id: u32,
        token_piece: &str,
    ) -> Result<PenSpanRecord, CoreProtocolError> {
        let mode = self
            .selected_mode
            .expect("selected_mode must be set in PlanBody");
        let bank = self.resolve_bank(CartridgeBank::ModePlan(mode));
        let upcoming_framing = format!("</think>\n{}\n", mode.route_tag().open_tag());

        let mut candidate = self.plan_buf.clone();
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
            self.plan_buf = clean_plan;
            let wire_piece = if split.healed_double_newline {
                let first_nl = token_piece.find('\n').unwrap_or(token_piece.len() - 1);
                &token_piece[..=first_nl]
            } else {
                token_piece
            };

            let record = PenSpanRecord {
                step_index: self.spans.len(),
                phase: RelayPhase::PlanBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(bank),
                consumer_bank: bank,
                text: wire_piece.to_string(),
                token_ids: vec![token_id],
            };
            self.full_wire_text.push_str(wire_piece);
            self.spans.push(record.clone());

            self.pending_harness_prefill = split.remaining_framing_to_prefill;
            self.phase = if self.pending_harness_prefill.is_empty() {
                RelayPhase::PayloadBody
            } else {
                RelayPhase::PostPlanPrefill
            };
            return Ok(record);
        }

        self.plan_buf = candidate;
        let record = PenSpanRecord {
            step_index: self.spans.len(),
            phase: RelayPhase::PlanBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(bank),
            consumer_bank: bank,
            text: token_piece.to_string(),
            token_ids: vec![token_id],
        };
        self.full_wire_text.push_str(token_piece);
        self.spans.push(record.clone());
        Ok(record)
    }

    fn step_payload_body_token(
        &mut self,
        token_id: u32,
        token_piece: &str,
    ) -> Result<PenSpanRecord, CoreProtocolError> {
        let mode = self
            .selected_mode
            .expect("selected_mode must be set in PayloadBody");
        let bank = self.resolve_bank(CartridgeBank::ModePayload(mode));

        let mut candidate = self.payload_buf.clone();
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
            self.payload_buf = body_only;
            completed = true;
        } else {
            self.payload_buf = candidate;
        }

        self.full_wire_text.push_str(wire_piece);
        let consumer_bank = if completed { CartridgeBank::Base } else { bank };

        let record = PenSpanRecord {
            step_index: self.spans.len(),
            phase: RelayPhase::PayloadBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(bank),
            consumer_bank,
            text: wire_piece.to_string(),
            token_ids: vec![token_id],
        };
        self.spans.push(record.clone());

        if completed {
            self.pending_harness_prefill = TURN_CLOSE_SUFFIX.to_string();
            self.phase = RelayPhase::TurnComplete;
        }

        Ok(record)
    }

    /// Finalize the turn once `RelayPhase::TurnComplete` is reached (flushing `<|im_end|>\n` if still pending).
    pub fn into_completed_turn(
        mut self,
        encode_fn: impl FnOnce(&str) -> Vec<u32>,
    ) -> Result<CompletedRelayTurn, CoreProtocolError> {
        if self.phase != RelayPhase::TurnComplete {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "cannot finalize turn in incomplete phase {:?}",
                self.phase
            )));
        }
        let _ = self.flush_harness_prefill(encode_fn)?;
        verify_single_pen_schedule(&self.spans)?;
        let mode = self.selected_mode.expect("completed turn must have mode");
        let action = TypedTurnAction::parse_for_mode(mode, &self.payload_buf)?;
        Ok(CompletedRelayTurn {
            mode,
            route: mode.route_tag(),
            plan: self.plan_buf,
            payload: self.payload_buf,
            action,
            full_wire_text: self.full_wire_text,
            spans: self.spans,
        })
    }
}
