//! `QwenChatMlProtocol` — Token-stepped `ChatML` + `[MODE:` straddled-BPE `WireProtocol` (`ADR-01`).

use super::{RelayDispatchStyle, WireProtocol};
use crate::machine::{
    ConsumeTokenDemand, ConsumeTokenReply, PrefillDemand, PrefillReply, SampleTokenDemand,
    SampleTokenReply, TurnCoalgebraStep, TurnConsumeCont, TurnPrefillCont, TurnSampleCont,
};
use crate::relay::{
    verify_single_pen_schedule, BankResolutionPolicy, GrammarCartridgeSpec, LegalModeSet,
    NonEmptyLiterals, PayloadGrammarAutomaton, PenSpanRecord, QwenTurnWireStyle, RelayMachine,
    RelayPhase, TypedTurnAction,
};
use crate::{
    CartridgeBank, CoreProtocolError, KvPrefillDisposition, NormalizedWireChunk, Mode,
    PenOwner, RouteTag,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Per-turn admissible modes and payload grammars for a `QwenChatMlProtocol` turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "QwenTurnGrammarWire")]
pub struct QwenTurnGrammarSpec {
    legal_modes: LegalModeSet,
    payload_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wire_style: Option<QwenTurnWireStyle>,
}

#[derive(Deserialize)]
struct QwenTurnGrammarWire {
    legal_modes: LegalModeSet,
    #[serde(deserialize_with = "read_payload_grammars")]
    payload_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    #[serde(default)]
    wire_style: Option<QwenTurnWireStyle>,
}

fn read_payload_grammars<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<Mode, GrammarCartridgeSpec>, D::Error> {
    struct PayloadGrammars;

    impl<'de> serde::de::Visitor<'de> for PayloadGrammars {
        type Value = BTreeMap<Mode, GrammarCartridgeSpec>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a single payload grammar per mode")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut grammars = BTreeMap::new();
            while let Some(mode) = map.next_key::<Mode>()? {
                let std::collections::btree_map::Entry::Vacant(entry) = grammars.entry(mode) else {
                    return Err(serde::de::Error::custom(format!("duplicate payload grammar for {mode:?}")));
                };
                entry.insert(map.next_value()?);
            }
            Ok(grammars)
        }
    }

    deserializer.deserialize_map(PayloadGrammars)
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum TurnGrammarError {
    #[error("turn preparation requires at least one legal mode")]
    NoLegalModes,
    #[error("turn preparation repeated legal mode {0:?}")]
    DuplicateMode(Mode),
    #[error("turn preparation omitted the payload grammar for legal mode {0:?}")]
    MissingPayloadGrammar(Mode),
    #[error("turn preparation supplied an empty literal alternative for {0:?}")]
    EmptyLiteralAlternative(Mode),
    #[error("turn preparation supplied a payload grammar for sealed mode {0:?}")]
    SealedModeGrammar(Mode),
}

impl QwenTurnGrammarSpec {
    pub fn try_new(
        legal_modes: LegalModeSet,
        payload_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    ) -> Result<Self, TurnGrammarError> {
        let modes = legal_modes.as_slice();
        if modes.is_empty() {
            return Err(TurnGrammarError::NoLegalModes);
        }
        for (index, &mode) in modes.iter().enumerate() {
            if modes[..index].contains(&mode) {
                return Err(TurnGrammarError::DuplicateMode(mode));
            }
            let grammar = payload_grammars.get(&mode).ok_or(TurnGrammarError::MissingPayloadGrammar(mode))?;
            let sealed_close = format!("\n{}", mode.route_tag().close_tag());
            if matches!(grammar, GrammarCartridgeSpec::LiteralSet(items) if items.as_slice().iter().any(|s| s.is_empty() || s == &sealed_close)) {
                return Err(TurnGrammarError::EmptyLiteralAlternative(mode));
            }
        }
        if let Some(&sealed) = payload_grammars.keys().find(|mode| !modes.contains(mode)) {
            return Err(TurnGrammarError::SealedModeGrammar(sealed));
        }
        Ok(Self {
            legal_modes,
            payload_grammars,
            wire_style: None,
        })
    }

    #[must_use]
    pub const fn with_wire_style(mut self, wire_style: QwenTurnWireStyle) -> Self {
        self.wire_style = Some(wire_style);
        self
    }

    #[must_use]
    pub fn wire_style(&self, family: Option<&crate::ModelFamily>) -> QwenTurnWireStyle {
        self.wire_style.unwrap_or_else(|| {
            family.map_or_else(QwenTurnWireStyle::default, crate::ModelFamily::default_qwen_wire_style)
        })
    }

    pub fn legal_mode_set(&self) -> &LegalModeSet {
        &self.legal_modes
    }

    pub fn specs_by_mode(&self) -> &BTreeMap<Mode, GrammarCartridgeSpec> {
        &self.payload_grammars
    }
}

impl TryFrom<QwenTurnGrammarWire> for QwenTurnGrammarSpec {
    type Error = TurnGrammarError;

    fn try_from(wire: QwenTurnGrammarWire) -> Result<Self, Self::Error> {
        let mut spec = Self::try_new(wire.legal_modes, wire.payload_grammars)?;
        spec.wire_style = wire.wire_style;
        Ok(spec)
    }
}

#[must_use]
pub fn sealed_mode_empty_payload_spec(mode: Mode) -> GrammarCartridgeSpec {
    GrammarCartridgeSpec::LiteralSet(NonEmptyLiterals::from_nonempty(
        format!("\n{}", mode.route_tag().close_tag()),
        std::iter::empty(),
    ))
}

impl PayloadGrammarAutomaton for QwenTurnGrammarSpec {
    fn legal_modes(&self) -> Vec<Mode> {
        self.legal_modes.as_slice().to_vec()
    }

    fn grammar_cartridge_spec(&self, mode: Mode) -> GrammarCartridgeSpec {
        self.payload_grammars
            .get(&mode)
            .cloned()
            .unwrap_or_else(|| sealed_mode_empty_payload_spec(mode))
    }
}

/// A data grammar's recognizer for incomplete literals and comments. The provider is bound
/// when the turn starts, so live stepping and verification use the same lexical convention.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DataLiteralCheck(pub(crate) fn(&str) -> bool);

impl PartialEq for DataLiteralCheck {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::fn_addr_eq(self.0, other.0)
    }
}
impl Eq for DataLiteralCheck {}

/// Internal turn state owned by `RelayMachine<QwenChatMlProtocol>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QwenRelayState {
    pub(crate) inside_data_literal: DataLiteralCheck,
    pub(crate) thinking_tokens: crate::bpe::QwenThinkingTokens,
    pub(crate) wire_style: QwenTurnWireStyle,
    pub(crate) phase: RelayPhase,
    pub(crate) selected_mode: Option<Mode>,
    pub(crate) grammar_mounted_for_phase: Option<RelayPhase>,
    pub(crate) mode_buf: String,
    pub(crate) plan_buf: String,
    pub(crate) payload_buf: String,
    pub(crate) pending_harness_prefill: String,
    pub(crate) full_wire_text: String,
    pub(crate) spans: Vec<PenSpanRecord>,
    pub(crate) legal_modes: Option<Vec<Mode>>,
    pub(crate) bank_resolution: BankResolutionPolicy,
}

impl QwenRelayState {
    #[must_use]
    pub fn with_bank_resolution(bank_resolution: BankResolutionPolicy, inside_data_literal: fn(&str) -> bool) -> Self {
        Self::with_wire_style(bank_resolution, QwenTurnWireStyle::PreThinkWithPlan, crate::bpe::QwenThinkingTokens::QWEN35, inside_data_literal)
    }

    #[must_use]
    pub fn with_wire_style(
        bank_resolution: BankResolutionPolicy,
        wire_style: QwenTurnWireStyle,
        thinking_tokens: crate::bpe::QwenThinkingTokens,
        inside_data_literal: fn(&str) -> bool,
    ) -> Self {
        Self {
            inside_data_literal: DataLiteralCheck(inside_data_literal),
            wire_style,
            phase: RelayPhase::TurnOpenPrefill,
            thinking_tokens,
            selected_mode: None,
            grammar_mounted_for_phase: None,
            mode_buf: String::new(),
            plan_buf: String::new(),
            payload_buf: String::new(),
            pending_harness_prefill: wire_style.turn_open_prefill().to_string(),
            full_wire_text: String::new(),
            spans: Vec::new(),
            legal_modes: None,
            bank_resolution,
        }
    }
}

fn build_harness_prefill_step(
    mut relay: RelayMachine<QwenChatMlProtocol>,
    spec: QwenTurnGrammarSpec,
) -> TurnCoalgebraStep<QwenChatMlProtocol> {
    relay.state.grammar_mounted_for_phase = None;
    let requested_bank = relay.active_requested_cartridge_bank();
    let resolved_bank = relay.active_cartridge_bank();
    let chunk = NormalizedWireChunk::normalize(
        &relay.state.pending_harness_prefill,
        relay.selected_mode(),
    );
    TurnCoalgebraStep::Prefill {
        req: PrefillDemand {
            requested_bank,
            resolved_bank,
            pen: PenOwner::HarnessPen,
            chunk,
            token_batches: Vec::new(),
            kv_disposition: KvPrefillDisposition::AppendIntraTurnKv,
        },
        cont: TurnPrefillCont {
            state: relay.state,
            spec,
        },
    }
}

fn advance_qwen_coalgebra(
    state: QwenRelayState,
    spec: QwenTurnGrammarSpec,
) -> Result<TurnCoalgebraStep<QwenChatMlProtocol>, CoreProtocolError> {
    let mut relay = RelayMachine { state };
    loop {
        if relay.active_pen() == PenOwner::HarnessPen {
            if !relay.state.pending_harness_prefill.is_empty() {
                return Ok(build_harness_prefill_step(relay, spec));
            }
            if relay.phase() == RelayPhase::TurnComplete {
                let completed = relay.into_completed_turn(|_| Vec::new())?;
                return Ok(TurnCoalgebraStep::Complete(completed));
            }
            relay.state.phase = match relay.state.phase {
                RelayPhase::TurnOpenPrefill => {
                    if relay.state.wire_style.is_post_think() {
                        RelayPhase::ThinkingBody
                    } else {
                        RelayPhase::ModeLabel
                    }
                }
                RelayPhase::PostThinkingPrefill => RelayPhase::ModeLabel,
                RelayPhase::PostModePrefill => RelayPhase::PlanBody,
                RelayPhase::PostPlanPrefill => RelayPhase::PayloadBody,
                RelayPhase::ThinkingBody
                | RelayPhase::ModeLabel
                | RelayPhase::PlanBody
                | RelayPhase::PayloadBody
                | RelayPhase::TurnComplete => relay.state.phase,
            };
        } else {
            let phase = relay.phase();
            let pen = relay.active_pen();
            let requested_bank = relay.active_requested_cartridge_bank();
            let span_cart = relay.active_span_cartridge(&spec);
            let resolved_bank = span_cart.weight_bank;
            let grammar_spec = if relay.state.grammar_mounted_for_phase != Some(phase) {
                relay.state.grammar_mounted_for_phase = Some(phase);
                Some(span_cart.grammar)
            } else {
                None
            };
            return Ok(TurnCoalgebraStep::SampleToken {
                req: SampleTokenDemand {
                    requested_bank,
                    resolved_bank,
                    pen,
                    phase,
                    allowed_token_ids: None,
                    grammar_spec,
                },
                cont: TurnSampleCont {
                    state: relay.state,
                    spec,
                },
            });
        }
    }
}

/// Default `Qwen3.5` ChatML `[MODE: <M>]\nPlan: ...\n</think>\n<{sql|to_user|result}>` protocol.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct QwenChatMlProtocol;

impl WireProtocol for QwenChatMlProtocol {
    type ModeId = Mode;
    type Route = RouteTag;
    type Action = TypedTurnAction;
    type TurnSpec = QwenTurnGrammarSpec;
    type State = QwenRelayState;
    type PayloadSyntax = fn(&str) -> bool;
    fn bind_data_syntax(inside_data_literal: Self::PayloadSyntax) -> Self::PayloadSyntax {
        inside_data_literal
    }

    const DISPATCH_STYLE: RelayDispatchStyle = RelayDispatchStyle::TokenSteppedRelay;

    fn begin_turn_coalgebra(
        bank_resolution: BankResolutionPolicy,
        spec: &Self::TurnSpec,
        family: Option<&crate::ModelFamily>,
        inside_data_literal: fn(&str) -> bool,
    ) -> TurnCoalgebraStep<Self> {
        let mut relay = RelayMachine::for_qwen_turn(
            bank_resolution,
            spec.wire_style(family),
            crate::bpe::QwenThinkingTokens::for_family(family), inside_data_literal,
        );
        relay.state.legal_modes = Some(spec.legal_modes.as_slice().to_vec());
        build_harness_prefill_step(relay, spec.clone())
    }

    fn verify_pen_schedule(spans: &[PenSpanRecord], inside_data_literal: fn(&str) -> bool) -> Result<(), CoreProtocolError> {
        verify_single_pen_schedule(spans, inside_data_literal)
    }

    fn resume_prefill_coalgebra(
        state: Self::State,
        spec: Self::TurnSpec,
        reply: PrefillReply,
    ) -> Result<TurnCoalgebraStep<Self>, CoreProtocolError> {
        let mut relay = RelayMachine { state };
        let token_ids = reply.token_ids;
        let flushed = relay.flush_harness_prefill(|_| token_ids)?;
        if flushed.is_none() {
            return Err(CoreProtocolError::SinglePenViolation {
                step: relay.state.spans.len(),
                detail: format!(
                    "TurnPrefillCont::resume called without pending HarnessPen prefill in {:?}",
                    relay.phase()
                ),
            });
        }
        advance_qwen_coalgebra(relay.state, spec)
    }

    fn resume_sample_coalgebra(
        state: Self::State,
        spec: Self::TurnSpec,
        reply: SampleTokenReply,
    ) -> Result<TurnCoalgebraStep<Self>, CoreProtocolError> {
        let mut relay = RelayMachine { state };
        let planned = relay.plan_sampled_trunk_token_under_grammar(
            reply.token_id,
            &reply.token_piece,
            &spec,
        )?;
        let token_id = planned
            .span
            .token_ids
            .first()
            .copied()
            .unwrap_or(reply.token_id);
        Ok(TurnCoalgebraStep::ConsumeToken {
            req: ConsumeTokenDemand {
                requested_bank: planned.requested_consume_bank,
                resolved_bank: planned.consume_bank,
                pen: planned.span.pen,
                token_id,
            },
            cont: TurnConsumeCont {
                state: relay.state,
                spec,
            },
        })
    }

    fn replay_thinking_span(
        state: Self::State,
        mut token_ids: Vec<u32>,
        text: &str,
    ) -> Result<Self::State, CoreProtocolError> {
        let mut relay = RelayMachine::<Self> { state };
        let close_id = relay.state.thinking_tokens.think_close;
        if token_ids.last() == Some(&close_id) {
            let body = text.strip_suffix("</think>").ok_or_else(|| {
                CoreProtocolError::BoundaryViolation(
                    "recorded atomic thinking close is missing its </think> text".into(),
                )
            })?;
            token_ids.pop();
            relay.step_thinking_body_span(token_ids, body, Some(close_id), "</think>")?;
        } else if text.ends_with("</think>") {
            relay.step_thinking_body_span(token_ids, text, None, "")?;
        } else {
            relay.step_open_thinking_span(token_ids, text.to_owned())?;
        }
        Ok(relay.state)
    }

    fn force_thinking_close(state: Self::State, spec: Self::TurnSpec)
        -> Result<TurnCoalgebraStep<Self>, CoreProtocolError> {
        let mut relay = RelayMachine::<Self> { state };
        let span = relay.force_thinking_close()?;
        Ok(TurnCoalgebraStep::ConsumeToken {
            req: ConsumeTokenDemand {
                requested_bank: CartridgeBank::ThinkingStance,
                resolved_bank: span.consumer_bank,
                pen: span.pen,
                token_id: span.token_ids[0],
            },
            cont: TurnConsumeCont { state: relay.state, spec },
        })
    }

    fn resume_consume_coalgebra(
        state: Self::State,
        spec: Self::TurnSpec,
        _reply: ConsumeTokenReply,
    ) -> Result<TurnCoalgebraStep<Self>, CoreProtocolError> {
        advance_qwen_coalgebra(state, spec)
    }

    fn current_phase(state: &Self::State) -> RelayPhase {
        state.phase
    }

    fn current_span_count(state: &Self::State) -> usize {
        state.spans.len()
    }

    fn partial_wire_text(state: &Self::State) -> String {
        state.full_wire_text.clone()
    }

    fn last_recorded_span(state: &Self::State) -> Option<&PenSpanRecord> {
        state.spans.last()
    }

    fn last_requested_consume_bank(state: &Self::State) -> Option<CartridgeBank> {
        let last = state.spans.last()?;
        if state.phase == RelayPhase::TurnComplete {
            return Some(CartridgeBank::Base);
        }
        match last.phase {
            RelayPhase::ThinkingBody => Some(CartridgeBank::ThinkingStance),
            RelayPhase::ModeLabel => Some(state.selected_mode.map_or(CartridgeBank::OrientTrunk, |mode| {
                state.wire_style.mode_label_consumer(mode, &last.text)
            })),
            RelayPhase::PlanBody => state.selected_mode.map(CartridgeBank::ModePlan),
            RelayPhase::PayloadBody => state.selected_mode.map(CartridgeBank::ModePayload),
            RelayPhase::TurnOpenPrefill
            | RelayPhase::PostThinkingPrefill
            | RelayPhase::PostModePrefill
            | RelayPhase::PostPlanPrefill
            | RelayPhase::TurnComplete => None,
        }
    }

    fn current_qwen_inferred_mode(state: &Self::State, phase: RelayPhase) -> Option<Mode> {
        match phase {
            RelayPhase::TurnOpenPrefill
            | RelayPhase::ThinkingBody
            | RelayPhase::PostThinkingPrefill
            | RelayPhase::ModeLabel => None,
            RelayPhase::PostModePrefill
            | RelayPhase::PlanBody
            | RelayPhase::PostPlanPrefill
            | RelayPhase::PayloadBody
            | RelayPhase::TurnComplete => state.selected_mode,
        }
    }

    fn mode_as_qwen_mode(mode: Self::ModeId) -> Option<Mode> {
        Some(mode)
    }

    fn route_as_span_route(route: Self::Route) -> RouteTag {
        route
    }
}
