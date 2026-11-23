//! `QwenChatMlProtocol` — Token-stepped `ChatML` + `[MODE:` straddled-BPE `WireProtocol` (`ADR-01`).

use super::{RelayDispatchStyle, WireProtocol};
use crate::machine::TurnCoalgebraStep;
use crate::relay::{
    verify_single_pen_schedule, BankResolutionPolicy, GrammarCartridgeSpec, LegalModeSet,
    PenSpanRecord, RelayPhase, TypedTurnAction, TURN_OPEN_PREFILL,
};
use crate::{CoreProtocolError, Mode, RouteTag};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Per-turn admissible modes and payload grammars for a `QwenChatMlProtocol` turn.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QwenTurnGrammarSpec {
    pub legal_modes: LegalModeSet,
    pub payload_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
}

/// Internal turn state owned by `RelayMachine<QwenChatMlProtocol>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QwenRelayState {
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
    pub fn with_bank_resolution(bank_resolution: BankResolutionPolicy) -> Self {
        Self {
            phase: RelayPhase::TurnOpenPrefill,
            selected_mode: None,
            grammar_mounted_for_phase: None,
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

    const DISPATCH_STYLE: RelayDispatchStyle = RelayDispatchStyle::TokenSteppedRelay;

    fn initial_state(bank_resolution: BankResolutionPolicy) -> Self::State {
        QwenRelayState::with_bank_resolution(bank_resolution)
    }

    fn begin_turn_coalgebra(
        _bank_resolution: BankResolutionPolicy,
        _spec: &Self::TurnSpec,
    ) -> TurnCoalgebraStep<Self> {
        todo!("@scaffold: Station 1")
    }

    fn verify_pen_schedule(spans: &[PenSpanRecord]) -> Result<(), CoreProtocolError> {
        verify_single_pen_schedule(spans)
    }
}
