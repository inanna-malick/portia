//! Indexed per-effect episode coalgebra (`EpisodeStep<P, Obs, EnvState>`, `ADR-05`: `Logic ⊥ Driver`).
//!
//! Each `EpisodeStep` arm owns a zero-box continuation token implementing
//! [`portia_core::machine::IndexedContinuation`]. `SuspendedAsk` linearly owns
//! `(EnvState, EpisodeLedger<P, Obs>, CompletedRelayTurn<P>)` so polling a suspended episode
//! without supplying [`SessionInterruptReply`] is a compile-time move error.

use crate::env::{AskChitchatPolicy, AskWidgetKind, EpisodeObservation, TurnStepDisposition};
use crate::episode::cycle::{
    summarize_protocol_session_outcome, RunCompletionState, SessionRunError,
};
use crate::episode::{EpisodeConfig, SessionEvent, SessionSummaryReceipt, TurnCycleDetector};
use crate::error::RuntimeError;
use crate::wire::{EpisodeSpanKind, EpisodeWireSpan};
use portia_compiler::wire_layer::{LayerMap, SiteMap};
pub use portia_core::machine::{
    ReplayFromSnapshotDemand, ReplayFromSnapshotReply, SpliceKvSlotDemand, SpliceKvSlotReply,
};
use portia_core::machine::{
    CoalgebraDomainEnv, ConsumeTokenDemand, ConsumeTokenReply, GenerateSpanDemand,
    GenerateSpanReply, IndexedContinuation, PrefillDemand, PrefillReply, SampleTokenDemand,
    SampleTokenReply, TurnCoalgebraStep, TurnConsumeCont, TurnPrefillCont, TurnSampleCont,
    TurnSpanCont,
};
use portia_core::relay::protocol::{
    ExoIsaTurnRequestSpec, QwenChatMlProtocol, RelayDispatchStyle, WireProtocol,
};
use portia_core::relay::{BankResolutionPolicy, CompletedRelayTurn, RelayPhase};
use portia_core::{
    CartridgeBank, ExoChannel, KvPrefillDisposition, Mode, PenOwner, PostExecYieldPolicy,
    PrefillSegmentKind, SessionInterruptReply, WriteConfirmState, TOK_END_MESSAGE,
};
use serde::{Deserialize, Serialize};
use std::any::Any;

/// Pure environment-state coalgebra queried at turn boundaries by [`EpisodeStep`] (`ADR-05`).
///
/// Contains zero I/O: side-effecting tool or database execution occurs strictly outside the
/// coalgebra when a driver handles [`EpisodeStep::ExecAction`] and supplies [`ExecActionReply`].
/// Any type implementing [`portia_core::CoalgebraDomainEnv<P>`] (including `ExoEpisodeState` in
/// `portia-exo`) automatically implements `EpisodeEnvCoalgebra<P>`.
pub trait EpisodeEnvCoalgebra<P: WireProtocol>: Sized {
    type Observation: EpisodeObservation<P>;

    fn state_version(&self) -> u64;

    fn write_confirm_state(&self) -> WriteConfirmState {
        WriteConfirmState::Ready
    }

    fn next_turn_spec(
        &self,
        ledger: &EpisodeLedger<P, Self::Observation>,
    ) -> Result<P::TurnSpec, RuntimeError>;

    fn classify_completed_turn(
        &self,
        completed: &CompletedRelayTurn<P>,
        ledger: &EpisodeLedger<P, Self::Observation>,
    ) -> TurnStepDisposition;

    /// Optional `ADR-08` `4`-token `ShortConv`-collared KV splice demand emitted after `Fold` before opening the next turn.
    fn pending_kv_splice(
        &mut self,
        _observation: &Self::Observation,
    ) -> Option<SpliceKvSlotDemand> {
        None
    }

    /// Optional `ADR-08` snapshot-replay demand emitted after `Fold` / `Rewind` before opening the next turn.
    fn pending_snapshot_replay(
        &mut self,
        _observation: &Self::Observation,
    ) -> Option<ReplayFromSnapshotDemand> {
        None
    }

    /// Optional terminal observation when a conversational `Ask` turn yields directly back to a prompt.
    fn chitchat_observation(&self, _ui_turn_index: usize) -> Option<Self::Observation> {
        None
    }
}

impl<P: WireProtocol, T: CoalgebraDomainEnv<P>> EpisodeEnvCoalgebra<P> for T {
    type Observation = T::Observation;

    fn state_version(&self) -> u64 {
        CoalgebraDomainEnv::state_version(self)
    }

    fn write_confirm_state(&self) -> WriteConfirmState {
        CoalgebraDomainEnv::write_confirm_state(self)
    }

    fn next_turn_spec(
        &self,
        ledger: &EpisodeLedger<P, Self::Observation>,
    ) -> Result<P::TurnSpec, RuntimeError> {
        CoalgebraDomainEnv::open_turn_spec(self, ledger.turn_index).map_err(RuntimeError::DomainEnv)
    }

    fn classify_completed_turn(
        &self,
        completed: &CompletedRelayTurn<P>,
        ledger: &EpisodeLedger<P, Self::Observation>,
    ) -> TurnStepDisposition {
        CoalgebraDomainEnv::classify_turn(self, completed, ledger.turn_index)
    }

    fn pending_kv_splice(
        &mut self,
        observation: &Self::Observation,
    ) -> Option<SpliceKvSlotDemand> {
        CoalgebraDomainEnv::take_pending_kv_splice(self, observation)
    }

    fn pending_snapshot_replay(
        &mut self,
        observation: &Self::Observation,
    ) -> Option<ReplayFromSnapshotDemand> {
        CoalgebraDomainEnv::take_pending_snapshot_replay(self, observation)
    }

    fn chitchat_observation(&self, ui_turn_index: usize) -> Option<Self::Observation> {
        CoalgebraDomainEnv::chitchat_turn_observation(self, ui_turn_index)
    }
}

/// Pure episode state ledger threaded linearly across [`EpisodeStep`] continuations (`ADR-05`).
#[derive(Debug, Clone)]
pub struct EpisodeLedger<P: WireProtocol = QwenChatMlProtocol, Obs = ()> {
    pub config: EpisodeConfig,
    pub bank_resolution: BankResolutionPolicy,
    pub turn_index: usize,
    pub turn_tokens_generated: usize,
    pub state_version_before: Option<u64>,
    pub events: Vec<SessionEvent<Obs, P>>,
    pub spans: Vec<EpisodeWireSpan>,
    pub cycles: TurnCycleDetector<P::ModeId>,
}

impl<P: WireProtocol, Obs> EpisodeLedger<P, Obs> {
    #[must_use]
    pub fn new(config: EpisodeConfig) -> Self {
        Self::with_bank_resolution(config, BankResolutionPolicy::UnpatchedBaseTrunk)
    }

    #[must_use]
    pub fn with_bank_resolution(
        config: EpisodeConfig,
        bank_resolution: BankResolutionPolicy,
    ) -> Self {
        Self {
            config,
            bank_resolution,
            turn_index: 0,
            turn_tokens_generated: 0,
            state_version_before: None,
            events: Vec::new(),
            spans: Vec::new(),
            cycles: TurnCycleDetector::default(),
        }
    }
}

impl<P: WireProtocol, Obs: PartialEq> PartialEq for EpisodeLedger<P, Obs> {
    fn eq(&self, other: &Self) -> bool {
        self.bank_resolution == other.bank_resolution
            && self.turn_index == other.turn_index
            && self.turn_tokens_generated == other.turn_tokens_generated
            && self.state_version_before == other.state_version_before
            && self.events == other.events
            && self.spans == other.spans
            && self.cycles == other.cycles
    }
}

impl<P: WireProtocol, Obs: Eq> Eq for EpisodeLedger<P, Obs> {}

/// Pure domain-action execution demand emitted by [`EpisodeStep::ExecAction`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecActionDemand<P: WireProtocol> {
    pub turn_index: usize,
    pub ui_turn_index: usize,
    pub completed_turn: CompletedRelayTurn<P>,
    pub interrupt_reply: Option<SessionInterruptReply>,
}

/// Reply carrying updated environment state and observation for [`ExecActionDemand`] (`ADR-05`, `ADR-11`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecActionReply<Obs, EnvState> {
    pub env_state: EnvState,
    pub observation: Obs,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodePrefillCont<P: WireProtocol, Obs, EnvState> {
    pub env_state: EnvState,
    pub ledger: EpisodeLedger<P, Obs>,
    pub pending_req: PrefillDemand,
    pub span_kind: EpisodeSpanKind,
    /// `Some` when prefilling inside an active `TurnCoalgebraStep<P>`; `None` on task-open or `<tool_response>` prefill.
    pub turn_cont: Option<TurnPrefillCont<P>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeSampleCont<P: WireProtocol, Obs, EnvState> {
    pub env_state: EnvState,
    pub ledger: EpisodeLedger<P, Obs>,
    pub turn_cont: TurnSampleCont<P>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeConsumeCont<P: WireProtocol, Obs, EnvState> {
    pub env_state: EnvState,
    pub ledger: EpisodeLedger<P, Obs>,
    pub turn_cont: TurnConsumeCont<P>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeSpanCont<P: WireProtocol, Obs, EnvState> {
    pub env_state: EnvState,
    pub ledger: EpisodeLedger<P, Obs>,
    pub turn_cont: TurnSpanCont<P>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeReplayCont<P: WireProtocol, Obs, EnvState> {
    pub env_state: EnvState,
    pub ledger: EpisodeLedger<P, Obs>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeSpliceCont<P: WireProtocol, Obs, EnvState> {
    pub env_state: EnvState,
    pub ledger: EpisodeLedger<P, Obs>,
}

#[derive(Debug, Clone)]
pub struct EpisodeExecCont<P: WireProtocol, Obs, EnvState> {
    pub ledger: EpisodeLedger<P, Obs>,
    pub completed_turn: CompletedRelayTurn<P>,
    pub ask_widget: Option<AskWidgetKind>,
    pub yield_policy: PostExecYieldPolicy,
    _env_marker: std::marker::PhantomData<EnvState>,
}

impl<P: WireProtocol, Obs: PartialEq, EnvState> PartialEq for EpisodeExecCont<P, Obs, EnvState> {
    fn eq(&self, other: &Self) -> bool {
        let Self {
            ledger,
            completed_turn,
            ask_widget,
            yield_policy,
            _env_marker: _,
        } = self;
        *ledger == other.ledger
            && *completed_turn == other.completed_turn
            && *ask_widget == other.ask_widget
            && *yield_policy == other.yield_policy
    }
}

impl<P: WireProtocol, Obs, EnvState> EpisodeExecCont<P, Obs, EnvState> {
    #[must_use]
    pub const fn new(
        ledger: EpisodeLedger<P, Obs>,
        completed_turn: CompletedRelayTurn<P>,
        ask_widget: Option<AskWidgetKind>,
    ) -> Self {
        Self::with_yield_policy(
            ledger,
            completed_turn,
            ask_widget,
            PostExecYieldPolicy::ClassifyFromEnv,
        )
    }

    #[must_use]
    pub const fn with_yield_policy(
        ledger: EpisodeLedger<P, Obs>,
        completed_turn: CompletedRelayTurn<P>,
        ask_widget: Option<AskWidgetKind>,
        yield_policy: PostExecYieldPolicy,
    ) -> Self {
        Self {
            ledger,
            completed_turn,
            ask_widget,
            yield_policy,
            _env_marker: std::marker::PhantomData,
        }
    }
}

/// Linear continuation owning `(EnvState, EpisodeLedger<P, Obs>, CompletedRelayTurn<P>)` across a suspended `Ask` / confirm dock.
#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeSuspendedAskCont<P: WireProtocol, Obs, EnvState> {
    pub turn_index: usize,
    pub ui_turn_index: usize,
    pub widget: AskWidgetKind,
    pub env_state: EnvState,
    pub ledger: EpisodeLedger<P, Obs>,
    pub completed_turn: CompletedRelayTurn<P>,
}

fn build_coalgebra_receipt<
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
>(
    ledger: &EpisodeLedger<P, Obs>,
    env_state: &EnvState,
    completion: RunCompletionState,
) -> SessionSummaryReceipt {
    let before = ledger
        .state_version_before
        .unwrap_or_else(|| env_state.state_version());
    summarize_protocol_session_outcome(&ledger.events, completion, before, env_state.state_version())
}

fn finish_completed_turn<
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
>(
    env_state: EnvState,
    mut ledger: EpisodeLedger<P, Obs>,
    completed: CompletedRelayTurn<P>,
) -> Result<EpisodeStep<P, Obs, EnvState>, RuntimeError> {
    ledger.cycles.observe_any(
        completed.mode,
        &completed.payload,
        env_state.state_version(),
        env_state.write_confirm_state(),
        ledger.turn_index,
    )?;

    let ui_turn_idx = ledger.config.base_ui_turn_index + ledger.turn_index;
    let disp = env_state.classify_completed_turn(&completed, &ledger);
    let is_qwen_ask = P::mode_as_qwen_mode(completed.mode) == Some(Mode::Ask);

    let suspend_widget = match (&disp, ledger.config.ask_chitchat_policy) {
        (TurnStepDisposition::SuspendForAsk { widget, .. }, _) => Some(widget.clone()),
        (TurnStepDisposition::YieldToPrompt, AskChitchatPolicy::AlwaysSuspendAsk) if is_qwen_ask => {
            Some(AskWidgetKind::ConversationalClarify)
        }
        (TurnStepDisposition::AutoContinueDb, _)
        | (TurnStepDisposition::YieldToPrompt, AskChitchatPolicy::YieldChitchatToPrompt)
        | (TurnStepDisposition::YieldToPrompt, AskChitchatPolicy::AlwaysSuspendAsk) => None,
    };

    if let Some(widget) = suspend_widget {
        let ask_payload = completed.payload.clone();
        return Ok(EpisodeStep::SuspendedAsk {
            widget: widget.clone(),
            ask_payload,
            cont: EpisodeSuspendedAskCont {
                turn_index: ledger.turn_index,
                ui_turn_index: ui_turn_idx,
                widget,
                env_state,
                ledger,
                completed_turn: completed,
            },
        });
    }

    if matches!(disp, TurnStepDisposition::YieldToPrompt) && is_qwen_ask {
        if let Some(obs) = env_state.chitchat_observation(ui_turn_idx) {
            ledger.events.push(SessionEvent {
                mode: completed.mode,
                route: completed.route,
                plan: completed.plan,
                payload: completed.payload,
                action: completed.action,
                observation: obs,
                ask_widget: Some(AskWidgetKind::ConversationalClarify),
            });
            ledger.turn_index += 1;
            let receipt = build_coalgebra_receipt(&ledger, &env_state, RunCompletionState::Clean);
            return Ok(EpisodeStep::Complete {
                env_state,
                receipt: Box::new(receipt),
                spans: ledger.spans,
            });
        }
    }

    let yield_policy = if matches!(disp, TurnStepDisposition::YieldToPrompt) {
        PostExecYieldPolicy::ForceYield
    } else {
        PostExecYieldPolicy::ForceContinue
    };
    Ok(EpisodeStep::ExecAction {
        req: ExecActionDemand {
            turn_index: ledger.turn_index,
            ui_turn_index: ui_turn_idx,
            completed_turn: completed.clone(),
            interrupt_reply: None,
        },
        env_state,
        cont: EpisodeExecCont::with_yield_policy(ledger, completed, None, yield_policy),
    })
}

fn lift_turn_step<
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
>(
    env_state: EnvState,
    mut ledger: EpisodeLedger<P, Obs>,
    turn_step: TurnCoalgebraStep<P>,
) -> Result<EpisodeStep<P, Obs, EnvState>, RuntimeError> {
    let ui_turn_idx = ledger.config.base_ui_turn_index + ledger.turn_index;
    match turn_step {
        TurnCoalgebraStep::Prefill { req, cont: turn_cont } => {
            let phase = P::current_phase(&turn_cont.state);
            let span_index = P::current_span_count(&turn_cont.state);
            let span_kind = EpisodeSpanKind::AssistantRelaySpan {
                turn_index: ui_turn_idx,
                span_index,
                phase,
            };
            Ok(EpisodeStep::Prefill {
                req: req.clone(),
                cont: EpisodePrefillCont {
                    env_state,
                    ledger,
                    pending_req: req,
                    span_kind,
                    turn_cont: Some(turn_cont),
                },
            })
        }
        TurnCoalgebraStep::SampleToken { req, cont: turn_cont } => {
            if ledger.turn_tokens_generated >= ledger.config.max_tokens_per_turn {
                return Err(SessionRunError::TokenBudgetExceeded {
                    tokens_generated: ledger.turn_tokens_generated,
                    token_budget: ledger.config.max_tokens_per_turn,
                    phase_at_exhaustion: format!("{:?}", req.phase),
                    partial_text: P::partial_wire_text(&turn_cont.state),
                }
                .into());
            }
            ledger.turn_tokens_generated += 1;
            Ok(EpisodeStep::SampleToken {
                req,
                cont: EpisodeSampleCont {
                    env_state,
                    ledger,
                    turn_cont,
                },
            })
        }
        TurnCoalgebraStep::ConsumeToken { req, cont: turn_cont } => Ok(EpisodeStep::ConsumeToken {
            req,
            cont: EpisodeConsumeCont {
                env_state,
                ledger,
                turn_cont,
            },
        }),
        TurnCoalgebraStep::GenerateSpan { req, cont: turn_cont } => {
            if ledger.config.max_tokens_per_turn == 0 {
                return Err(SessionRunError::TokenBudgetExceeded {
                    tokens_generated: 0,
                    token_budget: 0,
                    phase_at_exhaustion: "GenerateSpan".to_string(),
                    partial_text: String::new(),
                }
                .into());
            }
            Ok(EpisodeStep::GenerateSpan {
                req,
                cont: EpisodeSpanCont {
                    env_state,
                    ledger,
                    turn_cont,
                },
            })
        }
        TurnCoalgebraStep::Complete(completed) => {
            finish_completed_turn(env_state, ledger, completed)
        }
    }
}

fn open_next_turn_or_complete<
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
>(
    env_state: EnvState,
    mut ledger: EpisodeLedger<P, Obs>,
) -> Result<EpisodeStep<P, Obs, EnvState>, RuntimeError> {
    if ledger.turn_index >= ledger.config.max_turns {
        let receipt = build_coalgebra_receipt(&ledger, &env_state, RunCompletionState::Clean);
        return Ok(EpisodeStep::Complete {
            env_state,
            receipt: Box::new(receipt),
            spans: ledger.spans,
        });
    }
    ledger.turn_tokens_generated = 0;
    let spec = env_state.next_turn_spec(&ledger)?;
    let turn_step = P::begin_turn_coalgebra(ledger.bank_resolution.clone(), &spec);
    lift_turn_step(env_state, ledger, turn_step)
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<PrefillReply> for EpisodePrefillCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(mut self, reply: PrefillReply) -> Result<Self::Step, Self::Error> {
        match self.turn_cont {
            Some(turn_cont) => {
                let phase = P::current_phase(&turn_cont.state);
                let inferred_mode = P::current_qwen_inferred_mode(&turn_cont.state, phase);
                let text = self.pending_req.chunk.as_str().to_string();
                let token_ids = reply.token_ids.clone();
                let captured_layers = reply.captured_layers.clone();
                let captured_sites = reply.captured_sites.clone();
                let next_turn_step = turn_cont.resume(reply)?;
                self.ledger.spans.push(EpisodeWireSpan {
                    kind: self.span_kind,
                    pen: self.pending_req.pen,
                    requested_bank: self.pending_req.requested_bank,
                    resolved_bank: self.pending_req.resolved_bank,
                    producer_bank: None,
                    inferred_mode,
                    text,
                    token_ids,
                    captured_layers,
                    captured_sites,
                });
                lift_turn_step(self.env_state, self.ledger, next_turn_step)
            }
            None => {
                let inferred_mode = match &self.span_kind {
                    EpisodeSpanKind::ToolObservation { .. } => self
                        .ledger
                        .events
                        .last()
                        .and_then(|ev| P::mode_as_qwen_mode(ev.observation.mode())),
                    EpisodeSpanKind::UserPromptSegment { .. }
                    | EpisodeSpanKind::AssistantRelaySpan { .. }
                    | EpisodeSpanKind::AssistantCollapsedSpan { .. } => None,
                };
                self.ledger.spans.push(EpisodeWireSpan {
                    kind: self.span_kind,
                    pen: self.pending_req.pen,
                    requested_bank: self.pending_req.requested_bank,
                    resolved_bank: self.pending_req.resolved_bank,
                    producer_bank: None,
                    inferred_mode,
                    text: self.pending_req.chunk.as_str().to_string(),
                    token_ids: reply.token_ids,
                    captured_layers: reply.captured_layers,
                    captured_sites: reply.captured_sites,
                });
                open_next_turn_or_complete(self.env_state, self.ledger)
            }
        }
    }
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<SampleTokenReply> for EpisodeSampleCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, reply: SampleTokenReply) -> Result<Self::Step, Self::Error> {
        let next_turn_step = self.turn_cont.resume(reply)?;
        lift_turn_step(self.env_state, self.ledger, next_turn_step)
    }
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<ConsumeTokenReply> for EpisodeConsumeCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(mut self, reply: ConsumeTokenReply) -> Result<Self::Step, Self::Error> {
        let ui_turn_idx = self.ledger.config.base_ui_turn_index + self.ledger.turn_index;
        if let Some(span) = P::last_recorded_span(&self.turn_cont.state).cloned() {
            let requested_bank = P::last_requested_consume_bank(&self.turn_cont.state)
                .unwrap_or(span.consumer_bank);
            let inferred_mode = P::current_qwen_inferred_mode(&self.turn_cont.state, span.phase);
            self.ledger.spans.push(EpisodeWireSpan {
                kind: EpisodeSpanKind::AssistantRelaySpan {
                    turn_index: ui_turn_idx,
                    span_index: span.step_index,
                    phase: span.phase,
                },
                pen: span.pen,
                requested_bank,
                resolved_bank: span.consumer_bank,
                producer_bank: span.producer_bank,
                inferred_mode,
                text: span.text,
                token_ids: span.token_ids,
                captured_layers: reply.captured_layers.clone(),
                captured_sites: reply.captured_sites.clone(),
            });
        }
        let next_turn_step = self.turn_cont.resume(reply)?;
        lift_turn_step(self.env_state, self.ledger, next_turn_step)
    }
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<GenerateSpanReply> for EpisodeSpanCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(mut self, reply: GenerateSpanReply) -> Result<Self::Step, Self::Error> {
        let total_generated: usize = reply
            .spans
            .iter()
            .filter(|s| s.pen != PenOwner::HarnessPen)
            .map(|s| s.token_ids.len())
            .sum();
        if total_generated > self.ledger.config.max_tokens_per_turn {
            return Err(SessionRunError::TokenBudgetExceeded {
                tokens_generated: total_generated,
                token_budget: self.ledger.config.max_tokens_per_turn,
                phase_at_exhaustion: "GenerateSpan".to_string(),
                partial_text: reply.raw_payload.clone(),
            }
            .into());
        }
        self.ledger.turn_tokens_generated = total_generated;

        let ui_turn_idx = self.ledger.config.base_ui_turn_index + self.ledger.turn_index;
        let selected_channel = reply.channel;
        let captured_sites = reply.captured_sites.clone();
        let exo_spec = (&self.turn_cont.spec as &dyn Any)
            .downcast_ref::<ExoIsaTurnRequestSpec>()
            .cloned();

        let next_turn_step = self.turn_cont.resume(reply)?;
        if let TurnCoalgebraStep::Complete(ref completed) = next_turn_step {
            let has_retained_thinking = completed.spans.iter().any(|s| {
                matches!(
                    s.phase,
                    RelayPhase::ThinkingBody
                        | RelayPhase::PostModePrefill
                        | RelayPhase::PlanBody
                        | RelayPhase::PostThinkingPrefill
                )
            });
            let last_mode_label_idx = completed
                .spans
                .iter()
                .rposition(|s| s.phase == RelayPhase::ModeLabel);
            let matched_branch = exo_spec
                .as_ref()
                .and_then(|s| s.branches.iter().find(|b| b.channel == selected_channel));
            let branch_plan_bank =
                matched_branch.and_then(|b| b.plan_gear_shift.as_ref().map(|g| g.plan_bank));
            let branch_payload_bank = matched_branch.map(|b| b.payload_bank);
            let orient_req = exo_spec
                .as_ref()
                .map_or(CartridgeBank::OrientTrunk, |s| s.orient_bank);
            let role_req = exo_spec
                .as_ref()
                .map_or(orient_req, |s| s.role_stance_bank);

            for (idx, span) in completed.spans.iter().enumerate() {
                let requested_bank = match span.phase {
                    RelayPhase::TurnOpenPrefill => {
                        if has_retained_thinking {
                            role_req
                        } else {
                            orient_req
                        }
                    }
                    RelayPhase::ThinkingBody => {
                        if span.token_ids.last() == Some(&TOK_END_MESSAGE) {
                            span.consumer_bank
                        } else {
                            role_req
                        }
                    }
                    RelayPhase::PostModePrefill => branch_plan_bank.unwrap_or(span.consumer_bank),
                    RelayPhase::PlanBody => {
                        if span.token_ids.last() == Some(&TOK_END_MESSAGE) {
                            span.consumer_bank
                        } else {
                            branch_plan_bank.unwrap_or(span.consumer_bank)
                        }
                    }
                    RelayPhase::PostThinkingPrefill | RelayPhase::ModeLabel => orient_req,
                    RelayPhase::PostPlanPrefill => {
                        branch_payload_bank.unwrap_or(span.consumer_bank)
                    }
                    RelayPhase::PayloadBody => {
                        if span.consumer_bank == CartridgeBank::Base
                            && span.token_ids.last() == Some(&TOK_END_MESSAGE)
                        {
                            CartridgeBank::Base
                        } else {
                            branch_payload_bank.unwrap_or(span.consumer_bank)
                        }
                    }
                    RelayPhase::TurnComplete => CartridgeBank::Base,
                };
                let span_sites = if Some(idx) == last_mode_label_idx {
                    captured_sites.clone()
                } else {
                    SiteMap::new()
                };
                self.ledger.spans.push(EpisodeWireSpan {
                    kind: EpisodeSpanKind::AssistantRelaySpan {
                        turn_index: ui_turn_idx,
                        span_index: idx,
                        phase: span.phase,
                    },
                    pen: span.pen,
                    requested_bank,
                    resolved_bank: span.consumer_bank,
                    producer_bank: span.producer_bank,
                    inferred_mode: None,
                    text: span.text.clone(),
                    token_ids: span.token_ids.clone(),
                    captured_layers: LayerMap::new(),
                    captured_sites: span_sites,
                });
            }
        }
        lift_turn_step(self.env_state, self.ledger, next_turn_step)
    }
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<ReplayFromSnapshotReply> for EpisodeReplayCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, _reply: ReplayFromSnapshotReply) -> Result<Self::Step, Self::Error> {
        open_next_turn_or_complete(self.env_state, self.ledger)
    }
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<SpliceKvSlotReply> for EpisodeSpliceCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, _reply: SpliceKvSlotReply) -> Result<Self::Step, Self::Error> {
        open_next_turn_or_complete(self.env_state, self.ledger)
    }
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<ExecActionReply<Obs, EnvState>> for EpisodeExecCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, reply: ExecActionReply<Obs, EnvState>) -> Result<Self::Step, Self::Error> {
        let ExecActionReply {
            mut env_state,
            observation: obs,
        } = reply;
        let mut ledger = self.ledger;
        let completed = self.completed_turn;
        let turn_idx = ledger.turn_index;
        let ui_turn_idx = ledger.config.base_ui_turn_index + turn_idx;
        let qwen_mode = P::mode_as_qwen_mode(completed.mode);
        let exo_channel = (&completed.mode as &dyn Any).downcast_ref::<ExoChannel>().copied();

        if self.ask_widget.is_some() && qwen_mode == Some(Mode::Ask) && !obs.is_ok() {
            return Err(RuntimeError::action_rejected(
                obs.error_message()
                    .unwrap_or("Interactive [MODE: ASK] reply rejected"),
            ));
        }

        let is_mutating_write = qwen_mode == Some(Mode::Write)
            || matches!(exo_channel, Some(ExoChannel::Edit | ExoChannel::Commit));
        if is_mutating_write && obs.is_ok() && obs.rows_affected() > 0 {
            ledger.cycles.allow_post_write_verification_reads_any();
        }
        if obs.has_ask_reply() {
            ledger.cycles.new_input();
        }

        let yield_after_exec = match self.yield_policy {
            PostExecYieldPolicy::ClassifyFromEnv => matches!(
                env_state.classify_completed_turn(&completed, &ledger),
                TurnStepDisposition::YieldToPrompt
            ),
            PostExecYieldPolicy::ForceYield => true,
            PostExecYieldPolicy::ForceContinue => false,
        };
        let is_terminal = yield_after_exec || obs.is_chat_continuation();

        ledger.events.push(SessionEvent {
            mode: completed.mode,
            route: completed.route,
            plan: completed.plan,
            payload: completed.payload,
            action: completed.action,
            observation: obs.clone(),
            ask_widget: self.ask_widget,
        });

        if qwen_mode == Some(Mode::Result) && !obs.is_ok() {
            return Err(RuntimeError::action_rejected(
                obs.error_message()
                    .unwrap_or("[MODE: RESULT] verification failed"),
            ));
        }

        ledger.turn_index = turn_idx + 1;

        if is_terminal {
            let receipt = build_coalgebra_receipt(&ledger, &env_state, RunCompletionState::Clean);
            return Ok(EpisodeStep::Complete {
                env_state,
                receipt: Box::new(receipt),
                spans: ledger.spans,
            });
        }

        if let Some(splice_req) = env_state.pending_kv_splice(&obs) {
            return Ok(EpisodeStep::SpliceKvSlot {
                req: splice_req,
                cont: EpisodeSpliceCont { env_state, ledger },
            });
        }

        if let Some(replay_req) = env_state.pending_snapshot_replay(&obs) {
            return Ok(EpisodeStep::ReplayFromSnapshot {
                req: replay_req,
                cont: EpisodeReplayCont { env_state, ledger },
            });
        }

        let obs_chunk = obs.format_wire_chunk().map_err(RuntimeError::DomainEnv)?;
        let raw_req = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
        let res_bank = ledger.bank_resolution.resolve(raw_req);
        let req_bank = if res_bank == raw_req {
            raw_req
        } else {
            CartridgeBank::Base
        };
        let prefill_req = PrefillDemand {
            requested_bank: req_bank,
            resolved_bank: res_bank,
            pen: PenOwner::HarnessPen,
            chunk: obs_chunk.into_lotl(),
            token_batches: Vec::new(),
            kv_disposition: KvPrefillDisposition::AppendIntraTurnKv,
        };
        let span_kind = EpisodeSpanKind::ToolObservation {
            turn_index: ui_turn_idx,
            event_id: obs.event_id().to_string(),
            route: P::route_as_span_route(completed.route),
        };
        Ok(EpisodeStep::Prefill {
            req: prefill_req.clone(),
            cont: EpisodePrefillCont {
                env_state,
                ledger,
                pending_req: prefill_req,
                span_kind,
                turn_cont: None,
            },
        })
    }
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<SessionInterruptReply> for EpisodeSuspendedAskCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, reply: SessionInterruptReply) -> Result<Self::Step, Self::Error> {
        if let Some(qwen_mode) = P::mode_as_qwen_mode(self.completed_turn.mode) {
            match (qwen_mode, &reply) {
                (
                    Mode::Write,
                    SessionInterruptReply::ApproveWrite | SessionInterruptReply::VetoWrite,
                )
                | (Mode::Ask, SessionInterruptReply::YieldTerminalAsk) => {}
                (Mode::Write, SessionInterruptReply::ReviseWrite { operator_note })
                    if !operator_note.trim().is_empty() => {}
                (
                    Mode::Ask,
                    SessionInterruptReply::ClarifyAnswer(text)
                    | SessionInterruptReply::PrematureAskNudge(text),
                ) if !text.trim().is_empty() => {}
                (mode, _) => {
                    return Err(RuntimeError::invalid_transition(format!(
                        "Invalid or empty reply for {mode:?}"
                    )));
                }
            }
        } else {
            match &reply {
                SessionInterruptReply::ReviseWrite { operator_note }
                    if operator_note.trim().is_empty() =>
                {
                    return Err(RuntimeError::invalid_transition(
                        "ReviseWrite operator_note must not be empty",
                    ));
                }
                SessionInterruptReply::ClarifyAnswer(text)
                | SessionInterruptReply::PrematureAskNudge(text)
                    if text.trim().is_empty() =>
                {
                    return Err(RuntimeError::invalid_transition(
                        "ClarifyAnswer / PrematureAskNudge text must not be empty",
                    ));
                }
                SessionInterruptReply::ApproveWrite
                | SessionInterruptReply::VetoWrite
                | SessionInterruptReply::ReviseWrite { .. }
                | SessionInterruptReply::ClarifyAnswer(_)
                | SessionInterruptReply::PrematureAskNudge(_)
                | SessionInterruptReply::YieldTerminalAsk => {}
            }
        }

        let yield_policy = if matches!(reply, SessionInterruptReply::YieldTerminalAsk) {
            PostExecYieldPolicy::ForceYield
        } else {
            PostExecYieldPolicy::ForceContinue
        };
        Ok(EpisodeStep::ExecAction {
            req: ExecActionDemand {
                turn_index: self.turn_index,
                ui_turn_index: self.ui_turn_index,
                completed_turn: self.completed_turn.clone(),
                interrupt_reply: Some(reply),
            },
            env_state: self.env_state,
            cont: EpisodeExecCont::with_yield_policy(
                self.ledger,
                self.completed_turn,
                Some(self.widget),
                yield_policy,
            ),
        })
    }
}

/// Pure, zero-I/O episode coalgebra step parameterized over `P: WireProtocol` (`ADR-05`).
#[must_use]
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum EpisodeStep<P: WireProtocol = QwenChatMlProtocol, Obs = (), EnvState = ()> {
    Prefill {
        req: PrefillDemand,
        cont: EpisodePrefillCont<P, Obs, EnvState>,
    },
    SampleToken {
        req: SampleTokenDemand,
        cont: EpisodeSampleCont<P, Obs, EnvState>,
    },
    ConsumeToken {
        req: ConsumeTokenDemand,
        cont: EpisodeConsumeCont<P, Obs, EnvState>,
    },
    GenerateSpan {
        req: GenerateSpanDemand,
        cont: EpisodeSpanCont<P, Obs, EnvState>,
    },
    ReplayFromSnapshot {
        req: ReplayFromSnapshotDemand,
        cont: EpisodeReplayCont<P, Obs, EnvState>,
    },
    SpliceKvSlot {
        req: SpliceKvSlotDemand,
        cont: EpisodeSpliceCont<P, Obs, EnvState>,
    },
    ExecAction {
        req: ExecActionDemand<P>,
        env_state: EnvState,
        cont: EpisodeExecCont<P, Obs, EnvState>,
    },
    SuspendedAsk {
        widget: AskWidgetKind,
        ask_payload: String,
        cont: EpisodeSuspendedAskCont<P, Obs, EnvState>,
    },
    Complete {
        env_state: EnvState,
        receipt: Box<SessionSummaryReceipt>,
        spans: Vec<EpisodeWireSpan>,
    },
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    EpisodeStep<P, Obs, EnvState>
{
    /// Open an episode from `env_state`, `initial_prefill`, and `config` (`ADR-05`).
    pub fn begin(
        env_state: EnvState,
        initial_prefill: PrefillDemand,
        config: EpisodeConfig,
    ) -> Result<Self, RuntimeError> {
        let default_policy = match P::DISPATCH_STYLE {
            RelayDispatchStyle::TokenSteppedRelay => BankResolutionPolicy::UnpatchedBaseTrunk,
            RelayDispatchStyle::SpanRpcRelay => BankResolutionPolicy::AllRequestedMounted,
        };
        Self::begin_with_bank_resolution(env_state, initial_prefill, config, default_policy)
    }

    /// Open an episode with an explicit [`BankResolutionPolicy`] bound onto [`EpisodeLedger`].
    pub fn begin_with_bank_resolution(
        env_state: EnvState,
        initial_prefill: PrefillDemand,
        config: EpisodeConfig,
        bank_resolution: BankResolutionPolicy,
    ) -> Result<Self, RuntimeError> {
        let mut ledger = EpisodeLedger::with_bank_resolution(config, bank_resolution);
        ledger.cycles.new_input();
        ledger.state_version_before = Some(env_state.state_version());
        let segment = match initial_prefill.requested_bank {
            CartridgeBank::PrefillSegment(seg) => seg,
            CartridgeBank::Base
            | CartridgeBank::OrientTrunk
            | CartridgeBank::ModePlan(_)
            | CartridgeBank::ModePayload(_)
            | CartridgeBank::ExoRole(_)
            | CartridgeBank::ExoPlan(_)
            | CartridgeBank::ExoPayload(_) => PrefillSegmentKind::User,
        };
        let span_kind = EpisodeSpanKind::UserPromptSegment {
            turn_index: ledger.config.base_ui_turn_index,
            segment,
        };
        Ok(Self::Prefill {
            req: initial_prefill.clone(),
            cont: EpisodePrefillCont {
                env_state,
                ledger,
                pending_req: initial_prefill,
                span_kind,
                turn_cont: None,
            },
        })
    }
}
