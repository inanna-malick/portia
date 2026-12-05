//! Resumable `EpisodeMachine<Obs, P>` coroutine (`poll_step`, `resume_ask_reply`,
//! `drive_episode_with_worker`) and pure `coalgebra` / `driver` layers (`ADR-01`, `ADR-05`).

pub mod coalgebra;
mod cycle;
mod decode;
pub use decode::{ThinkingBudgetPolicy, ThinkingSampling, TurnDecodePolicy, TurnTokenCounts};
pub mod driver;
mod relay_driver;
mod steps;
mod types;

pub use coalgebra::{
    EpisodeConsumeCont, EpisodeEnvCoalgebra, EpisodeExecCont, EpisodeLedger, EpisodePrefillCont,
    EpisodeReplayCont, EpisodeSampleCont, EpisodeSpanCont, EpisodeSpliceCont, EpisodeStep,
    EpisodeSuspendedAskCont, ExecActionDemand, ExecActionReply, ReplayFromSnapshotDemand,
    ReplayFromSnapshotReply, SpliceKvSlotDemand, SpliceKvSlotReply,
};
pub use cycle::{
    attach_session_error, emit_session_outcome_stderr, summarize_session_outcome, CycleModePolicy,
    RunCompletionState, SessionEvent, SessionOutcomeStatus, SessionRunError,
    SessionSummaryReceipt, TurnCycleDetector,
};
pub use driver::{
    drive_episode_async, drive_episode_replay, drive_episode_sync, replay_episode_from_tape,
    EpisodeReplayTape, RecordedEffectReply,
};
pub use relay_driver::{drive_single_relay_turn, drive_single_relay_turn_with_forced_mode};
pub use types::{
    EpisodeConfig, EpisodeRunOutput, EpisodeStreamEvent, EpisodeYield, ForcedModeAtTurn, RecordedThinkingPrefix, SessionResetPolicy, WarmKvSessionState,
    DEFAULT_MAX_TOKENS_PER_TURN,
};

use crate::calibration::{
    drive_teacher_forced_or_on_policy_capture_turn, CalibrationHistoryEntry, CalibrationPlanMode,
    CalibrationTurnCapture, CalibrationTurnTokens, ForcedPayloadSpec,
};
use crate::env::{AskWidgetKind, EpistemicDomainEnv, EpisodeObservation};
use crate::error::{BoxedEnvError, Result, RuntimeError};
use crate::stdio_client::{CaptureRequest, WorkerTransport};
use crate::wire::{AssistantTurnView, EpisodeSpanKind, EpisodeWireSpan};
use portia_core::relay::protocol::{QwenChatMlProtocol, WireProtocol};
use portia_core::relay::{BankResolutionPolicy, CompletedRelayTurn};
use portia_core::{Mode, SessionInterruptReply};
use std::sync::atomic::AtomicBool;

pub(crate) fn checked_ui_turn_index(base: usize, offset: usize) -> Result<usize> {
    base.checked_add(offset)
        .ok_or_else(|| crate::WireFormatError::TurnIndexOverflow { base, offset }.into())
}

fn validate_ask_yield(observed: bool, expected: bool, ui_turn_index: usize) -> Result<()> {
    if observed != expected {
        return Err(RuntimeError::invalid_transition(format!(
            "interactive Ask observation disagrees with operator yield at UI turn {ui_turn_index}"
        )));
    }
    Ok(())
}

fn validate_action_observation<P: WireProtocol>(
    turn: &CompletedRelayTurn<P>, observation: &impl EpisodeObservation<P>,
    interrupt: Option<&SessionInterruptReply>, ui_turn_index: usize,
) -> Result<()> {
    if observation.mode() != turn.mode {
        return Err(RuntimeError::invalid_transition(format!(
            "exec_action observation mode mismatch at UI turn {ui_turn_index}"
        )));
    }
    if let Some(reply) = interrupt {
        if P::mode_as_qwen_mode(turn.mode) == Some(Mode::Write)
            && !matches!(reply, SessionInterruptReply::ApproveWrite) && observation.write_committed()
        {
            return Err(RuntimeError::invalid_transition(format!(
                "Write committed without operator approval at UI turn {ui_turn_index}"
            )));
        }
        if P::mode_as_qwen_mode(turn.mode) == Some(Mode::Ask) && observation.is_ok() {
            validate_ask_yield(observation.is_chat_continuation(), matches!(reply, SessionInterruptReply::YieldTerminalAsk), ui_turn_index)?;
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
enum EpisodePhase<P: WireProtocol = QwenChatMlProtocol> {
    NeedsInitialPrefill { user_prompt: String },
    ReadyForTurn { turn_index: usize },
    SuspendedAsk {
        turn_index: usize,
        ui_turn_index: usize,
        widget: AskWidgetKind,
        completed: Box<CompletedRelayTurn<P>>,
    },
    Finished { completion: RunCompletionState },
}

/// Resumable multi-turn episode state machine unifying CLI/TUI sessions, JSON-RPC coroutines,
/// calibration capture, and 4-span replay across `P: WireProtocol` (defaulting to [`QwenChatMlProtocol`]).
#[derive(Debug, Clone)]
pub struct EpisodeMachine<Obs, P: WireProtocol = QwenChatMlProtocol> {
    config: EpisodeConfig,
    forced_mode: Option<ForcedModeAtTurn>,
    kv_has_tool_obs: bool,
    phase: EpisodePhase<P>,
    cycles: TurnCycleDetector,
    events: Vec<SessionEvent<Obs, P>>,
    spans: Vec<EpisodeWireSpan>,
    settled_spans: Vec<EpisodeWireSpan>,
    state_version_before: Option<u64>,
}

impl<Obs: EpisodeObservation<P>, P: WireProtocol> EpisodeMachine<Obs, P> {
    #[must_use]
    pub fn new_for_protocol(user_prompt: impl Into<String>, config: EpisodeConfig) -> Self {
        Self {
            kv_has_tool_obs: config.initial_kv_has_tool_obs(),
            config,
            forced_mode: None,
            phase: EpisodePhase::NeedsInitialPrefill {
                user_prompt: user_prompt.into(),
            },
            cycles: TurnCycleDetector::default(),
            events: Vec::new(),
            spans: Vec::new(),
            settled_spans: Vec::new(),
            state_version_before: None,
        }
    }

    #[must_use]
    pub fn events(&self) -> &[SessionEvent<Obs, P>] {
        &self.events
    }
    #[must_use]
    pub fn spans(&self) -> &[EpisodeWireSpan] {
        &self.spans
    }

    #[must_use]
    pub fn settled_spans(&self) -> &[EpisodeWireSpan] {
        &self.settled_spans
    }

    fn record_shared_prefill(&mut self, span: EpisodeWireSpan) -> Result<()> {
        if !span.text.is_empty() && span.token_ids.is_empty() {
            return Err(RuntimeError::invalid_transition("nonempty prefill lacks acknowledged token IDs"));
        }
        self.settled_spans.push(EpisodeWireSpan {
            captured_layers: Default::default(),
            captured_sites: Default::default(),
            text: span.text.clone(),
            token_ids: span.token_ids.clone(),
            kind: span.kind.clone(),
            ..span
        });
        self.spans.push(span);
        Ok(())
    }

    pub fn kv_has_tool_obs(&self) -> bool {
        self.kv_has_tool_obs
    }
    #[must_use]
    pub const fn max_turns(&self) -> usize {
        self.config.max_turns
    }
    pub fn set_max_turns(&mut self, max_turns: usize) {
        self.config.max_turns = max_turns.max(1);
    }
    #[must_use]
    pub const fn is_awaiting_ask(&self) -> bool {
        matches!(self.phase, EpisodePhase::SuspendedAsk { .. })
    }
}

impl<Obs: EpisodeObservation> EpisodeMachine<Obs, QwenChatMlProtocol> {
    #[must_use]
    pub fn new(user_prompt: impl Into<String>, config: EpisodeConfig) -> Self {
        Self::new_for_protocol(user_prompt, config)
    }

    #[must_use]
    pub fn with_forced_mode(mut self, forced_mode: Option<ForcedModeAtTurn>) -> Self {
        self.forced_mode = forced_mode;
        self
    }

    /// Resume directly at intra-room turn `prior_events.len()` when the task prompt and prior
    /// settled turns are already resident in the active KV slot and applied to `env`.
    #[must_use]
    pub fn resume_at_turn<E>(
        env: &E,
        state_version_before: u64,
        config: EpisodeConfig,
        prior_events: Vec<SessionEvent<Obs, QwenChatMlProtocol>>,
        prior_settled_spans: Vec<EpisodeWireSpan>,
        forced_mode: Option<ForcedModeAtTurn>,
    ) -> Self
    where
        E: EpistemicDomainEnv<QwenChatMlProtocol, Observation = Obs> + ?Sized,
    {
        let _ = env;
        let mut cycles = TurnCycleDetector::default();
        cycles.new_input();
        for ev in &prior_events {
            if ev.mode == Mode::Write && ev.observation.write_committed() {
                cycles.allow_post_write_verification_reads();
            }
        }
        let kv_has_tool_obs = config.initial_kv_has_tool_obs()
            || prior_settled_spans.iter().any(|span| {
                matches!(span.kind, EpisodeSpanKind::ToolObservation { .. })
            });
        let turn_index = prior_events.len();
        Self {
            config,
            forced_mode,
            kv_has_tool_obs,
            phase: EpisodePhase::ReadyForTurn { turn_index },
            cycles,
            events: prior_events,
            spans: prior_settled_spans.clone(),
            settled_spans: prior_settled_spans,
            state_version_before: Some(state_version_before),
        }
    }

    #[must_use]
    pub const fn cycle_detector(&self) -> &TurnCycleDetector {
        &self.cycles
    }

    /// Calibration harvester entry point delegating to [`drive_teacher_forced_or_on_policy_capture_turn`].
    pub fn capture_calibration_turn<W: WorkerTransport + ?Sized>(
        worker: &mut W,
        turn_index: usize,
        history: &[CalibrationHistoryEntry],
        mode_header: CalibrationTurnTokens,
        plan_mode: CalibrationPlanMode,
        forced_payload: ForcedPayloadSpec,
        capture: &CaptureRequest,
    ) -> Result<CalibrationTurnCapture> {
        drive_teacher_forced_or_on_policy_capture_turn(
            worker,
            turn_index,
            history,
            mode_header,
            plan_mode,
            forced_payload,
            capture,
        )
    }

    pub fn poll_step<E, W>(
        &mut self,
        env: &mut E,
        worker: &mut W,
    ) -> Result<EpisodeYield<QwenChatMlProtocol>>
    where
        E: EpistemicDomainEnv<QwenChatMlProtocol, Observation = Obs> + ?Sized,
        W: WorkerTransport + ?Sized,
    {
        self.poll_step_with(env, worker, None, |_| {})
    }

    pub fn poll_step_with<E, W>(
        &mut self,
        env: &mut E,
        worker: &mut W,
        cancel_requested: Option<&AtomicBool>,
        mut on_event: impl FnMut(EpisodeStreamEvent<'_, Obs, QwenChatMlProtocol>),
    ) -> Result<EpisodeYield<QwenChatMlProtocol>>
    where
        E: EpistemicDomainEnv<QwenChatMlProtocol, Observation = Obs> + ?Sized,
        W: WorkerTransport + ?Sized,
    {
        loop {
            match &self.phase {
                EpisodePhase::SuspendedAsk { .. } => {
                    return Err(RuntimeError::invalid_transition(
                        "EpisodeMachine is suspended awaiting resume_ask_reply",
                    ));
                }
                EpisodePhase::Finished { completion } => {
                    return Ok(EpisodeYield::Finished {
                        receipt: Box::new(self.build_receipt(env, worker, *completion)),
                    });
                }
                EpisodePhase::NeedsInitialPrefill { user_prompt } => {
                    let prompt = user_prompt.clone();
                    self.prefill_task_open(env, worker, &prompt, &mut on_event)?;
                    self.phase = EpisodePhase::ReadyForTurn { turn_index: 0 };
                }
                EpisodePhase::ReadyForTurn { turn_index } => {
                    let turn_idx = *turn_index;
                    if turn_idx >= self.config.max_turns {
                        self.phase = EpisodePhase::Finished {
                            completion: RunCompletionState::Clean,
                        };
                        return Ok(EpisodeYield::Finished {
                            receipt: Box::new(self.build_receipt(
                                env,
                                worker,
                                RunCompletionState::Clean,
                            )),
                        });
                    }
                    if let Some(yielded) =
                        self.step_one_turn(env, worker, turn_idx, cancel_requested, &mut on_event).inspect_err(|_| {
                            self.phase = EpisodePhase::Finished { completion: RunCompletionState::Errored };
                        })?
                    {
                        return Ok(yielded);
                    }
                }
            }
        }
    }

    pub fn resume_ask_reply<E, W>(
        &mut self,
        env: &mut E,
        worker: &mut W,
        reply: &SessionInterruptReply,
    ) -> Result<Obs>
    where
        E: EpistemicDomainEnv<QwenChatMlProtocol, Observation = Obs> + ?Sized,
        W: WorkerTransport + ?Sized,
    {
        self.resume_ask_reply_with(env, worker, reply, |_| {})
    }

    pub fn resume_ask_reply_with<E, W>(
        &mut self,
        env: &mut E,
        worker: &mut W,
        reply: &SessionInterruptReply,
        mut on_event: impl FnMut(EpisodeStreamEvent<'_, Obs, QwenChatMlProtocol>),
    ) -> Result<Obs>
    where
        E: EpistemicDomainEnv<QwenChatMlProtocol, Observation = Obs> + ?Sized,
        W: WorkerTransport + ?Sized,
    {
        let (turn_idx, ui_turn_idx, widget, completed) = match &self.phase {
            EpisodePhase::SuspendedAsk {
                turn_index,
                ui_turn_index,
                widget,
                completed,
            } => (
                *turn_index,
                *ui_turn_index,
                widget.clone(),
                (**completed).clone(),
            ),
            EpisodePhase::NeedsInitialPrefill { .. }
            | EpisodePhase::ReadyForTurn { .. }
            | EpisodePhase::Finished { .. } => {
                return Err(RuntimeError::invalid_transition(
                    "EpisodeMachine::resume_ask_reply called when not in SuspendedAsk",
                ));
            }
        };
        match (completed.mode, reply) {
            (Mode::Write, SessionInterruptReply::ApproveWrite | SessionInterruptReply::VetoWrite)
            | (Mode::Ask, SessionInterruptReply::YieldTerminalAsk) => {}
            (Mode::Write, SessionInterruptReply::ReviseWrite { operator_note })
                if !operator_note.trim().is_empty() => {}
            (
                Mode::Ask,
                SessionInterruptReply::ClarifyAnswer(text) | SessionInterruptReply::PartialClarification(text)
                | SessionInterruptReply::PrematureAskNudge(text),
            ) if !text.trim().is_empty() => {}
            (mode, _) => {
                return Err(RuntimeError::invalid_transition(format!(
                    "Invalid or empty reply for {mode:?}"
                )));
            }
        }
        let obs = env.execute_action(&completed.action, &mut |_q| Ok(reply.clone()));
        if let Err(err) = validate_action_observation(&completed, &obs, Some(reply), ui_turn_idx) {
            self.phase = EpisodePhase::Finished {
                completion: RunCompletionState::Errored,
            };
            return Err(err);
        }
        if completed.mode == Mode::Ask && !obs.is_ok() {
            self.phase = EpisodePhase::Finished {
                completion: RunCompletionState::Errored,
            };
            return Err(RuntimeError::action_rejected(
                obs.error_message()
                    .unwrap_or("Interactive [MODE: Ask] reply rejected"),
            ));
        }
        if completed.mode == Mode::Write && obs.write_committed() {
            self.cycles.allow_post_write_verification_reads();
        }
        if obs.has_ask_reply() {
            self.cycles.new_input();
        }
        let prefill_res = if obs.is_chat_continuation() {
            Ok(())
        } else {
            self.prefill_tool_observation(worker, ui_turn_idx, completed.route, &obs)
        };
        let obs_span_recorded = prefill_res.is_ok() && !obs.is_chat_continuation();
        self.events.push(SessionEvent {
            mode: completed.mode,
            route: completed.route,
            thinking: completed.thinking,
            plan: completed.plan,
            payload: completed.payload,
            action: completed.action,
            observation: obs.clone(),
            ask_widget: Some(widget),
        });
        on_event(EpisodeStreamEvent::TurnExecuted {
            turn_index: turn_idx,
            ui_turn_index: ui_turn_idx,
            event: self.events.last().expect("pushed above"),
            observation_span: self.spans.last().filter(|_| obs_span_recorded),
        });
        if let Err(prefill_err) = prefill_res {
            self.phase = EpisodePhase::Finished {
                completion: RunCompletionState::Errored,
            };
            return Err(prefill_err);
        }
        self.phase = if matches!(reply, SessionInterruptReply::YieldTerminalAsk) {
            EpisodePhase::Finished {
                completion: RunCompletionState::Clean,
            }
        } else {
            EpisodePhase::ReadyForTurn {
                turn_index: turn_idx + 1,
            }
        };
        Ok(obs)
    }

    /// Record a failed interactive `[MODE: Ask]` callback in `self.events`, emit `TurnExecuted`,
    /// transition to `Finished(Errored)`, and return the surfaced [`RuntimeError`].
    pub fn abort_suspended_ask_with<E, Err>(
        &mut self,
        env: &mut E,
        ask_err: Err,
        mut on_event: impl FnMut(EpisodeStreamEvent<'_, Obs, QwenChatMlProtocol>),
    ) -> RuntimeError
    where
        E: EpistemicDomainEnv<QwenChatMlProtocol, Observation = Obs> + ?Sized,
        Err: Into<BoxedEnvError>,
    {
        let boxed: BoxedEnvError = ask_err.into();
        let EpisodePhase::SuspendedAsk {
            turn_index,
            ui_turn_index,
            widget,
            completed,
        } = &self.phase
        else {
            return RuntimeError::DomainEnv(boxed);
        };
        let (turn_idx, ui_turn_idx, widget, completed) = (
            *turn_index,
            *ui_turn_index,
            widget.clone(),
            (**completed).clone(),
        );
        let msg = boxed.to_string();
        let obs = env.execute_action(&completed.action, &mut |_q| Err(msg.clone().into()));
        let surfaced = RuntimeError::ActionRejected {
            message: obs
                .error_message()
                .unwrap_or("Interactive prompt failed without operator reply")
                .to_string(),
            cause: Some(boxed),
        };
        self.events.push(SessionEvent {
            mode: completed.mode,
            route: completed.route,
            thinking: completed.thinking,
            plan: completed.plan,
            payload: completed.payload,
            action: completed.action,
            observation: obs,
            ask_widget: Some(widget),
        });
        on_event(EpisodeStreamEvent::TurnExecuted {
            turn_index: turn_idx,
            ui_turn_index: ui_turn_idx,
            event: self.events.last().expect("pushed above"),
            observation_span: None,
        });
        self.phase = EpisodePhase::Finished {
            completion: RunCompletionState::Errored,
        };
        surfaced
    }

    #[must_use]
    pub fn summarize_current_outcome<E, W, Err>(
        &self,
        env: &E,
        worker: &W,
        completion: RunCompletionState,
        error: Option<&Err>,
    ) -> SessionSummaryReceipt
    where
        E: EpistemicDomainEnv<QwenChatMlProtocol, Observation = Obs> + ?Sized,
        W: WorkerTransport + ?Sized,
        Err: AsRef<dyn std::error::Error + 'static> + ?Sized,
    {
        let mut receipt = self.build_receipt(env, worker, completion);
        attach_session_error(&mut receipt, error);
        receipt
    }

    pub fn turn_replay_spans(
        &self,
        bank_policy: &BankResolutionPolicy,
    ) -> Result<Vec<[EpisodeWireSpan; 5]>> {
        self.events
            .iter()
            .enumerate()
            .map(|(idx, ev)| {
                let turn_index = checked_ui_turn_index(self.config.base_ui_turn_index, idx)?;
                let records = self.spans.iter().filter_map(|span| {
                    if let EpisodeSpanKind::AssistantRelaySpan { turn_index: index, phase, span_index } = span.kind {
                        (index == turn_index).then(|| portia_core::relay::PenSpanRecord {
                            thinking_budget_forced: span.thinking_budget_forced,
                            step_index: span_index, phase, pen: span.pen, producer_bank: span.producer_bank,
                            consumer_bank: span.resolved_bank, text: span.text.clone(), token_ids: span.token_ids.clone(),
                        })
                    } else {
                        None
                    }
                }).collect::<Vec<_>>();
                crate::wire::fold_recorded_turn(AssistantTurnView::Active, turn_index, ev.mode, &records, bank_policy)
            })
            .collect()
    }
}

/// Synchronous batch/interactive helper driving [`EpisodeMachine`] to completion.
pub fn drive_episode_with_worker<E, W>(
    env: &mut E,
    worker: &mut W,
    user_prompt: &str,
    config: EpisodeConfig,
    cancel_requested: Option<&AtomicBool>,
    mut ask_handler: impl FnMut(&AskWidgetKind, &str) -> Result<portia_core::SessionInterruptReply>,
    mut on_event: impl FnMut(EpisodeStreamEvent<'_, E::Observation, QwenChatMlProtocol>),
) -> Result<EpisodeRunOutput<E::Observation>>
where
    E: EpistemicDomainEnv<QwenChatMlProtocol> + ?Sized,
    W: WorkerTransport + ?Sized,
{
    let mut machine = EpisodeMachine::new(user_prompt, config);
    loop {
        match machine.poll_step_with(env, worker, cancel_requested, &mut on_event)? {
            EpisodeYield::AwaitingAsk {
                widget,
                ask_payload,
                ..
            } => {
                let reply = match ask_handler(&widget, &ask_payload) {
                    Ok(r) => r,
                    Err(ask_err) => {
                        return Err(machine.abort_suspended_ask_with(env, ask_err, &mut on_event));
                    }
                };
                machine.resume_ask_reply_with(env, worker, &reply, &mut on_event)?;
            }
            EpisodeYield::Finished { receipt } => return Ok((machine.events, *receipt, machine.spans)),
        }
    }
}
