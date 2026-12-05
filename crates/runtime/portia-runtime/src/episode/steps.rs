//! Internal prefill & turn-execution transitions for [`super::EpisodeMachine<Obs, QwenChatMlProtocol>`].

use super::cycle::{
    summarize_session_outcome, RunCompletionState, SessionEvent, SessionRunError,
    SessionSummaryReceipt,
};
use super::relay_driver::record_relay_turn;
use super::types::{EpisodeStreamEvent, EpisodeYield, SessionResetPolicy};
use super::{EpisodeMachine, EpisodePhase};
use crate::env::{
    AskChitchatPolicy, AskWidgetKind, CachedTurnGrammar, EpisodeObservation, EpistemicDomainEnv,
    TurnStepDisposition,
};
use crate::error::{Result, RuntimeError};
use crate::stdio_client::WorkerTransport;
use crate::wire::{partition_task_prompt_prefill_spans, EpisodeSpanKind, EpisodeWireSpan};
use portia_core::relay::protocol::QwenChatMlProtocol;
use portia_core::{CartridgeBank, KvPrefillDisposition, Mode, PenOwner, PrefillSegmentKind};
use std::sync::atomic::{AtomicBool, Ordering};

/// Owns the isolated recurrent state until a complete settled turn is resident.
pub(super) struct PreTurnSnapshot<'a, W: WorkerTransport + ?Sized> {
    worker: &'a mut W,
    slots: Option<(String, String)>,
}

impl<'a, W: WorkerTransport + ?Sized> PreTurnSnapshot<'a, W> {
    pub(super) fn new(worker: &'a mut W) -> Self {
        Self {
            worker,
            slots: None,
        }
    }

    pub(super) fn worker(&mut self) -> &mut W {
        self.worker
    }

    pub(super) fn begin(&mut self, turn_index: usize) -> Result<()> {
        if self.slots.is_some() {
            return Err(RuntimeError::invalid_transition(
                "previous turn snapshot is still armed",
            ));
        }
        let active = self.worker.active_kv_slot_id().to_owned();
        let snapshot = format!("{active}.__pre_turn_{turn_index}_{}", uuid::Uuid::new_v4());
        let cloned = self.worker.clone_kv_slot(&active, &snapshot).inspect_err(|_| {
            // A lost acknowledgment can leave the worker holding a completed clone.
            let _ = self.worker.drop_kv_slot(&snapshot);
        })?;
        if !cloned {
            return Err(RuntimeError::invalid_transition(format!(
                "cannot snapshot absent KV slot {active}"
            )));
        }
        self.slots = Some((active, snapshot));
        Ok(())
    }

    fn restore(&mut self) -> Result<()> {
        let (active, snapshot) = self
            .slots
            .as_ref()
            .ok_or_else(|| RuntimeError::invalid_transition("missing pre-turn snapshot"))?;
        let restored = match self.worker.clone_kv_slot(snapshot, active) {
            Err(RuntimeError::SlotPoisoned { .. }) if self.worker.active_kv_slot_id() == active => {
                // The physical worker refuses to overwrite a poisoned destination.
                // Reset only this active slot; the pre-turn clone owns independent tensors.
                self.worker.reset_session()?;
                self.worker.clone_kv_slot(snapshot, active)?
            }
            outcome => outcome?,
        };
        if !restored {
            return Err(RuntimeError::invalid_transition(format!(
                "cannot restore absent KV snapshot {snapshot}"
            )));
        }
        Ok(())
    }

    fn release(&mut self) -> Result<()> {
        if let Some((_, snapshot)) = &self.slots {
            if !self.worker.drop_kv_slot(snapshot)? {
                return Err(RuntimeError::invalid_transition(format!(
                    "cannot release absent KV snapshot {snapshot}"
                )));
            }
            self.slots = None;
        }
        Ok(())
    }

    pub(super) fn rollback(&mut self) -> Result<()> {
        if self.slots.is_some() {
            self.restore()?;
            self.release()?;
        }
        Ok(())
    }

    pub(super) fn check_cancelled(
        &mut self,
        cancellation: Option<(&AtomicBool, usize)>,
    ) -> Result<()> {
        if let Some((_, tokens_generated)) = cancellation.filter(|(flag, _)| flag.load(Ordering::SeqCst)) {
            self.rollback()?;
            return Err(SessionRunError::Cancelled {
                tokens_generated,
                phase_at_cancel: "TurnComplete".into(),
            }.into());
        }
        Ok(())
    }

    pub(super) fn settle(
        &mut self,
        turn_index: usize,
        mode: Mode,
        records: &[portia_core::relay::PenSpanRecord],
        cancellation: Option<(&AtomicBool, usize)>,
    ) -> Result<[EpisodeWireSpan; 5]> {
        let policy = self.worker.bank_resolution_policy();
        let mut settled =
            crate::wire::fold_settled_turn_from_recorded_spans(turn_index, mode, records, &policy)?;
        self.restore()?;
        let append = KvPrefillDisposition::AppendIntraTurnKv;
        crate::stdio_client::with_frontier_active(self.worker, |worker| -> Result<()> {
            settled[0].token_ids = worker
                .prefill_untraced(
                    CartridgeBank::Base,
                    PenOwner::HarnessPen,
                    settled[0].to_wire_chunk(),
                    append,
                )?
                .token_ids;
            if settled[0].token_ids.is_empty() {
                return Err(RuntimeError::invalid_transition(
                    "settled turn opener lacks acknowledged token IDs",
                ));
            }
            crate::wire::replay_wire_spans_into_worker(worker, &settled[1..], append)
        })?;
        self.check_cancelled(cancellation)?;
        self.release()?;
        Ok(settled)
    }
}

impl<W: WorkerTransport + ?Sized> Drop for PreTurnSnapshot<'_, W> {
    fn drop(&mut self) {
        if self.slots.is_some() {
            let _ = self.restore();
            let _ = self.release();
        }
    }
}

impl<Obs: EpisodeObservation> EpisodeMachine<Obs, QwenChatMlProtocol> {
    pub(super) fn prefill_task_open<E, W>(
        &mut self,
        env: &mut E,
        worker: &mut W,
        user_prompt: &str,
        on_event: &mut impl FnMut(EpisodeStreamEvent<'_, Obs, QwenChatMlProtocol>),
    ) -> Result<()>
    where
        E: EpistemicDomainEnv<QwenChatMlProtocol, Observation = Obs> + ?Sized,
        W: WorkerTransport + ?Sized,
    {
        match self.config.reset_policy {
            SessionResetPolicy::ResetModelAndEnvSession => {
                worker.reset_session()?;
                self.kv_has_tool_obs = false;
                env.begin_new_task();
                env.reset_epistemic_session();
            }
            SessionResetPolicy::ResetKvPreserveDbSession => {
                worker.reset_session()?;
                self.kv_has_tool_obs = false;
                env.begin_new_task();
            }
            SessionResetPolicy::PreserveWarmSessionKv => {
                worker.reset_task_state()?;
                env.begin_new_task();
            }
        }
        self.cycles.new_input();
        self.state_version_before = Some(env.state_version());
        let policy = worker.bank_resolution_policy();
        let socket = env.sql_session_socket();
        let planned = partition_task_prompt_prefill_spans(
            user_prompt,
            self.config.reset_policy.initial_kv_disposition(),
            &policy,
            socket,
        );
        let span_start = self.spans.len();
        crate::stdio_client::with_frontier_active(worker, |worker| -> Result<()> {
            for seg in planned {
                let kind = seg.kind(self.config.base_ui_turn_index);
                let out = worker.prefill(
                    seg.resolved_bank,
                    PenOwner::HarnessPen,
                    seg.chunk,
                    seg.kv_disposition,
                    &self.config.capture,
                )?;
                self.record_shared_prefill(EpisodeWireSpan {
                    thinking_budget_forced: false,
                    kind,
                    pen: PenOwner::HarnessPen,
                    requested_bank: seg.requested_bank,
                    resolved_bank: seg.resolved_bank,
                    producer_bank: None,
                    inferred_mode: None,
                    text: seg.text,
                    token_ids: out.token_ids,
                    captured_layers: out.captured_layers,
                    captured_sites: out.captured_sites,
                })?;
            }
            Ok(())
        })?;
        on_event(EpisodeStreamEvent::UserPromptPrefilled {
            ui_turn_index: self.config.base_ui_turn_index,
            spans: &self.spans[span_start..],
        });
        Ok(())
    }

    pub(super) fn step_one_turn<E, W>(
        &mut self,
        env: &mut E,
        worker: &mut W,
        turn_idx: usize,
        cancel_requested: Option<&AtomicBool>,
        on_event: &mut impl FnMut(EpisodeStreamEvent<'_, Obs, QwenChatMlProtocol>),
    ) -> Result<Option<EpisodeYield<QwenChatMlProtocol>>>
    where
        E: EpistemicDomainEnv<QwenChatMlProtocol, Observation = Obs> + ?Sized,
        W: WorkerTransport + ?Sized,
    {
        if cancel_requested.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
            self.phase = EpisodePhase::Finished {
                completion: RunCompletionState::Errored,
            };
            return Err(SessionRunError::Cancelled {
                tokens_generated: 0,
                phase_at_cancel: format!("TurnOpen({turn_idx})"),
            }
            .into());
        }
        let ui_turn_idx = super::checked_ui_turn_index(self.config.base_ui_turn_index, turn_idx)?;
        on_event(EpisodeStreamEvent::TurnStarted {
            turn_index: turn_idx,
            ui_turn_index: ui_turn_idx,
        });
        let grammar = CachedTurnGrammar::new(env)?;
        let mut snapshot = PreTurnSnapshot::new(worker);
        snapshot.begin(ui_turn_idx)?;
        let first_relay_span = self.spans.len();
        let active_forced_mode = self
            .forced_mode
            .as_ref()
            .filter(|forced| forced.ui_turn_index == ui_turn_idx);
        let (completed, tokens_generated) = match record_relay_turn(
            snapshot.worker(),
            ui_turn_idx,
            self.config.decode_policy,
            &grammar,
            &self.config.capture,
            active_forced_mode,
            cancel_requested,
            &mut self.spans,
            |ev| {
                on_event(EpisodeStreamEvent::RelayEvent {
                    turn_index: turn_idx,
                    ui_turn_index: ui_turn_idx,
                    event: ev,
                })
            },
        ) {
            Ok(turn) => turn,
            Err(err) => {
                self.phase = EpisodePhase::Finished {
                    completion: RunCompletionState::Errored,
                };
                snapshot.rollback()?;
                return Err(err);
            }
        };
        on_event(EpisodeStreamEvent::TurnGenerated {
            turn_index: turn_idx,
            ui_turn_index: ui_turn_idx,
            completed: &completed,
            spans: &self.spans[first_relay_span..],
        });
        let cancellation = cancel_requested.map(|flag| (flag, tokens_generated));
        snapshot.check_cancelled(cancellation)?;
        if let Err(cycle_err) = self.cycles.observe(
            completed.mode,
            &completed.payload,
            env.state_version(),
            env.write_confirm_state(),
            turn_idx,
        ) {
            self.phase = EpisodePhase::Finished {
                completion: RunCompletionState::Errored,
            };
            snapshot.rollback()?;
            return Err(cycle_err.into());
        }

        let settled = snapshot.settle(ui_turn_idx, completed.mode, &completed.spans, cancellation)?;
        let settled_start = self.settled_spans.len();
        self.settled_spans.extend(settled);
        on_event(EpisodeStreamEvent::TurnSettled {
            turn_index: turn_idx,
            ui_turn_index: ui_turn_idx,
            settled_spans: &self.settled_spans[settled_start..],
        });
        drop(snapshot);
        let disp = env.classify_step_disposition(completed.mode, &completed.payload);
        let suspend_widget = match (&disp, self.config.ask_chitchat_policy) {
            (TurnStepDisposition::SuspendForAsk { widget, .. }, _) => Some(widget.clone()),
            (TurnStepDisposition::YieldToPrompt, AskChitchatPolicy::AlwaysSuspendAsk)
                if completed.mode == Mode::Ask =>
            {
                Some(AskWidgetKind::ConversationalClarify)
            }
            (TurnStepDisposition::AutoContinueDb, _)
            | (TurnStepDisposition::YieldToPrompt, AskChitchatPolicy::YieldChitchatToPrompt)
            | (TurnStepDisposition::YieldToPrompt, AskChitchatPolicy::AlwaysSuspendAsk) => None,
        };
        if let Some(widget) = suspend_widget {
            let (plan, ask_payload) = (completed.plan.clone(), completed.payload.clone());
            let boxed = Box::new(completed);
            self.phase = EpisodePhase::SuspendedAsk {
                turn_index: turn_idx,
                ui_turn_index: ui_turn_idx,
                widget: widget.clone(),
                completed: boxed.clone(),
            };
            return Ok(Some(EpisodeYield::AwaitingAsk {
                turn_index: turn_idx,
                ui_turn_index: ui_turn_idx,
                plan,
                ask_payload,
                widget,
                completed_turn: boxed,
                spans_so_far: self.spans.clone(),
            }));
        }

        let (obs, ask_widget, prefill_obs) = match disp {
            TurnStepDisposition::AutoContinueDb | TurnStepDisposition::SuspendForAsk { .. } => (
                env.execute_action(&completed.action, &mut |_q| {
                    Err("unexpected Ask callback".into())
                }),
                None,
                true,
            ),
            TurnStepDisposition::YieldToPrompt if completed.mode == Mode::Ask => (
                env.chitchat_ask_observation(ui_turn_idx),
                Some(AskWidgetKind::ConversationalClarify),
                false,
            ),
            TurnStepDisposition::YieldToPrompt => (
                env.execute_action(&completed.action, &mut |_q| {
                    Err("unexpected Ask callback".into())
                }),
                None,
                false,
            ),
        };
        if let Err(err) = super::validate_action_observation(&completed, &obs, None, ui_turn_idx) {
            self.phase = EpisodePhase::Finished {
                completion: RunCompletionState::Errored,
            };
            return Err(err);
        }
        if completed.mode == Mode::Write && obs.write_committed() {
            self.cycles.allow_post_write_verification_reads();
        }
        let prefill_res = if prefill_obs {
            Some(self.prefill_tool_observation(worker, ui_turn_idx, completed.route, &obs))
        } else {
            None
        };
        let obs_span_recorded = matches!(prefill_res, Some(Ok(())));
        let resolved_action = if let Some(resolved_payload) = obs.resolved_result_payload() {
            use portia_core::relay::TypedTurnAction;
            let preserved_source = match &completed.action {
                TypedTurnAction::SubmitResult { row_source, .. } => *row_source,
                TypedTurnAction::ProbeSchema { .. } | TypedTurnAction::ReadQuery { .. }
                | TypedTurnAction::AskUser { .. } | TypedTurnAction::WriteMutation { .. }
                | TypedTurnAction::AbstainTask { .. } => portia_core::ResultRowSource::ExplicitRows,
            };
            portia_core::relay::TypedTurnAction::SubmitResult {
                payload: resolved_payload,
                row_source: preserved_source,
            }
        } else {
            completed.action
        };
        self.events.push(SessionEvent {
            mode: completed.mode,
            route: completed.route,
            thinking: completed.thinking,
            plan: completed.plan,
            payload: completed.payload,
            action: resolved_action,
            observation: obs.clone(),
            ask_widget,
        });
        on_event(EpisodeStreamEvent::TurnExecuted {
            turn_index: turn_idx,
            ui_turn_index: ui_turn_idx,
            event: self.events.last().expect("pushed above"),
            observation_span: self.spans.last().filter(|_| obs_span_recorded),
        });
        if let Some(Err(prefill_err)) = prefill_res {
            self.phase = EpisodePhase::Finished {
                completion: RunCompletionState::Errored,
            };
            return Err(prefill_err);
        }
        if completed.mode == Mode::Result && !obs.is_ok() {
            self.phase = EpisodePhase::Finished {
                completion: RunCompletionState::Errored,
            };
            return Err(RuntimeError::action_rejected(
                obs.error_message()
                    .unwrap_or("[MODE: Result] verification failed"),
            ));
        }
        if !prefill_obs {
            self.phase = EpisodePhase::Finished {
                completion: RunCompletionState::Clean,
            };
            return Ok(Some(EpisodeYield::Finished {
                receipt: Box::new(self.build_receipt(env, worker, RunCompletionState::Clean)),
            }));
        }
        self.phase = EpisodePhase::ReadyForTurn {
            turn_index: turn_idx + 1,
        };
        Ok(None)
    }

    pub(super) fn prefill_tool_observation<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        ui_turn_index: usize,
        route: portia_core::RouteTag,
        obs: &Obs,
    ) -> Result<()> {
        let obs_chunk = obs.format_wire_chunk().map_err(RuntimeError::DomainEnv)?;
        let text = obs_chunk.as_str().to_string();
        let req = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
        let res = worker.bank_resolution_policy().resolve(req);
        let out = crate::stdio_client::with_frontier_active(worker, |worker| {
            worker.prefill(
                res,
                PenOwner::HarnessPen,
                obs_chunk.into_normalized(),
                KvPrefillDisposition::AppendIntraTurnKv,
                &self.config.capture,
            )
        })?;
        self.record_shared_prefill(EpisodeWireSpan {
            thinking_budget_forced: false,
            kind: EpisodeSpanKind::ToolObservation {
                turn_index: ui_turn_index,
                event_id: obs.event_id().to_string(),
                route,
            },
            pen: PenOwner::HarnessPen,
            requested_bank: req,
            resolved_bank: res,
            producer_bank: None,
            inferred_mode: Some(obs.mode()),
            text,
            token_ids: out.token_ids,
            captured_layers: out.captured_layers,
            captured_sites: out.captured_sites,
        })?;
        self.kv_has_tool_obs = true;
        Ok(())
    }

    pub(super) fn build_receipt<E, W>(
        &self,
        env: &E,
        worker: &W,
        completion: RunCompletionState,
    ) -> SessionSummaryReceipt
    where
        E: EpistemicDomainEnv<QwenChatMlProtocol, Observation = Obs> + ?Sized,
        W: WorkerTransport + ?Sized,
    {
        let before = self.state_version_before.unwrap_or_else(|| env.state_version());
        let mut receipt =
            summarize_session_outcome(&self.events, completion, before, env.state_version());
        receipt.provenance = worker.provenance();
        receipt
    }
}
