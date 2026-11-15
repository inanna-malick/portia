//! Non-blocking, resumable OODA SQL coroutine engine for `ManagedSqlSubagent`.
//!
//! Steps Qwen + `RelayMachine` + `LiveSqliteDailyDriver` across `PROBE -> READ -> ASK -> WRITE -> RESULT`,
//! suspending immediately on `[MODE: ASK]` without touching `stdin`, resuming (or `Esc`-cancelling)
//! from the exact warm KV/DeltaNet state, and autocommitting approved `WRITE` statements durably to
//! SQLite with zero outer-session transaction locks.

use super::gui_form::{
    resolve_idle_task_input, resolve_suspended_ask_input, SuspendedAskResolution,
};
use super::subagent::ManagedSqlSubagent;
use super::types::{
    McpTurnCycleDetector, MessageSubagentArgs, PendingOodaTask, SubagentRunState,
    SuspendedAskState,
};
use crate::driver::EpistemicDomainEnv;
use crate::tui::InteractionItem;
use crate::worker::SessionEvent;
use anyhow::{bail, Result};
use portia_core::{GrammarCartridgeSpec, Mode, PayloadGrammarAutomaton};
use serde_json::Value;
use std::collections::BTreeMap;

struct CachedMcpTurnGrammar {
    legal_modes: portia_core::LegalModeSet,
    specs_by_mode: BTreeMap<Mode, GrammarCartridgeSpec>,
}

impl CachedMcpTurnGrammar {
    fn new(env: &dyn EpistemicDomainEnv) -> Result<Self> {
        let legal_modes = env.legal_modes()?;
        let mut specs_by_mode = BTreeMap::new();
        for &mode in legal_modes.as_slice() {
            specs_by_mode.insert(mode, env.payload_grammar_spec(mode)?);
        }
        Ok(Self {
            legal_modes,
            specs_by_mode,
        })
    }
}

impl PayloadGrammarAutomaton for CachedMcpTurnGrammar {
    fn legal_modes(&self) -> Vec<Mode> {
        self.legal_modes.as_slice().to_vec()
    }

    fn grammar_cartridge_spec(&self, mode: Mode) -> GrammarCartridgeSpec {
        self.specs_by_mode
            .get(&mode)
            .cloned()
            .unwrap_or_else(|| portia_sql::sealed_mode_empty_payload_spec(mode))
    }
}

impl ManagedSqlSubagent {
    /// Drive a new task (`Idle`) or resolve a paused `[MODE: ASK]` `gui_form` (`AwaitingAskReply`).
    pub fn send_message(&mut self, args: MessageSubagentArgs) -> Result<Value> {
        let state = std::mem::take(&mut self.state);
        match state {
            SubagentRunState::Idle => {
                let start = resolve_idle_task_input(self.agent_id.as_str(), &args)?;
                self.begin_new_ooda_task(&start.prompt, start.max_turns)
            }
            SubagentRunState::AwaitingAskReply(suspended) => {
                match resolve_suspended_ask_input(&suspended, &args) {
                    Ok(SuspendedAskResolution::CancelTurn) => {
                        self.cancel_suspended_ask_task(suspended)
                    }
                    Ok(SuspendedAskResolution::SubmitWireReply(wire_reply)) => {
                        self.resume_suspended_ask_task(suspended, &wire_reply, args.max_turns)
                    }
                    Err(validation_err) => {
                        self.state = SubagentRunState::AwaitingAskReply(suspended);
                        Err(validation_err)
                    }
                }
            }
        }
    }

    fn begin_new_ooda_task(
        &mut self,
        user_prompt: &str,
        max_turns_override: Option<usize>,
    ) -> Result<Value> {
        let max_turns = max_turns_override.unwrap_or(self.default_max_turns).max(1);
        let db_version_before = self.driver.db_version();
        let reset_kv = self.needs_session_reset;

        self.driver.begin_new_task();
        if !reset_kv {
            self.worker.begin_task()?;
        }
        self.driver.sync_worker_context(&mut self.worker)?;
        if reset_kv {
            self.driver.reset_epistemic_session();
            self.worker.reset_session()?;
            self.clear_kv_tracking();
        }

        let base_tui_turn_idx = self.next_interaction_turn_index();
        self.driver.on_tui_session_open(&mut self.tui_state);
        let mut task_mounted_banks = Vec::new();
        self.prefill_user_prompt_spans(
            base_tui_turn_idx,
            user_prompt,
            reset_kv,
            &mut task_mounted_banks,
        )?;
        self.needs_session_reset = false;
        self.task_count += 1;

        let task = PendingOodaTask {
            user_prompt: user_prompt.to_string(),
            max_turns,
            base_tui_turn_idx,
            next_turn_idx: 0,
            db_version_before,
            cycles: McpTurnCycleDetector::default(),
            task_events: Vec::new(),
            task_mounted_banks,
        };
        self.drive_ooda_task_loop(task)
    }

    fn resume_suspended_ask_task(
        &mut self,
        mut suspended: Box<SuspendedAskState>,
        wire_reply: &str,
        max_turns_override: Option<usize>,
    ) -> Result<Value> {
        let obs = self
            .driver
            .execute_typed_action(&suspended.pending_ask_turn.action, |_| {
                Ok(wire_reply.to_string())
            });
        if !obs.ok {
            let err_msg = obs
                .error
                .unwrap_or_else(|| "invalid [MODE: ASK] reply".to_string());
            self.state = SubagentRunState::AwaitingAskReply(suspended);
            bail!("{err_msg}");
        }

        self.driver
            .on_tui_turn_completed(Mode::Ask, &obs, &mut self.tui_state);
        self.tui_state.interactions.push(InteractionItem::Observation {
            turn_index: suspended.tui_turn_idx,
            observation: obs.clone(),
        });
        suspended.task.task_events.push(SessionEvent {
            mode: Mode::Ask,
            route: suspended.pending_ask_turn.route,
            plan: suspended.pending_ask_turn.plan.clone(),
            payload: suspended.pending_ask_turn.payload.clone(),
            action: suspended.pending_ask_turn.action.clone(),
            observation: obs.clone(),
            ask_interaction_mode: Some(suspended.interaction_mode.clone()),
        });
        suspended.task.cycles.new_input();
        if let Err(err) = self.prefill_tool_obs_span(
            suspended.tui_turn_idx,
            suspended.pending_ask_turn.route,
            &obs,
            &mut suspended.task.task_mounted_banks,
        ) {
            return self.abort_failed_task(err);
        }
        suspended.task.next_turn_idx += 1;
        if let Some(override_turns) = max_turns_override {
            suspended.task.max_turns = suspended
                .task
                .max_turns
                .max(suspended.task.next_turn_idx + override_turns.max(1));
        }
        self.drive_ooda_task_loop(suspended.task)
    }

    fn drive_ooda_task_loop(&mut self, mut task: PendingOodaTask) -> Result<Value> {
        while task.next_turn_idx < task.max_turns {
            let turn_idx = task.next_turn_idx;
            let tui_turn_idx = task.base_tui_turn_idx + turn_idx;
            let turn_grammar = match CachedMcpTurnGrammar::new(&self.driver) {
                Ok(g) => g,
                Err(err) => return self.abort_failed_task(err),
            };
            let _ = self.worker.take_captured_pre_mlp_trace();
            let completed = match self
                .worker
                .generate_turn_streaming_with_grammar(512, &turn_grammar, |_| {})
            {
                Ok(c) => c,
                Err(err) => return self.abort_failed_task(err),
            };
            let turn_norms = self.drain_captured_l2_norms();
            self.record_assistant_turn_spans(
                tui_turn_idx,
                &completed,
                &turn_norms,
                &mut task.task_mounted_banks,
            );

            if let Err(cycle_err) = task.cycles.observe(
                completed.mode,
                &completed.payload,
                self.driver.db_version(),
                self.driver.steward_auth(),
                turn_idx,
            ) {
                return self.abort_failed_task(anyhow::Error::new(cycle_err));
            }

            match completed.mode {
                Mode::Ask => {
                    return Ok(self.suspend_on_ask_turn(task, completed, tui_turn_idx));
                }
                Mode::Probe | Mode::Read | Mode::Write => {
                    let obs = self
                        .driver
                        .execute_typed_action(&completed.action, |_| bail!("unexpected ask"));
                    self.driver
                        .on_tui_turn_completed(completed.mode, &obs, &mut self.tui_state);
                    self.tui_state.interactions.push(InteractionItem::Observation {
                        turn_index: tui_turn_idx,
                        observation: obs.clone(),
                    });
                    if completed.mode == Mode::Write && obs.ok && obs.rows_affected > 0 {
                        task.cycles.allow_post_write_verification_reads();
                    }
                    task.task_events.push(SessionEvent {
                        mode: completed.mode,
                        route: completed.route,
                        plan: completed.plan.clone(),
                        payload: completed.payload.clone(),
                        action: completed.action.clone(),
                        observation: obs.clone(),
                        ask_interaction_mode: None,
                    });
                    if let Err(err) = self.prefill_tool_obs_span(
                        tui_turn_idx,
                        completed.route,
                        &obs,
                        &mut task.task_mounted_banks,
                    ) {
                        return self.abort_failed_task(err);
                    }
                    task.next_turn_idx += 1;
                }
                Mode::Result | Mode::Abstain => {
                    let obs = self
                        .driver
                        .execute_typed_action(&completed.action, |_| bail!("unexpected ask"));
                    self.driver
                        .on_tui_turn_completed(completed.mode, &obs, &mut self.tui_state);
                    self.tui_state.interactions.push(InteractionItem::Observation {
                        turn_index: tui_turn_idx,
                        observation: obs.clone(),
                    });
                    task.task_events.push(SessionEvent {
                        mode: completed.mode,
                        route: completed.route,
                        plan: completed.plan.clone(),
                        payload: completed.payload.clone(),
                        action: completed.action.clone(),
                        observation: obs.clone(),
                        ask_interaction_mode: None,
                    });
                    if !obs.ok {
                        let msg = obs
                            .error
                            .unwrap_or_else(|| "terminal verification failed".to_string());
                        return self.abort_failed_task(anyhow::anyhow!(msg));
                    }
                    return self.finalize_completed_task(task, false, None);
                }
            }
        }
        self.needs_session_reset = true;
        self.finalize_completed_task(task, false, None)
    }
}
