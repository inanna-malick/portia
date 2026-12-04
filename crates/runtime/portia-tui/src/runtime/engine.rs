//! Internal [`portia_runtime::EpisodeMachine`] driver with live [`TwoPaneTuiState`] streaming
//! and JSONL `trace_record` telemetry (`"task_start"`, `"turn"`, `"diagnostic"`, `"task_end"`).

use super::runner::SessionEvent;
use crate::state::{InteractionItem, TwoPaneTuiState};
use anyhow::Result;
use portia_core::Mode;
use portia_rpc::session_driver::{drive_sql_session, SqlSessionUpdate};
use portia_runtime::{
    AskWidgetKind, EpisodeStreamEvent, EpistemicDomainEnv, SessionSummaryReceipt,
    StdioQwenWorkerClient, WarmKvSessionState,
};
use portia_sql::DriverObservation;
use std::sync::atomic::AtomicBool;

fn compute_base_tui_turn_index(tui_state: Option<&TwoPaneTuiState>) -> usize {
    tui_state.map_or(0, |tui| {
        tui.interactions
            .iter()
            .filter_map(|item| match item {
                InteractionItem::UserPrompt { turn_index, .. }
                | InteractionItem::AssistantTurn { turn_index, .. }
                | InteractionItem::Observation { turn_index, .. } => Some(*turn_index + 1),
                InteractionItem::HarnessNote { .. } => None,
            })
            .max()
            .unwrap_or(0)
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_epistemic_env_turn_sequence_with_hooks<E>(
    env: &mut E,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    kv: &mut WarmKvSessionState,
    cancel_requested: Option<&AtomicBool>,
    mut tui_state: Option<&mut TwoPaneTuiState>,
    transcript_events: &mut Vec<SessionEvent>,
    ask_callback: impl FnMut(AskWidgetKind, &str) -> Result<portia_core::SessionInterruptReply>,
    mut on_tui_frame: impl FnMut(&TwoPaneTuiState),
    mut on_turn_tui_sync: impl FnMut(&E, Mode, &DriverObservation, &mut TwoPaneTuiState),
) -> Result<SessionSummaryReceipt>
where
    E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized,
{
    let base = compute_base_tui_turn_index(tui_state.as_deref());
    let headless = tui_state.is_none();
    kv.bind_socket(env.sql_session_socket());
    if !kv.is_warm() {
        if let Some(tui) = tui_state.as_deref_mut() {
            tui.reset_kv_window_tracking();
        }
    }
    let outcome = drive_sql_session(
        env,
        worker,
        user_prompt,
        max_turns,
        kv,
        cancel_requested,
        base,
        transcript_events,
        ask_callback,
        headless,
        |update| {
            let Some(tui) = tui_state.as_deref_mut() else {
                return;
            };
            match update {
                SqlSessionUpdate::AfterExecution(env, event) => {
                    on_turn_tui_sync(env, event.mode, &event.observation, tui)
                }
                SqlSessionUpdate::Stream(ev) => match ev {
                    EpisodeStreamEvent::UserPromptPrefilled {
                        ui_turn_index,
                        spans,
                    } => {
                        let segs = spans
                            .iter()
                            .map(|s| (s.resolved_bank, s.text.clone(), s.token_ids.clone()))
                            .collect();
                        tui.record_user_prompt_segments(
                            ui_turn_index,
                            "",
                            user_prompt.trim(),
                            segs,
                        );
                        on_tui_frame(tui);
                    }
                    EpisodeStreamEvent::TurnStarted { ui_turn_index, .. } => {
                        tui.begin_streaming_assistant_turn(ui_turn_index);
                    }
                    EpisodeStreamEvent::RelayEvent {
                        ui_turn_index,
                        event,
                        ..
                    } => {
                        tui.apply_relay_stream_event(ui_turn_index, event);
                        on_tui_frame(tui);
                    }
                    EpisodeStreamEvent::TurnGenerated {
                        ui_turn_index,
                        completed,
                        ..
                    } => {
                        tui.finalize_streaming_assistant_turn(ui_turn_index, completed);
                        on_tui_frame(tui);
                    }
                    EpisodeStreamEvent::TurnSettled { .. } => {}
                    EpisodeStreamEvent::TurnExecuted {
                        ui_turn_index,
                        event,
                        observation_span,
                        ..
                    } => {
                        if let portia_core::relay::TypedTurnAction::SubmitResult {
                            payload, ..
                        } = &event.action
                        {
                            for item in tui.interactions.iter_mut().rev() {
                                if let InteractionItem::AssistantTurn {
                                    turn_index: item_turn,
                                    mode: Mode::Result,
                                    result,
                                    ..
                                } = item
                                {
                                    if *item_turn == ui_turn_index {
                                        *result = Some(payload.clone());
                                        break;
                                    }
                                }
                            }
                        }
                        if let Some(obs_span) = observation_span {
                            tui.record_observation_with_bank(
                                ui_turn_index,
                                event.route,
                                &event.observation,
                                obs_span.resolved_bank,
                                &obs_span.text,
                                obs_span.token_ids.clone(),
                            );
                        } else {
                            tui.interactions.push(InteractionItem::Observation {
                                turn_index: ui_turn_index,
                                observation: event.observation.clone(),
                            });
                        }
                        on_tui_frame(tui);
                    }
                },
            }
        },
    );
    if !kv.is_warm() {
        if let Some(tui) = tui_state {
            tui.rollback_streaming_turn();
            on_tui_frame(tui);
        }
    }
    outcome
}
