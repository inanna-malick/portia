//! Session outcome accounting (`SessionEvent<Obs>`, `SessionOutcomeStatus`, `SessionSummaryReceipt`,
//! `SessionRunError`) and epoch-aware duplicate-turn cycle detection (`TurnCycleDetector`).

use crate::env::{AskWidgetKind, EpisodeObservation};
use crate::stdio_client::RuntimeProvenance;
use portia_core::relay::protocol::{InklingTurnAction, QwenChatMlProtocol, WireProtocol};
use portia_core::relay::TypedTurnAction;
use portia_core::{ExoChannel, Mode, WriteConfirmState};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::collections::BTreeMap;

/// Strongly-typed single-turn execution record parameterized over domain observation `Obs` and `P: WireProtocol`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "Obs: Serialize, P::ModeId: Serialize, P::Route: Serialize, P::Action: Serialize",
    deserialize = "Obs: Deserialize<'de>, P::ModeId: serde::de::DeserializeOwned, P::Route: serde::de::DeserializeOwned, P::Action: serde::de::DeserializeOwned"
))]
pub struct SessionEvent<Obs, P: WireProtocol = QwenChatMlProtocol> {
    pub mode: P::ModeId,
    pub route: P::Route,
    pub plan: String,
    pub payload: String,
    pub action: P::Action,
    pub observation: Obs,
    #[serde(
        default,
        rename = "ask_interaction_mode",
        alias = "ask_widget",
        skip_serializing_if = "Option::is_none"
    )]
    pub ask_widget: Option<AskWidgetKind>,
}

/// First-class completion status for a multi-turn Portia episode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionOutcomeStatus {
    Completed,
    Abstained,
    IncompleteTurnLimit,
    FailedAfterChanges,
    FailedNoChanges,
}

impl SessionOutcomeStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Abstained => "abstained",
            Self::IncompleteTurnLimit => "incomplete_turn_limit",
            Self::FailedAfterChanges => "failed_after_changes",
            Self::FailedNoChanges => "failed_no_changes",
        }
    }
}

impl std::fmt::Display for SessionOutcomeStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Explicit completion vs. error witness passed to [`summarize_session_outcome`] (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunCompletionState {
    Clean,
    Errored,
}

/// Compact outcome summary receipt separating final answer and write accounting from the transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSummaryReceipt {
    #[serde(default)]
    pub provenance: RuntimeProvenance,
    pub status: SessionOutcomeStatus,
    pub turns_executed: usize,
    pub writes_attempted: usize,
    pub writes_committed: usize,
    pub final_answer: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub termination_reason: Option<SessionRunError>,
}

/// Typed runtime termination diagnostics (`TokenBudgetExceeded`, `RepeatedTurn`, `Cancelled`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SessionRunError {
    #[error("TokenBudgetExceeded: emitted {tokens_generated}/{token_budget} tokens in {phase_at_exhaustion}")]
    TokenBudgetExceeded {
        tokens_generated: usize,
        token_budget: usize,
        phase_at_exhaustion: String,
        partial_text: String,
    },
    #[error("RepeatedTurn: turn index {repeated_turn} repeats index {first_turn} ({mode:?}) at mutation version {state_version}: {payload}")]
    RepeatedTurn {
        first_turn: usize,
        repeated_turn: usize,
        mode: Mode,
        payload: String,
        state_version: u64,
    },
    #[error("RepeatedExoTurn: turn index {repeated_turn} repeats index {first_turn} ({channel:?}) at mutation version {state_version}: {payload}")]
    RepeatedExoTurn {
        first_turn: usize,
        repeated_turn: usize,
        channel: ExoChannel,
        payload: String,
        state_version: u64,
    },
    #[error("Cancelled: interrupted after {tokens_generated} tokens in {phase_at_cancel}")]
    Cancelled {
        tokens_generated: usize,
        phase_at_cancel: String,
    },
}

/// Mode/channel cycle policy implemented by [`Mode`] (`QwenChatMlProtocol`) and
/// [`ExoChannel`] (`InklingTmlV0Protocol`).
pub trait CycleModePolicy: Copy + Ord + Eq + std::fmt::Debug {
    fn max_occurrences_per_epoch(self) -> usize;
    fn is_verification_read_mode(self) -> bool;
    fn into_repeated_turn_error(
        self,
        first_turn: usize,
        repeated_turn: usize,
        payload: String,
        state_version: u64,
    ) -> SessionRunError;
}

impl CycleModePolicy for Mode {
    fn max_occurrences_per_epoch(self) -> usize {
        match self {
            Self::Read => 2,
            Self::Probe | Self::Write | Self::Ask | Self::Result | Self::Abstain => 1,
        }
    }

    fn is_verification_read_mode(self) -> bool {
        matches!(self, Self::Read)
    }

    fn into_repeated_turn_error(
        self,
        first_turn: usize,
        repeated_turn: usize,
        payload: String,
        state_version: u64,
    ) -> SessionRunError {
        SessionRunError::RepeatedTurn {
            first_turn,
            repeated_turn,
            mode: self,
            payload,
            state_version,
        }
    }
}

impl CycleModePolicy for ExoChannel {
    fn max_occurrences_per_epoch(self) -> usize {
        match self {
            Self::Read | Self::Rg => 2,
            Self::Fork
            | Self::Bash
            | Self::Rewind
            | Self::BroadcastPeer
            | Self::MsgSubagent
            | Self::MsgParent
            | Self::Respond
            | Self::Edit
            | Self::Commit
            | Self::Escalate
            | Self::Fold
            | Self::Python => 1,
        }
    }

    fn is_verification_read_mode(self) -> bool {
        matches!(self, Self::Read | Self::Rg)
    }

    fn into_repeated_turn_error(
        self,
        first_turn: usize,
        repeated_turn: usize,
        payload: String,
        state_version: u64,
    ) -> SessionRunError {
        SessionRunError::RepeatedExoTurn {
            first_turn,
            repeated_turn,
            channel: self,
            payload,
            state_version,
        }
    }
}

/// Epoch-aware cycle detector shared across CLI, REPL/TUI, JSON-RPC coroutine, Nursery, and `Exo` loops.
///
/// Mutating / probing actions fail closed on the first duplicate at the same
/// `(state_version, write_confirm)` epoch (`max_occurrences = 1`), while read-only inspection
/// (`Mode::Read`, `ExoChannel::Read | ExoChannel::Rg`) allows one confirmation re-read
/// (`max_occurrences = 2`) and aborts on a third identical call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnCycleDetector<M: Ord = Mode> {
    epoch: Option<(u64, WriteConfirmState)>,
    seen: BTreeMap<(M, String), (usize, usize)>,
}

impl<M: Ord> Default for TurnCycleDetector<M> {
    fn default() -> Self {
        Self {
            epoch: None,
            seen: BTreeMap::new(),
        }
    }
}

impl<M: Ord> TurnCycleDetector<M> {
    /// Clear seen actions after fresh user/operator input arrives.
    pub fn new_input(&mut self) {
        self.seen.clear();
    }
}

impl<M: CycleModePolicy> TurnCycleDetector<M> {
    /// Allow post-write verification reads (even after an idempotent write where `state_version`
    /// stayed unchanged) while keeping prior mutating entries armed.
    pub fn allow_post_write_verification_reads(&mut self) {
        self.seen
            .retain(|(mode, _), _| !mode.is_verification_read_mode());
    }

    /// Observe `(mode, payload)` at `(version, write_confirm)` on `turn`, failing closed on stuck loops.
    pub fn observe(
        &mut self,
        mode: M,
        payload: &str,
        version: u64,
        write_confirm: WriteConfirmState,
        turn: usize,
    ) -> Result<(), SessionRunError> {
        let current_epoch = (version, write_confirm);
        if self.epoch != Some(current_epoch) {
            self.seen.clear();
            self.epoch = Some(current_epoch);
        }
        let max_occurrences = mode.max_occurrences_per_epoch();
        let key = (mode, payload.trim().to_string());
        if let Some((first_turn, count)) = self.seen.get_mut(&key) {
            if *count >= max_occurrences {
                let first = *first_turn;
                return Err(mode.into_repeated_turn_error(first, turn, key.1, version));
            }
            *count += 1;
            return Ok(());
        }
        self.seen.insert(key, (turn, 1));
        Ok(())
    }
}

impl<M: Copy + Ord + Eq + std::fmt::Debug + 'static> TurnCycleDetector<M> {
    pub(crate) fn allow_post_write_verification_reads_any(&mut self) {
        self.seen.retain(|(mode, _), _| {
            let any_mode: &dyn Any = mode;
            if let Some(m) = any_mode.downcast_ref::<Mode>() {
                !m.is_verification_read_mode()
            } else if let Some(ch) = any_mode.downcast_ref::<ExoChannel>() {
                !ch.is_verification_read_mode()
            } else {
                true
            }
        });
    }

    pub(crate) fn observe_any(
        &mut self,
        mode: M,
        payload: &str,
        version: u64,
        write_confirm: WriteConfirmState,
        turn: usize,
    ) -> Result<(), SessionRunError> {
        let current_epoch = (version, write_confirm);
        if self.epoch != Some(current_epoch) {
            self.seen.clear();
            self.epoch = Some(current_epoch);
        }
        let any_mode: &dyn Any = &mode;
        let max_occurrences = if let Some(m) = any_mode.downcast_ref::<Mode>() {
            m.max_occurrences_per_epoch()
        } else if let Some(ch) = any_mode.downcast_ref::<ExoChannel>() {
            ch.max_occurrences_per_epoch()
        } else {
            1
        };
        let key = (mode, payload.trim().to_string());
        if let Some((first_turn, count)) = self.seen.get_mut(&key) {
            if *count >= max_occurrences {
                let first = *first_turn;
                if let Some(&m) = any_mode.downcast_ref::<Mode>() {
                    return Err(m.into_repeated_turn_error(first, turn, key.1, version));
                }
                if let Some(&ch) = any_mode.downcast_ref::<ExoChannel>() {
                    return Err(ch.into_repeated_turn_error(first, turn, key.1, version));
                }
                return Err(SessionRunError::Cancelled {
                    tokens_generated: 0,
                    phase_at_cancel: format!("RepeatedTurn({mode:?})"),
                });
            }
            *count += 1;
            return Ok(());
        }
        self.seen.insert(key, (turn, 1));
        Ok(())
    }
}

/// Attach a downcast [`SessionRunError`] onto `receipt.termination_reason` when present.
pub fn attach_session_error<E>(receipt: &mut SessionSummaryReceipt, error: Option<&E>)
where
    E: AsRef<dyn std::error::Error + 'static> + ?Sized,
{
    receipt.termination_reason = error.and_then(|err| {
        let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err.as_ref());
        while let Some(e) = cur {
            if let Some(run_err) = e.downcast_ref::<SessionRunError>() {
                return Some(run_err.clone());
            }
            cur = e.source();
        }
        None
    });
}

/// Compute a [`SessionSummaryReceipt`] directly from a typed [`SessionEvent`] slice.
#[must_use]
pub fn summarize_session_outcome<Obs: EpisodeObservation>(
    events: &[SessionEvent<Obs>],
    completion: RunCompletionState,
    state_version_before: u64,
    state_version_after: u64,
) -> SessionSummaryReceipt {
    let turns_executed = events.len();
    let mut writes_attempted = 0usize;
    let mut writes_committed = 0usize;

    for ev in events {
        if ev.mode == Mode::Write {
            writes_attempted += 1;
            if ev.observation.is_ok() && ev.observation.rows_affected() > 0 {
                writes_committed += 1;
            }
        }
    }

    let had_error = matches!(completion, RunCompletionState::Errored);
    let last_event = events.last();
    let is_result = last_event
        .is_some_and(|ev| ev.mode == Mode::Result || ev.observation.is_chat_continuation());
    let is_abstain = last_event.is_some_and(|ev| ev.mode == Mode::Abstain);
    let reached_terminal = is_result || is_abstain;
    let state_mutated = state_version_after > state_version_before;

    let status = if !had_error && is_result {
        SessionOutcomeStatus::Completed
    } else if !had_error && is_abstain {
        SessionOutcomeStatus::Abstained
    } else if (had_error || !reached_terminal) && state_mutated {
        SessionOutcomeStatus::FailedAfterChanges
    } else if !reached_terminal && !had_error {
        SessionOutcomeStatus::IncompleteTurnLimit
    } else {
        SessionOutcomeStatus::FailedNoChanges
    };

    let final_answer = if reached_terminal {
        last_event.map(|ev| match &ev.action {
            TypedTurnAction::SubmitResult { payload } => serde_json::json!(payload),
            TypedTurnAction::AbstainTask { abstain_json } => abstain_json.clone(),
            TypedTurnAction::ProbeSchema { .. }
            | TypedTurnAction::ReadQuery { .. }
            | TypedTurnAction::AskUser { .. }
            | TypedTurnAction::WriteMutation { .. } => {
                serde_json::from_str::<serde_json::Value>(&ev.payload)
                    .unwrap_or_else(|_| serde_json::Value::String(ev.payload.clone()))
            }
        })
    } else {
        None
    };

    SessionSummaryReceipt {
        provenance: RuntimeProvenance::default(),
        status,
        turns_executed,
        writes_attempted,
        writes_committed,
        final_answer,
        termination_reason: None,
    }
}

/// Protocol-polymorphic [`SessionSummaryReceipt`] computation supporting both
/// `QwenChatMlProtocol` and `InklingTmlV0Protocol` (`Exo`).
#[must_use]
pub(crate) fn summarize_protocol_session_outcome<P: WireProtocol, Obs: EpisodeObservation<P>>(
    events: &[SessionEvent<Obs, P>],
    completion: RunCompletionState,
    state_version_before: u64,
    state_version_after: u64,
) -> SessionSummaryReceipt {
    let turns_executed = events.len();
    let mut writes_attempted = 0usize;
    let mut writes_committed = 0usize;
    let mut uses_exo_modes = false;

    for ev in events {
        let mode_any: &dyn Any = &ev.mode;
        if let Some(&m) = mode_any.downcast_ref::<Mode>() {
            if m == Mode::Write {
                writes_attempted += 1;
                if ev.observation.is_ok() && ev.observation.rows_affected() > 0 {
                    writes_committed += 1;
                }
            }
        } else if let Some(&ch) = mode_any.downcast_ref::<ExoChannel>() {
            uses_exo_modes = true;
            if matches!(ch, ExoChannel::Edit | ExoChannel::Commit) {
                writes_attempted += 1;
                if ev.observation.is_ok() && ev.observation.rows_affected() > 0 {
                    writes_committed += 1;
                }
            }
        }
    }

    let had_error = matches!(completion, RunCompletionState::Errored);
    let last_event = events.last();
    let (is_result, is_abstain) = match last_event {
        None => (false, false),
        Some(ev) => {
            let mode_any: &dyn Any = &ev.mode;
            let action_any: &dyn Any = &ev.action;
            if let Some(&m) = mode_any.downcast_ref::<Mode>() {
                (
                    m == Mode::Result || ev.observation.is_chat_continuation(),
                    m == Mode::Abstain,
                )
            } else if let Some(&ch) = mode_any.downcast_ref::<ExoChannel>() {
                let is_text_reply = matches!(
                    action_any.downcast_ref::<InklingTurnAction>(),
                    Some(InklingTurnAction::AssistantText { .. })
                );
                (
                    ((ch == ExoChannel::Respond || is_text_reply) && ev.observation.is_ok())
                        || ev.observation.is_chat_continuation(),
                    ch == ExoChannel::Escalate && ev.observation.is_ok(),
                )
            } else {
                (ev.observation.is_chat_continuation(), false)
            }
        }
    };
    let reached_terminal = is_result || is_abstain;
    let state_mutated = if uses_exo_modes {
        writes_committed > 0
    } else {
        state_version_after > state_version_before
    };

    let status = if !had_error && is_result {
        SessionOutcomeStatus::Completed
    } else if !had_error && is_abstain {
        SessionOutcomeStatus::Abstained
    } else if (had_error || !reached_terminal) && state_mutated {
        SessionOutcomeStatus::FailedAfterChanges
    } else if !reached_terminal && !had_error {
        SessionOutcomeStatus::IncompleteTurnLimit
    } else {
        SessionOutcomeStatus::FailedNoChanges
    };

    let final_answer = if reached_terminal {
        last_event.and_then(|ev| {
            let action_any: &dyn Any = &ev.action;
            if let Some(qwen_act) = action_any.downcast_ref::<TypedTurnAction>() {
                Some(match qwen_act {
                    TypedTurnAction::SubmitResult { payload } => serde_json::json!(payload),
                    TypedTurnAction::AbstainTask { abstain_json } => abstain_json.clone(),
                    TypedTurnAction::ProbeSchema { .. }
                    | TypedTurnAction::ReadQuery { .. }
                    | TypedTurnAction::AskUser { .. }
                    | TypedTurnAction::WriteMutation { .. } => {
                        serde_json::from_str::<serde_json::Value>(&ev.payload)
                            .unwrap_or_else(|_| serde_json::Value::String(ev.payload.clone()))
                    }
                })
            } else if let Some(ink_act) = action_any.downcast_ref::<InklingTurnAction>() {
                match ink_act {
                    InklingTurnAction::ToolJson { call, .. } => serde_json::to_value(&call.args).ok(),
                    InklingTurnAction::AssistantText { text } => {
                        Some(serde_json::Value::String(text.clone()))
                    }
                    InklingTurnAction::ToolText { source, .. } => {
                        Some(serde_json::Value::String(source.clone()))
                    }
                }
            } else {
                Some(serde_json::Value::String(ev.payload.clone()))
            }
        })
    } else {
        None
    };

    SessionSummaryReceipt {
        provenance: RuntimeProvenance::default(),
        status,
        turns_executed,
        writes_attempted,
        writes_committed,
        final_answer,
        termination_reason: None,
    }
}

/// Emit a single-line human-legible outcome summary to `stderr`.
pub fn emit_session_outcome_stderr(receipt: &SessionSummaryReceipt) {
    let answer_compact = receipt
        .final_answer
        .as_ref()
        .and_then(|v| serde_json::to_string(v).ok())
        .unwrap_or_else(|| "none".to_string());
    eprintln!(
        "[portia] outcome={} turns={} writes_attempted={} writes_committed={} answer={}",
        receipt.status,
        receipt.turns_executed,
        receipt.writes_attempted,
        receipt.writes_committed,
        answer_compact
    );
}
