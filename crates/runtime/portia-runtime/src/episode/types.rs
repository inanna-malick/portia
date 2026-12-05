//! Configuration, streaming observer events, and coroutine yield sum types for
//! [`super::EpisodeMachine`].

use super::cycle::{SessionEvent, SessionSummaryReceipt};
use crate::env::{AskChitchatPolicy, AskWidgetKind};
use crate::stdio_client::CaptureRequest;
use crate::wire::EpisodeWireSpan;
use portia_core::relay::protocol::{QwenChatMlProtocol, WireProtocol};
use portia_core::relay::{CompletedRelayTurn, RelayStreamEvent};
use portia_core::KvPrefillDisposition;
use serde::{Deserialize, Serialize};

/// Explicit KV + epistemic session reset policy at task entry (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SessionResetPolicy {
    /// Batch / CLI / `--reset-session`: reset both PyTorch `past_key_values` and epistemic catalog/DB session state.
    #[default]
    ResetModelAndEnvSession,
    /// Post-cancel / post-error / `/reset` follow-up prompt: reset PyTorch `past_key_values` (`ResetSessionKv`)
    /// while preserving `SessionDbWriteLedger` (and `probed_table_names` unless explicitly cleared).
    ResetKvPreserveDbSession,
    /// Warm REPL / TUI / RPC follow-up task: preserve `past_key_values`, probed catalog, and `SessionDbWriteLedger`.
    PreserveWarmSessionKv,
}

impl SessionResetPolicy {
    #[must_use]
    pub const fn resets_kv(self) -> bool {
        match self {
            Self::ResetModelAndEnvSession | Self::ResetKvPreserveDbSession => true,
            Self::PreserveWarmSessionKv => false,
        }
    }

    #[must_use]
    pub const fn initial_kv_disposition(self) -> KvPrefillDisposition {
        match self {
            Self::ResetModelAndEnvSession | Self::ResetKvPreserveDbSession => {
                KvPrefillDisposition::ResetSessionKv
            }
            Self::PreserveWarmSessionKv => KvPrefillDisposition::PreserveStatefulSessionKv,
        }
    }
}

/// Model-context ownership across interactive SQL tasks. Database verification state belongs
/// to the environment and survives invalidation of a partial model trajectory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WarmKvSessionState {
    #[default]
    NeedsReset,
    Warm {
        socket: Option<portia_sql_types::SqlSessionSocket>,
        has_tool_observation: bool,
    },
}

impl WarmKvSessionState {
    /// A different socket requires a new byte-zero envelope, never a warm append.
    pub fn bind_socket(&mut self, socket: Option<portia_sql_types::SqlSessionSocket>) {
        if matches!(self, Self::Warm { socket: opened, .. } if *opened != socket) {
            *self = Self::NeedsReset;
        }
    }

    pub const fn reset_policy(&self) -> SessionResetPolicy {
        match self {
            Self::NeedsReset => SessionResetPolicy::ResetKvPreserveDbSession,
            Self::Warm { .. } => SessionResetPolicy::PreserveWarmSessionKv,
        }
    }

    pub const fn has_tool_observation(&self) -> bool {
        matches!(
            self,
            Self::Warm {
                has_tool_observation: true,
                ..
            }
        )
    }

    pub const fn is_warm(&self) -> bool {
        matches!(self, Self::Warm { .. })
    }

    pub fn invalidate<W: crate::WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
    ) -> crate::Result<()> {
        *self = Self::NeedsReset;
        worker.reset_session()
    }

    /// A closed terminal turn can be the prefix of the next prompt. A suspended Ask remains
    /// owned by its coroutine. A turn limit, abort or error discards the incomplete prefix.
    pub fn complete<Obs: crate::EpisodeObservation, W: crate::WorkerTransport + ?Sized>(
        &mut self,
        machine: &super::EpisodeMachine<Obs>,
        socket: Option<portia_sql_types::SqlSessionSocket>,
        worker: &mut W,
    ) -> crate::Result<()> {
        if matches!(
            machine.phase,
            super::EpisodePhase::Finished {
                completion: super::RunCompletionState::Clean
            }
        ) && machine.events().len() <= machine.max_turns()
            && machine
                .events()
                .last()
                .is_some_and(|event| !event.continues_with_tool_observation())
        {
            *self = Self::Warm {
                socket,
                has_tool_observation: machine.kv_has_tool_obs(),
            };
            Ok(())
        } else {
            self.invalidate(worker)
        }
    }
}

/// Default per-turn token budget across [`EpisodeConfig`] and `portia-lab` live sweeps.
pub const DEFAULT_MAX_TOKENS_PER_TURN: usize = 2048;

/// Configuration for a single multi-turn [`crate::episode::EpisodeMachine`] task execution.
#[derive(Debug, Clone)]
pub struct EpisodeConfig {
    pub max_turns: usize,
    pub decode_policy: super::TurnDecodePolicy,
    pub base_ui_turn_index: usize,
    pub reset_policy: SessionResetPolicy,
    pub model_family: Option<portia_core::ModelFamily>,
    pub prior_kv_has_tool_obs: bool,
    pub ask_chitchat_policy: AskChitchatPolicy,
    pub capture: CaptureRequest,
}

impl Default for EpisodeConfig {
    fn default() -> Self {
        Self {
            max_turns: 8,
            decode_policy: Default::default(),
            base_ui_turn_index: 0,
            reset_policy: SessionResetPolicy::ResetModelAndEnvSession,
            model_family: None,
            prior_kv_has_tool_obs: false,
            ask_chitchat_policy: AskChitchatPolicy::YieldChitchatToPrompt,
            capture: CaptureRequest::none(),
        }
    }
}

impl EpisodeConfig {
    pub(super) fn initial_kv_has_tool_obs(&self) -> bool {
        !self.reset_policy.resets_kv() && self.prior_kv_has_tool_obs
    }
}

/// Live streaming event emitted by [`crate::episode::EpisodeMachine`] for CLI/TUI/JSONL
/// observers without coupling `portia-runtime` to `ratatui` or `portia-cli`.
#[derive(Debug, Clone, PartialEq)]
pub enum EpisodeStreamEvent<'a, Obs, P: WireProtocol = QwenChatMlProtocol> {
    UserPromptPrefilled {
        ui_turn_index: usize,
        spans: &'a [EpisodeWireSpan],
    },
    TurnStarted {
        turn_index: usize,
        ui_turn_index: usize,
    },
    RelayEvent {
        turn_index: usize,
        ui_turn_index: usize,
        event: &'a RelayStreamEvent,
    },
    TurnGenerated {
        turn_index: usize,
        ui_turn_index: usize,
        completed: &'a CompletedRelayTurn<P>,
        spans: &'a [EpisodeWireSpan],
    },
    TurnSettled {
        turn_index: usize,
        ui_turn_index: usize,
        settled_spans: &'a [EpisodeWireSpan],
    },
    TurnExecuted {
        turn_index: usize,
        ui_turn_index: usize,
        event: &'a SessionEvent<Obs, P>,
        observation_span: Option<&'a EpisodeWireSpan>,
    },
}

/// Resumable coroutine yield produced by [`crate::episode::EpisodeMachine::poll_step`].
#[derive(Debug, Clone, PartialEq)]
pub enum EpisodeYield<P: WireProtocol = QwenChatMlProtocol> {
    AwaitingAsk {
        turn_index: usize,
        ui_turn_index: usize,
        plan: String,
        ask_payload: String,
        widget: AskWidgetKind,
        completed_turn: Box<CompletedRelayTurn<P>>,
        spans_so_far: Vec<EpisodeWireSpan>,
    },
    Finished {
        receipt: Box<SessionSummaryReceipt>,
    },
}

/// Complete output bundle returned by [`crate::episode::drive_episode_with_worker`].
pub type EpisodeRunOutput<Obs> = (
    Vec<SessionEvent<Obs>>,
    SessionSummaryReceipt,
    Vec<EpisodeWireSpan>,
);

/// Recorded `ThinkingBody` token sequence replayed verbatim before a forced `[MODE:` decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedThinkingPrefix {
    pub body_token_ids: Vec<u32>,
    pub body_text: String,
    pub close_token_id: u32,
    pub thinking_budget_forced: bool,
}

/// One-shot forced mode decision (`" {Label}]"`) injected at `ui_turn_index`'s `ModeLabel` phase.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForcedModeAtTurn {
    pub ui_turn_index: usize,
    pub mode: portia_core::Mode,
    pub label_tokens: Vec<(u32, String)>,
    pub recorded_thinking: Option<RecordedThinkingPrefix>,
}

impl ForcedModeAtTurn {
    #[must_use]
    pub fn new(
        ui_turn_index: usize,
        mode: portia_core::Mode,
        label_tokens: Vec<(u32, String)>,
    ) -> Self {
        Self {
            ui_turn_index,
            mode,
            label_tokens,
            recorded_thinking: None,
        }
    }

    #[must_use]
    pub fn with_recorded_thinking(
        mut self,
        recorded_thinking: Option<RecordedThinkingPrefix>,
    ) -> Self {
        self.recorded_thinking = recorded_thinking;
        self
    }
}
