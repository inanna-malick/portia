//! Core TUI session state (`TwoPaneTuiState`, `InteractionItem`, `AnnotatedContextSpan`),
//! context-span recording, viewport scroll state, scale geometry, and composer line editing.

mod ask_effect;
pub mod history;
pub mod model_scale;
mod recording;
pub mod viewport;

pub use history::{
    delete_prev_word, delete_to_line_start, is_grapheme_boundary, ComposerBuffer, PromptHistory,
};
pub use model_scale::{
    format_cartridge_bank_badge, format_cartridge_bank_badge_for_scale, TuiModelScaleSpec,
};
pub use viewport::{PaneScrollViewport, PenScheduleVerification, SidebarMode};

use crate::trace::tokens::ControlTokenBadge;
use portia_core::relay::RelayPhase;
use portia_core::{CartridgeBank, Mode, PenOwner, RouteTag, SessionWritePolicy};
use portia_sql::{redact_db_url_credentials, DriverObservation, TableSchemaInfo};
use serde::{Deserialize, Serialize};

const fn default_row_display_limit() -> Option<usize> {
    Some(12)
}

/// Origin kind of a contiguous span inside the annotated context window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextSpanKind {
    EnvironmentSocket {
        turn_index: usize,
    },
    /// Initial `<|im_start|>user\n...<|im_end|>\n` prefill.
    UserPromptEnvelope {
        turn_index: usize,
    },
    /// Researcher turn sub-span (`TurnOpenPrefill`, `ModeLabel`, `PostModePrefill`,
    /// `ThinkingBody`, `PostThinkingPrefill`, `PlanBody`, `PostPlanPrefill`,
    /// `PayloadBody`, `TurnComplete`).
    RelayPenSpan {
        turn_index: usize,
        span_index: usize,
        phase: RelayPhase,
    },
    /// Environment or operator `<|im_start|>user\n<tool_response>\n...\n</tool_response><|im_end|>\n` prefill.
    ToolResponseEnvelope {
        turn_index: usize,
        event_id: String,
        route: RouteTag,
    },
}

/// A single cartridge- and pen-homogeneous span in the right-hand Context Window pane.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnnotatedContextSpan {
    pub global_span_index: usize,
    pub kind: ContextSpanKind,
    pub pen: PenOwner,
    pub producer_bank: Option<CartridgeBank>,
    pub consumer_bank: CartridgeBank,
    /// Present whenever `consumer_bank` changed from the immediately preceding span's `consumer_bank`.
    pub cartridge_transition: Option<(CartridgeBank, CartridgeBank)>,
    pub token_start: usize,
    pub token_end: usize,
    pub token_ids: Vec<u32>,
    pub raw_text: String,
    pub control_badges: Vec<ControlTokenBadge>,
}

/// A single turn entry in the left-hand Interaction pane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum InteractionItem {
    UserPrompt {
        turn_index: usize,
        schema_header: String,
        user_text: String,
    },
    AssistantTurn {
        turn_index: usize,
        mode: Mode,
        route: RouteTag,
        thinking: String,
        plan: String,
        payload: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        result: Option<portia_sql::ResultPayload>,
        single_pen_verified: PenScheduleVerification,
    },
    Observation {
        turn_index: usize,
        observation: DriverObservation,
    },
    HarnessNote {
        title: String,
        detail: String,
    },
}

/// Worker-owned session facts published as a single frame.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TuiSessionSnapshot {
    pub db_path: String,
    pub model_name: String,
    pub cartridge_label: String,
    #[serde(default)]
    model_scale: TuiModelScaleSpec,
    pub tables: Vec<TableSchemaInfo>,
    pub interactions: Vec<InteractionItem>,
    pub context_spans: Vec<AnnotatedContextSpan>,
    pub total_context_tokens: usize,
    pub cartridge_switch_count: usize,
    pub last_mounted_bank: Option<CartridgeBank>,
    #[serde(default)]
    pub write_policy: SessionWritePolicy,
    #[serde(default)]
    pub session_preview_rows: Vec<Vec<serde_json::Value>>,
    #[serde(default)]
    pub is_streaming: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) undecided_turn: Option<usize>,
}

/// The latest session frame together with the operator's local presentation preferences.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TwoPaneTuiState {
    #[serde(flatten)]
    pub session: TuiSessionSnapshot,
    #[serde(skip)]
    pub(crate) display_feedback: Option<String>,
    #[serde(default)]
    pub left_viewport: PaneScrollViewport,
    #[serde(default)]
    pub right_viewport: PaneScrollViewport,
    pub show_inline_token_ids: bool,
    #[serde(default)]
    pub sidebar_mode: SidebarMode,
    #[serde(default)]
    pub expanded_display: bool,
    #[serde(default = "default_row_display_limit")]
    pub row_display_limit: Option<usize>,
}

impl std::ops::Deref for TwoPaneTuiState {
    type Target = TuiSessionSnapshot;

    fn deref(&self) -> &Self::Target {
        &self.session
    }
}

impl std::ops::DerefMut for TwoPaneTuiState {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.session
    }
}

impl TwoPaneTuiState {
    pub fn new(
        db_path: impl Into<String>,
        model_name: impl Into<String>,
        cartridge_label: impl Into<String>,
        tables: Vec<TableSchemaInfo>,
    ) -> Self {
        let raw_db = portia_rpc::sanitize_terminal_single_line(&db_path.into());
        let clean_db = if raw_db.contains("://") {
            redact_db_url_credentials(&raw_db).as_str().to_string()
        } else {
            raw_db
        };
        let model_name = model_name.into();
        let cartridge_label = cartridge_label.into();
        let model_scale = TuiModelScaleSpec::resolve(&model_name, &cartridge_label);
        Self {
            session: TuiSessionSnapshot {
                db_path: clean_db,
                model_name: portia_rpc::sanitize_terminal_single_line(&model_name),
                cartridge_label: portia_rpc::sanitize_terminal_single_line(&cartridge_label),
                model_scale,
                tables,
                ..TuiSessionSnapshot::default()
            },
            left_viewport: PaneScrollViewport::new_follow_tail(),
            right_viewport: PaneScrollViewport::new_follow_tail(),
            show_inline_token_ids: true,
            row_display_limit: default_row_display_limit(),
            ..Self::default()
        }
    }

    /// Physical model geometry resolved when the session opened.
    #[must_use]
    pub fn model_scale_spec(&self) -> &TuiModelScaleSpec {
        &self.session.model_scale
    }

    #[must_use]
    pub fn with_debug_sidebar(mut self, enabled: bool) -> Self {
        self.set_debug_sidebar(enabled);
        self
    }

    #[must_use]
    pub fn with_sidebar_mode(mut self, mode: SidebarMode) -> Self {
        self.set_sidebar_mode(mode);
        self
    }

    #[must_use]
    pub const fn with_write_policy(mut self, write_policy: SessionWritePolicy) -> Self {
        self.session.write_policy = write_policy;
        self
    }

    #[must_use]
    pub const fn is_read_only(&self) -> bool {
        self.session.write_policy.is_read_only()
    }

    #[must_use]
    pub const fn is_yolo(&self) -> bool {
        self.session.write_policy.is_yolo()
    }

    #[must_use]
    pub const fn effective_sidebar_mode(&self) -> SidebarMode {
        self.sidebar_mode
    }

    pub fn set_sidebar_mode(&mut self, mode: SidebarMode) {
        self.sidebar_mode = mode;
    }

    pub fn set_debug_sidebar(&mut self, enabled: bool) {
        let mode = if enabled {
            SidebarMode::RawTokenTrace
        } else {
            SidebarMode::Hidden
        };
        self.set_sidebar_mode(mode);
    }

    pub fn toggle_raw_token_trace(&mut self) {
        let next = match self.effective_sidebar_mode() {
            SidebarMode::RawTokenTrace => SidebarMode::Hidden,
            SidebarMode::Hidden => SidebarMode::RawTokenTrace,
        };
        self.set_sidebar_mode(next);
    }

    #[must_use]
    pub fn with_session_preview_rows(mut self, rows: Vec<Vec<serde_json::Value>>) -> Self {
        self.session_preview_rows = rows;
        self
    }

    /// Clear accumulated interaction turns, session candidate preview rows, and context-window spans.
    pub fn reset_conversation_context(&mut self) {
        self.display_feedback = None;
        self.interactions.clear();
        self.undecided_turn = None;
        self.session_preview_rows.clear();
        self.reset_kv_window_tracking();
        self.left_viewport = PaneScrollViewport::new_follow_tail();
    }

    /// Reset KV/DeltaNet context-span counters while preserving `interactions` scrollback.
    pub fn reset_kv_window_tracking(&mut self) {
        self.context_spans.clear();
        self.total_context_tokens = 0;
        self.cartridge_switch_count = 0;
        self.last_mounted_bank = None;
        self.right_viewport = PaneScrollViewport::new_follow_tail();
    }

    /// Return the most recent successful SQL/tabular [`DriverObservation`] for `/export`.
    #[must_use]
    pub fn latest_tabular_observation(&self) -> Option<&DriverObservation> {
        self.interactions.iter().rev().find_map(|item| match item {
            InteractionItem::Observation { observation, .. }
                if observation.ok
                    && (!observation.columns.is_empty() || !observation.rows.is_empty()) =>
            {
                Some(observation)
            }
            InteractionItem::Observation { .. }
            | InteractionItem::UserPrompt { .. }
            | InteractionItem::AssistantTurn { .. }
            | InteractionItem::HarnessNote { .. } => None,
        })
    }

    /// Roll back an incomplete/cancelled/errored streaming turn and synchronize KV span tracking.
    pub fn rollback_streaming_turn(&mut self) {
        self.is_streaming = false;
        self.undecided_turn = None;
        while let Some(InteractionItem::AssistantTurn {
            single_pen_verified,
            thinking,
            plan,
            payload,
            ..
        }) = self.interactions.last()
        {
            let is_incomplete = *single_pen_verified == PenScheduleVerification::Pending
                || (thinking.trim().is_empty()
                    && (plan.trim().is_empty() || plan == "streaming...")
                    && payload.trim().is_empty());
            if is_incomplete {
                self.interactions.pop();
            } else {
                break;
            }
        }
        self.reset_kv_window_tracking();
    }
}
