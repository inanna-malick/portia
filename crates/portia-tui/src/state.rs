//! Core TUI session state (`TwoPaneTuiState`, `InteractionItem`, `AnnotatedContextSpan`)
//! and sidebar transitions.

use super::model_scale::TuiModelScaleSpec;
use super::tokens::ControlTokenBadge;
pub use super::viewport::{PaneScrollViewport, PenScheduleVerification, SidebarMode};
use portia_core::relay::RelayPhase;
use portia_core::{CartridgeBank, Mode, PenOwner, RouteTag};
use portia_sql::{redact_db_url_credentials, DriverObservation, TableSchemaInfo};
use serde::{Deserialize, Serialize};

const fn default_row_display_limit() -> Option<usize> {
    Some(12)
}

/// Origin kind of a contiguous span inside the annotated context window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextSpanKind {
    /// Initial `<|im_start|>user\n...<|im_end|>\n` prefill.
    UserPromptEnvelope { turn_index: usize },
    /// Researcher turn sub-span (`TurnOpenPrefill`, `ModeLabel`, `PostModePrefill`,
    /// `PlanBody`, `PostPlanPrefill`, `PayloadBody`, `TurnComplete`).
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
        plan: String,
        payload: String,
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

/// Complete state of the Daily-Driver TUI session (`InteractionPane` ⋈ `SidebarMode`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TwoPaneTuiState {
    pub db_path: String,
    pub model_name: String,
    pub cartridge_label: String,
    pub tables: Vec<TableSchemaInfo>,
    pub interactions: Vec<InteractionItem>,
    pub context_spans: Vec<AnnotatedContextSpan>,
    pub total_context_tokens: usize,
    pub cartridge_switch_count: usize,
    pub last_mounted_bank: Option<CartridgeBank>,
    #[serde(default)]
    pub left_viewport: PaneScrollViewport,
    #[serde(default)]
    pub right_viewport: PaneScrollViewport,
    pub show_inline_token_ids: bool,
    /// Active right-drawer mode (`Hidden` or `RawTokenTrace`).
    #[serde(default)]
    pub sidebar_mode: SidebarMode,
    /// Whether the underlying database session is opened in read-only mode.
    #[serde(default)]
    pub read_only: bool,
    /// Optional session-level candidate rows seeded from prior `Mode::Read` turns.
    #[serde(default)]
    pub session_preview_rows: Vec<Vec<serde_json::Value>>,
    /// Explicitly configured write-guard confirmation column bindings (`"col_name"` or `"table.col_name"`).
    #[serde(default)]
    pub confirm_guard_columns: Vec<String>,
    /// Whether automatic multi-row candidate `MultiSelect` disambiguation synthesis is enabled.
    #[serde(default)]
    pub candidate_disambiguation_enabled: bool,
    /// Whether `/x` (`psql`-style expanded vertical record cards) is active for SQL results.
    #[serde(default)]
    pub expanded_display: bool,
    /// Maximum rows displayed per SQL observation (`Some(12)` default, `None` for `/rows all`).
    #[serde(default = "default_row_display_limit")]
    pub row_display_limit: Option<usize>,
    /// Whether the background worker is actively streaming a turn.
    #[serde(default)]
    pub is_streaming: bool,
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
        Self {
            db_path: clean_db,
            model_name: portia_rpc::sanitize_terminal_single_line(&model_name.into()),
            cartridge_label: portia_rpc::sanitize_terminal_single_line(&cartridge_label.into()),
            tables,
            interactions: Vec::new(),
            context_spans: Vec::new(),
            total_context_tokens: 0,
            cartridge_switch_count: 0,
            last_mounted_bank: None,
            left_viewport: PaneScrollViewport::new_follow_tail(),
            right_viewport: PaneScrollViewport::new_follow_tail(),
            show_inline_token_ids: true,
            sidebar_mode: SidebarMode::Hidden,
            read_only: false,
            session_preview_rows: Vec::new(),
            confirm_guard_columns: Vec::new(),
            candidate_disambiguation_enabled: false,
            expanded_display: false,
            row_display_limit: default_row_display_limit(),
            is_streaming: false,
        }
    }

    /// Resolve active `Qwen3.5` scale & widened SwiGLU rack geometry for this session.
    #[must_use]
    pub fn model_scale_spec(&self) -> TuiModelScaleSpec {
        TuiModelScaleSpec::resolve(&self.model_name, &self.cartridge_label)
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
    pub fn with_read_only(mut self, read_only: bool) -> Self {
        self.read_only = read_only;
        self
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

    #[must_use]
    pub fn with_confirm_guard_columns<I, S>(mut self, columns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.confirm_guard_columns = columns
            .into_iter()
            .map(|s| s.into().trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        self
    }

    #[must_use]
    pub fn with_candidate_disambiguation(mut self, enabled: bool) -> Self {
        self.candidate_disambiguation_enabled = enabled;
        self
    }

    /// Clear accumulated interaction turns, session candidate preview rows, and context-window spans.
    pub fn reset_conversation_context(&mut self) {
        self.interactions.clear();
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
        while let Some(InteractionItem::AssistantTurn {
            single_pen_verified,
            plan,
            payload,
            ..
        }) = self.interactions.last()
        {
            let is_incomplete = *single_pen_verified == PenScheduleVerification::Pending
                || ((plan.trim().is_empty() || plan == "streaming...") && payload.trim().is_empty());
            if is_incomplete {
                self.interactions.pop();
            } else {
                break;
            }
        }
        self.reset_kv_window_tracking();
    }

    /// Clean up an aborted in-flight `AssistantTurn` and synchronize KV span tracking.
    pub fn prune_cancelled_streaming_turn(&mut self) {
        self.rollback_streaming_turn();
    }
}
