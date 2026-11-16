//! Pure state machine (`ActiveAskSession` & `ActiveAskKind`) for out-of-context `[MODE: WRITE]`
//! SQL confirmation (`Approve` | `Veto` | `Revise(note)`) and `[MODE: ASK]` clarification.

use portia_sql::AskInteractionMode;
use tokio::sync::mpsc;

/// Interactive options presented inside [`super::confirm_dock::ConfirmDock`] on `Mode::Write`.
pub const WRITE_CONFIRM_OPTIONS: [&str; 3] = [
    "ALLOW — Execute SQL write",
    "DENY — Veto write (seal session writes)",
    "REVISE — Request SQL revision with operator note...",
];

/// Active interactive breakpoint kind inside [`super::confirm_dock::ConfirmDock`].
#[derive(Debug, Clone)]
pub enum ActiveAskKind {
    WriteConfirm {
        sql: String,
        cursor: usize,
        revise_mode: bool,
    },
    Clarify,
}

/// Live UI state for an in-flight worker suspension (`Mode::Write` confirm or `Mode::Ask` clarify).
#[derive(Clone)]
pub struct ActiveAskSession {
    pub question: String,
    pub kind: ActiveAskKind,
    pub reply_tx: mpsc::Sender<Option<String>>,
}

impl ActiveAskSession {
    #[must_use]
    pub fn from_request(
        question: String,
        ask_mode: AskInteractionMode,
        reply_tx: mpsc::Sender<Option<String>>,
    ) -> Self {
        match ask_mode {
            AskInteractionMode::WriteSqlConfirm { sql } => Self {
                question: "Confirm SQL mutation before execution:".to_string(),
                kind: ActiveAskKind::WriteConfirm {
                    sql,
                    cursor: 0,
                    revise_mode: false,
                },
                reply_tx,
            },
            AskInteractionMode::ConversationalClarify => Self {
                question,
                kind: ActiveAskKind::Clarify,
                reply_tx,
            },
        }
    }

    /// Whether keyboard typing should go into the free-text composer.
    #[must_use]
    pub const fn uses_composer_input(&self) -> bool {
        match &self.kind {
            ActiveAskKind::Clarify => true,
            ActiveAskKind::WriteConfirm { revise_mode, .. } => *revise_mode,
        }
    }

    /// Format a non-empty trimmed composer submission according to the active breakpoint kind.
    #[must_use]
    pub fn format_composer_submission(&self, trimmed: &str) -> String {
        match &self.kind {
            ActiveAskKind::Clarify => trimmed.to_string(),
            ActiveAskKind::WriteConfirm { .. } => {
                if let Some((prefix, rest)) = trimmed.split_once(':') {
                    if prefix.trim().eq_ignore_ascii_case("REVISE") && !rest.trim().is_empty() {
                        return format!("REVISE: {}", rest.trim());
                    }
                }
                format!("REVISE: {trimmed}")
            }
        }
    }

    pub fn move_up(&mut self) {
        match &mut self.kind {
            ActiveAskKind::WriteConfirm { cursor, .. } => {
                *cursor = if *cursor == 0 {
                    WRITE_CONFIRM_OPTIONS.len() - 1
                } else {
                    *cursor - 1
                };
            }
            ActiveAskKind::Clarify => {}
        }
    }

    pub fn move_down(&mut self) {
        match &mut self.kind {
            ActiveAskKind::WriteConfirm { cursor, .. } => {
                *cursor = (*cursor + 1) % WRITE_CONFIRM_OPTIONS.len();
            }
            ActiveAskKind::Clarify => {}
        }
    }

    /// Resolve `Enter` (or button click) on the structured write-confirmation menu:
    /// returns `Some(wire_reply)` when complete, or `None` when switching into `revise_mode`
    /// so the operator can type a revision note in the composer.
    pub fn resolve_enter_choice(&mut self) -> Option<String> {
        match &mut self.kind {
            ActiveAskKind::WriteConfirm {
                cursor,
                revise_mode,
                ..
            } => match *cursor {
                0 => Some("ALLOW".to_string()),
                1 => Some("DENY".to_string()),
                _ => {
                    *revise_mode = true;
                    None
                }
            },
            ActiveAskKind::Clarify => None,
        }
    }
}
