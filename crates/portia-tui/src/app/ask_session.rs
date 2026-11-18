//! Pure state machine (`ActiveAskSession`, `ActiveAskKind`, & `WriteConfirmMenuChoice`) for
//! out-of-context `[MODE: WRITE]` SQL confirmation (`Approve` | `Veto` | `Revise(note)`) and
//! `[MODE: ASK]` clarification.

use anyhow::{bail, Result};
use portia_core::SessionInterruptReply;
use portia_sql::{parse_clarification_reply, AskInteractionMode};
use tokio::sync::mpsc;

/// Closed structured menu choices inside [`super::confirm_dock::ConfirmDock`] on `Mode::Write`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteConfirmMenuChoice {
    Approve,
    Deny,
    Revise,
}

impl WriteConfirmMenuChoice {
    pub const ALL: [Self; 3] = [Self::Approve, Self::Deny, Self::Revise];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Approve => "ALLOW — Execute SQL write",
            Self::Deny => "DENY — Veto write (seal session writes)",
            Self::Revise => "REVISE — Request SQL revision with operator note...",
        }
    }

    #[must_use]
    pub const fn prev(self) -> Self {
        match self {
            Self::Approve => Self::Revise,
            Self::Deny => Self::Approve,
            Self::Revise => Self::Deny,
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Approve => Self::Deny,
            Self::Deny => Self::Revise,
            Self::Revise => Self::Approve,
        }
    }
}

/// Active interactive breakpoint kind inside [`super::confirm_dock::ConfirmDock`].
#[derive(Debug, Clone)]
pub enum ActiveAskKind {
    WriteConfirm {
        sql: String,
        choice: WriteConfirmMenuChoice,
        revise_mode: bool,
    },
    Clarify,
}

/// Live UI state for an in-flight worker suspension (`Mode::Write` confirm or `Mode::Ask` clarify).
#[derive(Clone)]
pub struct ActiveAskSession {
    pub question: String,
    pub kind: ActiveAskKind,
    pub reply_tx: mpsc::Sender<Option<SessionInterruptReply>>,
}

impl ActiveAskSession {
    #[must_use]
    pub fn from_request(
        question: String,
        ask_mode: AskInteractionMode,
        reply_tx: mpsc::Sender<Option<SessionInterruptReply>>,
    ) -> Self {
        match ask_mode {
            AskInteractionMode::WriteSqlConfirm { sql } => Self {
                question: "Confirm SQL mutation before execution:".to_string(),
                kind: ActiveAskKind::WriteConfirm {
                    sql,
                    choice: WriteConfirmMenuChoice::Approve,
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

    /// Parse a non-empty trimmed composer submission directly into a typed [`SessionInterruptReply`].
    pub fn parse_composer_submission(&self, trimmed: &str) -> Result<SessionInterruptReply> {
        match &self.kind {
            ActiveAskKind::Clarify => {
                parse_clarification_reply(trimmed).map(SessionInterruptReply::ClarifyAnswer)
            }
            ActiveAskKind::WriteConfirm { .. } => {
                let note = if let Some((prefix, rest)) = trimmed.split_once(':') {
                    if prefix.trim().eq_ignore_ascii_case("REVISE") {
                        let inner = rest.trim();
                        if inner.is_empty() {
                            bail!("Revision note after 'REVISE:' cannot be empty");
                        }
                        inner
                    } else {
                        trimmed
                    }
                } else {
                    trimmed
                };
                Ok(SessionInterruptReply::ReviseWrite {
                    operator_note: note.to_string(),
                })
            }
        }
    }

    pub fn move_up(&mut self) {
        match &mut self.kind {
            ActiveAskKind::WriteConfirm { choice, .. } => *choice = choice.prev(),
            ActiveAskKind::Clarify => {}
        }
    }

    pub fn move_down(&mut self) {
        match &mut self.kind {
            ActiveAskKind::WriteConfirm { choice, .. } => *choice = choice.next(),
            ActiveAskKind::Clarify => {}
        }
    }

    /// Resolve `Enter` (or button click) on the structured write-confirmation menu:
    /// returns `Some(reply)` when complete, or `None` when switching into `revise_mode`
    /// so the operator can type a revision note in the composer.
    pub fn resolve_enter_choice(&mut self) -> Option<SessionInterruptReply> {
        match &mut self.kind {
            ActiveAskKind::WriteConfirm {
                choice,
                revise_mode,
                ..
            } => match *choice {
                WriteConfirmMenuChoice::Approve => Some(SessionInterruptReply::ApproveWrite),
                WriteConfirmMenuChoice::Deny => Some(SessionInterruptReply::VetoWrite),
                WriteConfirmMenuChoice::Revise => {
                    *revise_mode = true;
                    None
                }
            },
            ActiveAskKind::Clarify => None,
        }
    }
}
