//! Pure state machine (`ActiveAskSession` & `ActiveAskKind`) for `[MODE: ASK]` interactive
//! write-confirmation breakpoints and multi-row candidate disambiguation.

use portia_sql::AskInteractionMode;
use smol::channel::Sender;

/// Active interactive `[MODE: ASK]` mode inside [`super::confirm_dock::ConfirmDock`].
#[derive(Debug, Clone)]
pub enum ActiveAskKind {
    Permission {
        choices: Vec<String>,
        cursor: usize,
        custom_text_mode: bool,
    },
    MultiSelect {
        choices: Vec<String>,
        checked: Vec<bool>,
        cursor: usize,
        custom_text_mode: bool,
    },
    Clarify,
}

/// Live UI state for an in-flight `[MODE: ASK]` suspension from the background worker.
#[derive(Clone)]
pub struct ActiveAskSession {
    pub question: String,
    pub context_hint: Option<String>,
    pub kind: ActiveAskKind,
    pub reply_tx: Sender<Option<String>>,
}

impl ActiveAskSession {
    #[must_use]
    pub fn from_request(
        question: String,
        ask_mode: AskInteractionMode,
        context_hint: Option<String>,
        reply_tx: Sender<Option<String>>,
    ) -> Self {
        match ask_mode {
            AskInteractionMode::StewardPermissionChoice {
                question: q,
                choices,
            } => Self {
                question: q,
                context_hint,
                kind: ActiveAskKind::Permission {
                    choices,
                    cursor: 0,
                    custom_text_mode: false,
                },
                reply_tx,
            },
            AskInteractionMode::MultiSelect {
                question: q,
                choices,
            } => {
                let n = choices.len();
                Self {
                    question: q,
                    context_hint,
                    kind: ActiveAskKind::MultiSelect {
                        choices,
                        checked: vec![false; n],
                        cursor: 0,
                        custom_text_mode: false,
                    },
                    reply_tx,
                }
            }
            AskInteractionMode::ConversationalClarify => Self {
                question,
                context_hint,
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
            ActiveAskKind::Permission {
                custom_text_mode, ..
            }
            | ActiveAskKind::MultiSelect {
                custom_text_mode, ..
            } => *custom_text_mode,
        }
    }

    pub fn move_up(&mut self) {
        match &mut self.kind {
            ActiveAskKind::Permission {
                choices, cursor, ..
            }
            | ActiveAskKind::MultiSelect {
                choices, cursor, ..
            } => {
                if !choices.is_empty() {
                    *cursor = if *cursor == 0 {
                        choices.len() - 1
                    } else {
                        *cursor - 1
                    };
                }
            }
            ActiveAskKind::Clarify => {}
        }
    }

    pub fn move_down(&mut self) {
        match &mut self.kind {
            ActiveAskKind::Permission {
                choices, cursor, ..
            }
            | ActiveAskKind::MultiSelect {
                choices, cursor, ..
            } => {
                if !choices.is_empty() {
                    *cursor = (*cursor + 1) % choices.len();
                }
            }
            ActiveAskKind::Clarify => {}
        }
    }

    pub fn toggle_current_checkbox(&mut self) {
        match &mut self.kind {
            ActiveAskKind::MultiSelect {
                choices,
                checked,
                cursor,
                custom_text_mode,
            } => {
                if let Some(opt) = choices.get(*cursor) {
                    if is_escape_choice(opt) {
                        *custom_text_mode = true;
                        return;
                    }
                }
                if let Some(slot) = checked.get_mut(*cursor) {
                    *slot = !*slot;
                }
            }
            ActiveAskKind::Permission { .. } | ActiveAskKind::Clarify => {}
        }
    }

    /// Resolve `Enter` on the structured choice menu: returns `Some(wire_reply)` when complete,
    /// or `None` if switching into `custom_text_mode` so the user can type a custom reply.
    pub fn resolve_enter_choice(&mut self) -> Option<String> {
        match &mut self.kind {
            ActiveAskKind::Permission {
                choices,
                cursor,
                custom_text_mode,
            } => {
                let selected = choices.get(*cursor)?;
                resolve_permission_option(selected, custom_text_mode)
            }
            ActiveAskKind::MultiSelect {
                choices,
                checked,
                cursor,
                custom_text_mode,
            } => {
                let picked: Vec<String> = choices
                    .iter()
                    .zip(checked.iter())
                    .filter(|&(opt, &is_on)| is_on && !is_escape_choice(opt))
                    .map(|(opt, _)| opt.clone())
                    .collect();
                if !picked.is_empty() {
                    return Some(picked.join("; "));
                }
                let current = choices.get(*cursor)?;
                if is_escape_choice(current) {
                    *custom_text_mode = true;
                    None
                } else {
                    Some(current.clone())
                }
            }
            ActiveAskKind::Clarify => None,
        }
    }
}

#[must_use]
pub fn is_escape_choice(opt: &str) -> bool {
    let lower = opt.trim().to_ascii_lowercase();
    lower.starts_with("none of the above") || lower.starts_with("other")
}

fn resolve_permission_option(opt: &str, custom_text_mode: &mut bool) -> Option<String> {
    if is_escape_choice(opt) {
        *custom_text_mode = true;
        return None;
    }
    let upper = opt.trim().to_ascii_uppercase();
    if upper.starts_with("ALLOW") {
        Some("ALLOW".to_string())
    } else if upper.starts_with("DENY") {
        Some("DENY".to_string())
    } else {
        Some(opt.trim().to_string())
    }
}
