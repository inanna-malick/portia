//! Terminal keyboard & bracketed-paste event dispatch for [`super::PortiaTuiApp`].

use super::confirm_dock::{ActiveAskKind, ActiveAskSession};
use crate::runtime::{TurnCancelSignal, UiLocalMutation, UiToWorkerMsg};
use crate::state::{ComposerBuffer, PromptHistory, SidebarMode, TwoPaneTuiState};
use iocraft::prelude::*;
use portia_rpc::{parse_repl_command, ReplCommand};
use tokio::sync::mpsc;
use tokio::sync::mpsc::error::TrySendError;

#[allow(clippy::too_many_arguments)]
pub(super) fn handle_terminal_event(
    event: TerminalEvent,
    mut state: State<TwoPaneTuiState>,
    mut composer: State<ComposerBuffer>,
    mut history: State<PromptHistory>,
    mut active_ask: State<Option<ActiveAskSession>>,
    mut status_hint: State<Option<String>>,
    mut should_exit: State<bool>,
    mut left_scroll: Ref<ScrollViewHandle>,
    cmd_tx: Option<&mpsc::UnboundedSender<UiToWorkerMsg>>,
    cancel: Option<&TurnCancelSignal>,
) {
    match event {
        TerminalEvent::BracketedPaste(pasted) => {
            let composer_focused = active_ask
                .read()
                .as_ref()
                .is_none_or(ActiveAskSession::uses_composer_input);
            if composer_focused && !pasted.is_empty() {
                composer.write().insert_pasted(&pasted);
                history.write().reset_navigation();
            }
        }
        TerminalEvent::Key(KeyEvent {
            code,
            modifiers,
            kind,
            ..
        }) if kind != KeyEventKind::Release => {
            handle_key_press(
                code,
                modifiers,
                &mut state,
                &mut composer,
                &mut history,
                &mut active_ask,
                &mut status_hint,
                &mut should_exit,
                &mut left_scroll,
                cmd_tx,
                cancel,
            );
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_key_press(
    code: KeyCode,
    modifiers: KeyModifiers,
    state: &mut State<TwoPaneTuiState>,
    composer: &mut State<ComposerBuffer>,
    history: &mut State<PromptHistory>,
    active_ask: &mut State<Option<ActiveAskSession>>,
    status_hint: &mut State<Option<String>>,
    should_exit: &mut State<bool>,
    left_scroll: &mut Ref<ScrollViewHandle>,
    cmd_tx: Option<&mpsc::UnboundedSender<UiToWorkerMsg>>,
    cancel: Option<&TurnCancelSignal>,
) {
    let ctrl = modifiers.contains(KeyModifiers::CONTROL);
    let alt = modifiers.contains(KeyModifiers::ALT);
    let shift = modifiers.contains(KeyModifiers::SHIFT);

    if ctrl && matches!(code, KeyCode::Char('q' | 'Q')) {
        let busy = state.read().is_streaming || active_ask.read().is_some();
        if let Some(ask) = active_ask.write().take() {
            let _ = ask.reply_tx.try_send(None);
        }
        if let Some(c) = cancel {
            c.trigger();
        }
        let sent_shutdown = cmd_tx.is_some_and(|tx| tx.send(UiToWorkerMsg::Shutdown).is_ok());
        if !busy || !sent_shutdown {
            should_exit.set(true);
        }
        return;
    }
    if ctrl
        && matches!(code, KeyCode::Char('d' | 'D'))
        && composer.read().is_empty()
        && !state.read().is_streaming
        && active_ask.read().is_none()
    {
        if let Some(tx) = cmd_tx {
            let _ = tx.send(UiToWorkerMsg::Shutdown);
        }
        should_exit.set(true);
        return;
    }
    if ctrl && matches!(code, KeyCode::Char('c' | 'C')) {
        if let Some(ask) = active_ask.write().take() {
            let _ = ask.reply_tx.try_send(None);
            if let Some(c) = cancel {
                c.trigger();
            }
            status_hint.set(Some("Cancelled confirmation prompt".to_string()));
        } else if state.read().is_streaming {
            if let Some(c) = cancel {
                c.trigger();
            }
            status_hint.set(Some("Cancelling turn...".to_string()));
        } else if !composer.read().is_empty() {
            composer.write().clear();
            history.write().reset_navigation();
            status_hint.set(Some("Cleared input (Ctrl+D or /quit to exit)".to_string()));
        } else {
            status_hint.set(Some("Use Ctrl+D, Ctrl+Q, or /quit to exit".to_string()));
        }
        return;
    }
    if code == KeyCode::Esc {
        handle_escape_key(
            state,
            composer,
            history,
            active_ask,
            status_hint,
            cmd_tx,
            cancel,
        );
        return;
    }
    if dispatch_structured_ask_key(code, active_ask, status_hint) {
        return;
    }
    if ctrl && matches!(code, KeyCode::Char('t' | 'T')) {
        state.write().toggle_raw_token_trace();
        if let Some(tx) = cmd_tx {
            let _ = tx.send(UiToWorkerMsg::UiMutation(
                UiLocalMutation::ToggleRawTokenTrace,
            ));
        }
        return;
    }
    match code {
        KeyCode::PageUp => return left_scroll.write().scroll_by(-10),
        KeyCode::PageDown => return left_scroll.write().scroll_by(10),
        KeyCode::Up if shift => return left_scroll.write().scroll_by(-3),
        KeyCode::Down if shift => return left_scroll.write().scroll_by(3),
        _ => {}
    }
    if ctrl {
        match code {
            KeyCode::Char('u' | 'U') => {
                composer.write().delete_to_start();
                history.write().reset_navigation();
            }
            KeyCode::Char('w' | 'W') => {
                composer.write().delete_word_back();
                history.write().reset_navigation();
            }
            KeyCode::Char('a' | 'A') => composer.write().move_home(),
            KeyCode::Char('e' | 'E') => composer.write().move_end(),
            _ => {}
        }
        return;
    }
    if alt {
        return;
    }
    match code {
        KeyCode::Char(ch) => {
            composer.write().insert_char(ch);
            history.write().reset_navigation();
            status_hint.set(None);
        }
        KeyCode::Backspace => {
            composer.write().backspace();
            history.write().reset_navigation();
        }
        KeyCode::Delete => {
            composer.write().delete_forward();
            history.write().reset_navigation();
        }
        KeyCode::Left => composer.write().move_left(),
        KeyCode::Right => composer.write().move_right(),
        KeyCode::Home => composer.write().move_home(),
        KeyCode::End => composer.write().move_end(),
        KeyCode::Up => {
            let current = composer.read().text.clone();
            if let Some(recalled) = history.write().prev(&current) {
                composer.write().set_text_at_end(recalled);
            }
        }
        KeyCode::Down => {
            if let Some(recalled) = history.write().next_entry() {
                composer.write().set_text_at_end(recalled);
            }
        }
        KeyCode::Enter => submit_composer_enter(
            state,
            composer,
            history,
            active_ask,
            status_hint,
            should_exit,
            left_scroll,
            cmd_tx,
        ),
        _ => {}
    }
}

fn dispatch_structured_ask_key(
    code: KeyCode,
    active_ask: &mut State<Option<ActiveAskSession>>,
    status_hint: &mut State<Option<String>>,
) -> bool {
    let mut ask_guard = active_ask.write();
    let Some(session) = ask_guard.as_mut() else {
        return false;
    };
    if session.uses_composer_input() {
        return false;
    }
    match code {
        KeyCode::Up => session.move_up(),
        KeyCode::Down => session.move_down(),
        KeyCode::Enter => {
            if let Some(ans) = session.resolve_enter_choice() {
                match session.reply_tx.try_send(Some(ans)) {
                    Ok(()) => *ask_guard = None,
                    Err(TrySendError::Closed(_)) => {
                        *ask_guard = None;
                        status_hint.set(Some("Session worker disconnected".to_string()));
                    }
                    Err(TrySendError::Full(_)) => {
                        status_hint.set(Some(
                            "Confirmation channel busy — press Enter again".to_string(),
                        ));
                    }
                }
            }
        }
        _ => {}
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn submit_composer_enter(
    state: &mut State<TwoPaneTuiState>,
    composer: &mut State<ComposerBuffer>,
    history: &mut State<PromptHistory>,
    active_ask: &mut State<Option<ActiveAskSession>>,
    status_hint: &mut State<Option<String>>,
    should_exit: &mut State<bool>,
    left_scroll: &mut Ref<ScrollViewHandle>,
    cmd_tx: Option<&mpsc::UnboundedSender<UiToWorkerMsg>>,
) {
    let trimmed = composer.read().text.trim().to_string();
    if trimmed.is_empty() {
        return;
    }
    {
        let mut ask_guard = active_ask.write();
        if let Some(ask) = ask_guard.as_ref() {
            let reply = match ask.parse_composer_submission(&trimmed) {
                Ok(reply) => reply,
                Err(err) => {
                    status_hint.set(Some(err.to_string()));
                    return;
                }
            };
            match ask.reply_tx.try_send(Some(reply)) {
                Ok(()) => {
                    *ask_guard = None;
                    drop(ask_guard);
                    composer.write().clear();
                    status_hint.set(None);
                }
                Err(TrySendError::Closed(_)) => {
                    *ask_guard = None;
                    status_hint.set(Some("Session worker disconnected".to_string()));
                }
                Err(TrySendError::Full(_)) => {
                    status_hint.set(Some("Reply channel busy — press Enter again".to_string()));
                }
            }
            return;
        }
    }
    if state.read().is_streaming {
        status_hint.set(Some(
            "Turn in progress — press Esc or Ctrl+C to cancel first".to_string(),
        ));
        return;
    }
    let is_quit = matches!(parse_repl_command(&trimmed), ReplCommand::Quit);
    if let Some(tx) = cmd_tx {
        match tx.send(UiToWorkerMsg::SubmitInput(trimmed.clone())) {
            Ok(()) => {
                history.write().push(&trimmed);
                composer.write().clear();
                status_hint.set(None);
                left_scroll.write().scroll_to_bottom();
            }
            Err(_) => {
                if is_quit {
                    should_exit.set(true);
                } else {
                    status_hint.set(Some("Session worker disconnected".to_string()));
                }
            }
        }
    } else {
        history.write().push(&trimmed);
        composer.write().clear();
        status_hint.set(None);
        left_scroll.write().scroll_to_bottom();
        if is_quit {
            should_exit.set(true);
        }
    }
}

fn handle_escape_key(
    state: &mut State<TwoPaneTuiState>,
    composer: &mut State<ComposerBuffer>,
    history: &mut State<PromptHistory>,
    active_ask: &mut State<Option<ActiveAskSession>>,
    status_hint: &mut State<Option<String>>,
    cmd_tx: Option<&mpsc::UnboundedSender<UiToWorkerMsg>>,
    cancel: Option<&TurnCancelSignal>,
) {
    let mut ask_guard = active_ask.write();
    if let Some(session) = ask_guard.as_mut() {
        match &mut session.kind {
            ActiveAskKind::WriteConfirm { revise_mode, .. } if *revise_mode => {
                *revise_mode = false;
                return;
            }
            ActiveAskKind::WriteConfirm { .. } | ActiveAskKind::Clarify => {}
        }
        if let Some(taken) = ask_guard.take() {
            let _ = taken.reply_tx.try_send(None);
        }
        if let Some(c) = cancel {
            c.trigger();
        }
        status_hint.set(Some("Cancelled confirmation prompt".to_string()));
        return;
    }
    drop(ask_guard);

    if state.read().is_streaming {
        if let Some(c) = cancel {
            c.trigger();
        }
        status_hint.set(Some("Cancelling turn...".to_string()));
    } else if !composer.read().is_empty() {
        composer.write().clear();
        history.write().reset_navigation();
        status_hint.set(None);
    } else if state.read().effective_sidebar_mode() != SidebarMode::Hidden {
        state.write().set_sidebar_mode(SidebarMode::Hidden);
        if let Some(tx) = cmd_tx {
            let _ = tx.send(UiToWorkerMsg::UiMutation(UiLocalMutation::SetSidebarMode(
                SidebarMode::Hidden,
            )));
        }
    } else {
        status_hint.set(Some(
            "Esc never exits — use /quit or Ctrl+D on empty input".to_string(),
        ));
    }
}
