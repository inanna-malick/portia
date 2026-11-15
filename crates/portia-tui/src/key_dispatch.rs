//! Terminal keyboard & bracketed-paste event dispatch for [`super::app::PortiaTuiApp`].

use super::history::{ComposerBuffer, PromptHistory};
use super::repl_command::{parse_repl_command, ReplCommand};
use super::session_actor::{UiLocalMutation, UiToWorkerMsg};
use super::confirm_dock::{ActiveAskKind, ActiveAskSession};
use super::{SidebarMode, TwoPaneTuiState};
use iocraft::prelude::*;
use smol::channel::Sender as SmolSender;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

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
    cmd_tx: Option<&SmolSender<UiToWorkerMsg>>,
    cancel_flag: Option<&Arc<AtomicBool>>,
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
        }) => {
            if kind == KeyEventKind::Release {
                return;
            }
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
                cancel_flag,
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
    cmd_tx: Option<&SmolSender<UiToWorkerMsg>>,
    cancel_flag: Option<&Arc<AtomicBool>>,
) {
    let ctrl = modifiers.contains(KeyModifiers::CONTROL);
    let alt = modifiers.contains(KeyModifiers::ALT);
    let shift = modifiers.contains(KeyModifiers::SHIFT);

    if ctrl && matches!(code, KeyCode::Char('q' | 'Q')) {
        if let Some(f) = cancel_flag {
            f.store(true, Ordering::SeqCst);
        }
        if let Some(tx) = cmd_tx {
            let _ = tx.try_send(UiToWorkerMsg::Shutdown);
        }
        should_exit.set(true);
        return;
    }
    if ctrl
        && matches!(code, KeyCode::Char('d' | 'D'))
        && composer.read().is_empty()
        && !state.read().is_streaming
        && active_ask.read().is_none()
    {
        if let Some(tx) = cmd_tx {
            let _ = tx.try_send(UiToWorkerMsg::Shutdown);
        }
        should_exit.set(true);
        return;
    }

    if ctrl && matches!(code, KeyCode::Char('c' | 'C')) {
        if let Some(ask) = active_ask.write().take() {
            let _ = ask.reply_tx.try_send(None);
            if let Some(f) = cancel_flag {
                f.store(true, Ordering::SeqCst);
            }
            status_hint.set(Some("Cancelled confirmation prompt".to_string()));
        } else if state.read().is_streaming {
            if let Some(f) = cancel_flag {
                f.store(true, Ordering::SeqCst);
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
        handle_escape_key(state, composer, history, active_ask, status_hint, cmd_tx, cancel_flag);
        return;
    }

    let structured_ask_active = active_ask
        .read()
        .as_ref()
        .is_some_and(|a| !a.uses_composer_input());
    if structured_ask_active {
        match code {
            KeyCode::Up => active_ask.write().as_mut().unwrap().move_up(),
            KeyCode::Down => active_ask.write().as_mut().unwrap().move_down(),
            KeyCode::Char(' ') => active_ask
                .write()
                .as_mut()
                .unwrap()
                .toggle_current_checkbox(),
            KeyCode::Enter => {
                let mut guard = active_ask.write();
                if let Some(session) = guard.as_mut() {
                    if let Some(ans) = session.resolve_enter_choice() {
                        let _ = session.reply_tx.try_send(Some(ans));
                        *guard = None;
                    }
                }
            }
            _ => {}
        }
        return;
    }

    if ctrl && matches!(code, KeyCode::Char('t' | 'T')) {
        state.write().toggle_raw_token_trace();
        if let Some(tx) = cmd_tx {
            let _ = tx.try_send(UiToWorkerMsg::UiMutation(
                UiLocalMutation::ToggleRawTokenTrace,
            ));
        }
        return;
    }
    match code {
        KeyCode::PageUp => {
            left_scroll.write().scroll_by(-10);
            return;
        }
        KeyCode::PageDown => {
            left_scroll.write().scroll_by(10);
            return;
        }
        KeyCode::Up if shift => {
            left_scroll.write().scroll_by(-3);
            return;
        }
        KeyCode::Down if shift => {
            left_scroll.write().scroll_by(3);
            return;
        }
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
        KeyCode::Enter => {
            let trimmed = composer.read().text.trim().to_string();
            if trimmed.is_empty() {
                return;
            }
            if let Some(ask) = active_ask.write().take() {
                composer.write().clear();
                let _ = ask.reply_tx.try_send(Some(trimmed));
                return;
            }
            if state.read().is_streaming {
                status_hint.set(Some(
                    "Turn in progress — press Esc or Ctrl+C to cancel first".to_string(),
                ));
                return;
            }
            let is_quit = matches!(parse_repl_command(&trimmed), ReplCommand::Quit);
            history.write().push(&trimmed);
            composer.write().clear();
            status_hint.set(None);
            left_scroll.write().scroll_to_bottom();
            if let Some(tx) = cmd_tx {
                let _ = tx.try_send(UiToWorkerMsg::SubmitInput(trimmed));
            } else if is_quit {
                should_exit.set(true);
            }
        }
        _ => {}
    }
}

fn handle_escape_key(
    state: &mut State<TwoPaneTuiState>,
    composer: &mut State<ComposerBuffer>,
    history: &mut State<PromptHistory>,
    active_ask: &mut State<Option<ActiveAskSession>>,
    status_hint: &mut State<Option<String>>,
    cmd_tx: Option<&SmolSender<UiToWorkerMsg>>,
    cancel_flag: Option<&Arc<AtomicBool>>,
) {
    let mut ask_guard = active_ask.write();
    if let Some(session) = ask_guard.as_mut() {
        match &mut session.kind {
            ActiveAskKind::Permission {
                custom_text_mode, ..
            }
            | ActiveAskKind::MultiSelect {
                custom_text_mode, ..
            } => {
                if *custom_text_mode {
                    *custom_text_mode = false;
                    return;
                }
            }
            ActiveAskKind::Clarify => {}
        }
        let taken = ask_guard.take().expect("checked Some");
        let _ = taken.reply_tx.try_send(None);
        if let Some(f) = cancel_flag {
            f.store(true, Ordering::SeqCst);
        }
        status_hint.set(Some("Cancelled confirmation prompt".to_string()));
        return;
    }
    drop(ask_guard);

    if state.read().is_streaming {
        if let Some(f) = cancel_flag {
            f.store(true, Ordering::SeqCst);
        }
        status_hint.set(Some("Cancelling turn...".to_string()));
    } else if !composer.read().is_empty() {
        composer.write().clear();
        history.write().reset_navigation();
        status_hint.set(None);
    } else if state.read().effective_sidebar_mode() != SidebarMode::Hidden {
        state.write().set_sidebar_mode(SidebarMode::Hidden);
        if let Some(tx) = cmd_tx {
            let _ = tx.try_send(UiToWorkerMsg::UiMutation(UiLocalMutation::SetSidebarMode(
                SidebarMode::Hidden,
            )));
        }
    } else {
        status_hint.set(Some(
            "Esc never exits — use /quit or Ctrl+D on empty input".to_string(),
        ));
    }
}
