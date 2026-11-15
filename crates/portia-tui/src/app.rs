//! Declarative `iocraft 0.9.5` root application (`PortiaTuiApp` & `PortiaWorkspaceSnapshot`),
//! supporting both `.fullscreen()` split-drawer mode and `--inline` native terminal scrollback mode.

use super::history::{ComposerBuffer, PromptHistory};
use super::key_dispatch::handle_terminal_event;
use super::session_actor::{SessionActorHandle, UiToWorkerMsg, WorkerToUiEvent};
use super::confirm_dock::{is_escape_choice, ActiveAskKind, ActiveAskSession, ConfirmDock};
use super::theme_chrome::{build_prompt_bar_title, HeaderStatusBar};
use super::workspace_view::build_composer_spans;
pub use super::workspace_view::{
    compute_pane_column_widths, PortiaWorkspaceSnapshot, PortiaWorkspaceSnapshotProps,
};
use super::TwoPaneTuiState;
use anyhow::Result;
use iocraft::prelude::*;
use smol::channel::{Receiver as SmolReceiver, Sender as SmolSender};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Props for [`PortiaTuiApp`].
#[derive(Default, Props)]
pub struct PortiaTuiAppProps {
    pub initial_state: TwoPaneTuiState,
    pub cmd_tx: Option<SmolSender<UiToWorkerMsg>>,
    pub event_rx: Option<SmolReceiver<WorkerToUiEvent>>,
    pub cancel_requested: Option<Arc<AtomicBool>>,
    pub inline_mode: bool,
    pub initial_prompt: Option<String>,
    pub fixed_size: Option<(u16, u16)>,
}

/// Live interactive `iocraft` agent harness root component.
#[component]
pub fn PortiaTuiApp(
    mut hooks: Hooks,
    props: &mut PortiaTuiAppProps,
) -> impl Into<AnyElement<'static>> {
    let mut system = hooks.use_context_mut::<SystemContext>();
    let (stdout, _stderr) = hooks.use_output();
    let (live_w, live_h) = hooks.use_terminal_size();
    let (term_w, term_h) = props.fixed_size.unwrap_or((live_w.max(80), live_h.max(24)));

    let state = hooks.use_state(|| props.initial_state.clone());
    let composer = hooks.use_state(ComposerBuffer::new);
    let history = hooks.use_state(PromptHistory::new);
    let active_ask = hooks.use_state(|| None::<ActiveAskSession>);
    let status_hint = hooks.use_state(|| None::<String>);
    let should_exit = hooks.use_state(|| false);

    let left_scroll = hooks.use_ref(ScrollViewHandle::default);
    let right_scroll = hooks.use_ref(ScrollViewHandle::default);

    let cmd_tx = props.cmd_tx.clone();
    let cancel_flag = props.cancel_requested.clone();
    let inline_mode = props.inline_mode;

    let rx_opt = props.event_rx.take();
    let init_prompt = props.initial_prompt.take();
    let boot_tx = cmd_tx.clone();
    let out_handle = stdout.clone();
    let mut st_bg = state;
    let mut ask_bg = active_ask;
    let mut hint_bg = status_hint;
    let mut exit_bg = should_exit;
    hooks.use_future(async move {
        if let (Some(p), Some(tx)) = (init_prompt, boot_tx) {
            let _ = tx.send(UiToWorkerMsg::SubmitInput(p)).await;
        }
        let Some(rx) = rx_opt else {
            return;
        };
        while let Ok(ev) = rx.recv().await {
            match ev {
                WorkerToUiEvent::StateSnapshot(snap) => {
                    let still_streaming = snap.is_streaming;
                    st_bg.set(*snap);
                    if !still_streaming {
                        hint_bg.set(None);
                    }
                }
                WorkerToUiEvent::AskRequested {
                    question,
                    ask_mode,
                    context_hint,
                    reply_tx,
                } => {
                    ask_bg.set(Some(ActiveAskSession::from_request(
                        question,
                        ask_mode,
                        context_hint,
                        reply_tx,
                    )));
                }
                WorkerToUiEvent::InlineTurnCompleted(block) => {
                    if inline_mode {
                        out_handle.println(block);
                    }
                }
                WorkerToUiEvent::ExitRequested => {
                    exit_bg.set(true);
                    break;
                }
            }
        }
    });

    let on_select_permission: Handler<usize> = Handler::from(move |idx: usize| {
        let mut ask_state = active_ask;
        let mut guard = ask_state.write();
        if let Some(session) = guard.as_mut() {
            if let ActiveAskKind::Permission { cursor, .. } = &mut session.kind {
                *cursor = idx;
            }
            if let Some(ans) = session.resolve_enter_choice() {
                if !matches!(
                    session.reply_tx.try_send(Some(ans)),
                    Err(smol::channel::TrySendError::Full(_))
                ) {
                    *guard = None;
                }
            }
        }
    });

    let on_toggle_multi: Handler<usize> = Handler::from(move |idx: usize| {
        let mut ask_state = active_ask;
        let mut guard = ask_state.write();
        if let Some(session) = guard.as_mut() {
            if let ActiveAskKind::MultiSelect {
                choices,
                checked,
                cursor,
                custom_text_mode,
            } = &mut session.kind
            {
                *cursor = idx;
                if choices.get(idx).is_some_and(|c| is_escape_choice(c)) {
                    *custom_text_mode = true;
                } else if let Some(slot) = checked.get_mut(idx) {
                    *slot = !*slot;
                }
            }
        }
    });

    let on_submit_multi: Handler<()> = Handler::from(move |()| {
        let mut ask_state = active_ask;
        let mut guard = ask_state.write();
        if let Some(session) = guard.as_mut() {
            if let Some(ans) = session.resolve_enter_choice() {
                if !matches!(
                    session.reply_tx.try_send(Some(ans)),
                    Err(smol::channel::TrySendError::Full(_))
                ) {
                    *guard = None;
                }
            }
        }
    });

    hooks.use_terminal_events({
        let cmd_tx = cmd_tx.clone();
        let cancel_flag = cancel_flag.clone();
        move |event| {
            handle_terminal_event(
                event,
                state,
                composer,
                history,
                active_ask,
                status_hint,
                should_exit,
                left_scroll,
                cmd_tx.as_ref(),
                cancel_flag.as_ref(),
            );
        }
    });

    if should_exit.get() {
        system.exit();
    }

    let composer_has_focus = active_ask
        .read()
        .as_ref()
        .is_none_or(ActiveAskSession::uses_composer_input);
    let cur_state = state.read().clone();
    let cur_composer = composer.read().clone();
    let cur_ask = active_ask.read().clone();
    let cur_hint = status_hint.read().clone();

    if inline_mode {
        let prompt_title = build_prompt_bar_title(&cur_state, cur_hint.as_deref());
        let inline_spans = build_composer_spans(&cur_composer, composer_has_focus);
        return element! {
            View(width: term_w as u32, flex_direction: FlexDirection::Column) {
                HeaderStatusBar(state: cur_state)
                ConfirmDock(
                    ask: cur_ask,
                    on_select_permission: on_select_permission,
                    on_toggle_multi: on_toggle_multi,
                    on_submit_multi: on_submit_multi,
                )
                View(
                    width: 100pct,
                    flex_direction: FlexDirection::Column,
                    border_style: BorderStyle::Round,
                    border_color: Color::Cyan,
                    padding_left: 1,
                    padding_right: 1,
                ) {
                    Text(content: prompt_title, color: Color::Cyan, weight: Weight::Bold)
                    View(width: 100pct, flex_direction: FlexDirection::Row, overflow: Overflow::Hidden) {
                        Text(content: "❯ ", color: Color::Cyan, weight: Weight::Bold)
                        View(flex_grow: 1.0_f32, overflow: Overflow::Hidden) {
                            MixedText(wrap: TextWrap::Wrap, contents: inline_spans)
                        }
                    }
                }
            }
        }
        .into_any();
    }

    element! {
        PortiaWorkspaceSnapshot(
            state: cur_state,
            total_width: term_w as usize,
            total_height: term_h as usize,
            composer: cur_composer,
            composer_has_focus: composer_has_focus,
            left_scroll_handle: Some(left_scroll),
            right_scroll_handle: Some(right_scroll),
            active_ask: cur_ask,
            on_select_permission: on_select_permission,
            on_toggle_multi: on_toggle_multi,
            on_submit_multi: on_submit_multi,
            status_hint: cur_hint,
        )
    }
    .into_any()
}

/// Launch the interactive `iocraft` TUI (`fullscreen` split-drawer by default, or native terminal
/// scrollback `.render_loop()` when `inline_mode == true`).
pub fn run_iocraft_tui_session(
    mut actor: SessionActorHandle,
    inline_mode: bool,
    initial_prompt: Option<String>,
) -> Result<()> {
    let initial_state = actor.initial_state.clone();
    let cmd_tx = actor.cmd_tx.clone();
    let event_rx = actor.event_rx.clone();
    let cancel_requested = Arc::clone(&actor.cancel_requested);

    let run_res = smol::block_on(async move {
        let mut el = element! {
            PortiaTuiApp(
                initial_state: initial_state,
                cmd_tx: Some(cmd_tx),
                event_rx: Some(event_rx),
                cancel_requested: Some(cancel_requested),
                inline_mode: inline_mode,
                initial_prompt: initial_prompt,
            )
        };
        if inline_mode {
            el.render_loop()
                .ignore_ctrl_c()
                .enable_bracketed_paste()
                .await
        } else {
            el.render_loop()
                .fullscreen()
                .ignore_ctrl_c()
                .enable_bracketed_paste()
                .await
        }
    });

    actor.shutdown();
    Ok(run_res?)
}
