//! Declarative `iocraft 0.9.5` root application (`PortiaTuiApp` & `PortiaWorkspaceSnapshot`),
//! supporting both `.fullscreen()` split-drawer mode and `--inline` native terminal scrollback mode,
//! driven cleanly on `tokio`.

pub mod ask_session;
pub mod chrome;
pub mod confirm_dock;
mod key_dispatch;
pub mod snapshot;
pub mod workspace_view;

pub use chrome::{confirm_status_badge, db_basename, HeaderStatusBar};
pub use confirm_dock::{ActiveAskKind, ActiveAskSession, ConfirmDock, WriteConfirmMenuChoice};
pub use snapshot::{
    detect_terminal_size, format_surfaced_error_ansi, format_surfaced_error_note,
    render_two_pane_tui_frame,
};
pub use workspace_view::{
    compute_pane_column_widths, PortiaWorkspaceSnapshot, PortiaWorkspaceSnapshotProps,
};

use crate::runtime::{
    next_ui_event, SessionActorHandle, TurnCancelSignal, UiToWorkerMsg, WorkerToUiEvent,
};
use crate::state::{ComposerBuffer, PromptHistory, TwoPaneTuiState};
use anyhow::{Context, Result};
use chrome::build_prompt_bar_title;
use iocraft::prelude::*;
use key_dispatch::handle_terminal_event;
use tokio::sync::mpsc;
use tokio::sync::mpsc::error::TrySendError;
use workspace_view::build_composer_spans;

/// Props for [`PortiaTuiApp`].
#[derive(Default, Props)]
pub struct PortiaTuiAppProps {
    pub initial_state: TwoPaneTuiState,
    pub cmd_tx: Option<mpsc::UnboundedSender<UiToWorkerMsg>>,
    pub event_rx: Option<mpsc::UnboundedReceiver<WorkerToUiEvent>>,
    pub cancel: Option<TurnCancelSignal>,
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
    let cancel_signal = props.cancel.clone();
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
            if st_bg
                .write()
                .apply_display_command(&portia_rpc::parse_repl_command(&p))
                .is_none()
            {
                let _ = tx.send(UiToWorkerMsg::SubmitInput(p));
            }
        }
        let Some(mut rx) = rx_opt else {
            return;
        };
        let mut pending = None;
        while let Some(ev) = next_ui_event(&mut rx, &mut pending).await {
            match ev {
                WorkerToUiEvent::StateSnapshot(snap) => {
                    let still_streaming = snap.is_streaming;
                    st_bg.write().session = *snap;
                    if !still_streaming {
                        hint_bg.set(None);
                        ask_bg.set(None);
                    }
                }
                WorkerToUiEvent::AskRequested {
                    question,
                    ask_mode,
                    reply_tx,
                } => {
                    ask_bg.set(Some(ActiveAskSession::from_request(
                        question, ask_mode, reply_tx,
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

    let on_select_write_option: Handler<WriteConfirmMenuChoice> =
        Handler::from(move |selected: WriteConfirmMenuChoice| {
            let mut ask_state = active_ask;
            let mut guard = ask_state.write();
            if let Some(session) = guard.as_mut() {
                if let ActiveAskKind::WriteConfirm { choice, .. } = &mut session.kind {
                    *choice = selected;
                }
                if let Some(ans) = session.resolve_enter_choice() {
                    if !matches!(
                        session.reply_tx.try_send(Some(ans)),
                        Err(TrySendError::Full(_))
                    ) {
                        *guard = None;
                    }
                }
            }
        });

    hooks.use_terminal_events({
        let cmd_tx = cmd_tx.clone();
        let cancel_signal = cancel_signal.clone();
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
                cancel_signal.as_ref(),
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
        let prompt_title = build_prompt_bar_title(
            &cur_state,
            cur_hint
                .as_deref()
                .or(cur_state.display_feedback.as_deref()),
        );
        let inline_spans = build_composer_spans(&cur_composer, composer_has_focus);
        return element! {
            View(width: term_w as u32, flex_direction: FlexDirection::Column) {
                HeaderStatusBar(state: cur_state)
                ConfirmDock(
                    ask: cur_ask,
                    on_select_write_option: on_select_write_option,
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
            on_select_write_option: on_select_write_option,
            status_hint: cur_hint,
        )
    }
    .into_any()
}

/// Launch the interactive `iocraft` TUI (`fullscreen` split-drawer by default, or native terminal
/// scrollback `.render_loop()` when `inline_mode == true`) on `tokio`.
pub fn run_iocraft_tui_session(
    mut actor: SessionActorHandle,
    inline_mode: bool,
    initial_prompt: Option<String>,
) -> Result<()> {
    let initial_state = actor.initial_state.clone();
    let cmd_tx = actor.cmd_tx.clone();
    let event_rx = actor.take_event_rx();
    let cancel = actor.cancel.clone();

    let render_fut = async move {
        let mut el = element! {
            PortiaTuiApp(
                initial_state: initial_state,
                cmd_tx: Some(cmd_tx),
                event_rx: event_rx,
                cancel: Some(cancel),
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
    };

    let run_res = match tokio::runtime::Handle::try_current() {
        Ok(handle)
            if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread =>
        {
            tokio::task::block_in_place(|| handle.block_on(render_fut))
        }
        Ok(_) | Err(_) => {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .context("failed building tokio runtime for iocraft TUI session")?;
            rt.block_on(render_fut)
        }
    };

    actor.shutdown();
    Ok(run_res?)
}
