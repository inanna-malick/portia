//! Handlers for `repl` and `tui` (supporting both `feature = "tui"` and `--no-default-features`).

use crate::cli_commands::WorkerRuntimeArgs;
use anyhow::{bail, Result};
#[cfg(feature = "tui")]
use std::io;

#[cfg(feature = "tui")]
pub fn repl_subcommand(db: &str, runtime: WorkerRuntimeArgs, tui: bool) -> Result<()> {
    use crate::cli_commands::session_init::{init_sql_worker_session, InitializedSqlSession};
    use super::repl_controller::SessionRenderMode;
    use crate::tui::{
        detect_terminal_size, render_two_pane_tui_frame, run_iocraft_tui_session,
        spawn_session_actor,
    };
    use std::io::IsTerminal;

    let InitializedSqlSession {
        mut driver,
        mut tui_state,
        mut worker,
        read_only,
        max_turns,
        ask_reply,
    } = init_sql_worker_session(db, runtime)?;
    let ask_reply_str = ask_reply.as_deref();
    if io::stdin().is_terminal() && io::stdout().is_terminal() && !tui {
        tui_state.set_debug_sidebar(false);
        let actor = spawn_session_actor(driver, worker, tui_state, max_turns, ask_reply);
        return run_iocraft_tui_session(actor, false, None);
    }
    let (w, h) = detect_terminal_size();
    let render_mode = if tui {
        println!("{}", render_two_pane_tui_frame(&tui_state, w, h, true));
        SessionRenderMode::SnapshotTui { width: w, height: h }
    } else {
        SessionRenderMode::JsonStdout
    };
    eprintln!(
        "portia-cli REPL attached to {:?} (model={}, read_only={}, yolo={}, max_turns={}, session_memory=stateful (type '/x', '/rows', '/export', '/status', '/trace', 'reset', or 'quit'))",
        &tui_state.db_path,
        tui_state.model_name,
        read_only,
        tui_state.is_yolo(),
        max_turns
    );
    drive_stdio_repl_loop(
        &mut driver,
        &mut worker,
        &mut tui_state,
        max_turns,
        ask_reply_str,
        render_mode,
    )
}

#[cfg(not(feature = "tui"))]
pub fn repl_subcommand(db: &str, runtime: WorkerRuntimeArgs, tui: bool) -> Result<()> {
    use crate::cli_commands::run_cmd::MISSING_TUI_FEATURE_MSG;
    use crate::cli_commands::session_init::init_headless_sql_worker_session;
    use crate::cli_commands::{format_human_readable_session_events, parse_repl_command, LineInputFrontend, ReplCommand};
    use crate::worker::run_headless_turn_sequence_with_policy_into;
    use portia_runtime::SessionResetPolicy;

    if tui {
        bail!("{MISSING_TUI_FEATURE_MSG}");
    }
    let mut session = init_headless_sql_worker_session(db, runtime)?;
    let ask_reply_str = session.ask_reply.as_deref();
    eprintln!(
        "portia-cli headless REPL attached to {:?} (model={}, read_only={}, yolo={}, max_turns={}; type '/status', '/reset', or '/quit')",
        session.redacted_db,
        session.normalized_model,
        session.write_policy.is_read_only(),
        session.write_policy.is_yolo(),
        session.max_turns
    );
    let mut reset_policy = SessionResetPolicy::ResetKvPreserveDbSession;
    let mut kv_has_tool_obs = false;
    let mut frontend = LineInputFrontend::new_repl_stdio();
    while let Some(line) = frontend.read_command_line("portia> ")? {
        match parse_repl_command(&line) {
            ReplCommand::Empty => {}
            ReplCommand::Quit => break,
            ReplCommand::Help => {
                eprintln!(
                    "[portia-cli] Headless REPL commands: /help, /status, /reset (/clear), /quit"
                );
            }
            ReplCommand::Status => {
                eprintln!(
                    "[portia-cli] Model: {} | Cartridge: {} | DB: {} (read_only={}, yolo={})",
                    session.normalized_model,
                    session.cartridge_label,
                    session.redacted_db,
                    session.write_policy.is_read_only(),
                    session.write_policy.is_yolo()
                );
            }
            ReplCommand::Reset => {
                reset_policy = SessionResetPolicy::ResetKvPreserveDbSession;
                session.driver.clear_session_candidate_rows();
                session.worker.reset_session()?;
                kv_has_tool_obs = false;
                eprintln!(
                    "[portia-cli] status=session_reset (model context cleared; DB state preserved)"
                );
            }
            ReplCommand::TuiSnapshot
            | ReplCommand::Tokens
            | ReplCommand::DebugSidebar
            | ReplCommand::ToggleExpandedDisplay
            | ReplCommand::SetRowLimit(_)
            | ReplCommand::ExportResults(_) => {
                bail!("{MISSING_TUI_FEATURE_MSG}");
            }
            ReplCommand::TaskPrompt(task_prompt) => {
                let mut events = Vec::new();
                let fe_cell = std::cell::RefCell::new(&mut frontend);
                let res = run_headless_turn_sequence_with_policy_into(
                    &mut session.driver,
                    &mut session.worker,
                    &task_prompt,
                    session.max_turns,
                    reset_policy,
                    &mut kv_has_tool_obs,
                    &mut events,
                    |widget, q| {
                        fe_cell
                            .borrow_mut()
                            .read_ask_reply(q, ask_reply_str, &widget)
                    },
                );
                reset_policy = if res.is_err() {
                    let _ = session.worker.reset_session();
                    kv_has_tool_obs = false;
                    SessionResetPolicy::ResetKvPreserveDbSession
                } else {
                    SessionResetPolicy::PreserveWarmSessionKv
                };
                if !events.is_empty() {
                    println!("{}", format_human_readable_session_events(&events));
                }
                if let Err(err) = res {
                    eprintln!("[portia-cli] error: {err:#}");
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "tui")]
pub fn tui_subcommand(
    db: &str,
    prompt: Option<String>,
    runtime: WorkerRuntimeArgs,
    inline: bool,
    width: Option<usize>,
    height: Option<usize>,
) -> Result<()> {
    use crate::cli_commands::session_init::{init_sql_worker_session, InitializedSqlSession};
    use super::line_input::read_interactive_ask_reply_from_reader_with_mode;
    use super::repl_controller::SessionRenderMode;
    use crate::tui::{
        detect_terminal_size, render_two_pane_tui_frame, run_iocraft_tui_session,
        run_live_worker_turn_sequence_with_widget_cancellable_into, spawn_session_actor,
    };
    use crate::worker::{summarize_session_outcome, SessionOutcomeStatus};
    use std::io::IsTerminal;

    let InitializedSqlSession {
        mut driver,
        mut tui_state,
        mut worker,
        read_only,
        max_turns,
        ask_reply,
    } = init_sql_worker_session(db, runtime)?;
    let ask_reply_str = ask_reply.as_deref();
    let (auto_w, auto_h) = detect_terminal_size();
    let (frame_w, frame_h) = (width.unwrap_or(auto_w), height.unwrap_or(auto_h));
    if io::stdin().is_terminal() && io::stdout().is_terminal() && width.is_none() && height.is_none()
    {
        tui_state.set_debug_sidebar(false);
        let actor = spawn_session_actor(driver, worker, tui_state, max_turns, ask_reply);
        return run_iocraft_tui_session(actor, inline, prompt);
    }
    if let Some(initial_p) = prompt {
        let stdin = io::stdin();
        let mut lock = stdin.lock();
        let db_ver_before = driver.db_version();
        let mut events = Vec::new();
        let res = run_live_worker_turn_sequence_with_widget_cancellable_into(
            &mut driver,
            &mut worker,
            &initial_p,
            max_turns,
            true,
            &mut false,
            None,
            Some(&mut tui_state),
            &mut events,
            |widget, q| {
                read_interactive_ask_reply_from_reader_with_mode(
                    &mut lock,
                    q,
                    ask_reply_str,
                    &widget,
                )
            },
            |_| {},
        );
        let receipt =
            summarize_session_outcome(&events, res.is_err(), db_ver_before, driver.db_version());
        println!("{}", render_two_pane_tui_frame(&tui_state, frame_w, frame_h, true));
        res?;
        if !matches!(
            receipt.status,
            SessionOutcomeStatus::Completed | SessionOutcomeStatus::Abstained
        ) {
            bail!(
                "Session exhausted max_turns ({}) without reaching terminal RESULT or ABSTAIN",
                max_turns
            );
        }
        return Ok(());
    }
    eprintln!(
        "portia-cli TUI attached to {:?} (model={}, read_only={}, yolo={}, max_turns={}, session_memory=stateful (type '/x', '/rows', '/export', '/status', '/trace', 'reset', or 'quit'))",
        &tui_state.db_path,
        tui_state.model_name,
        read_only,
        tui_state.is_yolo(),
        max_turns
    );
    println!("{}", render_two_pane_tui_frame(&tui_state, frame_w, frame_h, true));
    let render_mode = SessionRenderMode::SnapshotTui {
        width: frame_w,
        height: frame_h,
    };
    drive_stdio_repl_loop(
        &mut driver,
        &mut worker,
        &mut tui_state,
        max_turns,
        ask_reply_str,
        render_mode,
    )
}

#[cfg(not(feature = "tui"))]
pub fn tui_subcommand(
    _db: &str,
    _prompt: Option<String>,
    _runtime: WorkerRuntimeArgs,
    _inline: bool,
    _width: Option<usize>,
    _height: Option<usize>,
) -> Result<()> {
    bail!("{}", crate::cli_commands::run_cmd::MISSING_TUI_FEATURE_MSG)
}

#[cfg(feature = "tui")]
fn drive_stdio_repl_loop(
    driver: &mut crate::driver::LiveSqlSessionDriver,
    worker: &mut crate::worker::StdioQwenWorkerClient,
    tui_state: &mut crate::tui::TwoPaneTuiState,
    max_turns: usize,
    ask_reply_str: Option<&str>,
    render_mode: super::repl_controller::SessionRenderMode,
) -> Result<()> {
    use super::line_input::{parse_repl_command, LineInputFrontend};
    use super::repl_controller::execute_session_command;

    let mut needs_session_reset = true;
    let mut kv_has_tool_obs = false;
    let mut input_frontend = LineInputFrontend::new_repl_stdio();
    while let Some(line) = input_frontend.read_command_line("portia> ")? {
        if !execute_session_command(
            parse_repl_command(&line),
            driver,
            worker,
            tui_state,
            &mut needs_session_reset,
            &mut kv_has_tool_obs,
            max_turns,
            ask_reply_str,
            render_mode,
            &mut input_frontend,
        )? {
            break;
        }
    }
    Ok(())
}
