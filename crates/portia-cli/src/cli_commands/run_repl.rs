//! Handlers for `inspect`, `run`, `repl`, and `tui`.

use super::session_init::{init_sql_worker_session, InitializedSqlSession};
use super::{
    execute_session_command, parse_repl_command, read_interactive_ask_reply_from_reader,
    LineInputFrontend, SessionRenderMode, WorkerRuntimeArgs,
};
use crate::driver::{AskDecision, LiveSqlSessionDriver};
use crate::tui::{
    detect_terminal_size, render_two_pane_tui_frame, run_iocraft_tui_session, spawn_session_actor,
    TwoPaneTuiState,
};
use crate::worker::{
    attach_session_error, run_live_worker_session_into, summarize_session_outcome,
    SessionOutcomeStatus, StdioQwenWorkerClient,
};
use anyhow::{bail, Result};
use std::io::{self, IsTerminal};

pub fn inspect_subcommand(db: &str) -> Result<()> {
    let target = portia_sql::DbTarget::parse(db)
        .map_err(|e| crate::mcp_cmd::workspace::scrub_secret_from_error(e, db))?;
    let driver = LiveSqlSessionDriver::open_target(target, 0, true)
        .map_err(|e| crate::mcp_cmd::workspace::scrub_secret_from_error(e, db))?;
    let schema = driver
        .inspect_schema()
        .map_err(|e| crate::mcp_cmd::workspace::scrub_secret_from_error(e, db))?;
    println!("{}", serde_json::to_string_pretty(&schema)?);
    Ok(())
}

pub fn run_subcommand(
    db: &str,
    prompt: &str,
    runtime: WorkerRuntimeArgs,
    summary_only: bool,
    tui: bool,
) -> Result<()> {
    let InitializedSqlSession {
        mut driver,
        mut tui_state,
        mut worker,
        max_turns,
        ask_reply,
        ..
    } = init_sql_worker_session(db, runtime)?;
    let ask_reply_str = ask_reply.as_ref().map(AskDecision::as_str);
    let ask_cb = |q: &str| -> Result<String> {
        let stdin = io::stdin();
        let mut lock = stdin.lock();
        read_interactive_ask_reply_from_reader(&mut lock, q, ask_reply_str)
    };
    let db_ver_before = driver.db_version();
    let mut transcript_events = Vec::new();
    let session_res = run_live_worker_session_into(
        &mut driver,
        &mut worker,
        prompt,
        max_turns,
        Some(&mut tui_state),
        &mut transcript_events,
        ask_cb,
    );
    let mut receipt = summarize_session_outcome(
        &transcript_events,
        session_res.is_err(),
        db_ver_before,
        driver.db_version(),
    );
    attach_session_error(&mut receipt, session_res.as_ref().err());
    receipt.provenance = worker.provenance.clone();
    if tui {
        let (w, h) = detect_terminal_size();
        println!("{}", render_two_pane_tui_frame(&tui_state, w, h, true));
    } else if summary_only {
        println!("{}", serde_json::to_string_pretty(&receipt)?);
    } else if !transcript_events.is_empty() || session_res.is_ok() {
        println!("{}", serde_json::to_string_pretty(&transcript_events)?);
    }
    session_res?;
    if !matches!(
        receipt.status,
        SessionOutcomeStatus::Completed | SessionOutcomeStatus::Abstained
    ) {
        bail!(
            "Session exhausted max_turns ({}) without reaching terminal RESULT or ABSTAIN (status={})",
            max_turns,
            receipt.status
        );
    }
    Ok(())
}

pub fn repl_subcommand(db: &str, runtime: WorkerRuntimeArgs, tui: bool) -> Result<()> {
    let InitializedSqlSession {
        mut driver,
        mut tui_state,
        mut worker,
        read_only,
        max_turns,
        ask_reply,
    } = init_sql_worker_session(db, runtime)?;
    let ask_reply_str = ask_reply.as_ref().map(AskDecision::as_str);
    if io::stdin().is_terminal() && io::stdout().is_terminal() && !tui {
        tui_state.set_debug_sidebar(false);
        let actor = spawn_session_actor(
            driver,
            worker,
            tui_state,
            max_turns,
            ask_reply_str.map(str::to_string),
        );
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
        "portia-cli REPL attached to {:?} (model={}, read_only={}, max_turns={}, session_memory=stateful (type '/x', '/rows', '/export', '/status', '/trace', 'reset', or 'quit'))",
        &tui_state.db_path, tui_state.model_name, read_only, max_turns
    );
    drive_stdio_repl_loop(&mut driver, &mut worker, &mut tui_state, max_turns, ask_reply_str, render_mode)
}

pub fn tui_subcommand(
    db: &str,
    prompt: Option<String>,
    runtime: WorkerRuntimeArgs,
    inline: bool,
    width: Option<usize>,
    height: Option<usize>,
) -> Result<()> {
    let InitializedSqlSession {
        mut driver,
        mut tui_state,
        mut worker,
        read_only,
        max_turns,
        ask_reply,
    } = init_sql_worker_session(db, runtime)?;
    let ask_reply_str = ask_reply.as_ref().map(AskDecision::as_str);
    let (auto_w, auto_h) = detect_terminal_size();
    let (frame_w, frame_h) = (width.unwrap_or(auto_w), height.unwrap_or(auto_h));
    if io::stdin().is_terminal() && io::stdout().is_terminal() && width.is_none() && height.is_none()
    {
        tui_state.set_debug_sidebar(false);
        let actor = spawn_session_actor(
            driver,
            worker,
            tui_state,
            max_turns,
            ask_reply_str.map(str::to_string),
        );
        return run_iocraft_tui_session(actor, inline, prompt);
    }
    if let Some(initial_p) = prompt {
        let stdin = io::stdin();
        let mut lock = stdin.lock();
        let db_ver_before = driver.db_version();
        let mut events = Vec::new();
        let res = run_live_worker_session_into(
            &mut driver,
            &mut worker,
            &initial_p,
            max_turns,
            Some(&mut tui_state),
            &mut events,
            |q| read_interactive_ask_reply_from_reader(&mut lock, q, ask_reply_str),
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
        "portia-cli TUI attached to {:?} (model={}, read_only={}, max_turns={}, session_memory=stateful (type '/x', '/rows', '/export', '/status', '/trace', 'reset', or 'quit'))",
        &tui_state.db_path, tui_state.model_name, read_only, max_turns
    );
    println!("{}", render_two_pane_tui_frame(&tui_state, frame_w, frame_h, true));
    let render_mode = SessionRenderMode::SnapshotTui {
        width: frame_w,
        height: frame_h,
    };
    drive_stdio_repl_loop(&mut driver, &mut worker, &mut tui_state, max_turns, ask_reply_str, render_mode)
}

fn drive_stdio_repl_loop(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    tui_state: &mut TwoPaneTuiState,
    max_turns: usize,
    ask_reply_str: Option<&str>,
    render_mode: SessionRenderMode,
) -> Result<()> {
    let mut needs_session_reset = true;
    let mut input_frontend = LineInputFrontend::new_repl_stdio();
    while let Some(line) = input_frontend.read_command_line("portia> ", tui_state)? {
        if !execute_session_command(
            parse_repl_command(&line),
            driver,
            worker,
            tui_state,
            &mut needs_session_reset,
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
