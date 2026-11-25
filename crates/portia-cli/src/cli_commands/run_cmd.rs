//! Handlers for `inspect` and `run` (with headless `--no-default-features` support).

use super::session_init::init_headless_sql_worker_session;
use super::{read_interactive_ask_reply_from_reader_with_mode, WorkerRuntimeArgs};
use crate::driver::LiveSqlSessionDriver;
use crate::worker::{
    attach_session_error, run_headless_worker_session_with_widget_into, summarize_session_outcome,
    SessionOutcomeStatus,
};
use anyhow::{bail, Result};
use portia_sql::scrub_db_url_error;
use std::io;

#[cfg(not(feature = "tui"))]
pub(in crate::cli_commands) const MISSING_TUI_FEATURE_MSG: &str =
    "portia-cli was built without the `tui` Cargo feature";

pub fn inspect_subcommand(db: &str) -> Result<()> {
    let target = portia_sql::DbTarget::parse(db).map_err(|e| scrub_db_url_error(e, db))?;
    let driver = LiveSqlSessionDriver::open_target_with_policy(
        target,
        portia_core::SessionWritePolicy::ReadOnly,
    )
    .map_err(|e| scrub_db_url_error(e, db))?;
    let schema = driver
        .inspect_schema()
        .map_err(|e| scrub_db_url_error(e, db))?;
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
    if tui {
        #[cfg(feature = "tui")]
        {
            return run_subcommand_with_tui_snapshot(db, prompt, runtime);
        }
        #[cfg(not(feature = "tui"))]
        {
            bail!("{MISSING_TUI_FEATURE_MSG}");
        }
    }

    let mut session = init_headless_sql_worker_session(db, runtime)?;
    let ask_reply_str = session.ask_reply.as_deref();
    let ask_cb = |widget: crate::driver::AskInteractionMode, q: &str| -> Result<portia_core::SessionInterruptReply> {
        let stdin = io::stdin();
        let mut lock = stdin.lock();
        read_interactive_ask_reply_from_reader_with_mode(&mut lock, q, ask_reply_str, &widget)
    };
    let db_ver_before = session.driver.db_version();
    let mut transcript_events = Vec::new();
    let session_res = run_headless_worker_session_with_widget_into(
        &mut session.driver,
        &mut session.worker,
        prompt,
        session.max_turns,
        &mut transcript_events,
        ask_cb,
    );
    let mut receipt = summarize_session_outcome(
        &transcript_events,
        session_res.is_err(),
        db_ver_before,
        session.driver.db_version(),
    );
    attach_session_error(&mut receipt, session_res.as_ref().err());
    receipt.provenance = session.worker.provenance.clone();
    if summary_only {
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
            session.max_turns,
            receipt.status
        );
    }
    Ok(())
}

#[cfg(feature = "tui")]
fn run_subcommand_with_tui_snapshot(
    db: &str,
    prompt: &str,
    runtime: WorkerRuntimeArgs,
) -> Result<()> {
    use super::session_init::init_sql_worker_session;
    use crate::tui::{
        detect_terminal_size, render_two_pane_tui_frame,
        run_live_worker_turn_sequence_with_widget_cancellable_into,
    };

    let mut session = init_sql_worker_session(db, runtime)?;
    let ask_reply_str = session.ask_reply.as_deref();
    let db_ver_before = session.driver.db_version();
    let mut transcript_events = Vec::new();
    let session_res = run_live_worker_turn_sequence_with_widget_cancellable_into(
        &mut session.driver,
        &mut session.worker,
        prompt,
        session.max_turns,
        true,
        None,
        Some(&mut session.tui_state),
        &mut transcript_events,
        |widget, q| {
            let stdin = io::stdin();
            let mut lock = stdin.lock();
            read_interactive_ask_reply_from_reader_with_mode(&mut lock, q, ask_reply_str, &widget)
        },
        |_| {},
    );
    let receipt = summarize_session_outcome(
        &transcript_events,
        session_res.is_err(),
        db_ver_before,
        session.driver.db_version(),
    );
    let (w, h) = detect_terminal_size();
    println!("{}", render_two_pane_tui_frame(&session.tui_state, w, h, true));
    session_res?;
    if !matches!(
        receipt.status,
        SessionOutcomeStatus::Completed | SessionOutcomeStatus::Abstained
    ) {
        bail!(
            "Session exhausted max_turns ({}) without reaching terminal RESULT or ABSTAIN (status={})",
            session.max_turns,
            receipt.status
        );
    }
    Ok(())
}
