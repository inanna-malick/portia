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
    let driver = LiveSqlSessionDriver::open(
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
    let db_ver_after = session.driver.db_version();
    let mut receipt = summarize_session_outcome(
        &transcript_events,
        session_res.is_err(),
        db_ver_before,
        db_ver_after,
    );
    attach_session_error(&mut receipt, session_res.as_ref().err());
    receipt.provenance = session.worker.provenance.clone();
    let non_terminal = session_res.is_ok()
        && !matches!(
            receipt.status,
            SessionOutcomeStatus::Completed | SessionOutcomeStatus::Abstained
        );
    let writes_committed = receipt.writes_committed;
    if (session_res.is_err() || non_terminal)
        && (writes_committed > 0 || session.driver.has_unverified_writes())
    {
        let _ = session.worker.reset_session();
        if writes_committed > 0 {
            eprintln!(
                "[portia-cli] Warning: turn interrupted after {writes_committed} committed write(s) (db_version {db_ver_before} -> {db_ver_after}); committed changes remain durable."
            );
        }
    }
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
fn reconcile_tui_run_outcome(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut crate::worker::StdioQwenWorkerClient,
    tui_state: &mut crate::tui::TwoPaneTuiState,
    receipt: &crate::worker::SessionSummaryReceipt,
    db_ver_before: u64,
    db_ver_after: u64,
    err: Option<&anyhow::Error>,
) -> Option<String> {
    use crate::tui::{format_surfaced_error_note, InteractionItem};

    let writes_committed = receipt.writes_committed;
    let has_unverified_writes = driver.has_unverified_writes();
    let non_terminal = err.is_none()
        && !matches!(
            receipt.status,
            SessionOutcomeStatus::Completed | SessionOutcomeStatus::Abstained
        );

    if db_ver_after != db_ver_before || err.is_some() {
        if let Ok(fresh_schema) = driver.inspect_schema() {
            tui_state.tables = fresh_schema;
        }
    }

    let durable_warning = ((err.is_some() || non_terminal) && writes_committed > 0).then(|| {
        format!(
            "Warning: turn interrupted after {writes_committed} committed write(s) (db_version {db_ver_before} -> {db_ver_after}); committed changes remain durable."
        )
    });

    if let Some(err) = err {
        let _ = worker.reset_session();
        tui_state.rollback_streaming_turn();
        let (title, detail) = format_surfaced_error_note(err);
        let detail = match &durable_warning {
            Some(warn) => format!("{warn}\n{detail}"),
            None => detail,
        };
        tui_state
            .interactions
            .push(InteractionItem::HarnessNote { title, detail });
    } else if non_terminal && (writes_committed > 0 || has_unverified_writes) {
        let _ = worker.reset_session();
        if let Some(ref warn) = durable_warning {
            tui_state.interactions.push(InteractionItem::HarnessNote {
                title: "Turn Interrupted".to_string(),
                detail: warn.clone(),
            });
        }
    }

    durable_warning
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
        &mut false,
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
    let db_ver_after = session.driver.db_version();
    let receipt = summarize_session_outcome(
        &transcript_events,
        session_res.is_err(),
        db_ver_before,
        db_ver_after,
    );
    let durable_warning = reconcile_tui_run_outcome(
        &mut session.driver,
        &mut session.worker,
        &mut session.tui_state,
        &receipt,
        db_ver_before,
        db_ver_after,
        session_res.as_ref().err(),
    );
    let (w, h) = detect_terminal_size();
    println!("{}", render_two_pane_tui_frame(&session.tui_state, w, h, true));
    if let Some(ref warn) = durable_warning {
        eprintln!("[portia-cli] {warn}");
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

#[cfg(all(test, feature = "tui"))]
mod tests {
    use super::*;
    use crate::cli_tests::spawn_test_stdio_worker_for_turns;
    use crate::tui::{
        render_two_pane_tui_frame, run_live_worker_turn_sequence_with_widget_cancellable_into,
        TwoPaneTuiState,
    };
    use portia_core::{Mode, SessionWritePolicy};

    #[test]
    fn run_tui_interrupted_after_committed_write_preserves_unverified_tables_and_emits_warning() {
        let mut driver = LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, status TEXT NOT NULL);
             INSERT INTO orders VALUES (1, 'pending');",
            SessionWritePolicy::YoloWrites,
        )
        .unwrap();
        let mut tui_state = TwoPaneTuiState::new(
            ":memory:",
            "Qwen/Qwen3.5-0.8B-Base",
            "portia_v3_unified_cartridge_08b.json",
            driver.inspect_schema().unwrap(),
        );
        let mut worker = spawn_test_stdio_worker_for_turns(&[
            (Mode::Probe, "Probe orders.", "DESCRIBE orders;"),
            (Mode::Read, "Read orders.", "SELECT order_id, status FROM orders;"),
            (
                Mode::Write,
                "Ship order 1.",
                "UPDATE orders SET status = 'shipped' WHERE order_id = 1;",
            ),
        ]);
        let db_ver_before = driver.db_version();
        let mut events = Vec::new();
        let res = run_live_worker_turn_sequence_with_widget_cancellable_into(
            &mut driver,
            &mut worker,
            "Ship order 1",
            5,
            true,
            &mut false,
            None,
            Some(&mut tui_state),
            &mut events,
            |_, _| unreachable!(),
            |_| {},
        );
        assert!(res.is_err());
        let db_ver_after = driver.db_version();
        let receipt = summarize_session_outcome(&events, true, db_ver_before, db_ver_after);
        let warn = reconcile_tui_run_outcome(
            &mut driver,
            &mut worker,
            &mut tui_state,
            &receipt,
            db_ver_before,
            db_ver_after,
            res.as_ref().err(),
        );
        let expected = "Warning: turn interrupted after 1 committed write(s) (db_version 0 -> 1); committed changes remain durable.";
        assert_eq!(warn.as_deref(), Some(expected));
        assert!(driver.has_unverified_writes());
        let rendered = render_two_pane_tui_frame(&tui_state, 160, 48, false);
        assert!(rendered.contains("committed changes remain durable"));
    }

    #[test]
    fn run_tui_external_sqlite_writer_during_failed_read_reports_zero_committed_writes() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let mut driver = LiveSqlSessionDriver::open(
            portia_sql::DbTarget::SqliteFile(tmp.path().into()),
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
        driver
            .execute_raw_setup(
                "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, status TEXT NOT NULL);
                 INSERT INTO orders VALUES (1, 'pending');",
            )
            .unwrap();
        let mut tui_state = TwoPaneTuiState::new(
            tmp.path().display().to_string(),
            "Qwen/Qwen3.5-0.8B-Base",
            "none",
            driver.inspect_schema().unwrap(),
        );
        let mut worker = spawn_test_stdio_worker_for_turns(&[
            (Mode::Probe, "Describe orders.", "DESCRIBE orders;"),
            (Mode::Read, "Read orders.", "SELECT order_id, status FROM orders;"),
        ]);
        let db_ver_before = driver.db_version();
        let mut events = Vec::new();
        let res = run_live_worker_turn_sequence_with_widget_cancellable_into(
            &mut driver,
            &mut worker,
            "Inspect orders",
            5,
            true,
            &mut false,
            None,
            Some(&mut tui_state),
            &mut events,
            |_, _| unreachable!(),
            |_| {},
        );
        assert!(res.is_err());

        // Concurrent external connection commits an INSERT before outcome reconciliation:
        let ext = LiveSqlSessionDriver::open(
            portia_sql::DbTarget::SqliteFile(tmp.path().into()),
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
        ext.backend()
            .execute_raw_setup("INSERT INTO orders VALUES (2, 'external');")
            .unwrap();

        let db_ver_after = driver.db_version();
        assert!(db_ver_after > db_ver_before);
        let receipt = summarize_session_outcome(&events, true, db_ver_before, db_ver_after);
        assert_eq!(receipt.writes_committed, 0);
        assert_eq!(receipt.status, SessionOutcomeStatus::FailedNoChanges);
        let warn = reconcile_tui_run_outcome(
            &mut driver,
            &mut worker,
            &mut tui_state,
            &receipt,
            db_ver_before,
            db_ver_after,
            res.as_ref().err(),
        );
        assert_eq!(warn, None);
    }
}
