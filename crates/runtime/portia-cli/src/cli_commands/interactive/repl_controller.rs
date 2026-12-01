//! Shared interactive REPL/TUI session command execution (`feature = "tui"`).

use crate::cli_commands::{format_human_readable_session_events, LineInputFrontend, ReplCommand};
use crate::driver::LiveSqlSessionDriver;
use crate::tui::runtime::run_live_worker_turn_sequence_with_reset_policy_into;
use crate::tui::{
    detect_terminal_size, export_observation_to_path,
    format_surfaced_error_ansi, format_surfaced_error_note,
    render_two_pane_tui_frame, InteractionItem, TwoPaneTuiState,
};
use crate::worker::{reset_interactive_sql_session, StdioQwenWorkerClient};
use anyhow::Result;
use portia_runtime::SessionOutcomeStatus;

/// Output rendering mode for the unified REPL/TUI command controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionRenderMode {
    JsonStdout,
    SnapshotTui { width: usize, height: usize },
}

#[allow(clippy::too_many_arguments)]
pub fn execute_session_command(
    cmd: ReplCommand,
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    tui_state: &mut TwoPaneTuiState,
    needs_session_reset: &mut bool,
    kv_has_tool_obs: &mut bool,
    max_turns: usize,
    canned_ask_reply: Option<&str>,
    render_mode: SessionRenderMode,
    input_frontend: &mut LineInputFrontend<'_>,
) -> Result<bool> {
    let emit_snapshot_if_needed = |state: &TwoPaneTuiState| {
        if let SessionRenderMode::SnapshotTui { width, height } = render_mode {
            println!("{}", render_two_pane_tui_frame(state, width, height, true));
        }
    };
    match cmd {
        ReplCommand::Empty => Ok(true),
        ReplCommand::Quit => Ok(false),
        ReplCommand::Help => {
            let help_msg = "Commands: /x, /rows <N|all>, /export <path.csv|path.json>, /status, /trace (/debug, Ctrl+T), /clear (/reset), /tokens, /tui, /quit (Ctrl+D)";
            eprintln!("[portia-cli] {help_msg}");
            emit_snapshot_if_needed(tui_state);
            Ok(true)
        }
        ReplCommand::Status
        | ReplCommand::ToggleExpandedDisplay
        | ReplCommand::SetRowLimit(_)
        | ReplCommand::DebugSidebar
        | ReplCommand::Tokens => {
            if let Some(feedback) = tui_state.apply_display_command(&cmd) {
                eprintln!("[portia-cli] {feedback}");
            }
            if matches!(cmd, ReplCommand::Tokens) {
                print_snapshot(tui_state, render_mode);
            } else {
                emit_snapshot_if_needed(tui_state);
            }
            Ok(true)
        }
        ReplCommand::ExportResults(path) => {
            handle_export_results(&path, tui_state);
            emit_snapshot_if_needed(tui_state);
            Ok(true)
        }
        ReplCommand::Reset => {
            reset_interactive_sql_session(driver, worker, tui_state, needs_session_reset, kv_has_tool_obs)?;
            eprintln!("[portia-cli] status=session_reset (model conversation context cleared; database state preserved)");
            emit_snapshot_if_needed(tui_state);
            Ok(true)
        }
        ReplCommand::TuiSnapshot => {
            print_snapshot(tui_state, render_mode);
            Ok(true)
        }
        ReplCommand::TaskPrompt(task_prompt) => {
            run_repl_task_prompt(
                &task_prompt,
                driver,
                worker,
                tui_state,
                needs_session_reset,
                kv_has_tool_obs,
                max_turns,
                canned_ask_reply,
                render_mode,
                input_frontend,
            )?;
            Ok(true)
        }
    }
}

fn print_snapshot(tui_state: &TwoPaneTuiState, render_mode: SessionRenderMode) {
    match render_mode {
        SessionRenderMode::JsonStdout => {
            let (w, h) = detect_terminal_size();
            println!("{}", render_two_pane_tui_frame(tui_state, w, h, true));
        }
        SessionRenderMode::SnapshotTui { width, height } => {
            println!("{}", render_two_pane_tui_frame(tui_state, width, height, true));
        }
    }
}

fn handle_export_results(path: &std::path::Path, tui_state: &mut TwoPaneTuiState) {
    match tui_state.latest_tabular_observation() {
        Some(obs) => match export_observation_to_path(obs, path) {
            Ok((fmt, n_rows, n_cols)) => {
                let detail = format!("Exported {} ({n_rows} rows × {n_cols} cols) -> {}", fmt.label(), path.display());
                tui_state.interactions.push(InteractionItem::HarnessNote {
                    title: format!("Exported {}", fmt.label()),
                    detail: detail.clone(),
                });
                eprintln!("[portia-cli] {detail}");
            }
            Err(err) => {
                tui_state.interactions.push(InteractionItem::HarnessNote {
                    title: "Export Failed".to_string(),
                    detail: err.to_string(),
                });
                eprintln!("{}", format_surfaced_error_ansi(&err));
            }
        },
        None => {
            let msg = "No SQL result rows available in the session yet.";
            tui_state.interactions.push(InteractionItem::HarnessNote {
                title: "Nothing to Export".to_string(),
                detail: msg.to_string(),
            });
            eprintln!("[portia-cli] {msg}");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_repl_task_prompt(
    task_prompt: &str,
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    tui_state: &mut TwoPaneTuiState,
    needs_session_reset: &mut bool,
    kv_has_tool_obs: &mut bool,
    max_turns: usize,
    canned_ask_reply: Option<&str>,
    render_mode: SessionRenderMode,
    input_frontend: &mut LineInputFrontend<'_>,
) -> Result<()> {
    let db_ver_before = driver.db_version();
    let mut events = Vec::new();
    let frontend_cell = std::cell::RefCell::new(&mut *input_frontend);
    let reset_policy = if *needs_session_reset {
        portia_runtime::SessionResetPolicy::ResetKvPreserveDbSession
    } else {
        portia_runtime::SessionResetPolicy::PreserveWarmSessionKv
    };
    let res = run_live_worker_turn_sequence_with_reset_policy_into(
        driver,
        worker,
        task_prompt,
        max_turns,
        reset_policy,
        kv_has_tool_obs,
        None,
        Some(tui_state),
        &mut events,
        |widget, q| {
            frontend_cell
                .borrow_mut()
                .read_ask_reply(q, canned_ask_reply, &widget)
        },
        |_| {},
    );
    let db_ver_after = driver.db_version();
    let writes_committed = events
        .iter()
        .filter(|ev| {
            ev.mode == portia_core::Mode::Write
                && portia_runtime::EpisodeObservation::write_committed(&ev.observation)
        })
        .count();
    let has_unverified_writes = driver.has_unverified_writes();

    if db_ver_after != db_ver_before || res.is_err() {
        if let Ok(fresh_schema) = driver.inspect_schema() {
            tui_state.tables = fresh_schema;
        }
    }
    let status = match &res {
        Ok(receipt) => receipt.status,
        Err(_) => {
            crate::tui::summarize_cli_session_outcome(&events, true, db_ver_before, db_ver_after)
                .status
        }
    };
    *needs_session_reset = false;
    let durable_warning = if res.is_err() && writes_committed > 0 {
        Some(format!(
            "Warning: turn interrupted after {writes_committed} committed write(s) (db_version {db_ver_before} -> {db_ver_after}); committed changes remain durable."
        ))
    } else {
        None
    };
    if let Err(ref err) = res {
        let _ = worker.reset_session();
        *kv_has_tool_obs = false;
        if writes_committed == 0 && !has_unverified_writes {
            driver.clear_session_candidate_rows();
        }
        *needs_session_reset = true;
        tui_state.rollback_streaming_turn();
        let (title, detail) = format_surfaced_error_note(err);
        let detail = match &durable_warning {
            Some(warn) => format!("{status}\n{warn}\n{detail}"),
            None => format!("{status}\n{detail}"),
        };
        tui_state
            .interactions
            .push(InteractionItem::HarnessNote { title, detail });
    }
    let terminal_note = match (&res, status) {
        (Ok(_), SessionOutcomeStatus::IncompleteTurnLimit) => {
            Some(format!("Reached the {max_turns}-turn limit."))
        }
        (Ok(_), SessionOutcomeStatus::FailedAfterChanges) => Some(format!(
            "Turn ended after {writes_committed} committed write(s) (db_version {db_ver_before} -> {db_ver_after}); committed changes remain durable."
        )),
        (Ok(_), SessionOutcomeStatus::FailedNoChanges) => {
            Some("Turn failed without changes.".to_string())
        }
        _ => None,
    };
    if let Some(detail) = &terminal_note {
        tui_state.interactions.push(InteractionItem::HarnessNote {
            title: status.to_string(),
            detail: detail.clone(),
        });
    }
    if let Ok(log_path) = std::env::var("PORTIA_SESSION_LOG") {
        let trimmed = log_path.trim();
        if !trimmed.is_empty() {
            let mut snap_copy = tui_state.clone();
            snap_copy.set_debug_sidebar(true);
            let _ = std::fs::write(
                trimmed,
                render_two_pane_tui_frame(&snap_copy, 180, 60, false),
            );
        }
    }
    match render_mode {
        SessionRenderMode::JsonStdout => {
            if !events.is_empty() {
                println!("{}", format_human_readable_session_events(&events));
            }
            if let Some(detail) = terminal_note {
                eprintln!("[portia-cli] {status}: {detail}");
            }
            if let Some(warn) = durable_warning {
                eprintln!("[portia-cli] {warn}");
            }
            if let Err(err) = res {
                eprintln!("[portia-cli] {status} {}", format_surfaced_error_ansi(&err));
            }
        }
        SessionRenderMode::SnapshotTui { width, height } => {
            println!("{}", render_two_pane_tui_frame(tui_state, width, height, true));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli_commands::parse_repl_command;
    use crate::cli_tests::spawn_test_stdio_worker_for_turns;
    use portia_core::{Mode, SessionWritePolicy};
    use std::io;

    #[test]
    fn repl_turn_limit_is_visible_and_preserves_the_session() {
        let mut driver = LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE items (id INTEGER PRIMARY KEY);",
            SessionWritePolicy::ReadOnly,
        )
        .unwrap();
        let mut worker = spawn_test_stdio_worker_for_turns(&[(
            Mode::Probe,
            "Inspect items.",
            "DESCRIBE items;",
        )]);
        let mut state = TwoPaneTuiState::new(
            ":memory:",
            "Qwen/Qwen3.5-0.8B-Base",
            "none",
            driver.inspect_schema().unwrap(),
        );
        let mut kv_has_tool_obs = false;
        let mut needs_reset = true;
        let mut frontend = LineInputFrontend::Buffered(Box::new(io::Cursor::new(&b""[..])));

        run_repl_task_prompt(
            "Inspect items",
            &mut driver,
            &mut worker,
            &mut state,
            &mut needs_reset,
            &mut kv_has_tool_obs,
            1,
            None,
            SessionRenderMode::SnapshotTui {
                width: 100,
                height: 30,
            },
            &mut frontend,
        )
        .unwrap();

        assert!(!needs_reset);
        assert!(state.interactions.iter().any(|item| matches!(
            item,
            InteractionItem::HarnessNote { title, detail }
                if title == SessionOutcomeStatus::IncompleteTurnLimit.as_str()
                    && detail == "Reached the 1-turn limit."
        )));
    }

    #[test]
    fn repl_interrupted_turn_after_committed_write_preserves_unverified_tables_and_warns() {
        let mut driver = LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, credits INT NOT NULL);
             INSERT INTO wallets VALUES (101, 500);",
            SessionWritePolicy::YoloWrites,
        )
        .unwrap();
        let mut tui_state = TwoPaneTuiState::new(
            ":memory:",
            "Qwen/Qwen3.5-0.8B-Base",
            "portia_v3_unified_cartridge_08b.json",
            driver.inspect_schema().unwrap(),
        );
        // Worker executes Probe -> Read -> Write (commits!) and then exhausts mid-episode (error):
        let mut worker = spawn_test_stdio_worker_for_turns(&[
            (Mode::Probe, "Probe wallets.", "DESCRIBE wallets;"),
            (
                Mode::Read,
                "Read wallets.",
                "SELECT wallet_id, credits FROM wallets;",
            ),
            (
                Mode::Write,
                "Update wallet 101.",
                "UPDATE wallets SET credits = 750 WHERE wallet_id = 101;",
            ),
        ]);
        let mut kv_has_tool_obs = false;
        let mut needs_reset = true;
        let mut frontend = LineInputFrontend::Buffered(Box::new(io::Cursor::new(&b""[..])));

        execute_session_command(
            parse_repl_command("Set wallet 101 credits to 750"),
            &mut driver,
            &mut worker,
            &mut tui_state,
            &mut needs_reset,
            &mut kv_has_tool_obs,
            5,
            None,
            SessionRenderMode::JsonStdout,
            &mut frontend,
        )
        .unwrap();

        assert_eq!(driver.db_version(), 1);
        assert!(
            needs_reset,
            "needs_session_reset must be true so ResetKvPreserveDbSession resets wiped worker KV while preserving SessionDbWriteLedger"
        );
        assert!(driver.has_unverified_writes());
        let expected_warn = "Warning: turn interrupted after 1 committed write(s) (db_version 0 -> 1); committed changes remain durable.";
        assert!(
            tui_state.interactions.iter().any(|item| matches!(
                item,
                InteractionItem::HarnessNote { detail, .. } if detail.contains(expected_warn)
            )),
            "expected durable-write warning in TUI interactions: {:?}",
            tui_state.interactions
        );

        // Next prompt on a fresh worker turn sequence with `needs_reset == false` preserves
        // discovered schema state (`wallets` remains probed so Turn-0 `Mode::Read` is legal without
        // re-probing) and observes the durable committed value `750`:
        let mut followup_worker = spawn_test_stdio_worker_for_turns(&[
            (
                Mode::Read,
                "Verify updated wallet.",
                "SELECT wallet_id, credits FROM wallets WHERE wallet_id = 101;",
            ),
            (
                Mode::Result,
                "Return verified wallet.",
                r#"{"rows":[{"wallet_id":101,"credits":750}],"summary":"Verified 750."}"#,
            ),
        ]);
        execute_session_command(
            parse_repl_command("Verify wallet 101"),
            &mut driver,
            &mut followup_worker,
            &mut tui_state,
            &mut needs_reset,
            &mut kv_has_tool_obs,
            4,
            None,
            SessionRenderMode::JsonStdout,
            &mut frontend,
        )
        .unwrap();
        let rendered = render_two_pane_tui_frame(&tui_state, 160, 48, false);
        assert!(rendered.contains("Verified 750."));
    }

    #[test]
    fn repl_reset_preserves_unverified_write_ledger_and_external_writer_emits_zero_false_warnings() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let mut driver = LiveSqlSessionDriver::open(
            portia_sql::DbTarget::SqliteFile(tmp.path().into()),
            SessionWritePolicy::YoloWrites,
        )
        .unwrap();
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

        // 1. Concurrent external SQLite writer inserts row 2 while Portia's turn fails with 0 Portia writes:
        let ext_db = crate::driver::LiveSqlSessionDriver::open(
            portia_sql::DbTarget::SqliteFile(tmp.path().into()),
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
        let mut fail_worker = spawn_test_stdio_worker_for_turns(&[]);
        let mut kv_has_tool_obs = false;
        let mut needs_reset = true;
        let mut frontend = LineInputFrontend::Buffered(Box::new(io::Cursor::new(&b""[..])));
        ext_db
            .backend()
            .execute_raw_setup("INSERT INTO orders VALUES (2, 'external');")
            .unwrap();

        execute_session_command(
            parse_repl_command("Inspect orders"),
            &mut driver,
            &mut fail_worker,
            &mut tui_state,
            &mut needs_reset,
            &mut kv_has_tool_obs,
            4,
            None,
            SessionRenderMode::JsonStdout,
            &mut frontend,
        )
        .unwrap();
        for item in &tui_state.interactions {
            if let InteractionItem::HarnessNote { detail, .. } = item {
                assert!(
                    !detail.contains("committed changes remain durable"),
                    "external SQLite write must NOT trigger durable-write warning: {detail}"
                );
            }
        }

        // 2. Portia commits `Mode::Write` on `orders`, fails before verifying, then user runs `/reset`:
        let mut write_worker = spawn_test_stdio_worker_for_turns(&[
            (Mode::Probe, "Show tables.", "SHOW TABLES;"),
            (Mode::Probe, "Describe orders.", "DESCRIBE orders;"),
            (Mode::Read, "Read orders.", "SELECT order_id, status FROM orders;"),
            (
                Mode::Write,
                "Ship order 1.",
                "UPDATE orders SET status = 'shipped' WHERE order_id = 1;",
            ),
        ]);
        execute_session_command(
            parse_repl_command("Ship order 1"),
            &mut driver,
            &mut write_worker,
            &mut tui_state,
            &mut needs_reset,
            &mut kv_has_tool_obs,
            5,
            None,
            SessionRenderMode::JsonStdout,
            &mut frontend,
        )
        .unwrap();
        assert!(driver.has_unverified_writes());

        let mut reset_worker = spawn_test_stdio_worker_for_turns(&[]);
        execute_session_command(
            parse_repl_command("/reset"),
            &mut driver,
            &mut reset_worker,
            &mut tui_state,
            &mut needs_reset,
            &mut kv_has_tool_obs,
            5,
            None,
            SessionRenderMode::JsonStdout,
            &mut frontend,
        )
        .unwrap();
        assert!(
            driver.has_unverified_writes(),
            "/reset must preserve SessionDbWriteLedger"
        );
        driver.mark_all_tables_probed().unwrap();
        let turn0_modes = driver.legal_modes().unwrap();
        assert!(!turn0_modes.as_slice().contains(&Mode::Write));
        assert!(!turn0_modes.as_slice().contains(&Mode::Result));
    }

    #[test]
    fn repl_interrupted_turn_without_writes_sets_needs_session_reset() {
        let mut driver = LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, credits INT NOT NULL);",
            portia_core::SessionWritePolicy::ConfirmWrites,
        )
        .unwrap();
        let mut tui_state = TwoPaneTuiState::new(
            ":memory:",
            "Qwen/Qwen3.5-0.8B-Base",
            "portia_v3_unified_cartridge_08b.json",
            driver.inspect_schema().unwrap(),
        );
        let mut worker = spawn_test_stdio_worker_for_turns(&[]);
        let mut kv_has_tool_obs = false;
        let mut needs_reset = false;
        let mut frontend = LineInputFrontend::Buffered(Box::new(io::Cursor::new(&b""[..])));

        execute_session_command(
            parse_repl_command("Inspect wallets"),
            &mut driver,
            &mut worker,
            &mut tui_state,
            &mut needs_reset,
            &mut kv_has_tool_obs,
            4,
            None,
            SessionRenderMode::JsonStdout,
            &mut frontend,
        )
        .unwrap();
        assert!(needs_reset);
    }
}
