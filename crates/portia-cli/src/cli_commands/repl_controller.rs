//! Shared interactive REPL/TUI session command execution (`feature = "tui"`).

use super::{format_human_readable_session_events, LineInputFrontend, ReplCommand};
use crate::driver::LiveSqlSessionDriver;
use crate::tui::{
    detect_terminal_size, export_observation_to_path, format_surfaced_error_ansi,
    format_surfaced_error_note, parse_row_display_limit_arg, render_two_pane_tui_frame,
    InteractionItem, TwoPaneTuiState,
};
use crate::worker::{
    reset_interactive_sql_session, run_live_worker_turn_sequence_streaming_into,
    StdioQwenWorkerClient,
};
use anyhow::Result;

/// Output rendering mode for the unified REPL/TUI command controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionRenderMode {
    JsonStdout,
    SnapshotTui { width: usize, height: usize },
    LiveTui,
}

fn format_session_status_detail(state: &TwoPaneTuiState) -> String {
    let scale = state.model_scale_spec();
    let (guard_label, _) = crate::tui::theme_chrome::confirm_status_badge(state);
    format!(
        "Model: {} ({} · {}) | Orient: {} · Payload: {} | Cartridge: {} | DB: {} ({} tables · {}) | Context: {} tok, {} swaps (scales: 0.8b-base, 2b-base, 4b-base, 9b-base)",
        scale.canonical_family,
        scale.scale_badge,
        scale.format_architecture_summary(),
        scale.format_orient_slots(),
        scale.format_payload_slots(),
        state.cartridge_label,
        crate::tui::theme_chrome::db_basename(&state.db_path),
        state.tables.len(),
        guard_label,
        state.total_context_tokens,
        state.cartridge_switch_count
    )
}

#[allow(clippy::too_many_arguments)]
pub fn execute_session_command(
    cmd: ReplCommand,
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    tui_state: &mut TwoPaneTuiState,
    needs_session_reset: &mut bool,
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
            if render_mode == SessionRenderMode::LiveTui {
                tui_state.interactions.push(InteractionItem::HarnessNote {
                    title: "REPL/TUI Command Help".to_string(),
                    detail: help_msg.to_string(),
                });
            } else {
                eprintln!("[portia-cli] {help_msg}");
                emit_snapshot_if_needed(tui_state);
            }
            Ok(true)
        }
        ReplCommand::Status => {
            let detail = format_session_status_detail(tui_state);
            if render_mode == SessionRenderMode::LiveTui {
                tui_state.interactions.push(InteractionItem::HarnessNote {
                    title: format!("Session Status · {}", tui_state.model_scale_spec().scale_badge),
                    detail,
                });
            } else {
                eprintln!("[portia-cli] {detail}");
                emit_snapshot_if_needed(tui_state);
            }
            Ok(true)
        }
        ReplCommand::ToggleExpandedDisplay => {
            tui_state.expanded_display = !tui_state.expanded_display;
            let state_lbl = if tui_state.expanded_display {
                "ON (psql vertical ─[ RECORD k ]─ cards)"
            } else {
                "OFF (compact aligned Unicode box grid)"
            };
            tui_state.interactions.push(InteractionItem::HarnessNote {
                title: format!("Expanded Display (/x): {state_lbl}"),
                detail: "Applies immediately to all SQL result observations.".to_string(),
            });
            if render_mode != SessionRenderMode::LiveTui {
                eprintln!("[portia-cli] expanded_display={state_lbl}");
                emit_snapshot_if_needed(tui_state);
            }
            Ok(true)
        }
        ReplCommand::SetRowLimit(raw_arg) => {
            handle_set_row_limit(&raw_arg, tui_state, render_mode);
            emit_snapshot_if_needed(tui_state);
            Ok(true)
        }
        ReplCommand::ExportResults(path) => {
            handle_export_results(&path, tui_state, render_mode);
            emit_snapshot_if_needed(tui_state);
            Ok(true)
        }
        ReplCommand::DebugSidebar => {
            tui_state.toggle_raw_token_trace();
            emit_snapshot_if_needed(tui_state);
            Ok(true)
        }
        ReplCommand::Reset => {
            reset_interactive_sql_session(driver, worker, tui_state, needs_session_reset)?;
            if render_mode != SessionRenderMode::LiveTui {
                eprintln!("[portia-cli] status=session_reset (model conversation context cleared; database state preserved)");
            }
            emit_snapshot_if_needed(tui_state);
            Ok(true)
        }
        ReplCommand::Tokens => {
            tui_state.show_inline_token_ids = !tui_state.show_inline_token_ids;
            print_snapshot_unless_live(tui_state, render_mode);
            Ok(true)
        }
        ReplCommand::TuiSnapshot => {
            print_snapshot_unless_live(tui_state, render_mode);
            Ok(true)
        }
        ReplCommand::TaskPrompt(task_prompt) => {
            run_repl_task_prompt(
                &task_prompt,
                driver,
                worker,
                tui_state,
                needs_session_reset,
                max_turns,
                canned_ask_reply,
                render_mode,
                input_frontend,
            )?;
            Ok(true)
        }
    }
}

fn print_snapshot_unless_live(tui_state: &TwoPaneTuiState, render_mode: SessionRenderMode) {
    match render_mode {
        SessionRenderMode::JsonStdout => {
            let (w, h) = detect_terminal_size();
            println!("{}", render_two_pane_tui_frame(tui_state, w, h, true));
        }
        SessionRenderMode::SnapshotTui { width, height } => {
            println!("{}", render_two_pane_tui_frame(tui_state, width, height, true));
        }
        SessionRenderMode::LiveTui => {}
    }
}

fn handle_set_row_limit(raw_arg: &str, tui_state: &mut TwoPaneTuiState, render_mode: SessionRenderMode) {
    match parse_row_display_limit_arg(raw_arg) {
        Ok(limit) => {
            tui_state.row_display_limit = limit;
            let desc = limit.map_or_else(|| "all rows".to_string(), |n| format!("{n} rows"));
            tui_state.interactions.push(InteractionItem::HarnessNote {
                title: format!("Row Display Limit -> {desc}"),
                detail: "Updated result table row cap.".to_string(),
            });
            if render_mode != SessionRenderMode::LiveTui {
                eprintln!("[portia-cli] row_display_limit={desc}");
            }
        }
        Err(err) => {
            tui_state.interactions.push(InteractionItem::HarnessNote {
                title: "Invalid /rows Argument".to_string(),
                detail: err.to_string(),
            });
            if render_mode != SessionRenderMode::LiveTui {
                eprintln!("{}", format_surfaced_error_ansi(&err));
            }
        }
    }
}

fn handle_export_results(path: &std::path::Path, tui_state: &mut TwoPaneTuiState, render_mode: SessionRenderMode) {
    match tui_state.latest_tabular_observation() {
        Some(obs) => match export_observation_to_path(obs, path) {
            Ok((fmt, n_rows, n_cols)) => {
                let detail = format!("Exported {} ({n_rows} rows × {n_cols} cols) -> {}", fmt.label(), path.display());
                tui_state.interactions.push(InteractionItem::HarnessNote {
                    title: format!("Exported {}", fmt.label()),
                    detail: detail.clone(),
                });
                if render_mode != SessionRenderMode::LiveTui {
                    eprintln!("[portia-cli] {detail}");
                }
            }
            Err(err) => {
                tui_state.interactions.push(InteractionItem::HarnessNote {
                    title: "Export Failed".to_string(),
                    detail: err.to_string(),
                });
                if render_mode != SessionRenderMode::LiveTui {
                    eprintln!("{}", format_surfaced_error_ansi(&err));
                }
            }
        },
        None => {
            let msg = "No SQL result rows available in the session yet.";
            tui_state.interactions.push(InteractionItem::HarnessNote {
                title: "Nothing to Export".to_string(),
                detail: msg.to_string(),
            });
            if render_mode != SessionRenderMode::LiveTui {
                eprintln!("[portia-cli] {msg}");
            }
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
    max_turns: usize,
    canned_ask_reply: Option<&str>,
    render_mode: SessionRenderMode,
    input_frontend: &mut LineInputFrontend<'_>,
) -> Result<()> {
    let db_ver_before = driver.db_version();
    let mut events = Vec::new();
    let latest_tui_state = std::cell::RefCell::new(tui_state.clone());
    let frontend_cell = std::cell::RefCell::new(&mut *input_frontend);
    let res = run_live_worker_turn_sequence_streaming_into(
        driver,
        worker,
        task_prompt,
        max_turns,
        *needs_session_reset,
        Some(tui_state),
        &mut events,
        |q| {
            let snap = latest_tui_state.borrow().clone();
            let ask_mode = snap.ask_interaction_mode(q);
            frontend_cell
                .borrow_mut()
                .read_ask_reply(q, canned_ask_reply, ask_mode)
        },
        |state| {
            *latest_tui_state.borrow_mut() = state.clone();
        },
    );
    if driver.db_version() != db_ver_before {
        if let Ok(fresh_schema) = driver.inspect_schema() {
            tui_state.tables = fresh_schema;
        }
    }
    *needs_session_reset = false;
    if let Err(ref err) = res {
        let _ = worker.reset_session();
        *needs_session_reset = true;
        tui_state.rollback_streaming_turn();
        let (title, detail) = format_surfaced_error_note(err);
        tui_state
            .interactions
            .push(InteractionItem::HarnessNote { title, detail });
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
            if let Err(ref err) = res {
                eprintln!("{}", format_surfaced_error_ansi(err));
            }
        }
        SessionRenderMode::SnapshotTui { width, height } => {
            println!("{}", render_two_pane_tui_frame(tui_state, width, height, true));
            if let Err(ref err) = res {
                eprintln!("{}", format_surfaced_error_ansi(err));
            }
        }
        SessionRenderMode::LiveTui => {}
    }
    Ok(())
}
