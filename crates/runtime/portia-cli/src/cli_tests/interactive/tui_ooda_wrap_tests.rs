use super::spawn_test_stdio_worker_for_turns;
use crate::*;
use portia_core::{Mode, WriteConfirmState};
use std::io;

#[test]
fn tui_word_wrap_ooda_stage_rendering_and_conversational_vs_write_confirm() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE alpine_levain_batches (
                batch_id INTEGER PRIMARY KEY,
                campaign_slug TEXT NOT NULL,
                poster_altitude_m INTEGER NOT NULL
            );
            INSERT INTO alpine_levain_batches VALUES
                (1, 'chamonix-2026', 2450);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    let mut tui_state = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    )
    .with_debug_sidebar(true);

    let greeting_q = "Hi there! How can I help you today?";
    let mut free_text_frontend = LineInputFrontend::Buffered(Box::new(io::Cursor::new(
        &b"oh idk how's ur day going\n"[..],
    )));
    let free_text_reply = free_text_frontend
        .read_ask_reply(
            greeting_q,
            None,
            &AskInteractionMode::ConversationalClarify,
        )
        .unwrap();
    assert_eq!(free_text_reply, portia_core::SessionInterruptReply::ClarifyAnswer("oh idk how's ur day going".into()));

    let ask_obs = driver.execute_turn(Mode::Ask, greeting_q, |_| Ok(free_text_reply.clone()));
    assert!(ask_obs.ok);
    assert_eq!(
        ask_obs.ask_reply,
        Some(AskUserReply::Clarification {
            clarification: "oh idk how's ur day going".to_string(),
        })
    );

    let open_table_q = "Which table would you like to inspect or update today?";
    let mut table_reply_frontend = LineInputFrontend::Buffered(Box::new(io::Cursor::new(
        &b"Look at alpine_levain_batches and explain its columns\n"[..],
    )));
    let table_reply = table_reply_frontend
        .read_ask_reply(
            open_table_q,
            None,
            &AskInteractionMode::ConversationalClarify,
        )
        .unwrap();
    assert_eq!(
        table_reply,
        portia_core::SessionInterruptReply::ClarifyAnswer("Look at alpine_levain_batches and explain its columns".into())
    );

    let mut worker = spawn_test_stdio_worker_for_turns(&[
        (
            Mode::Probe,
            "Probe alpine_levain_batches schema.",
            "DESCRIBE alpine_levain_batches;",
        ),
        (
            Mode::Read,
            "Inspect chamonix-2026 batch row and check poster_altitude_m.",
            "SELECT batch_id, campaign_slug, poster_altitude_m FROM alpine_levain_batches WHERE campaign_slug = 'chamonix-2026';",
        ),
        (
            Mode::Write,
            "Update poster_altitude_m to 2500 for batch 1.",
            "UPDATE alpine_levain_batches SET poster_altitude_m = 2500 WHERE batch_id = 1;",
        ),
        (
            Mode::Read,
            "Verify batch 1 after the update.",
            "SELECT poster_altitude_m FROM alpine_levain_batches WHERE batch_id = 1;",
        ),
        (
            Mode::Result,
            "Summarize applied update.",
            r##"{"rows": [{"poster_altitude_m": 2500}], "summary": "# Batch Updated\nUpdated `poster_altitude_m` to 2500 for `chamonix-2026`."}"##,
        ),
    ]);

    let events = run_live_worker_session_with_tui(
        &mut driver,
        &mut worker,
        "Update poster_altitude_m to 2500 for chamonix-2026.",
        8,
        Some(&mut tui_state),
        |_sql| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    )
    .unwrap();
    assert_eq!(events.len(), 5);
    assert_eq!(events[0].mode, Mode::Probe);
    assert_eq!(events[1].mode, Mode::Read);
    assert_eq!(events[2].mode, Mode::Write);
    assert_eq!(
        events[2].ask_widget,
        Some(AskInteractionMode::WriteSqlConfirm {
            sql: "UPDATE alpine_levain_batches SET poster_altitude_m = 2500 WHERE batch_id = 1;"
                .to_string(),
        })
    );
    assert_eq!(driver.write_confirm_state(), WriteConfirmState::Ready);
    assert_eq!(tui_state.latest_write_confirm_state(), WriteConfirmState::Ready);

    let formatted_repl = format_human_readable_session_events(&events);
    assert!(formatted_repl.contains("├─ [OODA: ORIENT] Mode: READ (route: <sql>)"));
    assert!(formatted_repl.contains("├─ [OODA: DECIDE] Plan: Inspect chamonix-2026 batch row"));
    assert!(formatted_repl.contains("├─ [OODA: ACT -> sql] SQL READ:"));
    assert!(formatted_repl.contains("├─ [OODA: OBSERVE <- DB] 1 row(s):"));
    assert!(formatted_repl.contains("├─ [OODA: ORIENT] Mode: WRITE · Confirmed (route: <sql>)"));
    assert!(formatted_repl.contains("├─ [OODA: ACT -> sql] SQL WRITE:"));
    assert!(formatted_repl.contains("├─ [OODA: OBSERVE <- DB] Applied (1 row(s) updated)"));
    assert!(formatted_repl.contains("╰─ [OODA: RESULT -> result] Assistant:"));

    for width in [120usize, 140usize, 180usize] {
        let plain = render_two_pane_tui_frame(&tui_state, width, 120, false);
        let ansi = render_two_pane_tui_frame(&tui_state, width, 120, true);

        assert!(
            plain.contains("[OODA: INQUIRE] You:"),
            "missing [OODA: INQUIRE] at width {width}"
        );
        assert!(
            plain.contains("[OODA: ORIENT] Mode: READ (route: <sql>)"),
            "missing [OODA: ORIENT] Mode: READ at width {width}"
        );
        assert!(
            plain.contains("[OODA: DECIDE] Plan:"),
            "missing [OODA: DECIDE] Plan: at width {width}"
        );
        assert!(
            plain.contains("Inspect chamonix-2026"),
            "missing plan text at width {width}"
        );
        assert!(
            plain.contains("[OODA: ACT -> sql] SQL READ:"),
            "missing [OODA: ACT -> sql] at width {width}"
        );
        assert!(
            plain.contains("[OODA: ORIENT] Mode: WRITE · Confirm Breakpoint"),
            "missing [OODA: ORIENT] Mode: WRITE · Confirm Breakpoint at width {width}"
        );
        assert!(
            plain.contains("Out-of-Context Write Confirmation (ALLOW | DENY | REVISE)"),
            "missing Out-of-Context Write Confirmation banner at width {width}"
        );
        assert!(
            plain.contains("[OODA: RESULT -> result] Assistant:"),
            "missing [OODA: RESULT -> result] at width {width}"
        );
        assert!(
            !ansi.contains("\x1b[38;5;244m"),
            "ansi frame at width {width} must never contain Color::DarkGray (\\x1b[38;5;244m)"
        );
        assert!(
            plain.lines().any(|l| l.contains("Base W_0")),
            "expected intact 'Base W_0' on a single line at width {width}"
        );
        assert!(
            plain.lines().any(|l| l.contains("OrientTrunk")),
            "expected intact 'OrientTrunk' on a single line at width {width}"
        );
        assert!(
            plain.lines().any(|l| l.contains("poster_altitude_m")),
            "expected intact 'poster_altitude_m' on a single line at width {width}"
        );
    }
}
