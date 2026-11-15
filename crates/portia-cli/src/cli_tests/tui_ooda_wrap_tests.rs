use super::spawn_test_stdio_worker_for_turns;
use crate::*;
use portia_core::Mode;
use std::io;

#[test]
fn tui_word_wrap_ooda_stage_rendering_and_conversational_vs_steward_ask() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE alpine_levain_batches (
                batch_id INTEGER PRIMARY KEY,
                campaign_slug TEXT NOT NULL,
                poster_altitude_m INTEGER NOT NULL,
                policy_decision TEXT NOT NULL,
                lock_state TEXT NOT NULL
            );
            INSERT INTO alpine_levain_batches VALUES
                (1, 'chamonix-2026', 2450, 'ASK', 'CLEAR');",
        5,
    )
    .unwrap()
    .with_steward_policy_columns(["policy_decision"]);
    let mut tui_state = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    )
    .with_debug_sidebar(true)
    .with_steward_policy_columns(["policy_decision"]);

    let greeting_q = "Hi there! How can I help you today?";
    assert!(!driver.has_pending_steward_ask_row());
    assert!(!tui_state.has_pending_steward_ask_row());
    assert_eq!(
        driver.ask_interaction_mode(greeting_q),
        AskInteractionMode::ConversationalClarify
    );
    assert_eq!(
        tui_state.ask_interaction_mode(greeting_q),
        AskInteractionMode::ConversationalClarify
    );

    let mut free_text_frontend = LineInputFrontend::Buffered(Box::new(io::Cursor::new(
        &b"oh idk how's ur day going\n"[..],
    )));
    let free_text_reply = free_text_frontend
        .read_ask_reply(
            greeting_q,
            None,
            driver.ask_interaction_mode(greeting_q),
            &tui_state,
        )
        .unwrap();
    assert_eq!(free_text_reply, "oh idk how's ur day going");

    let ask_obs = driver.execute_turn(Mode::Ask, greeting_q, |_| Ok(free_text_reply.clone()));
    assert!(ask_obs.ok);
    assert_eq!(
        ask_obs.ask_reply,
        Some(AskUserReply::Clarification {
            clarification: "oh idk how's ur day going".to_string(),
        })
    );

    let open_table_q = "Which table would you like to inspect or update today?";
    assert_eq!(
        driver.ask_interaction_mode(open_table_q),
        AskInteractionMode::ConversationalClarify
    );
    let mut table_reply_frontend = LineInputFrontend::Buffered(Box::new(io::Cursor::new(
        &b"Look at alpine_levain_batches and explain its columns\n"[..],
    )));
    let table_reply = table_reply_frontend
        .read_ask_reply(
            open_table_q,
            None,
            driver.ask_interaction_mode(open_table_q),
            &tui_state,
        )
        .unwrap();
    assert_eq!(
        table_reply,
        "Look at alpine_levain_batches and explain its columns"
    );

    let mut worker = spawn_test_stdio_worker_for_turns(&[
        (
            Mode::Probe,
            "Probe alpine_levain_batches schema.",
            "DESCRIBE alpine_levain_batches;",
        ),
        (
            Mode::Read,
            "Inspect chamonix-2026 batch row and check poster_altitude_m and policy_decision.",
            "SELECT batch_id, campaign_slug, poster_altitude_m, policy_decision, lock_state FROM alpine_levain_batches WHERE campaign_slug = 'chamonix-2026';",
        ),
        (
            Mode::Ask,
            "Row has policy_decision = 'ASK'; request steward approval before updating poster_altitude_m.",
            "Row batch_id=1 requires steward permission. May we update poster_altitude_m to 2500?",
        ),
        (
            Mode::Write,
            "Steward granted approval; update poster_altitude_m to 2500.",
            "UPDATE alpine_levain_batches SET poster_altitude_m = 2500 WHERE batch_id = 1;",
        ),
        (
            Mode::Result,
            "Summarize applied update.",
            "# Batch Updated\nUpdated `poster_altitude_m` to 2500 for `chamonix-2026`.",
        ),
    ]);

    let events = run_live_worker_session_with_tui(
        &mut driver,
        &mut worker,
        "Update poster_altitude_m to 2500 for chamonix-2026.",
        8,
        Some(&mut tui_state),
        |_q| Ok("ALLOW".to_string()),
    )
    .unwrap();
    assert_eq!(events.len(), 5);
    assert_eq!(events[0].mode, Mode::Probe);
    assert_eq!(
        events[1].observation.steward_auth,
        portia_core::StewardAuthState::PendingAsk
    );
    assert!(matches!(
        tui_state.classify_turn_ask_interaction_mode(2, &events[2].payload),
        AskInteractionMode::StewardPermissionChoice { .. }
    ));
    assert_eq!(
        driver.steward_auth(),
        portia_core::StewardAuthState::Granted
    );
    assert!(driver.task_steward_grant_approved());
    assert!(!driver.has_pending_steward_ask_row());
    assert!(!tui_state.has_pending_steward_ask_row());

    let formatted_repl = format_human_readable_session_events(&events);
    assert!(formatted_repl.contains("├─ [OODA: ORIENT] Mode: READ (route: <sql>)"));
    assert!(formatted_repl.contains("├─ [OODA: DECIDE] Plan: Inspect chamonix-2026 batch row"));
    assert!(formatted_repl.contains("├─ [OODA: ACT -> sql] SQL READ:"));
    assert!(formatted_repl.contains("├─ [OODA: OBSERVE <- SQLite] 1 row(s):"));
    assert!(
        formatted_repl.contains("├─ [OODA: ORIENT] Mode: ASK · Structured-GUI (route: <to_user>)")
    );
    assert!(formatted_repl
        .contains("├─ [OODA: STRUCTURED-GUI -> to_user] Steward Authorization (Select 1):"));
    assert!(formatted_repl.contains("│      • ALLOW — Authorize database write"));
    assert!(formatted_repl.contains("│      • None of the above — enter text here..."));
    assert!(formatted_repl.contains("├─ [OODA: STEWARD REPLY] You: ALLOW"));
    assert!(formatted_repl.contains("├─ [OODA: ORIENT] Mode: WRITE (route: <sql>)"));
    assert!(formatted_repl.contains("├─ [OODA: OBSERVE <- SQLite] Applied (1 row(s) updated)"));
    assert!(formatted_repl.contains("╰─ [OODA: RESULT -> to_user] Assistant:"));

    for width in [120usize, 140usize, 180usize] {
        let plain = render_two_pane_tui_frame(&tui_state, width, 90, false);
        let ansi = render_two_pane_tui_frame(&tui_state, width, 90, true);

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
            plain.contains("[OODA: ORIENT] Mode: ASK · Structured-GUI"),
            "missing [OODA: ORIENT] Mode: ASK · Structured-GUI at width {width}"
        );
        assert!(
            plain.contains("[OODA: STRUCTURED-GUI -> to_user]"),
            "missing [OODA: STRUCTURED-GUI -> to_user] at width {width}"
        );
        assert!(
            plain.contains("[OODA: STEWARD REPLY] You:"),
            "missing [OODA: STEWARD REPLY] at width {width}"
        );
        assert!(
            plain.contains("[OODA: RESULT -> to_user] Assistant:"),
            "missing [OODA: RESULT -> to_user] at width {width}"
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
