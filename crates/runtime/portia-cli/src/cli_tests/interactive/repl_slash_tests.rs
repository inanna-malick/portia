use super::spawn_test_stdio_worker_for_turns;
use crate::*;
use portia_core::Mode;
use std::io;

#[test]
fn unified_repl_and_tui_command_controller_shares_single_input_owner() {
    assert_eq!(parse_repl_command("   "), ReplCommand::Empty);
    assert_eq!(parse_repl_command("quit"), ReplCommand::Quit);
    assert_eq!(parse_repl_command("\\q"), ReplCommand::Quit);
    assert_eq!(parse_repl_command("/help"), ReplCommand::Help);
    assert_eq!(parse_repl_command("/reset"), ReplCommand::Reset);
    assert_eq!(parse_repl_command("/trace"), ReplCommand::DebugSidebar);
    assert_eq!(
        parse_repl_command("schema"),
        ReplCommand::TaskPrompt("schema".to_string())
    );
    assert_eq!(parse_repl_command("tokens"), ReplCommand::Tokens);
    assert_eq!(parse_repl_command("tui"), ReplCommand::TuiSnapshot);
    assert_eq!(
        parse_repl_command("SELECT * FROM wallets;"),
        ReplCommand::TaskPrompt("SELECT * FROM wallets;".to_string())
    );

    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500);",
    )
    .unwrap();
    let mut tui_state = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    );
    let mut worker = spawn_test_stdio_worker_for_turns(&[
        (Mode::Probe, "Probe wallets.", "DESCRIBE wallets;"),
        (
            Mode::Read,
            "Read wallets.",
            "SELECT wallet_id, holder, credits FROM wallets;",
        ),
        (
            Mode::Result,
            "Return wallets.",
            r#"{"rows": [{"wallet_id": 101, "holder": "Inanna", "credits": 500}], "summary": "Verified."}"#,
        ),
    ]);
    let mut kv_has_tool_obs = false;
    let mut needs_reset = true;

    let scripted_stdin = b"tokens\nInspect wallets.\nreset\nquit\n";
    let mut frontend = LineInputFrontend::Buffered(Box::new(io::Cursor::new(&scripted_stdin[..])));
    let mut executed = Vec::new();
    while let Some(line) = frontend.read_command_line("portia> ").unwrap() {
        let cmd = parse_repl_command(&line);
        executed.push(cmd.clone());
        if !execute_session_command(
            cmd,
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
        .unwrap()
        {
            break;
        }
    }
    assert_eq!(
        executed,
        vec![
            ReplCommand::Tokens,
            ReplCommand::TaskPrompt("Inspect wallets.".to_string()),
            ReplCommand::Reset,
            ReplCommand::Quit,
        ]
    );
    assert!(!tui_state.show_inline_token_ids);
    assert!(tui_state.interactions.is_empty());
    assert!(needs_reset);
}

#[test]
fn slash_commands_and_init_time_multiscale_session_preserve_hidden_default_and_trace_toggle() {
    assert_eq!(
        resolve_default_cartridge_label_for_model("0.8b", &portia_core::CartridgeRequestSpec::AutoDefaultForModel),
        "portia_v3_unified_cartridge_08b.json (default)"
    );
    assert_eq!(
        resolve_default_cartridge_label_for_model("0.8b-base", &portia_core::CartridgeRequestSpec::AutoDefaultForModel),
        "portia_v3_unified_cartridge_08b_base.json (default)"
    );
    assert_eq!(
        resolve_default_cartridge_label_for_model("2b-base", &portia_core::CartridgeRequestSpec::AutoDefaultForModel),
        "portia_v3_unified_cartridge_2b_base.json (default)"
    );
    assert_eq!(
        resolve_default_cartridge_label_for_model("Qwen/Qwen3.5-4B-Base", &portia_core::CartridgeRequestSpec::AutoDefaultForModel),
        "portia_v3_unified_cartridge_4b_base.json (default)"
    );
    assert_eq!(
        resolve_default_cartridge_label_for_model("9b-base", &portia_core::CartridgeRequestSpec::AutoDefaultForModel),
        "portia_v3_unified_cartridge_9b_base.json (default)"
    );
    assert_eq!(
        resolve_default_cartridge_label_for_model("4b-base", &portia_core::CartridgeRequestSpec::UnpatchedBase),
        "none (Base W_0)"
    );

    assert_eq!(parse_repl_command("/help"), ReplCommand::Help);
    assert_eq!(parse_repl_command("/status"), ReplCommand::Status);
    assert_eq!(parse_repl_command("/trace"), ReplCommand::DebugSidebar);
    assert_eq!(parse_repl_command("/debug"), ReplCommand::DebugSidebar);
    assert_eq!(parse_repl_command("/clear"), ReplCommand::Reset);
    assert_eq!(parse_repl_command("/exit"), ReplCommand::Quit);
    for passthrough in [
        "/schema",
        "schema",
        "/model",
        "/model 2b-base",
        "/model 4b-base --cartridge /tmp/portia_4b.json",
    ] {
        assert_eq!(
            parse_repl_command(passthrough),
            ReplCommand::TaskPrompt(passthrough.to_string())
        );
    }

    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
         INSERT INTO wallets VALUES (101, 'Inanna', 500);",
    )
    .unwrap();
    let mut tui_state = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-4B-Base",
        resolve_default_cartridge_label_for_model("4b-base", &portia_core::CartridgeRequestSpec::AutoDefaultForModel),
        driver.inspect_schema().unwrap(),
    );
    assert_eq!(
        tui_state.effective_sidebar_mode(),
        tui::SidebarMode::Hidden
    );
    let mut worker = spawn_test_stdio_worker_for_turns(&[
        (
            Mode::Probe,
            "Probe wallets on 4B-Base worker.",
            "DESCRIBE wallets;",
        ),
        (
            Mode::Read,
            "Read wallets on 4B-Base worker.",
            "SELECT wallet_id, holder, credits FROM wallets;",
        ),
        (
            Mode::Result,
            "Summarize wallet balance on 4B-Base.",
            r#"{"rows": [], "summary": "Wallet 101 (Inanna) holds 500 credits on 4B-Base."}"#,
        ),
    ]);
    let mut kv_has_tool_obs = false;
    let mut needs_reset = true;
    let mut frontend = LineInputFrontend::Buffered(Box::new(io::Cursor::new(&b""[..])));

    for slash in ["/help", "/status", "/trace"] {
        let keep_going = execute_session_command(
            parse_repl_command(slash),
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
        assert!(keep_going);
    }
    assert_eq!(
        tui_state.effective_sidebar_mode(),
        tui::SidebarMode::RawTokenTrace
    );

    execute_session_command(
        parse_repl_command("/trace"),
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
    assert_eq!(
        tui_state.effective_sidebar_mode(),
        tui::SidebarMode::Hidden
    );

    let frame_4b = render_two_pane_tui_frame(&tui_state, 148, 34, false);
    assert!(frame_4b.contains("4B-Base"));
    assert!(frame_4b.contains("(L30)"));
    assert!(frame_4b.contains("[View: Full-Width]"));
    assert!(!frame_4b.contains("/model"));
    assert!(!frame_4b.contains("/schema"));

    execute_session_command(
        parse_repl_command("Check Inanna's wallet balance"),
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

    let after_turn_frame = render_two_pane_tui_frame(&tui_state, 148, 64, false);
    assert!(after_turn_frame.contains("Wallet 101 (Inanna) holds 500 credits on 4B-Base."));

    execute_session_command(
        parse_repl_command("/clear"),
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
    assert!(tui_state.interactions.is_empty());
    assert_eq!(tui_state.total_context_tokens, 0);
}
