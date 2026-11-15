use super::spawn_test_stdio_worker_for_turns;
use crate::*;
use portia_core::{CartridgeBank, Mode};

#[test]
fn two_pane_tui_renders_interaction_and_annotated_context_window_with_cartridge_boundaries() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500);",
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

    let mut worker = spawn_test_stdio_worker_for_turns(&[
        (Mode::Probe, "Probe wallets schema.", "DESCRIBE wallets;"),
        (
            Mode::Read,
            "Read Inanna wallet row before updating.",
            "SELECT wallet_id, holder, credits FROM wallets WHERE holder = 'Inanna';",
        ),
        (
            Mode::Write,
            "Add 50 credits to wallet 101.",
            "UPDATE wallets SET credits = 550 WHERE wallet_id = 101;",
        ),
        (
            Mode::Result,
            "Report updated balance.",
            "{\"status\":\"APPLIED\",\"wallet_id\":101,\"credits\":550}",
        ),
    ]);

    let events = run_live_worker_session_with_tui(
        &mut driver,
        &mut worker,
        "Add 50 credits to Inanna's wallet.",
        8,
        Some(&mut tui_state),
        |_| Ok("ALLOW".to_string()),
    )
    .unwrap();
    assert_eq!(events.len(), 4);

    assert!(tui_state.cartridge_switch_count >= 9);
    assert!(tui_state.total_context_tokens > 0);
    assert!(tui_state.context_spans.iter().any(|s| {
        s.cartridge_transition
            == Some((
                CartridgeBank::PrefillSegment(portia_core::PrefillSegmentKind::User),
                CartridgeBank::OrientTrunk,
            ))
    }));
    assert!(tui_state.context_spans.iter().any(|s| {
        s.cartridge_transition
            == Some((
                CartridgeBank::ModePlan(Mode::Read),
                CartridgeBank::ModePayload(Mode::Read),
            ))
    }));
    assert!(tui_state.context_spans.iter().any(|s| {
        s.cartridge_transition
            == Some((CartridgeBank::ModePayload(Mode::Read), CartridgeBank::Base))
    }));

    let frame = render_two_pane_tui_frame(&tui_state, 180, 120, false);
    assert!(frame.contains("PANE 1: INTERACTION & SQLITE ENGINE"));
    assert!(frame.contains("PANE 2: CONTEXT WINDOW & CARTRIDGE BOUNDARIES"));
    assert!(frame.contains("──[>> LOADED PrefillSegment(User)"));
    assert!(frame.contains("──[>> SWAPPED PrefillSegment(User) ──> OrientTrunk"));
    assert!(frame.contains("──[>> SWAPPED ModePlan(Read) ──> ModePayload(READ)"));
    assert!(frame.contains("──[<< DETACHED ModePayload(Read) ──> Base W_0"));
    assert!(frame.contains("──[>> SWAPPED ModePlan(Write) ──> ModePayload(WRITE)"));
    assert!(frame.contains("248045"));
    assert!(frame.contains("18104"));

    let epochs = coalesce_cartridge_epochs(&tui_state.context_spans);
    assert!(epochs.len() >= 17);
    assert_eq!(
        epochs[0].bank,
        CartridgeBank::PrefillSegment(portia_core::PrefillSegmentKind::User)
    );
    assert_eq!(epochs[1].bank, CartridgeBank::OrientTrunk);
    assert_eq!(epochs[2].bank, CartridgeBank::ModePlan(Mode::Probe));
    assert_eq!(epochs[3].bank, CartridgeBank::ModePayload(Mode::Probe));
    assert_eq!(epochs[4].bank, CartridgeBank::Base);

    let rack = summarize_loaded_cartridge_rack(&tui_state);
    assert_eq!(rack.len(), 3);
    assert!(rack[0].is_currently_mounted);
    assert_eq!(rack[1].mount_count, 4);
    assert_eq!(rack[2].mount_count, 8);
}

#[test]
fn two_pane_tui_aligns_cjk_and_emoji_wide_characters_via_unicode_width() {
    use unicode_width::UnicodeWidthStr;

    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE bgp_incidents (
                incident_id TEXT PRIMARY KEY,
                pop_code TEXT NOT NULL,
                lifecycle_state TEXT NOT NULL,
                drop_rate_bps INT NOT NULL
             );
             INSERT INTO bgp_incidents VALUES ('inc-01', 'NRT-TOKYO-04', 'ACTIVE', 450);",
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

    let cjk_prompt =
        "ちょっと二日酔いだから、説明はシンプルにしてくれる？ NRT-TOKYO-04 の ACTIVE 行を確認して ⚡";
    let mut worker = spawn_test_stdio_worker_for_turns(&[
        (
            Mode::Probe,
            "bgp_incidents のスキーマを探索する。",
            "DESCRIBE bgp_incidents;",
        ),
        (
            Mode::Read,
            "日本語プロンプトから bgp_incidents の lifecycle_state = 'ACTIVE' を検索する。",
            "SELECT incident_id, pop_code, lifecycle_state, drop_rate_bps FROM bgp_incidents WHERE pop_code = 'NRT-TOKYO-04' AND lifecycle_state = 'ACTIVE';",
        ),
        (
            Mode::Result,
            "検索結果を報告する。",
            "{\"incident_id\":\"inc-01\",\"pop_code\":\"NRT-TOKYO-04\",\"lifecycle_state\":\"ACTIVE\",\"drop_rate_bps\":450}",
        ),
    ]);

    let _ = run_live_worker_session_with_tui(
        &mut driver,
        &mut worker,
        cjk_prompt,
        4,
        Some(&mut tui_state),
        |_| Ok("ALLOW".to_string()),
    )
    .unwrap();

    let target_width = 180usize;
    let target_height = 60usize;
    let plain_frame = render_two_pane_tui_frame(&tui_state, target_width, target_height, false);
    let ansi_frame = render_two_pane_tui_frame(&tui_state, target_width, target_height, true);

    assert!(plain_frame.contains("ちょっと二日酔いだから"));
    assert!(plain_frame.contains("NRT-TOKYO-04"));
    assert!(plain_frame.contains("PANE 1: INTERACTION & SQLITE ENGINE"));
    assert!(plain_frame.contains("PANE 2: CONTEXT WINDOW & CARTRIDGE BOUNDARIES"));
    assert!(ansi_frame.contains("\x1b["));

    let rows: Vec<&str> = plain_frame.lines().collect();
    assert_eq!(rows.len(), target_height);
    for (row_idx, row) in rows.iter().enumerate() {
        assert_eq!(
            UnicodeWidthStr::width(*row),
            target_width,
            "row {} display width mismatch: {:?}",
            row_idx,
            row
        );
    }
}
