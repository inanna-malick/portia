use super::spawn_test_stdio_worker_for_turns;
use crate::*;
use portia_core::relay::RelayPhase;
use portia_core::{CartridgeBank, Mode};

#[test]
fn two_pane_tui_renders_interaction_and_annotated_context_window_with_cartridge_boundaries() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500);",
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
            Mode::Read,
            "Verify the committed wallet balance.",
            "SELECT credits FROM wallets WHERE wallet_id = 101;",
        ),
        (
            Mode::Result,
            "Report updated balance.",
            r#"{"rows": [{"credits": 550}], "summary": "Applied the 50-credit update."}"#,
        ),
    ]);

    let events = run_live_worker_session_with_tui(
        &mut driver,
        &mut worker,
        "Add 50 credits to Inanna's wallet.",
        8,
        Some(&mut tui_state),
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    )
    .unwrap();
    assert_eq!(events.len(), 5);

    assert!(tui_state.cartridge_switch_count >= 9);
    assert!(tui_state.total_context_tokens > 0);
    assert!(tui_state.context_spans.iter().any(|s| {
        s.cartridge_transition
            == Some((
                CartridgeBank::PrefillSegment(portia_core::PrefillSegmentKind::User),
                CartridgeBank::ThinkingStance,
            ))
    }));
    assert!(tui_state.context_spans.iter().any(|s| {
        s.cartridge_transition == Some((CartridgeBank::ThinkingStance, CartridgeBank::OrientTrunk))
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

    // Start at the opening epochs rather than following the most recent turn.
    tui_state.right_viewport = crate::tui::PaneScrollViewport {
        follow_tail: false,
        top_offset: 0,
    };
    let frame = render_two_pane_tui_frame(&tui_state, 180, 240, false);
    assert!(frame.contains("PANE 1: INTERACTION & SQLITE ENGINE"));
    assert!(frame.contains("PANE 2: CONTEXT WINDOW & CARTRIDGE BOUNDARIES"));
    assert!(frame.contains("──[>> LOADED Base W_0"));
    assert!(frame.contains("──[>> SWAPPED Base ──> Prefill:User"));
    assert!(frame.contains("──[>> SWAPPED PrefillSegment(User) ──> ThinkingStance"));
    assert!(frame.contains("──[>> SWAPPED ThinkingStance ──> OrientTrunk"));
    assert!(frame.contains("──[>> SWAPPED ModePlan(Read) ──> ModePayload(Read)"));
    assert!(frame.contains("──[<< DETACHED ModePayload(Read) ──> Base W_0"));
    assert!(frame.contains("──[>> SWAPPED ModePlan(Write) ──> ModePayload(Write)"));
    // These annotations must come from the scripted worker's actual tokens.
    assert!(
        frame.contains("RouterPen: first recorded token 100"),
        "{frame}"
    );
    assert!(frame.contains("«60 ]»"), "{frame}");

    let epochs = coalesce_cartridge_epochs(&tui_state.context_spans);
    assert!(epochs.len() >= 18);
    assert_eq!(epochs[0].bank, CartridgeBank::Base);
    assert_eq!(
        epochs[1].bank,
        CartridgeBank::PrefillSegment(portia_core::PrefillSegmentKind::User)
    );
    assert_eq!(epochs[2].bank, CartridgeBank::ThinkingStance);
    assert_eq!(epochs[3].bank, CartridgeBank::OrientTrunk);
    assert_eq!(epochs[4].bank, CartridgeBank::ModePlan(Mode::Probe));
    assert_eq!(epochs[5].bank, CartridgeBank::ModePayload(Mode::Probe));
    assert_eq!(epochs[6].bank, CartridgeBank::Base);

    let mut first_turn_phases: Vec<_> = tui_state
        .context_spans
        .iter()
        .filter_map(|span| match span.kind {
            crate::tui::ContextSpanKind::RelayPenSpan {
                turn_index: 0,
                phase,
                ..
            } => Some(phase),
            _ => None,
        })
        .collect();
    first_turn_phases.dedup();
    assert_eq!(
        first_turn_phases,
        [
            RelayPhase::TurnOpenPrefill,
            RelayPhase::ThinkingBody,
            RelayPhase::PostThinkingPrefill,
            RelayPhase::ModeLabel,
            RelayPhase::PostModePrefill,
            RelayPhase::PlanBody,
            RelayPhase::PostPlanPrefill,
            RelayPhase::PayloadBody,
            RelayPhase::TurnComplete,
        ]
    );

    let rack = summarize_loaded_cartridge_rack(&tui_state);
    assert_eq!(rack.len(), 4);
    assert!(rack[0].is_currently_mounted);
    assert_eq!(rack[1].mount_count, 5);
    assert_eq!(rack[2].mount_count, 10);
    assert_eq!(rack[3].bank_name, "ThinkingStance");
    assert_eq!(rack[3].mount_count, 5);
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
            r#"{"rows": [{"incident_id": "inc-01", "pop_code": "NRT-TOKYO-04", "lifecycle_state": "ACTIVE", "drop_rate_bps": 450}], "summary": "Verified."}"#,
        ),
    ]);

    let _ = run_live_worker_session_with_tui(
        &mut driver,
        &mut worker,
        cjk_prompt,
        4,
        Some(&mut tui_state),
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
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
