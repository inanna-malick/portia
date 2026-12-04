use super::make_test_session_event;
use crate::*;
use portia_core::relay::TypedTurnAction;
use portia_core::{CartridgeBank, Mode, WriteConfirmState};
use portia_sql::TableRowCount;

#[test]
fn extract_ask_interaction_mode_distinguishes_clarification_from_write_sql_confirm() {
    let input_json = r#"{"input": "What filter should we apply?"}"#;
    assert_eq!(
        extract_ask_interaction_mode(input_json),
        Some(AskInteractionMode::ConversationalClarify)
    );
    assert_eq!(
        extract_ask_interaction_mode("Which campaign would you like to inspect?"),
        None
    );

    let tui_state = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        vec![TableSchemaInfo::new("alpine_levain_campaigns", vec![]).with_row_count(TableRowCount::Exact(2))],
    );
    assert_eq!(
        tui_state.classify_coroutine_step_effect(0, Mode::Ask, "Which campaign(s) should we target?"),
        portia_sql::CoroutineStepEffect::YieldToPrompt
    );
    assert_eq!(
        tui_state.classify_coroutine_step_effect(
            1,
            Mode::Write,
            "UPDATE alpine_levain_campaigns SET altitude_m = 2500 WHERE campaign_id = 101;"
        ),
        portia_sql::CoroutineStepEffect::SuspendForGuiChoice {
            lead_in_prose: String::new(),
            gui_mode: AskInteractionMode::WriteSqlConfirm {
                sql: "UPDATE alpine_levain_campaigns SET altitude_m = 2500 WHERE campaign_id = 101;"
                    .to_string(),
            },
        }
    );
    assert_eq!(
        tui_state
            .clone()
            .with_write_policy(portia_core::SessionWritePolicy::YoloWrites)
            .classify_coroutine_step_effect(
                1,
                Mode::Write,
                "UPDATE alpine_levain_campaigns SET altitude_m = 2500 WHERE campaign_id = 101;"
            ),
        portia_sql::CoroutineStepEffect::AutoContinueDb
    );
}

#[test]
fn chitchat_ask_and_universal_write_confirmation_render_cleanly_in_tui_and_repl() {
    let mut chitchat_tui = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        vec![TableSchemaInfo::new("alpine_levain_campaigns", vec![]).with_row_count(TableRowCount::Exact(2))],
    )
    .with_debug_sidebar(true);
    chitchat_tui.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "hey there!".to_string(),
    });
    chitchat_tui
        .interactions
        .push(InteractionItem::AssistantTurn {
            turn_index: 0,
            mode: Mode::Ask,
            route: Mode::Ask.route_tag(),
            thinking: String::new(),
            plan: "Respond conversationally to greeting.".to_string(),
            payload: "Hi there! How can I help you today?".to_string(),
            result: None,
            single_pen_verified: PenScheduleVerification::Verified,
        });

    let chitchat_frame = render_two_pane_tui_frame(&chitchat_tui, 160, 45, false);
    assert!(chitchat_frame.contains("[OODA: DECIDE] Mode: Ask (route: <to_user>)"));
    assert!(chitchat_frame.contains("╰─ [OODA: Ask -> to_user] Assistant:"));
    assert!(chitchat_frame.contains("Hi there! How can I help you today?"));

    let chitchat_ev = vec![make_test_session_event(
        Mode::Ask,
        "Hi there! How can I help you today?",
        TypedTurnAction::AskUser {
            question: "Hi there! How can I help you today?".to_string(),
        },
        true,
        0,
    )];
    let chitchat_repl = format_human_readable_session_events(&chitchat_ev);
    assert!(chitchat_repl.contains("├─ [OODA: DECIDE] Mode: Ask · Chitchat (route: <to_user>)"));
    assert!(chitchat_repl.contains("╰─ [OODA: CHITCHAT -> to_user] Assistant:"));
    assert!(chitchat_repl.contains("     Hi there! How can I help you today?"));

    let mut write_ev = make_test_session_event(
        Mode::Write,
        "UPDATE alpine_levain_campaigns SET altitude_m = 2500 WHERE campaign_id = 101;",
        TypedTurnAction::WriteMutation {
            sql: "UPDATE alpine_levain_campaigns SET altitude_m = 2500 WHERE campaign_id = 101;"
                .to_string(),
        },
        true,
        1,
    );
    write_ev.observation.write_confirm = WriteConfirmState::Ready;
    write_ev.ask_widget = Some(AskInteractionMode::WriteSqlConfirm {
        sql: "UPDATE alpine_levain_campaigns SET altitude_m = 2500 WHERE campaign_id = 101;"
            .to_string(),
    });
    let write_repl = format_human_readable_session_events(&[write_ev]);
    assert!(write_repl.contains("├─ [OODA: DECIDE] Mode: Write · Confirmed (route: <sql>)"));
    assert!(write_repl.contains("├─ [OODA: ACT -> sql] SQL Write:"));
    assert!(write_repl.contains("├─ [OODA: OBSERVE <- DB] Applied (1 row(s) updated)"));

    let ask_badge = tui::format_cartridge_bank_badge(CartridgeBank::ModePayload(Mode::Ask));
    assert!(ask_badge.contains("ModePayload(Ask"));
    let rack = summarize_loaded_cartridge_rack(&chitchat_tui);
    assert!(rack[2].bank_name.contains("ModePayload(Ask"));
}
