use super::make_test_session_event;
use crate::*;
use portia_core::{CartridgeBank, Mode};

#[test]
fn extract_ask_interaction_mode_and_multirow_multiselect_disambiguation() {
    use crate::driver::{extract_ask_interaction_mode, NONE_OF_ABOVE_ENTER_TEXT_CHOICE};

    let multi_json = r#"{"multi": "Which campaigns?", "options": ["101", "102"]}"#;
    assert_eq!(
        extract_ask_interaction_mode(multi_json),
        Some(AskInteractionMode::MultiSelect {
            question: "Which campaigns?".to_string(),
            choices: vec![
                "101".to_string(),
                "102".to_string(),
                NONE_OF_ABOVE_ENTER_TEXT_CHOICE.to_string(),
            ],
        })
    );

    let select_json = r#"{"select": "Mode?", "options": ["Fast", "Safe"]}"#;
    assert_eq!(
        extract_ask_interaction_mode(select_json),
        Some(AskInteractionMode::StewardPermissionChoice {
            question: "Mode?".to_string(),
            choices: vec![
                "Fast".to_string(),
                "Safe".to_string(),
                NONE_OF_ABOVE_ENTER_TEXT_CHOICE.to_string(),
            ],
        })
    );

    let input_json = r#"{"input": "What filter should we apply?"}"#;
    assert_eq!(
        extract_ask_interaction_mode(input_json),
        Some(AskInteractionMode::ConversationalClarify)
    );

    let mut tui_state = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        vec![TableSchemaInfo::new("alpine_levain_campaigns", vec![]).with_row_count(2)],
    )
    .with_candidate_disambiguation(true);
    tui_state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "Update campaign altitude.".to_string(),
    });
    tui_state.interactions.push(InteractionItem::Observation {
        turn_index: 0,
        observation: DriverObservation::ok_read(
            "ev-read-multi",
            0,
            std::collections::BTreeMap::new(),
            vec![
                "campaign_id".to_string(),
                "starter_code".to_string(),
                "lifecycle_state".to_string(),
            ],
            vec![
                vec![
                    serde_json::json!(101),
                    serde_json::json!("MATTERHORN-STARTER-7"),
                    serde_json::json!("ACTIVE"),
                ],
                vec![
                    serde_json::json!(102),
                    serde_json::json!("EIGER-STARTER-3"),
                    serde_json::json!("STAGED"),
                ],
            ],
            None,
            portia_core::StewardAuthState::NotRequired,
        ),
    });

    let disambig_mode = tui_state
        .ask_interaction_mode("Multiple rows matched. Which campaign(s) should we target?");
    assert_eq!(
        disambig_mode,
        AskInteractionMode::MultiSelect {
            question: "Multiple rows matched. Which campaign(s) should we target?".to_string(),
            choices: vec![
                "101 (MATTERHORN-STARTER-7 · ACTIVE)".to_string(),
                "102 (EIGER-STARTER-3 · STAGED)".to_string(),
                NONE_OF_ABOVE_ENTER_TEXT_CHOICE.to_string(),
            ],
        }
    );
}

#[test]
fn two_cartridge_chitchat_vs_structured_gui_rendering_pathways() {
    use portia_core::relay::TypedTurnAction;

    let mut chitchat_tui = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        vec![TableSchemaInfo::new("alpine_levain_campaigns", vec![]).with_row_count(2)],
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
            plan: "Respond conversationally to greeting.".to_string(),
            payload: "Hi there! How can I help you today?".to_string(),
            single_pen_verified: PenScheduleVerification::Verified,
        });

    assert_eq!(
        chitchat_tui.classify_turn_ask_interaction_mode(0, "Hi there! How can I help you today?"),
        AskInteractionMode::ConversationalClarify
    );

    let chitchat_frame = render_two_pane_tui_frame(&chitchat_tui, 160, 45, false);
    assert!(chitchat_frame.contains("[OODA: ORIENT] Mode: ASK · Chitchat (route: <to_user>)"));
    assert!(chitchat_frame.contains("╰─ [OODA: CHITCHAT -> to_user] Assistant:"));
    assert!(chitchat_frame.contains("Hi there! How can I help you today?"));
    assert!(!chitchat_frame.contains("[OODA: STRUCTURED-GUI"));

    let chitchat_ev = vec![make_test_session_event(
        Mode::Ask,
        "Hi there! How can I help you today?",
        TypedTurnAction::AskSteward {
            question: "Hi there! How can I help you today?".to_string(),
        },
        true,
        1,
    )];
    let chitchat_repl = format_human_readable_session_events(&chitchat_ev);
    assert!(chitchat_repl.contains("├─ [OODA: ORIENT] Mode: ASK · Chitchat (route: <to_user>)"));
    assert!(chitchat_repl.contains("╰─ [OODA: CHITCHAT -> to_user] Assistant:"));
    assert!(chitchat_repl.contains("     Hi there! How can I help you today?"));

    let mut gui_tui = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        vec![],
    )
    .with_debug_sidebar(true);
    gui_tui.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "Update campaign altitude.".to_string(),
    });
    gui_tui.interactions.push(InteractionItem::Observation {
        turn_index: 0,
        observation: DriverObservation::ok_read(
            "ev-read-2",
            0,
            std::collections::BTreeMap::new(),
            vec!["campaign_id".to_string(), "starter_code".to_string()],
            vec![
                vec![
                    serde_json::json!(101),
                    serde_json::json!("MATTERHORN-STARTER-7"),
                ],
                vec![serde_json::json!(102), serde_json::json!("EIGER-STARTER-3")],
            ],
            None,
            portia_core::StewardAuthState::NotRequired,
        ),
    });
    gui_tui.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 1,
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        plan: "Multiple campaigns matched; ask user to disambiguate.".to_string(),
        payload: r#"{"multi": "Which campaigns?", "options": ["101", "102"]}"#.to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });

    let gui_frame = render_two_pane_tui_frame(&gui_tui, 200, 50, false);
    assert!(gui_frame.contains("[OODA: ORIENT] Mode: ASK · Structured-GUI (route: <to_user>)"));
    assert!(gui_frame
        .contains("├─ [OODA: STRUCTURED-GUI -> to_user] Candidate Disambiguation (Multi-Select):"));
    assert!(gui_frame.contains("│    Which campaigns?"));
    assert!(gui_frame.contains("│      • 101"));
    assert!(gui_frame.contains("│      • 102"));
    assert!(gui_frame.contains("│      • None of the above — enter text here..."));

    let gui_ev = vec![make_test_session_event(
        Mode::Ask,
        r#"{"multi": "Which campaigns?", "options": ["101", "102"]}"#,
        TypedTurnAction::AskSteward {
            question: r#"{"multi": "Which campaigns?", "options": ["101", "102"]}"#.to_string(),
        },
        true,
        1,
    )];
    let gui_repl = format_human_readable_session_events(&gui_ev);
    assert!(gui_repl.contains("├─ [OODA: ORIENT] Mode: ASK · Structured-GUI (route: <to_user>)"));
    assert!(gui_repl
        .contains("├─ [OODA: STRUCTURED-GUI -> to_user] Candidate Disambiguation (Multi-Select):"));
    assert!(gui_repl.contains("│      • 101"));
    assert!(gui_repl.contains("│      • 102"));
    assert!(gui_repl.contains("│      • None of the above — enter text here..."));

    let ask_badge = tui::format_cartridge_bank_badge(CartridgeBank::ModePayload(Mode::Ask));
    assert!(ask_badge.contains("ModePayload(Ask · Structured-GUI"));
    assert!(ask_badge.contains("ModePayload(Ask · Chitchat -> Base W_0)"));
    let rack = summarize_loaded_cartridge_rack(&gui_tui);
    assert!(rack[2]
        .bank_name
        .contains("ModePayload(Ask · Structured-GUI)"));
    assert!(rack[2]
        .bank_name
        .contains("ModePayload(Ask · Chitchat -> Base W_0)"));
}

#[test]
fn mixed_policy_multirow_read_preserves_multiselect_over_single_row_steward_ask() {
    let mut tui_state = TwoPaneTuiState::new(
        "examples/alpine_levain.sqlite",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        vec![],
    )
    .with_steward_policy_columns(["policy_decision"])
    .with_candidate_disambiguation(true);
    tui_state.record_user_prompt_envelope(
        0,
        "",
        "update the campaign",
        "update the campaign",
        vec![],
    );
    let mixed_obs = DriverObservation::ok_read(
        "evt-0001",
        0,
        std::collections::BTreeMap::new(),
        vec![
            "campaign_id".to_string(),
            "bakery_house".to_string(),
            "policy_decision".to_string(),
        ],
        vec![
            vec![
                serde_json::json!(101),
                serde_json::json!("MATTERHORN-STARTER-7"),
                serde_json::json!("ALLOW"),
            ],
            vec![
                serde_json::json!(102),
                serde_json::json!("MATTERHORN-STARTER-7"),
                serde_json::json!("ASK"),
            ],
        ],
        Some(crate::driver::ObservationOperation::SqlRead(
            crate::driver::ReadPurpose::Candidate,
        )),
        portia_core::StewardAuthState::NotRequired,
    );
    tui_state.record_observation(
        0,
        portia_core::RouteTag::ToDatabase,
        &mixed_obs,
        "<tool_response>",
        vec![],
    );
    let mode_after_mixed =
        tui_state.classify_turn_ask_interaction_mode(1, "Which campaign should be updated?");
    assert!(
        matches!(mode_after_mixed, AskInteractionMode::MultiSelect { .. }),
        "expected MultiSelect when multi-row scan has mixed ALLOW/ASK policies, got {mode_after_mixed:?}"
    );

    let single_ask_obs = DriverObservation::ok_read(
        "evt-0002",
        0,
        std::collections::BTreeMap::new(),
        vec![
            "campaign_id".to_string(),
            "bakery_house".to_string(),
            "policy_decision".to_string(),
        ],
        vec![vec![
            serde_json::json!(102),
            serde_json::json!("MATTERHORN-STARTER-7"),
            serde_json::json!("ASK"),
        ]],
        Some(crate::driver::ObservationOperation::SqlRead(
            crate::driver::ReadPurpose::Candidate,
        )),
        portia_core::StewardAuthState::PendingAsk,
    );
    tui_state.record_observation(
        1,
        portia_core::RouteTag::ToDatabase,
        &single_ask_obs,
        "<tool_response>",
        vec![],
    );
    let mode_after_single_ask =
        tui_state.classify_turn_ask_interaction_mode(2, "Proceed with update on campaign 102?");
    assert!(
        matches!(
            mode_after_single_ask,
            AskInteractionMode::StewardPermissionChoice { .. }
        ),
        "expected StewardPermissionChoice after targeted single-row ASK read, got {mode_after_single_ask:?}"
    );

    tui_state.record_user_prompt_envelope(
        3,
        "",
        "update campaign 102 without reading first",
        "update campaign 102 without reading first",
        vec![],
    );
    let write_rollback_obs = DriverObservation::domain_err(
        "evt-0003",
        Mode::Write,
        0,
        std::collections::BTreeMap::new(),
        "StewardAuthorizationViolation: mutated ASK row without ALLOW",
        Some(crate::driver::ObservationOperation::SqlWrite(
            portia_sql::SqlWriteOp::Update,
        )),
        portia_core::StewardAuthState::PendingAsk,
    );
    tui_state.record_observation(
        3,
        portia_core::RouteTag::ToDatabase,
        &write_rollback_obs,
        "<tool_response>",
        vec![],
    );
    assert!(matches!(
        tui_state.classify_turn_ask_interaction_mode(4, "We need approval to proceed."),
        AskInteractionMode::StewardPermissionChoice { .. }
    ));
}
