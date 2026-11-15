use crate::driver::CoroutineStepEffect;
use crate::*;
use portia_core::Mode;

#[test]
fn proactive_structured_gui_option_sets_on_delete_and_update_prompts() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let alpine_db_path = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .unwrap()
        .join("examples/alpine_levain.sqlite");
    let tmp_alpine = tempfile::NamedTempFile::new().unwrap();
    std::fs::copy(&alpine_db_path, tmp_alpine.path()).expect("copy alpine_levain.sqlite");
    portia_sql::SqlxMultiDbBackend::open_with_mode(
        portia_sql::DbTarget::SqliteFile(tmp_alpine.path().to_path_buf()),
        false,
    )
    .unwrap()
    .execute_raw_setup(
        "UPDATE alpine_levain_campaigns SET avalanche_hold = 'ASK' WHERE campaign_id = 102;",
    )
    .unwrap();
    let mut driver = LiveSqlSessionDriver::open(tmp_alpine.path(), 5)
        .unwrap()
        .with_steward_policy_columns(["avalanche_hold"])
        .with_candidate_disambiguation(true);

    assert!(driver.session_last_read_rows().is_empty());
    assert!(driver.session_candidate_choices().is_empty());

    let mut tui_state = TwoPaneTuiState::new(
        "examples/alpine_levain.sqlite",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    )
    .with_confirm_guard_columns(["write_guard"])
    .with_candidate_disambiguation(true);

    driver.begin_new_task();
    let read_obs =
        driver.execute_turn(Mode::Read, "SELECT * FROM alpine_levain_campaigns;", |_| {
            Ok("ALLOW".to_string())
        });
    assert!(read_obs.ok);
    assert_eq!(read_obs.rows.len(), 5);

    tui_state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "what's in the table?".to_string(),
    });
    tui_state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 0,
        mode: Mode::Read,
        route: Mode::Read.route_tag(),
        plan: "Read all rows in alpine_levain_campaigns.".to_string(),
        payload: "SELECT * FROM alpine_levain_campaigns;".to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    tui_state.interactions.push(InteractionItem::Observation {
        turn_index: 0,
        observation: read_obs,
    });

    driver.begin_new_task();
    tui_state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 1,
        schema_header: String::new(),
        user_text: "ok! can you delete the chamonix rye one?".to_string(),
    });
    let ask1_payload = "Sure, I'll help you delete the chamonix rye campaign.";
    tui_state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 1,
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        plan: "The user wants to delete the chamonix rye campaign.".to_string(),
        payload: ask1_payload.to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    assert_eq!(
        tui_state.classify_turn_ask_interaction_mode(1, ask1_payload),
        AskInteractionMode::ConversationalClarify
    );

    driver.begin_new_task();
    let read_ask_row = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM alpine_levain_campaigns WHERE campaign_id = 102;",
        |_| Ok("ALLOW".to_string()),
    );
    assert!(read_ask_row.ok);
    tui_state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 2,
        schema_header: String::new(),
        user_text: "update campaign 102".to_string(),
    });
    tui_state.interactions.push(InteractionItem::Observation {
        turn_index: 2,
        observation: read_ask_row,
    });
    let ask2_payload =
        r#"{"select": "Authorize update on campaign 102?", "options": ["ALLOW", "DENY"]}"#;
    tui_state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 2,
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        plan: "Request write confirmation for write-protected row 102.".to_string(),
        payload: ask2_payload.to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    assert!(matches!(
        tui_state.classify_turn_ask_interaction_mode(2, ask2_payload),
        AskInteractionMode::StewardPermissionChoice { .. }
    ));

    driver.begin_new_task();
    let read_five =
        driver.execute_turn(Mode::Read, "SELECT * FROM alpine_levain_campaigns;", |_| {
            Ok("ALLOW".to_string())
        });
    tui_state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 3,
        schema_header: String::new(),
        user_text: "update one of the campaigns".to_string(),
    });
    tui_state.interactions.push(InteractionItem::Observation {
        turn_index: 3,
        observation: read_five,
    });
    let ask4_payload = "Which campaign in the table would you like to update?";
    tui_state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 3,
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        plan: "Multiple candidate campaigns matched; ask user to disambiguate.".to_string(),
        payload: ask4_payload.to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    match tui_state.classify_turn_ask_interaction_mode(3, ask4_payload) {
        AskInteractionMode::MultiSelect { choices, .. } => {
            assert_eq!(choices.len(), 6);
            assert!(choices
                .iter()
                .any(|c| c.contains("101 (MATTERHORN-STARTER-7")));
            assert!(choices.iter().any(|c| c.contains("201 (CHAMONIX-RYE-3")));
        }
        other => panic!("expected MultiSelect with 5 Alpine campaigns, got {other:?}"),
    }

    let del_obs = driver.execute_turn(
        Mode::Write,
        "DELETE FROM alpine_levain_campaigns WHERE campaign_id = 201;",
        |_| Ok("ALLOW".to_string()),
    );
    assert!(del_obs.ok, "DELETE failed: {:?}", del_obs.error);
    assert_eq!(del_obs.rows_affected, 1);
}

#[test]
fn boyd_ooda_coroutine_loop_effects_and_chat_to_gui_rendering() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let alpine_db_path = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .unwrap()
        .join("examples/alpine_levain.sqlite");
    let tmp_alpine = tempfile::NamedTempFile::new().unwrap();
    std::fs::copy(&alpine_db_path, tmp_alpine.path()).expect("copy alpine_levain.sqlite");
    portia_sql::SqlxMultiDbBackend::open_with_mode(
        portia_sql::DbTarget::SqliteFile(tmp_alpine.path().to_path_buf()),
        false,
    )
    .unwrap()
    .execute_raw_setup(
        "UPDATE alpine_levain_campaigns SET avalanche_hold = 'ASK' WHERE campaign_id = 102;",
    )
    .unwrap();
    let mut driver = LiveSqlSessionDriver::open(tmp_alpine.path(), 5)
        .unwrap()
        .with_steward_policy_columns(["avalanche_hold"])
        .with_candidate_disambiguation(true);

    driver.begin_new_task();
    driver.clear_session_candidate_rows();
    assert_eq!(
        driver.classify_coroutine_step_effect(
            Mode::Ask,
            "Sure, I'll help you delete the chamonix rye campaign.",
        ),
        CoroutineStepEffect::YieldToPrompt
    );

    let read_ask_obs = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM alpine_levain_campaigns WHERE campaign_id = 102;",
        |_| Ok("ALLOW".to_string()),
    );
    driver.begin_new_task();
    let read_all_obs =
        driver.execute_turn(Mode::Read, "SELECT * FROM alpine_levain_campaigns;", |_| {
            Ok("ALLOW".to_string())
        });
    driver.begin_new_task();
    let mut tui_gui = TwoPaneTuiState::new(
        "examples/alpine_levain.sqlite",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    )
    .with_debug_sidebar(true)
    .with_session_preview_rows(driver.session_last_read_rows().to_vec())
    .with_confirm_guard_columns(["avalanche_hold"])
    .with_candidate_disambiguation(true);

    tui_gui.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "hey there!".to_string(),
    });
    assert_eq!(
        tui_gui.classify_coroutine_step_effect(0, Mode::Ask, "Hello! How can we help?"),
        CoroutineStepEffect::YieldToPrompt
    );

    let del_prose = "Sure, I'll help you update the summit banner campaign.";
    tui_gui.interactions.push(InteractionItem::Observation {
        turn_index: 0,
        observation: read_ask_obs,
    });
    tui_gui.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 0,
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        plan: "Request write confirmation for row 102.".to_string(),
        payload: del_prose.to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    match tui_gui.classify_coroutine_step_effect(0, Mode::Ask, del_prose) {
        CoroutineStepEffect::SuspendForGuiChoice {
            lead_in_prose,
            gui_mode: AskInteractionMode::StewardPermissionChoice { choices, .. },
        } => {
            assert_eq!(lead_in_prose, del_prose);
            assert_eq!(choices.len(), 3);
        }
        other => panic!("expected SuspendForGuiChoice(confirmation choice), got {other:?}"),
    }

    tui_gui.interactions.push(InteractionItem::UserPrompt {
        turn_index: 1,
        schema_header: String::new(),
        user_text: "can you update it instead".to_string(),
    });
    let upd_prose = "Sure, I can help you update the table.";
    tui_gui.interactions.push(InteractionItem::Observation {
        turn_index: 1,
        observation: read_all_obs,
    });
    tui_gui.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 1,
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        plan: "The user wants to update the table.".to_string(),
        payload: upd_prose.to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    match tui_gui.classify_coroutine_step_effect(1, Mode::Ask, upd_prose) {
        CoroutineStepEffect::SuspendForGuiChoice {
            lead_in_prose,
            gui_mode: AskInteractionMode::MultiSelect { choices, .. },
        } => {
            assert_eq!(lead_in_prose, upd_prose);
            assert_eq!(choices.len(), 6);
        }
        other => panic!("expected SuspendForGuiChoice(MultiSelect), got {other:?}"),
    }

    let gui_frame = render_two_pane_tui_frame(&tui_gui, 200, 60, false);
    assert!(gui_frame.contains("├─ [OODA: CHAT -> STRUCTURED-GUI] Assistant:"));
    assert!(gui_frame.contains("│    Sure, I'll help you update the summit banner campaign."));
    assert!(gui_frame.contains("│    Write Confirmation (Select 1):"));
    assert!(gui_frame.contains("│      • ALLOW — Authorize database write"));
    assert!(gui_frame.contains("│    Sure, I can help you update the table."));
    assert!(gui_frame.contains("│    Select Candidate Row(s) (<Space> toggle, <Enter> submit):"));
    assert!(gui_frame.contains("│      • 201 (CHAMONIX-RYE-3 · ACTIVE)"));

    assert_eq!(
        tui_gui.classify_coroutine_step_effect(
            2,
            Mode::Read,
            "SELECT * FROM alpine_levain_campaigns;"
        ),
        CoroutineStepEffect::AutoContinueDb
    );
    assert_eq!(
        tui_gui.classify_coroutine_step_effect(
            2,
            Mode::Write,
            "DELETE FROM alpine_levain_campaigns WHERE campaign_id = 201;"
        ),
        CoroutineStepEffect::AutoContinueDb
    );
    assert_eq!(
        tui_gui.classify_coroutine_step_effect(2, Mode::Result, "Deleted campaign 201."),
        CoroutineStepEffect::YieldToPrompt
    );
    tui_gui.interactions.push(InteractionItem::UserPrompt {
        turn_index: 3,
        schema_header: String::new(),
        user_text: "oh god im so hungover".to_string(),
    });
    tui_gui.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 3,
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        plan: "Empathize with the user.".to_string(),
        payload: "Ugh, hangovers are the worst! Drink some water.".to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    assert_eq!(
        tui_gui.classify_coroutine_step_effect(
            3,
            Mode::Ask,
            "Ugh, hangovers are the worst! Drink some water."
        ),
        CoroutineStepEffect::YieldToPrompt
    );
}
