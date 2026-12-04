use crate::driver::CoroutineStepEffect;
use crate::*;
use portia_core::{Mode, WriteConfirmState};

#[test]
fn universal_write_confirmation_and_yolo_bypass_across_driver_and_tui() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let alpine_db_path = manifest_dir
        .ancestors().nth(3)
        .unwrap()
        .join("examples/alpine_levain.sqlite");
    let tmp_alpine = tempfile::NamedTempFile::new().unwrap();
    std::fs::copy(&alpine_db_path, tmp_alpine.path()).expect("copy alpine_levain.sqlite");

    let mut driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(tmp_alpine.path().into()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    assert!(!driver.is_yolo());
    assert_eq!(driver.write_confirm_state(), WriteConfirmState::Ready);

    let mut tui_state = TwoPaneTuiState::new(
        "examples/alpine_levain.sqlite",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    );

    driver.begin_new_task();
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE alpine_levain_campaigns;", |_| unreachable!()).ok);
    let read_obs =
        driver.execute_turn(Mode::Read, "SELECT * FROM alpine_levain_campaigns;", |_| {
            Ok(portia_core::SessionInterruptReply::ApproveWrite)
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
        thinking: String::new(),
        plan: "Read all rows in alpine_levain_campaigns.".to_string(),
        payload: "SELECT * FROM alpine_levain_campaigns;".to_string(),
        result: None,
        single_pen_verified: PenScheduleVerification::Verified,
    });
    tui_state.interactions.push(InteractionItem::Observation {
        turn_index: 0,
        observation: read_obs,
    });

    // Conversational [MODE: Ask] yields back to prompt without write-confirm modal:
    let ask_payload = "Which campaign in the table would you like to update?";
    assert_eq!(
        driver.classify_step_effect(Mode::Ask, ask_payload),
        CoroutineStepEffect::YieldToPrompt
    );
    assert_eq!(
        tui_state.classify_coroutine_step_effect(1, Mode::Ask, ask_payload),
        CoroutineStepEffect::YieldToPrompt
    );

    // Every [MODE: Write] suspends with WriteSqlConfirm when yolo == false:
    let del_sql = "DELETE FROM alpine_levain_campaigns WHERE campaign_id = 201;";
    assert_eq!(
        driver.classify_step_effect(Mode::Write, del_sql),
        CoroutineStepEffect::SuspendForGuiChoice {
            lead_in_prose: String::new(),
            gui_mode: AskInteractionMode::WriteSqlConfirm {
                sql: del_sql.to_string(),
            },
        }
    );
    assert_eq!(
        tui_state.classify_coroutine_step_effect(1, Mode::Write, del_sql),
        CoroutineStepEffect::SuspendForGuiChoice {
            lead_in_prose: String::new(),
            gui_mode: AskInteractionMode::WriteSqlConfirm {
                sql: del_sql.to_string(),
            },
        }
    );

    // Revise note keeps DB untouched and leaves WriteConfirmState::Ready so model can retry:
    let rev_obs = driver.execute_turn(Mode::Write, del_sql, |_| {
        Ok(portia_core::SessionInterruptReply::ReviseWrite { operator_note: "update altitude_m instead of deleting row 201".into() })
    });
    assert!(rev_obs.ok);
    assert_eq!(rev_obs.rows_affected, 0);
    assert_eq!(driver.db_version(), 0);
    assert_eq!(driver.write_confirm_state(), WriteConfirmState::Ready);
    assert_eq!(
        rev_obs.ask_reply,
        Some(AskUserReply::WriteRevised {
            operator_note: "update altitude_m instead of deleting row 201".to_string(),
        })
    );

    // Approve commits the write cleanly:
    let del_obs = driver.execute_turn(Mode::Write, del_sql, |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
    assert!(del_obs.ok, "DELETE failed: {:?}", del_obs.error);
    assert_eq!(del_obs.rows_affected, 1);
    assert_eq!(driver.db_version(), 1);

    // Enabling `--yolo` transitions Mode::Write to AutoContinueDb:
    let yolo_policy = portia_core::SessionWritePolicy::YoloWrites;
    let mut driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(tmp_alpine.path().into()),
        yolo_policy,
    ).unwrap();
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE alpine_levain_campaigns;", |_| unreachable!()).ok);
    let tui_yolo = tui_state.with_write_policy(yolo_policy);
    assert_eq!(
        driver.classify_step_effect(
            Mode::Write,
            "UPDATE alpine_levain_campaigns SET altitude_m = 2500 WHERE campaign_id = 101;"
        ),
        CoroutineStepEffect::AutoContinueDb
    );
    assert_eq!(
        tui_yolo.classify_coroutine_step_effect(
            2,
            Mode::Write,
            "UPDATE alpine_levain_campaigns SET altitude_m = 2500 WHERE campaign_id = 101;"
        ),
        CoroutineStepEffect::AutoContinueDb
    );
}

#[test]
fn boyd_ooda_coroutine_loop_effects_and_write_confirm_trace_rendering() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let alpine_db_path = manifest_dir
        .ancestors().nth(3)
        .unwrap()
        .join("examples/alpine_levain.sqlite");
    let tmp_alpine = tempfile::NamedTempFile::new().unwrap();
    std::fs::copy(&alpine_db_path, tmp_alpine.path()).expect("copy alpine_levain.sqlite");

    let mut driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(tmp_alpine.path().into()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    driver.begin_new_task();
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE alpine_levain_campaigns;", |_| unreachable!()).ok);

    let mut tui_gui = TwoPaneTuiState::new(
        "examples/alpine_levain.sqlite",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    )
    .with_debug_sidebar(true);

    tui_gui.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "update campaign 102 altitude to 2600, wait let's veto if wrong".to_string(),
    });

    let upd_sql = "UPDATE alpine_levain_campaigns SET poster_altitude_m = 2600 WHERE campaign_id = 102;";
    tui_gui.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 0,
        mode: Mode::Write,
        route: Mode::Write.route_tag(),
        thinking: String::new(),
        plan: "Update campaign 102 altitude_m to 2600.".to_string(),
        payload: upd_sql.to_string(),
        result: None,
        single_pen_verified: PenScheduleVerification::Verified,
    });

    let veto_obs = driver.execute_turn(Mode::Write, upd_sql, |_| Ok(portia_core::SessionInterruptReply::VetoWrite));
    assert!(veto_obs.ok);
    assert_eq!(driver.write_confirm_state(), WriteConfirmState::OperatorVetoed);
    tui_gui.interactions.push(InteractionItem::Observation {
        turn_index: 0,
        observation: veto_obs,
    });
    assert_eq!(
        tui_gui.latest_write_confirm_state(),
        WriteConfirmState::OperatorVetoed
    );

    let gui_frame = render_two_pane_tui_frame(&tui_gui, 200, 50, false);
    assert!(gui_frame.contains("[OODA: DECIDE] Mode: Write · Confirm Breakpoint (route: <sql>)"));
    assert!(gui_frame.contains("Out-of-Context Write Confirmation (ALLOW | DENY | REVISE)"));
    assert!(gui_frame.contains("vetoed by operator"));
    assert!(gui_frame.contains("Write/Ask/Result sealed"));
}
