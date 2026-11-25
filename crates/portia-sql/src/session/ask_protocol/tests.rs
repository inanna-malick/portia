use super::*;
use crate::session::LiveSqlSessionDriver;
use portia_core::{Mode, WriteConfirmReply, WriteConfirmState};
use portia_runtime::{AskWidgetKind, TurnStepDisposition};

#[test]
fn write_confirm_reply_parses_approve_veto_revise_and_rejects_empty_inputs() {
    for raw in [
        "ALLOW",
        " approve ",
        "Y",
        "yes",
        "1",
        r#"{"decision":"ALLOW"}"#,
        r#"{"decision":"approve"}"#,
    ] {
        assert_eq!(
            WriteConfirmReply::parse(raw).unwrap(),
            WriteConfirmReply::Approve,
            "expected Approve on `{raw}`"
        );
    }

    for raw in [
        "DENY",
        " veto ",
        "REJECT",
        "n",
        "NO",
        "2",
        r#"{"decision":"DENY"}"#,
        r#"{"decision":"veto"}"#,
    ] {
        assert_eq!(
            WriteConfirmReply::parse(raw).unwrap(),
            WriteConfirmReply::Veto,
            "expected Veto on `{raw}`"
        );
    }

    assert_eq!(
        WriteConfirmReply::parse("REVISE: filter by account_id = 101").unwrap(),
        WriteConfirmReply::Revise("filter by account_id = 101".to_string())
    );
    assert_eq!(
        WriteConfirmReply::parse("deny: wrong target row").unwrap(),
        WriteConfirmReply::Revise("wrong target row".to_string())
    );
    assert_eq!(
        WriteConfirmReply::parse(r#"{"revise":"use status = 'CLOSED'"}"#).unwrap(),
        WriteConfirmReply::Revise("use status = 'CLOSED'".to_string())
    );
    assert_eq!(
        WriteConfirmReply::parse("only update row 101, not 102").unwrap(),
        WriteConfirmReply::Revise("only update row 101, not 102".to_string())
    );

    for bad in [
        "",
        "   ",
        "REVISE:",
        "DENY:   ",
        r#"{"revise":"   "}"#,
        r#"{"decision":"REVISE"}"#,
    ] {
        assert!(
            WriteConfirmReply::parse(bad).is_err(),
            "expected error on empty/malformed `{bad}`"
        );
    }
}

#[test]
fn out_of_context_write_confirmation_matches_yolo_wire_and_handles_veto_and_revise() {
    let setup = "CREATE TABLE accounts (account_id INTEGER PRIMARY KEY, balance INTEGER NOT NULL);
                 INSERT INTO accounts VALUES (101, 500), (102, 900);";
    let mut drv_confirm = LiveSqlSessionDriver::from_setup_sql(setup, 5).unwrap();
    let mut drv_yolo = LiveSqlSessionDriver::from_setup_sql_with_policy(
        setup,
        portia_core::SessionWritePolicy::YoloWrites {
            max_write_rows: std::num::NonZeroUsize::new(5).unwrap(),
        },
    )
    .unwrap();
    drv_confirm.mark_all_tables_probed().unwrap();
    drv_yolo.mark_all_tables_probed().unwrap();

    let sql = "UPDATE accounts SET balance = 550 WHERE account_id = 101;";
    assert_eq!(
        drv_confirm.classify_step_disposition(Mode::Write, &format!("```sql\n{sql}\n```")),
        TurnStepDisposition::SuspendForAsk {
            lead_in_prose: String::new(),
            widget: AskWidgetKind::WriteSqlConfirm {
                sql: sql.to_string()
            },
        }
    );
    assert_eq!(
        drv_yolo.classify_step_disposition(Mode::Write, sql),
        TurnStepDisposition::AutoContinueDb
    );

    // 1. Revise(note) executes 0 SQL statements, keeps Ready, sets has_ask_reply() == true:
    let rev_obs = drv_confirm.execute_turn(Mode::Write, sql, |_| {
        Ok(portia_core::SessionInterruptReply::ReviseWrite { operator_note: "verify row 101 first".into() })
    });
    assert!(rev_obs.ok);
    assert_eq!(rev_obs.rows_affected, 0);
    assert_eq!(drv_confirm.write_confirm_state(), WriteConfirmState::Ready);
    assert!(portia_runtime::EpisodeObservation::has_ask_reply(&rev_obs));
    let rev_wire = portia_runtime::EpisodeObservation::format_wire_chunk(&rev_obs)
        .unwrap()
        .as_str()
        .to_string();
    assert!(rev_wire.contains(r#""status":"REJECTED_WITH_FEEDBACK""#), "{rev_wire}");
    assert!(rev_wire.contains(r#""operator_note":"verify row 101 first""#), "{rev_wire}");

    // 2. Approve commits and emits 100% byte-identical `<tool_response>` wire chunk to `yolo: true`:
    let app_obs = drv_confirm.execute_turn(Mode::Write, sql, |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
    let yolo_obs = drv_yolo.execute_turn(Mode::Write, sql, |_| unreachable!());
    assert!(app_obs.ok && yolo_obs.ok);
    assert!(!portia_runtime::EpisodeObservation::has_ask_reply(&app_obs));
    let app_wire = portia_runtime::EpisodeObservation::format_wire_chunk(&app_obs)
        .unwrap()
        .as_str()
        .to_string();
    let yolo_wire = portia_runtime::EpisodeObservation::format_wire_chunk(&yolo_obs)
        .unwrap()
        .as_str()
        .to_string();
    assert_eq!(app_wire, yolo_wire);
    assert_eq!(drv_confirm.database_snapshot().unwrap(), drv_yolo.database_snapshot().unwrap());

    // 3. Veto executes 0 SQL statements, latches OperatorVetoed, seals Write/Ask/Result:
    let veto_obs = drv_confirm.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 0 WHERE account_id = 102;",
        |_| Ok(portia_core::SessionInterruptReply::VetoWrite),
    );
    assert!(veto_obs.ok);
    assert_eq!(veto_obs.rows_affected, 0);
    assert_eq!(
        drv_confirm.write_confirm_state(),
        WriteConfirmState::OperatorVetoed
    );
    assert!(portia_runtime::EpisodeObservation::has_ask_reply(&veto_obs));
    let veto_wire = portia_runtime::EpisodeObservation::format_wire_chunk(&veto_obs)
        .unwrap()
        .as_str()
        .to_string();
    assert!(veto_wire.contains(r#""status":"REJECTED_BY_OPERATOR""#), "{veto_wire}");
    // Because Write #1 (`app_obs`) already committed and is awaiting `Mode::Read` verification,
    // `Mode::Abstain` is sealed (`[Mode::Read]`), and once verified `Mode::Result` opens cleanly:
    assert_eq!(
        drv_confirm.legal_modes().unwrap().as_slice(),
        &[Mode::Read]
    );
    assert!(drv_confirm
        .execute_turn(
            Mode::Read,
            "SELECT account_id, balance FROM accounts WHERE account_id = 101;",
            |_| unreachable!()
        )
        .ok);
    assert_eq!(
        drv_confirm.legal_modes().unwrap().as_slice(),
        &[Mode::Read, Mode::Result]
    );

    // On a fresh task with zero prior committed writes, `VetoWrite` seals `Result` and keeps `Abstain` legal:
    drv_confirm.begin_new_task();
    let cold_veto_obs = drv_confirm.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 0 WHERE account_id = 102;",
        |_| Ok(portia_core::SessionInterruptReply::VetoWrite),
    );
    assert!(cold_veto_obs.ok);
    assert_eq!(
        drv_confirm.legal_modes().unwrap().as_slice(),
        &[Mode::Read, Mode::Abstain]
    );
}

#[test]
fn conversational_ask_clarification_parses_and_formats_widget_envelopes() {
    let wrapped_input = r#"{"title": "Filter", "elements": [{"textbox": "Enter account slug:"}]}"#;
    assert_eq!(
        extract_ask_interaction_mode(wrapped_input),
        Some(AskInteractionMode::ConversationalClarify)
    );
    assert_eq!(
        format_ask_payload_for_display(wrapped_input),
        "Enter account slug:"
    );
    assert_eq!(
        parse_clarification_reply(r#"{"clarification":"  acct-101  "}"#).unwrap(),
        "acct-101"
    );
    assert_eq!(
        parse_clarification_reply("clarify: use USD").unwrap(),
        "use USD"
    );
    assert!(parse_clarification_reply("   ").is_err());

    // Outbound ParseOnceAtDoor: YieldTerminalAsk records AskUserReply::YieldedToUser,
    // emits TerminalOk {"status":"OK"}, and never reparses `obs.message` when `ask_reply` is None:
    let mut drv = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE t (id INTEGER PRIMARY KEY);",
        5,
    )
    .unwrap();
    let yield_obs = drv.execute_turn(Mode::Ask, "Hello! How can I help?", |_| {
        Ok(portia_core::SessionInterruptReply::YieldTerminalAsk)
    });
    assert!(yield_obs.ok && yield_obs.is_chat_continuation);
    assert_eq!(yield_obs.ask_reply, Some(AskUserReply::YieldedToUser));
    assert!(!portia_runtime::EpisodeObservation::has_ask_reply(&yield_obs));
    assert_eq!(extract_clarification_from_ask_observation(&yield_obs), None);
    let yield_wire = portia_runtime::EpisodeObservation::format_wire_chunk(&yield_obs)
        .unwrap()
        .as_str()
        .to_string();
    assert!(yield_wire.contains(r#"{"status":"OK"}"#), "{yield_wire}");

    let untyped_ask_obs = crate::session::observation::DriverObservation::ok_ask(
        "obs-untyped",
        0,
        std::collections::BTreeMap::new(),
        vec![],
        vec![],
        0,
        Some(r#"{"selected":["101","102"]}"#.to_string()),
        None,
        WriteConfirmState::Ready,
    );
    assert_eq!(
        extract_clarification_from_ask_observation(&untyped_ask_obs),
        None
    );
    let untyped_wire = portia_runtime::EpisodeObservation::format_wire_chunk(&untyped_ask_obs)
        .unwrap()
        .as_str()
        .to_string();
    assert!(untyped_wire.contains(r#""status":"ERROR""#), "{untyped_wire}");
}
