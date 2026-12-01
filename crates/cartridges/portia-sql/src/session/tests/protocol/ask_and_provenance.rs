#![allow(unused_imports)]
use super::*;
use portia_core::{Mode, WriteConfirmReply, WriteConfirmState};

#[test]
fn clarification_reply_parser_preserves_unicode_and_json_envelopes() {
    for reply in ["请选择第二行。", "🙂🙂", "ééééé", "الصف الثاني"] {
        assert_eq!(
            parse_ask_user_reply(reply).unwrap(),
            AskUserReply::Clarification {
                clarification: reply.to_string(),
            }
        );
    }
    assert_eq!(
        parse_ask_user_reply("CLARIFY: 请选择第二行。").unwrap(),
        AskUserReply::Clarification {
            clarification: "请选择第二行。".to_string(),
        }
    );
    assert_eq!(
        parse_ask_user_reply(r#"{"selected":["101","102"]}"#).unwrap(),
        AskUserReply::Clarification {
            clarification: "101, 102".to_string(),
        }
    );
    assert!(parse_ask_user_reply("   ").is_err());

    // Out-of-context `[MODE: WRITE]` parser distinguishes Approve, Veto, and Revise(note):
    assert_eq!(
        WriteConfirmReply::parse("ALLOW").unwrap(),
        WriteConfirmReply::Approve
    );
    assert_eq!(
        WriteConfirmReply::parse("DENY").unwrap(),
        WriteConfirmReply::Veto
    );
    assert_eq!(
        WriteConfirmReply::parse("DENY: wrong account id").unwrap(),
        WriteConfirmReply::Revise("wrong account id".to_string())
    );
    assert_eq!(
        WriteConfirmReply::parse("wallet 102 only").unwrap(),
        WriteConfirmReply::Revise("wallet 102 only".to_string())
    );
}

#[test]
fn driver_formats_conversational_ask_payloads_and_extracts_clarification() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE campaigns (campaign_id INTEGER PRIMARY KEY, slug TEXT NOT NULL, status TEXT NOT NULL);
         INSERT INTO campaigns VALUES (101, 'MATTERHORN-STARTER-7', 'ACTIVE'), (102, 'ZERMATT-RYE-4', 'ACTIVE');",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();

    assert_eq!(
        driver.ask_interaction_mode("Which campaign should be inspected?"),
        AskInteractionMode::ConversationalClarify
    );
    assert_eq!(
        format_ask_payload_for_display(r#"{"input": "What campaign ID?"}"#),
        "What campaign ID?"
    );
    assert_eq!(
        format_ask_payload_for_display(r#"{"question": "Which region?"}"#),
        "Which region?"
    );

    let ask_obs = driver.execute_turn(
        Mode::Ask,
        "Which campaign should be updated?",
        |_| Ok(portia_core::SessionInterruptReply::ClarifyAnswer("campaign 102".into())),
    );
    assert!(ask_obs.ok);
    assert_eq!(
        extract_clarification_from_ask_observation(&ask_obs).as_deref(),
        Some("campaign 102")
    );
}

#[test]
fn driver_tracks_insert_update_delete_operations_and_authorizer_provenance_on_union_and_subqueries()
{
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE accounts (id INTEGER PRIMARY KEY, holder TEXT NOT NULL, balance INT NOT NULL);
         CREATE TABLE audit_flags (account_id INTEGER PRIMARY KEY, flagged INT NOT NULL);
         INSERT INTO accounts VALUES (1, 'Inanna', 500);
         INSERT INTO audit_flags VALUES (1, 0);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();

    // Metadata inspection has no observed cardinality.
    let meta = driver.inspect_schema_metadata().unwrap();
    assert_eq!(meta.len(), 2);
    assert_eq!(meta[0].row_count, crate::TableRowCount::Unknown);

    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE accounts, audit_flags;", |_| unreachable!()).ok);
    let union_subquery_sql = "
        SELECT id, holder FROM accounts WHERE EXISTS (SELECT 1 FROM audit_flags WHERE audit_flags.account_id = accounts.id)
        UNION
        SELECT account_id AS id, 'flag' AS holder FROM audit_flags
    ";
    let read_obs = driver.execute_turn(Mode::Read, union_subquery_sql, |_| unreachable!());
    assert!(read_obs.ok, "read failed: {:?}", read_obs.error);

    let ins_obs = driver.execute_turn(Mode::Write, "INSERT INTO audit_flags VALUES (2, 1)", |_| {
        Ok(portia_core::SessionInterruptReply::ApproveWrite)
    });
    assert!(ins_obs.ok, "insert failed: {:?}", ins_obs.error);
    assert_eq!(
        ins_obs.operation,
        Some(ObservationOperation::SqlWrite(SqlWriteOp::Insert))
    );

    let reread = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM audit_flags WHERE account_id = 2",
        |_| unreachable!(),
    );
    assert!(reread.ok);
    let del_obs = driver.execute_turn(
        Mode::Write,
        "DELETE FROM audit_flags WHERE account_id = 2",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(del_obs.ok, "delete failed: {:?}", del_obs.error);
    assert_eq!(
        del_obs.operation,
        Some(ObservationOperation::SqlWrite(SqlWriteOp::Delete))
    );
}

#[test]
fn approved_write_commits_and_counts_trigger_side_effects() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (id INTEGER PRIMARY KEY, balance INT NOT NULL);
         CREATE TABLE shadow_ledger (id INTEGER PRIMARY KEY, wallet_id INT NOT NULL, delta INT NOT NULL);
         INSERT INTO wallets VALUES (1, 100);
         INSERT INTO shadow_ledger VALUES (10, 1, 0), (11, 1, 0), (12, 1, 0);
         CREATE TRIGGER trg_fanout_after_update AFTER UPDATE ON wallets
         BEGIN
             UPDATE shadow_ledger SET delta = NEW.balance - OLD.balance WHERE wallet_id = NEW.id;
         END;",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();

    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE wallets;", |_| unreachable!()).ok);
    let read_obs = driver.execute_turn(Mode::Read, "SELECT * FROM wallets WHERE id = 1", |_| {
        unreachable!()
    });
    assert!(read_obs.ok);
    assert_eq!(
        read_obs.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );

    let write_obs = driver.execute_turn(
        Mode::Write,
        "UPDATE wallets SET balance = 250 WHERE id = 1",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(write_obs.ok);
    assert_eq!(write_obs.rows_affected, 4);
    assert_eq!(write_obs.db_version, 1);
    let verify_read = driver.execute_turn(
        Mode::Read,
        "SELECT balance FROM wallets WHERE id = 1",
        |_| unreachable!(),
    );
    assert_eq!(verify_read.rows[0][0], serde_json::json!(250));
    assert_eq!(
        verify_read.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
}

#[test]
fn begin_new_task_resets_read_purpose_and_trigger_touched_versions_advance() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE a (id INTEGER PRIMARY KEY, val INT NOT NULL);
         CREATE TABLE b (id INTEGER PRIMARY KEY, val INT NOT NULL);
         INSERT INTO a VALUES (1, 10), (2, 20);
         INSERT INTO b VALUES (1, 20);
         CREATE TRIGGER trg_a_updates_b AFTER UPDATE ON a
         BEGIN
             UPDATE b SET val = NEW.val WHERE id = NEW.id;
         END;",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();

    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE a, b;", |_| unreachable!()).ok);
    driver.begin_new_task();
    let r1 = driver.execute_turn(Mode::Read, "SELECT * FROM a WHERE id = 1", |_| unreachable!());
    assert_eq!(
        r1.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );

    let w_a = driver.execute_turn(Mode::Write, "UPDATE a SET val = 99 WHERE id = 1", |_| {
        Ok(portia_core::SessionInterruptReply::ApproveWrite)
    });
    assert!(w_a.ok, "write on `a` failed: {:?}", w_a.error);
    assert_eq!(w_a.table_versions.get(&TableName::from("a")), Some(&1));
    assert_eq!(w_a.table_versions.get(&TableName::from("b")), Some(&1));
    assert_eq!(driver.task_writes_committed(), 1);

    let r2 = driver.execute_turn(Mode::Read, "SELECT * FROM a WHERE id = 1", |_| unreachable!());
    assert_eq!(
        r2.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );

    let side_effect = driver.execute_turn(Mode::Read, "SELECT val FROM b WHERE id = 1", |_| unreachable!());
    assert_eq!(side_effect.operation, Some(ObservationOperation::SqlRead(ReadPurpose::Verification)));

    let w_b = driver.execute_turn(Mode::Write, "UPDATE b SET val = 100 WHERE id = 1", |_| {
        Ok(portia_core::SessionInterruptReply::ApproveWrite)
    });
    assert!(w_b.ok);
    assert_eq!(w_b.table_versions.get(&TableName::from("b")), Some(&2));

    driver.begin_new_task();
    assert_eq!(driver.task_writes_committed(), 0);
    assert_eq!(driver.write_confirm_state(), WriteConfirmState::Ready);
    let task2_r1 = driver.execute_turn(Mode::Read, "SELECT * FROM a WHERE id = 2", |_| {
        unreachable!()
    });
    assert_eq!(
        task2_r1.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
}
