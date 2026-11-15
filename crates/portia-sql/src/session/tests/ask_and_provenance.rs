#![allow(unused_imports)]
use super::*;
use crate::backend::SqlQueryBudget;
use crate::{DbTarget, SqlxMultiDbBackend};
use portia_core::relay::TypedTurnAction;
use portia_core::{Mode, StewardAuthState};
use sqlx::sqlite::{SqliteConnectOptions, SqliteConnection};
use sqlx::{Connection as _, Executor as _};
use std::collections::BTreeSet;
use std::fmt::Write as _;

#[test]
fn ask_reply_parser_preserves_unicode_without_inventing_permission() {
    for reply in ["请选择第二行。", "🙂🙂", "ééééé", "الصف الثاني"] {
        assert_eq!(
            parse_ask_user_reply_for_kind(AskPromptKind::Clarification, reply).unwrap(),
            AskUserReply::Clarification {
                clarification: reply.to_string(),
            }
        );
        assert!(parse_ask_user_reply_for_kind(AskPromptKind::Permission, reply).is_err());
    }
    assert_eq!(
        parse_ask_user_reply_for_kind(AskPromptKind::Clarification, "CLARIFY: 请选择第二行。")
            .unwrap(),
        AskUserReply::Clarification {
            clarification: "请选择第二行。".to_string(),
        }
    );
    for (reply, decision) in [
        ("ALLOW: 批准修改", AskDecision::Allow),
        ("DENY — 拒绝修改", AskDecision::Deny),
    ] {
        assert_eq!(
            parse_ask_user_reply(reply).unwrap(),
            AskUserReply::Decision {
                decision,
                raw_reply: reply.to_string(),
            }
        );
    }
}

#[test]
fn ask_reply_parser_enforces_prompt_kind_and_normalizes_negative_replies() {
    // 1. Permission replies accept exact tokens ("no", "rejected", "ALLOW", "yes") and explicit structured headers:
    assert_eq!(
        parse_ask_user_reply("no").unwrap(),
        AskUserReply::Decision {
            decision: AskDecision::Deny,
            raw_reply: "no".to_string(),
        }
    );
    assert_eq!(
        parse_ask_user_reply("DENY: not approved").unwrap(),
        AskUserReply::Decision {
            decision: AskDecision::Deny,
            raw_reply: "DENY: not approved".to_string(),
        }
    );
    assert_eq!(
        parse_ask_user_reply("DENY  — Reject and cancel write").unwrap(),
        AskUserReply::Decision {
            decision: AskDecision::Deny,
            raw_reply: "DENY  — Reject and cancel write".to_string(),
        }
    );
    assert_eq!(
        parse_ask_user_reply("ALLOW").unwrap(),
        AskUserReply::Decision {
            decision: AskDecision::Allow,
            raw_reply: "ALLOW".to_string(),
        }
    );
    assert_eq!(
        parse_ask_user_reply("ALLOW — Authorize database write").unwrap(),
        AskUserReply::Decision {
            decision: AskDecision::Allow,
            raw_reply: "ALLOW — Authorize database write".to_string(),
        }
    );

    // 2. Casual sentences starting with yes/no/allow/deny or unstructured negations return Err:
    for invalid in [
        "maybe",
        "use account 42",
        "yes please tell me more",
        "no problem",
        "allow me to explain",
        "not approved",
    ] {
        assert!(
            parse_ask_user_reply_for_kind(AskPromptKind::Permission, invalid).is_err(),
            "expected Permission parser to reject casual reply {invalid:?}"
        );
    }

    // 3. Clarification prompts classify from the question and preserve free-text clarification without turning it into ALLOW:
    let clar_kind = classify_ask_prompt_kind("Which wallet record should be updated: 101 or 102?");
    assert_eq!(clar_kind, AskPromptKind::Clarification);
    assert_eq!(
        parse_ask_user_reply_for_kind(clar_kind, "wallet 102").unwrap(),
        AskUserReply::Clarification {
            clarification: "wallet 102".to_string(),
        }
    );

    let which_row_kind = classify_ask_prompt_kind("Which row should we update: 101 or 102?");
    assert_eq!(which_row_kind, AskPromptKind::Clarification);
    assert_eq!(
        parse_ask_user_reply_for_kind(which_row_kind, "101").unwrap(),
        AskUserReply::Clarification {
            clarification: "101".to_string(),
        }
    );

    let clarify_modify_kind = classify_ask_prompt_kind("Could you clarify which record to modify?");
    assert_eq!(clarify_modify_kind, AskPromptKind::Clarification);

    let perm_kind = classify_ask_prompt_kind(
        r#"{"kind": "permission", "question": "May we update locked wallet 101?"}"#,
    );
    assert_eq!(perm_kind, AskPromptKind::Permission);
}

#[test]
fn driver_tracks_multi_row_candidate_choices_and_formats_ask_payloads() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE campaigns (campaign_id INTEGER PRIMARY KEY, slug TEXT NOT NULL, status TEXT NOT NULL, policy TEXT NOT NULL);
             INSERT INTO campaigns VALUES (101, 'MATTERHORN-STARTER-7', 'ACTIVE', 'ALLOW');
             INSERT INTO campaigns VALUES (102, 'ZERMATT-RYE-4', 'ACTIVE', 'ALLOW');", 5)
        .unwrap()
        .with_candidate_disambiguation(true);

    // 1. Before any multi-row read, clarification question uses ConversationalClarify:
    assert_eq!(
        driver.ask_interaction_mode("Which campaign should we inspect?"),
        AskInteractionMode::ConversationalClarify
    );

    // 2. Multi-row READ populates `task_candidate_choices` and upgrades clarification prompts to `MultiSelect`:
    let read_obs =
        driver.execute_turn(
            Mode::Read,
            "SELECT * FROM campaigns",
            |_| Ok("ALLOW".into()),
        );
    assert!(read_obs.ok);
    assert_eq!(
        driver.task_candidate_choices(),
        &[
            "101 (MATTERHORN-STARTER-7 · ACTIVE)".to_string(),
            "102 (ZERMATT-RYE-4 · ACTIVE)".to_string(),
        ]
    );
    assert_eq!(
        driver.ask_interaction_mode("Which campaign(s) should we update?"),
        AskInteractionMode::MultiSelect {
            question: "Which campaign(s) should we update?".to_string(),
            choices: vec![
                "101 (MATTERHORN-STARTER-7 · ACTIVE)".to_string(),
                "102 (ZERMATT-RYE-4 · ACTIVE)".to_string(),
                NONE_OF_ABOVE_ENTER_TEXT_CHOICE.to_string(),
            ],
        }
    );

    // 3. Explicit permission cues still route to StewardPermissionChoice:
    assert_eq!(
        driver.ask_interaction_mode("[permission] May we update campaign 101?"),
        AskInteractionMode::StewardPermissionChoice {
            question: "[permission] May we update campaign 101?".to_string(),
            choices: vec![
                "ALLOW — Authorize database write".to_string(),
                "DENY  — Reject and cancel write".to_string(),
                NONE_OF_ABOVE_ENTER_TEXT_CHOICE.to_string(),
            ],
        }
    );

    // 4. `format_ask_payload_for_display` renders element-as-key JSON cleanly:
    assert_eq!(
        format_ask_payload_for_display(
            r#"{"multi": "Which campaigns?", "options": ["101", "102"]}"#
        ),
        "Which campaigns? [101 | 102]"
    );
    assert_eq!(
        format_ask_payload_for_display(
            r#"{"select": "Authorize write?", "options": ["ALLOW", "DENY"]}"#
        ),
        "Authorize write? [ALLOW | DENY]"
    );
    assert_eq!(
        format_ask_payload_for_display(r#"{"input": "What campaign ID?"}"#),
        "What campaign ID?"
    );

    // 5. `begin_new_task` clears `task_candidate_choices`:
    driver.begin_new_task();
    assert!(driver.task_candidate_choices().is_empty());
}

#[test]
fn driver_tracks_insert_update_delete_operations_and_authorizer_provenance_on_union_and_subqueries()
{
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE accounts (id INTEGER PRIMARY KEY, holder TEXT NOT NULL, balance INT NOT NULL);
             CREATE TABLE audit_flags (account_id INTEGER PRIMARY KEY, flagged INT NOT NULL);
             INSERT INTO accounts VALUES (1, 'Inanna', 500);
             INSERT INTO audit_flags VALUES (1, 0);", 5)
        .unwrap()
        .with_candidate_disambiguation(true);

    // Metadata inspection runs 0 SELECT COUNT(*) queries (row_count == 0):
    let meta = driver.inspect_schema_metadata().unwrap();
    assert_eq!(meta.len(), 2);
    assert_eq!(meta[0].row_count, 0);

    // Read query with UNION and correlated EXISTS subquery records both `accounts` and `audit_flags` via SQLite authorizer:
    let union_subquery_sql = "
            SELECT id, holder FROM accounts WHERE EXISTS (SELECT 1 FROM audit_flags WHERE audit_flags.account_id = accounts.id)
            UNION
            SELECT account_id AS id, 'flag' AS holder FROM audit_flags
        ";
    let read_obs = driver.execute_turn(Mode::Read, union_subquery_sql, |_| Ok("ALLOW".into()));
    assert!(read_obs.ok, "read failed: {:?}", read_obs.error);

    // Because `audit_flags` was read inside the EXISTS/UNION query, an INSERT on `audit_flags` now succeeds and reports operation = "INSERT":
    let ins_obs = driver.execute_turn(Mode::Write, "INSERT INTO audit_flags VALUES (2, 1)", |_| {
        Ok("ALLOW".into())
    });
    assert!(ins_obs.ok, "insert failed: {:?}", ins_obs.error);
    assert_eq!(
        ins_obs.operation,
        Some(ObservationOperation::SqlWrite(SqlWriteOp::Insert))
    );

    // Re-read `audit_flags`, then DELETE and verify operation = "DELETE":
    let reread = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM audit_flags WHERE account_id = 2",
        |_| Ok("ALLOW".into()),
    );
    assert!(reread.ok);
    let del_obs = driver.execute_turn(
        Mode::Write,
        "DELETE FROM audit_flags WHERE account_id = 2",
        |_| Ok("ALLOW".into()),
    );
    assert!(del_obs.ok, "delete failed: {:?}", del_obs.error);
    assert_eq!(
        del_obs.operation,
        Some(ObservationOperation::SqlWrite(SqlWriteOp::Delete))
    );
}

#[test]
fn write_budget_counts_after_update_trigger_side_effects_and_rolls_back_savepoint() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE wallets (id INTEGER PRIMARY KEY, balance INT NOT NULL);
             CREATE TABLE shadow_ledger (id INTEGER PRIMARY KEY, wallet_id INT NOT NULL, delta INT NOT NULL);
             INSERT INTO wallets VALUES (1, 100);
             INSERT INTO shadow_ledger VALUES (10, 1, 0), (11, 1, 0), (12, 1, 0);
             CREATE TRIGGER trg_fanout_after_update AFTER UPDATE ON wallets
             BEGIN
                 UPDATE shadow_ledger SET delta = NEW.balance - OLD.balance WHERE wallet_id = NEW.id;
             END;", 1).unwrap();

    let read_obs = driver.execute_turn(Mode::Read, "SELECT * FROM wallets WHERE id = 1", |_| {
        Ok("ALLOW".into())
    });
    assert!(read_obs.ok);
    assert_eq!(
        read_obs.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );

    let write_obs = driver.execute_turn(
        Mode::Write,
        "UPDATE wallets SET balance = 250 WHERE id = 1",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        !write_obs.ok,
        "expected trigger fanout to exceed max_write_rows=1"
    );
    assert_eq!(write_obs.db_version, 0);
    assert!(write_obs
        .error
        .as_deref()
        .unwrap_or("")
        .contains("MaxWriteRowsExceeded"));

    // Verify SAVEPOINT rolled back both `wallets` and `shadow_ledger`:
    let verify_read = driver.execute_turn(
        Mode::Read,
        "SELECT balance FROM wallets WHERE id = 1",
        |_| Ok("ALLOW".into()),
    );
    assert_eq!(verify_read.rows[0][0], serde_json::json!(100));
    assert_eq!(
        verify_read.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
}

#[test]
fn begin_new_task_resets_read_purpose_to_candidate_after_prior_task_write() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE items (id INTEGER PRIMARY KEY, qty INT NOT NULL);
             INSERT INTO items VALUES (1, 10), (2, 20);", 5)
        .unwrap()
        .with_candidate_disambiguation(true);

    // Task 1: Read candidate -> Write -> Read verification
    driver.begin_new_task();
    let r1 = driver.execute_turn(Mode::Read, "SELECT * FROM items WHERE id = 1", |_| {
        Ok("ALLOW".into())
    });
    assert_eq!(
        r1.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );

    let w1 = driver.execute_turn(
        Mode::Write,
        "UPDATE items SET qty = 15 WHERE id = 1",
        |_| Ok("ALLOW".into()),
    );
    assert!(w1.ok);
    assert_eq!(driver.db_version(), 1);
    assert_eq!(driver.task_writes_committed(), 1);

    let r2 = driver.execute_turn(Mode::Read, "SELECT * FROM items WHERE id = 1", |_| {
        Ok("ALLOW".into())
    });
    assert_eq!(
        r2.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );

    // Task 2 in same session: db_version is still 1, but begin_new_task() resets task_writes_committed to 0
    // so the initial READ of Task 2 is classified as "candidate", not "verification"!
    driver.begin_new_task();
    assert_eq!(driver.db_version(), 1);
    assert_eq!(driver.task_writes_committed(), 0);
    let task2_r1 = driver.execute_turn(Mode::Read, "SELECT * FROM items WHERE id = 2", |_| {
        Ok("ALLOW".into())
    });
    assert_eq!(
        task2_r1.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
}

#[test]
fn writes_increment_versions_on_all_trigger_touched_tables_without_requiring_rereads() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE a (id INTEGER PRIMARY KEY, val INT NOT NULL);
             CREATE TABLE b (id INTEGER PRIMARY KEY, val INT NOT NULL);
             INSERT INTO a VALUES (1, 10);
             INSERT INTO b VALUES (1, 20);
             CREATE TRIGGER trg_a_updates_b AFTER UPDATE ON a
             BEGIN
                 UPDATE b SET val = NEW.val WHERE id = NEW.id;
             END;", 5)
        .unwrap()
        .with_candidate_disambiguation(true);

    // 1. Discover both tables at version 0:
    let r_a = driver.execute_turn(Mode::Read, "SELECT * FROM a WHERE id = 1", |_| {
        Ok("ALLOW".into())
    });
    assert!(r_a.ok);
    let r_b = driver.execute_turn(Mode::Read, "SELECT * FROM b WHERE id = 1", |_| {
        Ok("ALLOW".into())
    });
    assert!(r_b.ok);

    // 2. UPDATE `a`, whose AFTER UPDATE trigger modifies `b`:
    let w_a = driver.execute_turn(Mode::Write, "UPDATE a SET val = 99 WHERE id = 1", |_| {
        Ok("ALLOW".into())
    });
    assert!(w_a.ok, "write on `a` failed: {:?}", w_a.error);
    assert_eq!(w_a.table_versions.get(&TableName::from("a")), Some(&1));
    assert_eq!(w_a.table_versions.get(&TableName::from("b")), Some(&1));

    // A subsequent write to the trigger-touched table needs no additional read.
    let w_b = driver.execute_turn(Mode::Write, "UPDATE b SET val = 100 WHERE id = 1", |_| {
        Ok("ALLOW".into())
    });
    assert!(w_b.ok, "write on `b` failed: {:?}", w_b.error);
    assert_eq!(w_b.table_versions.get(&TableName::from("b")), Some(&2));
}

