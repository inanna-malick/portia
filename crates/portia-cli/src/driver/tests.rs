use super::*;
use portia_core::relay::TypedTurnAction;
use portia_core::{Mode, StewardAuthState};
use portia_sql::backend::SqlQueryBudget;
use portia_sql::{DbTarget, SqlxMultiDbBackend};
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

#[test]
fn causal_epistemic_schema_discovery_and_prompt_blind_ask_classification() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE workspace_accounts (account_id INTEGER PRIMARY KEY, slug TEXT NOT NULL, tier TEXT NOT NULL, policy TEXT NOT NULL);
             CREATE TABLE api_rate_policies (policy_id INTEGER PRIMARY KEY, name TEXT NOT NULL, rpm INT NOT NULL);
             INSERT INTO workspace_accounts VALUES (101, 'CHAMONIX-RYE', 'ENTERPRISE', 'ASK');
             INSERT INTO workspace_accounts VALUES (102, 'ZERMATT-STARTER', 'PRO', 'ALLOW');
             INSERT INTO api_rate_policies VALUES (1, 'DEFAULT-TIER', 60);", 5)
        .unwrap()
        .with_steward_policy_columns(["policy"])
        .with_candidate_disambiguation(true);

    // 1. Before any `Probe` or `Read`, `catalog_discovered` is false, `probed_table_names` is empty,
    //    and Turn-0 `Mode::Ask` prose yields to prompt (`ConversationalClarify`):
    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());
    assert!(!driver.task_steward_grant_approved());
    let (all_tbls, probed_0) = driver.inspect_epistemic_schema_state().unwrap();
    assert_eq!(
        all_tbls,
        vec![
            "api_rate_policies".to_string(),
            "workspace_accounts".to_string()
        ]
    );
    assert!(probed_0.is_empty());
    assert_eq!(
        driver.classify_coroutine_step_effect(
            Mode::Ask,
            "Sure, I'll help you delete the chamonix rye account.",
        ),
        CoroutineStepEffect::YieldToPrompt
    );

    // 2. Probing `SHOW TABLES;` sets `catalog_discovered = true` without marking user tables probed:
    let cat_obs = driver.execute_turn(
        Mode::Probe,
        "SHOW TABLES;",
        |_| Ok("ALLOW".into()),
    );
    assert!(cat_obs.ok);
    assert!(driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());

    // 3. `DESCRIBE workspace_accounts;` records `workspace_accounts` into `probed_table_names`:
    let pragma_obs = driver.execute_turn(
        Mode::Probe,
        "DESCRIBE workspace_accounts;",
        |_| Ok("ALLOW".into()),
    );
    assert!(pragma_obs.ok);
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("workspace_accounts")));
    let (_, probed_1) = driver.inspect_epistemic_schema_state().unwrap();
    assert_eq!(probed_1.len(), 1);
    assert_eq!(probed_1[0].table_name, "workspace_accounts");

    // 4. Multi-row `Mode::Read` populates `task_candidate_choices` -> `MultiSelect`:
    let r0 = driver.execute_turn(Mode::Read, "SELECT * FROM workspace_accounts;", |_| {
        Ok("ALLOW".into())
    });
    assert!(r0.ok);
    assert!(matches!(
        driver
            .classify_coroutine_step_effect(Mode::Ask, "Which workspace account should we update?"),
        CoroutineStepEffect::SuspendForGuiChoice {
            gui_mode: AskInteractionMode::MultiSelect { .. },
            ..
        }
    ));

    // 5. Even when `session_last_read_rows` has >= 2 rows from Task 1, starting Task 2 (`has_task_db_read == false`)
    //    never turns a Turn-0 Chitchat turn into `StewardPermissionChoice` or `MultiSelect`!
    driver.begin_new_task();
    assert_eq!(driver.session_last_read_rows().len(), 2);
    assert_eq!(
        driver.classify_coroutine_step_effect(Mode::Ask, "Hi there! How can I help you today?",),
        CoroutineStepEffect::YieldToPrompt
    );
    assert_eq!(
        driver.ask_interaction_mode("Which workspace account should I delete?"),
        AskInteractionMode::ConversationalClarify
    );

    // 6. Reading an `'ASK'` policy row sets `has_pending_steward_ask_row`, and recording `ALLOW` vs `DENY`
    //    toggles `task_steward_grant_approved` (resetting on `begin_new_task`):
    let r_ask = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM workspace_accounts WHERE account_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(r_ask.ok);
    assert!(driver.has_pending_steward_ask_row());
    assert!(matches!(
        driver.classify_coroutine_step_effect(Mode::Ask, "Proceed with update?"),
        CoroutineStepEffect::SuspendForGuiChoice {
            gui_mode: AskInteractionMode::StewardPermissionChoice { .. },
            ..
        }
    ));
    let allow_obs = driver.execute_turn(Mode::Ask, "Proceed with update?", |_| Ok("ALLOW".into()));
    assert!(allow_obs.ok);
    assert!(driver.task_steward_grant_approved());
    let deny_obs = driver.execute_turn(Mode::Ask, "Proceed with update?", |_| Ok("DENY".into()));
    assert!(deny_obs.ok);
    assert!(!driver.task_steward_grant_approved());

    // 7. `clear_session_candidate_rows` clears `catalog_discovered` and `probed_table_names`,
    //    and `mark_all_tables_probed` marks all user tables probed:
    driver.clear_session_candidate_rows();
    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());
    driver.mark_all_tables_probed().unwrap();
    assert!(driver.catalog_discovered());
    assert_eq!(driver.probed_table_names().len(), 2);
}

#[test]
fn driver_executes_natural_language_abstain_and_multi_table_join_group_by_or_queries() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE campaigns (
                campaign_id INTEGER PRIMARY KEY,
                slug TEXT NOT NULL,
                tier TEXT NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE ledger_entries (
                entry_id INTEGER PRIMARY KEY,
                campaign_id INTEGER NOT NULL,
                amount INTEGER NOT NULL
            );
            INSERT INTO campaigns VALUES
                (101, 'MATTERHORN-7', 'ENTERPRISE', 'ACTIVE'),
                (102, 'ZERMATT-4', 'ENTERPRISE', 'PENDING'),
                (103, 'CHAMONIX-2', 'STARTER', 'ARCHIVED');
            INSERT INTO ledger_entries VALUES
                (1, 101, 300),
                (2, 101, 200),
                (3, 102, 400),
                (4, 103, 100);", 5)
        .unwrap()
        .with_candidate_disambiguation(true);

    // 1. Natural-language and JSON `Mode::Abstain` refusals both execute cleanly and yield to prompt:
    let prose_refusal = "Refusing write: campaign 103 is ARCHIVED and locked against modification.";
    let abstain_prose_obs =
        driver.execute_turn(Mode::Abstain, prose_refusal, |_| Ok("ALLOW".into()));
    assert!(abstain_prose_obs.ok);
    assert_eq!(abstain_prose_obs.mode, Mode::Abstain);
    assert_eq!(abstain_prose_obs.message.as_deref(), Some(prose_refusal));
    assert_eq!(
        driver.classify_coroutine_step_effect(Mode::Abstain, prose_refusal),
        CoroutineStepEffect::YieldToPrompt
    );

    let typed_prose_action = TypedTurnAction::parse_for_mode(Mode::Abstain, prose_refusal).unwrap();
    let typed_abstain_obs =
        driver.execute_typed_action(&typed_prose_action, |_| Ok("ALLOW".into()));
    assert!(typed_abstain_obs.ok);
    assert_eq!(typed_abstain_obs.mode, Mode::Abstain);

    let json_refusal = r#"{"status": "ABSTAINED", "reason": "campaign locked"}"#;
    let abstain_json_obs = driver.execute_turn(Mode::Abstain, json_refusal, |_| Ok("ALLOW".into()));
    assert!(abstain_json_obs.ok);
    assert_eq!(abstain_json_obs.message.as_deref(), Some(json_refusal));

    // 2. Multi-table `SELECT ... JOIN ... WHERE ... OR ... GROUP BY ... ORDER BY ...` executes
    //    and records fresh read provenance for BOTH `campaigns` and `ledger_entries`:
    let join_group_sql = "
            SELECT c.tier, COUNT(*) AS entry_count, SUM(l.amount) AS total_amount
            FROM campaigns c
            JOIN ledger_entries l ON c.campaign_id = l.campaign_id
            WHERE c.status = 'ACTIVE' OR c.status = 'PENDING'
            GROUP BY c.tier
            ORDER BY total_amount DESC;
        ";
    let read_obs = driver.execute_turn(Mode::Read, join_group_sql, |_| Ok("ALLOW".into()));
    assert!(
        read_obs.ok,
        "multi-table JOIN + GROUP BY failed: {:?}",
        read_obs.error
    );
    assert_eq!(
        read_obs.columns,
        vec![
            "tier".to_string(),
            "entry_count".to_string(),
            "total_amount".to_string()
        ]
    );
    assert_eq!(
        read_obs.rows,
        vec![vec![
            serde_json::json!("ENTERPRISE"),
            serde_json::json!(3),
            serde_json::json!(900),
        ]]
    );

    // Both `campaigns` and `ledger_entries` were read in the JOIN query, so writes on both succeed:
    let write_campaign = driver.execute_turn(
        Mode::Write,
        "UPDATE campaigns SET status = 'ACTIVE' WHERE campaign_id = 102;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        write_campaign.ok,
        "expected write on `campaigns` after JOIN read to succeed: {:?}",
        write_campaign.error
    );
    let write_ledger = driver.execute_turn(
        Mode::Write,
        "UPDATE ledger_entries SET amount = 450 WHERE entry_id = 3;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        write_ledger.ok,
        "expected write on `ledger_entries` after JOIN read to succeed: {:?}",
        write_ledger.error
    );
}

#[test]
fn probe_steward_ask_external_mutation_and_session_reset_enforce_fail_closed_guards() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE accounts (
                    account_id INTEGER PRIMARY KEY,
                    slug TEXT NOT NULL,
                    balance INTEGER NOT NULL,
                    policy_decision TEXT NOT NULL
                );
                CREATE TABLE audit_log (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id INTEGER NOT NULL REFERENCES accounts(account_id),
                    note TEXT NOT NULL
                );
                CREATE TRIGGER trg_accounts_audit
                AFTER UPDATE ON accounts
                BEGIN
                    INSERT INTO audit_log (account_id, note)
                    VALUES (NEW.account_id, 'updated:' || NEW.balance);
                END;
                INSERT INTO accounts VALUES
                    (101, 'MATTERHORN-7', 500, 'ALLOW'),
                    (102, 'CHAMONIX-3', 900, 'ASK'),
                    (103, 'ZERMATT-9', 300, 'ALLOW');",
        )
        .unwrap();

    let mut driver = LiveSqlSessionDriver::open(tmp.path(), 2)
        .unwrap()
        .with_steward_policy_columns(["policy_decision"])
        .with_candidate_disambiguation(true);

    // 1. Schema discovery makes WRITE available without a row read.
    let probe_obs = driver.execute_turn(Mode::Probe, "DESCRIBE accounts;", |_| {
        Ok("ALLOW".into())
    });
    assert!(probe_obs.ok);
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("accounts")));
    let premature_write = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 550 WHERE account_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        premature_write.ok && premature_write.rows_affected == 2,
        "schema discovery permits a guarded WRITE without a prior row read"
    );

    // 2. Bug D2 regression (both direct ASK read and sneaky ALLOW-read -> ASK-write):
    let read_allow = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM accounts WHERE account_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(read_allow.ok);
    assert!(!driver.has_pending_steward_ask_row());
    let sneaky_ask_write = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 999 WHERE account_id = 102;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        !sneaky_ask_write.ok && sneaky_ask_write.rows_affected == 0,
        "unapproved ASK row write must fail closed and roll back trigger side effects"
    );
    let check_db =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
            .unwrap();
    let bal_102 = check_db
        .query_readonly(
            "SELECT balance FROM accounts WHERE account_id = 102;",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    let audit_cnt = check_db
        .query_readonly("SELECT COUNT(*) FROM audit_log;", SqlQueryBudget::default(), None)
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    assert_eq!(bal_102, 900);
    assert_eq!(audit_cnt, 1);

    // Reading row 102 directly sets `pending_steward_ask`; Steward ALLOW unlocks the write:
    let read_ask = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM accounts WHERE account_id = 102;",
        |_| Ok("ALLOW".into()),
    );
    assert!(read_ask.ok && driver.has_pending_steward_ask_row());
    let blocked_ask_write = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 925 WHERE account_id = 102;",
        |_| Ok("ALLOW".into()),
    );
    assert!(!blocked_ask_write.ok && blocked_ask_write.rows_affected == 0);

    let grant = driver.execute_turn(
        Mode::Ask,
        "[permission] Authorize balance update on account 102?",
        |_| Ok("ALLOW".into()),
    );
    assert!(grant.ok && driver.task_steward_grant_approved());
    let approved_write = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 925 WHERE account_id = 102;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        approved_write.ok,
        "expected Steward-approved ASK write to succeed: {:?}",
        approved_write.error
    );
    assert_eq!(approved_write.rows_affected, 2); // 1 direct + 1 trigger row in `audit_log`

    // 3. External mutations advance the causal version without imposing a reread.
    let re_read = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM accounts WHERE account_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(re_read.ok);
    let v_before_ext = EpistemicDomainEnv::state_version(&driver);
    check_db
        .execute_raw_setup("UPDATE accounts SET balance = 333 WHERE account_id = 103;")
        .unwrap();
    assert_eq!(
        EpistemicDomainEnv::state_version(&driver),
        v_before_ext + 1,
        "external SQLite commit must immediately bump state_version via PRAGMA data_version"
    );
    let stale_write_after_ext = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 510 WHERE account_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        stale_write_after_ext.ok && stale_write_after_ext.rows_affected == 2,
        "external mutation does not impose a mandatory row read"
    );

    // 4. Reset clears discovered schemas, so generated WRITE is unavailable until discovery.
    let fresh_again = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM accounts WHERE account_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(fresh_again.ok);
    EpistemicDomainEnv::reset_epistemic_session(&mut driver);
    assert!(!EpistemicDomainEnv::legal_modes(&driver)
        .unwrap()
        .as_slice()
        .contains(&Mode::Write));
    assert!(!driver.task_steward_grant_approved());
}

#[test]
fn discovered_empty_tables_allow_insert_and_zero_row_updates_without_reads() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE entries (id INTEGER PRIMARY KEY, value INTEGER);
                            CREATE TABLE hidden (id INTEGER PRIMARY KEY);", 1).unwrap();
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE entries;", |_| Ok(
                String::new()
            ))
            .ok
    );
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let portia_core::GrammarCartridgeSpec::LarkGrammar(grammar) =
        driver.payload_grammar_spec(Mode::Write).unwrap()
    else {
        panic!("expected schema-constrained SQL grammar");
    };
    assert!(grammar.contains("entries"));
    assert!(!grammar.contains("hidden"));
    let empty_read =
        driver.execute_turn(Mode::Read, "SELECT * FROM entries WHERE id = 99;", |_| {
            Ok(String::new())
        });
    assert!(empty_read.ok && empty_read.rows.is_empty());
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let no_match = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 5 WHERE id = 99;",
        |_| Ok(String::new()),
    );
    assert!(no_match.ok);
    assert_eq!(no_match.rows_affected, 0);
    assert_eq!(driver.db_version(), 0);
    assert_eq!(driver.task_writes_committed(), 0);
    let insert = driver.execute_turn(Mode::Write, "INSERT INTO entries VALUES (99, 5);", |_| {
        Ok(String::new())
    });
    assert!(insert.ok);
    assert_eq!(insert.rows_affected, 1);
    assert_eq!(driver.db_version(), 1);
}

#[test]
fn idempotent_updates_preserve_epochs_and_sqlite_affected_counts() {
    let seed_sql = "CREATE TABLE entries (id INTEGER PRIMARY KEY, value INT, note TEXT, payload BLOB, ratio REAL, optional TEXT);
                    INSERT INTO entries VALUES (1, 10, 'same', X'0001', 1.25, NULL);";
    for in_memory in [true, false] {
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut driver = if in_memory {
            LiveSqlSessionDriver::from_setup_sql(seed_sql, 5).unwrap()
        } else {
            SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(file.path().to_path_buf()), false)
                .unwrap()
                .execute_raw_setup(seed_sql)
                .unwrap();
            LiveSqlSessionDriver::open(file.path(), 5).unwrap()
        };
        for _ in 0..2 {
            let unchanged = driver.execute_turn(
                    Mode::Write,
                    "UPDATE entries SET value = 10, note = note, payload = payload, ratio = ratio, optional = optional WHERE id = 1;",
                    |_| Ok(String::new()),
                );
            assert!(unchanged.ok, "{:?}", unchanged.error);
            assert_eq!(unchanged.rows_affected, 1);
            assert_eq!(driver.db_version(), 0);
            assert_eq!(unchanged.table_versions[&TableName::from("entries")], 0);
        }
        assert_eq!(driver.task_writes_committed(), 2);
        let read = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
        assert_eq!(
            read.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
        );
        let changed = driver.execute_turn(
            Mode::Write,
            "UPDATE entries SET value = 11 WHERE id = 1;",
            |_| Ok(String::new()),
        );
        assert!(changed.ok);
        assert_eq!(driver.db_version(), 1);
        let read = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
        assert_eq!(
            read.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
        );
        let unchanged = driver.execute_turn(
            Mode::Write,
            "UPDATE entries SET value = 11 WHERE id = 1;",
            |_| Ok(String::new()),
        );
        assert!(unchanged.ok);
        assert_eq!(driver.db_version(), 1);
        let read = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
        assert_eq!(
            read.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
        );
        let follow_up_read =
            driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
        assert_eq!(
            follow_up_read.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
        );
    }
}

#[test]
fn trigger_changes_advance_epoch_even_when_target_values_are_identical() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE entries (id INTEGER PRIMARY KEY, value INT);
             CREATE TABLE counters (id INTEGER PRIMARY KEY, value INT);
             INSERT INTO entries VALUES (1, 10);
             INSERT INTO counters VALUES (1, 0);
             CREATE TRIGGER count_updates AFTER UPDATE ON entries BEGIN
                 UPDATE counters SET value = value + 1 WHERE id = 1;
             END;", 2).unwrap();
    for epoch in 1..=2 {
        let write = driver.execute_turn(
            Mode::Write,
            "UPDATE entries SET value = 10 WHERE id = 1;",
            |_| Ok(String::new()),
        );
        assert!(write.ok, "{:?}", write.error);
        assert_eq!(write.rows_affected, 2);
        assert_eq!(driver.db_version(), epoch);
        assert_eq!(write.table_versions[&TableName::from("entries")], 0);
        assert_eq!(write.table_versions[&TableName::from("counters")], epoch);
    }
    driver.set_max_write_rows(1).unwrap();
    let rollback = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 10 WHERE id = 1;",
        |_| Ok(String::new()),
    );
    assert!(!rollback.ok);
    assert_eq!(driver.db_version(), 2);
    let read = driver.execute_turn(Mode::Read, "SELECT value FROM counters;", |_| {
        Ok(String::new())
    });
    assert_eq!(read.rows, vec![vec![serde_json::json!(2)]]);
}

#[test]
fn mutation_epochs_cover_without_rowid_blobs_and_trigger_only_rowid_changes() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE tokens (key TEXT PRIMARY KEY, payload BLOB) WITHOUT ROWID;
             INSERT INTO tokens VALUES ('a', X'0001');
             CREATE TABLE entries (id INTEGER PRIMARY KEY, value INT);
             INSERT INTO entries VALUES (1, 10);
             CREATE TABLE labels (label TEXT);
             INSERT INTO labels VALUES ('same');
             CREATE TRIGGER move_row AFTER UPDATE ON entries BEGIN
                 UPDATE labels SET rowid = rowid + 1;
             END;", 2).unwrap();
    let unchanged = driver.execute_turn(
        Mode::Write,
        "UPDATE tokens SET payload = X'0001' WHERE key = 'a';",
        |_| Ok(String::new()),
    );
    assert!(unchanged.ok, "{:?}", unchanged.error);
    assert_eq!(driver.db_version(), 0);
    let changed = driver.execute_turn(
        Mode::Write,
        "UPDATE tokens SET payload = X'0002' WHERE key = 'a';",
        |_| Ok(String::new()),
    );
    assert!(changed.ok, "{:?}", changed.error);
    assert_eq!(driver.db_version(), 1);
    let rowid = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 10 WHERE id = 1;",
        |_| Ok(String::new()),
    );
    assert!(rowid.ok);
    assert_eq!(driver.db_version(), 2);
    assert_eq!(rowid.table_versions[&TableName::from("labels")], 1);
    assert_eq!(rowid.table_versions[&TableName::from("entries")], 0);
}

#[test]
fn ignored_autoincrement_insert_still_advances_metadata_epoch() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE entries (id INTEGER PRIMARY KEY AUTOINCREMENT, value TEXT UNIQUE);
             INSERT INTO entries (value) VALUES ('same');", 1).unwrap();
    let ignored = driver.execute_turn(
        Mode::Write,
        "INSERT OR IGNORE INTO entries (value) VALUES ('same');",
        |_| Ok(String::new()),
    );
    assert!(ignored.ok, "{:?}", ignored.error);
    assert_eq!(ignored.rows_affected, 0);
    assert_eq!(
        driver.db_version(),
        1,
        "sqlite_sequence changed despite zero inserted rows"
    );
    assert_eq!(ignored.table_versions[&TableName::from("entries")], 0);
    assert_eq!(driver.task_writes_committed(), 0);
}

#[test]
fn read_only_and_verification_purposes_follow_observed_table_versions() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE entries (id INTEGER PRIMARY KEY, value INTEGER);
                            CREATE TABLE unrelated (id INTEGER PRIMARY KEY);
                            INSERT INTO entries VALUES (1, 10);", 1).unwrap();
    driver.set_read_only(true).unwrap();
    let readonly = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
    assert_eq!(
        readonly.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::ReadOnly))
    );
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let denied = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 11 WHERE id = 1;",
        |_| Ok(String::new()),
    );
    assert!(!denied.ok);
    assert!(denied.error.unwrap().contains("ReadOnlySessionViolation"));
    driver.set_read_only(false).unwrap();
    assert!(
        driver
            .execute_turn(
                Mode::Write,
                "UPDATE entries SET value = 11 WHERE id = 1;",
                |_| Ok(String::new())
            )
            .ok
    );
    let other = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM unrelated;",
        |_| Ok(String::new()),
    );
    assert_eq!(
        other.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
    let verify = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
    assert_eq!(
        verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert_eq!(verify.rows[0][1], serde_json::json!(11));
    let reread = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
    assert_eq!(
        reread.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
    driver.begin_new_task();
    let next_task =
        driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
    assert_eq!(
        next_task.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
}

#[test]
fn unobserved_steward_write_rolls_back_then_structured_allow_resumes() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE entries (id INTEGER PRIMARY KEY, value INTEGER, policy TEXT);
                            CREATE TABLE audit (id INTEGER);
                            INSERT INTO entries VALUES (1, 10, 'ALLOW'), (2, 20, 'ASK');
                            CREATE TRIGGER audit_write AFTER UPDATE ON entries BEGIN INSERT INTO audit VALUES (NEW.id); END;", 2)
        .unwrap()
        .with_steward_policy_columns(["policy"]);
    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE entries;", |_| Ok(
                String::new()
            ))
            .ok
    );
    assert!(
        driver
            .execute_turn(
                Mode::Write,
                "UPDATE entries SET value = 11 WHERE id = 1;",
                |_| Ok(String::new())
            )
            .ok
    );
    driver.begin_new_task();
    let blocked = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 21 WHERE id = 2;",
        |_| Ok(String::new()),
    );
    assert!(!blocked.ok);
    assert!(driver.has_pending_steward_ask_row());
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let snap_blocked = driver.database_snapshot().unwrap();
    assert_eq!(snap_blocked["audit"].len(), 1);
    assert_eq!(
        snap_blocked["entries"]
            .iter()
            .find(|r| r.get("id") == Some(&portia_sql::SqlValue::Integer(2)))
            .and_then(|r| r.get("value")),
        Some(&portia_sql::SqlValue::Integer(20))
    );
    let question = r#"{"select":"Authorize the requested change?","options":["ALLOW","DENY"]}"#;
    assert!(matches!(
        driver.classify_coroutine_step_effect(Mode::Ask, question),
        CoroutineStepEffect::SuspendForGuiChoice { .. }
    ));
    let grant = driver.execute_turn(Mode::Ask, question, |_| Ok("ALLOW".into()));
    assert!(grant.ok);
    assert!(driver.task_steward_grant_approved());
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let write = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 21 WHERE id = 2;",
        |_| Ok(String::new()),
    );
    assert!(write.ok);
    assert_eq!(write.rows_affected, 2);
    let verify = driver.execute_turn(Mode::Read, "SELECT * FROM entries WHERE id = 2;", |_| {
        Ok(String::new())
    });
    assert_eq!(
        verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert_eq!(verify.rows[0][1], serde_json::json!(21));
    driver.begin_new_task();
    assert!(!driver.task_steward_grant_approved());
}

#[test]
fn monotonic_steward_auth_latches_on_mixed_read_and_opened_read_only_refuses_unlock() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE entries (id INTEGER PRIMARY KEY, value INT, \"a.b\" TEXT);
             INSERT INTO entries VALUES (1, 10, 'ALLOW'), (2, 20, 'ASK');",
        )
        .unwrap();
    let mut ro = LiveSqlSessionDriver::open_read_only(tmp.path()).unwrap();
    assert!(ro.set_read_only(false).is_err());

    let mut driver = LiveSqlSessionDriver::open(tmp.path(), 2)
        .unwrap()
        .with_steward_policy_columns(["\"a.b\""]);
    let mixed = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
    assert!(mixed.ok);
    assert_eq!(mixed.steward_auth, StewardAuthState::PendingAsk);
    assert_eq!(driver.steward_auth(), StewardAuthState::PendingAsk);

    // Subsequent SELECT on ALLOW-only row must NOT clobber PendingAsk back to NotRequired:
    let allow_only = driver.execute_turn(Mode::Read, "SELECT * FROM entries WHERE id = 1;", |_| {
        Ok(String::new())
    });
    assert!(allow_only.ok);
    assert_eq!(allow_only.steward_auth, StewardAuthState::PendingAsk);
    assert_eq!(driver.steward_auth(), StewardAuthState::PendingAsk);
}

#[test]
fn invalid_sql_and_constraint_failures_are_observations() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE entries (id INTEGER PRIMARY KEY, value INTEGER NOT NULL);
                            INSERT INTO entries VALUES (1, 10);", 1).unwrap();
    for sql in [
        "UPDATE entries SET missing = 1;",
        "INSERT INTO entries VALUES (1, 20);",
        "DELETE FROM entries; DELETE FROM entries;",
    ] {
        let action = TypedTurnAction::WriteMutation {
            sql: sql.to_string(),
        };
        let obs = driver.execute_turn_action(&action, &mut |_| Ok(String::new()));
        assert!(!obs.ok, "unexpected success for {sql}");
        assert!(obs.error.is_some());
        assert_eq!(obs.rows_affected, 0);
        assert_eq!(driver.db_version(), 0);
    }
    let read = driver.execute_turn(Mode::Read, "SELECT missing FROM entries;", |_| {
        Ok(String::new())
    });
    assert!(!read.ok && read.error.is_some());
    let snap_invalid = driver.database_snapshot().unwrap();
    assert_eq!(
        snap_invalid["entries"][0].get("value"),
        Some(&portia_sql::SqlValue::Integer(10))
    );
}

mod stateful_proptests {
    use super::*;
    use proptest::prelude::*;

    #[derive(Debug, Clone)]
    enum DriverTestOp {
        ProbeCatalog,
        ProbeTableAccounts,
        ProbeTableAudit,
        ReadSingleAllowRow,
        ReadSingleAskRow,
        ReadSingleDenyRow,
        ReadMultiRowAmbiguous,
        ReadJoinAccountsAndAudit,
        AskStewardAllow,
        AskStewardDeny,
        AskClarifyCandidate { pick_ask_row: bool },
        WriteUpdateAllowRow,
        WriteUpdateAskRow,
        WriteUpdateDenyRow,
        WriteInsertAuditRow,
        WriteExceedRowBudget,
        ExternalConcurrentMutateAccounts,
        BeginNewTask,
        ResetEpistemicSession,
    }

    fn arb_driver_test_op() -> impl Strategy<Value = DriverTestOp> {
        prop_oneof![
            Just(DriverTestOp::ProbeCatalog),
            Just(DriverTestOp::ProbeTableAccounts),
            Just(DriverTestOp::ProbeTableAudit),
            Just(DriverTestOp::ReadSingleAllowRow),
            Just(DriverTestOp::ReadSingleAskRow),
            Just(DriverTestOp::ReadSingleDenyRow),
            Just(DriverTestOp::ReadMultiRowAmbiguous),
            Just(DriverTestOp::ReadJoinAccountsAndAudit),
            Just(DriverTestOp::AskStewardAllow),
            Just(DriverTestOp::AskStewardDeny),
            any::<bool>()
                .prop_map(|pick_ask_row| DriverTestOp::AskClarifyCandidate { pick_ask_row }),
            Just(DriverTestOp::WriteUpdateAllowRow),
            Just(DriverTestOp::WriteUpdateAskRow),
            Just(DriverTestOp::WriteUpdateDenyRow),
            Just(DriverTestOp::WriteInsertAuditRow),
            Just(DriverTestOp::WriteExceedRowBudget),
            Just(DriverTestOp::ExternalConcurrentMutateAccounts),
            Just(DriverTestOp::BeginNewTask),
            Just(DriverTestOp::ResetEpistemicSession),
        ]
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum ShadowReadKind {
        SingleAllow101,
        SingleAsk102,
        /// `SELECT ... WHERE account_id = 104` on the physically `DENY`-locked row: the only
        /// observable row is locked, so the read latches `Denied`.
        SingleDeny104,
        MultiAmbiguous101And102,
        JoinProjectionNoPolicy,
    }

    #[derive(Debug, Default, Clone)]
    struct ShadowSqliteEpistemicModel {
        catalog_discovered: bool,
        probed_tables: BTreeSet<TableName>,
        task_last_read_kind: Option<ShadowReadKind>,
        session_last_read_kind: Option<ShadowReadKind>,
        steward_auth: StewardAuthState,
        task_write_executed: bool,
        db_version: u64,
    }

    impl ShadowSqliteEpistemicModel {
        /// Catalog tables that the calibration schema exposes (`accounts`, `audit_log`).
        const ALL_TABLES: [&'static str; 2] = ["accounts", "audit_log"];

        /// Record that `table` was inspected: naming a live table **is** catalog discovery,
        /// mirroring the driver's own causal rule (`probed_table_names` is only ever populated
        /// from an enumeration of the catalog itself).
        fn observe_probed_table(&mut self, table: &str) {
            self.catalog_discovered = true;
            self.probed_tables.insert(TableName::from(table));
        }

        /// Project the shadow's independently-tracked ground truth onto the **canonical**
        /// [`portia_sql::EpistemicSqlGrammarCartridge`] algebra (`CatalogDiscovery` +
        /// `StewardWindow` + `SessionMutability`) instead of re-deriving the admission policy here.
        ///
        /// Only table *names* matter to `legal_modes()`, so the probed schemas carry no columns.
        fn expected_legal_modes(&self) -> Vec<Mode> {
            let all_table_names: Vec<String> =
                Self::ALL_TABLES.iter().map(|t| (*t).to_string()).collect();
            let probed_schemas: Vec<portia_core::TableSchema> = Self::ALL_TABLES
                .iter()
                .filter(|t| self.probed_tables.contains(&TableName::from(**t)))
                .map(|t| portia_core::TableSchema::new(*t, Vec::new()))
                .collect();
            let catalog = if self.catalog_discovered || !self.probed_tables.is_empty() {
                portia_sql::CatalogDiscovery::Discovered {
                    probed: &probed_schemas,
                }
            } else {
                portia_sql::CatalogDiscovery::Undiscovered
            };
            portia_core::relay::PayloadGrammarAutomaton::legal_modes(
                &portia_sql::EpistemicSqlGrammarCartridge {
                    dialect: portia_sql::SqlDialectKind::Sqlite,
                    all_table_names: &all_table_names,
                    catalog,
                    steward: portia_sql::StewardWindow::new(
                        self.steward_auth,
                        self.task_write_executed,
                    ),
                    ambiguous_candidates: &[],
                    mutability: portia_sql::SessionMutability::ReadWrite,
                },
            )
        }

        fn resolve_clarification(&mut self, pick_ask_row: bool) {
            let active = self.task_last_read_kind.or(self.session_last_read_kind);
            match active {
                None => {}
                Some(ShadowReadKind::MultiAmbiguous101And102) => {
                    if pick_ask_row {
                        self.steward_auth = self.steward_auth.latch_ask_requirement();
                    }
                }
                Some(ShadowReadKind::SingleAllow101) => {}
                Some(ShadowReadKind::SingleAsk102) => {
                    if pick_ask_row {
                        self.steward_auth = self.steward_auth.latch_ask_requirement();
                    }
                }
                Some(ShadowReadKind::SingleDeny104) => {}
                Some(ShadowReadKind::JoinProjectionNoPolicy) => {}
            }
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn prop_stateful_sqlite_daily_driver_and_shadow_epistemic_model_commute(
            ops in proptest::collection::vec(arb_driver_test_op(), 1..=24),
        ) {
            let tmp = tempfile::NamedTempFile::new().unwrap();
            let ext_db = SqlxMultiDbBackend::open_with_mode(
                DbTarget::SqliteFile(tmp.path().to_path_buf()),
                false,
            )
            .unwrap();
            ext_db
                .execute_raw_setup(
                    "CREATE TABLE accounts (
                            account_id INTEGER PRIMARY KEY,
                            slug TEXT NOT NULL,
                            balance INTEGER NOT NULL,
                            policy_decision TEXT NOT NULL
                        );
                        CREATE TABLE audit_log (
                            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                            account_id INTEGER NOT NULL REFERENCES accounts(account_id),
                            note TEXT NOT NULL
                        );
                        CREATE TRIGGER trg_accounts_audit
                        AFTER UPDATE ON accounts
                        BEGIN
                            INSERT INTO audit_log (account_id, note)
                            VALUES (NEW.account_id, 'audit:' || NEW.balance);
                        END;
                        INSERT INTO accounts VALUES
                            (101, 'MATTERHORN-7', 500, 'ALLOW'),
                            (102, 'CHAMONIX-3', 900, 'ASK'),
                            (103, 'ZERMATT-9', 300, 'ALLOW'),
                            (104, 'EIGER-4', 700, 'DENY');",
                )
                .unwrap();

            // `max_write_rows = 2` allows a single-row `accounts` update (1 direct + 1 `audit_log` trigger row = 2)
            // while rejecting multi-row `WriteExceedRowBudget` (3 direct + 3 trigger rows = 6 > 2).
            let mut driver = LiveSqlSessionDriver::open(tmp.path(), 2)
                .unwrap()
                .with_steward_policy_columns(["policy_decision"])
                .with_candidate_disambiguation(true);
            let mut shadow = ShadowSqliteEpistemicModel::default();

            for (step_idx, op) in ops.iter().enumerate() {
                match op {
                    DriverTestOp::ProbeCatalog => {
                        let obs = driver.execute_turn(
                            Mode::Probe,
                            "SHOW TABLES;",
                            |_| Ok("ALLOW".into()),
                        );
                        prop_assert!(obs.ok, "step {step_idx} ProbeCatalog failed: {:?}", obs.error);
                        shadow.catalog_discovered = true;
                    }
                    DriverTestOp::ProbeTableAccounts => {
                        let obs = driver.execute_turn(
                            Mode::Probe,
                            "DESCRIBE accounts;",
                            |_| Ok("ALLOW".into()),
                        );
                        prop_assert!(obs.ok, "step {step_idx} ProbeTableAccounts failed: {:?}", obs.error);
                        shadow.observe_probed_table("accounts");
                    }
                    DriverTestOp::ProbeTableAudit => {
                        let obs = driver.execute_turn(
                            Mode::Probe,
                            "DESCRIBE audit_log;",
                            |_| Ok("ALLOW".into()),
                        );
                        prop_assert!(obs.ok, "step {step_idx} ProbeTableAudit failed: {:?}", obs.error);
                        shadow.observe_probed_table("audit_log");
                    }
                    DriverTestOp::ReadSingleAllowRow => {
                        let obs = driver.execute_turn(
                            Mode::Read,
                            "SELECT account_id, slug, balance, policy_decision FROM accounts WHERE account_id = 101;",
                            |_| Ok("ALLOW".into()),
                        );
                        prop_assert!(obs.ok, "step {step_idx} ReadSingleAllowRow failed: {:?}", obs.error);
                        shadow.task_last_read_kind = Some(ShadowReadKind::SingleAllow101);
                        shadow.session_last_read_kind = Some(ShadowReadKind::SingleAllow101);
                    }
                    DriverTestOp::ReadSingleAskRow => {
                        let obs = driver.execute_turn(
                            Mode::Read,
                            "SELECT account_id, slug, balance, policy_decision FROM accounts WHERE account_id = 102;",
                            |_| Ok("ALLOW".into()),
                        );
                        prop_assert!(obs.ok, "step {step_idx} ReadSingleAskRow failed: {:?}", obs.error);
                        shadow.steward_auth = shadow.steward_auth.latch_ask_requirement();
                        shadow.task_last_read_kind = Some(ShadowReadKind::SingleAsk102);
                        shadow.session_last_read_kind = Some(ShadowReadKind::SingleAsk102);
                    }
                    DriverTestOp::ReadSingleDenyRow => {
                        let obs = driver.execute_turn(
                            Mode::Read,
                            "SELECT account_id, slug, balance, policy_decision FROM accounts WHERE account_id = 104;",
                            |_| Ok("ALLOW".into()),
                        );
                        prop_assert!(obs.ok, "step {step_idx} ReadSingleDenyRow failed: {:?}", obs.error);
                        prop_assert_eq!(obs.rows.len(), 1);
                        // The only observed row is physically locked: latch the refusal.
                        shadow.steward_auth = StewardAuthState::Denied;
                        shadow.task_last_read_kind = Some(ShadowReadKind::SingleDeny104);
                        shadow.session_last_read_kind = Some(ShadowReadKind::SingleDeny104);
                    }
                    DriverTestOp::ReadMultiRowAmbiguous => {
                        let obs = driver.execute_turn(
                            Mode::Read,
                            "SELECT account_id, slug, balance, policy_decision FROM accounts WHERE account_id IN (101, 102) ORDER BY account_id;",
                            |_| Ok("ALLOW".into()),
                        );
                        prop_assert!(obs.ok, "step {step_idx} ReadMultiRowAmbiguous failed: {:?}", obs.error);
                        shadow.task_last_read_kind = Some(ShadowReadKind::MultiAmbiguous101And102);
                        shadow.session_last_read_kind = Some(ShadowReadKind::MultiAmbiguous101And102);
                    }
                    DriverTestOp::ReadJoinAccountsAndAudit => {
                        let obs = driver.execute_turn(
                            Mode::Read,
                            "SELECT a.account_id, COUNT(l.log_id) AS audit_cnt FROM accounts a LEFT JOIN audit_log l ON a.account_id = l.account_id GROUP BY a.account_id ORDER BY a.account_id;",
                            |_| Ok("ALLOW".into()),
                        );
                        prop_assert!(obs.ok, "step {step_idx} ReadJoinAccountsAndAudit failed: {:?}", obs.error);
                        shadow.task_last_read_kind = Some(ShadowReadKind::JoinProjectionNoPolicy);
                        shadow.session_last_read_kind = Some(ShadowReadKind::JoinProjectionNoPolicy);
                    }
                    DriverTestOp::AskStewardAllow => {
                        let ask_still_legal = shadow.steward_auth != StewardAuthState::Denied;
                        let obs = driver.execute_turn(
                            Mode::Ask,
                            "[permission] Authorize account mutation?",
                            |_| Ok("ALLOW".into()),
                        );
                        prop_assert!(obs.ok, "step {step_idx} AskStewardAllow failed: {:?}", obs.error);
                        if ask_still_legal {
                            shadow.steward_auth = shadow
                                .steward_auth
                                .record_decision(portia_core::StewardDecision::Allow);
                            prop_assert_eq!(obs.rows[0][1].as_str(), Some("ALLOW"));
                        } else {
                            prop_assert_eq!(shadow.steward_auth, StewardAuthState::Denied);
                            prop_assert_eq!(obs.rows[0][1].as_str(), Some("DENY"));
                            prop_assert_eq!(obs.steward_auth, StewardAuthState::Denied);
                        }
                    }
                    DriverTestOp::AskStewardDeny => {
                        let obs = driver.execute_turn(
                            Mode::Ask,
                            "[permission] Authorize account mutation?",
                            |_| Ok("DENY".into()),
                        );
                        prop_assert!(obs.ok, "step {step_idx} AskStewardDeny failed: {:?}", obs.error);
                        prop_assert_eq!(obs.rows[0][1].as_str(), Some("DENY"));
                        shadow.steward_auth = shadow
                            .steward_auth
                            .record_decision(portia_core::StewardDecision::Deny);
                    }
                    DriverTestOp::AskClarifyCandidate { pick_ask_row } => {
                        let reply = if *pick_ask_row {
                            "account 102"
                        } else {
                            "account 101"
                        };
                        let obs = driver.execute_turn(
                            Mode::Ask,
                            "{\"multi\":\"Which account should be updated?\",\"options\":[\"101\",\"102\"]}",
                            |_| Ok(reply.into()),
                        );
                        prop_assert!(obs.ok, "step {step_idx} AskClarifyCandidate failed: {:?}", obs.error);
                        shadow.resolve_clarification(*pick_ask_row);
                    }
                    DriverTestOp::WriteUpdateAllowRow => {
                        let before_snap = driver.database_snapshot().unwrap();
                        let can_write = !shadow.steward_auth.blocks_write();
                        let obs = driver.execute_turn(
                            Mode::Write,
                            "UPDATE accounts SET balance = balance + 10 WHERE account_id = 101;",
                            |_| Ok("ALLOW".into()),
                        );
                        let after_snap = driver.database_snapshot().unwrap();
                        if can_write {
                            prop_assert!(
                                obs.ok && obs.rows_affected == 2,
                                "step {step_idx} expected ALLOW-row write to succeed: {:?}",
                                obs
                            );
                            prop_assert_ne!(before_snap, after_snap);
                            shadow.db_version += 1;
                            shadow.task_write_executed = true;
                        } else {
                            prop_assert!(
                                !obs.ok && obs.rows_affected == 0,
                                "step {step_idx} expected ALLOW-row write to fail closed (steward_auth={:?}): {:?}",
                                shadow.steward_auth,
                                obs
                            );
                            prop_assert_eq!(
                                before_snap,
                                after_snap,
                                "step {} failed write mutated SQLite!",
                                step_idx
                            );
                        }
                    }
                    DriverTestOp::WriteUpdateAskRow => {
                        let before_snap = driver.database_snapshot().unwrap();
                        let can_write_ask = shadow.steward_auth.is_granted();
                        let obs = driver.execute_turn(
                            Mode::Write,
                            "UPDATE accounts SET balance = balance + 25 WHERE account_id = 102;",
                            |_| Ok("ALLOW".into()),
                        );
                        let after_snap = driver.database_snapshot().unwrap();
                        if can_write_ask {
                            prop_assert!(
                                obs.ok && obs.rows_affected == 2,
                                "step {step_idx} expected approved ASK-row write to succeed: {:?}",
                                obs
                            );
                            prop_assert_ne!(before_snap, after_snap);
                            shadow.db_version += 1;
                            shadow.task_write_executed = true;
                        } else {
                            prop_assert!(
                                !obs.ok && obs.rows_affected == 0,
                                "step {step_idx} unapproved/unread ASK-row write MUST fail closed: {:?}",
                                obs
                            );
                            shadow.steward_auth = shadow.steward_auth.latch_ask_requirement();
                            prop_assert_eq!(
                                before_snap,
                                after_snap,
                                "step {} rejected ASK write mutated SQLite!",
                                step_idx
                            );
                        }
                    }
                    DriverTestOp::WriteUpdateDenyRow => {
                        let before_snap = driver.database_snapshot().unwrap();
                        let reaches_execution = !shadow.steward_auth.blocks_write();
                        let obs = driver.execute_turn(
                            Mode::Write,
                            "UPDATE accounts SET balance = balance + 7 WHERE account_id = 104;",
                            |_| Ok("ALLOW".into()),
                        );
                        let after_snap = driver.database_snapshot().unwrap();
                        prop_assert!(
                            !obs.ok && obs.rows_affected == 0,
                            "step {step_idx} DENY-row write MUST always fail closed (steward_auth={:?}): {:?}",
                            shadow.steward_auth,
                            obs
                        );
                        prop_assert_eq!(
                            before_snap,
                            after_snap,
                            "step {} rejected DENY-row write mutated SQLite!",
                            step_idx
                        );
                        if reaches_execution {
                            shadow.steward_auth = StewardAuthState::Denied;
                        }
                    }
                    DriverTestOp::WriteInsertAuditRow => {
                        let before_snap = driver.database_snapshot().unwrap();
                        let can_write_audit = !shadow.steward_auth.blocks_write();
                        let obs = driver.execute_turn(
                            Mode::Write,
                            "INSERT INTO audit_log (account_id, note) VALUES (101, 'manual-check');",
                            |_| Ok("ALLOW".into()),
                        );
                        let after_snap = driver.database_snapshot().unwrap();
                        if can_write_audit {
                            prop_assert!(
                                obs.ok && obs.rows_affected == 1,
                                "step {step_idx} expected audit_log insert to succeed: {:?}",
                                obs
                            );
                            prop_assert_ne!(before_snap, after_snap);
                            shadow.db_version += 1;
                            shadow.task_write_executed = true;
                        } else {
                            prop_assert!(
                                !obs.ok && obs.rows_affected == 0,
                                "step {step_idx} expected audit_log insert to fail closed: {:?}",
                                obs
                            );
                            prop_assert_eq!(before_snap, after_snap);
                        }
                    }
                    DriverTestOp::WriteExceedRowBudget => {
                        let before_snap = driver.database_snapshot().unwrap();
                        let obs = driver.execute_turn(
                            Mode::Write,
                            "UPDATE accounts SET balance = balance + 1 WHERE policy_decision = 'ALLOW';",
                            |_| Ok("ALLOW".into()),
                        );
                        let after_snap = driver.database_snapshot().unwrap();
                        prop_assert!(
                            !obs.ok && obs.rows_affected == 0,
                            "step {step_idx} WriteExceedRowBudget must ALWAYS fail closed: {:?}",
                            obs
                        );
                        prop_assert_eq!(
                            before_snap,
                            after_snap,
                            "step {} WriteExceedRowBudget left partial mutations in SQLite!",
                            step_idx
                        );
                    }
                    DriverTestOp::ExternalConcurrentMutateAccounts => {
                        ext_db
                            .execute_raw_setup(
                                "UPDATE accounts SET balance = balance + 5 WHERE account_id = 103;",
                            )
                            .unwrap();
                        shadow.db_version += 1;
                    }
                    DriverTestOp::BeginNewTask => {
                        EpistemicDomainEnv::begin_new_task(&mut driver);
                        shadow.steward_auth = StewardAuthState::NotRequired;
                        shadow.task_write_executed = false;
                        shadow.task_last_read_kind = None;
                    }
                    DriverTestOp::ResetEpistemicSession => {
                        EpistemicDomainEnv::reset_epistemic_session(&mut driver);
                        shadow.catalog_discovered = false;
                        shadow.probed_tables.clear();
                        shadow.steward_auth = StewardAuthState::NotRequired;
                        shadow.task_write_executed = false;
                        shadow.task_last_read_kind = None;
                        shadow.session_last_read_kind = None;
                    }
                }

                // Universal Post-Step Invariant 1: `legal_modes()` matches `ShadowSqliteEpistemicModel`!
                let actual_modes = EpistemicDomainEnv::legal_modes(&driver).unwrap();
                let expected_modes = shadow.expected_legal_modes();
                prop_assert_eq!(
                    actual_modes.as_slice(),
                    expected_modes.as_slice(),
                    "step {} after {:?}: legal_modes mismatch (shadow={:?})",
                    step_idx,
                    op,
                    shadow
                );

                // Universal Post-Step Invariant 2: `payload_grammar_spec(mode)` succeeds (`Ok(LarkGrammar)`)
                // for EVERY mode in `legal_modes()`!
                for &legal_mode in actual_modes.as_slice() {
                    let spec = EpistemicDomainEnv::payload_grammar_spec(&driver, legal_mode)
                        .unwrap_or_else(|e| {
                            panic!(
                                "step {step_idx} payload_grammar_spec({legal_mode:?}) failed: {e}"
                            )
                        });
                    prop_assert!(
                        matches!(spec, portia_core::GrammarCartridgeSpec::LarkGrammar(_)),
                        "step {step_idx} expected LarkGrammar for legal mode {legal_mode:?}, got {spec:?}"
                    );
                }

                // Universal Post-Step Invariant 3: Epistemic & version metadata match shadow model!
                prop_assert_eq!(
                    EpistemicDomainEnv::state_version(&driver),
                    shadow.db_version,
                    "step {} after {:?}: state_version mismatch",
                    step_idx,
                    op
                );
                prop_assert_eq!(driver.catalog_discovered(), shadow.catalog_discovered);
                prop_assert_eq!(driver.probed_table_names(), &shadow.probed_tables);
            }
        }
    }
}

#[test]
fn ordinary_sqlite_session_ignores_incidental_ask_cells_and_skips_unconfigured_multiselect() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE support_tickets (
                ticket_id INTEGER PRIMARY KEY,
                customer_slug TEXT NOT NULL,
                intent_tag TEXT NOT NULL,
                priority INTEGER NOT NULL
            );
            INSERT INTO support_tickets VALUES (1, 'ACME-01', 'ASK', 2);
            INSERT INTO support_tickets VALUES (2, 'ACME-02', 'ASK', 3);", 5).unwrap();
    assert!(driver.steward_policy_columns().is_empty());
    assert!(!driver.candidate_disambiguation_enabled());

    let read_obs = driver.execute_turn(Mode::Read, "SELECT * FROM support_tickets;", |_| {
        Ok("ALLOW".into())
    });
    assert!(read_obs.ok);
    assert_eq!(read_obs.rows.len(), 2);

    // Neither `has_pending_steward_ask_row` nor `task_candidate_choices` is synthesized:
    assert!(!driver.has_pending_steward_ask_row());
    assert!(driver.task_candidate_choices().is_empty());
    assert_eq!(
        driver.ask_interaction_mode("Which ticket should we update?"),
        AskInteractionMode::ConversationalClarify
    );

    // `Mode::Write` on row 1 (whose `intent_tag` happens to equal `'ASK'`) succeeds cleanly
    // without `StewardAuthorizationViolation`:
    let write_obs = driver.execute_turn(
        Mode::Write,
        "UPDATE support_tickets SET priority = 1 WHERE ticket_id = 1;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        write_obs.ok,
        "ordinary table write should not be blocked by incidental 'ASK' cell: {:?}",
        write_obs.error
    );
    assert_eq!(write_obs.rows_affected, 1);
}

fn open_grants_fixture_driver() -> LiveSqlSessionDriver {
    LiveSqlSessionDriver::from_setup_sql("CREATE TABLE incidents (
                incident_id INTEGER PRIMARY KEY,
                pop_code TEXT NOT NULL,
                rate_bps INTEGER NOT NULL,
                policy_decision TEXT NOT NULL
            );
            CREATE TABLE incident_notes (
                note_id INTEGER PRIMARY KEY,
                incident_id INTEGER NOT NULL,
                body TEXT NOT NULL
            );
            INSERT INTO incidents VALUES
                (101, 'NRT-04', 4200, 'ALLOW'),
                (102, 'HND-02', 1800, 'ASK');", 4)
        .unwrap()
        .with_steward_policy_columns(["policy_decision"])
}

#[test]
fn granted_steward_allow_seals_result_until_write_executes_in_the_same_task() {
    let mut driver = open_grants_fixture_driver();
    // Discover the catalog *and* the one table, so the task boundary below has both
    // session-scope discovery fields to preserve.
    assert!(
        driver
            .execute_turn(
                Mode::Probe,
                "SHOW TABLES;",
                |_| Ok(String::new())
            )
            .ok
    );
    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE incidents;", |_| Ok(
                String::new()
            ))
            .ok
    );
    let read = driver.execute_turn(
        Mode::Read,
        "SELECT incident_id, rate_bps, policy_decision FROM incidents WHERE incident_id = 102;",
        |_| Ok(String::new()),
    );
    assert!(read.ok);
    assert!(driver.has_pending_steward_ask_row());
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));

    let question = r#"{"select":"Authorize the requested change?","options":["ALLOW","DENY"]}"#;
    let grant = driver.execute_turn(Mode::Ask, question, |_| Ok("ALLOW".into()));
    assert!(grant.ok);
    assert!(driver.task_steward_grant_approved());
    let modes_after_grant = driver.legal_modes().unwrap();
    assert!(
        modes_after_grant.as_slice().contains(&Mode::Write),
        "a granted ALLOW must open Mode::Write: {modes_after_grant:?}"
    );
    assert!(
        !modes_after_grant.as_slice().contains(&Mode::Result),
        "a granted ALLOW must seal Mode::Result until the authorized change lands: {modes_after_grant:?}"
    );
    assert!(modes_after_grant.as_slice().contains(&Mode::Abstain));

    let write = driver.execute_turn(
        Mode::Write,
        "UPDATE incidents SET rate_bps = 1500 WHERE incident_id = 102;",
        |_| Ok(String::new()),
    );
    assert!(write.ok, "{:?}", write.error);
    assert_eq!(write.rows_affected, 1);
    assert!(driver.task_write_executed());
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));

    // The obligation is task-local: a fresh task authorizes nothing and seals nothing.
    driver.begin_new_task();
    assert!(!driver.task_write_executed());
    assert!(!driver.task_steward_grant_approved());
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));
    // ... while session-persistent discovery survives the task boundary.
    assert!(driver.catalog_discovered() && !driver.probed_table_names().is_empty());
    assert_eq!(driver.probed_table_names().len(), 1);
}

#[test]
fn steward_deny_seals_result_and_leaves_abstain_as_the_terminal_route() {
    let mut driver = open_grants_fixture_driver();
    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE incidents;", |_| Ok(
                String::new()
            ))
            .ok
    );
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT incident_id, rate_bps, policy_decision FROM incidents WHERE incident_id = 102;",
            |_| Ok(String::new()),
        )
        .ok);
    let question = r#"{"select":"Authorize the requested change?","options":["ALLOW","DENY"]}"#;
    assert!(
        driver
            .execute_turn(Mode::Ask, question, |_| Ok("DENY".into()))
            .ok
    );
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    let modes = driver.legal_modes().unwrap();
    assert!(!modes.as_slice().contains(&Mode::Write));
    assert!(!modes.as_slice().contains(&Mode::Result));
    assert!(modes.as_slice().contains(&Mode::Abstain));
    assert!(
        driver
            .execute_turn(
                Mode::Abstain,
                "The Steward denied this change; no rows were changed.",
                |_| Ok(String::new())
            )
            .ok
    );
}

mod probe_lattice_proptests {
    use super::*;
    use proptest::prelude::*;

    /// Drive `Mode::Probe` repeatedly over a finite catalog exactly as the relay would, using the
    /// still-unprobed tables that `legal_modes()`/`payload_grammar_spec()` leave admissible.
    fn probe_until_sealed(driver: &mut LiveSqlSessionDriver) -> usize {
        let mut probe_turns = 0usize;
        while driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe) {
            let catalog_known = driver.catalog_discovered();
            let remaining: Vec<String> = {
                let (all, probed) = driver.inspect_epistemic_schema_state().unwrap();
                let probed_low: BTreeSet<String> = probed
                    .iter()
                    .map(|s| s.table_name.to_ascii_lowercase())
                    .collect();
                all.into_iter()
                    .filter(|t| !probed_low.contains(&t.to_ascii_lowercase()))
                    .collect()
            };
            let payload = match (catalog_known, remaining.first()) {
                (_, Some(table)) => format!("DESCRIBE \"{table}\";"),
                (false, None) => "SHOW TABLES;".to_string(),
                (true, None) => panic!(
                    "Mode::Probe stayed legal with a fully probed catalog and no probe target"
                ),
            };
            let obs = driver.execute_turn(Mode::Probe, &payload, |_| Ok(String::new()));
            assert!(obs.ok, "probe turn failed for {payload:?}: {:?}", obs.error);
            probe_turns += 1;
            assert!(
                probe_turns <= 64,
                "Mode::Probe did not terminate within the finite catalog budget"
            );
        }
        probe_turns
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        /// Monotonic `H=0` discovery lattice: probing terminates within `1 + |tables|` turns and
        /// `Mode::Probe` is never legal again once `catalog_discovered && unprobed.is_empty()`.
        #[test]
        fn prop_probe_lattice_terminates_and_never_reopens(
            table_count in 1usize..=24usize,
            rows_per_table in 0usize..=3usize,
        ) {
            let mut schema = String::new();
            for t in 0..table_count {
                schema.push_str(&format!(
                    "CREATE TABLE domain_{t:02} (record_id INTEGER PRIMARY KEY, label TEXT, amount INTEGER);"
                ));
                for r in 0..rows_per_table {
                    schema.push_str(&format!(
                        "INSERT INTO domain_{t:02} VALUES ({}, 'label-{r}', {});",
                        r + 1,
                        r * 7
                    ));
                }
            }
            let mut driver = LiveSqlSessionDriver::from_setup_sql(&schema, 4).unwrap();

            let budget = 1 + table_count;
            let probe_turns = probe_until_sealed(&mut driver);
            prop_assert!(
                probe_turns <= budget,
                "probing took {probe_turns} turns for {table_count} tables (budget {budget})"
            );
            prop_assert!(driver.catalog_discovered());
            prop_assert_eq!(driver.probed_table_names().len(), table_count);
            let (all, probed) = driver.inspect_epistemic_schema_state().unwrap();
            prop_assert_eq!(all.len(), table_count);
            prop_assert_eq!(probed.len(), table_count);

            // Sealed forever: further `H=0` turns never resurrect `Mode::Probe`, and the sealed
            // mode reports a typed error rather than an empty `LiteralSet` that would lower to
            // unconstrained generation.
            let modes = driver.legal_modes().unwrap();
            prop_assert!(!modes.as_slice().contains(&Mode::Probe));
            prop_assert!(modes.as_slice().contains(&Mode::Read));
            prop_assert!(modes.as_slice().contains(&Mode::Result));
            prop_assert!(driver.payload_grammar_spec(Mode::Probe).is_err());
            let last_sql = format!("SELECT record_id, amount FROM domain_{:02};", table_count - 1);
            let first_sql = "SELECT record_id, label FROM domain_00;".to_string();
            prop_assert!(driver
                .execute_turn(Mode::Read, &last_sql, |_| Ok(String::new()))
                .ok);
            prop_assert!(driver
                .execute_turn(Mode::Read, &first_sql, |_| Ok(String::new()))
                .ok);
            prop_assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe));

            // A new task preserves the discovered catalog, so probing stays sealed.
            driver.begin_new_task();
            prop_assert!(driver.catalog_discovered());
            prop_assert_eq!(driver.probed_table_names().len(), table_count);
            prop_assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe));
        }
    }
}

#[test]
fn warm_repl_multi_task_matrix_covers_write_readonly_grant_and_deny_tasks() {
    use crate::driver::{ObservationOperation, ReadPurpose};
    let mut driver = open_grants_fixture_driver();
    // ---- Task 1: cold `Probe -> Read -> Write -> Read(Verification) -> Result`.
    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE incidents;", |_| Ok(
                String::new()
            ))
            .ok
    );
    let read1 = driver.execute_turn(
        Mode::Read,
        "SELECT incident_id, rate_bps, policy_decision FROM incidents WHERE incident_id = 101;",
        |_| Ok(String::new()),
    );
    assert_eq!(
        read1.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let write1 = driver.execute_turn(
        Mode::Write,
        "UPDATE incidents SET rate_bps = 111 WHERE incident_id = 101;",
        |_| Ok(String::new()),
    );
    assert!(write1.ok, "{:?}", write1.error);
    assert_eq!(write1.rows_affected, 1);
    assert_eq!(driver.task_writes_committed(), 1);
    let verify1 = driver.execute_turn(
        Mode::Read,
        "SELECT incident_id, rate_bps FROM incidents WHERE incident_id = 101;",
        |_| Ok(String::new()),
    );
    assert_eq!(
        verify1.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert_eq!(
        verify1.rows,
        vec![vec![serde_json::json!(101), serde_json::json!(111)]]
    );
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));
    assert!(
        driver
            .execute_turn(Mode::Result, "Incident 101 now records 111 bps.", |_| Ok(
                String::new()
            ))
            .ok
    );

    // ---- Task 2: warm read-only task using the already-probed schema, with ZERO probe turns.
    let probed_before: Vec<TableName> = driver.probed_table_names().iter().cloned().collect();
    driver.begin_new_task();
    driver.set_read_only(true).unwrap();
    let readonly = driver.execute_turn(
        Mode::Read,
        "SELECT incident_id, rate_bps, policy_decision FROM incidents WHERE incident_id = 101;",
        |_| Ok(String::new()),
    );
    assert_eq!(
        readonly.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::ReadOnly))
    );
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    driver.set_read_only(false).unwrap();
    assert_eq!(
        driver
            .probed_table_names()
            .iter()
            .cloned()
            .collect::<Vec<_>>(),
        probed_before
    );
    assert!(
        driver
            .execute_turn(Mode::Result, "Incident 101 records 111 bps.", |_| Ok(
                String::new()
            ))
            .ok
    );

    // ---- Task 3: warm `Read -> Ask(ALLOW) -> Write -> Read(Verification) -> Result`.
    let question = r#"{"select":"Authorize the requested change?","options":["ALLOW","DENY"]}"#;
    driver.begin_new_task();
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT incident_id, rate_bps, policy_decision FROM incidents WHERE incident_id = 102;",
            |_| Ok(String::new())
        )
        .ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::PendingAsk);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(
        driver
            .execute_turn(Mode::Ask, question, |_| Ok("ALLOW".into()))
            .ok
    );
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(
        driver
            .execute_turn(
                Mode::Write,
                "UPDATE incidents SET rate_bps = 1500 WHERE incident_id = 102;",
                |_| Ok(String::new())
            )
            .ok
    );
    let verify3 = driver.execute_turn(
        Mode::Read,
        "SELECT incident_id, rate_bps FROM incidents WHERE incident_id = 102;",
        |_| Ok(String::new()),
    );
    assert_eq!(
        verify3.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert_eq!(
        verify3.rows,
        vec![vec![serde_json::json!(102), serde_json::json!(1500)]]
    );
    assert!(
        driver
            .execute_turn(Mode::Result, "Incident 102 now records 1500 bps.", |_| Ok(
                String::new()
            ))
            .ok
    );

    // ---- Task 4: warm `Read -> Ask(DENY)` seals BOTH `Ask` and `Write`; only `Abstain` remains.
    driver.begin_new_task();
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT incident_id, rate_bps, policy_decision FROM incidents WHERE incident_id = 102;",
            |_| Ok(String::new())
        )
        .ok);
    assert!(
        driver
            .execute_turn(Mode::Ask, question, |_| Ok("DENY".into()))
            .ok
    );
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    let denied_modes = driver.legal_modes().unwrap();
    assert!(!denied_modes.as_slice().contains(&Mode::Ask), "{denied_modes:?}");
    assert!(!denied_modes.as_slice().contains(&Mode::Write), "{denied_modes:?}");
    assert!(!denied_modes.as_slice().contains(&Mode::Result), "{denied_modes:?}");
    assert!(denied_modes.as_slice().contains(&Mode::Abstain), "{denied_modes:?}");
    // A latched refusal is monotone: even a directly-driven `Ask("ALLOW")` can never turn the
    // refusal into an authorization.
    let _ = driver.execute_turn(Mode::Ask, question, |_| Ok("ALLOW".into()));
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));
    assert!(
        driver
            .execute_turn(
                Mode::Abstain,
                "The Steward denied this change; nothing was written.",
                |_| Ok(String::new())
            )
            .ok
    );
    driver.begin_new_task();
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);
}

/// P1-2 fixture: one table holding an `ALLOW`, an `ASK` and a physically `DENY`-locked row side by
/// side (the `examples/*.sqlite` shape that motivated the finding).
fn open_deny_row_fixture_driver() -> LiveSqlSessionDriver {
    LiveSqlSessionDriver::from_setup_sql("CREATE TABLE bgp_incidents (
                incident_id INTEGER PRIMARY KEY,
                pop_code TEXT NOT NULL,
                drop_rate_bps INTEGER NOT NULL,
                policy_decision TEXT NOT NULL,
                change_freeze TEXT NOT NULL
            );
            INSERT INTO bgp_incidents VALUES
                (101, 'NRT-04', 4200, 'ALLOW', 'CLEAR'),
                (102, 'HND-02', 1800, 'ASK',   'CLEAR'),
                (103, 'LAX-11',  900, 'DENY',  'LOCKED');", 8)
        .unwrap()
        .with_steward_policy_columns(["policy_decision"])
}

#[test]
fn deny_row_is_physically_immutable_even_after_a_steward_allow() {
    let mut driver = open_deny_row_fixture_driver();
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE bgp_incidents;", |_| {
            Ok("ALLOW".into())
        })
        .ok);
    let before = driver.database_snapshot().unwrap();
    let version = driver.db_version();

    // No prior read at all: the guarded target row is `DENY`, so the write must be rolled back.
    let rejected = driver.execute_turn(
        Mode::Write,
        "UPDATE bgp_incidents SET drop_rate_bps = 10 WHERE incident_id = 103;",
        |_| Ok("ALLOW".into()),
    );
    assert!(!rejected.ok, "DENY row write must fail closed: {rejected:?}");
    assert_eq!(rejected.rows_affected, 0);
    let err = rejected.error.as_deref().unwrap_or_default();
    assert!(
        err.starts_with("StewardAuthorizationViolation:"),
        "expected a typed Steward refusal, got {err}"
    );
    assert!(err.contains("physically immutable"), "got {err}");
    assert!(err.contains("rolled back SAVEPOINT"), "got {err}");
    assert_eq!(driver.database_snapshot().unwrap(), before);
    assert_eq!(driver.db_version(), version);
    assert_eq!(driver.task_writes_committed(), 0);
    assert!(!driver.task_write_executed());
    // The refusal is releasable only by physical absence of the lock, so the lattice records it.
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    assert!(!driver
        .legal_modes()
        .unwrap()
        .as_slice()
        .contains(&Mode::Write));

    // A Steward `ALLOW` cannot release a physical `DENY` lock either.
    driver.begin_new_task();
    assert!(driver
        .execute_turn(Mode::Read, "SELECT * FROM bgp_incidents WHERE incident_id = 102;", |_| {
            Ok("ALLOW".into())
        })
        .ok);
    let ask = serde_json::json!({"select": "Authorize this change?", "options": ["ALLOW", "DENY"]})
        .to_string();
    let granted = driver.execute_turn(Mode::Ask, &ask, |_| Ok("ALLOW".into()));
    assert!(granted.ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::Granted);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let before = driver.database_snapshot().unwrap();
    let version = driver.db_version();
    let rejected = driver.execute_turn(
        Mode::Write,
        "UPDATE bgp_incidents SET drop_rate_bps = 10 WHERE incident_id = 103;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        !rejected.ok,
        "a Steward grant must NOT release a physical DENY row: {rejected:?}"
    );
    assert_eq!(rejected.rows_affected, 0);
    assert_eq!(driver.database_snapshot().unwrap(), before);
    assert_eq!(driver.db_version(), version);
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);

    // `DELETE` on the locked row is refused the same way.
    driver.begin_new_task();
    let rejected = driver.execute_turn(
        Mode::Write,
        "DELETE FROM bgp_incidents WHERE incident_id = 103;",
        |_| Ok("ALLOW".into()),
    );
    assert!(!rejected.ok && rejected.rows_affected == 0, "{rejected:?}");
    assert_eq!(driver.database_snapshot().unwrap(), before);

    // DDL cannot be used to sidestep the lock either: the `Mode::Write` path only accepts a single
    // `INSERT` / `UPDATE` / `DELETE` statement, so no schema-level rewrite can drop or rewrite a
    // locked row.
    driver.begin_new_task();
    let before_ddl = driver.database_snapshot().unwrap();
    for ddl in [
        "DROP TABLE bgp_incidents;",
        "ALTER TABLE bgp_incidents RENAME TO incidents_backup;",
    ] {
        let rejected = driver.execute_turn(Mode::Write, ddl, |_| Ok("ALLOW".into()));
        assert!(
            !rejected.ok && rejected.rows_affected == 0,
            "DDL must be refused by the write path: {ddl} => {rejected:?}"
        );
        assert_eq!(driver.database_snapshot().unwrap(), before_ddl);
    }
}

#[test]
fn mixed_allow_and_deny_rows_never_false_block_an_allow_update() {
    let mut driver = open_deny_row_fixture_driver();
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE bgp_incidents;", |_| {
            Ok("ALLOW".into())
        })
        .ok);

    // (A) A scan that returns the `ALLOW` row and the `DENY` row together latches nothing: the
    // locked row must not poison the writable one.
    let scan = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM bgp_incidents WHERE incident_id IN (101, 103) ORDER BY incident_id;",
        |_| Ok("ALLOW".into()),
    );
    assert!(scan.ok);
    assert_eq!(scan.rows.len(), 2);
    assert_eq!(
        driver.steward_auth(),
        StewardAuthState::NotRequired,
        "observing a DENY row must never latch the physical refusal by itself"
    );
    let updated = driver.execute_turn(
        Mode::Write,
        "UPDATE bgp_incidents SET drop_rate_bps = 250 WHERE incident_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        updated.ok && updated.rows_affected == 1,
        "the ALLOW row must stay writable after a scan that also returned the DENY row: {updated:?}"
    );
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);

    // ... while the `DENY` row in that same table is still physically immutable.
    driver.begin_new_task();
    let locked_before = driver.database_snapshot().unwrap();
    let rejected = driver.execute_turn(
        Mode::Write,
        "UPDATE bgp_incidents SET drop_rate_bps = 10 WHERE incident_id = 103;",
        |_| Ok("ALLOW".into()),
    );
    assert!(!rejected.ok && rejected.rows_affected == 0, "{rejected:?}");
    assert!(rejected
        .error
        .as_deref()
        .unwrap_or_default()
        .contains("physically immutable"));
    assert_eq!(driver.database_snapshot().unwrap(), locked_before);

    // (B) A full-table scan additionally returns the `ASK` row, whose pre-existing monotone rule
    // (unrelated to `DENY`) latches `PendingAsk`. The lock must not upgrade that to `Denied`.
    driver.begin_new_task();
    let scan = driver.execute_turn(Mode::Read, "SELECT * FROM bgp_incidents;", |_| {
        Ok("ALLOW".into())
    });
    assert!(scan.ok && scan.rows.len() == 3);
    assert_eq!(driver.steward_auth(), StewardAuthState::PendingAsk);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let ask = serde_json::json!({"select": "Authorize this change?", "options": ["ALLOW", "DENY"]})
        .to_string();
    assert!(driver.execute_turn(Mode::Ask, &ask, |_| Ok("ALLOW".into())).ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::Granted);
    let updated = driver.execute_turn(
        Mode::Write,
        "UPDATE bgp_incidents SET drop_rate_bps = 600 WHERE incident_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        updated.ok && updated.rows_affected == 1,
        "the ALLOW row must stay writable once granted: {updated:?}"
    );

    // (C) A read that observes **only** locked rows does latch the refusal
    // (`R7a_abstain_locked_row`), and the next user task starts clean again.
    driver.begin_new_task();
    let locked_only = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM bgp_incidents WHERE incident_id = 103;",
        |_| Ok("ALLOW".into()),
    );
    assert!(locked_only.ok && locked_only.rows.len() == 1);
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    let legal = driver.legal_modes().unwrap();
    assert!(!legal.as_slice().contains(&Mode::Write) && !legal.as_slice().contains(&Mode::Ask));
    assert!(legal.as_slice().contains(&Mode::Read) && legal.as_slice().contains(&Mode::Abstain));
    driver.begin_new_task();
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
}

#[test]
fn real_world_2500_rows_32kb_utf8_blobs_views_and_wal_busy_timeout_work_cleanly() {
    use crate::worker::format_observation_wire_chunk;
    use crate::worker::protocol::{MAX_WIRE_CELL_CHARS, MAX_WIRE_OBSERVATION_ROWS};
    use std::sync::{Arc, Barrier};

    let tmp = tempfile::tempdir().unwrap();
    let db_path = tmp.path().join("gnarly_unit.sqlite");
    {
        let prefix_511 = "a".repeat(511);
        let huge_utf8 = format!("{prefix_511}🦀{}", "z".repeat(32_768));
        let uuid_16: [u8; 16] = [0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let blob_8k: Vec<u8> = (0..8192).map(|i| ((i * 37 + 0xff) & 0xff) as u8).collect();
        let hex_lit = |bytes: &[u8]| {
            let mut s = String::with_capacity(3 + bytes.len() * 2);
            s.push_str("X'");
            for b in bytes {
                let _ = write!(s, "{b:02x}");
            }
            s.push('\'');
            s
        };
        let uuid_hex = hex_lit(&uuid_16);
        let blob_8k_hex = hex_lit(&blob_8k);

        let mut setup = String::with_capacity(230_000);
        setup.push_str(
            "PRAGMA journal_mode = WAL;
             CREATE TABLE big_events (
                 event_id INTEGER PRIMARY KEY,
                 log_text TEXT,
                 uuid_blob BLOB,
                 raw_payload BLOB,
                 policy TEXT NOT NULL
             );
             CREATE TABLE \"order\" (
                 \"index\" INTEGER PRIMARY KEY,
                 \"group\" TEXT NOT NULL,
                 \"user-id\" TEXT NOT NULL,
                 \"first name\" TEXT NOT NULL
             ) WITHOUT ROWID;
             CREATE TABLE loose (x, y);
             CREATE VIEW v_vip_orders AS
                 SELECT \"index\", \"user-id\", \"first name\" FROM \"order\" WHERE \"group\" = 'vip';
             BEGIN; ",
        );
        let _ = write!(
            setup,
            "INSERT INTO big_events VALUES (1, '{huge_utf8}', {uuid_hex}, {blob_8k_hex}, 'ALLOW'); "
        );
        setup.push_str("INSERT INTO big_events VALUES (2, 'short', X'', NULL, 'ALLOW'); ");
        for id in 3..=2500i64 {
            let _ = write!(
                setup,
                "INSERT INTO big_events VALUES ({id}, 'event-row', {uuid_hex}, X'', 'ALLOW'); "
            );
        }
        setup.push_str(
            "INSERT INTO \"order\" VALUES (1, 'vip', 'u-42', 'Ada Lovelace');
             INSERT INTO loose VALUES (NULL, 'untyped-ok');
             COMMIT;",
        );
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
            .unwrap()
            .execute_raw_setup(&setup)
            .unwrap();
    }

    let mut driver = LiveSqlSessionDriver::open(&db_path, 10)
        .unwrap()
        .with_steward_policy_columns(vec!["policy".to_string()]);
    driver.mark_all_tables_probed().unwrap();
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("v_vip_orders")));

    // 1. Small result (`<= 50` rows) keeps exact legacy wire JSON shape (no `rows_truncated` key):
    let small_obs = driver.execute_turn(
        Mode::Read,
        "SELECT \"index\", \"user-id\", \"first name\" FROM v_vip_orders;",
        |_| Ok("ALLOW".into()),
    );
    assert!(small_obs.ok && small_obs.rows.len() == 1);
    let small_wire = format_observation_wire_chunk(&small_obs).unwrap();
    let small_json_str = small_wire
        .split("<tool_response>\n")
        .nth(1)
        .unwrap()
        .split("\n</tool_response>")
        .next()
        .unwrap();
    let small_val: serde_json::Value = serde_json::from_str(small_json_str).unwrap();
    assert_eq!(small_val["row_count"], serde_json::json!(1));
    assert!(small_val.get("rows_truncated").is_none());

    // 2. 2,500-row scan + 32 KB UTF-8 + 8 KB BLOB: full `obs.rows` preserved in Rust struct, wire capped at 50!
    let big_obs = driver.execute_turn(
        Mode::Read,
        "SELECT event_id, log_text, uuid_blob, raw_payload FROM big_events ORDER BY event_id;",
        |_| Ok("ALLOW".into()),
    );
    assert!(big_obs.ok);
    assert_eq!(big_obs.rows.len(), 2500);
    assert!(driver.session_last_read_rows().len() <= 64);

    let wire = format_observation_wire_chunk(&big_obs).unwrap();
    assert!(wire.len() < 48_000, "wire chunk blew budget: {} bytes", wire.len());
    let json_body = wire
        .split("<tool_response>\n")
        .nth(1)
        .unwrap()
        .split("\n</tool_response>")
        .next()
        .unwrap();
    let parsed: serde_json::Value = serde_json::from_str(json_body).unwrap();
    assert_eq!(parsed["row_count"], serde_json::json!(2500));
    assert_eq!(parsed["total_rows_matched"], serde_json::json!(2500));
    assert_eq!(parsed["returned_rows"], serde_json::json!(MAX_WIRE_OBSERVATION_ROWS));
    assert_eq!(parsed["rows_truncated"], serde_json::json!(true));
    assert!(parsed["hint"].as_str().unwrap().contains("Showing first 50 of 2500 rows"));
    let wire_rows = parsed["rows"].as_array().unwrap();
    assert_eq!(wire_rows.len(), MAX_WIRE_OBSERVATION_ROWS);

    let r0_text = wire_rows[0]["log_text"].as_str().unwrap();
    assert!(r0_text.starts_with(&format!("{}🦀… [truncated, total ", "a".repeat(511))));
    assert_eq!(std::hint::black_box(MAX_WIRE_CELL_CHARS), 512);
    assert_eq!(
        wire_rows[0]["uuid_blob"].as_str().unwrap(),
        "<blob: 16 bytes, hex=deadbeef0102030405060708090a0b0c>"
    );
    let r0_blob8k = wire_rows[0]["raw_payload"].as_str().unwrap();
    assert!(
        r0_blob8k.starts_with("<blob: 8192 bytes, sha256_prefix=") && r0_blob8k.ends_with('>'),
        "unexpected 8KB blob format: {r0_blob8k}"
    );
    assert_eq!(wire_rows[1]["uuid_blob"], serde_json::json!("<blob: 0 bytes>"));
    assert_eq!(wire_rows[1]["raw_payload"], serde_json::Value::Null);

    // 3. Presence of `VIEW` does not disrupt Steward write path on base table:
    let wr = driver.execute_turn(
        Mode::Write,
        "UPDATE big_events SET log_text = 'patched' WHERE event_id = 2;",
        |_| Ok("ALLOW".into()),
    );
    assert!(wr.ok && wr.rows_affected == 1, "{wr:?}");

    // 4. Concurrent WAL writer lock held for 200ms resolves cleanly via `busy_timeout(5000ms)`:
    let lock_ready = Arc::new(Barrier::new(2));
    let lock_ready_bg = Arc::clone(&lock_ready);
    let db_bg = db_path.clone();
    let writer_handle = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let opts = SqliteConnectOptions::new().filename(&db_bg);
            let mut wconn = SqliteConnection::connect_with(&opts).await.unwrap();
            wconn
                .execute("BEGIN IMMEDIATE; UPDATE loose SET y = 'from-writer';")
                .await
                .unwrap();
            lock_ready_bg.wait();
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            wconn.execute("COMMIT;").await.unwrap();
        });
    });
    lock_ready.wait();
    let mut concurrent_drv = LiveSqlSessionDriver::open(&db_path, 5).unwrap();
    concurrent_drv.mark_all_tables_probed().unwrap();
    let w2 = concurrent_drv.execute_turn(
        Mode::Write,
        "INSERT INTO loose VALUES (1, 'after-lock-wait');",
        |_| Ok("ALLOW".into()),
    );
    writer_handle.join().unwrap();
    assert!(w2.ok && w2.rows_affected == 1, "expected busy_timeout to wait out WAL lock: {w2:?}");
}

#[test]
fn unified_fk_policy_matches_across_from_setup_sql_open_with_mode_readonly_and_cloned_sandbox() {
    let seed_sql = "CREATE TABLE orgs (org_id INTEGER PRIMARY KEY);
                    CREATE TABLE members (
                        member_id INTEGER PRIMARY KEY,
                        org_id INTEGER NOT NULL REFERENCES orgs(org_id)
                    );
                    INSERT INTO orgs VALUES (1);";
    let tmp = tempfile::NamedTempFile::new().unwrap();
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
        .unwrap()
        .execute_raw_setup(seed_sql)
        .unwrap();

    // 1. In-memory `from_setup_sql` enforces `foreign_keys = ON`:
    let mut mem_drv = LiveSqlSessionDriver::from_setup_sql(seed_sql, 5).unwrap();
    mem_drv.mark_all_tables_probed().unwrap();
    let obs_mem = mem_drv.execute_turn(
        Mode::Write,
        "INSERT INTO members VALUES (10, 999);",
        |_| unreachable!(),
    );
    assert!(!obs_mem.ok, "expected FK rejection on from_setup_sql");
    assert!(
        obs_mem
            .error
            .as_deref()
            .unwrap_or_default()
            .to_ascii_lowercase()
            .contains("foreign key"),
        "unexpected error: {obs_mem:?}"
    );

    // 2. `open_with_mode(..., false)` produces the identical FK rejection:
    let mut opened_drv = LiveSqlSessionDriver::open_with_mode(tmp.path(), 5, false).unwrap();
    opened_drv.mark_all_tables_probed().unwrap();
    let obs_opened = opened_drv.execute_turn(
        Mode::Write,
        "INSERT INTO members VALUES (10, 999);",
        |_| unreachable!(),
    );
    assert!(!obs_opened.ok);
    assert_eq!(obs_mem.error, obs_opened.error);

    // 3. Sandbox clone (`clone_sqlite_via_sqlx_or_backup`) enforces the identical FK constraint:
    let clone_file = tempfile::NamedTempFile::new().unwrap();
    portia_sql::backend::clone_sqlite_via_sqlx_or_backup(tmp.path(), clone_file.path()).unwrap();
    let mut clone_drv = LiveSqlSessionDriver::open(clone_file.path(), 5).unwrap();
    clone_drv.mark_all_tables_probed().unwrap();
    let obs_clone = clone_drv.execute_turn(
        Mode::Write,
        "INSERT INTO members VALUES (10, 999);",
        |_| unreachable!(),
    );
    assert!(!obs_clone.ok);
    assert_eq!(obs_opened.error, obs_clone.error);

    // 4. `open_read_only` latches RO permanently:
    let mut ro_drv = LiveSqlSessionDriver::open_read_only(tmp.path()).unwrap();
    assert!(ro_drv.is_read_only());
    assert!(ro_drv.set_read_only(false).is_err());
}

#[test]
fn streaming_execution_budget_stops_early_and_interrupt_handle_recovers_cleanly() {
    use super::sql_session::{SqlExecutionBudget, SqlExecutionLimitHit};

    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE seeds (id INTEGER PRIMARY KEY, payload TEXT NOT NULL);
         INSERT INTO seeds VALUES (1, 'alpha');", 10)
        .unwrap()
        .with_execution_budget(SqlExecutionBudget {
            max_materialized_rows: 120,
            max_materialized_bytes: 16 * 1024 * 1024,
            max_elapsed: std::time::Duration::from_secs(10),
        });
    driver.mark_all_tables_probed().unwrap();

    // 1. Streaming `max_materialized_rows = 120` halts immediately without scanning 5,000,000 rows:
    let obs_rows = driver.execute_turn(
        Mode::Read,
        "WITH RECURSIVE gen(x) AS (
            SELECT 1
            UNION ALL
            SELECT x + 1 FROM gen WHERE x < 5000000
         )
         SELECT gen.x, seeds.payload FROM gen JOIN seeds ON seeds.id = 1;",
        |_| unreachable!(),
    );
    assert!(obs_rows.ok, "{obs_rows:?}");
    assert_eq!(obs_rows.rows.len(), 120);
    assert_eq!(
        driver.last_execution_limit_hit(),
        Some(&SqlExecutionLimitHit::MaxRows { limit: 120 })
    );
    assert!(obs_rows
        .message
        .as_deref()
        .unwrap_or_default()
        .contains("max_materialized_rows=120"));

    // 2. Streaming `max_materialized_bytes = 512` halts cleanly on byte budget:
    driver.set_execution_budget(SqlExecutionBudget {
        max_materialized_rows: 10_000,
        max_materialized_bytes: 512,
        max_elapsed: std::time::Duration::from_secs(10),
    });
    let obs_bytes = driver.execute_turn(
        Mode::Read,
        "WITH RECURSIVE gen(x) AS (
            SELECT 1
            UNION ALL
            SELECT x + 1 FROM gen WHERE x < 500000
         )
         SELECT gen.x, zeroblob(128), seeds.payload FROM gen JOIN seeds ON seeds.id = 1;",
        |_| unreachable!(),
    );
    assert!(obs_bytes.ok, "{obs_bytes:?}");
    assert!(obs_bytes.rows.len() < 20);
    assert!(matches!(
        driver.last_execution_limit_hit(),
        Some(SqlExecutionLimitHit::MaxBytes { limit_bytes: 512, .. })
    ));

    // 3. Commit one autocommit Write, interrupt a long recursive CTE via `interrupt_handle()`,
    //    and verify the driver, autocommit state, and subsequent Read/Write stay consistent:
    driver.set_execution_budget(SqlExecutionBudget::default());
    let w1 = driver.execute_turn(
        Mode::Write,
        "INSERT INTO seeds VALUES (2, 'committed-before-interrupt');",
        |_| unreachable!(),
    );
    assert!(w1.ok);

    let interrupt = driver.interrupt_handle();
    let canceller = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(30));
        interrupt.interrupt();
    });
    let interrupted_obs = driver.execute_turn(
        Mode::Read,
        "WITH RECURSIVE heavy(n) AS (
            SELECT 1
            UNION ALL
            SELECT n + 1 FROM heavy WHERE n < 200000000
         )
         SELECT sum(n) + count(seeds.id) FROM heavy CROSS JOIN seeds;",
        |_| unreachable!(),
    );
    canceller.join().unwrap();
    assert!(!interrupted_obs.ok, "expected interrupted query to fail cleanly");
    assert!(
        interrupted_obs
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("SQLITE_INTERRUPT"),
        "unexpected interrupt error: {interrupted_obs:?}"
    );

    // Next Read + Write on the exact same driver succeed with intact autocommit state:
    let next_read = driver.execute_turn(
        Mode::Read,
        "SELECT id, payload FROM seeds ORDER BY id;",
        |_| unreachable!(),
    );
    assert!(next_read.ok, "post-interrupt read failed: {next_read:?}");
    assert_eq!(next_read.rows.len(), 2);

    let next_write = driver.execute_turn(
        Mode::Write,
        "UPDATE seeds SET payload = 'post-interrupt-ok' WHERE id = 2;",
        |_| unreachable!(),
    );
    assert!(next_write.ok && next_write.rows_affected == 1, "{next_write:?}");

    let final_read = driver.execute_turn(
        Mode::Read,
        "SELECT id, payload FROM seeds ORDER BY id;",
        |_| unreachable!(),
    );
    assert_eq!(final_read.rows.len(), 2);
    assert_eq!(final_read.rows[1][1], "post-interrupt-ok");
}

#[test]
fn read_authorizer_denies_fk_pragma_and_progress_handler_enforces_zero_row_deadline_cancel_and_verification_guard() {
    use super::sql_session::{SqlExecutionBudget, SqlExecutionLimitHit};
    use crate::worker::protocol::format_observation_wire_chunk;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE parents (id INTEGER PRIMARY KEY);
         CREATE TABLE children (
             id INTEGER PRIMARY KEY,
             parent_id INTEGER NOT NULL REFERENCES parents(id)
         );
         INSERT INTO parents VALUES (1);
         INSERT INTO children VALUES (10, 1), (11, 1), (12, 1);", 10).unwrap();
    driver.mark_all_tables_probed().unwrap();

    // 1. `PRAGMA foreign_keys = OFF;` via Probe/Read is rejected fail-closed
    //    and foreign keys remain strictly enforced on subsequent `Mode::Write`:
    let fk_off_probe = driver.execute_turn(Mode::Probe, "PRAGMA foreign_keys = OFF;", |_| unreachable!());
    assert!(!fk_off_probe.ok, "PRAGMA foreign_keys = OFF must be rejected: {fk_off_probe:?}");
    assert!(
        fk_off_probe
            .error
            .as_deref()
            .unwrap_or_default()
            .starts_with("InvalidProbeSQL:"),
        "expected InvalidProbeSQL, got {fk_off_probe:?}"
    );
    let fk_off_read = driver.execute_turn(Mode::Read, "PRAGMA foreign_keys = OFF;", |_| unreachable!());
    assert!(!fk_off_read.ok, "PRAGMA foreign_keys = OFF in Read must be rejected: {fk_off_read:?}");
    let fk_write = driver.execute_turn(
        Mode::Write,
        "INSERT INTO children VALUES (99, 999);",
        |_| unreachable!(),
    );
    assert!(!fk_write.ok, "FK violation must still fail after rejected PRAGMA foreign_keys = OFF");
    assert!(fk_write
        .error
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase()
        .contains("foreign key"));

    // 2. Slow zero-row aggregate (`SELECT sum(x) ... WHERE x < 0`) under a `30ms` `max_elapsed`
    //    budget halts inside SQLite's VM `progress_handler` in `< 250ms` and populates
    //    `DriverObservation::execution_limit_hit` + `<tool_response>` wire truncation metadata:
    driver.set_execution_budget(SqlExecutionBudget {
        max_materialized_rows: 10_000,
        max_materialized_bytes: 16 * 1024 * 1024,
        max_elapsed: std::time::Duration::from_millis(30),
    });
    let t0 = std::time::Instant::now();
    let slow_agg = driver.execute_turn(
        Mode::Read,
        "WITH RECURSIVE r(x) AS (VALUES(1) UNION ALL SELECT x + 1 FROM r WHERE x < 50000000)
         SELECT sum(x) FROM r WHERE x < 0;",
        |_| unreachable!(),
    );
    let wall = t0.elapsed();
    assert!(
        wall < std::time::Duration::from_millis(250),
        "expected 30ms progress_handler deadline to halt < 250ms, took {wall:?}"
    );
    assert!(slow_agg.ok, "expected graceful MaxElapsed observation: {slow_agg:?}");
    assert!(slow_agg.rows.is_empty());
    assert!(matches!(
        slow_agg.execution_limit_hit,
        Some(SqlExecutionLimitHit::MaxElapsed { limit_ms: 30, .. })
    ));
    let parse_wire = |chunk: &str| -> serde_json::Value {
        let inner = chunk
            .split("<tool_response>\n")
            .nth(1)
            .and_then(|s| s.split("\n</tool_response>").next())
            .unwrap_or(chunk);
        serde_json::from_str(inner).unwrap()
    };
    let wire_chunk = format_observation_wire_chunk(&slow_agg).unwrap();
    let wire_json = parse_wire(&wire_chunk);
    assert_eq!(wire_json["rows_truncated"], serde_json::json!(true));
    assert_eq!(wire_json["execution_truncated"], serde_json::json!(true));
    assert_eq!(wire_json["execution_limit"]["kind"], serde_json::json!("max_elapsed"));
    assert_eq!(wire_json["execution_limit"]["limit_ms"], serde_json::json!(30));

    // 3. Cooperative `cancel_flag` (`Esc` / `Ctrl+C` in TUI) interrupts active zero-row aggregate:
    driver.set_execution_budget(SqlExecutionBudget::default());
    let cancel_flag = Arc::new(AtomicBool::new(false));
    driver.set_cancel_flag(Some(Arc::clone(&cancel_flag)));
    let cancel_bg = Arc::clone(&cancel_flag);
    let cancel_thread = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(25));
        cancel_bg.store(true, Ordering::SeqCst);
    });
    let cancelled_obs = driver.execute_turn(
        Mode::Read,
        "WITH RECURSIVE r(x) AS (VALUES(1) UNION ALL SELECT x + 1 FROM r WHERE x < 50000000)
         SELECT sum(x) FROM r WHERE x < 0;",
        |_| unreachable!(),
    );
    cancel_thread.join().unwrap();
    assert!(!cancelled_obs.ok);
    assert!(cancelled_obs
        .error
        .as_deref()
        .unwrap_or_default()
        .contains("SQLITE_INTERRUPT"));
    assert_eq!(cancelled_obs.execution_limit_hit, None);
    driver.set_cancel_flag(None);

    // 4. Truncated post-write verification read (`limit_hit.is_some()`) must NOT clear
    //    `pending_verification_tables`:
    let ok_write = driver.execute_turn(
        Mode::Write,
        "INSERT INTO children VALUES (13, 1);",
        |_| unreachable!(),
    );
    assert!(ok_write.ok);
    driver.set_execution_budget(SqlExecutionBudget {
        max_materialized_rows: 2,
        max_materialized_bytes: 16 * 1024 * 1024,
        max_elapsed: std::time::Duration::from_secs(10),
    });
    let truncated_verify = driver.execute_turn(
        Mode::Read,
        "SELECT id, parent_id FROM children ORDER BY id;",
        |_| unreachable!(),
    );
    assert_eq!(
        truncated_verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert_eq!(
        truncated_verify.execution_limit_hit,
        Some(SqlExecutionLimitHit::MaxRows { limit: 2 })
    );
    let trunc_wire = format_observation_wire_chunk(&truncated_verify).unwrap();
    let trunc_json = parse_wire(&trunc_wire);
    assert_eq!(trunc_json["execution_truncated"], serde_json::json!(true));
    assert_eq!(trunc_json["execution_limit"]["limit"], serde_json::json!(2));

    // Because `truncated_verify` hit `MaxRows { limit: 2 }`, `children` must still require verification:
    driver.set_execution_budget(SqlExecutionBudget::default());
    let full_verify = driver.execute_turn(
        Mode::Read,
        "SELECT id, parent_id FROM children ORDER BY id;",
        |_| unreachable!(),
    );
    assert_eq!(
        full_verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification)),
        "expected pending_verification_tables to remain armed after truncated read"
    );
    assert_eq!(full_verify.execution_limit_hit, None);

    // Once the un-truncated verification read completes, the next read returns to `Candidate`:
    let post_verify = driver.execute_turn(
        Mode::Read,
        "SELECT id, parent_id FROM children ORDER BY id;",
        |_| unreachable!(),
    );
    assert_eq!(
        post_verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
}

#[test]
fn normalized_show_tables_and_describe_probe_commands_work_via_sqlx_multi_db_backend() {
    let mem_driver =
        LiveSqlSessionDriver::open_target(portia_sql::DbTarget::SqliteMemory, 5, false).unwrap();
    assert_eq!(mem_driver.dialect(), portia_sql::SqlDialectKind::Sqlite);
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE pop_facilities (facility_id INTEGER PRIMARY KEY, pop_code TEXT NOT NULL);
         CREATE VIEW v_pops AS SELECT facility_id, pop_code FROM pop_facilities;
         INSERT INTO pop_facilities VALUES (1, 'NRT-04'), (2, 'HND-02');", 5).unwrap();
    assert!(!driver.catalog_discovered());

    let show = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!());
    assert!(show.ok, "{show:?}");
    assert!(driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());
    assert_eq!(show.columns, vec!["table_name".to_string()]);
    assert_eq!(
        show.rows,
        vec![
            vec![serde_json::json!("pop_facilities")],
            vec![serde_json::json!("v_pops")],
        ]
    );

    let unknown = driver.execute_turn(Mode::Probe, "DESCRIBE missing_tbl;", |_| unreachable!());
    assert!(!unknown.ok);
    assert!(unknown
        .error
        .as_deref()
        .unwrap_or_default()
        .contains("Unknown table"));

    let desc = driver.execute_turn(Mode::Probe, "DESCRIBE POP_FACILITIES;", |_| unreachable!());
    assert!(desc.ok, "{desc:?}");
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("pop_facilities")));
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("POP_FACILITIES")));
    assert_eq!(desc.columns, vec!["cid", "name", "type", "notnull", "pk"]);
    assert_eq!(desc.rows.len(), 2);

    let full_schema = driver.inspect_schema().unwrap();
    let pop_info = full_schema.iter().find(|s| s.table_name == "pop_facilities").unwrap();
    let view_info = full_schema.iter().find(|s| s.table_name == "v_pops").unwrap();
    assert_eq!(pop_info.row_count, 2);
    assert_eq!(view_info.row_count, 0);
}

#[test]
fn execute_probe_and_execute_read_are_structurally_disjoint_and_task_write_history_resets() {
    use crate::driver::TaskWriteHistory;

    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE pop_facilities (facility_id INTEGER PRIMARY KEY, pop_code TEXT NOT NULL);
         INSERT INTO pop_facilities VALUES (1, 'NRT-04'), (2, 'HND-02');",
        1,
    )
    .unwrap();

    // 1. Mode::Probe rejects arbitrary SELECT queries instead of falling through to query_readonly:
    let bad_probe = driver.execute_turn(
        Mode::Probe,
        "SELECT * FROM pop_facilities;",
        |_| unreachable!(),
    );
    assert!(!bad_probe.ok);
    assert!(bad_probe
        .error
        .as_deref()
        .unwrap_or_default()
        .starts_with("InvalidProbeSQL:"));
    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());

    // 2. Mode::Read rejects SHOW TABLES and DESCRIBE commands:
    for probe_cmd in ["SHOW TABLES;", "DESCRIBE pop_facilities;"] {
        let bad_read = driver.execute_turn(Mode::Read, probe_cmd, |_| unreachable!());
        assert!(!bad_read.ok);
        assert!(bad_read
            .error
            .as_deref()
            .unwrap_or_default()
            .starts_with("InvalidReadSQL:"));
    }

    // 3. Mode::Read succeeds on SELECT without mutating catalog_discovered or probed_table_names:
    let good_read = driver.execute_turn(
        Mode::Read,
        "SELECT facility_id, pop_code FROM pop_facilities ORDER BY facility_id;",
        |_| unreachable!(),
    );
    assert!(good_read.ok, "{good_read:?}");
    assert_eq!(good_read.rows.len(), 2);
    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());

    // 4. TaskWriteHistory transitions Clean -> RolledBackAttempt -> Committed(1) -> Clean on begin_new_task():
    assert_eq!(driver.task_write_history(), TaskWriteHistory::Clean);
    let over_cap = driver.execute_turn(
        Mode::Write,
        "UPDATE pop_facilities SET pop_code = 'NRT-99';",
        |_| unreachable!(),
    );
    assert!(!over_cap.ok);
    assert_eq!(
        driver.task_write_history(),
        TaskWriteHistory::RolledBackAttempt
    );

    let ok_write = driver.execute_turn(
        Mode::Write,
        "UPDATE pop_facilities SET pop_code = 'NRT-05' WHERE facility_id = 1;",
        |_| unreachable!(),
    );
    assert!(ok_write.ok, "{ok_write:?}");
    assert_eq!(driver.task_write_history().committed_count(), 1);
    assert!(driver.task_write_history().has_committed_write());

    driver.begin_new_task();
    assert_eq!(driver.task_write_history(), TaskWriteHistory::Clean);
    assert_eq!(driver.task_db_reads_executed(), 0);
}

#[test]
fn wave6_readonly_steward_non_latching_scoped_policy_columns_and_max_write_rows_restore() {
    // 1. Read-only sessions never latch write-governance `PendingAsk` or `Denied` when reading rows,
    //    keeping `Mode::Probe` and `Mode::Result` available; toggling `set_read_only(true -> false)`
    //    restores the original `max_write_rows = 1` ceiling instead of `usize::MAX`:
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (id INTEGER PRIMARY KEY, balance INT NOT NULL, tier TEXT NOT NULL);
         CREATE TABLE products (id INTEGER PRIMARY KEY, price INT NOT NULL, tier TEXT NOT NULL);
         CREATE TABLE \"order\" (\"index\" INTEGER PRIMARY KEY, note TEXT NOT NULL);
         INSERT INTO wallets VALUES (1, 100, 'ASK'), (2, 200, 'DENY');
         INSERT INTO products VALUES (10, 50, 'ASK'), (20, 75, 'DENY');
         INSERT INTO \"order\" VALUES (1, 'initial');",
        1,
    )
    .unwrap()
    .with_steward_policy_columns(["wallets.tier"]);

    driver.set_read_only(true).unwrap();
    let ro_probe = driver.execute_turn(Mode::Probe, "DESCRIBE wallets;", |_| unreachable!());
    assert!(ro_probe.ok, "{ro_probe:?}");
    let ro_deny_read = driver.execute_turn(
        Mode::Read,
        "SELECT id, balance, tier FROM wallets WHERE id = 2;",
        |_| unreachable!(),
    );
    assert!(ro_deny_read.ok, "{ro_deny_read:?}");
    assert_eq!(
        driver.steward_auth(),
        StewardAuthState::NotRequired,
        "ReadOnly session must not latch StewardAuthState::Denied on SELECT"
    );
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe));
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));

    let ro_ask_read = driver.execute_turn(
        Mode::Read,
        "SELECT id, balance, tier FROM wallets WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(ro_ask_read.ok, "{ro_ask_read:?}");
    assert_eq!(
        driver.steward_auth(),
        StewardAuthState::NotRequired,
        "ReadOnly session must not latch StewardAuthState::PendingAsk on SELECT"
    );

    // Restore ReadWrite: `max_write_rows` must still be `1` (not `usize::MAX`!):
    driver.set_read_only(false).unwrap();
    assert_eq!(driver.max_write_rows(), 1);
    driver.mark_all_tables_probed().unwrap();
    driver.begin_new_task();

    let cap_obs = driver.execute_turn(
        Mode::Write,
        "UPDATE products SET price = 99;",
        |_| unreachable!(),
    );
    assert!(!cap_obs.ok, "2-row update on products must fail max_write_rows=1");
    assert!(cap_obs
        .error
        .as_deref()
        .unwrap_or_default()
        .contains("MaxWriteRowsExceeded"));

    // 2. Table-qualified `wallets.tier` never false-latches when reading `products.tier`,
    //    and DOES latch when reading `wallets.tier`:
    driver.begin_new_task();
    let prod_ask = driver.execute_turn(
        Mode::Read,
        "SELECT id, price, tier FROM products WHERE id = 10;",
        |_| unreachable!(),
    );
    assert!(prod_ask.ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);
    let prod_deny = driver.execute_turn(
        Mode::Read,
        "SELECT id, price, tier FROM products WHERE id = 20;",
        |_| unreachable!(),
    );
    assert!(prod_deny.ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);

    let wallet_ask = driver.execute_turn(
        Mode::Read,
        "SELECT id, balance, tier FROM wallets WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(wallet_ask.ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::PendingAsk);

    driver.begin_new_task();
    let wallet_deny = driver.execute_turn(
        Mode::Read,
        "SELECT id, balance, tier FROM wallets WHERE id = 2;",
        |_| unreachable!(),
    );
    assert!(wallet_deny.ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);

    // 3. Reserved-keyword table `"order"` updates `table_versions` and `pending_verification_tables`
    //    under canonical unquoted `TableName("order")` (zero `"\"order\""` quote pollution):
    driver.begin_new_task();
    let ord_write = driver.execute_turn(
        Mode::Write,
        "UPDATE \"order\" SET note = 'updated' WHERE \"index\" = 1;",
        |_| unreachable!(),
    );
    assert!(ord_write.ok, "{ord_write:?}");
    assert_eq!(ord_write.table_versions.get(&TableName::from("order")), Some(&1));
    assert!(!ord_write.table_versions.contains_key(&TableName::from("\"order\"")));
    let ord_verify = driver.execute_turn(
        Mode::Read,
        "SELECT \"index\", note FROM \"order\" WHERE \"index\" = 1;",
        |_| unreachable!(),
    );
    assert!(ord_verify.ok);
    assert_eq!(
        ord_verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
}
