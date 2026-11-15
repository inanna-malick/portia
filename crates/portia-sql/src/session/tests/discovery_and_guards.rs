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

