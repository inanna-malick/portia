#![allow(unused_imports)]
use super::*;
use crate::backend::SqlQueryBudget;
use crate::{DbTarget, SqlxMultiDbBackend};
use portia_core::relay::TypedTurnAction;
use portia_core::{Mode, StewardAuthState};
use std::collections::BTreeSet;

#[test]
fn causal_epistemic_schema_discovery_and_prompt_blind_ask_classification() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE workspace_accounts (account_id INTEGER PRIMARY KEY, slug TEXT NOT NULL, tier TEXT NOT NULL, policy TEXT NOT NULL);
         CREATE TABLE api_rate_policies (policy_id INTEGER PRIMARY KEY, name TEXT NOT NULL, rpm INT NOT NULL);
         INSERT INTO workspace_accounts VALUES (101, 'CHAMONIX-RYE', 'ENTERPRISE', 'ASK');
         INSERT INTO workspace_accounts VALUES (102, 'ZERMATT-STARTER', 'PRO', 'ALLOW');
         INSERT INTO api_rate_policies VALUES (1, 'DEFAULT-TIER', 60);",
        5,
    )
    .unwrap()
    .with_steward_policy_columns(["policy"])
    .with_candidate_disambiguation(true);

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

    let cat_obs = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| Ok("ALLOW".into()));
    assert!(cat_obs.ok);
    assert!(driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());

    let pragma_obs =
        driver.execute_turn(Mode::Probe, "DESCRIBE workspace_accounts;", |_| Ok("ALLOW".into()));
    assert!(pragma_obs.ok);
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("workspace_accounts")));
    let (_, probed_1) = driver.inspect_epistemic_schema_state().unwrap();
    assert_eq!(probed_1.len(), 1);
    assert_eq!(probed_1[0].table_name, "workspace_accounts");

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

    driver.begin_new_task();
    assert_eq!(driver.session_last_read_rows().len(), 2);
    assert_eq!(
        driver.classify_coroutine_step_effect(Mode::Ask, "Hi there! How can I help you today?"),
        CoroutineStepEffect::YieldToPrompt
    );
    assert_eq!(
        driver.ask_interaction_mode("Which workspace account should I delete?"),
        AskInteractionMode::ConversationalClarify
    );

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

    driver.clear_session_candidate_rows();
    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());
    driver.mark_all_tables_probed().unwrap();
    assert!(driver.catalog_discovered());
    assert_eq!(driver.probed_table_names().len(), 2);
}

#[test]
fn driver_executes_natural_language_abstain_and_multi_table_join_group_by_or_queries() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE campaigns (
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
                (4, 103, 100);",
        5,
    )
    .unwrap()
    .with_candidate_disambiguation(true);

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
