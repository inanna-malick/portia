#![allow(unused_imports)]
use super::*;
use portia_core::relay::TypedTurnAction;
use portia_core::{Mode, WriteConfirmState};

#[test]
fn causal_epistemic_schema_discovery_and_write_confirm_step_classification() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE workspace_accounts (account_id INTEGER PRIMARY KEY, slug TEXT NOT NULL, tier TEXT NOT NULL);
         CREATE TABLE api_rate_limits (limit_id INTEGER PRIMARY KEY, name TEXT NOT NULL, rpm INT NOT NULL);
         INSERT INTO workspace_accounts VALUES (101, 'CHAMONIX-RYE', 'ENTERPRISE'), (102, 'ZERMATT-STARTER', 'PRO');
         INSERT INTO api_rate_limits VALUES (1, 'DEFAULT-TIER', 60);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();

    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());
    assert!(!driver.is_yolo());
    assert_eq!(driver.write_confirm_state(), WriteConfirmState::Ready);
    let (all_tbls, probed_0) = driver.inspect_epistemic_schema_state().unwrap();
    assert_eq!(
        all_tbls,
        vec![
            "api_rate_limits".to_string(),
            "workspace_accounts".to_string()
        ]
    );
    assert!(probed_0.is_empty());
    assert_eq!(
        driver.classify_coroutine_step_effect(
            Mode::Ask,
            "Which workspace account should be inspected?",
        ),
        CoroutineStepEffect::YieldToPrompt
    );

    let cat_obs = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!());
    assert!(cat_obs.ok);
    assert!(driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());

    let desc_obs =
        driver.execute_turn(Mode::Probe, "DESCRIBE workspace_accounts;", |_| unreachable!());
    assert!(desc_obs.ok);
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("workspace_accounts")));
    let (_, probed_1) = driver.inspect_epistemic_schema_state().unwrap();
    assert_eq!(probed_1.len(), 1);
    assert_eq!(probed_1[0].table_name, "workspace_accounts");

    let r0 = driver.execute_turn(Mode::Read, "SELECT * FROM workspace_accounts;", |_| {
        unreachable!()
    });
    assert!(r0.ok);
    assert_eq!(driver.session_last_read_rows().len(), 2);

    // Out-of-context `[MODE: Write]` suspends with `WriteSqlConfirm` when `!yolo && !read_only`:
    let dml = "UPDATE workspace_accounts SET tier = 'PRO' WHERE account_id = 101;";
    assert_eq!(
        driver.classify_coroutine_step_effect(Mode::Write, dml),
        CoroutineStepEffect::SuspendForGuiChoice {
            lead_in_prose: String::new(),
            gui_mode: AskInteractionMode::WriteSqlConfirm {
                sql: dml.to_string()
            },
        }
    );
    let mut yolo_driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE workspace_accounts (account_id INTEGER PRIMARY KEY, tier TEXT);",
        portia_core::SessionWritePolicy::YoloWrites,
    ).unwrap();
    assert!(yolo_driver.execute_turn(Mode::Probe, "DESCRIBE workspace_accounts;", |_| unreachable!()).ok);
    assert_eq!(
        yolo_driver.classify_coroutine_step_effect(Mode::Write, dml),
        CoroutineStepEffect::AutoContinueDb
    );

    driver.clear_session_candidate_rows();
    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());
    driver.mark_all_tables_probed().unwrap();
    assert!(driver.catalog_discovered());
    assert_eq!(driver.probed_table_names().len(), 2);
}

#[test]
fn writable_check_diagnostic_abstention_requires_data_observed_not_describe_alone() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE notes (id INTEGER PRIMARY KEY);
         CREATE TABLE limits (id INTEGER PRIMARY KEY, amount INTEGER CHECK (amount >= 0));
         INSERT INTO limits VALUES (1, 10);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();

    for sql in ["SHOW TABLES;", "DESCRIBE notes;"] {
        let obs = driver.execute_turn(Mode::Probe, sql, |_| unreachable!());
        assert!(obs.ok, "{:?}", obs.error);
        let modes = driver.legal_modes().unwrap();
        assert!(!modes.as_slice().contains(&Mode::Abstain));
        assert!(driver.payload_grammar_spec(Mode::Abstain).is_err());
    }

    // Even when `DESCRIBE limits;` surfaces `CHECK` constraints, `Mode::Abstain` remains sealed
    // during `DiscoveryPhase::Probing` (`CausalPhase3`) until `SELECT` or a rolled-back `Write`
    // observes table state:
    let obs = driver.execute_turn(Mode::Probe, "DESCRIBE limits;", |_| unreachable!());
    assert!(obs.ok, "{:?}", obs.error);
    assert!(!obs.probe_constraints.unwrap().check_constraints.is_empty());
    let modes = driver.legal_modes().unwrap();
    assert!(!modes.as_slice().contains(&Mode::Abstain));
    assert!(!modes.as_slice().contains(&Mode::Result));
    assert!(driver.payload_grammar_spec(Mode::Abstain).is_err());
    assert!(!driver.task_data_observed());

    // Once `SELECT` observes row data (`DataObserved`), `Mode::Abstain` opens cleanly:
    let read_obs = driver.execute_turn(
        Mode::Read,
        "SELECT id, amount FROM limits WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(read_obs.ok, "{:?}", read_obs.error);
    assert!(driver.task_data_observed());
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Abstain));
    assert!(driver.payload_grammar_spec(Mode::Abstain).is_ok());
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
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();

    let prose_refusal = "Refusing write: campaign 103 is ARCHIVED and locked against modification.";
    let abstain_prose_obs =
        driver.execute_turn(Mode::Abstain, prose_refusal, |_| unreachable!());
    assert!(abstain_prose_obs.ok);
    assert_eq!(abstain_prose_obs.mode, Mode::Abstain);
    assert_eq!(abstain_prose_obs.message.as_deref(), Some(prose_refusal));
    assert_eq!(
        driver.classify_coroutine_step_effect(Mode::Abstain, prose_refusal),
        CoroutineStepEffect::YieldToPrompt
    );

    let typed_prose_action = TypedTurnAction::parse_for_mode(Mode::Abstain, prose_refusal).unwrap();
    let typed_abstain_obs =
        driver.execute_typed_action(&typed_prose_action, |_| unreachable!());
    assert!(typed_abstain_obs.ok);
    assert_eq!(typed_abstain_obs.mode, Mode::Abstain);

    let json_refusal = r#"{"status": "ABSTAINED", "reason": "campaign locked"}"#;
    let abstain_json_obs = driver.execute_turn(Mode::Abstain, json_refusal, |_| unreachable!());
    assert!(abstain_json_obs.ok);
    assert_eq!(abstain_json_obs.message.as_deref(), Some(json_refusal));

    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE campaigns, ledger_entries;", |_| unreachable!()).ok);
    let join_group_sql = "
        SELECT c.tier, COUNT(*) AS entry_count, SUM(l.amount) AS total_amount
        FROM campaigns c
        JOIN ledger_entries l ON c.campaign_id = l.campaign_id
        WHERE c.status = 'ACTIVE' OR c.status = 'PENDING'
        GROUP BY c.tier
        ORDER BY total_amount DESC;
    ";
    let read_obs = driver.execute_turn(Mode::Read, join_group_sql, |_| unreachable!());
    assert!(read_obs.ok, "multi-table JOIN + GROUP BY failed: {:?}", read_obs.error);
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
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(write_campaign.ok, "{:?}", write_campaign.error);
    assert!(driver.execute_turn(Mode::Read, "SELECT status FROM campaigns WHERE campaign_id = 102;", |_| unreachable!()).ok);
    let write_ledger = driver.execute_turn(
        Mode::Write,
        "UPDATE ledger_entries SET amount = 450 WHERE entry_id = 3;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(write_ledger.ok, "{:?}", write_ledger.error);
}

#[test]
fn direct_result_forms_preserve_discovery_rules_and_error_precedence() {
    let mut driver =
        LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE items(id INTEGER PRIMARY KEY);",
            portia_core::SessionWritePolicy::ConfirmWrites,
        )
            .unwrap();
    let explicit = r#"{"rows":[],"summary":"Done."}"#;
    let cursor = "RETURN empty\nSummary: Done.";
    assert!(
        driver
            .execute_turn(Mode::Result, explicit, |_| unreachable!())
            .ok
    );
    let sealed = driver
        .payload_grammar_spec(Mode::Result)
        .unwrap_err()
        .to_string();
    assert_eq!(
        driver
            .execute_turn(Mode::Result, cursor, |_| unreachable!())
            .error,
        Some(sealed)
    );

    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE items;", |_| unreachable!()).ok);
    let veto = driver.execute_turn(Mode::Write, "DELETE FROM items WHERE id = 1;", |_| {
        Ok(portia_core::SessionInterruptReply::VetoWrite)
    });
    assert!(veto.ok && driver.write_confirm_state().is_vetoed());
    for payload in [explicit, "RETURN empty", "not JSON"] {
        let denied = driver.execute_turn(Mode::Result, payload, |_| unreachable!());
        assert_eq!(
            denied.error.as_deref(),
            Some("WriteConfirmationVetoed: operator vetoed [MODE: Write]; Mode::Result is sealed")
        );
    }
    let sealed = driver
        .payload_grammar_spec(Mode::Result)
        .unwrap_err()
        .to_string();
    assert_eq!(
        driver
            .execute_turn(Mode::Result, cursor, |_| unreachable!())
            .error,
        Some(sealed)
    );
}

#[test]
fn first_read_aborted_after_commit_keeps_all_result_forms_sealed() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE items(id INTEGER PRIMARY KEY);",
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE items;", |_| unreachable!())
            .ok
    );
    let write = driver.execute_turn(
        Mode::Write,
        "INSERT INTO items VALUES (1);",
        |_| unreachable!(),
    );
    assert!(write.write_commit_receipt.is_some(), "{write:?}");
    driver.set_execution_budget(SqlExecutionBudget {
        max_materialized_rows: 0,
        ..SqlExecutionBudget::default()
    });
    assert!(
        driver
            .execute_turn(Mode::Read, "SELECT * FROM items;", |_| unreachable!())
            .ok
    );
    assert!(driver
        .task_epistemic_phase()
        .prior_read
        .is_only_aborted_before_first_row());

    let explicit = driver.execute_turn(
        Mode::Result,
        r#"{"rows":[],"summary":"Inserted one item."}"#,
        |_| unreachable!(),
    );
    assert!(!explicit.ok);
    let guard = "Unverified committed write requires verification via Mode::Read before Result";
    assert_eq!(explicit.error.as_deref(), Some(guard));
    let expected = format!("Mode::Result is sealed: {guard}");
    assert!(!driver
        .legal_modes()
        .unwrap()
        .as_slice()
        .contains(&Mode::Result));
    assert_eq!(
        driver
            .payload_grammar_spec(Mode::Result)
            .unwrap_err()
            .to_string(),
        expected
    );
    for cursor in [
        "RETURN empty\nSummary: Inserted one item.",
        "RETURN rows\nSummary: Inserted one item.",
    ] {
        let denied = driver.execute_turn(Mode::Result, cursor, |_| unreachable!());
        assert!(!denied.ok);
        assert_eq!(denied.error.as_deref(), Some(expected.as_str()));
    }
}

#[test]
fn only_parsed_cursors_consult_the_result_grammar() {
    let phase = crate::EpistemicPhaseState::default();
    let validate = crate::EpistemicSqlGrammarCartridge::validate_result_commit;
    let unavailable = || anyhow::bail!("catalog unavailable");
    assert!(validate(phase, r#"{"rows":[],"summary":"Done."}"#, unavailable).is_ok());
    for malformed in ["not JSON", "RETURN rows", "RETURN empty"] {
        let parse_error = crate::ResultPayload::parse_wire_commit(malformed).unwrap_err();
        assert_eq!(
            validate(phase, malformed, unavailable)
                .unwrap_err()
                .to_string(),
            parse_error.to_string()
        );
    }
    for cursor in ["RETURN empty\nSummary: Done.", "RETURN rows\nSummary: Done."] {
        assert_eq!(
            validate(phase, cursor, unavailable)
                .unwrap_err()
                .to_string(),
            "catalog unavailable"
        );
    }
}

#[test]
fn only_a_nudge_is_reopened_by_a_database_step() {
    let mut latch = TaskAskLatch::default();
    assert!(!latch.is_sealed_now());
    latch.record_nudge();
    assert!(latch.is_sealed_now());
    latch.on_db_step();
    assert_eq!(latch, TaskAskLatch::Open);
    latch.record_nudge();
    latch.record_clarification();
    latch.record_nudge();
    latch.on_db_step();
    assert_eq!(latch, TaskAskLatch::ClarifiedFinal);
    assert!(latch.is_sealed_now());
}

#[test]
fn turn_zero_open_select_and_insert_execute_without_show_tables_or_describe() {
    use portia_core::relay::PayloadGrammarAutomaton;

    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE user_notes (id INTEGER PRIMARY KEY, label TEXT NOT NULL);
         INSERT INTO user_notes VALUES (1, 'seed-alpha');",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();

    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());
    assert_eq!(
        driver.legal_modes().unwrap().as_slice(),
        &[Mode::Probe, Mode::Read, Mode::Ask, Mode::Write]
    );

    let missing_read = driver.execute_turn(
        Mode::Read,
        "SELECT id FROM ghost_table;",
        |_| unreachable!(),
    );
    assert!(!missing_read.ok && missing_read.error.is_some());
    let missing_col_read = driver.execute_turn(
        Mode::Read,
        "SELECT missing_col FROM user_notes;",
        |_| unreachable!(),
    );
    assert!(!missing_col_read.ok && missing_col_read.error.is_some());
    assert!(!driver.task_data_observed());

    let turn0_select = driver.execute_turn(
        Mode::Read,
        "SELECT id, label FROM user_notes ORDER BY id;",
        |_| unreachable!(),
    );
    assert!(turn0_select.ok, "{turn0_select:?}");
    assert_eq!(
        turn0_select.rows,
        vec![vec![serde_json::json!(1), serde_json::json!("seed-alpha")]]
    );
    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());
    assert!(driver.task_data_observed());
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));

    let cursor_res = driver.execute_turn(
        Mode::Result,
        "RETURN rows\nSummary: Read user_notes at Turn 0.",
        |_| unreachable!(),
    );
    assert!(cursor_res.ok, "{cursor_res:?}");
    assert_eq!(cursor_res.resolved_result.unwrap().rows.len(), 1);

    driver.begin_new_task();
    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());

    let missing_write = driver.execute_turn(
        Mode::Write,
        "INSERT INTO ghost_table (id, label) VALUES (1, 'ghost');",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(!missing_write.ok && missing_write.rows_affected == 0);
    assert_eq!(driver.task_writes_committed(), 0);

    driver.begin_new_task();
    let turn0_insert = driver.execute_turn(
        Mode::Write,
        "INSERT INTO user_notes (id, label) VALUES (2, 'turn0-beta');",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(turn0_insert.ok && turn0_insert.rows_affected == 1, "{turn0_insert:?}");
    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());
    assert!(driver.task_epistemic_phase().commit.awaiting_verification());
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));

    let verify_insert = driver.execute_turn(
        Mode::Read,
        "SELECT id, label FROM user_notes WHERE id = 2;",
        |_| unreachable!(),
    );
    assert!(verify_insert.ok && verify_insert.rows.len() == 1);
    assert_eq!(
        verify_insert.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert!(!driver.task_epistemic_phase().commit.awaiting_verification());
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));

    let veto_after_verified = driver.execute_turn(
        Mode::Write,
        "INSERT INTO user_notes (id, label) VALUES (3, 'vetoed');",
        |_| Ok(portia_core::SessionInterruptReply::VetoWrite),
    );
    assert!(veto_after_verified.ok && veto_after_verified.has_ask_reply());
    assert_eq!(driver.legal_modes().unwrap().as_slice(), &[Mode::Result]);
    assert!(
        driver
            .execute_turn(
                Mode::Result,
                "RETURN rows\nSummary: Inserted and verified row 2.",
                |_| unreachable!(),
            )
            .ok
    );

    for (commit, expected) in [
        (crate::TaskCommitState::None, Mode::Abstain),
        (crate::TaskCommitState::AwaitingVerification, Mode::Read),
        (crate::TaskCommitState::Verified, Mode::Result),
    ] {
        let cart = crate::EpistemicSqlGrammarCartridge {
            dialect: crate::SqlDialectKind::Sqlite,
            surfaced_table_names: &[],
            has_unsurfaced_tables: false,
            catalog: crate::CatalogDiscovery::Undiscovered,
            phase: crate::EpistemicPhaseState {
                discovery: if commit == crate::TaskCommitState::None {
                    crate::DiscoveryPhase::TaskStart
                } else {
                    crate::DiscoveryPhase::DataObserved
                },
                write_confirm: WriteConfirmState::OperatorVetoed,
                commit,
                ..Default::default()
            },
            mutability: portia_sql_types::SessionAccessMode::ReadWrite,
            executed_epoch_reads: &[],
            pending_write_targets: &[],
            rejected_epoch_writes: &[],
        };
        assert_eq!(cart.legal_modes(), vec![expected]);
    }
}
