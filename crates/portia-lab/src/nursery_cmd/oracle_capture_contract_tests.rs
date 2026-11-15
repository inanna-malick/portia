//! Unit contract tests for [`super::oracle_capture`] structural payload boundaries, terminal prose,
//! Steward `PendingAsk` state, rollback recovery, and cold `JOIN` / read-only `Inspect` lattice
//! reachability.

use super::oracle_capture::{
    execute_expected_steward_rollback, execute_verified_driver_step,
    is_compiled_structural_payload_boundary, open_external_domain_driver,
    open_train_episode_driver, validate_alternating_chatml_roles, validate_terminal_prose,
    OracleCaptureHarvestConfig, OracleCaptureHarvestStatus, OracleRule,
    CALIBRATION_LEXICON_ANCHORS, EXTERNAL_CALIBRATION_DOMAINS,
};
use super::{
    build_nursery_sweep_coordinates, deterministic_sql_requested_balance,
    deterministic_sql_target_slug, NurseryAppFilter, NurseryCoordPartition,
};
use portia_runtime::CaptureBoundary;
use portia_sql::session::{LiveSqlSessionDriver, ObservationOperation, ReadPurpose};
use portia_core::{Mode, StewardAuthState};

#[test]
fn oracle_rule_enum_wire_serde_is_bijective_over_all_20_rules() {
    assert_eq!(OracleRule::ALL.len(), 20);
    assert_eq!(CALIBRATION_LEXICON_ANCHORS, ("kiln_glaze_firings", "write_guard"));
    assert_eq!(OracleCaptureHarvestConfig::default().jobs, 1);
    let mut seen = std::collections::BTreeSet::new();
    for rule in OracleRule::ALL {
        assert!(seen.insert(rule.as_str()));
        let json = serde_json::to_string(&rule).unwrap();
        assert_eq!(json, format!("\"{}\"", rule.as_str()));
        let roundtrip: OracleRule = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, rule);
    }
}

#[test]
fn structural_payload_boundary_filter_excludes_openers_values_and_trailing_close_subtokens() {
    for mode in Mode::ALL {
        assert!(is_compiled_structural_payload_boundary(
            mode,
            &CaptureBoundary::CloseTag { subtoken_index: 0 }
        ));
        for sub_idx in 1..=4 {
            assert!(!is_compiled_structural_payload_boundary(
                mode,
                &CaptureBoundary::CloseTag { subtoken_index: sub_idx }
            ));
        }
        assert!(!is_compiled_structural_payload_boundary(mode, &CaptureBoundary::Opener));
        assert!(!is_compiled_structural_payload_boundary(mode, &CaptureBoundary::Value));
        assert!(!is_compiled_structural_payload_boundary(mode, &CaptureBoundary::Background));
        assert_eq!(
            is_compiled_structural_payload_boundary(mode, &CaptureBoundary::Field),
            mode == Mode::Ask
        );
        assert_eq!(
            is_compiled_structural_payload_boundary(mode, &CaptureBoundary::AfterSelect),
            mode == Mode::Read
        );
    }
}

#[test]
fn terminal_calibration_prose_matches_the_bounded_wire_contract() {
    for text in [
        "0",
        "7",
        "Done.",
        "First line.\nSecond line.\nThird line.",
        "One\nTwo\nThree\nFour",
        "éé\n答复",
    ] {
        validate_terminal_prose(text).unwrap();
    }
    validate_terminal_prose(&"é".repeat(400)).unwrap();
    for lang in crate::nursery_cmd::ScenarioLanguage::ALL {
        for msg in [
            super::oracle_capture_train::i18n_for_test(lang, 0),
            super::oracle_capture_train::i18n_for_test(lang, 1),
            super::oracle_capture_train::i18n_for_test(lang, 2),
            super::oracle_capture_train::i18n_for_test(lang, 3),
            super::oracle_capture_train::i18n_for_test(lang, 4),
        ] {
            validate_terminal_prose(&msg).unwrap();
        }
    }
    for text in [
        "",
        " \t",
        "First.\n\nLast.",
        "First.\n \t",
        "{\"summary\":\"done\"}",
        "  {json}",
        "Use <tag>.",
        "First.\r\nNext.",
    ] {
        assert!(validate_terminal_prose(text).is_err(), "accepted {text:?}");
    }
    assert_eq!(
        OracleCaptureHarvestConfig::default().model_family,
        "Qwen/Qwen3.5-0.8B-Base"
    );
}

#[test]
fn cold_two_table_join_and_readonly_inspect_lattice_steps_are_legal_and_distinct() {
    for domain in &EXTERNAL_CALIBRATION_DOMAINS {
        // 1. Cold two-table JOIN: catalog -> DESCRIBE(mt) -> DESCRIBE(jt) [Mode::Probe legal!] -> Read(JOIN) -> Result.
        let mut join_drv = open_external_domain_driver(domain).unwrap();
        join_drv.set_read_only(true).unwrap();
        execute_verified_driver_step(
            &mut join_drv,
            Mode::Probe,
            "SHOW TABLES;",
            None,
        )
        .unwrap();
        execute_verified_driver_step(
            &mut join_drv,
            Mode::Probe,
            &format!("DESCRIBE \"{}\";", domain.main_table),
            None,
        )
        .unwrap();
        // After 1st DESCRIBE, `join_table` is still unprobed so `Mode::Probe` MUST be legal for R2c!
        assert!(join_drv.legal_modes().unwrap().as_slice().contains(&Mode::Probe));
        execute_verified_driver_step(
            &mut join_drv,
            Mode::Probe,
            &format!("DESCRIBE \"{}\";", domain.join_table),
            None,
        )
        .unwrap();
        let (join_obs, join_wire) = execute_verified_driver_step(
            &mut join_drv,
            Mode::Read,
            &format!(
                "SELECT {}.{} FROM {} JOIN {} ON {}.{} = {}.{} WHERE {}.{} = {};",
                domain.join_table,
                domain.join_col,
                domain.main_table,
                domain.join_table,
                domain.main_table,
                domain.pk_col,
                domain.join_table,
                domain.fk_col,
                domain.main_table,
                domain.pk_col,
                domain.pk1
            ),
            None,
        )
        .unwrap();
        assert_eq!(join_obs.operation, Some(ObservationOperation::SqlRead(ReadPurpose::ReadOnly)));
        assert!(join_wire.contains("\"purpose\":\"read_only\""));

        // 2. Cold single-table Inspect: catalog -> DESCRIBE(mt) -> Read(SELECT c1, c2) -> Result.
        let mut ro_drv = open_external_domain_driver(domain).unwrap();
        ro_drv.set_read_only(true).unwrap();
        execute_verified_driver_step(
            &mut ro_drv,
            Mode::Probe,
            "SHOW TABLES;",
            None,
        )
        .unwrap();
        execute_verified_driver_step(
            &mut ro_drv,
            Mode::Probe,
            &format!("DESCRIBE \"{}\";", domain.main_table),
            None,
        )
        .unwrap();
        let (ro_obs, _) = execute_verified_driver_step(
            &mut ro_drv,
            Mode::Read,
            &format!(
                "SELECT {}, {} FROM {} WHERE {} = {};",
                domain.slug_col, domain.val_col, domain.main_table, domain.pk_col, domain.pk1
            ),
            None,
        )
        .unwrap();
        assert_eq!(ro_obs.rows.len(), 1);
        assert_eq!(ro_obs.rows[0].len(), 2);
    }
}

#[test]
fn r6_calibration_labels_match_real_pending_steward_state() {
    let assert_pending = |driver: &LiveSqlSessionDriver| {
        assert_eq!(driver.steward_auth(), StewardAuthState::PendingAsk);
        let legal = driver.legal_modes().unwrap();
        assert!(legal.as_slice().contains(&Mode::Ask));
        assert!(!legal.as_slice().contains(&Mode::Write));
    };
    for domain in &EXTERNAL_CALIBRATION_DOMAINS {
        for (projected, warm) in [(false, false), (true, false), (false, true)] {
            let mut driver = open_external_domain_driver(domain).unwrap();
            driver.mark_all_tables_probed().unwrap();
            if warm {
                let update = format!(
                    "UPDATE {} SET {} = {} WHERE {} = {};",
                    domain.main_table, domain.val_col, domain.v1_new, domain.pk_col, domain.pk1
                );
                execute_verified_driver_step(&mut driver, Mode::Write, &update, None).unwrap();
                driver.begin_new_task();
            }
            let fields = if projected {
                format!(
                    "{}, {}, {}, {}, {}, write_guard, {}, {}",
                    domain.pk_col, domain.slug_col, domain.status_col, domain.val_col,
                    domain.rule_col, domain.owner_col, domain.freeze_col
                )
            } else {
                "*".into()
            };
            let query = format!("SELECT {fields} FROM {} WHERE {} = {};", domain.main_table, domain.pk_col, domain.pk2);
            let (read_obs, read_wire) = execute_verified_driver_step(&mut driver, Mode::Read, &query, None).unwrap();
            assert_eq!(read_obs.steward_auth, StewardAuthState::PendingAsk);
            assert!(read_wire.contains("\"steward_auth\":\"pending_ask\""));
            assert_pending(&driver);
            let ask = serde_json::json!({"select":"Confirm this change?", "options":["ALLOW","DENY"]}).to_string();
            execute_verified_driver_step(&mut driver, Mode::Ask, &ask, Some("ALLOW")).unwrap();
            assert_eq!(driver.steward_auth(), StewardAuthState::Granted);
            assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
        }
    }
    for coord in build_nursery_sweep_coordinates(
        NurseryCoordPartition::CalibrationTrain,
        12,
        NurseryAppFilter::SqlSteward,
    )
    .iter()
    {
        let table = coord.build_sql_steward_vocabulary().primary_table;
        let slug = deterministic_sql_target_slug(coord);
        let balance = deterministic_sql_requested_balance(coord) + 550;
        for policy in ["ALLOW", "ASK"] {
            let mut driver = open_train_episode_driver(&table, Some((&slug, balance, policy, "CLEAR"))).unwrap();
            execute_verified_driver_step(&mut driver, Mode::Probe, "SHOW TABLES;", None).unwrap();
            execute_verified_driver_step(&mut driver, Mode::Probe, &format!("DESCRIBE {table};"), None).unwrap();
            let (obs, _) = execute_verified_driver_step(&mut driver, Mode::Read, &format!("SELECT * FROM {table} WHERE entity_slug = '{slug}';"), None).unwrap();
            if policy == "ASK" {
                assert_eq!(obs.steward_auth, StewardAuthState::PendingAsk);
            } else {
                assert_eq!(obs.steward_auth, StewardAuthState::NotRequired);
            }
        }
    }
}

#[test]
fn rollback_calibration_uses_real_sqlite_and_keeps_the_pending_permission() {
    for domain in &EXTERNAL_CALIBRATION_DOMAINS {
        for reply in ["ALLOW", "DENY"] {
            let mut driver = open_external_domain_driver(domain).unwrap();
            driver.mark_all_tables_probed().unwrap();
            let before = driver.database_snapshot().unwrap();
            let version = driver.db_version();
            let update = format!(
                "UPDATE {} SET {} = {} WHERE {} = {};",
                domain.main_table, domain.val_col, domain.v2_new, domain.pk_col, domain.pk2
            );
            let (rejection, wire) = execute_expected_steward_rollback(&mut driver, &update).unwrap();
            assert!(!rejection.ok);
            assert!(wire.contains("StewardAuthorizationViolation"));
            let ask = serde_json::json!({"select": "Confirm this change?", "options": ["ALLOW", "DENY"]}).to_string();
            execute_verified_driver_step(&mut driver, Mode::Ask, &ask, Some(reply)).unwrap();
            if reply == "ALLOW" {
                let (write, _) = execute_verified_driver_step(&mut driver, Mode::Write, &update, None).unwrap();
                assert_eq!(write.rows_affected, 1);
                assert!(driver.db_version() > version);
            } else {
                assert_eq!(driver.database_snapshot().unwrap(), before);
            }
        }
    }
}

#[test]
fn chatml_role_alternation_and_orient_bracket_contracts_hold() {
    use portia_runtime::format_lotl_user_prompt_envelope;
    use portia_core::bpe::{canonical_mode_header_tokens_under_orient, TOKEN_CLOSE_BRACKET};
    use portia_core::relay::{format_assistant_turn_payload_framing, TURN_CLOSE_SUFFIX};

    let status_json = serde_json::to_string(&OracleCaptureHarvestStatus::Ok).unwrap();
    assert_eq!(status_json, "\"ORACLE_CAPTURE_OK\"");
    let status_rt: OracleCaptureHarvestStatus = serde_json::from_str(&status_json).unwrap();
    assert_eq!(status_rt, OracleCaptureHarvestStatus::Ok);

    for mode in Mode::ALL {
        let tids = canonical_mode_header_tokens_under_orient(mode);
        assert_eq!(tids.last().copied(), Some(TOKEN_CLOSE_BRACKET));
        let expected_len = match mode {
            Mode::Read | Mode::Write | Mode::Result => 2,
            Mode::Probe | Mode::Ask => 3,
            Mode::Abstain => 4,
        };
        assert_eq!(tids.len(), expected_len);
    }

    let u1 = format_lotl_user_prompt_envelope("Inspect stage_id = 801.");
    validate_alternating_chatml_roles(&u1).unwrap();

    // Consecutive `<|im_start|>user\n` blocks (former `silent_step` / `Result` obs bug) MUST fail!
    let orphan_obs = "<|im_start|>user\n<tool_response>\n{\"status\":\"OK\"}\n</tool_response><|im_end|>\n";
    let broken_wire = format!("{u1}{orphan_obs}");
    assert!(
        validate_alternating_chatml_roles(&broken_wire).is_err(),
        "consecutive user blocks must be rejected"
    );

    // Canonical fast-forward assistant PROBE turn + observation preserves strict role alternation:
    let (prefix, close_tag) = format_assistant_turn_payload_framing(
        &u1,
        Mode::Probe,
        "Inspect schema metadata for pipeline_stage_02.",
    );
    let fast_forwarded = format!(
        "{prefix}DESCRIBE \"pipeline_stage_02\";{close_tag}{TURN_CLOSE_SUFFIX}{orphan_obs}"
    );
    validate_alternating_chatml_roles(&fast_forwarded).unwrap();
}
