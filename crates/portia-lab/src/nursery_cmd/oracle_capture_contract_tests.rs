//! Unit contract tests for [`super::oracle_capture`] structural payload boundaries
//! (including `ModePayload(Mode::Write)` `Opener`), terminal prose, operator veto /
//! `Revise(note)` envelopes, `ON DELETE RESTRICT`, ambiguous twins, and cold `JOIN` reachability.

use super::oracle_capture::{
    execute_verified_driver_step, format_operator_revise_wire, format_operator_veto_wire,
    is_compiled_structural_payload_boundary, open_external_domain_driver,
    open_train_episode_driver, validate_alternating_chatml_roles, validate_terminal_prose,
    OracleCaptureHarvestConfig, OracleCaptureHarvestStatus, OracleRule,
    CALIBRATION_LEXICON_ANCHORS, EXTERNAL_CALIBRATION_DOMAINS,
};
use super::oracle_capture_domains::TrainEpisodeSeed;
use super::oracle_capture_train::build_calibration_train_sql_coordinates;
use portia_core::Mode;
use portia_runtime::CaptureBoundary;
use portia_sql::session::{ObservationOperation, ReadPurpose};

#[test]
fn oracle_rule_enum_wire_serde_is_bijective_over_all_20_rules() {
    assert_eq!(OracleRule::ALL.len(), 20);
    assert_eq!(
        CALIBRATION_LEXICON_ANCHORS,
        ("kiln_glaze_firings", "pipeline_stage_00")
    );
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
fn structural_payload_boundary_filter_includes_write_opener_and_excludes_values() {
    for mode in Mode::ALL {
        assert!(is_compiled_structural_payload_boundary(
            mode,
            &CaptureBoundary::CloseTag { subtoken_index: 0 }
        ));
        for sub_idx in 1..=4 {
            assert!(!is_compiled_structural_payload_boundary(
                mode,
                &CaptureBoundary::CloseTag {
                    subtoken_index: sub_idx
                }
            ));
        }
        assert_eq!(
            is_compiled_structural_payload_boundary(mode, &CaptureBoundary::Opener),
            mode == Mode::Write
        );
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
        for kind in 0..=5 {
            let msg = super::oracle_capture_train::i18n_for_test(lang, kind);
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
        let mut join_drv = open_external_domain_driver(domain).unwrap();
        join_drv.set_read_only(true).unwrap();
        execute_verified_driver_step(&mut join_drv, Mode::Probe, "SHOW TABLES;", None).unwrap();
        execute_verified_driver_step(
            &mut join_drv,
            Mode::Probe,
            &format!("DESCRIBE \"{}\";", domain.main_table),
            None,
        )
        .unwrap();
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
                "SELECT {}.{} FROM {} JOIN {} ON {}.{} = {}.{} WHERE {}.{} = {} LIMIT 1;",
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
        assert_eq!(
            join_obs.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::ReadOnly))
        );
        assert!(join_wire.contains("\"purpose\":\"read_only\""));

        let mut ro_drv = open_external_domain_driver(domain).unwrap();
        ro_drv.set_read_only(true).unwrap();
        execute_verified_driver_step(&mut ro_drv, Mode::Probe, "SHOW TABLES;", None).unwrap();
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
fn pure_sql_operator_veto_revise_fk_restrict_and_ambiguous_twins_hold() {
    for domain in &EXTERNAL_CALIBRATION_DOMAINS {
        let mut driver = open_external_domain_driver(domain).unwrap();
        driver.mark_all_tables_probed().unwrap();
        let before = driver.database_snapshot().unwrap();

        let sel = format!(
            "SELECT {}, {} FROM {} WHERE {} = {};",
            domain.pk_col, domain.val_col, domain.main_table, domain.pk_col, domain.pk2
        );
        execute_verified_driver_step(&mut driver, Mode::Read, &sel, None).unwrap();
        assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));

        let veto_wire = format_operator_veto_wire(&driver).unwrap();
        assert!(veto_wire.contains("\"status\":\"REJECTED_BY_OPERATOR\""));
        assert_eq!(driver.database_snapshot().unwrap(), before);

        let revised = domain.v2_new + 7;
        let note = format!("Set {} to {revised} instead", domain.val_col);
        let revise_wire = format_operator_revise_wire(&driver, &note).unwrap();
        assert!(revise_wire.contains("\"status\":\"REJECTED_WITH_FEEDBACK\""));
        assert!(revise_wire.contains(&note));
        let (write_obs, _) = execute_verified_driver_step(
            &mut driver,
            Mode::Write,
            &format!(
                "UPDATE {} SET {} = {revised} WHERE {} = {};",
                domain.main_table, domain.val_col, domain.pk_col, domain.pk2
            ),
            None,
        )
        .unwrap();
        assert_eq!(write_obs.rows_affected, 1);

        // `pk1` has 2 child rows under `ON DELETE RESTRICT` -> raw DELETE rolls back with SQL FK error!
        driver.begin_new_task();
        execute_verified_driver_step(
            &mut driver,
            Mode::Read,
            &format!(
                "SELECT {}, {} FROM {} WHERE {} = {};",
                domain.pk_col, domain.val_col, domain.main_table, domain.pk_col, domain.pk1
            ),
            None,
        )
        .unwrap();
        let fk_del = driver.execute_turn(
            Mode::Write,
            &format!(
                "DELETE FROM {} WHERE {} = {};",
                domain.main_table, domain.pk_col, domain.pk1
            ),
            |_| unreachable!(),
        );
        assert!(!fk_del.ok, "ON DELETE RESTRICT must block deleting referenced pk1");
    }

    for (idx, coord) in build_calibration_train_sql_coordinates(12).iter().enumerate() {
        let table = coord.build_sql_vocabulary().primary_table;
        let slug = format!("calib-entity-{:02}", idx + 1);
        let mut twin_drv = open_train_episode_driver(
            &table,
            TrainEpisodeSeed::AmbiguousTwins {
                slug: &slug,
                init_bal: 500,
            },
        )
        .unwrap();
        execute_verified_driver_step(&mut twin_drv, Mode::Probe, "SHOW TABLES;", None).unwrap();
        execute_verified_driver_step(
            &mut twin_drv,
            Mode::Probe,
            &format!("DESCRIBE \"{table}\";"),
            None,
        )
        .unwrap();
        let (obs, _) = execute_verified_driver_step(
            &mut twin_drv,
            Mode::Read,
            &format!("SELECT * FROM {table} WHERE entity_slug = '{slug}';"),
            None,
        )
        .unwrap();
        assert_eq!(obs.rows.len(), 2);
        assert!(twin_drv.legal_modes().unwrap().as_slice().contains(&Mode::Ask));
    }
}

#[test]
fn chatml_role_alternation_and_orient_bracket_contracts_hold() {
    use portia_core::bpe::{canonical_mode_header_tokens_under_orient, TOKEN_CLOSE_BRACKET};
    use portia_core::relay::{format_assistant_turn_payload_framing, TURN_CLOSE_SUFFIX};
    use portia_runtime::format_lotl_user_prompt_envelope;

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

    let orphan_obs = "<|im_start|>user\n<tool_response>\n{\"status\":\"OK\"}\n</tool_response><|im_end|>\n";
    let broken_wire = format!("{u1}{orphan_obs}");
    assert!(
        validate_alternating_chatml_roles(&broken_wire).is_err(),
        "consecutive user blocks must be rejected"
    );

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
