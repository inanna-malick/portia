//! Unit contract tests for procedural [`super::oracle_capture`] structural payload boundaries
//! (`ModePayload(Mode::Write)` `Opener` contrast), terminal prose, operator `Veto` / `Revise(note)`,
//! counterfactual `"purpose": "candidate"` symmetry, and ChatML role alternation.

use super::{
    execute_verified_driver_step, is_compiled_structural_payload_boundary,
    validate_alternating_chatml_roles, validate_terminal_prose, OracleCaptureHarvestConfig,
    OracleCaptureHarvestStatus, OracleRule, DEFAULT_ORACLE_CAPTURE_SEED,
};
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    build_calibration_world_and_fanout, replay_lineage_on_live_driver, BranchTaskKind,
};
use portia_runtime::CaptureBoundary;

#[test]
fn oracle_rule_enum_wire_serde_is_bijective_over_all_20_rules() {
    assert_eq!(OracleRule::ALL.len(), 20);
    assert_eq!(OracleCaptureHarvestConfig::default().jobs, 1);
    assert_eq!(
        OracleCaptureHarvestConfig::default().seed,
        DEFAULT_ORACLE_CAPTURE_SEED
    );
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
        assert!(!is_compiled_structural_payload_boundary(
            mode,
            &CaptureBoundary::Background
        ));
        assert!(!is_compiled_structural_payload_boundary(mode, &CaptureBoundary::Field));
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
fn procedural_calibration_fanout_covers_all_20_rules_with_counterfactual_candidate_symmetry() {
    let tree = build_calibration_world_and_fanout(0, DEFAULT_ORACLE_CAPTURE_SEED);
    let mut rules_seen = std::collections::BTreeSet::new();
    let mut candidate_before_r4 = 0usize;
    let mut candidate_before_r8a = 0usize;

    for node in &tree.nodes {
        let receipt = replay_lineage_on_live_driver(&tree, node.node_id)
            .expect("procedural calibration lineage must replay cleanly on LiveSqlSessionDriver");
        for (rule, prefix_wire) in &receipt.harvested_prefixes {
            validate_alternating_chatml_roles(prefix_wire).unwrap();
            rules_seen.insert(*rule);
            if *rule == OracleRule::R4ResultReadonlyAnswer
                && !node.read_only
                && matches!(node.task_kind, BranchTaskKind::ReadSelect(_))
                && prefix_wire.contains("\"purpose\":\"candidate\"")
            {
                candidate_before_r4 += 1;
            }
            if *rule == OracleRule::R8aWriteTargetRow
                && !node.read_only
                && prefix_wire.contains("\"purpose\":\"candidate\"")
            {
                candidate_before_r8a += 1;
            }
        }
    }

    assert_eq!(rules_seen.len(), OracleRule::ALL.len());
    assert!(
        candidate_before_r4 >= 3 && candidate_before_r8a >= 3,
        "expected counterfactual `purpose: candidate` symmetry before R4 ({candidate_before_r4}) and R8a ({candidate_before_r8a})"
    );
}

#[test]
fn operator_veto_revise_and_chatml_role_alternation_contracts_hold() {
    use portia_core::bpe::{canonical_mode_header_tokens_under_orient, TOKEN_CLOSE_BRACKET};
    use portia_core::relay::{format_assistant_turn_payload_framing, TURN_CLOSE_SUFFIX};
    use portia_runtime::format_lotl_user_prompt_envelope;

    let tree = build_calibration_world_and_fanout(0, DEFAULT_ORACLE_CAPTURE_SEED);
    let mut driver = tree.world.open_session_driver(false, false, &[]).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let before = driver.database_snapshot().unwrap();
    execute_verified_driver_step(
        &mut driver,
        Mode::Read,
        &format!("SELECT * FROM \"{}\" LIMIT 1;", tree.world.primary_table),
        None,
    )
    .unwrap();
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let (_, revise_wire) = execute_verified_driver_step(
        &mut driver,
        Mode::Write,
        &format!("DELETE FROM \"{}\" WHERE 1 = 0;", tree.world.primary_table),
        Some("REVISE: Adjust target metric"),
    )
    .unwrap();
    assert!(revise_wire.contains("\"status\":\"REJECTED_WITH_FEEDBACK\""));
    let (_, veto_wire) = execute_verified_driver_step(
        &mut driver,
        Mode::Write,
        &format!("DELETE FROM \"{}\" WHERE 1 = 0;", tree.world.primary_table),
        Some("VETO"),
    )
    .unwrap();
    assert!(veto_wire.contains("\"status\":\"REJECTED_BY_OPERATOR\""));
    assert_eq!(driver.database_snapshot().unwrap(), before);

    let status_json = serde_json::to_string(&OracleCaptureHarvestStatus::Ok).unwrap();
    assert_eq!(status_json, "\"ORACLE_CAPTURE_OK\"");
    for mode in Mode::ALL {
        let tids = canonical_mode_header_tokens_under_orient(mode);
        assert_eq!(tids.last().copied(), Some(TOKEN_CLOSE_BRACKET));
    }

    let u1 = format_lotl_user_prompt_envelope("Inspect table.");
    validate_alternating_chatml_roles(&u1).unwrap();
    let orphan_obs = "<|im_start|>user\n<tool_response>\n{\"status\":\"OK\"}\n</tool_response><|im_end|>\n";
    assert!(validate_alternating_chatml_roles(&format!("{u1}{orphan_obs}")).is_err());
    let (prefix, close_tag) =
        format_assistant_turn_payload_framing(&u1, Mode::Probe, "Inspect schema.");
    validate_alternating_chatml_roles(&format!(
        "{prefix}SHOW TABLES;{close_tag}{TURN_CLOSE_SUFFIX}{orphan_obs}"
    ))
    .unwrap();
}
