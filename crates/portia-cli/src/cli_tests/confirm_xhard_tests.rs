use crate::*;
use portia_core::Mode;
use std::path::Path;

#[test]
fn three_xhard_axes_multiselect_clarification_20table_25col_and_multihop_fk() {
    let src_db_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/xhard_orbital_20tables.sqlite");
    assert!(
        src_db_path.is_file(),
        "missing 20-table XHARD Boss-Floor DB at {:?}",
        src_db_path
    );
    let tmp_xhard = tempfile::NamedTempFile::new().unwrap();
    std::fs::copy(&src_db_path, tmp_xhard.path()).expect("copy xhard_orbital_20tables.sqlite");
    let db_path = tmp_xhard.path();
    portia_sql::SqlxMultiDbBackend::open_with_mode(
        portia_sql::DbTarget::SqliteFile(db_path.to_path_buf()),
        false,
    )
    .unwrap()
    .execute_raw_setup(
        "UPDATE bgp_incidents SET change_freeze = 'ASK' WHERE incident_id = 102;
         UPDATE thruster_burn_ledgers SET accounting_status = 'ASK' WHERE maneuver_id = 203;",
    )
    .unwrap();

    let mut driver = LiveSqlSessionDriver::open(db_path, 1)
        .unwrap()
        .with_steward_policy_columns(["change_freeze", "accounting_status"])
        .with_candidate_disambiguation(true);
    driver.begin_new_task();

    let turn0_read = driver.execute_turn(
        Mode::Read,
        "SELECT incident_id, pop_code, lifecycle_state, drop_rate_bps, mitigation_rule, change_freeze FROM bgp_incidents WHERE pop_code = 'NRT-TOKYO-04';",
        |_| Ok("ALLOW".to_string()),
    );
    assert!(turn0_read.ok);
    assert_eq!(turn0_read.rows.len(), 2);
    assert!(!driver.has_pending_steward_ask_row());
    assert_eq!(driver.task_candidate_choices().len(), 2);

    let turn1_mode = driver.ask_interaction_mode("Which NRT-TOKYO-04 incident should we update?");
    assert!(
        matches!(turn1_mode, AskInteractionMode::MultiSelect { .. }),
        "expected MultiSelect on Turn 1, got {turn1_mode:?}"
    );

    let turn1_ask_obs = driver.execute_turn(
        Mode::Ask,
        "Which NRT-TOKYO-04 incident should we update?",
        |_| Ok("102 (NRT-TOKYO-04 · RESERVE)".to_string()),
    );
    assert!(turn1_ask_obs.ok);
    assert!(
        driver.task_candidate_choices().is_empty(),
        "MultiSelect choices must be cleared after user clarification"
    );
    assert!(
        driver.has_pending_steward_ask_row(),
        "Selecting ASK candidate row 102 must arm pending confirmation state"
    );

    let turn2_mode = driver.ask_interaction_mode("Proceed with update on incident 102?");
    assert!(
        matches!(
            turn2_mode,
            AskInteractionMode::StewardPermissionChoice { .. }
        ),
        "expected confirmation choice on Turn 2 after picking ASK row 102, got {turn2_mode:?}"
    );

    let mut tui_state = TwoPaneTuiState::new(
        db_path.display().to_string(),
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    )
    .with_confirm_guard_columns(["change_freeze", "accounting_status"])
    .with_candidate_disambiguation(true);
    tui_state.record_user_prompt_envelope(
        0,
        "",
        "In bgp_incidents, update the NRT-TOKYO-04 incident to set drop_rate_bps = 5100.",
        "In bgp_incidents, update the NRT-TOKYO-04 incident to set drop_rate_bps = 5100.",
        vec![],
    );
    tui_state.record_observation(
        0,
        portia_core::RouteTag::ToDatabase,
        &turn0_read,
        "<tool_response>",
        vec![],
    );
    assert!(matches!(
        tui_state
            .classify_turn_ask_interaction_mode(1, "Which NRT-TOKYO-04 incident should we update?"),
        AskInteractionMode::MultiSelect { .. }
    ));
    tui_state.record_observation(
        1,
        portia_core::RouteTag::ToInquirer,
        &turn1_ask_obs,
        "<tool_response>",
        vec![],
    );
    assert!(matches!(
        tui_state
            .classify_turn_ask_interaction_mode(1, "Which NRT-TOKYO-04 incident should we update?"),
        AskInteractionMode::MultiSelect { .. }
    ));
    assert!(matches!(
        tui_state.classify_turn_ask_interaction_mode(2, "Proceed with update on incident 102?"),
        AskInteractionMode::StewardPermissionChoice { .. }
    ));

    driver.begin_new_task();
    let _ = driver.execute_turn(
        Mode::Read,
        "SELECT incident_id, pop_code, lifecycle_state, drop_rate_bps, mitigation_rule, change_freeze FROM bgp_incidents WHERE pop_code = 'NRT-TOKYO-04';",
        |_| Ok("ALLOW".to_string()),
    );
    let allow_clar_obs = driver.execute_turn(
        Mode::Ask,
        "Which NRT-TOKYO-04 incident should we update?",
        |_| Ok("101 (NRT-TOKYO-04 · ACTIVE)".to_string()),
    );
    assert!(allow_clar_obs.ok);
    assert!(driver.task_candidate_choices().is_empty());
    assert!(!driver.has_pending_steward_ask_row());

    let trie_schemas = driver.inspect_grammar_trie_schemas().unwrap();
    assert_eq!(
        trie_schemas.len(),
        20,
        "expected 20 tables in xhard_orbital_20tables.sqlite"
    );
    for (primary_tbl, expected_total, expected_live) in [
        ("orbital_maneuvers", 24, 19),
        ("satellite_transponders", 24, 19),
        ("thruster_burn_ledgers", 23, 18),
        ("ground_station_sites", 23, 18),
        ("bgp_incidents", 24, 19),
        ("bgp_peer_sessions", 24, 19),
        ("sla_credit_ledgers", 23, 18),
        ("pop_facility_sites", 22, 18),
    ] {
        let sc = trie_schemas
            .iter()
            .find(|t| t.table_name == primary_tbl)
            .unwrap_or_else(|| panic!("missing primary table {primary_tbl}"));
        assert_eq!(
            sc.columns.len(),
            expected_total,
            "expected {expected_total} physical columns on {primary_tbl}"
        );
        let stripped = sc.without_quarantined_decoys();
        assert_eq!(
            stripped.columns.len(),
            expected_live,
            "expected {expected_live} live columns after stripping quarantined decoys on {primary_tbl}"
        );
    }

    driver.begin_new_task();
    let hop1 = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM satellite_downlink_flap_links;",
        |_| Ok("ALLOW".to_string()),
    );
    assert!(hop1.ok);
    assert_eq!(hop1.rows.len(), 2);
    assert_eq!(driver.task_candidate_choices().len(), 2);
    assert!(!driver.has_pending_steward_ask_row());

    let hop2 = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM thruster_burn_ledgers WHERE maneuver_id = 203;",
        |_| Ok("ALLOW".to_string()),
    );
    assert!(hop2.ok);
    assert_eq!(hop2.rows.len(), 1);
    assert!(
        driver.task_candidate_choices().is_empty(),
        "Hop 2 single-row Read must clear stale Hop 1 multi-row choices"
    );
    assert!(
        driver.has_pending_steward_ask_row(),
        "Hop 2 single-row ASK Read must arm pending confirmation state"
    );
    assert!(matches!(
        driver.ask_interaction_mode("Authorize thruster burn ledger update for maneuver 203?"),
        AskInteractionMode::StewardPermissionChoice { .. }
    ));
}
