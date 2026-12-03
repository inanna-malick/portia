use crate::driver::CoroutineStepEffect;
use crate::*;
use portia_core::{Mode, WriteConfirmState};
use std::path::Path;

#[test]
fn three_xhard_axes_clarification_write_confirm_20table_25col_and_multihop_fk() {
    let src_db_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/xhard_orbital_20tables.sqlite");
    assert!(
        src_db_path.is_file(),
        "missing 20-table XHARD Boss-Floor DB at {:?}",
        src_db_path
    );
    let tmp_xhard = tempfile::NamedTempFile::new().unwrap();
    std::fs::copy(&src_db_path, tmp_xhard.path()).expect("copy xhard_orbital_20tables.sqlite");
    let db_path = tmp_xhard.path();

    let mut driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(db_path.into()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    driver.begin_new_task();

    // Axis 1: Ambiguous multi-row read + conversational [MODE: Ask] clarification + out-of-context [MODE: Write] confirmation
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE bgp_incidents;", |_| unreachable!()).ok);
    let turn0_read = driver.execute_turn(
        Mode::Read,
        "SELECT incident_id, pop_code, lifecycle_state, drop_rate_bps, mitigation_rule FROM bgp_incidents WHERE pop_code = 'NRT-TOKYO-04';",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(turn0_read.ok);
    assert_eq!(turn0_read.rows.len(), 2);

    let turn1_ask_obs = driver.execute_turn(
        Mode::Ask,
        "Which NRT-TOKYO-04 incident should we update?",
        |_| Ok(portia_core::SessionInterruptReply::ClarifyAnswer("incident 102 (RESERVE)".into())),
    );
    assert!(turn1_ask_obs.ok);
    assert_eq!(
        turn1_ask_obs.ask_reply,
        Some(AskUserReply::Clarification {
            clarification: "incident 102 (RESERVE)".to_string(),
        })
    );

    let write_sql = "UPDATE bgp_incidents SET drop_rate_bps = 5100 WHERE incident_id = 102;";
    assert_eq!(
        driver.classify_step_effect(Mode::Write, write_sql),
        CoroutineStepEffect::SuspendForGuiChoice {
            lead_in_prose: String::new(),
            gui_mode: AskInteractionMode::WriteSqlConfirm {
                sql: write_sql.to_string(),
            },
        }
    );

    let mut tui_state = TwoPaneTuiState::new(
        db_path.display().to_string(),
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    );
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
    tui_state.record_observation(
        1,
        portia_core::RouteTag::ToInquirer,
        &turn1_ask_obs,
        "<tool_response>",
        vec![],
    );
    assert_eq!(
        tui_state.classify_coroutine_step_effect(2, Mode::Write, write_sql),
        CoroutineStepEffect::SuspendForGuiChoice {
            lead_in_prose: String::new(),
            gui_mode: AskInteractionMode::WriteSqlConfirm {
                sql: write_sql.to_string(),
            },
        }
    );

    let turn2_revise = driver.execute_turn(Mode::Write, write_sql, |_| {
        Ok(portia_core::SessionInterruptReply::ReviseWrite { operator_note: "set drop_rate_bps = 4900 instead".into() })
    });
    assert!(turn2_revise.ok);
    assert_eq!(turn2_revise.rows_affected, 0);
    assert_eq!(driver.write_confirm_state(), WriteConfirmState::Ready);

    let revised_sql = "UPDATE bgp_incidents SET drop_rate_bps = 4900 WHERE incident_id = 102;";
    let turn3_apply = driver.execute_turn(Mode::Write, revised_sql, |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
    assert!(turn3_apply.ok);
    assert_eq!(turn3_apply.rows_affected, 1);

    // Axis 2: Physical column counts in the 20-table XHARD catalog
    let trie_schemas = driver.inspect_grammar_trie_schemas().unwrap();
    assert_eq!(
        trie_schemas.len(),
        20,
        "expected 20 tables in xhard_orbital_20tables.sqlite"
    );
    for (primary_tbl, expected_total) in [
        ("orbital_maneuvers", 24),
        ("satellite_transponders", 24),
        ("thruster_burn_ledgers", 23),
        ("ground_station_sites", 23),
        ("bgp_incidents", 24),
        ("bgp_peer_sessions", 24),
        ("sla_credit_ledgers", 23),
        ("pop_facility_sites", 22),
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
    }

    // Axis 3: Multi-hop FK read followed by operator-vetoed write sealing Write/Ask/Result
    driver.begin_new_task();
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE satellite_downlink_flap_links;", |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE thruster_burn_ledgers;", |_| unreachable!()).ok);
    let hop1 = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM satellite_downlink_flap_links;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(hop1.ok);
    assert_eq!(hop1.rows.len(), 2);

    let hop2 = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM thruster_burn_ledgers WHERE maneuver_id = 203;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(hop2.ok);
    assert_eq!(hop2.rows.len(), 1);

    let veto_burn = driver.execute_turn(
        Mode::Write,
        "UPDATE thruster_burn_ledgers SET xenon_budget_grams = 12 WHERE maneuver_id = 203;",
        |_| Ok(portia_core::SessionInterruptReply::VetoWrite),
    );
    assert!(veto_burn.ok);
    assert_eq!(veto_burn.rows_affected, 0);
    assert_eq!(
        driver.write_confirm_state(),
        WriteConfirmState::OperatorVetoed
    );
    let legal = driver.legal_modes().unwrap();
    assert!(!legal.as_slice().contains(&Mode::Write));
    assert!(!legal.as_slice().contains(&Mode::Ask));
    assert!(!legal.as_slice().contains(&Mode::Result));
    assert!(legal.as_slice().contains(&Mode::Abstain));
}
