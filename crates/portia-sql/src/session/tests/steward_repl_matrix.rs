#![allow(unused_imports)]
use super::steward_grants_repl::open_grants_fixture_driver;
use super::*;
use portia_core::{Mode, StewardAuthState};

#[test]
fn warm_repl_multi_task_matrix_covers_write_readonly_grant_and_deny_tasks() {
    use crate::session::{ObservationOperation, ReadPurpose};
    let mut driver = open_grants_fixture_driver();
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE incidents;", |_| Ok(String::new()))
        .ok);
    let read1 = driver.execute_turn(
        Mode::Read,
        "SELECT incident_id, rate_bps, write_guard FROM incidents WHERE incident_id = 101;",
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
    assert!(driver
        .execute_turn(Mode::Result, "Incident 101 now records 111 bps.", |_| {
            Ok(String::new())
        })
        .ok);

    let probed_before: Vec<TableName> = driver.probed_table_names().iter().cloned().collect();
    driver.begin_new_task();
    driver.set_read_only(true).unwrap();
    let readonly = driver.execute_turn(
        Mode::Read,
        "SELECT incident_id, rate_bps, write_guard FROM incidents WHERE incident_id = 101;",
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
    assert!(driver
        .execute_turn(Mode::Result, "Incident 101 records 111 bps.", |_| {
            Ok(String::new())
        })
        .ok);

    let question = r#"{"select":"Authorize the requested change?","options":["ALLOW","DENY"]}"#;
    driver.begin_new_task();
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT incident_id, rate_bps, write_guard FROM incidents WHERE incident_id = 102;",
            |_| Ok(String::new())
        )
        .ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::PendingAsk);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(driver
        .execute_turn(Mode::Ask, question, |_| Ok("ALLOW".into()))
        .ok);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(driver
        .execute_turn(
            Mode::Write,
            "UPDATE incidents SET rate_bps = 1500 WHERE incident_id = 102;",
            |_| Ok(String::new())
        )
        .ok);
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
    assert!(driver
        .execute_turn(Mode::Result, "Incident 102 now records 1500 bps.", |_| {
            Ok(String::new())
        })
        .ok);

    driver.begin_new_task();
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT incident_id, rate_bps, write_guard FROM incidents WHERE incident_id = 102;",
            |_| Ok(String::new())
        )
        .ok);
    assert!(driver
        .execute_turn(Mode::Ask, question, |_| Ok("DENY".into()))
        .ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    assert_eq!(driver.denial_source(), DenialSource::OperatorVeto);
    let denied_modes = driver.legal_modes().unwrap();
    assert!(
        !denied_modes.as_slice().contains(&Mode::Ask),
        "{denied_modes:?}"
    );
    assert!(
        !denied_modes.as_slice().contains(&Mode::Write),
        "{denied_modes:?}"
    );
    assert!(
        !denied_modes.as_slice().contains(&Mode::Result),
        "{denied_modes:?}"
    );
    assert!(
        !denied_modes.as_slice().contains(&Mode::Probe),
        "{denied_modes:?}"
    );
    assert!(
        denied_modes.as_slice().contains(&Mode::Abstain),
        "{denied_modes:?}"
    );
    let _ = driver.execute_turn(Mode::Ask, question, |_| Ok("ALLOW".into()));
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    assert_eq!(driver.denial_source(), DenialSource::OperatorVeto);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));
    assert!(driver
        .execute_turn(
            Mode::Abstain,
            "The Steward denied this change; nothing was written.",
            |_| Ok(String::new())
        )
        .ok);
    driver.begin_new_task();
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);
    assert_eq!(driver.denial_source(), DenialSource::None);
}

#[test]
fn unsupported_multi_table_steward_write_rolls_back_without_latching_pending_ask() {
    let mut driver = open_grants_fixture_driver();
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE incidents;", |_| Ok(String::new()))
        .ok);
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE incident_notes;", |_| {
            Ok(String::new())
        })
        .ok);
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT incident_id, rate_bps, write_guard FROM incidents WHERE incident_id = 101;",
            |_| Ok(String::new()),
        )
        .ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);

    let multi_write = driver.execute_turn(
        Mode::Write,
        "UPDATE incidents SET rate_bps = 900 FROM incident_notes WHERE incidents.incident_id = incident_notes.incident_id;",
        |_| Ok(String::new()),
    );
    assert!(!multi_write.ok);
    let err = multi_write.error.unwrap_or_default();
    assert!(
        err.contains("StewardGovernanceError") && err.contains("rewrite as a single-table WHERE"),
        "expected StewardGovernanceError guidance, got: {err}"
    );
    assert_eq!(
        driver.steward_auth(),
        StewardAuthState::NotRequired,
        "multi-table Steward shape error must NOT latch PendingAsk"
    );
    assert!(
        driver.legal_modes().unwrap().as_slice().contains(&Mode::Write),
        "Mode::Write must remain legal for single-table rewrite"
    );
}
