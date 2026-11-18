#![allow(unused_imports)]
use super::*;
use portia_core::{Mode, WriteConfirmState};

fn open_incident_fixture_driver() -> LiveSqlSessionDriver {
    LiveSqlSessionDriver::from_setup_sql(
        "PRAGMA foreign_keys = ON;
         CREATE TABLE bgp_incidents (
             incident_id INTEGER PRIMARY KEY,
             pop_code TEXT NOT NULL,
             drop_rate_bps INTEGER NOT NULL CHECK (drop_rate_bps >= 0),
             change_freeze TEXT NOT NULL
         );
         CREATE TABLE bgp_mitigations (
             mitigation_id INTEGER PRIMARY KEY,
             incident_id INTEGER NOT NULL REFERENCES bgp_incidents(incident_id) ON DELETE RESTRICT,
             action_code TEXT NOT NULL
         );
         INSERT INTO bgp_incidents VALUES
             (101, 'NRT-04', 4200, 'CLEAR'),
             (102, 'HND-02', 1800, 'CLEAR'),
             (103, 'LAX-11',  900, 'LOCKED');
         INSERT INTO bgp_mitigations VALUES (1, 103, 'DRAIN_PEER');",
        8,
    )
    .unwrap()
}

#[test]
fn operator_veto_seals_write_ask_and_result_while_preserving_read_probe_and_abstain() {
    let mut driver = open_incident_fixture_driver();
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE bgp_incidents;", |_| unreachable!())
        .ok);
    let before = driver.database_snapshot().unwrap();
    let version = driver.db_version();

    // Operator Veto executes 0 SQL statements and latches WriteConfirmState::OperatorVetoed:
    let vetoed = driver.execute_turn(
        Mode::Write,
        "UPDATE bgp_incidents SET drop_rate_bps = 10 WHERE incident_id = 103;",
        |_| Ok(portia_core::SessionInterruptReply::VetoWrite),
    );
    assert!(vetoed.ok);
    assert_eq!(vetoed.rows_affected, 0);
    assert!(vetoed.has_ask_reply());
    assert_eq!(driver.database_snapshot().unwrap(), before);
    assert_eq!(driver.db_version(), version);
    assert_eq!(driver.task_writes_committed(), 0);
    assert!(!driver.task_write_executed());
    assert_eq!(
        driver.write_confirm_state(),
        WriteConfirmState::OperatorVetoed
    );

    // Legal modes after OperatorVetoed: Probe (bgp_mitigations still unprobed!), Read, Abstain.
    // Write, Ask, and Result are all sealed!
    let legal = driver.legal_modes().unwrap();
    assert_eq!(legal.as_slice(), &[Mode::Probe, Mode::Read, Mode::Abstain]);

    // Direct execution of Write, Ask, or Result fails closed while OperatorVetoed is latched:
    assert!(!driver
        .execute_turn(
            Mode::Write,
            "UPDATE bgp_incidents SET drop_rate_bps = 10 WHERE incident_id = 101;",
            |_| Ok(portia_core::SessionInterruptReply::ApproveWrite)
        )
        .ok);
    assert!(!driver
        .execute_turn(Mode::Ask, "Can we update 101 instead?", |_| Ok(portia_core::SessionInterruptReply::ClarifyAnswer("yes".into())))
        .ok);
    assert!(!driver
        .execute_turn(Mode::Result, "Done.", |_| unreachable!())
        .ok);

    // Probe, Read, and Abstain continue to succeed cleanly:
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE bgp_mitigations;", |_| unreachable!())
        .ok);
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT pop_code FROM bgp_incidents WHERE incident_id = 103;",
            |_| unreachable!()
        )
        .ok);
    assert!(driver
        .execute_turn(Mode::Abstain, "Operator vetoed requested write.", |_| {
            unreachable!()
        })
        .ok);

    // DDL is always refused by the write binder even after `begin_new_task`:
    driver.begin_new_task();
    assert_eq!(driver.write_confirm_state(), WriteConfirmState::Ready);
    for ddl in [
        "DROP TABLE bgp_incidents;",
        "ALTER TABLE bgp_incidents RENAME TO incidents_backup;",
    ] {
        let rejected = driver.execute_turn(Mode::Write, ddl, |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
        assert!(!rejected.ok && rejected.rows_affected == 0);
        assert_eq!(driver.database_snapshot().unwrap(), before);
    }
}

#[test]
fn on_delete_restrict_and_check_constraints_roll_back_savepoint_cleanly() {
    let mut driver = open_incident_fixture_driver();
    driver.mark_all_tables_probed().unwrap();
    let before = driver.database_snapshot().unwrap();

    // Deleting parent row 103 with ON DELETE RESTRICT child row rolls back SAVEPOINT:
    let fk_err = driver.execute_turn(
        Mode::Write,
        "DELETE FROM bgp_incidents WHERE incident_id = 103;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(!fk_err.ok && fk_err.rows_affected == 0);
    assert!(fk_err
        .error
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase()
        .contains("foreign key"));
    assert_eq!(driver.database_snapshot().unwrap(), before);
    assert_eq!(driver.write_confirm_state(), WriteConfirmState::Ready);

    // Violating CHECK (drop_rate_bps >= 0) also rolls back SAVEPOINT while keeping Write open:
    let chk_err = driver.execute_turn(
        Mode::Write,
        "UPDATE bgp_incidents SET drop_rate_bps = -5 WHERE incident_id = 101;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(!chk_err.ok && chk_err.rows_affected == 0);
    assert_eq!(driver.database_snapshot().unwrap(), before);

    // Valid write on incident 101 still commits cleanly:
    let ok_upd = driver.execute_turn(
        Mode::Write,
        "UPDATE bgp_incidents SET drop_rate_bps = 250 WHERE incident_id = 101;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(ok_upd.ok && ok_upd.rows_affected == 1);
}
