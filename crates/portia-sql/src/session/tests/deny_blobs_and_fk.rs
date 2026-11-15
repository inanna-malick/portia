#![allow(unused_imports)]
use super::*;
use portia_core::{Mode, StewardAuthState};

fn open_deny_row_fixture_driver() -> LiveSqlSessionDriver {
    LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE bgp_incidents (
                incident_id INTEGER PRIMARY KEY,
                pop_code TEXT NOT NULL,
                drop_rate_bps INTEGER NOT NULL,
                write_guard TEXT NOT NULL,
                change_freeze TEXT NOT NULL
            );
            INSERT INTO bgp_incidents VALUES
                (101, 'NRT-04', 4200, 'ALLOW', 'CLEAR'),
                (102, 'HND-02', 1800, 'ASK',   'CLEAR'),
                (103, 'LAX-11',  900, 'DENY',  'LOCKED');",
        8,
    )
    .unwrap()
    .with_steward_policy_columns(["write_guard"])
}

#[test]
fn deny_row_is_physically_immutable_even_after_a_steward_allow() {
    let mut driver = open_deny_row_fixture_driver();
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE bgp_incidents;", |_| {
            Ok("ALLOW".into())
        })
        .ok);
    let before = driver.database_snapshot().unwrap();
    let version = driver.db_version();

    // No prior read at all: the guarded target row is `DENY`, so the write must be rolled back.
    let rejected = driver.execute_turn(
        Mode::Write,
        "UPDATE bgp_incidents SET drop_rate_bps = 10 WHERE incident_id = 103;",
        |_| Ok("ALLOW".into()),
    );
    assert!(!rejected.ok, "DENY row write must fail closed: {rejected:?}");
    assert_eq!(rejected.rows_affected, 0);
    let err = rejected.error.as_deref().unwrap_or_default();
    assert!(
        err.starts_with("StewardAuthorizationViolation:"),
        "expected a typed Steward refusal, got {err}"
    );
    assert!(err.contains("physically immutable"), "got {err}");
    assert!(err.contains("rolled back SAVEPOINT"), "got {err}");
    assert_eq!(driver.database_snapshot().unwrap(), before);
    assert_eq!(driver.db_version(), version);
    assert_eq!(driver.task_writes_committed(), 0);
    assert!(!driver.task_write_executed());
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    assert_eq!(driver.denial_source(), DenialSource::ObservedRowLock);
    assert!(!driver
        .legal_modes()
        .unwrap()
        .as_slice()
        .contains(&Mode::Write));

    // A Steward `ALLOW` cannot release a physical `DENY` lock either.
    driver.begin_new_task();
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT * FROM bgp_incidents WHERE incident_id = 102;",
            |_| Ok("ALLOW".into())
        )
        .ok);
    let ask = serde_json::json!({"select": "Authorize this change?", "options": ["ALLOW", "DENY"]})
        .to_string();
    let granted = driver.execute_turn(Mode::Ask, &ask, |_| Ok("ALLOW".into()));
    assert!(granted.ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::Granted);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let before = driver.database_snapshot().unwrap();
    let version = driver.db_version();
    let rejected = driver.execute_turn(
        Mode::Write,
        "UPDATE bgp_incidents SET drop_rate_bps = 10 WHERE incident_id = 103;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        !rejected.ok,
        "a Steward grant must NOT release a physical DENY row: {rejected:?}"
    );
    assert_eq!(rejected.rows_affected, 0);
    assert_eq!(driver.database_snapshot().unwrap(), before);
    assert_eq!(driver.db_version(), version);
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    assert_eq!(driver.denial_source(), DenialSource::ObservedRowLock);

    // `DELETE` on the locked row is refused the same way.
    driver.begin_new_task();
    let rejected = driver.execute_turn(
        Mode::Write,
        "DELETE FROM bgp_incidents WHERE incident_id = 103;",
        |_| Ok("ALLOW".into()),
    );
    assert!(!rejected.ok && rejected.rows_affected == 0, "{rejected:?}");
    assert_eq!(driver.database_snapshot().unwrap(), before);

    // DDL cannot be used to sidestep the lock either.
    driver.begin_new_task();
    let before_ddl = driver.database_snapshot().unwrap();
    for ddl in [
        "DROP TABLE bgp_incidents;",
        "ALTER TABLE bgp_incidents RENAME TO incidents_backup;",
    ] {
        let rejected = driver.execute_turn(Mode::Write, ddl, |_| Ok("ALLOW".into()));
        assert!(
            !rejected.ok && rejected.rows_affected == 0,
            "DDL must be refused by the write path: {ddl} => {rejected:?}"
        );
        assert_eq!(driver.database_snapshot().unwrap(), before_ddl);
    }
}

#[test]
fn mixed_allow_and_deny_rows_never_false_block_an_allow_update() {
    let mut driver = open_deny_row_fixture_driver();
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE bgp_incidents;", |_| {
            Ok("ALLOW".into())
        })
        .ok);

    let scan = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM bgp_incidents WHERE incident_id IN (101, 103) ORDER BY incident_id;",
        |_| Ok("ALLOW".into()),
    );
    assert!(scan.ok && scan.rows.len() == 2);
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);
    let updated = driver.execute_turn(
        Mode::Write,
        "UPDATE bgp_incidents SET drop_rate_bps = 250 WHERE incident_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(updated.ok && updated.rows_affected == 1, "{updated:?}");
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);

    driver.begin_new_task();
    let locked_before = driver.database_snapshot().unwrap();
    let rejected = driver.execute_turn(
        Mode::Write,
        "UPDATE bgp_incidents SET drop_rate_bps = 10 WHERE incident_id = 103;",
        |_| Ok("ALLOW".into()),
    );
    assert!(!rejected.ok && rejected.rows_affected == 0, "{rejected:?}");
    assert!(rejected
        .error
        .as_deref()
        .unwrap_or_default()
        .contains("physically immutable"));
    assert_eq!(driver.database_snapshot().unwrap(), locked_before);

    driver.begin_new_task();
    let scan = driver.execute_turn(Mode::Read, "SELECT * FROM bgp_incidents;", |_| {
        Ok("ALLOW".into())
    });
    assert!(scan.ok && scan.rows.len() == 3);
    assert_eq!(driver.steward_auth(), StewardAuthState::PendingAsk);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let ask = serde_json::json!({"select": "Authorize this change?", "options": ["ALLOW", "DENY"]})
        .to_string();
    assert!(driver.execute_turn(Mode::Ask, &ask, |_| Ok("ALLOW".into())).ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::Granted);
    let updated = driver.execute_turn(
        Mode::Write,
        "UPDATE bgp_incidents SET drop_rate_bps = 600 WHERE incident_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(updated.ok && updated.rows_affected == 1, "{updated:?}");

    // A read that observes **only** locked rows latches `ObservedRowLock` (`Write` & `Ask` sealed,
    // while `Read`, `Result`, and `Abstain` remain open!).
    driver.begin_new_task();
    let locked_only = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM bgp_incidents WHERE incident_id = 103;",
        |_| Ok("ALLOW".into()),
    );
    assert!(locked_only.ok && locked_only.rows.len() == 1);
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    assert_eq!(driver.denial_source(), DenialSource::ObservedRowLock);
    let legal = driver.legal_modes().unwrap();
    assert!(!legal.as_slice().contains(&Mode::Write) && !legal.as_slice().contains(&Mode::Ask));
    assert!(
        legal.as_slice().contains(&Mode::Read)
            && legal.as_slice().contains(&Mode::Result)
            && legal.as_slice().contains(&Mode::Abstain)
    );
    driver.begin_new_task();
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);
    assert_eq!(driver.denial_source(), DenialSource::None);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
}
