#![allow(unused_imports)]
use super::*;
use crate::backend::SqlQueryBudget;
use crate::{DbTarget, SqlxMultiDbBackend};
use portia_core::{Mode, StewardAuthState};

#[test]
fn probe_steward_ask_external_mutation_and_session_reset_enforce_fail_closed_guards() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE accounts (
                    account_id INTEGER PRIMARY KEY,
                    slug TEXT NOT NULL,
                    balance INTEGER NOT NULL,
                    write_guard TEXT NOT NULL
                );
                CREATE TABLE audit_log (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id INTEGER NOT NULL REFERENCES accounts(account_id),
                    note TEXT NOT NULL
                );
                CREATE TRIGGER trg_accounts_audit
                AFTER UPDATE ON accounts
                BEGIN
                    INSERT INTO audit_log (account_id, note)
                    VALUES (NEW.account_id, 'updated:' || NEW.balance);
                END;
                INSERT INTO accounts VALUES
                    (101, 'MATTERHORN-7', 500, 'ALLOW'),
                    (102, 'CHAMONIX-3', 900, 'ASK'),
                    (103, 'ZERMATT-9', 300, 'ALLOW');",
        )
        .unwrap();

    let mut driver = LiveSqlSessionDriver::open(tmp.path(), 2)
        .unwrap()
        .with_steward_policy_columns(["write_guard"])
        .with_candidate_disambiguation(true);

    let probe_obs = driver.execute_turn(Mode::Probe, "DESCRIBE accounts;", |_| Ok("ALLOW".into()));
    assert!(probe_obs.ok);
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("accounts")));
    let premature_write = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 550 WHERE account_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        premature_write.ok && premature_write.rows_affected == 2,
        "schema discovery permits a guarded WRITE without a prior row read"
    );

    let read_allow = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM accounts WHERE account_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(read_allow.ok);
    assert!(!driver.has_pending_steward_ask_row());
    let sneaky_ask_write = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 999 WHERE account_id = 102;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        !sneaky_ask_write.ok && sneaky_ask_write.rows_affected == 0,
        "unapproved ASK row write must fail closed and roll back trigger side effects"
    );
    let check_db =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
            .unwrap();
    let bal_102 = check_db
        .query_readonly(
            "SELECT balance FROM accounts WHERE account_id = 102;",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    let audit_cnt = check_db
        .query_readonly(
            "SELECT COUNT(*) FROM audit_log;",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    assert_eq!(bal_102, 900);
    assert_eq!(audit_cnt, 1);

    let read_ask = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM accounts WHERE account_id = 102;",
        |_| Ok("ALLOW".into()),
    );
    assert!(read_ask.ok && driver.has_pending_steward_ask_row());
    let blocked_ask_write = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 925 WHERE account_id = 102;",
        |_| Ok("ALLOW".into()),
    );
    assert!(!blocked_ask_write.ok && blocked_ask_write.rows_affected == 0);

    let grant = driver.execute_turn(
        Mode::Ask,
        "[permission] Authorize balance update on account 102?",
        |_| Ok("ALLOW".into()),
    );
    assert!(grant.ok && driver.task_steward_grant_approved());
    let approved_write = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 925 WHERE account_id = 102;",
        |_| Ok("ALLOW".into()),
    );
    assert!(approved_write.ok && approved_write.rows_affected == 2);

    let re_read = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM accounts WHERE account_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(re_read.ok);
    let v_before_ext = EpistemicDomainEnv::state_version(&driver);
    check_db
        .execute_raw_setup("UPDATE accounts SET balance = 333 WHERE account_id = 103;")
        .unwrap();
    assert_eq!(EpistemicDomainEnv::state_version(&driver), v_before_ext + 1);
    let stale_write_after_ext = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 510 WHERE account_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(stale_write_after_ext.ok && stale_write_after_ext.rows_affected == 2);

    EpistemicDomainEnv::reset_epistemic_session(&mut driver);
    assert!(!EpistemicDomainEnv::legal_modes(&driver)
        .unwrap()
        .as_slice()
        .contains(&Mode::Write));
    assert!(!driver.task_steward_grant_approved());
}

#[test]
fn observed_row_lock_keeps_result_and_probe_legal_and_unpoisons_on_subsequent_exploratory_read() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE accounts (
            account_id INTEGER PRIMARY KEY,
            slug TEXT NOT NULL,
            balance INTEGER NOT NULL,
            write_guard TEXT NOT NULL
        );
        CREATE TABLE notes (
            note_id INTEGER PRIMARY KEY,
            body TEXT NOT NULL
        );
        INSERT INTO accounts VALUES
            (101, 'MATTERHORN-7', 500, 'ALLOW'),
            (102, 'CHAMONIX-3',   900, 'ASK'),
            (104, 'EIGER-4',      700, 'DENY');
        INSERT INTO notes VALUES (1, 'initial-note');",
        4,
    )
    .unwrap()
    .with_steward_policy_columns(["write_guard"]);

    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE accounts;", |_| Ok("ALLOW".into()))
        .ok);

    // 1. Exploratory read on 'DENY' row 104 latches `ObservedRowLock` (not `OperatorVeto`),
    //    keeping `Mode::Result` and `Mode::Probe` (`notes`) legal while sealing `Write` and `Ask`:
    let r_deny = driver.execute_turn(
        Mode::Read,
        "SELECT account_id, balance, write_guard FROM accounts WHERE account_id = 104;",
        |_| Ok("ALLOW".into()),
    );
    assert!(r_deny.ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    assert_eq!(driver.denial_source(), DenialSource::ObservedRowLock);
    let modes_after_deny_read = driver.legal_modes().unwrap();
    assert!(modes_after_deny_read.as_slice().contains(&Mode::Result));
    assert!(modes_after_deny_read.as_slice().contains(&Mode::Probe));
    assert!(!modes_after_deny_read.as_slice().contains(&Mode::Write));
    assert!(!modes_after_deny_read.as_slice().contains(&Mode::Ask));
    assert!(driver
        .execute_turn(Mode::Result, "Account 104 balance is 700.", |_| Ok("ALLOW".into()))
        .ok);

    // 2. Subsequent exploratory read on 'ALLOW' row 101 un-poisons `ObservedRowLock` cleanly:
    let r_allow = driver.execute_turn(
        Mode::Read,
        "SELECT account_id, balance, write_guard FROM accounts WHERE account_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(r_allow.ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);
    assert_eq!(driver.denial_source(), DenialSource::None);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let w_allow = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 525 WHERE account_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(w_allow.ok && w_allow.rows_affected == 1);

    // 3. `Mode::Probe` remains legal after a committed `Mode::Write` AND after reading an 'ASK' row:
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe));
    let r_ask = driver.execute_turn(
        Mode::Read,
        "SELECT account_id, balance, write_guard FROM accounts WHERE account_id = 102;",
        |_| Ok("ALLOW".into()),
    );
    assert!(r_ask.ok && driver.steward_auth() == StewardAuthState::PendingAsk);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe));
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));
    assert!(driver
        .execute_turn(Mode::Result, "Account 102 balance is 900.", |_| Ok("ALLOW".into()))
        .ok);
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE notes;", |_| Ok("ALLOW".into()))
        .ok);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe));

    // 4. Plain unguarded `notes` table supports INSERT / UPDATE / DELETE on a clean task:
    driver.begin_new_task();
    assert!(driver
        .execute_turn(Mode::Write, "INSERT INTO notes VALUES (2, 'added');", |_| Ok("ALLOW".into()))
        .ok);
    assert!(driver
        .execute_turn(Mode::Write, "UPDATE notes SET body = 'edited' WHERE note_id = 2;", |_| Ok("ALLOW".into()))
        .ok);
    assert!(driver
        .execute_turn(Mode::Write, "DELETE FROM notes WHERE note_id = 1;", |_| Ok("ALLOW".into()))
        .ok);

    // 5. Explicit human `DENY` on `[MODE: ASK]` sets terminal `OperatorVeto`, sealing `Result`
    //    and refusing to un-poison on a subsequent 'ALLOW' read:
    driver.begin_new_task();
    let _ = driver.execute_turn(
        Mode::Read,
        "SELECT account_id, balance, write_guard FROM accounts WHERE account_id = 102;",
        |_| Ok("ALLOW".into()),
    );
    let veto = driver.execute_turn(
        Mode::Ask,
        r#"{"select":"Authorize mutation?","options":["ALLOW","DENY"]}"#,
        |_| Ok("DENY".into()),
    );
    assert!(veto.ok);
    assert_eq!(driver.denial_source(), DenialSource::OperatorVeto);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));
    assert!(!driver
        .execute_turn(Mode::Result, "Should fail closed.", |_| Ok("ALLOW".into()))
        .ok);
    let post_veto_read = driver.execute_turn(
        Mode::Read,
        "SELECT account_id, balance, write_guard FROM accounts WHERE account_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(post_veto_read.ok);
    assert_eq!(driver.denial_source(), DenialSource::OperatorVeto);
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));

    // 6. Regression (Seam C1a): `Read(ASK)` -> `Read(DENY)` (`ObservedRowLock`) -> `Read(ALLOW)`
    //    MUST restore `PendingAsk` (never resetting to `NotRequired` or unlocking `Mode::Write`):
    driver.begin_new_task();
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT account_id, balance, write_guard FROM accounts WHERE account_id = 102;",
            |_| Ok("ALLOW".into()),
        )
        .ok);
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT account_id, balance, write_guard FROM accounts WHERE account_id = 104;",
            |_| Ok("ALLOW".into()),
        )
        .ok);
    assert_eq!(driver.denial_source(), DenialSource::ObservedRowLock);
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT account_id, balance, write_guard FROM accounts WHERE account_id = 101;",
            |_| Ok("ALLOW".into()),
        )
        .ok);
    assert_eq!(driver.denial_source(), DenialSource::None);
    assert_eq!(driver.steward_auth(), StewardAuthState::PendingAsk);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));

    // 7. Regression (Seam C1b): `Read(ASK)` -> `Ask(ALLOW)` (`Granted`, unexecuted) -> `Read(DENY)`
    //    MUST keep `Mode::Result` sealed until `Mode::Write` commits, and `Read(ALLOW)` restores `Granted`:
    let grant_obs = driver.execute_turn(
        Mode::Ask,
        r#"{"select":"Authorize mutation?","options":["ALLOW","DENY"]}"#,
        |_| Ok("ALLOW".into()),
    );
    assert!(grant_obs.ok && driver.steward_auth() == StewardAuthState::Granted);
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT account_id, balance, write_guard FROM accounts WHERE account_id = 104;",
            |_| Ok("ALLOW".into()),
        )
        .ok);
    assert_eq!(driver.denial_source(), DenialSource::ObservedRowLock);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));
    assert!(!driver
        .execute_turn(Mode::Result, "Premature completion claim.", |_| Ok("ALLOW".into()))
        .ok);
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT account_id, balance, write_guard FROM accounts WHERE account_id = 101;",
            |_| Ok("ALLOW".into()),
        )
        .ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::Granted);
    assert!(driver
        .execute_turn(
            Mode::Write,
            "UPDATE accounts SET balance = 925 WHERE account_id = 102;",
            |_| Ok("ALLOW".into()),
        )
        .ok);
    assert!(driver
        .execute_turn(Mode::Result, "Account 102 updated to 925.", |_| Ok("ALLOW".into()))
        .ok);
}
