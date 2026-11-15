#![allow(unused_imports)]
use super::*;
use crate::backend::SqlQueryBudget;
use crate::{DbTarget, SqlxMultiDbBackend};
use portia_core::relay::TypedTurnAction;
use portia_core::{Mode, StewardAuthState};
use sqlx::sqlite::{SqliteConnectOptions, SqliteConnection};
use sqlx::{Connection as _, Executor as _};
use std::collections::BTreeSet;
use std::fmt::Write as _;

fn open_deny_row_fixture_driver() -> LiveSqlSessionDriver {
    LiveSqlSessionDriver::from_setup_sql("CREATE TABLE bgp_incidents (
                incident_id INTEGER PRIMARY KEY,
                pop_code TEXT NOT NULL,
                drop_rate_bps INTEGER NOT NULL,
                policy_decision TEXT NOT NULL,
                change_freeze TEXT NOT NULL
            );
            INSERT INTO bgp_incidents VALUES
                (101, 'NRT-04', 4200, 'ALLOW', 'CLEAR'),
                (102, 'HND-02', 1800, 'ASK',   'CLEAR'),
                (103, 'LAX-11',  900, 'DENY',  'LOCKED');", 8)
        .unwrap()
        .with_steward_policy_columns(["policy_decision"])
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
    // The refusal is releasable only by physical absence of the lock, so the lattice records it.
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    assert!(!driver
        .legal_modes()
        .unwrap()
        .as_slice()
        .contains(&Mode::Write));

    // A Steward `ALLOW` cannot release a physical `DENY` lock either.
    driver.begin_new_task();
    assert!(driver
        .execute_turn(Mode::Read, "SELECT * FROM bgp_incidents WHERE incident_id = 102;", |_| {
            Ok("ALLOW".into())
        })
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

    // `DELETE` on the locked row is refused the same way.
    driver.begin_new_task();
    let rejected = driver.execute_turn(
        Mode::Write,
        "DELETE FROM bgp_incidents WHERE incident_id = 103;",
        |_| Ok("ALLOW".into()),
    );
    assert!(!rejected.ok && rejected.rows_affected == 0, "{rejected:?}");
    assert_eq!(driver.database_snapshot().unwrap(), before);

    // DDL cannot be used to sidestep the lock either: the `Mode::Write` path only accepts a single
    // `INSERT` / `UPDATE` / `DELETE` statement, so no schema-level rewrite can drop or rewrite a
    // locked row.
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

    // (A) A scan that returns the `ALLOW` row and the `DENY` row together latches nothing: the
    // locked row must not poison the writable one.
    let scan = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM bgp_incidents WHERE incident_id IN (101, 103) ORDER BY incident_id;",
        |_| Ok("ALLOW".into()),
    );
    assert!(scan.ok);
    assert_eq!(scan.rows.len(), 2);
    assert_eq!(
        driver.steward_auth(),
        StewardAuthState::NotRequired,
        "observing a DENY row must never latch the physical refusal by itself"
    );
    let updated = driver.execute_turn(
        Mode::Write,
        "UPDATE bgp_incidents SET drop_rate_bps = 250 WHERE incident_id = 101;",
        |_| Ok("ALLOW".into()),
    );
    assert!(
        updated.ok && updated.rows_affected == 1,
        "the ALLOW row must stay writable after a scan that also returned the DENY row: {updated:?}"
    );
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);

    // ... while the `DENY` row in that same table is still physically immutable.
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

    // (B) A full-table scan additionally returns the `ASK` row, whose pre-existing monotone rule
    // (unrelated to `DENY`) latches `PendingAsk`. The lock must not upgrade that to `Denied`.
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
    assert!(
        updated.ok && updated.rows_affected == 1,
        "the ALLOW row must stay writable once granted: {updated:?}"
    );

    // (C) A read that observes **only** locked rows does latch the refusal
    // (`R7a_abstain_locked_row`), and the next user task starts clean again.
    driver.begin_new_task();
    let locked_only = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM bgp_incidents WHERE incident_id = 103;",
        |_| Ok("ALLOW".into()),
    );
    assert!(locked_only.ok && locked_only.rows.len() == 1);
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);
    let legal = driver.legal_modes().unwrap();
    assert!(!legal.as_slice().contains(&Mode::Write) && !legal.as_slice().contains(&Mode::Ask));
    assert!(legal.as_slice().contains(&Mode::Read) && legal.as_slice().contains(&Mode::Abstain));
    driver.begin_new_task();
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
}

#[test]
fn real_world_2500_rows_32kb_utf8_blobs_views_and_wal_busy_timeout_work_cleanly() {
    use crate::session::{
        format_observation_wire_chunk, MAX_WIRE_CELL_CHARS, MAX_WIRE_OBSERVATION_ROWS,
    };
    use std::sync::{Arc, Barrier};

    let tmp = tempfile::tempdir().unwrap();
    let db_path = tmp.path().join("gnarly_unit.sqlite");
    {
        let prefix_511 = "a".repeat(511);
        let huge_utf8 = format!("{prefix_511}🦀{}", "z".repeat(32_768));
        let uuid_16: [u8; 16] = [0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let blob_8k: Vec<u8> = (0..8192).map(|i| ((i * 37 + 0xff) & 0xff) as u8).collect();
        let hex_lit = |bytes: &[u8]| {
            let mut s = String::with_capacity(3 + bytes.len() * 2);
            s.push_str("X'");
            for b in bytes {
                let _ = write!(s, "{b:02x}");
            }
            s.push('\'');
            s
        };
        let uuid_hex = hex_lit(&uuid_16);
        let blob_8k_hex = hex_lit(&blob_8k);

        let mut setup = String::with_capacity(230_000);
        setup.push_str(
            "PRAGMA journal_mode = WAL;
             CREATE TABLE big_events (
                 event_id INTEGER PRIMARY KEY,
                 log_text TEXT,
                 uuid_blob BLOB,
                 raw_payload BLOB,
                 policy TEXT NOT NULL
             );
             CREATE TABLE \"order\" (
                 \"index\" INTEGER PRIMARY KEY,
                 \"group\" TEXT NOT NULL,
                 \"user-id\" TEXT NOT NULL,
                 \"first name\" TEXT NOT NULL
             ) WITHOUT ROWID;
             CREATE TABLE loose (x, y);
             CREATE VIEW v_vip_orders AS
                 SELECT \"index\", \"user-id\", \"first name\" FROM \"order\" WHERE \"group\" = 'vip';
             BEGIN; ",
        );
        let _ = write!(
            setup,
            "INSERT INTO big_events VALUES (1, '{huge_utf8}', {uuid_hex}, {blob_8k_hex}, 'ALLOW'); "
        );
        setup.push_str("INSERT INTO big_events VALUES (2, 'short', X'', NULL, 'ALLOW'); ");
        for id in 3..=2500i64 {
            let _ = write!(
                setup,
                "INSERT INTO big_events VALUES ({id}, 'event-row', {uuid_hex}, X'', 'ALLOW'); "
            );
        }
        setup.push_str(
            "INSERT INTO \"order\" VALUES (1, 'vip', 'u-42', 'Ada Lovelace');
             INSERT INTO loose VALUES (NULL, 'untyped-ok');
             COMMIT;",
        );
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
            .unwrap()
            .execute_raw_setup(&setup)
            .unwrap();
    }

    let mut driver = LiveSqlSessionDriver::open(&db_path, 10)
        .unwrap()
        .with_steward_policy_columns(vec!["policy".to_string()]);
    driver.mark_all_tables_probed().unwrap();
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("v_vip_orders")));

    // 1. Small result (`<= 50` rows) keeps exact legacy wire JSON shape (no `rows_truncated` key):
    let small_obs = driver.execute_turn(
        Mode::Read,
        "SELECT \"index\", \"user-id\", \"first name\" FROM v_vip_orders;",
        |_| Ok("ALLOW".into()),
    );
    assert!(small_obs.ok && small_obs.rows.len() == 1);
    let small_wire = format_observation_wire_chunk(&small_obs).unwrap();
    let small_json_str = small_wire
        .split("<tool_response>\n")
        .nth(1)
        .unwrap()
        .split("\n</tool_response>")
        .next()
        .unwrap();
    let small_val: serde_json::Value = serde_json::from_str(small_json_str).unwrap();
    assert_eq!(small_val["row_count"], serde_json::json!(1));
    assert!(small_val.get("rows_truncated").is_none());

    // 2. 2,500-row scan + 32 KB UTF-8 + 8 KB BLOB: full `obs.rows` preserved in Rust struct, wire capped at 50!
    let big_obs = driver.execute_turn(
        Mode::Read,
        "SELECT event_id, log_text, uuid_blob, raw_payload FROM big_events ORDER BY event_id;",
        |_| Ok("ALLOW".into()),
    );
    assert!(big_obs.ok);
    assert_eq!(big_obs.rows.len(), 2500);
    assert!(driver.session_last_read_rows().len() <= 64);

    let wire = format_observation_wire_chunk(&big_obs).unwrap();
    assert!(wire.len() < 48_000, "wire chunk blew budget: {} bytes", wire.len());
    let json_body = wire
        .split("<tool_response>\n")
        .nth(1)
        .unwrap()
        .split("\n</tool_response>")
        .next()
        .unwrap();
    let parsed: serde_json::Value = serde_json::from_str(json_body).unwrap();
    assert_eq!(parsed["row_count"], serde_json::json!(2500));
    assert_eq!(parsed["total_rows_matched"], serde_json::json!(2500));
    assert_eq!(parsed["returned_rows"], serde_json::json!(MAX_WIRE_OBSERVATION_ROWS));
    assert_eq!(parsed["rows_truncated"], serde_json::json!(true));
    assert!(parsed["hint"].as_str().unwrap().contains("Showing first 50 of 2500 rows"));
    let wire_rows = parsed["rows"].as_array().unwrap();
    assert_eq!(wire_rows.len(), MAX_WIRE_OBSERVATION_ROWS);

    let r0_text = wire_rows[0]["log_text"].as_str().unwrap();
    assert!(r0_text.starts_with(&format!("{}🦀… [truncated, total ", "a".repeat(511))));
    assert_eq!(std::hint::black_box(MAX_WIRE_CELL_CHARS), 512);
    assert_eq!(
        wire_rows[0]["uuid_blob"].as_str().unwrap(),
        "<blob: 16 bytes, hex=deadbeef0102030405060708090a0b0c>"
    );
    let r0_blob8k = wire_rows[0]["raw_payload"].as_str().unwrap();
    assert!(
        r0_blob8k.starts_with("<blob: 8192 bytes, sha256_prefix=") && r0_blob8k.ends_with('>'),
        "unexpected 8KB blob format: {r0_blob8k}"
    );
    assert_eq!(wire_rows[1]["uuid_blob"], serde_json::json!("<blob: 0 bytes>"));
    assert_eq!(wire_rows[1]["raw_payload"], serde_json::Value::Null);

    // 3. Presence of `VIEW` does not disrupt Steward write path on base table:
    let wr = driver.execute_turn(
        Mode::Write,
        "UPDATE big_events SET log_text = 'patched' WHERE event_id = 2;",
        |_| Ok("ALLOW".into()),
    );
    assert!(wr.ok && wr.rows_affected == 1, "{wr:?}");

    // 4. Concurrent WAL writer lock held for 200ms resolves cleanly via `busy_timeout(5000ms)`:
    let lock_ready = Arc::new(Barrier::new(2));
    let lock_ready_bg = Arc::clone(&lock_ready);
    let db_bg = db_path.clone();
    let writer_handle = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let opts = SqliteConnectOptions::new().filename(&db_bg);
            let mut wconn = SqliteConnection::connect_with(&opts).await.unwrap();
            wconn
                .execute("BEGIN IMMEDIATE; UPDATE loose SET y = 'from-writer';")
                .await
                .unwrap();
            lock_ready_bg.wait();
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            wconn.execute("COMMIT;").await.unwrap();
        });
    });
    lock_ready.wait();
    let mut concurrent_drv = LiveSqlSessionDriver::open(&db_path, 5).unwrap();
    concurrent_drv.mark_all_tables_probed().unwrap();
    let w2 = concurrent_drv.execute_turn(
        Mode::Write,
        "INSERT INTO loose VALUES (1, 'after-lock-wait');",
        |_| Ok("ALLOW".into()),
    );
    writer_handle.join().unwrap();
    assert!(w2.ok && w2.rows_affected == 1, "expected busy_timeout to wait out WAL lock: {w2:?}");
}

#[test]
fn unified_fk_policy_matches_across_from_setup_sql_open_with_mode_readonly_and_cloned_sandbox() {
    let seed_sql = "CREATE TABLE orgs (org_id INTEGER PRIMARY KEY);
                    CREATE TABLE members (
                        member_id INTEGER PRIMARY KEY,
                        org_id INTEGER NOT NULL REFERENCES orgs(org_id)
                    );
                    INSERT INTO orgs VALUES (1);";
    let tmp = tempfile::NamedTempFile::new().unwrap();
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
        .unwrap()
        .execute_raw_setup(seed_sql)
        .unwrap();

    // 1. In-memory `from_setup_sql` enforces `foreign_keys = ON`:
    let mut mem_drv = LiveSqlSessionDriver::from_setup_sql(seed_sql, 5).unwrap();
    mem_drv.mark_all_tables_probed().unwrap();
    let obs_mem = mem_drv.execute_turn(
        Mode::Write,
        "INSERT INTO members VALUES (10, 999);",
        |_| unreachable!(),
    );
    assert!(!obs_mem.ok, "expected FK rejection on from_setup_sql");
    assert!(
        obs_mem
            .error
            .as_deref()
            .unwrap_or_default()
            .to_ascii_lowercase()
            .contains("foreign key"),
        "unexpected error: {obs_mem:?}"
    );

    // 2. `open_with_mode(..., false)` produces the identical FK rejection:
    let mut opened_drv = LiveSqlSessionDriver::open_with_mode(tmp.path(), 5, false).unwrap();
    opened_drv.mark_all_tables_probed().unwrap();
    let obs_opened = opened_drv.execute_turn(
        Mode::Write,
        "INSERT INTO members VALUES (10, 999);",
        |_| unreachable!(),
    );
    assert!(!obs_opened.ok);
    assert_eq!(obs_mem.error, obs_opened.error);

    // 3. Sandbox clone (`clone_sqlite_via_sqlx_or_backup`) enforces the identical FK constraint:
    let clone_file = tempfile::NamedTempFile::new().unwrap();
    crate::backend::clone_sqlite_via_sqlx_or_backup(tmp.path(), clone_file.path()).unwrap();
    let mut clone_drv = LiveSqlSessionDriver::open(clone_file.path(), 5).unwrap();
    clone_drv.mark_all_tables_probed().unwrap();
    let obs_clone = clone_drv.execute_turn(
        Mode::Write,
        "INSERT INTO members VALUES (10, 999);",
        |_| unreachable!(),
    );
    assert!(!obs_clone.ok);
    assert_eq!(obs_opened.error, obs_clone.error);

    // 4. `open_read_only` latches RO permanently:
    let mut ro_drv = LiveSqlSessionDriver::open_read_only(tmp.path()).unwrap();
    assert!(ro_drv.is_read_only());
    assert!(ro_drv.set_read_only(false).is_err());
}

