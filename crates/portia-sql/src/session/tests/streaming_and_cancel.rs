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

#[test]
fn streaming_execution_budget_stops_early_and_interrupt_handle_recovers_cleanly() {
    use super::sql_session::{SqlExecutionBudget, SqlExecutionLimitHit};

    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE seeds (id INTEGER PRIMARY KEY, payload TEXT NOT NULL);
         INSERT INTO seeds VALUES (1, 'alpha');", 10)
        .unwrap()
        .with_execution_budget(SqlExecutionBudget {
            max_materialized_rows: 120,
            max_materialized_bytes: 16 * 1024 * 1024,
            max_elapsed: std::time::Duration::from_secs(10),
        });
    driver.mark_all_tables_probed().unwrap();

    // 1. Streaming `max_materialized_rows = 120` halts immediately without scanning 5,000,000 rows:
    let obs_rows = driver.execute_turn(
        Mode::Read,
        "WITH RECURSIVE gen(x) AS (
            SELECT 1
            UNION ALL
            SELECT x + 1 FROM gen WHERE x < 5000000
         )
         SELECT gen.x, seeds.payload FROM gen JOIN seeds ON seeds.id = 1;",
        |_| unreachable!(),
    );
    assert!(obs_rows.ok, "{obs_rows:?}");
    assert_eq!(obs_rows.rows.len(), 120);
    assert_eq!(
        driver.last_execution_limit_hit(),
        Some(&SqlExecutionLimitHit::MaxRows { limit: 120 })
    );
    assert!(obs_rows
        .message
        .as_deref()
        .unwrap_or_default()
        .contains("max_materialized_rows=120"));

    // 2. Streaming `max_materialized_bytes = 512` halts cleanly on byte budget:
    driver.set_execution_budget(SqlExecutionBudget {
        max_materialized_rows: 10_000,
        max_materialized_bytes: 512,
        max_elapsed: std::time::Duration::from_secs(10),
    });
    let obs_bytes = driver.execute_turn(
        Mode::Read,
        "WITH RECURSIVE gen(x) AS (
            SELECT 1
            UNION ALL
            SELECT x + 1 FROM gen WHERE x < 500000
         )
         SELECT gen.x, zeroblob(128), seeds.payload FROM gen JOIN seeds ON seeds.id = 1;",
        |_| unreachable!(),
    );
    assert!(obs_bytes.ok, "{obs_bytes:?}");
    assert!(obs_bytes.rows.len() < 20);
    assert!(matches!(
        driver.last_execution_limit_hit(),
        Some(SqlExecutionLimitHit::MaxBytes { limit_bytes: 512, .. })
    ));

    // 3. Commit one autocommit Write, interrupt a long recursive CTE via `interrupt_handle()`,
    //    and verify the driver, autocommit state, and subsequent Read/Write stay consistent:
    driver.set_execution_budget(SqlExecutionBudget::default());
    let w1 = driver.execute_turn(
        Mode::Write,
        "INSERT INTO seeds VALUES (2, 'committed-before-interrupt');",
        |_| unreachable!(),
    );
    assert!(w1.ok);

    let interrupt = driver.interrupt_handle();
    let canceller = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(30));
        interrupt.interrupt();
    });
    let interrupted_obs = driver.execute_turn(
        Mode::Read,
        "WITH RECURSIVE heavy(n) AS (
            SELECT 1
            UNION ALL
            SELECT n + 1 FROM heavy WHERE n < 200000000
         )
         SELECT sum(n) + count(seeds.id) FROM heavy CROSS JOIN seeds;",
        |_| unreachable!(),
    );
    canceller.join().unwrap();
    assert!(!interrupted_obs.ok, "expected interrupted query to fail cleanly");
    assert!(
        interrupted_obs
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("SQLITE_INTERRUPT"),
        "unexpected interrupt error: {interrupted_obs:?}"
    );

    // Next Read + Write on the exact same driver succeed with intact autocommit state:
    let next_read = driver.execute_turn(
        Mode::Read,
        "SELECT id, payload FROM seeds ORDER BY id;",
        |_| unreachable!(),
    );
    assert!(next_read.ok, "post-interrupt read failed: {next_read:?}");
    assert_eq!(next_read.rows.len(), 2);

    let next_write = driver.execute_turn(
        Mode::Write,
        "UPDATE seeds SET payload = 'post-interrupt-ok' WHERE id = 2;",
        |_| unreachable!(),
    );
    assert!(next_write.ok && next_write.rows_affected == 1, "{next_write:?}");

    let final_read = driver.execute_turn(
        Mode::Read,
        "SELECT id, payload FROM seeds ORDER BY id;",
        |_| unreachable!(),
    );
    assert_eq!(final_read.rows.len(), 2);
    assert_eq!(final_read.rows[1][1], "post-interrupt-ok");
}

#[test]
fn read_authorizer_denies_fk_pragma_and_progress_handler_enforces_zero_row_deadline_cancel_and_verification_guard() {
    use super::sql_session::{SqlExecutionBudget, SqlExecutionLimitHit};
    use crate::session::format_observation_wire_chunk;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE parents (id INTEGER PRIMARY KEY);
         CREATE TABLE children (
             id INTEGER PRIMARY KEY,
             parent_id INTEGER NOT NULL REFERENCES parents(id)
         );
         INSERT INTO parents VALUES (1);
         INSERT INTO children VALUES (10, 1), (11, 1), (12, 1);", 10).unwrap();
    driver.mark_all_tables_probed().unwrap();

    // 1. `PRAGMA foreign_keys = OFF;` via Probe/Read is rejected fail-closed
    //    and foreign keys remain strictly enforced on subsequent `Mode::Write`:
    let fk_off_probe = driver.execute_turn(Mode::Probe, "PRAGMA foreign_keys = OFF;", |_| unreachable!());
    assert!(!fk_off_probe.ok, "PRAGMA foreign_keys = OFF must be rejected: {fk_off_probe:?}");
    assert!(
        fk_off_probe
            .error
            .as_deref()
            .unwrap_or_default()
            .starts_with("InvalidProbeSQL:"),
        "expected InvalidProbeSQL, got {fk_off_probe:?}"
    );
    let fk_off_read = driver.execute_turn(Mode::Read, "PRAGMA foreign_keys = OFF;", |_| unreachable!());
    assert!(!fk_off_read.ok, "PRAGMA foreign_keys = OFF in Read must be rejected: {fk_off_read:?}");
    let fk_write = driver.execute_turn(
        Mode::Write,
        "INSERT INTO children VALUES (99, 999);",
        |_| unreachable!(),
    );
    assert!(!fk_write.ok, "FK violation must still fail after rejected PRAGMA foreign_keys = OFF");
    assert!(fk_write
        .error
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase()
        .contains("foreign key"));

    // 2. Slow zero-row aggregate (`SELECT sum(x) ... WHERE x < 0`) under a `30ms` `max_elapsed`
    //    budget halts inside SQLite's VM `progress_handler` in `< 250ms` and populates
    //    `DriverObservation::execution_limit_hit` + `<tool_response>` wire truncation metadata:
    driver.set_execution_budget(SqlExecutionBudget {
        max_materialized_rows: 10_000,
        max_materialized_bytes: 16 * 1024 * 1024,
        max_elapsed: std::time::Duration::from_millis(30),
    });
    let t0 = std::time::Instant::now();
    let slow_agg = driver.execute_turn(
        Mode::Read,
        "WITH RECURSIVE r(x) AS (VALUES(1) UNION ALL SELECT x + 1 FROM r WHERE x < 50000000)
         SELECT sum(x) FROM r WHERE x < 0;",
        |_| unreachable!(),
    );
    let wall = t0.elapsed();
    assert!(
        wall < std::time::Duration::from_millis(250),
        "expected 30ms progress_handler deadline to halt < 250ms, took {wall:?}"
    );
    assert!(slow_agg.ok, "expected graceful MaxElapsed observation: {slow_agg:?}");
    assert!(slow_agg.rows.is_empty());
    assert!(matches!(
        slow_agg.execution_limit_hit,
        Some(SqlExecutionLimitHit::MaxElapsed { limit_ms: 30, .. })
    ));
    let parse_wire = |chunk: &str| -> serde_json::Value {
        let inner = chunk
            .split("<tool_response>\n")
            .nth(1)
            .and_then(|s| s.split("\n</tool_response>").next())
            .unwrap_or(chunk);
        serde_json::from_str(inner).unwrap()
    };
    let wire_chunk = format_observation_wire_chunk(&slow_agg).unwrap();
    let wire_json = parse_wire(&wire_chunk);
    assert_eq!(wire_json["rows_truncated"], serde_json::json!(true));
    assert_eq!(wire_json["execution_truncated"], serde_json::json!(true));
    assert_eq!(wire_json["execution_limit"]["kind"], serde_json::json!("max_elapsed"));
    assert_eq!(wire_json["execution_limit"]["limit_ms"], serde_json::json!(30));

    // 3. Cooperative `cancel_flag` (`Esc` / `Ctrl+C` in TUI) interrupts active zero-row aggregate:
    driver.set_execution_budget(SqlExecutionBudget::default());
    let cancel_flag = Arc::new(AtomicBool::new(false));
    driver.set_cancel_flag(Some(Arc::clone(&cancel_flag)));
    let cancel_bg = Arc::clone(&cancel_flag);
    let cancel_thread = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(25));
        cancel_bg.store(true, Ordering::SeqCst);
    });
    let cancelled_obs = driver.execute_turn(
        Mode::Read,
        "WITH RECURSIVE r(x) AS (VALUES(1) UNION ALL SELECT x + 1 FROM r WHERE x < 50000000)
         SELECT sum(x) FROM r WHERE x < 0;",
        |_| unreachable!(),
    );
    cancel_thread.join().unwrap();
    assert!(!cancelled_obs.ok);
    assert!(cancelled_obs
        .error
        .as_deref()
        .unwrap_or_default()
        .contains("SQLITE_INTERRUPT"));
    assert_eq!(cancelled_obs.execution_limit_hit, None);
    driver.set_cancel_flag(None);

    // 4. Truncated post-write verification read (`limit_hit.is_some()`) must NOT clear
    //    `pending_verification_tables`:
    let ok_write = driver.execute_turn(
        Mode::Write,
        "INSERT INTO children VALUES (13, 1);",
        |_| unreachable!(),
    );
    assert!(ok_write.ok);
    driver.set_execution_budget(SqlExecutionBudget {
        max_materialized_rows: 2,
        max_materialized_bytes: 16 * 1024 * 1024,
        max_elapsed: std::time::Duration::from_secs(10),
    });
    let truncated_verify = driver.execute_turn(
        Mode::Read,
        "SELECT id, parent_id FROM children ORDER BY id;",
        |_| unreachable!(),
    );
    assert_eq!(
        truncated_verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert_eq!(
        truncated_verify.execution_limit_hit,
        Some(SqlExecutionLimitHit::MaxRows { limit: 2 })
    );
    let trunc_wire = format_observation_wire_chunk(&truncated_verify).unwrap();
    let trunc_json = parse_wire(&trunc_wire);
    assert_eq!(trunc_json["execution_truncated"], serde_json::json!(true));
    assert_eq!(trunc_json["execution_limit"]["limit"], serde_json::json!(2));

    // Because `truncated_verify` hit `MaxRows { limit: 2 }`, `children` must still require verification:
    driver.set_execution_budget(SqlExecutionBudget::default());
    let full_verify = driver.execute_turn(
        Mode::Read,
        "SELECT id, parent_id FROM children ORDER BY id;",
        |_| unreachable!(),
    );
    assert_eq!(
        full_verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification)),
        "expected pending_verification_tables to remain armed after truncated read"
    );
    assert_eq!(full_verify.execution_limit_hit, None);

    // Once the un-truncated verification read completes, the next read returns to `Candidate`:
    let post_verify = driver.execute_turn(
        Mode::Read,
        "SELECT id, parent_id FROM children ORDER BY id;",
        |_| unreachable!(),
    );
    assert_eq!(
        post_verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
}

