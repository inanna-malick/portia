#![allow(unused_imports)]
use super::*;
use portia_core::Mode;

#[test]
fn interrupt_at_write_precommit_rolls_back_the_update() {
    use crate::backend::{GuardedWriteError, SqlCancellation};
    use crate::session::tests::InterruptOnSecondPoll;
    use std::sync::{Arc, atomic::AtomicBool};

    let external = Arc::new(AtomicBool::new(false));
    let driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE seeds(id INTEGER PRIMARY KEY); INSERT INTO seeds VALUES (1);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap().with_cancel_flag(Some(external.clone()));
    let view = driver.operation_cancellation();
    let cancel = InterruptOnSecondPoll::new(&view, driver.interrupt_handle());
    assert!(!view.is_cancelled());
    let result = driver.backend.execute_guarded_write("UPDATE seeds SET id = 2 WHERE id = 1;", "seeds",
        crate::SqlWriteOp::Update, portia_core::WriteConfirmState::Ready, Some(&cancel));
    assert!(matches!(result, Err(GuardedWriteError::QueryCancelled)));
    assert_eq!(cancel.poll_count(), 2);
    assert!(!external.is_cancelled());
    let observed = driver.backend.query_readonly("SELECT id FROM seeds;", Default::default(), None).unwrap();
    assert_eq!(observed.rows, vec![vec![serde_json::json!(1)]]);
}

#[test]
fn rejected_read_clears_the_prior_limit_unless_cancelled() {
    use crate::session::{SqlExecutionBudget, SqlExecutionLimitHit};
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE items(id INTEGER); INSERT INTO items VALUES (1), (2);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap().with_execution_budget(SqlExecutionBudget { max_materialized_rows: 1, ..Default::default() });
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE items;", |_| unreachable!()).ok);
    let read = driver.execute_turn(Mode::Read, "SELECT id FROM items ORDER BY id;", |_| unreachable!());
    assert!(read.ok, "{read:?}");
    let limit = SqlExecutionLimitHit::MaxRows { limit: 1 };
    assert_eq!(driver.last_execution_limit_hit(), Some(&limit));
    driver.interrupt_handle().interrupt();
    let reject = |driver: &mut LiveSqlSessionDriver| driver.execute_turn(Mode::Read, "DELETE FROM items;", |_| unreachable!());
    assert!(reject(&mut driver).error.unwrap().contains("SQLITE_INTERRUPT"));
    assert_eq!(driver.last_execution_limit_hit(), Some(&limit));
    assert!(reject(&mut driver).error.unwrap().contains("DML requires Mode::Write"));
    assert_eq!(driver.last_execution_limit_hit(), None);
}

#[test]
fn revised_write_and_rejected_read_consume_only_their_own_interrupt() {
    use std::sync::{atomic::{AtomicBool, Ordering}, Arc};
    let external = Arc::new(AtomicBool::new(false));
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE seeds(id INTEGER PRIMARY KEY); INSERT INTO seeds VALUES (1);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap().with_cancel_flag(Some(Arc::clone(&external)));
    driver.mark_all_tables_probed().unwrap();
    let interrupt = driver.interrupt_handle();
    let revised = driver.execute_turn(Mode::Write, "UPDATE seeds SET id = 2 WHERE id = 1;", |_| {
        interrupt.interrupt();
        Ok(portia_core::SessionInterruptReply::ReviseWrite { operator_note: "Use 3 instead".into() })
    });
    assert!(matches!(revised.ask_reply, Some(AskUserReply::WriteRevised { .. })), "{revised:?}");
    let read = |driver: &mut LiveSqlSessionDriver| driver.execute_turn(Mode::Read, "SELECT id FROM seeds;", |_| unreachable!());
    assert_eq!(read(&mut driver).rows, vec![vec![serde_json::json!(1)]]);
    interrupt.interrupt();
    assert!(!driver.execute_turn(Mode::Read, "DELETE FROM seeds;", |_| unreachable!()).ok);
    assert!(read(&mut driver).ok);
    external.store(true, Ordering::Release);
    assert!(!read(&mut driver).ok);
    assert!(external.load(Ordering::Acquire));
}

#[test]
fn streaming_execution_budget_stops_early_and_interrupt_handle_recovers_cleanly() {
    use crate::session::{SqlExecutionBudget, SqlExecutionLimitHit};

    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE seeds (id INTEGER PRIMARY KEY, payload TEXT NOT NULL);
         INSERT INTO seeds VALUES (1, 'alpha');",
        portia_core::SessionWritePolicy::YoloWrites,
    )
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

    driver.set_cancel_flag(Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))));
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

    driver.interrupt_handle().interrupt();
    let _second_handle = driver.interrupt_handle();
    let pending_interrupt = driver.execute_turn(Mode::Read, "SELECT id FROM seeds;", |_| unreachable!());
    assert!(pending_interrupt.error.as_deref().is_some_and(|err| err.contains("SQLITE_INTERRUPT")));

    let next_read = driver.execute_turn(
        Mode::Read,
        "SELECT id, payload FROM seeds ORDER BY id;",
        |_| unreachable!(),
    );
    assert!(next_read.ok && next_read.rows.len() == 2);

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
    use crate::session::{SqlExecutionBudget, SqlExecutionLimitHit};
    use crate::session::format_observation_wire_chunk;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE parents (id INTEGER PRIMARY KEY);
         CREATE TABLE children (
             id INTEGER PRIMARY KEY,
             parent_id INTEGER NOT NULL REFERENCES parents(id)
         );
         INSERT INTO parents VALUES (1);
         INSERT INTO children VALUES (10, 1), (11, 1), (12, 1);",
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    driver.mark_all_tables_probed().unwrap();

    let fk_off_probe = driver.execute_turn(Mode::Probe, "PRAGMA foreign_keys = OFF;", |_| unreachable!());
    assert!(!fk_off_probe.ok);
    assert!(fk_off_probe
        .error
        .as_deref()
        .unwrap_or_default()
        .starts_with("InvalidProbeSQL:"));
    let fk_off_read = driver.execute_turn(Mode::Read, "PRAGMA foreign_keys = OFF;", |_| unreachable!());
    assert!(!fk_off_read.ok);
    let fk_write = driver.execute_turn(
        Mode::Write,
        "INSERT INTO children VALUES (99, 999);",
        |_| unreachable!(),
    );
    assert!(!fk_write.ok);
    assert!(fk_write
        .error
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase()
        .contains("foreign key"));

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
    assert!(t0.elapsed() < std::time::Duration::from_millis(250));
    assert!(slow_agg.ok && slow_agg.rows.is_empty());
    assert!(matches!(
        slow_agg.execution_limit_hit,
        Some(SqlExecutionLimitHit::MaxElapsed { limit_ms: 30, .. })
    ));
    let wire_chunk = format_observation_wire_chunk(&slow_agg).unwrap();
    assert!(
        wire_chunk.contains("-- ABORTED_BEFORE_FIRST_ROW"),
        "{wire_chunk}"
    );
    assert!(matches!(
        crate::session::parse_sql_tool_response_wire(&wire_chunk).unwrap(),
        crate::session::ParsedSqlToolResponse::ReadAbortedBeforeFirstRow { .. }
    ));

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
    driver.set_cancel_flag(None);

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
    driver.set_execution_budget(SqlExecutionBudget::default());
    let full_verify = driver.execute_turn(
        Mode::Read,
        "SELECT id, parent_id FROM children ORDER BY id;",
        |_| unreachable!(),
    );
    assert_eq!(
        full_verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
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
