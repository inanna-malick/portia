//! Durable write receipts and native transaction accounting on SQLite, MariaDB and PostgreSQL.

use std::collections::BTreeSet;
use std::net::TcpListener;
use std::process::Command;
use std::time::{Duration, Instant};

use portia_core::{Mode, SessionWritePolicy, WriteConfirmState};
use portia_sql::{
    DbAccessMode, DbTarget, EpisodeObservation, LiveSqlSessionDriver, ObservationOperation,
    QualifiedTableRef, ReadPurpose, SqlDialectKind, SqlQueryBudget,
    SqlWriteOp, SqlxMultiDbBackend, TableName, TableRowCount,
};

struct EphemeralDockerContainer {
    id: String,
}

impl EphemeralDockerContainer {
    fn start(args: &[&str]) -> Option<Self> {
        let out = Command::new("docker").args(args).output().ok()?;
        if !out.status.success() {
            return None;
        }
        let id = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if id.is_empty() {
            return None;
        }
        Some(Self { id })
    }
}

impl Drop for EphemeralDockerContainer {
    fn drop(&mut self) {
        let _ = Command::new("docker")
            .args(["rm", "-f", &self.id])
            .output();
    }
}

fn reserve_ephemeral_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().unwrap().port()
}

fn docker_image_cached(image: &str) -> bool {
    Command::new("docker")
        .args(["image", "inspect", image])
        .output()
        .is_ok_and(|o| o.status.success())
}

#[test]
fn session_db_write_ledger_survives_begin_new_task_and_reset_and_emits_exact_commit_receipts() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let mut driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(tmp.path().into()),
        SessionWritePolicy::ConfirmWrites,
    )
        .unwrap();
    driver
        .execute_raw_setup(
            "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, status TEXT NOT NULL);
             CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT NOT NULL);
             INSERT INTO orders VALUES (1, 'pending'), (2, 'pending');
             INSERT INTO customers VALUES (10, 'Ada');",
        )
        .unwrap();

    assert!(driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE orders;", |_| unreachable!())
        .ok);
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE customers;", |_| unreachable!())
        .ok);

    // 1. Uncommitted and zero-row operations emit `write_commit_receipt == None`:
    let rev_obs = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET status = 'shipped' WHERE order_id = 1;",
        |_| {
            Ok(portia_core::SessionInterruptReply::ReviseWrite {
                operator_note: "Use processing first.".into(),
            })
        },
    );
    assert!(rev_obs.ok);
    assert_eq!(rev_obs.write_commit_receipt, None);
    assert!(!rev_obs.write_committed());

    // Zero-row matched UPDATE (`committed == false`) emits `write_commit_receipt == None`:
    let zero_obs = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET status = 'ghost' WHERE order_id = 999;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(zero_obs.ok);
    assert_eq!(zero_obs.write_commit_receipt, None);
    assert!(!zero_obs.write_committed());

    // 2. Prompt 1 commits `Mode::Write` on `orders` and then cancels before verification (`begin_new_task`):
    let write_obs = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET status = 'shipped' WHERE order_id = 1;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(write_obs.ok);
    assert!(write_obs.write_committed());
    let receipt = write_obs
        .write_commit_receipt
        .as_ref()
        .expect("committed write must carry WriteCommitReceipt");
    assert_eq!(receipt.db_version_before, 0);
    assert_eq!(receipt.db_version_after, 1);
    assert_eq!(receipt.rows_affected, 1);
    assert_eq!(
        receipt.mutated_tables,
        BTreeSet::from([TableName::for_dialect("orders", SqlDialectKind::Sqlite)])
    );

    // Value-idempotent 0-delta SQLite UPDATE (`status = 'shipped'` again) after verifying `orders`:
    assert!(driver
        .execute_turn(
            Mode::Read,
            "SELECT order_id, status FROM orders WHERE order_id = 1;",
            |_| unreachable!()
        )
        .ok);
    let idem_obs = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET status = 'shipped' WHERE order_id = 1;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(idem_obs.ok);
    assert!(
        idem_obs.write_committed(),
        "value-idempotent committed SQLite UPDATE must carry WriteCommitReceipt"
    );
    let idem_receipt = idem_obs.write_commit_receipt.as_ref().unwrap();
    assert_eq!(idem_receipt.db_version_before, 1);
    assert_eq!(idem_receipt.db_version_after, 1);
    assert_eq!(idem_receipt.rows_affected, 1);

    // Simulate Prompt 1 cancelling right here BEFORE verifying `orders`, then Prompt 2 starting:
    driver.begin_new_task();
    assert_eq!(driver.task_writes_committed(), 0);
    assert_eq!(driver.session_writes_committed(), 2);
    assert!(driver.has_unverified_writes());
    assert!(!driver.task_epistemic_phase().commit.awaiting_verification());
    let turn0_modes = driver.legal_modes().unwrap();
    assert!(turn0_modes.as_slice().contains(&Mode::Write));
    assert!(!turn0_modes.as_slice().contains(&Mode::Result));
    assert!(turn0_modes.as_slice().contains(&Mode::Read));
    let stale = driver.execute_turn(Mode::Write, "UPDATE orders SET status='stale' WHERE order_id=1;", |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
    assert!(!stale.write_committed(), "{:?}", stale.error);

    let unrelated_read = driver.execute_turn(Mode::Read, "SELECT customer_id, name FROM customers;", |_| unreachable!());
    assert_eq!(unrelated_read.operation, Some(ObservationOperation::SqlRead(ReadPurpose::Candidate)));
    assert!(driver.has_unverified_writes());
    assert!(driver.execute_turn(Mode::Result, "RETURN rows\nSummary: Customer 10.", |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Write, "UPDATE customers SET name='Adele' WHERE customer_id=10;", |_| Ok(portia_core::SessionInterruptReply::ApproveWrite)).write_committed());
    assert!(!driver.execute_turn(Mode::Result, "RETURN empty\nSummary: Updated.", |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Read, "SELECT name FROM customers WHERE customer_id=10;", |_| unreachable!()).ok);
    assert!(driver.has_unverified_writes());
    assert!(!driver.task_epistemic_phase().commit.awaiting_verification());
    assert!(!driver.execute_turn(Mode::Result, "RETURN empty\nSummary: Updated.", |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Result, "RETURN rows\nSummary: Updated.", |_| unreachable!()).ok);

    // 3. `/reset` (`clear_session_candidate_rows`) clears probed tables while PRESERVING `SessionDbWriteLedger`:
    driver.clear_session_candidate_rows();
    assert!(driver.probed_table_names().is_empty());
    assert!(
        driver.has_unverified_writes(),
        "/reset must preserve SessionDbWriteLedger"
    );
    assert!(driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE orders;", |_| unreachable!())
        .ok);
    let post_reset_modes = driver.legal_modes().unwrap();
    // Training wheels off: `Mode::Write` stays legal for a relation whose probe
    // snapshot `/reset` cleared, while `Mode::Result` still needs an observed result.
    assert!(post_reset_modes.as_slice().contains(&Mode::Write));
    assert!(!post_reset_modes.as_slice().contains(&Mode::Result));

    // Verifying `orders` via `Mode::Read` discharges the obligation and unlocks `Mode::Write` & `Mode::Result`:
    let verify_obs = driver.execute_turn(
        Mode::Read,
        "SELECT order_id, status FROM orders WHERE order_id = 1;",
        |_| unreachable!(),
    );
    assert!(verify_obs.ok);
    assert_eq!(
        verify_obs.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert!(!driver.has_unverified_writes());
    assert!(!driver.task_epistemic_phase().commit.awaiting_verification());
    let unlocked_modes = driver.legal_modes().unwrap();
    assert!(unlocked_modes.as_slice().contains(&Mode::Write));
    assert!(unlocked_modes.as_slice().contains(&Mode::Result));

    // 4. Full `reset_epistemic_session()` clears `SessionDbWriteLedger`:
    let _ = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET status = 'archived' WHERE order_id = 2;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(driver.has_unverified_writes());
    driver.reset_epistemic_session();
    assert!(!driver.has_unverified_writes());
    assert_eq!(driver.session_writes_committed(), 0);
}

fn external_ddl_reopens_server_discovery(admin: &SqlxMultiDbBackend, target: DbTarget) {
    admin.execute_raw_setup("CREATE TABLE drift_test(id INTEGER PRIMARY KEY)").unwrap();
    admin.execute_raw_setup("INSERT INTO drift_test VALUES(1)").unwrap();
    let mut driver = LiveSqlSessionDriver::open(target, SessionWritePolicy::YoloWrites).unwrap();
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE drift_test;", |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Read, "SELECT id FROM drift_test;", |_| unreachable!()).ok);
    admin.execute_raw_setup("ALTER TABLE drift_test ADD COLUMN sealed_amount INTEGER DEFAULT 17").unwrap();
    let write = "UPDATE drift_test SET sealed_amount = 23 WHERE id = 1;";
    assert!(!driver.execute_turn(Mode::Read, "SELECT * FROM drift_test;", |_| unreachable!()).ok);
    assert!(!driver.execute_turn(Mode::Write, write, |_| unreachable!()).ok);
    let probe = driver.execute_turn(Mode::Probe, "DESCRIBE drift_test;", |_| unreachable!());
    assert!(probe.probe_wire_sql().unwrap().contains("sealed_amount"));
    assert!(driver.execute_turn(Mode::Write, write, |_| unreachable!()).write_committed());
    assert_eq!(driver.execute_turn(Mode::Read, "SELECT sealed_amount FROM drift_test;", |_| unreachable!()).rows,
        vec![vec![serde_json::json!(23)]]);
}

fn verify_nested_view_and_cascade(db: &SqlxMultiDbBackend, target: DbTarget) {
    use portia_sql::backend::WriteEffectCoverage;
    for sql in [
        "CREATE TABLE effect_parent(id INTEGER PRIMARY KEY)",
        "CREATE TABLE effect_child(id INTEGER PRIMARY KEY, owner_id INTEGER, FOREIGN KEY(owner_id) REFERENCES effect_parent(id) ON DELETE CASCADE)",
        "INSERT INTO effect_parent VALUES(1)",
        "INSERT INTO effect_child VALUES(11, 1)",
        "CREATE VIEW effect_v1 AS SELECT id FROM effect_parent",
        "CREATE VIEW effect_v2 AS SELECT id FROM effect_v1",
    ] { db.execute_raw_setup(sql).unwrap(); }
    let mut driver = LiveSqlSessionDriver::open(target, SessionWritePolicy::YoloWrites).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let deletion = driver.execute_turn(Mode::Write, "DELETE FROM effect_parent WHERE id=1;", |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
    let receipt = deletion.write_commit_receipt.expect("parent delete committed");
    let mysql = db.dialect() == SqlDialectKind::MySql;
    assert_eq!(receipt.effect_coverage, if mysql { WriteEffectCoverage::OtherTablesUnknown } else { WriteEffectCoverage::ObservedTransaction });
    assert_eq!(receipt.mutated_tables.contains(&TableName::for_dialect("effect_child", db.dialect())), !mysql);
    let constant = driver.execute_turn(Mode::Read, "SELECT 1 AS id FROM effect_v2;", |_| unreachable!());
    assert!(constant.ok && constant.rows.is_empty(), "{constant:?}");
    assert!(driver.task_epistemic_phase().commit.awaiting_verification(), "empty constants cannot verify a write");
    let projected = driver.execute_turn(Mode::Read, "SELECT id FROM effect_v2;", |_| unreachable!());
    assert_eq!(projected.operation, Some(ObservationOperation::SqlRead(ReadPurpose::Verification)), "{projected:?}");
    assert_eq!(driver.task_epistemic_phase().commit.awaiting_verification(), !mysql);
    let child = driver.execute_turn(Mode::Read, "SELECT id FROM effect_child;", |_| unreachable!());
    assert!(child.ok && child.rows.is_empty(), "{child:?}");
    assert!(!driver.task_epistemic_phase().commit.awaiting_verification());
}

/// Exercise the same read-only backend that returns candidate rows to the SQL driver.
fn verify_native_aggregate_inputs(db: &SqlxMultiDbBackend, dialect: SqlDialectKind) {
    use portia_sql::{NullElimination, SqlStreamLimitHit};

    db.execute_raw_setup(
        "CREATE TABLE aggregate_sample (id INTEGER PRIMARY KEY, v DOUBLE PRECISION)",
    )
    .unwrap();
    db.execute_raw_setup("INSERT INTO aggregate_sample VALUES (1,2),(2,NULL),(3,4),(4,19)")
        .unwrap();
    for (function, expected, empty) in [
        ("AVG", 3.0, None),
        ("SUM", 6.0, None),
        ("COUNT", 2.0, Some(0.0)),
    ] {
        for (filter, value, witness) in [
            ("id <= 3", Some(expected), NullElimination::Eliminated),
            ("id IN (1,3)", Some(expected), NullElimination::NoNullSeen),
            ("id = 2", empty, NullElimination::Eliminated),
            ("id < 0", empty, NullElimination::NoNullSeen),
        ] {
            let sql = format!(
                "SELECT {function}(v) AS aggregate_result FROM aggregate_sample WHERE {filter}"
            );
            let result = db
                .query_readonly(&sql, SqlQueryBudget::default(), None)
                .unwrap();
            assert_eq!(result.null_elimination, witness, "{dialect:?}: {sql}");
            assert_eq!(result.columns, ["aggregate_result"], "{sql}");
            assert_eq!(result.rows.len(), 1, "{sql}");
            assert_eq!(result.rows[0].len(), 1, "{sql}");
            let actual = &result.rows[0][0];
            assert_eq!(actual.is_null(), value.is_none(), "{sql}: {actual}");
            assert_eq!(actual.as_f64(), value, "{sql}: {actual}");
        }
    }
    let count = db
        .query_readonly(
            "SELECT COUNT(*) FROM aggregate_sample",
            Default::default(),
            None,
        )
        .unwrap();
    assert_eq!(count.rows, [[serde_json::json!(4)]]);
    assert_eq!(count.null_elimination, NullElimination::Unobserved);

    // A hidden counter must neither consume the visible byte budget nor attest an incomplete read.
    let sql = "SELECT SUM(v) AS total FROM aggregate_sample";
    let run_with_budget = |max_materialized_bytes| {
        db.query_readonly(
            sql,
            SqlQueryBudget {
                max_materialized_bytes,
                ..Default::default()
            },
            None,
        )
        .unwrap()
    };
    let complete = run_with_budget(8);
    assert_eq!(complete.rows, [[serde_json::json!(25.0)]]);
    assert_eq!(complete.null_elimination, NullElimination::Eliminated);
    assert_eq!(complete.limit_hit, None);
    let truncated = run_with_budget(7);
    assert!(truncated.rows.is_empty());
    assert!(matches!(
        truncated.limit_hit,
        Some(SqlStreamLimitHit::MaxBytes { .. })
    ));
    assert_eq!(truncated.null_elimination, NullElimination::Unobserved);

    // Each native function increments session-local state once, returns NULL on the
    // second call and throws on a fourth. No durable database state is touched by the read.
    let tick_function = match dialect {
        SqlDialectKind::Postgres => {
            r#"
            CREATE FUNCTION portia_aggregate_tick(INTEGER) RETURNS DOUBLE PRECISION
            LANGUAGE plpgsql VOLATILE AS $$
            DECLARE calls INTEGER;
            BEGIN
                calls := COALESCE(NULLIF(current_setting('portia.aggregate_calls', true), ''), '0')::INTEGER + 1;
                PERFORM set_config('portia.aggregate_calls', calls::TEXT, true);
                IF calls > 3 THEN RAISE EXCEPTION 'duplicate aggregate operand evaluation'; END IF;
                RETURN NULLIF(calls, 2);
            END $$"#
        }
        SqlDialectKind::MySql => {
            r#"
            CREATE FUNCTION portia_aggregate_tick(input_id INTEGER) RETURNS DOUBLE
            NOT DETERMINISTIC NO SQL
            BEGIN
                SET @portia_aggregate_calls = COALESCE(@portia_aggregate_calls, 0) + 1;
                IF @portia_aggregate_calls > 3 THEN
                    SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'duplicate aggregate operand evaluation';
                END IF;
                RETURN NULLIF(@portia_aggregate_calls, 2);
            END"#
        }
        SqlDialectKind::Sqlite => unreachable!("this fixture is for the two server backends"),
    };
    db.execute_raw_setup(tick_function).unwrap();
    let volatile = db
        .query_readonly(
            "SELECT SUM(portia_aggregate_tick(id)) AS total FROM aggregate_sample WHERE id <= 3",
            Default::default(),
            None,
        )
        .unwrap();
    assert_eq!(volatile.columns, ["total"]);
    assert_eq!(volatile.rows, [[serde_json::json!(4.0)]]);
    assert_eq!(volatile.null_elimination, NullElimination::Unobserved);

    db.execute_raw_setup("CREATE VIEW aggregate_view AS SELECT v FROM aggregate_sample")
        .unwrap();
    let view = db
        .query_readonly("SELECT SUM(v) FROM aggregate_view", Default::default(), None)
        .unwrap();
    assert_eq!(view.rows, [[serde_json::json!(25.0)]]);
    assert_eq!(view.null_elimination, NullElimination::Unobserved);

    let session = SqlxMultiDbBackend::open(db.target().clone()).unwrap();
    match session.pool() {
        portia_sql::LiveSqlxPool::Postgres(pool) => verify_aggregate_counter(&session, pool),
        portia_sql::LiveSqlxPool::MySql(pool) => verify_aggregate_counter(&session, pool),
        portia_sql::LiveSqlxPool::Sqlite(_) => unreachable!("server fixture"),
    }
}

fn verify_aggregate_counter<DB: sqlx::Database>(session: &SqlxMultiDbBackend, pool: &sqlx::Pool<DB>) {
    // Setup, the public read-only query and the final independent counter read
    // must share one server session. Reserve every other connection in this private pool.
    let (release, returned) = session.block_on(async {
        let mut reserved = Vec::new();
        for _ in 1..pool.options().get_max_connections() {
            reserved.push(pool.acquire().await.unwrap());
        }
        // SQLx returns connections asynchronously on the runtime that owns this pool.
        let (release, done) = tokio::sync::oneshot::channel::<()>();
        let returned = tokio::spawn(async move {
            let _ = done.await;
            drop(reserved);
        });
        (release, returned)
    });
    let dialect = session.dialect();
    let (advance, seed, read_counter, optimization_sensitive) = match dialect {
        SqlDialectKind::Postgres => {
            let statement_text = session.query_readonly(
                "SELECT COUNT(CASE WHEN current_query() LIKE 'SELECT COUNT(%' THEN id END) FROM aggregate_sample",
                Default::default(),
                None,
            ).unwrap();
            assert_eq!(statement_text.rows, [[serde_json::json!(4)]]);
            assert_eq!(statement_text.null_elimination, portia_sql::NullElimination::Unobserved);
            session
                .execute_raw_setup("CREATE TEMP SEQUENCE portia_aggregate_seq MINVALUE 0 START 1")
                .unwrap();
            (
                "nextval('pg_temp.portia_aggregate_seq')",
                "SELECT setval('pg_temp.portia_aggregate_seq', 0, true)",
                "SELECT currval('pg_temp.portia_aggregate_seq')",
                "SELECT MIN(id) FROM aggregate_sample WHERE nextval('pg_temp.portia_aggregate_seq') > 0",
            )
        }
        SqlDialectKind::MySql => {
            (
                "LAST_INSERT_ID(LAST_INSERT_ID() + 1)",
                "SELECT LAST_INSERT_ID(0)",
                "SELECT LAST_INSERT_ID()",
                "SELECT COUNT(COALESCE(LAST_INSERT_ID(9), 0)) FROM aggregate_sample",
            )
        }
        SqlDialectKind::Sqlite => unreachable!("this fixture is for the two server backends"),
    };
    // The same original statement and seeded session establish the server's actual
    // optimization behavior. MIN can finish on the first indexed row, and COUNT can
    // skip a statically non-null expression. Either behavior must survive observation.
    let compare_original = |sql: &str, witness| {
        session.execute_raw_setup(seed).unwrap();
        let original = raw_readonly_cells(session, sql);
        let original_counter = raw_readonly_cells(session, read_counter);

        session.execute_raw_setup(seed).unwrap();
        let inspected = session.query_readonly(sql, Default::default(), None).unwrap();
        assert_eq!(inspected.rows, [original], "{dialect:?}: {sql}");
        assert_eq!(inspected.null_elimination, witness, "{dialect:?}: {sql}");
        let final_counter = raw_readonly_cells(session, read_counter);
        assert_eq!(final_counter, original_counter, "{dialect:?}: {sql}");
        eprintln!("{dialect:?} original vs inspected {sql}: {:?}, counter {final_counter:?}, {witness:?}", inspected.rows);
        (inspected.rows, final_counter)
    };
    compare_original(optimization_sensitive, portia_sql::NullElimination::Unobserved);
    let (rows, counter) = compare_original(
        &format!("SELECT COUNT(CASE WHEN {advance} = 2 THEN NULL ELSE 1 END) FROM aggregate_sample WHERE id <= 3"),
        portia_sql::NullElimination::Eliminated,
    );
    assert_eq!(rows, [[serde_json::json!(2)]]);
    assert_eq!(counter, [serde_json::json!(3)]);
    drop(release);
    session.block_on(returned).unwrap();
}

/// Read the original SQL text with the same driver and transaction access as the public backend.
fn raw_readonly_cells(session: &SqlxMultiDbBackend, sql: &str) -> Vec<serde_json::Value> {
    use portia_sql::backend::{decode_mysql_row_cells, decode_postgres_row_cells};
    session.block_on(async {
        match session.pool() {
            portia_sql::LiveSqlxPool::Postgres(pool) => {
                let mut tx = pool.begin_with("BEGIN TRANSACTION READ ONLY").await.unwrap();
                let row = sqlx::raw_sql(sql).fetch_one(&mut *tx).await.unwrap();
                let (cells, _) = decode_postgres_row_cells(&row).unwrap();
                tx.rollback().await.unwrap();
                cells
            }
            portia_sql::LiveSqlxPool::MySql(pool) => {
                let mut tx = pool.begin_with("START TRANSACTION READ ONLY").await.unwrap();
                let row = sqlx::raw_sql(sql).fetch_one(&mut *tx).await.unwrap();
                let (cells, _) = decode_mysql_row_cells(&row).unwrap();
                tx.rollback().await.unwrap();
                cells
            }
            portia_sql::LiveSqlxPool::Sqlite(_) => unreachable!("server fixture"),
        }
    })
}

#[test]
fn live_mariadb_guarded_write_reports_direct_rows_and_leaves_triggers_to_server() {
    let (_container, root_url, host_port) =
        if let Ok(ext_url_and_port) = std::env::var("PORTIA_TEST_MARIADB_PORT") {
            let p: u16 = ext_url_and_port.parse().expect("PORTIA_TEST_MARIADB_PORT");
            (
                None,
                format!("mysql://root:rootpw@127.0.0.1:{p}/appdb"),
                p,
            )
        } else {
            if !docker_image_cached("mariadb:11") {
                eprintln!("SKIP live_mariadb_guarded_write: `mariadb:11` image not cached");
                return;
            }
            let hp = reserve_ephemeral_port();
            let port_map = format!("127.0.0.1:{hp}:3306");
            let Some(c) = EphemeralDockerContainer::start(&[
                "run",
                "-d",
                "--rm",
                "-p",
                &port_map,
                "-e",
                "MARIADB_ROOT_PASSWORD=rootpw",
                "-e",
                "MARIADB_DATABASE=appdb",
                "mariadb:11",
            ]) else {
                eprintln!(
                    "SKIP live_mariadb_guarded_write: failed to start mariadb:11 container"
                );
                return;
            };
            (
                Some(c),
                format!("mysql://root:rootpw@127.0.0.1:{hp}/appdb"),
                hp,
            )
        };

    let deadline = Instant::now() + Duration::from_secs(30);
    let admin = loop {
        match SqlxMultiDbBackend::open_target_with_access(
            DbTarget::MySqlUrl(root_url.clone()),
            DbAccessMode::ReadWrite,
        ) {
            Ok(b) if b.query_readonly("SELECT 1", SqlQueryBudget::default(), None).is_ok() => {
                break b;
            }
            _ if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(300)),
            Err(e) => panic!("mariadb:11 did not become ready on port {host_port}: {e}"),
            Ok(_) => panic!("MariaDB readiness query timed out"),
        }
    };

    verify_native_aggregate_inputs(&admin, SqlDialectKind::MySql);
    external_ddl_reopens_server_discovery(&admin, DbTarget::MySqlUrl(root_url.clone()));
    verify_nested_view_and_cascade(&admin, DbTarget::MySqlUrl(root_url));
    for ddl in [
        "CREATE TABLE orders (id INT PRIMARY KEY, note VARCHAR(64) NOT NULL) ENGINE=InnoDB",
        "CREATE TABLE audit_log (order_id INT NOT NULL) ENGINE=InnoDB",
        "CREATE TRIGGER audit_order AFTER INSERT ON orders FOR EACH ROW INSERT INTO audit_log VALUES (NEW.id)",
        "CREATE USER 'app_writer'@'%' IDENTIFIED BY 'pw'",
        "GRANT SELECT, INSERT ON appdb.orders TO 'app_writer'@'%'",
    ] {
        admin.execute_raw_setup(ddl).expect(ddl);
    }
    let orders = admin.discover_schemas().unwrap().into_iter()
        .find(|table| table.table_name == "orders").unwrap();
    assert!(matches!(orders.row_count, TableRowCount::Estimate(_)));
    assert!(orders.triggers.iter().any(|trigger| trigger.starts_with("audit_order:")));
    let orders_metadata = admin.discover_schemas_metadata().unwrap().into_iter()
        .find(|table| table.table_name == "orders").unwrap();
    assert_eq!(orders_metadata.row_count, TableRowCount::Unknown);
    let writer = SqlxMultiDbBackend::open_target_with_access(
        DbTarget::MySqlUrl(format!("mysql://app_writer:pw@127.0.0.1:{host_port}/appdb")),
        DbAccessMode::ReadWrite,
    ).unwrap();
    let outcome = writer.execute_guarded_write(
        "INSERT INTO orders VALUES (1, 'first'), (2, 'second')",
        "orders",
        SqlWriteOp::Insert,
        WriteConfirmState::Ready,
        None,
    ).unwrap();
    assert_eq!(outcome.rows_affected, 2);
    let rows = admin.query_readonly(
        "SELECT order_id FROM audit_log ORDER BY order_id", SqlQueryBudget::default(), None,
    ).unwrap().rows;
    assert_eq!(rows, vec![vec![serde_json::json!(1)], vec![serde_json::json!(2)]]);
}

#[test]
fn live_postgres_deferred_constraint_trigger_appears_in_receipt() {
    let (_container, pg_url, host_port) =
        if let Ok(ext_port) = std::env::var("PORTIA_TEST_PG18_PORT") {
            let p: u16 = ext_port.parse().expect("PORTIA_TEST_PG18_PORT");
            (
                None,
                format!("postgres://postgres:pgpw@127.0.0.1:{p}/postgres"),
                p,
            )
        } else {
            let pg_img = ["postgres:18-alpine", "postgres:16-alpine"]
                .into_iter()
                .find(|img| docker_image_cached(img));
            let Some(pg_img) = pg_img else {
                eprintln!(
                    "SKIP live_postgres_deferred_constraint_trigger: postgres alpine image not cached"
                );
                return;
            };
            let hp = reserve_ephemeral_port();
            let port_map = format!("127.0.0.1:{hp}:5432");
            let Some(c) = EphemeralDockerContainer::start(&[
                "run",
                "-d",
                "--rm",
                "-p",
                &port_map,
                "-e",
                "POSTGRES_PASSWORD=pgpw",
                pg_img,
            ]) else {
                eprintln!(
                    "SKIP live_postgres_deferred_constraint_trigger: failed to start {pg_img}"
                );
                return;
            };
            (
                Some(c),
                format!("postgres://postgres:pgpw@127.0.0.1:{hp}/postgres"),
                hp,
            )
        };

    let deadline = Instant::now() + Duration::from_secs(30);
    let pg = loop {
        match SqlxMultiDbBackend::open_target_with_access(
            DbTarget::PostgresUrl(pg_url.clone()),
            DbAccessMode::ReadWrite,
        ) {
            Ok(b) if b.query_readonly("SELECT 1", SqlQueryBudget::default(), None).is_ok() => {
                break b;
            }
            _ if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(250)),
            Err(e) => panic!("postgres did not become ready on port {host_port}: {e}"),
            Ok(_) => panic!("PostgreSQL readiness query timed out"),
        }
    };

    verify_native_aggregate_inputs(&pg, SqlDialectKind::Postgres);
    external_ddl_reopens_server_discovery(&pg, DbTarget::PostgresUrl(pg_url.clone()));
    verify_nested_view_and_cascade(&pg, DbTarget::PostgresUrl(pg_url));
    pg.execute_raw_setup(
        "CREATE TABLE count_probe (id INT) WITH (autovacuum_enabled = false);
         CREATE TABLE orders (order_id INT PRIMARY KEY, item TEXT NOT NULL);
         CREATE TABLE audit_trail (audit_id SERIAL PRIMARY KEY, order_id INT NOT NULL, tag TEXT NOT NULL);
         CREATE FUNCTION fn_deferred_audit() RETURNS trigger LANGUAGE plpgsql AS $$
         BEGIN
             INSERT INTO audit_trail (order_id, tag) VALUES (NEW.order_id, 'a1'), (NEW.order_id, 'a2');
             RETURN NEW;
         END;
         $$;
         CREATE CONSTRAINT TRIGGER trg_orders_deferred
             AFTER INSERT ON orders
             DEFERRABLE INITIALLY DEFERRED
             FOR EACH ROW EXECUTE FUNCTION fn_deferred_audit();",
    )
    .unwrap();
    let stats = || pg.discover_schemas().unwrap().into_iter()
        .find(|table| table.table_name == "count_probe").unwrap().row_count;
    assert_eq!(stats(), TableRowCount::Unknown);
    pg.execute_raw_setup("VACUUM count_probe;").unwrap();
    assert_eq!(stats(), TableRowCount::Estimate(0));

    let ok_out = pg
        .execute_guarded_write(
            "INSERT INTO orders (order_id, item) VALUES (1, 'valve')",
            "orders",
            SqlWriteOp::Insert,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap();
    assert_eq!(ok_out.rows_affected, 3);
    assert_eq!(
        ok_out.mutated_tables,
        BTreeSet::from([
            QualifiedTableRef {
                schema: None,
                table: "orders".to_string(),
            },
            QualifiedTableRef {
                schema: None,
                table: "audit_trail".to_string(),
            },
        ])
    );
}
