//! Multi-dialect write-closure privilege proof (`[R2-02]`), PostgreSQL deferred constraint
//! trigger & foreign/temp table safety (`[R2-03]`), and session-durable `SessionDbWriteLedger`
//! + `WriteCommitReceipt` (`[R2-04]`) H=0 regression suite.

use std::collections::BTreeSet;
use std::net::TcpListener;
use std::num::NonZeroUsize;
use std::process::Command;
use std::time::{Duration, Instant};

use portia_core::{Mode, SessionWritePolicy, WriteConfirmState};
use portia_sql::{
    DbAccessMode, DbTarget, EpisodeObservation, GuardedWriteError, LiveSqlSessionDriver,
    ObservationOperation, QualifiedTableRef, ReadPurpose, SqlDialectKind, SqlQueryBudget,
    SqlWriteOp, SqlxMultiDbBackend, TableName,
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
    let mut driver = LiveSqlSessionDriver::open_with_policy(
        tmp.path(),
        SessionWritePolicy::ConfirmWrites {
            max_write_rows: NonZeroUsize::new(5).unwrap(),
        },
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

    // 1. VetoWrite, ReviseWrite, rollback, and 0-row no-op UPDATE emit `write_commit_receipt == None`:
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

    driver
        .set_write_policy(SessionWritePolicy::YoloWrites {
            max_write_rows: NonZeroUsize::new(1).unwrap(),
        })
        .unwrap();

    // Row-cap rollback (> 1 row) emits `write_commit_receipt == None`:
    let cap_err_obs = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET status = 'bulk';",
        |_| unreachable!(),
    );
    assert!(!cap_err_obs.ok);
    assert_eq!(cap_err_obs.write_commit_receipt, None);
    assert!(!cap_err_obs.write_committed());

    // Zero-row matched UPDATE (`committed == false`) emits `write_commit_receipt == None`:
    let zero_obs = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET status = 'ghost' WHERE order_id = 999;",
        |_| unreachable!(),
    );
    assert!(zero_obs.ok);
    assert_eq!(zero_obs.write_commit_receipt, None);
    assert!(!zero_obs.write_committed());

    // 2. Prompt 1 commits `Mode::Write` on `orders` and then cancels before verification (`begin_new_task`):
    let write_obs = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET status = 'shipped' WHERE order_id = 1;",
        |_| unreachable!(),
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
        |_| unreachable!(),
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
    assert!(driver.task_epistemic_phase().unverified_committed_write);

    let turn0_modes = driver.legal_modes().unwrap();
    assert!(
        !turn0_modes.as_slice().contains(&Mode::Write),
        "Turn 0 of Prompt 2 must seal Mode::Write while orders remains unverified: {turn0_modes:?}"
    );
    assert!(
        !turn0_modes.as_slice().contains(&Mode::Result),
        "Turn 0 of Prompt 2 must seal Mode::Result while orders remains unverified: {turn0_modes:?}"
    );
    assert!(turn0_modes.as_slice().contains(&Mode::Read));

    // Reading an UNRELATED table (`customers`) must NOT discharge `orders` and must keep
    // `Mode::Write` and non-empty `Mode::Result` sealed!
    let unrelated_read = driver.execute_turn(
        Mode::Read,
        "SELECT customer_id, name FROM customers;",
        |_| unreachable!(),
    );
    assert!(unrelated_read.ok);
    assert_eq!(
        unrelated_read.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
    assert!(driver.task_epistemic_phase().unverified_committed_write);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let non_empty_res = driver.execute_turn(
        Mode::Result,
        r#"{"rows":[{"customer_id":10}],"summary":"Unverified orders still pending."}"#,
        |_| unreachable!(),
    );
    assert!(
        !non_empty_res.ok,
        "non-empty Mode::Result must stay sealed while orders is unverified"
    );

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
    assert!(!post_reset_modes.as_slice().contains(&Mode::Write));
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
    assert!(!driver.task_epistemic_phase().unverified_committed_write);
    let unlocked_modes = driver.legal_modes().unwrap();
    assert!(unlocked_modes.as_slice().contains(&Mode::Write));
    assert!(unlocked_modes.as_slice().contains(&Mode::Result));

    // 4. Full `reset_epistemic_session()` clears `SessionDbWriteLedger`:
    let _ = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET status = 'archived' WHERE order_id = 2;",
        |_| unreachable!(),
    );
    assert!(driver.has_unverified_writes());
    driver.reset_epistemic_session();
    assert!(!driver.has_unverified_writes());
    assert_eq!(driver.session_writes_committed(), 0);
}

#[test]
fn live_mariadb_11_privilege_closure_view_expansion_and_row_hash_accounting() {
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
                eprintln!("SKIP live_mariadb_11_privilege_closure: `mariadb:11` image not cached");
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
                    "SKIP live_mariadb_11_privilege_closure: failed to start mariadb:11 container"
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
            DbAccessMode::ReadWrite { max_write_rows: 50 },
        ) {
            Ok(b) if b.query_readonly("SELECT 1", SqlQueryBudget::default(), None).is_ok() => {
                break b;
            }
            _ if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(300)),
            Err(e) => panic!("mariadb:11 did not become ready on port {host_port}: {e}"),
            Ok(_) => std::thread::sleep(Duration::from_millis(300)),
        }
    };

    let setup_ddls = [
        "CREATE TABLE appdb.orders (id INT PRIMARY KEY, note VARCHAR(64) NOT NULL) ENGINE=InnoDB",
        "CREATE TABLE appdb.order_items (id INT PRIMARY KEY, order_id INT NOT NULL, CONSTRAINT fk_ord_items FOREIGN KEY (order_id) REFERENCES appdb.orders(id) ON DELETE CASCADE) ENGINE=InnoDB",
        "CREATE TABLE appdb.audit_log (id INT AUTO_INCREMENT PRIMARY KEY, ord_id INT NOT NULL) ENGINE=InnoDB",
        "CREATE TABLE appdb.legacy_myisam (id INT AUTO_INCREMENT PRIMARY KEY, ord_id INT NOT NULL) ENGINE=MyISAM",
        "INSERT INTO appdb.orders VALUES (1, 'seed-1'), (2, 'seed-2')",
        "INSERT INTO appdb.order_items VALUES (10, 1), (11, 1), (20, 2)",
        "CREATE VIEW appdb.v_audit AS SELECT id, ord_id FROM appdb.audit_log",
        "CREATE TRIGGER appdb.trg_orders_ins AFTER INSERT ON appdb.orders FOR EACH ROW INSERT INTO appdb.v_audit (ord_id) VALUES (NEW.id), (NEW.id + 1000)",
        "CREATE USER 'dml_only'@'%' IDENTIFIED BY 'pw'",
        "GRANT SELECT, INSERT, UPDATE, DELETE ON appdb.orders TO 'dml_only'@'%'",
        "CREATE USER 'tbl_trig_only'@'%' IDENTIFIED BY 'pw'",
        "GRANT SELECT, INSERT, UPDATE, DELETE, TRIGGER ON appdb.orders TO 'tbl_trig_only'@'%'",
        "CREATE USER 'no_show_view'@'%' IDENTIFIED BY 'pw'",
        "GRANT SELECT, INSERT, UPDATE, DELETE, TRIGGER ON appdb.* TO 'no_show_view'@'%'",
        "CREATE USER 'db_full'@'%' IDENTIFIED BY 'pw'",
        "GRANT SELECT, INSERT, UPDATE, DELETE, TRIGGER, SHOW VIEW ON appdb.* TO 'db_full'@'%'",
        "CREATE ROLE 'app_writer_role'",
        "GRANT SELECT, INSERT, UPDATE, DELETE, TRIGGER, SHOW VIEW ON appdb.* TO 'app_writer_role'",
        "CREATE USER 'role_user'@'%' IDENTIFIED BY 'pw'",
        "GRANT 'app_writer_role' TO 'role_user'@'%'",
        "SET DEFAULT ROLE 'app_writer_role' FOR 'role_user'@'%'",
    ];
    for ddl in setup_ddls {
        admin.execute_raw_setup(ddl).expect(ddl);
    }

    // (a) DML principal lacking TRIGGER (`dml_only`) and principal lacking schema-wide SELECT
    //     (`tbl_trig_only`) both fail closed BEFORE executing INSERT, UPDATE, or DELETE:
    for user in ["dml_only", "tbl_trig_only"] {
        let u_url = format!("mysql://{user}:pw@127.0.0.1:{host_port}/appdb");
        let u_db = SqlxMultiDbBackend::open_target_with_access(
            DbTarget::MySqlUrl(u_url),
            DbAccessMode::ReadWrite { max_write_rows: 10 },
        )
        .unwrap();
        for (sql, op) in [
            ("INSERT INTO orders (id, note) VALUES (99, 'sneak')", SqlWriteOp::Insert),
            ("UPDATE orders SET note = 'sneak' WHERE id = 1", SqlWriteOp::Update),
            ("DELETE FROM orders WHERE id = 1", SqlWriteOp::Delete),
        ] {
            let err = u_db
                .execute_guarded_write(sql, "orders", op, 10, WriteConfirmState::Ready, None)
                .unwrap_err();
            assert!(
                matches!(err, GuardedWriteError::UnverifiableWriteClosure { .. }),
                "expected UnverifiableWriteClosure for {user} on {op:?}, got: {err:?}"
            );
        }
    }
    // Verify 0 hidden trigger rows or cascade deletes occurred:
    let audit_cnt = admin
        .query_readonly("SELECT COUNT(*) FROM audit_log", SqlQueryBudget::default(), None)
        .unwrap();
    assert_eq!(audit_cnt.rows[0][0], serde_json::json!(0));
    let items_cnt = admin
        .query_readonly("SELECT COUNT(*) FROM order_items", SqlQueryBudget::default(), None)
        .unwrap();
    assert_eq!(items_cnt.rows[0][0], serde_json::json!(3));

    // (b) Trigger writing through VIEW `v_audit` fails closed when `SHOW VIEW` is missing:
    let no_sv_db = SqlxMultiDbBackend::open_target_with_access(
        DbTarget::MySqlUrl(format!("mysql://no_show_view:pw@127.0.0.1:{host_port}/appdb")),
        DbAccessMode::ReadWrite { max_write_rows: 10 },
    )
    .unwrap();
    let no_sv_err = no_sv_db
        .execute_guarded_write(
            "INSERT INTO orders (id, note) VALUES (3, 'via-view')",
            "orders",
            SqlWriteOp::Insert,
            10,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap_err();
    assert!(matches!(
        no_sv_err,
        GuardedWriteError::UnverifiableWriteClosure { ref table, .. } if table == "v_audit"
    ));

    // (c) Principal with `SELECT, INSERT, UPDATE, DELETE, TRIGGER, SHOW VIEW ON appdb.*`:
    let full_db = SqlxMultiDbBackend::open_target_with_access(
        DbTarget::MySqlUrl(format!("mysql://db_full:pw@127.0.0.1:{host_port}/appdb")),
        DbAccessMode::ReadWrite { max_write_rows: 10 },
    )
    .unwrap();
    // Row-cap enforcement across view-expanded trigger target (`1 orders + 2 audit_log = 3 > max_write_rows=2`):
    let cap_err = full_db
        .execute_guarded_write(
            "INSERT INTO orders (id, note) VALUES (3, 'cap-test')",
            "orders",
            SqlWriteOp::Insert,
            2,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap_err();
    assert!(
        matches!(
            cap_err,
            GuardedWriteError::WriteRowCapExceeded {
                affected: 3,
                max_write_rows: 2
            }
        ),
        "expected WriteRowCapExceeded {{ affected: 3, max_write_rows: 2 }}, got: {cap_err:?}"
    );
    // Within cap (`max_write_rows=5`), succeeds and records backing `audit_log` in `mutated_tables`:
    let ok_ins = full_db
        .execute_guarded_write(
            "INSERT INTO orders (id, note) VALUES (3, 'clean-ins')",
            "orders",
            SqlWriteOp::Insert,
            5,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap();
    assert_eq!(ok_ins.rows_affected, 3);
    assert_eq!(
        ok_ins.mutated_tables,
        BTreeSet::from([
            QualifiedTableRef {
                schema: None,
                table: "orders".to_string(),
            },
            QualifiedTableRef {
                schema: None,
                table: "audit_log".to_string(),
            },
        ])
    );

    // Active-role principal (`role_user` via `SET DEFAULT ROLE 'app_writer_role'`) is visible via `SHOW GRANTS`:
    let role_db = SqlxMultiDbBackend::open_target_with_access(
        DbTarget::MySqlUrl(format!("mysql://role_user:pw@127.0.0.1:{host_port}/appdb")),
        DbAccessMode::ReadWrite { max_write_rows: 10 },
    )
    .unwrap();
    let ok_role_ins = role_db
        .execute_guarded_write(
            "INSERT INTO orders (id, note) VALUES (5, 'role-ins')",
            "orders",
            SqlWriteOp::Insert,
            5,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap();
    assert_eq!(ok_role_ins.rows_affected, 3);

    // Repoint `v_audit` at `legacy_myisam` (`ENGINE=MyISAM`) and verify pre-execution `NonTransactionalEngine` gate!
    admin
        .execute_raw_setup("CREATE OR REPLACE VIEW appdb.v_audit AS SELECT id, ord_id FROM appdb.legacy_myisam")
        .unwrap();
    let myisam_err = full_db
        .execute_guarded_write(
            "INSERT INTO orders (id, note) VALUES (4, 'blocked-myisam')",
            "orders",
            SqlWriteOp::Insert,
            10,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap_err();
    assert!(matches!(
        myisam_err,
        GuardedWriteError::NonTransactionalEngine { ref table, ref engine }
            if table == "legacy_myisam" && engine.eq_ignore_ascii_case("MyISAM")
    ));
    let myisam_cnt = admin
        .query_readonly("SELECT COUNT(*) FROM legacy_myisam", SqlQueryBudget::default(), None)
        .unwrap();
    assert_eq!(myisam_cnt.rows[0][0], serde_json::json!(0));
}

#[test]
fn live_postgres_deferred_constraint_trigger_and_foreign_table_guard() {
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
            DbAccessMode::ReadWrite { max_write_rows: 50 },
        ) {
            Ok(b) if b.query_readonly("SELECT 1", SqlQueryBudget::default(), None).is_ok() => {
                break b;
            }
            _ if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(250)),
            Err(e) => panic!("postgres did not become ready on port {host_port}: {e}"),
            Ok(_) => std::thread::sleep(Duration::from_millis(250)),
        }
    };

    pg.execute_raw_setup(
        "CREATE EXTENSION IF NOT EXISTS file_fdw;
         CREATE SERVER test_fdw_srv FOREIGN DATA WRAPPER file_fdw;
         CREATE FOREIGN TABLE ext_hostname (line TEXT) SERVER test_fdw_srv OPTIONS (filename '/etc/hostname');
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

    // 1. Direct write to foreign table (`relkind = 'f'`) fails closed before execution:
    let fdw_direct_err = pg
        .execute_guarded_write(
            "DELETE FROM ext_hostname WHERE line = 'none'",
            "ext_hostname",
            SqlWriteOp::Delete,
            5,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap_err();
    assert!(
        matches!(
            fdw_direct_err,
            GuardedWriteError::UnverifiableWriteClosure { ref table, .. } if table == "ext_hostname"
        ),
        "expected UnverifiableWriteClosure on foreign table ext_hostname, got: {fdw_direct_err:?}"
    );

    // 2. Deferred constraint trigger (`1 orders + 2 audit_trail = 3 > max_write_rows=2`) is fired
    //    synchronously via `SET CONSTRAINTS ALL IMMEDIATE` BEFORE `pg1` sampling, rolling back cleanly!
    let cap_err = pg
        .execute_guarded_write(
            "INSERT INTO orders (order_id, item) VALUES (1, 'valve')",
            "orders",
            SqlWriteOp::Insert,
            2,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap_err();
    assert!(
        matches!(
            cap_err,
            GuardedWriteError::WriteRowCapExceeded {
                affected: 3,
                max_write_rows: 2
            }
        ),
        "expected WriteRowCapExceeded {{ affected: 3, max_write_rows: 2 }}, got: {cap_err:?}"
    );
    let orders_cnt = pg
        .query_readonly("SELECT COUNT(*) FROM orders", SqlQueryBudget::default(), None)
        .unwrap();
    let audit_cnt = pg
        .query_readonly("SELECT COUNT(*) FROM audit_trail", SqlQueryBudget::default(), None)
        .unwrap();
    assert_eq!(orders_cnt.rows[0][0], serde_json::json!(0));
    assert_eq!(audit_cnt.rows[0][0], serde_json::json!(0));

    // 3. Within cap (`max_write_rows=5`), deferred trigger commits and `audit_trail` enters `mutated_tables`:
    let ok_out = pg
        .execute_guarded_write(
            "INSERT INTO orders (order_id, item) VALUES (1, 'valve')",
            "orders",
            SqlWriteOp::Insert,
            5,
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

    // 4. Reachable trigger touching a foreign table (`ext_hostname`) fails closed before DML runs:
    pg.execute_raw_setup(
        "CREATE TABLE staged_events (id INT PRIMARY KEY);
         CREATE FUNCTION fn_touch_fdw() RETURNS trigger LANGUAGE plpgsql AS $$
         BEGIN
             DELETE FROM ext_hostname;
             RETURN NEW;
         END;
         $$;
         CREATE TRIGGER trg_touch_fdw AFTER INSERT ON staged_events FOR EACH ROW EXECUTE FUNCTION fn_touch_fdw();",
    )
    .unwrap();
    let fdw_trig_err = pg
        .execute_guarded_write(
            "INSERT INTO staged_events VALUES (1)",
            "staged_events",
            SqlWriteOp::Insert,
            5,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap_err();
    assert!(
        matches!(
            fdw_trig_err,
            GuardedWriteError::UnverifiableWriteClosure { ref table, .. } if table == "ext_hostname"
        ),
        "expected UnverifiableWriteClosure for trigger touching ext_hostname, got: {fdw_trig_err:?}"
    );

    // 5. Reachable triggers touching `pg_temp` temporary relations or creating `ON COMMIT DELETE ROWS`
    //    temp tables fail closed before DML runs:
    pg.execute_raw_setup(
        "CREATE TABLE temp_trigger_root (id INT PRIMARY KEY);
         CREATE FUNCTION fn_touch_temp() RETURNS trigger LANGUAGE plpgsql AS $$
         BEGIN
             INSERT INTO pg_temp.tmp_commit_sink VALUES (NEW.id);
             RETURN NEW;
         END;
         $$;
         CREATE TRIGGER trg_touch_temp AFTER INSERT ON temp_trigger_root FOR EACH ROW EXECUTE FUNCTION fn_touch_temp();
         CREATE TABLE ddl_temp_trigger_root (id INT PRIMARY KEY);
         CREATE FUNCTION fn_create_temp_on_commit() RETURNS trigger LANGUAGE plpgsql AS $$
         BEGIN
             CREATE TEMP TABLE IF NOT EXISTS tmp_dyn_sink (id INT) ON COMMIT DELETE ROWS;
             INSERT INTO tmp_dyn_sink VALUES (NEW.id);
             RETURN NEW;
         END;
         $$;
         CREATE TRIGGER trg_create_temp AFTER INSERT ON ddl_temp_trigger_root FOR EACH ROW EXECUTE FUNCTION fn_create_temp_on_commit();",
    )
    .unwrap();
    for (sql, tbl) in [
        ("INSERT INTO temp_trigger_root VALUES (1)", "temp_trigger_root"),
        ("INSERT INTO ddl_temp_trigger_root VALUES (1)", "ddl_temp_trigger_root"),
    ] {
        let temp_trig_err = pg
            .execute_guarded_write(sql, tbl, SqlWriteOp::Insert, 5, WriteConfirmState::Ready, None)
            .unwrap_err();
        assert!(
            matches!(
                temp_trig_err,
                GuardedWriteError::UnverifiableWriteClosure { .. }
            ),
            "expected UnverifiableWriteClosure for {tbl}, got: {temp_trig_err:?}"
        );
    }
}
