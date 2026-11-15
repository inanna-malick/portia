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
fn normalized_show_tables_and_describe_probe_commands_work_via_sqlx_multi_db_backend() {
    let mem_driver =
        LiveSqlSessionDriver::open_target(crate::DbTarget::SqliteMemory, 5, false).unwrap();
    assert_eq!(mem_driver.dialect(), crate::SqlDialectKind::Sqlite);
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE pop_facilities (facility_id INTEGER PRIMARY KEY, pop_code TEXT NOT NULL);
         CREATE VIEW v_pops AS SELECT facility_id, pop_code FROM pop_facilities;
         INSERT INTO pop_facilities VALUES (1, 'NRT-04'), (2, 'HND-02');", 5).unwrap();
    assert!(!driver.catalog_discovered());

    let show = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!());
    assert!(show.ok, "{show:?}");
    assert!(driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());
    assert_eq!(show.columns, vec!["table_name".to_string()]);
    assert_eq!(
        show.rows,
        vec![
            vec![serde_json::json!("pop_facilities")],
            vec![serde_json::json!("v_pops")],
        ]
    );

    let unknown = driver.execute_turn(Mode::Probe, "DESCRIBE missing_tbl;", |_| unreachable!());
    assert!(!unknown.ok);
    assert!(unknown
        .error
        .as_deref()
        .unwrap_or_default()
        .contains("Unknown table"));

    let desc = driver.execute_turn(Mode::Probe, "DESCRIBE POP_FACILITIES;", |_| unreachable!());
    assert!(desc.ok, "{desc:?}");
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("pop_facilities")));
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("POP_FACILITIES")));
    assert_eq!(desc.columns, vec!["cid", "name", "type", "notnull", "pk"]);
    assert_eq!(desc.rows.len(), 2);

    let full_schema = driver.inspect_schema().unwrap();
    let pop_info = full_schema.iter().find(|s| s.table_name == "pop_facilities").unwrap();
    let view_info = full_schema.iter().find(|s| s.table_name == "v_pops").unwrap();
    assert_eq!(pop_info.row_count, 2);
    assert_eq!(view_info.row_count, 0);
}

#[test]
fn execute_probe_and_execute_read_are_structurally_disjoint_and_task_write_history_resets() {
    use crate::session::TaskWriteHistory;

    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE pop_facilities (facility_id INTEGER PRIMARY KEY, pop_code TEXT NOT NULL);
         INSERT INTO pop_facilities VALUES (1, 'NRT-04'), (2, 'HND-02');",
        1,
    )
    .unwrap();

    // 1. Mode::Probe rejects arbitrary SELECT queries instead of falling through to query_readonly:
    let bad_probe = driver.execute_turn(
        Mode::Probe,
        "SELECT * FROM pop_facilities;",
        |_| unreachable!(),
    );
    assert!(!bad_probe.ok);
    assert!(bad_probe
        .error
        .as_deref()
        .unwrap_or_default()
        .starts_with("InvalidProbeSQL:"));
    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());

    // 2. Mode::Read rejects SHOW TABLES and DESCRIBE commands:
    for probe_cmd in ["SHOW TABLES;", "DESCRIBE pop_facilities;"] {
        let bad_read = driver.execute_turn(Mode::Read, probe_cmd, |_| unreachable!());
        assert!(!bad_read.ok);
        assert!(bad_read
            .error
            .as_deref()
            .unwrap_or_default()
            .starts_with("InvalidReadSQL:"));
    }

    // 3. Mode::Read succeeds on SELECT without mutating catalog_discovered or probed_table_names:
    let good_read = driver.execute_turn(
        Mode::Read,
        "SELECT facility_id, pop_code FROM pop_facilities ORDER BY facility_id;",
        |_| unreachable!(),
    );
    assert!(good_read.ok, "{good_read:?}");
    assert_eq!(good_read.rows.len(), 2);
    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());

    // 4. TaskWriteHistory transitions Clean -> RolledBackAttempt -> Committed(1) -> Clean on begin_new_task():
    assert_eq!(driver.task_write_history(), TaskWriteHistory::Clean);
    let over_cap = driver.execute_turn(
        Mode::Write,
        "UPDATE pop_facilities SET pop_code = 'NRT-99';",
        |_| unreachable!(),
    );
    assert!(!over_cap.ok);
    assert_eq!(
        driver.task_write_history(),
        TaskWriteHistory::RolledBackAttempt
    );

    let ok_write = driver.execute_turn(
        Mode::Write,
        "UPDATE pop_facilities SET pop_code = 'NRT-05' WHERE facility_id = 1;",
        |_| unreachable!(),
    );
    assert!(ok_write.ok, "{ok_write:?}");
    assert_eq!(driver.task_write_history().committed_count(), 1);
    assert!(driver.task_write_history().has_committed_write());

    driver.begin_new_task();
    assert_eq!(driver.task_write_history(), TaskWriteHistory::Clean);
    assert_eq!(driver.task_db_reads_executed(), 0);
}

#[test]
fn wave6_readonly_steward_non_latching_scoped_policy_columns_and_max_write_rows_restore() {
    // 1. Read-only sessions never latch write-governance `PendingAsk` or `Denied` when reading rows,
    //    keeping `Mode::Probe` and `Mode::Result` available; toggling `set_read_only(true -> false)`
    //    restores the original `max_write_rows = 1` ceiling instead of `usize::MAX`:
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (id INTEGER PRIMARY KEY, balance INT NOT NULL, tier TEXT NOT NULL);
         CREATE TABLE products (id INTEGER PRIMARY KEY, price INT NOT NULL, tier TEXT NOT NULL);
         CREATE TABLE \"order\" (\"index\" INTEGER PRIMARY KEY, note TEXT NOT NULL);
         INSERT INTO wallets VALUES (1, 100, 'ASK'), (2, 200, 'DENY');
         INSERT INTO products VALUES (10, 50, 'ASK'), (20, 75, 'DENY');
         INSERT INTO \"order\" VALUES (1, 'initial');",
        1,
    )
    .unwrap()
    .with_steward_policy_columns(["wallets.tier"]);

    driver.set_read_only(true).unwrap();
    let ro_probe = driver.execute_turn(Mode::Probe, "DESCRIBE wallets;", |_| unreachable!());
    assert!(ro_probe.ok, "{ro_probe:?}");
    let ro_deny_read = driver.execute_turn(
        Mode::Read,
        "SELECT id, balance, tier FROM wallets WHERE id = 2;",
        |_| unreachable!(),
    );
    assert!(ro_deny_read.ok, "{ro_deny_read:?}");
    assert_eq!(
        driver.steward_auth(),
        StewardAuthState::NotRequired,
        "ReadOnly session must not latch StewardAuthState::Denied on SELECT"
    );
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe));
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));

    let ro_ask_read = driver.execute_turn(
        Mode::Read,
        "SELECT id, balance, tier FROM wallets WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(ro_ask_read.ok, "{ro_ask_read:?}");
    assert_eq!(
        driver.steward_auth(),
        StewardAuthState::NotRequired,
        "ReadOnly session must not latch StewardAuthState::PendingAsk on SELECT"
    );

    // Restore ReadWrite: `max_write_rows` must still be `1` (not `usize::MAX`!):
    driver.set_read_only(false).unwrap();
    assert_eq!(driver.max_write_rows(), 1);
    driver.mark_all_tables_probed().unwrap();
    driver.begin_new_task();

    let cap_obs = driver.execute_turn(
        Mode::Write,
        "UPDATE products SET price = 99;",
        |_| unreachable!(),
    );
    assert!(!cap_obs.ok, "2-row update on products must fail max_write_rows=1");
    assert!(cap_obs
        .error
        .as_deref()
        .unwrap_or_default()
        .contains("MaxWriteRowsExceeded"));

    // 2. Table-qualified `wallets.tier` never false-latches when reading `products.tier`,
    //    and DOES latch when reading `wallets.tier`:
    driver.begin_new_task();
    let prod_ask = driver.execute_turn(
        Mode::Read,
        "SELECT id, price, tier FROM products WHERE id = 10;",
        |_| unreachable!(),
    );
    assert!(prod_ask.ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);
    let prod_deny = driver.execute_turn(
        Mode::Read,
        "SELECT id, price, tier FROM products WHERE id = 20;",
        |_| unreachable!(),
    );
    assert!(prod_deny.ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::NotRequired);

    let wallet_ask = driver.execute_turn(
        Mode::Read,
        "SELECT id, balance, tier FROM wallets WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(wallet_ask.ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::PendingAsk);

    driver.begin_new_task();
    let wallet_deny = driver.execute_turn(
        Mode::Read,
        "SELECT id, balance, tier FROM wallets WHERE id = 2;",
        |_| unreachable!(),
    );
    assert!(wallet_deny.ok);
    assert_eq!(driver.steward_auth(), StewardAuthState::Denied);

    // 3. Reserved-keyword table `"order"` updates `table_versions` and `pending_verification_tables`
    //    under canonical unquoted `TableName("order")` (zero `"\"order\""` quote pollution):
    driver.begin_new_task();
    let ord_write = driver.execute_turn(
        Mode::Write,
        "UPDATE \"order\" SET note = 'updated' WHERE \"index\" = 1;",
        |_| unreachable!(),
    );
    assert!(ord_write.ok, "{ord_write:?}");
    assert_eq!(ord_write.table_versions.get(&TableName::from("order")), Some(&1));
    assert!(!ord_write.table_versions.contains_key(&TableName::from("\"order\"")));
    let ord_verify = driver.execute_turn(
        Mode::Read,
        "SELECT \"index\", note FROM \"order\" WHERE \"index\" = 1;",
        |_| unreachable!(),
    );
    assert!(ord_verify.ok);
    assert_eq!(
        ord_verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
}
