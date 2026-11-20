#![allow(unused_imports)]
use super::*;
use portia_core::{Mode, WriteConfirmState};

#[test]
fn normalized_show_tables_and_describe_probe_commands_work_via_sqlx_multi_db_backend() {
    let mem_driver =
        LiveSqlSessionDriver::open_target(crate::DbTarget::SqliteMemory, 5, false).unwrap();
    assert_eq!(mem_driver.dialect(), crate::SqlDialectKind::Sqlite);
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE pop_facilities (facility_id INTEGER PRIMARY KEY, pop_code TEXT NOT NULL);
         CREATE VIEW v_pops AS SELECT facility_id, pop_code FROM pop_facilities;
         INSERT INTO pop_facilities VALUES (1, 'NRT-04'), (2, 'HND-02');",
        5,
    )
    .unwrap();
    assert!(!driver.catalog_discovered());

    let show = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!());
    assert!(show.ok, "{show:?}");
    assert!(driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());
    assert_eq!(driver.task_probes_executed(), 1);
    assert_eq!(driver.task_db_reads_executed(), 0);
    assert!(!driver.task_data_observed());
    assert_eq!(driver.legal_modes().unwrap().as_slice(), &[Mode::Probe]);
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
    assert_eq!(driver.task_probes_executed(), 2);
    assert_eq!(driver.task_db_reads_executed(), 0);
    assert_eq!(
        driver.legal_modes().unwrap().as_slice(),
        &[Mode::Probe, Mode::Read, Mode::Write]
    );
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("pop_facilities")));
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("POP_FACILITIES")));
    assert_eq!(
        desc.columns,
        vec!["cid", "name", "type", "notnull", "pk", "has_default"]
    );
    assert_eq!(desc.rows.len(), 2);

    let full_schema = driver.inspect_schema().unwrap();
    let pop_info = full_schema.iter().find(|s| s.table_name == "pop_facilities").unwrap();
    let view_info = full_schema.iter().find(|s| s.table_name == "v_pops").unwrap();
    assert_eq!(pop_info.row_count, 2);
    assert_eq!(view_info.row_count, 0);
}

#[test]
fn execute_probe_and_execute_read_are_structurally_disjoint_and_task_write_history_resets() {
    use crate::PendingWriteObligation;

    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE pop_facilities (facility_id INTEGER PRIMARY KEY, pop_code TEXT NOT NULL);
         INSERT INTO pop_facilities VALUES (1, 'NRT-04'), (2, 'HND-02');",
        1,
    )
    .unwrap()
    .with_yolo(true);

    // 1. Mode::Probe rejects arbitrary SELECT queries:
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
    assert!(good_read.ok && good_read.rows.len() == 2);
    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());

    // A later successful commit resolves a rollback. Starting a task resets both axes.
    assert_eq!(driver.task_epistemic_phase().pending_write, PendingWriteObligation::None);
    let over_cap = driver.execute_turn(
        Mode::Write,
        "UPDATE pop_facilities SET pop_code = 'NRT-99';",
        |_| unreachable!(),
    );
    assert!(!over_cap.ok);
    assert_eq!(
        driver.task_epistemic_phase().pending_write,
        PendingWriteObligation::UnresolvedRollback
    );

    let ok_write = driver.execute_turn(
        Mode::Write,
        "UPDATE pop_facilities SET pop_code = 'NRT-05' WHERE facility_id = 1;",
        |_| unreachable!(),
    );
    assert!(ok_write.ok, "{ok_write:?}");
    assert_eq!(driver.task_writes_committed(), 1);
    assert!(driver.task_write_executed());

    driver.begin_new_task();
    assert_eq!(driver.task_epistemic_phase().pending_write, PendingWriteObligation::None);
    assert_eq!(driver.task_probes_executed(), 0);
    assert_eq!(driver.task_db_reads_executed(), 0);
    assert!(!driver.task_data_observed());
}

#[test]
fn readonly_toggle_restores_max_write_rows_and_reserved_keyword_table_tracks_clean_epoch() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (id INTEGER PRIMARY KEY, balance INT NOT NULL, tier TEXT NOT NULL);
         CREATE TABLE products (id INTEGER PRIMARY KEY, price INT NOT NULL, tier TEXT NOT NULL);
         CREATE TABLE \"order\" (\"index\" INTEGER PRIMARY KEY, note TEXT NOT NULL);
         INSERT INTO wallets VALUES (1, 100, 'VIP'), (2, 200, 'HOLD');
         INSERT INTO products VALUES (10, 50, 'STD'), (20, 75, 'HOLD');
         INSERT INTO \"order\" VALUES (1, 'initial');",
        1,
    )
    .unwrap()
    .with_yolo(true);

    driver.set_read_only(true).unwrap();
    let ro_probe = driver.execute_turn(Mode::Probe, "DESCRIBE wallets;", |_| unreachable!());
    assert!(ro_probe.ok, "{ro_probe:?}");
    let ro_read = driver.execute_turn(
        Mode::Read,
        "SELECT id, balance, tier FROM wallets WHERE id = 2;",
        |_| unreachable!(),
    );
    assert!(ro_read.ok);
    assert_eq!(driver.write_confirm_state(), WriteConfirmState::Ready);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe));
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));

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

    // Reserved-keyword table `"order"` updates `table_versions` and `pending_verification_tables`
    // under canonical unquoted `TableName("order")` (zero `"\"order\""` quote pollution):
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

#[test]
fn repeated_read_reports_prior_count_and_remaining_relations_until_the_epoch_changes() {
    use serde_json::{json, Value};
    fn wire(obs: &DriverObservation) -> Value {
        let chunk = format_observation_wire_chunk(obs).unwrap();
        let (_, body) = chunk.split_once("<tool_response>\n").unwrap();
        serde_json::from_str(body.split_once("\n</tool_response>").unwrap().0).unwrap()
    }
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE sites(id INTEGER PRIMARY KEY, capacity INTEGER);
         CREATE TABLE crews(id INTEGER PRIMARY KEY);
         CREATE VIEW site_report AS SELECT id, capacity FROM sites;
         INSERT INTO sites VALUES(1, 12);",
        1,
    ).unwrap().with_yolo(true);
    let desc = driver.execute_turn(Mode::Probe, "DESCRIBE site_report;", |_| unreachable!());
    assert_eq!(wire(&desc)["relation_kind"], "view");
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Read));
    let base = driver.execute_turn(Mode::Probe, "DESCRIBE sites;", |_| unreachable!());
    assert_eq!(wire(&base)["relation_kind"], "base_table");
    driver.mark_all_tables_probed().unwrap();
    let select = "SELECT id, capacity FROM site_report ORDER BY id;";
    let first = wire(&driver.execute_turn(Mode::Read, select, |_| unreachable!()));
    assert_eq!(first["rows"], json!([{"id": 1, "capacity": 12}]));
    assert!(first.get("already_observed_unchanged").is_none());
    let repeat = wire(&driver.execute_turn(Mode::Read, select, |_| unreachable!()));
    assert_eq!(repeat["rows"], json!([{"id": 1, "capacity": 12}]));
    assert_eq!(repeat["already_observed_unchanged"], true);
    assert_eq!(repeat["row_count"], 1);
    assert_eq!(repeat["prior_row_count"], 1);
    assert!(repeat.get("rows_truncated").is_none());
    assert_eq!(repeat["unread_probed_tables"], json!(["crews"]));

    // A no-op UPDATE that leaves cell values (and `db_version`) unchanged still places `sites`
    // in `pending_verification_tables`, so the post-write `Verification` read MUST preserve
    // actual `rows` and omit `already_observed_unchanged`:
    let noop_write = driver.execute_turn(
        Mode::Write,
        "UPDATE sites SET capacity = 12 WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(noop_write.ok && noop_write.db_version == 0, "{noop_write:?}");
    assert!(driver.task_epistemic_phase().unverified_committed_write);
    let noop_verify = driver.execute_turn(Mode::Read, select, |_| unreachable!());
    assert_eq!(
        noop_verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert!(noop_verify.repeated_read.is_none());
    let noop_verify_wire = wire(&noop_verify);
    assert_eq!(noop_verify_wire["purpose"], "verification");
    assert!(noop_verify_wire.get("already_observed_unchanged").is_none());
    assert_eq!(noop_verify_wire["rows"], json!([{"id": 1, "capacity": 12}]));

    let write = driver.execute_turn(Mode::Write, "UPDATE sites SET capacity = 15 WHERE id = 1;", |_| unreachable!());
    assert!(write.ok, "{write:?}");
    assert!(driver.task_epistemic_phase().unverified_committed_write);
    let premature = driver.execute_turn(Mode::Result, r#"{"rows":[{"capacity":12}],"summary":"Done"}"#, |_| unreachable!());
    assert!(!premature.ok);
    let verification = driver.execute_turn(Mode::Read, select, |_| unreachable!());
    assert_eq!(verification.operation, Some(ObservationOperation::SqlRead(ReadPurpose::Verification)));
    assert!(!driver.task_epistemic_phase().unverified_committed_write);
    assert_eq!(wire(&verification)["rows"], json!([{"id": 1, "capacity": 15}]));
    driver.begin_new_task();
    assert_eq!(wire(&driver.execute_turn(Mode::Read, select, |_| unreachable!()))["rows"], json!([{"id": 1, "capacity": 15}]));
}

#[test]
fn large_repeated_read_caps_inline_rows_at_sixteen_with_consistent_truncation_metadata() {
    use crate::session::observation::MAX_REPEATED_READ_INLINE_ROWS;
    use serde_json::{json, Value};

    fn wire(obs: &DriverObservation) -> Value {
        let chunk = format_observation_wire_chunk(obs).unwrap();
        let (_, body) = chunk.split_once("<tool_response>\n").unwrap();
        serde_json::from_str(body.split_once("\n</tool_response>").unwrap().0).unwrap()
    }

    let inserts: String = (1..=25)
        .map(|i| format!("INSERT INTO metrics VALUES({i}, {});", i * 10))
        .collect();
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        &format!("CREATE TABLE metrics(id INTEGER PRIMARY KEY, val INTEGER); {inserts}"),
        1,
    )
    .unwrap()
    .with_yolo(true);
    driver.mark_all_tables_probed().unwrap();

    let sql = "SELECT id, val FROM metrics ORDER BY id;";
    let first = wire(&driver.execute_turn(Mode::Read, sql, |_| unreachable!()));
    assert_eq!(first["row_count"], json!(25));
    assert_eq!(first["rows"].as_array().unwrap().len(), 25);
    assert!(first.get("already_observed_unchanged").is_none());
    assert!(first.get("rows_truncated").is_none());

    let second = wire(&driver.execute_turn(Mode::Read, sql, |_| unreachable!()));
    assert_eq!(second["already_observed_unchanged"], json!(true));
    assert_eq!(second["prior_row_count"], json!(25));
    assert_eq!(second["row_count"], json!(25));
    assert_eq!(second["total_rows_matched"], json!(25));
    assert_eq!(
        second["returned_rows"],
        json!(MAX_REPEATED_READ_INLINE_ROWS)
    );
    assert_eq!(second["rows_truncated"], json!(true));
    assert_eq!(
        second["rows"].as_array().unwrap().len(),
        MAX_REPEATED_READ_INLINE_ROWS
    );
    assert_eq!(second["rows"][0], json!({"id": 1, "val": 10}));
}
