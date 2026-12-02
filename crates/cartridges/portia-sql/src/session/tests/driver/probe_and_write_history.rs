#![allow(unused_imports)]
use super::*;
use portia_core::{Mode, WriteConfirmState};

#[test]
fn distinct_read_drilldown_has_a_scaled_threshold_and_one_strike_repeats() {
    for probed_count in [1usize, 4] {
        let setup: String = (0..probed_count).map(|index| format!("CREATE TABLE t{index}(id INTEGER);")).collect();
        let mut driver = LiveSqlSessionDriver::from_setup_sql(
            &setup,
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
        driver.mark_all_tables_probed().unwrap();
        let threshold = 5.max(probed_count + 2);
        for index in 0..threshold {
            let sql = format!("SELECT id FROM t0 WHERE id = {index};");
            assert!(driver.execute_read(index.to_string(), &sql).ok);
            assert_eq!(driver.task_epistemic_phase().epoch_relations_saturated, index + 1 == threshold);
            if index == 0 {
                assert!(driver.execute_read("repeat".into(), &sql).ok);
                assert!(driver.task_epistemic_phase().unchanged_repeat_read_exhausted);
            }
        }
    }
}

#[test]
fn cursor_result_attaches_current_task_completed_select() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE sample(id INTEGER); INSERT INTO sample VALUES (1);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    driver.mark_all_tables_probed().unwrap();
    for (sql, kind) in [("SELECT id FROM sample;", "rows"), ("SELECT id FROM sample WHERE id = 2;", "empty")] {
        driver.begin_new_task();
        assert!(driver.execute_read("read".into(), sql).ok);
        let obs = driver.execute_turn(Mode::Result, &format!("RETURN {kind}\nSummary: Checked."), |_| unreachable!());
        assert_eq!(obs.resolved_result.unwrap().verified_sql.as_deref(), Some(sql));
    }
    driver.begin_new_task();
    assert!(driver.task().last_read.is_none());
}

#[test]
fn normalized_show_tables_and_describe_probe_commands_work_via_sqlx_multi_db_backend() {
    let mem_driver =
        LiveSqlSessionDriver::open(
            crate::DbTarget::SqliteMemory,
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
    assert_eq!(mem_driver.dialect(), crate::SqlDialectKind::Sqlite);
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE pop_facilities (facility_id INTEGER PRIMARY KEY, pop_code TEXT NOT NULL);
         CREATE VIEW v_pops AS SELECT facility_id, pop_code FROM pop_facilities;
         INSERT INTO pop_facilities VALUES (1, 'NRT-04'), (2, 'HND-02');",
        portia_core::SessionWritePolicy::ConfirmWrites,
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
        &[Mode::Probe, Mode::Read, Mode::Ask, Mode::Write]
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
    assert_eq!(pop_info.row_count, crate::TableRowCount::Exact(2));
    assert_eq!(view_info.row_count, crate::TableRowCount::Unknown);
}

#[test]
fn execute_probe_and_execute_read_are_structurally_disjoint_and_task_write_history_resets() {
    use crate::PendingWriteObligation;

    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE pop_facilities (facility_id INTEGER PRIMARY KEY, pop_code TEXT NOT NULL);
         INSERT INTO pop_facilities VALUES (1, 'NRT-04'), (2, 'HND-02');",
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();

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

    let undiscovered = driver.execute_turn(Mode::Read, "SELECT * FROM pop_facilities;", |_| unreachable!());
    assert!(!undiscovered.ok && driver.probed_table_names().is_empty());
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE pop_facilities;", |_| unreachable!()).ok);
    let probed = driver.probed_table_names();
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

    // 3. Mode::Read succeeds on SELECT without extending catalog discovery:
    let good_read = driver.execute_turn(
        Mode::Read,
        "SELECT facility_id, pop_code FROM pop_facilities ORDER BY facility_id;",
        |_| unreachable!(),
    );
    assert!(good_read.ok && good_read.rows.len() == 2);
    assert_eq!(driver.probed_table_names(), probed);

    // A later successful commit resolves a rollback. Starting a task resets both axes.
    assert_eq!(driver.task_epistemic_phase().pending_write, PendingWriteObligation::None);
    let duplicate_key = driver.execute_turn(
        Mode::Write,
        "UPDATE pop_facilities SET facility_id = 1 WHERE facility_id = 2;",
        |_| unreachable!(),
    );
    assert!(!duplicate_key.ok);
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
fn readonly_toggle_restores_yolo_policy_and_reserved_keyword_table_tracks_clean_epoch() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (id INTEGER PRIMARY KEY, balance INT NOT NULL, tier TEXT NOT NULL);
         CREATE TABLE products (id INTEGER PRIMARY KEY, price INT NOT NULL, tier TEXT NOT NULL);
         CREATE TABLE \"order\" (\"index\" INTEGER PRIMARY KEY, note TEXT NOT NULL);
         INSERT INTO wallets VALUES (1, 100, 'VIP'), (2, 200, 'HOLD');
         INSERT INTO products VALUES (10, 50, 'STD'), (20, 75, 'HOLD');
         INSERT INTO \"order\" VALUES (1, 'initial');",
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();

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

    driver.set_read_only(false).unwrap();
    assert!(driver.is_yolo());
    driver.mark_all_tables_probed().unwrap();
    driver.begin_new_task();

    let update = driver.execute_turn(
        Mode::Write,
        "UPDATE products SET price = 99;",
        |_| unreachable!(),
    );
    assert!(update.ok);
    assert_eq!(update.rows_affected, 2);
    let verified = driver.execute_turn(Mode::Read, "SELECT * FROM products;", |_| unreachable!());
    assert!(verified.ok);
    assert!(!driver.has_unverified_writes());

    // Reserved-keyword table `"order"` updates `table_versions` and `pending_write_verifications`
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
    use crate::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE sites(id INTEGER PRIMARY KEY, capacity INTEGER);
         CREATE TABLE crews(id INTEGER PRIMARY KEY);
         CREATE VIEW site_report AS SELECT id, capacity FROM sites;
         INSERT INTO sites VALUES(1, 12);",
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    let desc = driver.execute_turn(Mode::Probe, "DESCRIBE site_report;", |_| unreachable!());
    let desc_wire = format_observation_wire_chunk(&desc).unwrap();
    assert!(desc_wire.contains("-- view: site_report"), "{desc_wire}");
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Read));
    let base = driver.execute_turn(Mode::Probe, "DESCRIBE sites;", |_| unreachable!());
    let base_wire = format_observation_wire_chunk(&base).unwrap();
    assert!(base_wire.contains("CREATE TABLE sites ("), "{base_wire}");
    driver.mark_all_tables_probed().unwrap();
    let select = "SELECT id, capacity FROM site_report ORDER BY id;";
    let first_wire =
        format_observation_wire_chunk(&driver.execute_turn(Mode::Read, select, |_| unreachable!()))
            .unwrap();
    let ParsedSqlToolResponse::ReadOk {
        relation: first_rel,
        repeated_unchanged: first_rep,
        ..
    } = parse_sql_tool_response_wire(&first_wire).unwrap()
    else {
        panic!("expected ReadOk");
    };
    assert_eq!(
        first_rel.rows,
        vec![vec![crate::SqlScalar::Int(1), crate::SqlScalar::Int(12)]]
    );
    assert!(!first_rep);
    let repeat_obs = driver.execute_turn(Mode::Read, select, |_| unreachable!());
    let repeat_wire = format_observation_wire_chunk(&repeat_obs).unwrap();
    assert!(
        repeat_wire.contains("-- repeated unchanged read (1 rows; unread: crews)"),
        "{repeat_wire}"
    );
    let ParsedSqlToolResponse::ReadOk {
        relation: rep_rel,
        rows_truncated: rep_trunc,
        repeated_unchanged: rep_flag,
        ..
    } = parse_sql_tool_response_wire(&repeat_wire).unwrap()
    else {
        panic!("expected ReadOk");
    };
    assert!(rep_flag && !rep_trunc);
    assert_eq!(
        rep_rel.rows,
        vec![vec![crate::SqlScalar::Int(1), crate::SqlScalar::Int(12)]]
    );

    let pre_star = driver.execute_turn(Mode::Read, "SELECT * FROM sites;", |_| unreachable!());
    assert!(pre_star.ok, "{pre_star:?}");
    let noop_write = driver.execute_turn(
        Mode::Write,
        "UPDATE sites SET capacity = 12 WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(noop_write.ok && noop_write.db_version == 0, "{noop_write:?}");
    assert!(driver.task().last_read.is_none());
    assert_eq!(driver.task().invalidated_read_version, Some(pre_star.db_version));
    assert_eq!(
        noop_write.table_versions.get(&TableName::from("sites")),
        Some(&0)
    );
    assert!(
        matches!(
            driver.payload_grammar_spec(Mode::Read).unwrap(),
            portia_core::GrammarCartridgeSpec::LarkGrammar(ref g) if g.contains("sites")
        ),
        "post-write verification SELECT * must be unblocked after idempotent write"
    );
    assert!(driver.task_epistemic_phase().commit.awaiting_verification());
    let noop_verify = driver.execute_turn(Mode::Read, select, |_| unreachable!());
    assert_eq!(
        noop_verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert!(noop_verify.repeated_read.is_none());
    let noop_verify_wire = format_observation_wire_chunk(&noop_verify).unwrap();
    assert!(noop_verify_wire.contains("-- session_tx: committed UPDATE sites (1 row(s) affected)"));
    let ParsedSqlToolResponse::ReadOk {
        relation: nv_rel,
        repeated_unchanged: nv_rep,
        ..
    } = parse_sql_tool_response_wire(&noop_verify_wire).unwrap()
    else {
        panic!("expected ReadOk");
    };
    assert!(!nv_rep);
    assert_eq!(
        nv_rel.rows,
        vec![vec![crate::SqlScalar::Int(1), crate::SqlScalar::Int(12)]]
    );

    let noop_repeat_obs = driver.execute_turn(Mode::Read, select, |_| unreachable!());
    assert_eq!(
        noop_repeat_obs.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
    assert!(noop_repeat_obs.repeated_read.is_some());

    let write = driver.execute_turn(Mode::Write, "UPDATE sites SET capacity = 15 WHERE id = 1;", |_| unreachable!());
    assert!(write.ok, "{write:?}");
    assert!(driver.task_epistemic_phase().commit.awaiting_verification());
    let premature = driver.execute_turn(Mode::Result, "RETURN rows\nSummary: Done", |_| unreachable!());
    assert!(!premature.ok);
    let verification = driver.execute_turn(Mode::Read, select, |_| unreachable!());
    assert_eq!(verification.operation, Some(ObservationOperation::SqlRead(ReadPurpose::Verification)));
    assert!(!driver.task_epistemic_phase().commit.awaiting_verification());
    let ver_wire = format_observation_wire_chunk(&verification).unwrap();
    assert!(ver_wire.contains("-- session_tx: committed UPDATE sites (1 row(s) affected); UPDATE sites (1 row(s) affected)"));
    let ParsedSqlToolResponse::ReadOk {
        relation: ver_rel, ..
    } = parse_sql_tool_response_wire(&ver_wire).unwrap()
    else {
        panic!("expected ReadOk");
    };
    assert_eq!(
        ver_rel.rows,
        vec![vec![crate::SqlScalar::Int(1), crate::SqlScalar::Int(15)]]
    );
    driver.begin_new_task();
    let fresh_wire =
        format_observation_wire_chunk(&driver.execute_turn(Mode::Read, select, |_| unreachable!()))
            .unwrap();
    assert!(!fresh_wire.contains("-- session_tx:"));
    let ParsedSqlToolResponse::ReadOk {
        relation: fresh_rel,
        ..
    } = parse_sql_tool_response_wire(&fresh_wire).unwrap()
    else {
        panic!("expected ReadOk");
    };
    assert_eq!(
        fresh_rel.rows,
        vec![vec![crate::SqlScalar::Int(1), crate::SqlScalar::Int(15)]]
    );
}

#[test]
fn large_repeated_read_caps_inline_rows_at_sixteen_with_consistent_truncation_metadata() {
    use crate::session::observation::MAX_REPEATED_READ_INLINE_ROWS;
    use crate::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};

    let inserts: String = (1..=25)
        .map(|i| format!("INSERT INTO metrics VALUES({i}, {});", i * 10))
        .collect();
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        &format!("CREATE TABLE metrics(id INTEGER PRIMARY KEY, val INTEGER); {inserts}"),
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    driver.mark_all_tables_probed().unwrap();

    let sql = "SELECT id, val FROM metrics ORDER BY id;";
    let first_wire =
        format_observation_wire_chunk(&driver.execute_turn(Mode::Read, sql, |_| unreachable!()))
            .unwrap();
    let ParsedSqlToolResponse::ReadOk {
        relation: first_rel,
        rows_truncated: first_trunc,
        repeated_unchanged: first_rep,
        ..
    } = parse_sql_tool_response_wire(&first_wire).unwrap()
    else {
        panic!("expected ReadOk");
    };
    assert_eq!(first_rel.rows.len(), 25);
    assert!(!first_rep && !first_trunc);

    let second_wire =
        format_observation_wire_chunk(&driver.execute_turn(Mode::Read, sql, |_| unreachable!()))
            .unwrap();
    assert!(second_wire.contains("-- repeated unchanged read (25 rows)"));
    assert!(second_wire.contains("(showing 16 of 25 rows, truncated)"));
    let ParsedSqlToolResponse::ReadOk {
        relation: sec_rel,
        rows_truncated: sec_trunc,
        repeated_unchanged: sec_rep,
        ..
    } = parse_sql_tool_response_wire(&second_wire).unwrap()
    else {
        panic!("expected ReadOk");
    };
    assert!(sec_rep && sec_trunc);
    assert_eq!(sec_rel.rows.len(), MAX_REPEATED_READ_INLINE_ROWS);
    let committed = driver.execute_turn(Mode::Result, "RETURN rows\nSummary: Observed metrics.", |_| unreachable!());
    let committed = crate::TypedRelation::try_from(committed.resolved_result.unwrap().rows.as_slice()).unwrap();
    assert_eq!(committed, first_rel);
    assert_eq!(
        sec_rel.rows[0],
        vec![crate::SqlScalar::Int(1), crate::SqlScalar::Int(10)]
    );
}

#[test]
fn empty_catalog_result_requires_discovery_and_rejects_the_rows_cursor() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let empty = "RETURN empty\nSummary: No tables.";
    assert!(driver.payload_grammar_spec(Mode::Result).is_err());
    assert!(!driver.execute_turn(Mode::Result, empty, |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    assert!(driver.payload_grammar_spec(Mode::Result).is_ok());
    assert!(driver.execute_turn(Mode::Result, empty, |_| unreachable!()).ok);
    assert!(!driver.execute_turn(Mode::Result, "RETURN rows\nSummary: No tables.", |_| unreachable!()).ok);
}

#[test]
fn describe_only_unlocks_complete_blocks_and_omitted_tables_can_be_retried() {
    let column = "x".repeat(18_000);
    let setup = format!("CREATE TABLE first_table({column} TEXT); CREATE TABLE second_table({column} TEXT);");
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        &setup,
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let first = driver.execute_turn(Mode::Probe, "DESCRIBE first_table, second_table;", |_| unreachable!());
    let wire = format_observation_wire_chunk(&first).unwrap();
    assert!(first.ok && wire.len() <= MAX_WIRE_PROBE_BYTES);
    assert!(wire.contains("CREATE TABLE first_table"));
    assert!(!wire.contains("CREATE TABLE second_table"));
    assert!(wire.contains("-- (1 DESCRIBE blocks omitted due to wire budget)"));
    assert_eq!(driver.probed_table_names().len(), 1);
    assert!(driver.probed_table_names().contains(&TableName::from("first_table")));
    let retry = driver.execute_turn(Mode::Probe, "DESCRIBE second_table;", |_| unreachable!());
    assert!(retry.ok && retry.probe_wire_sql().unwrap().contains("CREATE TABLE second_table"));
    assert_eq!(driver.probed_table_names().len(), 2);
}

#[test]
fn describe_reserves_the_omission_notice_at_the_exact_budget_boundary() {
    let schema = crate::schema::TableSchema::new("test_table", vec![]);
    let block = render_describe_table_ddl_sketch(None, &schema);
    let exact_pair = block.len() * 2 + 2;
    let targets = [&schema; 3];
    assert_eq!(render_describe_tables_ddl_sketch(None, &targets[..2], exact_pair), ([block.as_str(); 2].join("\n\n"), 2));
    let (partial, emitted) = render_describe_tables_ddl_sketch(None, &targets, exact_pair);
    assert_eq!(emitted, 1);
    assert!(partial.ends_with("-- (2 DESCRIBE blocks omitted due to wire budget)"));
    assert!(partial.len() <= exact_pair);
    let setup = format!("CREATE TABLE too_wide({} TEXT);", "x".repeat(DESCRIBE_BODY_BYTES));
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        &setup,
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let obs = driver.execute_turn(Mode::Probe, "DESCRIBE too_wide;", |_| unreachable!());
    assert!(!obs.ok && obs.error.unwrap().contains("too_wide"));
    assert!(driver.probed_table_names().is_empty());
}

#[test]
fn observed_trigger_targets_and_direct_targets_have_independent_verification() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE routers (router_id INTEGER PRIMARY KEY, status TEXT NOT NULL);
         CREATE TABLE flap_events (flap_id INTEGER PRIMARY KEY AUTOINCREMENT, router_id INTEGER NOT NULL, note TEXT NOT NULL);
         CREATE TABLE notes (note_id INTEGER PRIMARY KEY, body TEXT NOT NULL);
         CREATE TRIGGER trg_router_flap AFTER UPDATE ON routers
         BEGIN
             INSERT INTO flap_events (router_id, note) VALUES (NEW.router_id, 'status:' || NEW.status);
         END;
         INSERT INTO routers VALUES (1, 'up');
         INSERT INTO notes VALUES (10, 'init');",
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    driver.mark_all_tables_probed().unwrap();

    // A trigger side effect is recorded on the receipt along with its direct target.
    let w1 = driver.execute_turn(
        Mode::Write,
        "UPDATE routers SET status = 'drained' WHERE router_id = 1;",
        |_| unreachable!(),
    );
    assert!(w1.ok, "{w1:?}");
    assert!(w1.write_commit_receipt.unwrap().mutated_tables.contains(&TableName::from("flap_events")));
    driver.begin_new_task();
    assert!(driver.has_unverified_writes());
    assert_eq!(driver.task_epistemic_phase().commit, crate::TaskCommitState::None);
    let w2 = driver.execute_turn(
        Mode::Write,
        "UPDATE notes SET body = 'acked' WHERE note_id = 10;",
        |_| unreachable!(),
    );
    assert!(w2.ok, "{w2:?}");
    assert!(driver.task_epistemic_phase().commit.awaiting_verification());

    // This read verifies the observed trigger effect from the previous task.
    let r_child_1 = driver.execute_turn(
        Mode::Read,
        "SELECT flap_id, note FROM flap_events WHERE router_id = 1;",
        |_| unreachable!(),
    );
    assert_eq!(
        r_child_1.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert!(driver.task_epistemic_phase().commit.awaiting_verification());

    // Repeating the identical `flap_events` read at the same `db_version` is `Candidate` (one-shot!)
    // and latches `repeated_read`:
    let r_child_2 = driver.execute_turn(
        Mode::Read,
        "SELECT flap_id, note FROM flap_events WHERE router_id = 1;",
        |_| unreachable!(),
    );
    assert_eq!(
        r_child_2.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
    assert!(r_child_2.repeated_read.is_some());

    // Reading the current target permits this task to finish while the first target remains pending.
    let r_notes = driver.execute_turn(
        Mode::Read,
        "SELECT note_id, body FROM notes WHERE note_id = 10;",
        |_| unreachable!(),
    );
    assert_eq!(
        r_notes.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert_eq!(driver.task_epistemic_phase().commit, crate::TaskCommitState::Verified);
    assert!(driver.has_unverified_writes());
    assert!(driver.execute_turn(Mode::Result, "RETURN rows\nSummary: Current notes.", |_| unreachable!()).ok);
    let other_member = driver.execute_turn(
        Mode::Read,
        "SELECT status FROM routers;",
        |_| unreachable!(),
    );
    assert_eq!(
        other_member.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert!(!driver.has_unverified_writes());
}

#[test]
fn prior_read_state_transitions_and_session_write_policy_rejects_invalid_combinations() {
    use portia_core::{PriorReadState, ResultRowPresence, SessionPolicyError, SessionWritePolicy};

    assert_eq!(
        SessionWritePolicy::try_from_dto_flags(true, true),
        Err(SessionPolicyError::ContradictoryReadOnlyAndYolo)
    );
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE sensors (id INTEGER PRIMARY KEY, reading INTEGER NOT NULL);
         INSERT INTO sensors VALUES (1, 42), (2, 84);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    driver.mark_all_tables_probed().unwrap();

    // 1. Fresh task starts in `PriorReadState::Unread`:
    assert_eq!(driver.task_epistemic_phase().prior_read, PriorReadState::Unread);

    // 2. Zero-row SELECT transitions `Unread -> Read(Empty)` and bounds `Result` to `(0, Some(0))`:
    let empty_obs = driver.execute_turn(
        Mode::Read,
        "SELECT id, reading FROM sensors WHERE id = 999;",
        |_| unreachable!(),
    );
    assert!(empty_obs.ok && empty_obs.rows.is_empty());
    let rows_action = portia_core::relay::TypedTurnAction::parse_for_mode(Mode::Result, "RETURN rows\nSummary: Observed rows.").unwrap();
    let empty_action = portia_core::relay::TypedTurnAction::parse_for_mode(Mode::Result, "RETURN empty\nSummary: No rows.").unwrap();
    assert!(!driver.execute_typed_action(&rows_action, |_| unreachable!()).ok);
    assert!(driver.execute_typed_action(&empty_action, |_| unreachable!()).ok);
    assert_eq!(
        driver.task_epistemic_phase().prior_read,
        PriorReadState::Read(ResultRowPresence::Empty)
    );
    assert_eq!(
        driver.payload_grammar_spec(Mode::Result).unwrap(),
        portia_core::GrammarCartridgeSpec::sql_result_commit_with_row_bounds(0, Some(0))
    );

    // 3. Non-empty SELECT transitions `Read(Empty) -> Read(NonEmpty)` and bounds `Result` to `(1, None)`:
    let nonempty_obs = driver.execute_turn(
        Mode::Read,
        "SELECT id, reading FROM sensors ORDER BY id;",
        |_| unreachable!(),
    );
    assert!(nonempty_obs.ok && nonempty_obs.rows.len() == 2);
    assert!(driver.execute_typed_action(&rows_action, |_| unreachable!()).ok);
    assert!(!driver.execute_typed_action(&empty_action, |_| unreachable!()).ok);
    assert_eq!(
        driver.task_epistemic_phase().prior_read,
        PriorReadState::Read(ResultRowPresence::NonEmpty)
    );
    assert_eq!(
        driver.payload_grammar_spec(Mode::Result).unwrap(),
        portia_core::GrammarCartridgeSpec::sql_result_commit_with_row_bounds(1, None)
    );

    // 4. `begin_new_task` resets `PriorReadState` cleanly back to `Unread`:
    driver.begin_new_task();
    assert_eq!(driver.task_epistemic_phase().prior_read, PriorReadState::Unread);

    // 5. ReadOnly session never coexists with `yolo == true`:
    driver.set_write_policy(SessionWritePolicy::ReadOnly).unwrap();
    assert!(driver.is_read_only());
    assert!(!driver.is_yolo());
    assert_eq!(driver.write_policy(), SessionWritePolicy::ReadOnly);
}

#[test]
fn readonly_opened_session_is_monotonically_locked_and_cannot_escalate_via_set_read_only_false() {
    let mut ro_session = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT NOT NULL);
         INSERT INTO items VALUES (1, 'anchor');",
        SessionWritePolicy::ReadOnly,
    )
    .expect("open ReadOnly session from setup SQL");

    assert!(ro_session.is_read_only());
    assert!(ro_session.backend().is_read_only());

    // Attempting to escalate a `ReadOnly`-opened session via `set_read_only(false)`,
    // or an explicit writable policy must leave the session read-only:
    assert!(ro_session.set_read_only(false).is_err());
    assert!(ro_session
        .set_write_policy(SessionWritePolicy::ConfirmWrites)
        .is_err());

    assert!(ro_session.is_read_only());
    assert!(ro_session.backend().is_read_only());
    assert_eq!(ro_session.write_policy(), SessionWritePolicy::ReadOnly);
    assert!(!ro_session.legal_modes().unwrap().as_slice().contains(&Mode::Write));
}
