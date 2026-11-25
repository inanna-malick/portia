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

    let mut driver = LiveSqlSessionDriver::from_setup_sql_with_policy(
        "CREATE TABLE pop_facilities (facility_id INTEGER PRIMARY KEY, pop_code TEXT NOT NULL);
         INSERT INTO pop_facilities VALUES (1, 'NRT-04'), (2, 'HND-02');",
        portia_core::SessionWritePolicy::YoloWrites {
            max_write_rows: std::num::NonZeroUsize::new(1).unwrap(),
        },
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
    let mut driver = LiveSqlSessionDriver::from_setup_sql_with_policy(
        "CREATE TABLE wallets (id INTEGER PRIMARY KEY, balance INT NOT NULL, tier TEXT NOT NULL);
         CREATE TABLE products (id INTEGER PRIMARY KEY, price INT NOT NULL, tier TEXT NOT NULL);
         CREATE TABLE \"order\" (\"index\" INTEGER PRIMARY KEY, note TEXT NOT NULL);
         INSERT INTO wallets VALUES (1, 100, 'VIP'), (2, 200, 'HOLD');
         INSERT INTO products VALUES (10, 50, 'STD'), (20, 75, 'HOLD');
         INSERT INTO \"order\" VALUES (1, 'initial');",
        portia_core::SessionWritePolicy::YoloWrites {
            max_write_rows: std::num::NonZeroUsize::new(1).unwrap(),
        },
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
    use serde_json::{json, Value};
    fn wire(obs: &DriverObservation) -> Value {
        let chunk = format_observation_wire_chunk(obs).unwrap();
        let (_, body) = chunk.split_once("<tool_response>\n").unwrap();
        serde_json::from_str(body.split_once("\n</tool_response>").unwrap().0).unwrap()
    }
    let mut driver = LiveSqlSessionDriver::from_setup_sql_with_policy(
        "CREATE TABLE sites(id INTEGER PRIMARY KEY, capacity INTEGER);
         CREATE TABLE crews(id INTEGER PRIMARY KEY);
         CREATE VIEW site_report AS SELECT id, capacity FROM sites;
         INSERT INTO sites VALUES(1, 12);",
        portia_core::SessionWritePolicy::YoloWrites {
            max_write_rows: std::num::NonZeroUsize::new(1).unwrap(),
        },
    )
    .unwrap();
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

    // A value-idempotent UPDATE (`SET capacity = 12` when already `12`) still commits (`affected = 1`),
    // keeps `db_version` unchanged (`0` net DB changes so `TurnCycleDetector` keeps `Mode::Write` armed)
    // while clearing `seen_reads_at_version` so `SELECT *` verification is unblocked, and places `sites`
    // in `pending_write_verifications` + `unverified_mutated_tables` for one-shot `ReadPurpose::Verification`:
    let pre_star = driver.execute_turn(Mode::Read, "SELECT * FROM sites;", |_| unreachable!());
    assert!(pre_star.ok, "{pre_star:?}");
    let noop_write = driver.execute_turn(
        Mode::Write,
        "UPDATE sites SET capacity = 12 WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(noop_write.ok && noop_write.db_version == 0, "{noop_write:?}");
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

    let noop_repeat = wire(&driver.execute_turn(Mode::Read, select, |_| unreachable!()));
    assert_eq!(noop_repeat["purpose"], "candidate");
    assert_eq!(noop_repeat["already_observed_unchanged"], true);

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
    let mut driver = LiveSqlSessionDriver::from_setup_sql_with_policy(
        &format!("CREATE TABLE metrics(id INTEGER PRIMARY KEY, val INTEGER); {inserts}"),
        portia_core::SessionWritePolicy::YoloWrites {
            max_write_rows: std::num::NonZeroUsize::new(1).unwrap(),
        },
    )
    .unwrap();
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

#[test]
fn cnf_write_verification_discharges_trigger_clause_from_either_table_with_one_shot_purpose() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql_with_policy(
        "CREATE TABLE routers (router_id INTEGER PRIMARY KEY, status TEXT NOT NULL);
         CREATE TABLE flap_events (flap_id INTEGER PRIMARY KEY AUTOINCREMENT, router_id INTEGER NOT NULL, note TEXT NOT NULL);
         CREATE TABLE notes (note_id INTEGER PRIMARY KEY, body TEXT NOT NULL);
         CREATE TRIGGER trg_router_flap AFTER UPDATE ON routers
         BEGIN
             INSERT INTO flap_events (router_id, note) VALUES (NEW.router_id, 'status:' || NEW.status);
         END;
         INSERT INTO routers VALUES (1, 'up');
         INSERT INTO notes VALUES (10, 'init');",
        portia_core::SessionWritePolicy::YoloWrites {
            max_write_rows: std::num::NonZeroUsize::new(5).unwrap(),
        },
    )
    .unwrap();
    driver.mark_all_tables_probed().unwrap();

    // Write 1 updates `routers` and triggers `flap_events` (`T_1 = {routers, flap_events}`);
    // Write 2 updates `notes` (`T_2 = {notes}`).
    let w1 = driver.execute_turn(
        Mode::Write,
        "UPDATE routers SET status = 'drained' WHERE router_id = 1;",
        |_| unreachable!(),
    );
    assert!(w1.ok, "{w1:?}");
    let w2 = driver.execute_turn(
        Mode::Write,
        "UPDATE notes SET body = 'acked' WHERE note_id = 10;",
        |_| unreachable!(),
    );
    assert!(w2.ok, "{w2:?}");
    assert!(driver.task_epistemic_phase().unverified_committed_write);

    // Reading ONLY `flap_events` verifies `T_1` (`ReadPurpose::Verification`), while `T_2` keeps
    // `unverified_committed_write == true`:
    let r_child_1 = driver.execute_turn(
        Mode::Read,
        "SELECT flap_id, note FROM flap_events WHERE router_id = 1;",
        |_| unreachable!(),
    );
    assert_eq!(
        r_child_1.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert!(driver.task_epistemic_phase().unverified_committed_write);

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

    // Reading `notes` discharges `T_2`, clearing `unverified_committed_write`:
    let r_notes = driver.execute_turn(
        Mode::Read,
        "SELECT note_id, body FROM notes WHERE note_id = 10;",
        |_| unreachable!(),
    );
    assert_eq!(
        r_notes.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert!(!driver.task_epistemic_phase().unverified_committed_write);
}

#[test]
fn prior_read_state_transitions_and_session_write_policy_rejects_invalid_combinations() {
    use portia_core::{PriorReadState, ResultRowPresence, SessionPolicyError, SessionWritePolicy};

    assert_eq!(
        SessionWritePolicy::try_from_dto_flags(true, true, None),
        Err(SessionPolicyError::ContradictoryReadOnlyAndYolo)
    );
    assert_eq!(
        SessionWritePolicy::try_from_dto_flags(false, false, Some(0)),
        Err(SessionPolicyError::ZeroMaxWriteRows)
    );
    assert!(LiveSqlSessionDriver::from_setup_sql("CREATE TABLE t (id INT PRIMARY KEY);", 0).is_err());

    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE sensors (id INTEGER PRIMARY KEY, reading INTEGER NOT NULL);
         INSERT INTO sensors VALUES (1, 42), (2, 84);",
        5,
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
    assert_eq!(
        driver.task_epistemic_phase().prior_read,
        PriorReadState::Read(ResultRowPresence::Empty)
    );
    assert_eq!(
        driver.payload_grammar_spec(Mode::Result).unwrap(),
        portia_core::ResultPayload::span_grammar_with_row_bounds(0, Some(0))
    );

    // 3. Non-empty SELECT transitions `Read(Empty) -> Read(NonEmpty)` and bounds `Result` to `(1, None)`:
    let nonempty_obs = driver.execute_turn(
        Mode::Read,
        "SELECT id, reading FROM sensors ORDER BY id;",
        |_| unreachable!(),
    );
    assert!(nonempty_obs.ok && nonempty_obs.rows.len() == 2);
    assert_eq!(
        driver.task_epistemic_phase().prior_read,
        PriorReadState::Read(ResultRowPresence::NonEmpty)
    );
    assert_eq!(
        driver.payload_grammar_spec(Mode::Result).unwrap(),
        portia_core::ResultPayload::span_grammar_with_row_bounds(1, None)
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
    let mut ro_session = LiveSqlSessionDriver::from_setup_sql_with_policy(
        "CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT NOT NULL);
         INSERT INTO items VALUES (1, 'anchor');",
        SessionWritePolicy::ReadOnly,
    )
    .expect("open ReadOnly session from setup SQL");

    assert!(ro_session.is_read_only());
    assert!(ro_session.backend().is_read_only());
    assert_eq!(ro_session.max_write_rows(), 0);

    // Attempting to escalate a `ReadOnly`-opened session via `set_read_only(false)`,
    // `set_write_policy`, or `set_max_write_rows` must fail closed while staying ReadOnly:
    assert!(ro_session.set_read_only(false).is_err());
    assert!(ro_session
        .set_write_policy(SessionWritePolicy::ConfirmWrites {
            max_write_rows: std::num::NonZeroUsize::new(5).unwrap(),
        })
        .is_err());
    assert!(ro_session.set_max_write_rows(5).is_err());

    assert!(ro_session.is_read_only());
    assert!(ro_session.backend().is_read_only());
    assert_eq!(ro_session.write_policy(), SessionWritePolicy::ReadOnly);
    assert!(!ro_session.legal_modes().unwrap().as_slice().contains(&Mode::Write));
}
