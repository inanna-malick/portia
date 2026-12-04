#![allow(unused_imports)]
use super::*;
use crate::{DbTarget, SqlxMultiDbBackend};
use portia_core::Mode;
use sqlx::sqlite::{SqliteConnectOptions, SqliteConnection};
use sqlx::{Connection as _, Executor as _};
use std::fmt::Write as _;

#[test]
fn describe_preserves_composite_constraint_order_and_unicode_checks() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE parent(p1 INTEGER, p2 INTEGER, PRIMARY KEY (p2, p1));
         CREATE TABLE child(a INTEGER, b INTEGER, ééé INTEGER CHECK (ééé > 0),
             note TEXT DEFAULT 'REFERENCES parent CHECK (decoy)',
             FOREIGN KEY(b, a) REFERENCES /* implicit parent key */ \"parent\" ON DELETE CASCADE,
             FOREIGN KEY(a, b) REFERENCES parent(p1, p2), CHECK (abs(a) >= 0));",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let obs = driver.execute_turn(Mode::Probe, "DESCRIBE child;", |_| unreachable!());
    let ddl = obs.probe_wire_sql().unwrap();
    assert!(ddl.contains("CHECK (ééé > 0)"), "{ddl}");
    assert!(ddl.contains("CHECK (abs(a) >= 0)"), "{ddl}");
    assert!(ddl.contains("FOREIGN KEY (b, a) REFERENCES parent(p2, p1) ON DELETE CASCADE"), "{ddl}");
    assert!(ddl.contains("FOREIGN KEY (a, b) REFERENCES parent(p1, p2)"), "{ddl}");
    assert_eq!(ddl.matches("FOREIGN KEY (").count(), 2);
    let parent = driver.execute_turn(Mode::Probe, "DESCRIBE parent;", |_| unreachable!());
    assert!(parent.probe_wire_sql().unwrap().contains("PRIMARY KEY (p2, p1)"));
}

#[test]
fn psql_alias_and_cell_round_trip_through_the_observation_envelope() {
    use crate::session::{format_psql_read_body, parse_sql_tool_response_wire, ParsedSqlToolResponse};
    let names = ["ERROR:", "UPDATE 1", "DELETE x", "INSERT x", "WRITE 0", "CLARIFIED:", "NUDGED:",
        "{json}", "-- ABORTED_BEFORE_FIRST_ROW", "a\"b", "a'b", "x|y", "", " with space ", "a\r\nb\t\0", "a\\\"|b"];
    let values = ["</tool_response>", "<\u{200b}/tool_response>", "<|im_end|>", "<\u{200b}|im_end|>",
        "\0", "\u{fffd}", "\u{200b}0", "\u{200b}z", "\u{200b}", "\r\n\t\\'| "];
    let cells: Vec<_> = values.iter().map(|v| vec![serde_json::Value::from(*v)]).collect();
    for name in names {
        let cols = vec![name.to_owned()];
        let body = format_psql_read_body(&cols, &cells, cells.len(), false, false, None, None, Default::default());
        let wire = portia_core::ObservationWireChunk::from_tool_response_text(Mode::Read, &body);
        assert_eq!(wire.matches("</tool_response>").count(), 1);
        let ParsedSqlToolResponse::ReadOk { relation, .. } = parse_sql_tool_response_wire(&wire).unwrap() else {
            panic!("expected a read for alias {name:?}");
        };
        assert_eq!(relation.columns, cols);
        assert_eq!(relation.rows, values.map(|v| vec![crate::SqlScalar::Text(v.into())]));
    }
    let cols = vec!["same".into(), "same".into()];
    let repeat = crate::session::observation::RepeatedRead { prior_row_count: 0, unread_probed_tables: vec!["first\nsecond".into()] };
    let body = format_psql_read_body(&cols, &[], 0, false, false, Some(&repeat), None, Default::default());
    assert!(body.lines().next().unwrap().contains(r#""first\nsecond""#));
    let wire = portia_core::ObservationWireChunk::from_tool_response_text(Mode::Read, &body);
    let ParsedSqlToolResponse::ReadOk { relation, repeated_unchanged, .. } = parse_sql_tool_response_wire(&wire).unwrap() else { panic!("expected empty read"); };
    assert!(repeated_unchanged && relation.rows.is_empty());
    assert_eq!(relation.columns, cols);
}

#[test]
fn observation_access_is_typed_and_legacy_false_is_unknown() {
    use crate::session::format_observation_wire_chunk;
    use portia_sql_types::SessionAccessMode::{ReadOnly, ReadWrite};
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE items (qty INTEGER);", portia_core::SessionWritePolicy::ConfirmWrites
    ).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let rw = driver.execute_turn(Mode::Read, "SELECT qty FROM items;", |_| unreachable!());
    assert!(rw.ok);
    assert_eq!(rw.session_access, Some(ReadWrite));
    assert_eq!(serde_json::to_value(&rw).unwrap()["session_access"], "read_write");
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE items (qty INTEGER);", portia_core::SessionWritePolicy::ReadOnly
    ).unwrap();
    let ro = driver.execute_turn(Mode::Probe, "DESCRIBE items;", |_| unreachable!());
    assert!(ro.ok);
    assert_eq!(ro.session_access, Some(ReadOnly));
    assert!(format_observation_wire_chunk(&ro).unwrap().contains("-- session_access: READ_ONLY"));
    let ask = driver.execute_turn(Mode::Ask, "Which item?", |_| {
        Ok(portia_core::SessionInterruptReply::PartialClarification("Describe the item.".into()))
    });
    assert!(ask.ok);
    assert_eq!(ask.session_access, None);
    let mut historical = serde_json::to_value(&ask).unwrap();
    assert!(historical.get("session_access").is_none());
    historical["session_read_only"] = false.into();
    assert_eq!(serde_json::from_value::<DriverObservation>(historical.clone()).unwrap().session_access, None);
    historical["session_read_only"] = true.into();
    assert!(serde_json::from_value::<DriverObservation>(historical).is_err());
    let mut legacy_probe = serde_json::to_value(&ro).unwrap();
    legacy_probe.as_object_mut().unwrap().remove("session_access");
    legacy_probe["session_read_only"] = true.into();
    assert_eq!(serde_json::from_value::<DriverObservation>(legacy_probe).unwrap().session_access, Some(ReadOnly));
    let mut rejected = driver.execute_turn(Mode::Read, "SELECT missing FROM items;", |_| unreachable!());
    assert!(!rejected.ok);
    assert_eq!(rejected.session_access, None);
    let mut old_error = serde_json::to_value(&rejected).unwrap();
    old_error["session_read_only"] = true.into();
    assert_eq!(serde_json::from_value::<DriverObservation>(old_error).unwrap().session_access, None);
    rejected.session_access = Some(ReadOnly);
    assert!(serde_json::to_value(&rejected).is_err());
}

#[test]
fn trailer_like_catalog_lines_are_not_lossy() {
    use crate::session::{format_observation_wire_chunk, parse_sql_tool_response_wire, ParsedSqlToolResponse};
    let exact = "-- session_access: READ_ONLY (writes disabled)";
    let mut wires = std::collections::BTreeSet::new();
    for catalog in ["-- sample".into(), format!("-- sample\n{exact}"), format!("-- sample\n{exact}\\"), exact.into()] {
        for read_only in [true, false] {
            let mut probe = DriverObservation::ok_probe("probe", 0, Default::default(), vec![], vec![], Default::default(), catalog.clone());
            probe.session_access = read_only.then_some(portia_sql_types::SessionAccessMode::ReadOnly);
            let wire = format_observation_wire_chunk(&probe).unwrap();
            assert_eq!(parse_sql_tool_response_wire(&wire).unwrap(), ParsedSqlToolResponse::ProbeOk { ddl_or_catalog: catalog.clone() });
            assert!(wires.insert(wire.to_string()));
        }
    }
    for suffix in ["-- session_access: OTHER", "-- session_access: READ_ONLY (writes disabled) ", "-- session_tx: committed UPDATE x (1 row(s) affected)"] {
        let catalog = format!("-- sample (2 rows)\n{suffix}");
        let wire = portia_core::ObservationWireChunk::from_tool_response_text(Mode::Probe, &catalog);
        assert_eq!(parse_sql_tool_response_wire(&wire).unwrap(), ParsedSqlToolResponse::ProbeOk { ddl_or_catalog: catalog });
    }
}

#[test]
fn transaction_identifiers_distinguish_newlines_from_literal_backslashes() {
    use crate::session::observation::CommittedWriteSummary;
    let mut obs = DriverObservation::ok_read("read", 0, Default::default(), vec![], vec![], None, Default::default());
    for (target, expected) in [("a\nb", r"a\nb"), (r"a\nb", r"a\\nb")] {
        obs = obs.with_task_committed_writes(vec![CommittedWriteSummary { op: Some(crate::SqlWriteOp::Update), target_table: Some(TableName::new(target)), rows_affected: 1 }]);
        let wire = format_observation_wire_chunk(&obs).unwrap();
        assert!(wire.lines().any(|line| line == format!("-- session_tx: committed UPDATE \"{expected}\" (1 row(s) affected)")));
    }
}

#[test]
fn read_byte_budget_accounts_for_escape_expansion_before_disclosing_a_row() {
    use crate::session::{format_psql_read_body, project_wire_read_cells, MAX_WIRE_OBSERVATION_BYTES};
    let columns = vec!["note".into()];
    let value = serde_json::Value::from("\u{200b}".repeat(512));
    let raw = vec![vec![value]; 16];
    let visible = project_wire_read_cells(&columns, &raw, 50, raw.len(), false, Default::default()).unwrap();
    assert!(!visible.is_empty() && visible.len() < raw.len());
    for (rows, fits) in [(visible.as_slice(), true), (&raw[..visible.len()+1], false)] {
        let body = format_psql_read_body(&columns, rows, raw.len(), true, false, None, None, Default::default());
        let wire = portia_core::ObservationWireChunk::from_tool_response_text(Mode::Read, &body);
        assert_eq!(wire.len() <= MAX_WIRE_OBSERVATION_BYTES, fits);
    }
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
                 tier_label TEXT NOT NULL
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
            "INSERT INTO big_events VALUES (1, '{huge_utf8}', {uuid_hex}, {blob_8k_hex}, 'OPEN'); "
        );
        setup.push_str("INSERT INTO big_events VALUES (2, 'short', X'', NULL, 'OPEN'); ");
        for id in 3..=2500i64 {
            let _ = write!(
                setup,
                "INSERT INTO big_events VALUES ({id}, 'event-row', {uuid_hex}, X'', 'OPEN'); "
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

    let mut driver = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(db_path.clone()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    driver.mark_all_tables_probed().unwrap();
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("v_vip_orders")));

    let small_obs = driver.execute_turn(
        Mode::Read,
        "SELECT \"index\", \"user-id\", \"first name\" FROM v_vip_orders;",
        |_| unreachable!(),
    );
    assert!(small_obs.ok && small_obs.rows.len() == 1);
    let small_wire = format_observation_wire_chunk(&small_obs).unwrap();
    let crate::session::ParsedSqlToolResponse::ReadOk {
        relation: small_rel,
        rows_truncated: small_trunc,
        ..
    } = crate::session::parse_sql_tool_response_wire(&small_wire).unwrap()
    else {
        panic!("expected ReadOk on small_wire: {small_wire}");
    };
    assert_eq!(small_rel.rows.len(), 1);
    assert!(!small_trunc);

    let big_obs = driver.execute_turn(
        Mode::Read,
        "SELECT event_id, log_text, uuid_blob, raw_payload FROM big_events ORDER BY event_id;",
        |_| unreachable!(),
    );
    assert!(big_obs.ok);
    assert_eq!(big_obs.rows.len(), 2500);
    assert!(driver.session_last_read_rows().len() <= 64);

    let wire = format_observation_wire_chunk(&big_obs).unwrap();
    assert!(wire.len() < 48_000, "wire chunk blew budget: {} bytes", wire.len());
    assert!(wire.contains("(showing 50 of 2500 rows, truncated)"), "{wire}");
    let crate::session::ParsedSqlToolResponse::ReadOk {
        relation: big_rel,
        rows_truncated: big_trunc,
        ..
    } = crate::session::parse_sql_tool_response_wire(&wire).unwrap()
    else {
        panic!("expected ReadOk on big_obs: {wire}");
    };
    assert!(big_trunc);
    assert_eq!(big_rel.rows.len(), MAX_WIRE_OBSERVATION_ROWS);

    let crate::SqlScalar::Text(ref r0_text) = big_rel.rows[0][1] else {
        panic!("expected text cell");
    };
    assert!(r0_text.starts_with(&format!("{}🦀… [truncated, total ", "a".repeat(511))));
    assert_eq!(std::hint::black_box(MAX_WIRE_CELL_CHARS), 512);
    assert_eq!(
        big_rel.rows[0][2],
        crate::SqlScalar::Text("<blob: 16 bytes, hex=deadbeef0102030405060708090a0b0c>".into())
    );
    let crate::SqlScalar::Text(ref r0_blob8k) = big_rel.rows[0][3] else {
        panic!("expected 8KB blob summary string");
    };
    assert!(
        r0_blob8k.starts_with("<blob: 8192 bytes, sha256_prefix=") && r0_blob8k.ends_with('>'),
        "unexpected 8KB blob format: {r0_blob8k}"
    );
    assert_eq!(
        big_rel.rows[1][2],
        crate::SqlScalar::Text("<blob: 0 bytes>".into())
    );
    assert_eq!(big_rel.rows[1][3], crate::SqlScalar::Null);

    let wr = driver.execute_turn(
        Mode::Write,
        "UPDATE big_events SET log_text = 'patched' WHERE event_id = 2;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(wr.ok && wr.rows_affected == 1, "{wr:?}");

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
    let mut concurrent_drv = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(db_path.clone()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    concurrent_drv.mark_all_tables_probed().unwrap();
    let w2 = concurrent_drv.execute_turn(
        Mode::Write,
        "INSERT INTO loose VALUES (1, 'after-lock-wait');",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    writer_handle.join().unwrap();
    assert!(
        w2.ok && w2.rows_affected == 1,
        "expected busy_timeout to wait out WAL lock: {w2:?}"
    );
}

#[test]
fn unified_fk_enforcement_matches_across_from_setup_sql_open_with_mode_and_cloned_sandbox() {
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

    let yolo_5 = portia_core::SessionWritePolicy::YoloWrites;
    let mut mem_drv = LiveSqlSessionDriver::from_setup_sql(seed_sql, yolo_5).unwrap();
    mem_drv.mark_all_tables_probed().unwrap();
    let obs_mem = mem_drv.execute_turn(
        Mode::Write,
        "INSERT INTO members VALUES (10, 999);",
        |_| unreachable!(),
    );
    assert!(!obs_mem.ok, "expected FK rejection on from_setup_sql");
    assert!(obs_mem
        .error
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase()
        .contains("foreign key"));

    let mut opened_drv = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(tmp.path().into()),
        yolo_5,
    ).unwrap();
    opened_drv.mark_all_tables_probed().unwrap();
    let obs_opened = opened_drv.execute_turn(
        Mode::Write,
        "INSERT INTO members VALUES (10, 999);",
        |_| unreachable!(),
    );
    assert!(!obs_opened.ok);
    assert_eq!(obs_mem.error, obs_opened.error);

    let clone_file = tempfile::NamedTempFile::new().unwrap();
    crate::backend::clone_sqlite_via_sqlx_or_backup(tmp.path(), clone_file.path()).unwrap();
    let mut clone_drv = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(clone_file.path().into()),
        yolo_5,
    ).unwrap();
    clone_drv.mark_all_tables_probed().unwrap();
    let obs_clone = clone_drv.execute_turn(
        Mode::Write,
        "INSERT INTO members VALUES (10, 999);",
        |_| unreachable!(),
    );
    assert!(!obs_clone.ok);
    assert_eq!(obs_opened.error, obs_clone.error);

    let ro_drv = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(tmp.path().into()),
        portia_core::SessionWritePolicy::ReadOnly,
    ).unwrap();
    assert!(ro_drv.is_read_only());
}

#[test]
fn wire_budget_keeps_complete_rows_or_aborts_without_replacing_the_cursor() {
    use crate::session::{
        format_observation_wire_chunk, MAX_WIRE_OBSERVATION_BYTES, MAX_WIRE_PROBE_BYTES,
    };

    let col_defs: Vec<String> = (1..=25).map(|i| format!("col_{i:02} TEXT NOT NULL")).collect();
    let mut setup = format!(
        "CREATE TABLE wide_notes (row_id INTEGER PRIMARY KEY, {}); BEGIN; ",
        col_defs.join(", ")
    );
    let cell_text = "w".repeat(320);
    for row_id in 1..=30 {
        let vals: Vec<String> = (1..=25).map(|i| format!("'{row_id}_{i:02}_{cell_text}'")).collect();
        let _ = write!(
            setup,
            "INSERT INTO wide_notes VALUES ({row_id}, {}); ",
            vals.join(", ")
        );
    }
    setup.push_str("COMMIT;");

    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        &setup,
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    driver.mark_all_tables_probed().unwrap();

    let obs = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM wide_notes ORDER BY row_id;",
        |_| unreachable!(),
    );
    assert!(obs.ok && obs.rows.len() == 30);

    let wire = format_observation_wire_chunk(&obs).unwrap();
    let mut with_trailers = obs.clone();
    let receipt: crate::WriteCommitReceipt = serde_json::from_value(serde_json::json!({
        "db_version_before": 0, "db_version_after": 1, "rows_affected": 1, "mutated_tables": ["wide_notes"]
    })).unwrap();
    assert!(receipt.op.is_none() && receipt.target_table.is_none());
    with_trailers.session_access = Some(portia_sql_types::SessionAccessMode::ReadOnly);
    with_trailers = with_trailers.with_task_committed_writes(vec![(&receipt).into(); 40]);
    let bounded = format_observation_wire_chunk(&with_trailers).unwrap();
    assert!(bounded.len() <= MAX_WIRE_OBSERVATION_BYTES);
    let tx = bounded.lines().find(|line| line.starts_with("-- session_tx: ")).unwrap();
    assert!(tx.contains("WRITE wide_notes (1 row(s) affected)") && tx.chars().count() <= 240);
    assert_eq!(crate::session::parse_sql_tool_response_wire(&bounded), crate::session::parse_sql_tool_response_wire(&wire));
    assert!(wire.len() <= MAX_WIRE_OBSERVATION_BYTES);
    let crate::session::ParsedSqlToolResponse::ReadOk {
        relation: wide_rel,
        rows_truncated: wide_trunc,
        ..
    } = crate::session::parse_sql_tool_response_wire(&wire).unwrap()
    else {
        panic!("expected ReadOk on wide_notes: {wire}");
    };
    assert!(wide_trunc);
    let kept = wide_rel.rows.len();
    assert!((1..30).contains(&kept));
    assert!(wire.contains(&format!("(showing {kept} of 30 rows, truncated)")));

    let prior = driver.session_last_read().unwrap().clone();
    let large_value = "x".repeat(480);
    let fields = (1..=45).map(|index| format!("'{large_value}' AS wide_{index}"))
        .collect::<Vec<_>>().join(", ");
    for sql in [format!("SELECT {fields} FROM wide_notes LIMIT 2;"),
                format!("SELECT row_id AS \"{}\" FROM wide_notes WHERE row_id < 0;", "h".repeat(MAX_WIRE_OBSERVATION_BYTES))] {
        let oversized = driver.execute_turn(Mode::Read, &sql, |_| unreachable!());
        assert!(oversized.ok, "{:?}", oversized.error);
        assert!(oversized.read_completeness.unwrap().is_aborted_before_first_row());
        let wire = format_observation_wire_chunk(&oversized).unwrap();
        assert!(wire.len() <= MAX_WIRE_OBSERVATION_BYTES);
        assert!(!wire.contains("(0 rows)"));
        assert!(matches!(crate::session::parse_sql_tool_response_wire(&wire).unwrap(),
            crate::session::ParsedSqlToolResponse::ReadAbortedBeforeFirstRow { .. }));
        assert_eq!(driver.session_last_read(), Some(&prior));
    }
    let commit = driver.execute_turn(Mode::Result, "RETURN rows\nSummary: Previously observed rows.", |_| unreachable!());
    assert_eq!(commit.resolved_result.unwrap().rows.len(), kept);

    let probe_obs = driver.execute_turn(Mode::Probe, "DESCRIBE wide_notes;", |_| unreachable!());
    let probe_wire = format_observation_wire_chunk(&probe_obs).unwrap();
    assert!(probe_wire.len() <= MAX_WIRE_PROBE_BYTES);
}

#[test]
fn rollback_hints_only_follow_disclosed_foreign_key_edges() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE roots(id INTEGER PRIMARY KEY);
         CREATE TABLE links(id INTEGER PRIMARY KEY, root_id INTEGER REFERENCES roots(id) ON DELETE CASCADE);
         CREATE TABLE blockers(id INTEGER PRIMARY KEY, link_id INTEGER REFERENCES links(id) ON DELETE RESTRICT);
         INSERT INTO roots VALUES (1);
         INSERT INTO links VALUES (2,1);
         INSERT INTO blockers VALUES (3,2);",
        portia_core::SessionWritePolicy::YoloWrites,
    ).unwrap();
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE roots;", |_| unreachable!()).ok);
    let sql = "DELETE FROM roots WHERE id = 1;";
    let before = driver.execute_turn(Mode::Write, sql, |_| unreachable!());
    let first = before.error.as_deref().unwrap();
    assert!(first.contains("links.root_id -> id"), "{first}");
    assert!(!first.contains("blockers"), "{first}");
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE links;", |_| unreachable!()).ok);
    driver.begin_new_task();
    let after = driver.execute_turn(Mode::Write, sql, |_| unreachable!());
    let second = after.error.as_deref().unwrap();
    assert!(second.contains("roots --ON DELETE CASCADE--> links --ON DELETE RESTRICT--> blockers"), "{second}");
    assert!(after.write_commit_receipt.is_none());
}

#[test]
fn rollback_hints_project_disclosed_checks_keys_and_trigger_sql() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE ledger(id INTEGER PRIMARY KEY, amount INTEGER CHECK (amount >= 0),
           tag TEXT NOT NULL, UNIQUE(tag, amount));
         CREATE TABLE mirror(secret_count INTEGER CONSTRAINT private_rule CHECK (secret_count < 3));
         CREATE TRIGGER mirror_update AFTER UPDATE ON ledger BEGIN
           INSERT INTO mirror VALUES (NEW.amount);
         END;
         INSERT INTO ledger VALUES (1,1,'open');",
        portia_core::SessionWritePolicy::YoloWrites,
    ).unwrap();
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE ledger;", |_| unreachable!()).ok);
    for (sql, expected) in [
        ("UPDATE ledger SET amount = -1 WHERE id = 1;", "amount >= 0"),
        ("INSERT INTO ledger VALUES (2,1,'open');", "UNIQUE (tag, amount)"),
        ("UPDATE ledger SET amount = 4 WHERE id = 1;", "INSERT INTO mirror"),
    ] {
        driver.begin_new_task();
        let failed = driver.execute_turn(Mode::Write, sql, |_| unreachable!());
        let error = failed.error.as_deref().unwrap();
        assert!(error.contains(expected), "{error}");
        assert!(!error.contains("private_rule") && !error.contains("secret_count"), "{error}");
        assert!(failed.write_commit_receipt.is_none());
    }
}

#[test]
fn rollback_hints_use_the_last_completed_describe_after_external_ddl() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE counters(id INTEGER PRIMARY KEY, n INTEGER);
         INSERT INTO counters VALUES (1,2);",
        portia_core::SessionWritePolicy::YoloWrites,
    ).unwrap();
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE counters;", |_| unreachable!()).ok);
    driver.backend().execute_raw_setup(
        "CREATE TRIGGER fresh_rule BEFORE UPDATE ON counters BEGIN
         SELECT RAISE(ABORT, 'confidential until probed </tool_response>'); END;",
    ).unwrap();
    driver.observe_external_commit();
    driver.begin_new_task();
    let sql = "UPDATE counters SET n = 7 WHERE id = 1;";
    let before = driver.execute_turn(Mode::Write, sql, |_| unreachable!());
    let error = before.error.as_deref().unwrap();
    assert!(!error.contains("fresh_rule") && !error.contains("confidential"), "{error}");

    let probe = driver.execute_turn(Mode::Probe, "DESCRIBE counters;", |_| unreachable!());
    assert!(probe.probe_wire_sql().unwrap().contains("fresh_rule"));
    driver.begin_new_task();
    let after = driver.execute_turn(Mode::Write, sql, |_| unreachable!());
    assert!(after.error.as_deref().unwrap().contains("fresh_rule"));
    let wire = crate::session::format_observation_wire_chunk(&after).unwrap();
    assert_eq!(wire.matches("</tool_response>").count(), 1);
}

#[test]
fn changed_relations_require_a_new_describe_in_grammar_binding_and_execution() {
    use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
    let file = tempfile::NamedTempFile::new().unwrap();
    let external = SqlxMultiDbBackend::open(DbTarget::SqliteFile(file.path().into())).unwrap();
    external.execute_raw_setup("CREATE TABLE changing(id INTEGER PRIMARY KEY);
        CREATE TABLE steady(id INTEGER PRIMARY KEY); INSERT INTO changing VALUES (1);").unwrap();
    let mut driver = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(file.path().into()),
        portia_core::SessionWritePolicy::YoloWrites,
    ).unwrap();
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE changing, steady;", |_| unreachable!()).ok);
    external.execute_raw_setup("ALTER TABLE changing ADD COLUMN sealed_amount INTEGER DEFAULT 17;").unwrap();

    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();
    let admitted = |driver: &LiveSqlSessionDriver, mode, sql: &str| {
        let portia_core::GrammarCartridgeSpec::LarkGrammar(lark) = driver.payload_grammar_spec(mode).unwrap() else {
            panic!("expected a mounted SQL grammar")
        };
        GrammarVerifier::new(tokenizer.clone(), GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(lark))).unwrap()
            .verify_string_greedy(&format!("{sql}\n</sql>")).unwrap().is_accepted()
    };
    assert!(admitted(&driver, Mode::Probe, "DESCRIBE changing;"));
    let read = "SELECT sealed_amount FROM changing;";
    let write = "UPDATE changing SET sealed_amount = 23 WHERE id = 1;";
    assert!(!admitted(&driver, Mode::Read, read));
    assert!(!admitted(&driver, Mode::Write, write));
    for (mode, sql) in [
        (Mode::Read, "SELECT * FROM changing;"),
        (Mode::Read, read),
        (Mode::Write, write),
        (Mode::Write, "INSERT INTO steady(id) SELECT sealed_amount FROM changing;"),
    ] {
        let rejected = driver.execute_turn(mode, sql, |_| unreachable!());
        assert!(!rejected.ok && rejected.write_commit_receipt.is_none(), "{rejected:?}");
    }
    assert!(driver.execute_turn(Mode::Read, "SELECT id FROM steady;", |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    assert!(!driver.execute_turn(Mode::Read, "SELECT * FROM changing;", |_| unreachable!()).ok);
    let describe = driver.execute_turn(Mode::Probe, "DESCRIBE changing;", |_| unreachable!());
    assert!(describe.probe_wire_sql().unwrap().contains("sealed_amount"));
    assert!(admitted(&driver, Mode::Read, read));
    assert!(admitted(&driver, Mode::Write, write));
    assert!(driver.execute_turn(Mode::Read, read, |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Write, write, |_| unreachable!()).ok);
    let verified = driver.execute_turn(Mode::Read, read, |_| unreachable!());
    assert_eq!(verified.rows, vec![vec![serde_json::json!(23)]]);
}

#[test]
fn schema_change_while_waiting_for_approval_requires_redisclosure() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let external = SqlxMultiDbBackend::open(DbTarget::SqliteFile(file.path().into())).unwrap();
    external.execute_raw_setup("CREATE TABLE items(id INTEGER PRIMARY KEY); INSERT INTO items VALUES (1);").unwrap();
    let mut driver = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(file.path().into()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE items;", |_| unreachable!()).ok);
    let update = "UPDATE items SET id = 2 WHERE id = 1;";
    let rejected = driver.execute_turn(Mode::Write, update, |_| {
        external.execute_raw_setup("ALTER TABLE items ADD COLUMN unpublished INTEGER;")?;
        Ok(portia_core::SessionInterruptReply::ApproveWrite)
    });
    assert!(!rejected.ok && rejected.write_commit_receipt.is_none(), "{rejected:?}");
    assert!(!rejected.error.unwrap().contains("unpublished"));
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE items;", |_| unreachable!()).ok);
    let applied = driver.execute_turn(Mode::Write, update, |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
    assert!(applied.ok && applied.write_commit_receipt.is_some(), "{applied:?}");
}

#[test]
fn null_elimination_follows_the_inputs_to_the_sqlite_aggregate() {
    use crate::{NullElimination, session::{format_observation_wire_chunk, parse_sql_tool_response_wire, ParsedSqlToolResponse}};
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE t(id INTEGER PRIMARY KEY, g INTEGER, v INTEGER, s TEXT COLLATE NOCASE);
         INSERT INTO t VALUES (1,1,4,'b'), (2,1,NULL,NULL), (3,2,2,'A'), (4,2,6,'a');
         CREATE TABLE detail(id INTEGER PRIMARY KEY, val INTEGER);
         INSERT INTO detail VALUES(1,7);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    driver.mark_all_tables_probed().unwrap();
    for (sql, expected) in [
        ("SELECT AVG(v), SUM(v), MIN(v), MAX(v), COUNT(v) FROM t", true),
        ("SELECT COUNT(DISTINCT v) FROM t", true),
        ("SELECT id FROM t WHERE id > (SELECT AVG(v) FROM t)", true),
        ("SELECT id FROM t WHERE id IN (SELECT MIN(v) FROM t GROUP BY g)", true),
        ("SELECT g FROM (SELECT g, SUM(v) AS total FROM t GROUP BY g) AS totals WHERE total > 0", true),
        ("WITH counts AS (SELECT g, COUNT(DISTINCT v) AS n FROM t GROUP BY g) SELECT g FROM counts WHERE n > 1", true),
        ("SELECT g FROM t GROUP BY g HAVING SUM(v) > 100", true),
        ("SELECT g, SUM(v) FROM t GROUP BY g ORDER BY g", true),
        ("SELECT SUM(v) FILTER (WHERE id = 2) FROM t", true),
        ("SELECT SUM(v) FILTER (WHERE g = 2) FROM t", false),
        ("SELECT COUNT(detail.val) FROM t LEFT JOIN detail ON t.id = detail.id", true),
        ("SELECT SUM(v) FROM t WHERE id = 2", true),
        ("SELECT SUM(v) FROM t WHERE id = 200", false),
        ("SELECT AVG(v) FROM t WHERE v IS NOT NULL", false),
        ("SELECT SUM(COALESCE(v,0)) FROM t", false),
        ("SELECT COUNT(*) FROM t", false),
        ("SELECT min(v,2), max(v,2) FROM t", false),
        ("SELECT SUM(v) FROM t LIMIT 0", false),
        ("SELECT COUNT(CASE WHEN id = 2 THEN NULL ELSE abs(random() % 10) END) FROM t", true),
    ] {
        let obs = driver.execute_read("read".into(),sql);
        assert!(obs.ok, "{sql}: {:?}", obs.error);
        assert_eq!(obs.null_elimination == Some(NullElimination::Eliminated), expected, "{sql}");
        let wire = format_observation_wire_chunk(&obs).unwrap();
        assert_eq!(wire.lines().filter(|line| *line == NullElimination::WARNING).count(), usize::from(expected), "{sql}");
        let ParsedSqlToolResponse::ReadOk { null_elimination, .. } = parse_sql_tool_response_wire(&wire).unwrap() else { panic!("expected Read: {wire}") };
        assert_eq!(null_elimination == NullElimination::Eliminated, expected);
    }
    let line = NullElimination::WARNING;
    let sql = format!("SELECT '{line}' AS \"{line}\"");
    let obs = driver.execute_read("literal".into(), &sql);
    assert!(obs.ok, "{:?}", obs.error);
    let wire = format_observation_wire_chunk(&obs).unwrap();
    assert!(!wire.lines().any(|text| text == line));
    let ParsedSqlToolResponse::ReadOk { null_elimination, relation, .. } = parse_sql_tool_response_wire(&wire).unwrap() else { panic!("expected Read") };
    assert_eq!(null_elimination, NullElimination::Unobserved);
    assert_eq!(relation.columns, [line]);
    let mut probe = DriverObservation::ok_probe("ddl", 0, Default::default(), vec![], vec![], Default::default(), format!("-- catalog\n{line}"));
    probe.session_access = Some(portia_sql_types::SessionAccessMode::ReadOnly);
    let encoded = format_observation_wire_chunk(&probe).unwrap();
    assert_eq!(parse_sql_tool_response_wire(&encoded).unwrap(), ParsedSqlToolResponse::ProbeOk { ddl_or_catalog: format!("-- catalog\n{line}") });
    let obs = driver.execute_read("collation".into(), "SELECT MIN(s), MAX(s), COUNT(DISTINCT s) FROM t");
    assert!(obs.ok, "{:?}", obs.error);
    assert_eq!(obs.null_elimination, Some(NullElimination::Eliminated));
    assert_eq!(obs.rows[0], vec![serde_json::json!("A"), serde_json::json!("b"), serde_json::json!(2)]);
    assert_eq!(obs.columns, ["MIN(s)", "MAX(s)", "COUNT(DISTINCT s)"]);
    let ordered = driver.backend().query_readonly(
        "SELECT g, SUM( v ) FROM t GROUP BY g ORDER BY \"SUM( v )\" DESC", Default::default(), None,
    ).unwrap();
    assert_eq!(ordered.rows[0][0], serde_json::json!(2));
    assert_eq!(ordered.null_elimination, NullElimination::Eliminated);
    let predicate = driver.execute_read("collation".into(), "SELECT MIN(s) = 'a' FROM t");
    assert_eq!(predicate.rows, vec![vec![serde_json::json!(0)]]);
    assert_eq!(predicate.null_elimination, Some(NullElimination::Eliminated));
}
