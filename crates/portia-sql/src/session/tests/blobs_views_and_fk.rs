#![allow(unused_imports)]
use super::*;
use crate::{DbTarget, SqlxMultiDbBackend};
use portia_core::Mode;
use sqlx::sqlite::{SqliteConnectOptions, SqliteConnection};
use sqlx::{Connection as _, Executor as _};
use std::fmt::Write as _;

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

    let big_obs = driver.execute_turn(
        Mode::Read,
        "SELECT event_id, log_text, uuid_blob, raw_payload FROM big_events ORDER BY event_id;",
        |_| Ok("ALLOW".into()),
    );
    assert!(big_obs.ok);
    assert_eq!(big_obs.rows.len(), 2500);
    assert!(driver.session_last_read_rows().len() <= 64);

    let wire = format_observation_wire_chunk(&big_obs).unwrap();
    assert!(
        wire.len() < 48_000,
        "wire chunk blew budget: {} bytes",
        wire.len()
    );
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
    assert_eq!(
        parsed["returned_rows"],
        serde_json::json!(MAX_WIRE_OBSERVATION_ROWS)
    );
    assert_eq!(parsed["rows_truncated"], serde_json::json!(true));
    assert!(parsed["hint"]
        .as_str()
        .unwrap()
        .contains("Showing first 50 of 2500 rows"));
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
    assert_eq!(
        wire_rows[1]["uuid_blob"],
        serde_json::json!("<blob: 0 bytes>")
    );
    assert_eq!(wire_rows[1]["raw_payload"], serde_json::Value::Null);

    let wr = driver.execute_turn(
        Mode::Write,
        "UPDATE big_events SET log_text = 'patched' WHERE event_id = 2;",
        |_| Ok("ALLOW".into()),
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
    let mut concurrent_drv = LiveSqlSessionDriver::open(&db_path, 5).unwrap();
    concurrent_drv.mark_all_tables_probed().unwrap();
    let w2 = concurrent_drv.execute_turn(
        Mode::Write,
        "INSERT INTO loose VALUES (1, 'after-lock-wait');",
        |_| Ok("ALLOW".into()),
    );
    writer_handle.join().unwrap();
    assert!(
        w2.ok && w2.rows_affected == 1,
        "expected busy_timeout to wait out WAL lock: {w2:?}"
    );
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

    let mut mem_drv = LiveSqlSessionDriver::from_setup_sql(seed_sql, 5).unwrap();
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

    let mut opened_drv = LiveSqlSessionDriver::open_with_mode(tmp.path(), 5, false).unwrap();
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
    let mut clone_drv = LiveSqlSessionDriver::open(clone_file.path(), 5).unwrap();
    clone_drv.mark_all_tables_probed().unwrap();
    let obs_clone = clone_drv.execute_turn(
        Mode::Write,
        "INSERT INTO members VALUES (10, 999);",
        |_| unreachable!(),
    );
    assert!(!obs_clone.ok);
    assert_eq!(obs_opened.error, obs_clone.error);

    let mut ro_drv = LiveSqlSessionDriver::open_read_only(tmp.path()).unwrap();
    assert!(ro_drv.is_read_only());
    assert!(ro_drv.set_read_only(false).is_err());
}

#[test]
fn wide_30_row_text_read_truncates_cleanly_within_16kib_and_preserves_at_least_one_row() {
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

    let mut driver = LiveSqlSessionDriver::from_setup_sql(&setup, 10).unwrap();
    driver.mark_all_tables_probed().unwrap();

    let obs = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM wide_notes ORDER BY row_id;",
        |_| Ok("ALLOW".into()),
    );
    assert!(obs.ok);
    assert_eq!(obs.rows.len(), 30);

    let wire = format_observation_wire_chunk(&obs).unwrap();
    assert!(
        wire.len() <= MAX_WIRE_OBSERVATION_BYTES,
        "30-row wide Read exceeded 16 KiB cap: {} > {}",
        wire.len(),
        MAX_WIRE_OBSERVATION_BYTES
    );
    let json_body = wire
        .split("<tool_response>\n")
        .nth(1)
        .unwrap()
        .split("\n</tool_response>")
        .next()
        .unwrap();
    let parsed: serde_json::Value = serde_json::from_str(json_body).unwrap();
    assert_eq!(parsed["rows_truncated"], serde_json::json!(true));
    assert_eq!(parsed["row_count"], serde_json::json!(30));
    assert_eq!(parsed["total_rows_matched"], serde_json::json!(30));
    let kept = parsed["returned_rows"].as_u64().unwrap() as usize;
    assert!((1..30).contains(&kept), "expected 1..30 kept rows, got {kept}");
    assert_eq!(parsed["rows"].as_array().unwrap().len(), kept);
    assert!(parsed["hint"]
        .as_str()
        .unwrap()
        .contains(&format!("Showing first {kept} of 30 rows")));

    // Even when a single row exceeds 16 KiB on its own, non-empty Read keeps >= 1 row:
    let mut ultra_obs = obs.clone();
    ultra_obs.columns = (1..=45).map(|i| format!("wide_{i:02}")).collect();
    let wide_row: Vec<serde_json::Value> = (1..=45)
        .map(|_| serde_json::Value::String("x".repeat(480)))
        .collect();
    ultra_obs.rows = vec![wide_row.clone(), wide_row];
    let ultra_wire = format_observation_wire_chunk(&ultra_obs).unwrap();
    let ultra_json: serde_json::Value = serde_json::from_str(
        ultra_wire
            .split("<tool_response>\n")
            .nth(1)
            .unwrap()
            .split("\n</tool_response>")
            .next()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(ultra_json["rows_truncated"], serde_json::json!(true));
    assert_eq!(ultra_json["returned_rows"], serde_json::json!(1));
    assert_eq!(ultra_json["total_rows_matched"], serde_json::json!(2));
    assert_eq!(ultra_json["rows"].as_array().unwrap().len(), 1);

    // Probe observations cap cleanly within MAX_WIRE_PROBE_BYTES (32 KiB):
    let mut probe_obs = obs;
    probe_obs.mode = Mode::Probe;
    let probe_wire = format_observation_wire_chunk(&probe_obs).unwrap();
    assert!(probe_wire.len() <= MAX_WIRE_PROBE_BYTES);
}
