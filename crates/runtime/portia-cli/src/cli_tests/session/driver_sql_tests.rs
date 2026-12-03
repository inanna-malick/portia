use crate::*;
use portia_core::Mode;
use std::io;

#[test]
fn live_sqlite_daily_driver_supports_real_multi_table_joins_ctes_and_guards_writes() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, tier TEXT NOT NULL);
             CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL, total INT NOT NULL);
             INSERT INTO customers VALUES (1, 'Inanna', 'gold'), (2, 'Mira', 'silver');
             INSERT INTO orders VALUES (101, 1, 250), (102, 1, 150), (103, 2, 80);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    let schema = driver.inspect_schema().unwrap();
    assert_eq!(schema.len(), 2);

    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE customers, orders;", |_| unreachable!()).ok);

    // 1. Direct execution with ALLOW permits a bounded WRITE without a prior row read:
    let initial_write = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET total = 300 WHERE order_id = 101",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(initial_write.ok);
    assert_eq!(initial_write.rows_affected, 1);

    // 2. Complex real-world READ with CTE, JOIN, GROUP BY, COUNT(*), ORDER BY, LIMIT, and table aliases:
    let complex_read = driver.execute_turn(
        Mode::Read,
        "WITH gold_customers AS (SELECT id, name FROM customers WHERE tier = 'gold')
             SELECT c.name, o.order_id, o.total
             FROM orders AS o
             JOIN gold_customers AS c ON o.customer_id = c.id
             ORDER BY o.order_id ASC
             LIMIT 5",
        |_| Ok(portia_core::SessionInterruptReply::ClarifyAnswer(String::new())),
    );
    assert!(
        complex_read.ok,
        "complex read error: {:?}",
        complex_read.error
    );
    assert_eq!(complex_read.rows.len(), 2);

    // 3. Operator approval applies to all rows matched by the submitted SQL.
    let mass_write = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET total = 999 WHERE customer_id = 1",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(mass_write.ok);
    assert_eq!(mass_write.rows_affected, 2);

    let verify_mass = driver.execute_turn(Mode::Read,
        "SELECT total FROM orders WHERE customer_id = 1 ORDER BY order_id", |_| unreachable!());
    assert_eq!(verify_mass.rows, vec![vec![serde_json::json!(999)], vec![serde_json::json!(999)]]);

    // 4. With `--yolo`, bounded single-row UPDATE executes without invoking the confirmation callback:
    driver
        .set_write_policy(portia_core::SessionWritePolicy::YoloWrites)
        .unwrap();
    let single_write = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET total = 300 WHERE order_id = 101",
        |_| unreachable!("--yolo must not invoke ask_callback on Mode::Write"),
    );
    assert!(single_write.ok);
    assert_eq!(single_write.rows_affected, 1);

    // A second mutation remains blocked until a complete read verifies the submitted target.
    let stale_write = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET total = 350 WHERE order_id = 101",
        |_| unreachable!("--yolo must not invoke ask_callback on Mode::Write"),
    );
    assert!(!stale_write.ok && stale_write.write_commit_receipt.is_none());
    let verification = driver.execute_turn(Mode::Read,
        "SELECT total FROM orders WHERE order_id = 101", |_| unreachable!());
    assert_eq!(verification.rows, vec![vec![serde_json::json!(300)]]);
    assert!(driver.execute_turn(Mode::Write,
        "UPDATE orders SET total = 350 WHERE order_id = 101", |_| unreachable!()).write_commit_receipt.is_some());
}

#[test]
fn headless_kv_witness_does_not_survive_a_chat_only_reset_task() {
    for use_tui_runner in [
        false,
        #[cfg(feature = "tui")]
        true,
    ] {
        let mut worker = super::spawn_test_stdio_worker_for_turns(&[
            (Mode::Probe, "Inspect.", "SHOW TABLES;"),
            (Mode::Result, "Report.", "RETURN empty\nSummary: No tables."),
            (Mode::Ask, "Clarify.", "What topic?"),
            (Mode::Ask, "Clarify.", "What next?"),
        ]);
        let mut driver = LiveSqlSessionDriver::from_setup_sql(
            "",
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
        let mut events = Vec::new();
        let mut kv = portia_runtime::WarmKvSessionState::default();
        for (prompt, reset, expected) in
            [("Inspect.", true, true), ("Start over.", true, false), ("Continue.", false, false)]
        {
            if reset { kv.invalidate(&mut worker).unwrap(); }
            #[cfg(feature = "tui")]
            if use_tui_runner {
                crate::tui::run_live_worker_turn_sequence_into(
                    &mut driver,
                    &mut worker,
                    prompt,
                    2,
                    &mut kv,
                    None,
                    &mut events,
                    |_| unreachable!(),
                )
                .unwrap();
            }
            if !use_tui_runner {
                crate::worker::run_headless_epistemic_turn_sequence_into(
                    &mut driver,
                    &mut worker,
                    prompt,
                    2,
                    &mut kv,
                    &mut events,
                    |_| unreachable!(),
                )
                .unwrap();
            }
            assert_eq!(events[0].mode, Mode::Probe);
            assert_eq!(kv.has_tool_observation(), expected, "{prompt}");
        }
        assert_eq!(events.last().unwrap().mode, Mode::Ask);
    }
}

#[test]
fn headless_worker_reset_preserves_unverified_writes() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE stock (id INTEGER PRIMARY KEY, qty INTEGER);
         INSERT INTO stock VALUES (1, 5);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE stock;", |_| unreachable!()).ok);
    let write = driver.execute_turn(
        Mode::Write,
        "UPDATE stock SET qty = 7 WHERE id = 1",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(write.ok);
    let mut worker = super::spawn_test_stdio_worker_for_turns(&[]);
    let result = crate::worker::run_headless_epistemic_turn_sequence_with_widget_into(
        &mut driver,
        &mut worker,
        "Continue after resetting the worker.",
        1,
        &mut portia_runtime::WarmKvSessionState::default(),
        &mut Vec::new(),
        |_, _| unreachable!("worker has no scripted turns"),
    );
    assert!(result.is_err());
    assert!(driver.has_unverified_writes());
}

#[test]
fn driver_rejects_missing_db_without_creating_file_and_enforces_read_only_and_eof_guards() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let missing_path = tmp_dir.path().join("does_not_exist.sqlite");
    assert!(!missing_path.exists());

    // 1. Both access policies must error on a missing path and NEVER create an empty file:
    let err_ro = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(missing_path.clone()),
        portia_core::SessionWritePolicy::ReadOnly,
    )
        .err()
        .unwrap();
    assert!(err_ro
        .to_string()
        .contains("SQLite database file not found"));
    assert!(!missing_path.exists());

    let err_rw = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(missing_path.clone()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).err().unwrap();
    assert!(err_rw
        .to_string()
        .contains("SQLite database file not found"));
    assert!(!missing_path.exists());

    // 2. --read-only blocks Mode::Write while recording the attempted write in the observation:
    let mut ro_driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE items (id INTEGER PRIMARY KEY, val INT NOT NULL);
             INSERT INTO items VALUES (1, 10);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    ro_driver.set_read_only(true).unwrap();
    assert!(ro_driver.is_read_only());
    assert!(ro_driver.execute_turn(Mode::Probe, "DESCRIBE items;", |_| unreachable!()).ok);

    let read_obs =
        ro_driver.execute_turn(Mode::Read, "SELECT * FROM items;", |_| Ok(portia_core::SessionInterruptReply::ClarifyAnswer(String::new())));
    assert!(read_obs.ok);
    assert_eq!(read_obs.rows.len(), 1);

    let write_obs = ro_driver.execute_turn(
        Mode::Write,
        "UPDATE items SET val = 99 WHERE id = 1;",
        |_| Ok(portia_core::SessionInterruptReply::ClarifyAnswer(String::new())),
    );
    assert!(!write_obs.ok);
    assert!(write_obs
        .error
        .as_deref()
        .unwrap()
        .contains("ReadOnlySessionViolation"));
    assert_eq!(write_obs.db_version, 0);

    // 3. Unattended stdin EOF on [MODE: Ask] fails explicitly instead of silently returning empty/ALLOW:
    let mut eof_reader = io::Cursor::new(&b""[..]);
    let eof_err = read_interactive_ask_reply_from_reader(&mut eof_reader, "Approve write?", None)
        .unwrap_err();
    assert!(eof_err.to_string().contains("received EOF on stdin"));

    let mut blank_reader = io::Cursor::new(&b"   \n"[..]);
    let blank_err =
        read_interactive_ask_reply_from_reader(&mut blank_reader, "Approve write?", None)
            .unwrap_err();
    assert!(blank_err.to_string().contains("empty reply"));

    let mut valid_reader = io::Cursor::new(&b"DENY\n"[..]);
    let valid_reply =
        read_interactive_ask_reply_from_reader(&mut valid_reader, "Approve write?", None).unwrap();
    assert_eq!(valid_reply, portia_core::SessionInterruptReply::ClarifyAnswer("DENY".into()));

    let canned =
        read_interactive_ask_reply_from_reader(&mut eof_reader, "Approve write?", Some("ALLOW"))
            .unwrap();
    assert_eq!(canned, portia_core::SessionInterruptReply::ClarifyAnswer("ALLOW".into()));

    // 4. Explicit negations ("no", "DENY") and revision notes ("REVISE: ...", "DENY: not approved")
    //    on out-of-context `[MODE: Write]` confirmation must NEVER execute SQL:
    let write_mode = AskInteractionMode::WriteSqlConfirm {
        sql: "UPDATE items SET val = 99 WHERE id = 1;".to_string(),
    };
    for neg in ["no\n", "DENY\n"] {
        let mut rw_driver = LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, val INT NOT NULL);
             INSERT INTO items VALUES (1, 10);",
            portia_core::SessionWritePolicy::ConfirmWrites,
        )
        .unwrap();
        assert!(rw_driver.execute_turn(Mode::Probe, "DESCRIBE items;", |_| unreachable!()).ok);
        let mut neg_reader = io::Cursor::new(neg.as_bytes());
        let parsed_raw = read_interactive_ask_reply_from_reader_with_mode(
            &mut neg_reader,
            "UPDATE items SET val = 99 WHERE id = 1;",
            None,
            &write_mode,
        )
        .unwrap();
        let veto_obs = rw_driver.execute_turn(
            Mode::Write,
            "UPDATE items SET val = 99 WHERE id = 1;",
            |_| Ok(parsed_raw.clone()),
        );
        assert!(veto_obs.ok);
        assert_eq!(veto_obs.rows_affected, 0);
        assert_eq!(veto_obs.db_version, 0);
        assert_eq!(veto_obs.ask_reply, Some(AskUserReply::WriteVetoed));
        assert_eq!(
            rw_driver.write_confirm_state(),
            portia_core::WriteConfirmState::OperatorVetoed
        );
    }

    let mut rev_driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE items (id INTEGER PRIMARY KEY, val INT NOT NULL);
         INSERT INTO items VALUES (1, 10);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    assert!(rev_driver.execute_turn(Mode::Probe, "DESCRIBE items;", |_| unreachable!()).ok);
    let mut rev_reader = io::Cursor::new(&b"REVISE: keep val at 25 instead\n"[..]);
    let rev_raw = read_interactive_ask_reply_from_reader_with_mode(
        &mut rev_reader,
        "UPDATE items SET val = 99 WHERE id = 1;",
        None,
        &write_mode,
    )
    .unwrap();
    let rev_obs = rev_driver.execute_turn(
        Mode::Write,
        "UPDATE items SET val = 99 WHERE id = 1;",
        |_| Ok(rev_raw.clone()),
    );
    assert!(rev_obs.ok);
    assert_eq!(rev_obs.rows_affected, 0);
    assert_eq!(rev_obs.db_version, 0);
    assert_eq!(
        rev_obs.ask_reply,
        Some(AskUserReply::WriteRevised {
            operator_note: "keep val at 25 instead".to_string(),
        })
    );
    assert_eq!(
        rev_driver.write_confirm_state(),
        portia_core::WriteConfirmState::Ready
    );

    let mut empty_rev_reader = io::Cursor::new(&b"REVISE:   \n"[..]);
    let empty_rev_err = read_interactive_ask_reply_from_reader_with_mode(
        &mut empty_rev_reader,
        "UPDATE items SET val = 99 WHERE id = 1;",
        None,
        &write_mode,
    )
    .unwrap_err();
    assert!(empty_rev_err
        .to_string()
        .contains("Empty feedback note after"));

    // 5. Clarification prompts preserve free-text answers as `AskUserReply::Clarification`:
    let mut clarify_reader = io::Cursor::new(&b"use table wallets_archive\n"[..]);
    let clarify_raw = read_interactive_ask_reply_from_reader(
        &mut clarify_reader,
        "Which table should we query?",
        None,
    )
    .unwrap();
    let clarify_obs =
        ro_driver.execute_turn(Mode::Ask, "Which table should we query?", |_| {
            Ok(clarify_raw.clone())
        });
    assert!(clarify_obs.ok);
    assert_eq!(
        clarify_obs.ask_reply,
        Some(AskUserReply::Clarification {
            clarification: "use table wallets_archive".to_string(),
        })
    );
}
