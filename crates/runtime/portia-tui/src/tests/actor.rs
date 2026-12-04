use super::ui::temp_test_path;
use crate::{
    spawn_session_actor, InteractionItem, TuiSessionSnapshot, TwoPaneTuiState, UiToWorkerMsg,
    WorkerToUiEvent,
};
use portia_runtime::StdioQwenWorkerClient;
use portia_sql::backend::SqlQueryBudget;
use portia_sql::{DbTarget, LiveSqlSessionDriver, SqlxMultiDbBackend, TableRowCount};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

fn spawn_python_mock_worker(py_body: &str) -> StdioQwenWorkerClient {
    let script_path = temp_test_path("mock_worker", "py");
    std::fs::write(&script_path, py_body).expect("write mock worker script");
    let cmd = format!("python3 -u {:?}", script_path);
    StdioQwenWorkerClient::spawn_shell(&cmd).expect("spawn python3 mock worker")
}

fn wait_until_idle_snapshot(
    rt: &tokio::runtime::Runtime,
    rx: &mut mpsc::UnboundedReceiver<WorkerToUiEvent>,
    predicate: impl Fn(&TuiSessionSnapshot) -> bool,
) -> TuiSessionSnapshot {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(8);
    let mut last_state: Option<TuiSessionSnapshot> = None;
    rt.block_on(async {
        while let Ok(Some(ev)) = tokio::time::timeout_at(deadline, rx.recv()).await {
            match ev {
                WorkerToUiEvent::StateSnapshot(snap) => {
                    let s = *snap;
                    if !s.is_streaming && predicate(&s) {
                        return s;
                    }
                    last_state = Some(s);
                }
                WorkerToUiEvent::AskRequested { .. }
                | WorkerToUiEvent::InlineTurnCompleted(_)
                | WorkerToUiEvent::ExitRequested => {}
            }
        }
        panic!(
            "timed out waiting for expected SessionActor snapshot; last_state_notes={:?}",
            last_state.map(|s| s.interactions)
        );
    })
}

#[test]
fn session_actor_sqlite_writes_autocommit_immediately_and_refresh_schema_across_turns() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let db_path = temp_test_path("autocommit_writes", "sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT NOT NULL);
             INSERT INTO items (id, label) VALUES (1, 'seed');",
        )
        .unwrap();

    let worker = spawn_python_mock_worker(
        r#"import json, sys

turns = [
    [
        [74636, " Probe"],
        [60, "]"],
        [1000, " Probe items schema.\n"],
        [2000, "DESCRIBE items;\n</sql>"],
    ],
    [
        [9357, " Write"],
        [60, "]"],
        [1001, " Insert second item.\n"],
        [2001, "INSERT INTO items (id, label) VALUES (2, 'step_one');\n</sql>"],
    ],
    [
        [4310, " Read"],
        [60, "]"],
        [1001, " Verify the second item.\n"],
        [2001, "SELECT id, label FROM items WHERE id = 2;\n</sql>"],
    ],
    [
        [5536, " Result"],
        [60, "]"],
        [1001, " Confirm step one.\n"],
        [2001, "RETURN rows\nSummary: Inserted step_one.\n</result>"],
    ],
    [
        [4310, " Read"],
        [60, "]"],
        [1001, " Verify step_one before second write.\n"],
        [2001, "SELECT id, label FROM items ORDER BY id;\n</sql>"],
    ],
    [
        [9357, " Write"],
        [60, "]"],
        [1001, " Insert third item.\n"],
        [2001, "INSERT INTO items (id, label) VALUES (3, 'step_two');\n</sql>"],
    ],
    [
        [4310, " Read"],
        [60, "]"],
        [1001, " Verify the third item.\n"],
        [2001, "SELECT id, label FROM items WHERE id = 3;\n</sql>"],
    ],
    [
        [5536, " Result"],
        [60, "]"],
        [1001, " Confirm step two.\n"],
        [2001, "RETURN rows\nSummary: Inserted step_two.\n</result>"],
    ],
]
turn_idx = 0
tok_idx = 0

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op in ("reset_session", "prefill"):
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1, 2]}
    elif op == "generate_raw_tokens":
        resp = {"status": "unknown_op", "op": "generate_raw_tokens"}
    elif op == "clone_kv_slot":
        resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
    elif op == "drop_kv_slot":
        resp = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
    elif op == "sample_token":
        tid, piece = turns[turn_idx][tok_idx]
        tok_idx += 1
        if tok_idx >= len(turns[turn_idx]):
            turn_idx += 1
            tok_idx = 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    else:
        resp = {"status": "unknown_op", "op": str(op)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    );

    let driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(db_path.clone()),
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    let initial_schema = driver.inspect_schema().unwrap();
    assert_eq!(initial_schema[0].row_count, TableRowCount::Exact(1));

    let tui_state = TwoPaneTuiState::new(
        db_path.display().to_string(),
        "Qwen/Qwen3.5-0.8B-Base",
        "none",
        initial_schema,
    );
    let mut actor = spawn_session_actor(driver, worker, tui_state, 8, None);
    let mut rx = actor.take_event_rx().unwrap();
    let assert_verified_item = |snapshot: &TuiSessionSnapshot, id: u64, label: &str| {
        let last = snapshot.interactions.last();
        let Some(InteractionItem::Observation { observation, .. }) = last else {
            panic!("expected a terminal observation for {label}, got {last:?}");
        };
        let result = observation
            .resolved_result
            .as_ref()
            .expect("verified result");
        assert_eq!(
            serde_json::to_value(&result.rows).unwrap(),
            serde_json::json!([{ "id": id, "label": label }]),
        );
    };

    actor
        .cmd_tx
        .send(UiToWorkerMsg::SubmitInput("Add step_one".to_string()))
        .unwrap();
    let after_step1 = wait_until_idle_snapshot(&rt, &mut rx, |s| s.tables[0].row_count == TableRowCount::Exact(2));
    assert_eq!(after_step1.tables[0].row_count, TableRowCount::Exact(2));
    assert_verified_item(&after_step1, 2, "step_one");

    {
        let mid_labels: Vec<String> =
            SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), true)
                .unwrap()
                .query_readonly(
                    "SELECT label FROM items ORDER BY id",
                    SqlQueryBudget::default(),
                    None,
                )
                .unwrap()
                .rows
                .into_iter()
                .map(|r| r[0].as_str().unwrap().to_string())
                .collect();
        assert_eq!(mid_labels, vec!["seed".to_string(), "step_one".to_string()]);
    }

    actor
        .cmd_tx
        .send(UiToWorkerMsg::SubmitInput("Add step_two".to_string()))
        .unwrap();
    let after_step2 = wait_until_idle_snapshot(&rt, &mut rx, |s| s.tables[0].row_count == TableRowCount::Exact(3));
    assert_eq!(after_step2.tables[0].row_count, TableRowCount::Exact(3));
    assert_verified_item(&after_step2, 3, "step_two");

    actor.shutdown();

    let labels: Vec<String> =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), true)
            .unwrap()
            .query_readonly(
                "SELECT label FROM items ORDER BY id",
                SqlQueryBudget::default(),
                None,
            )
            .unwrap()
            .rows
            .into_iter()
            .map(|r| r[0].as_str().unwrap().to_string())
            .collect();
    assert_eq!(
        labels,
        vec![
            "seed".to_string(),
            "step_one".to_string(),
            "step_two".to_string()
        ]
    );
    let _ = std::fs::remove_file(db_path);
}

#[test]
fn session_actor_mid_stream_cancellation_interrupts_slow_worker_without_corrupting_db() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let db_path = temp_test_path("cancel_stream", "sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT NOT NULL);
             INSERT INTO notes (id, body) VALUES (1, 'intact');",
        )
        .unwrap();

    let worker = spawn_python_mock_worker(
        r#"import json, sys, time

step = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "reset_session":
        step = 0
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1]}
    elif op == "prefill":
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1, 2]}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    elif op == "generate_raw_tokens":
        resp = {"status": "unknown_op", "op": "generate_raw_tokens"}
    elif op == "clone_kv_slot":
        resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
    elif op == "drop_kv_slot":
        resp = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
    elif op == "sample_token":
        step += 1
        if step == 1:
            resp = {"status": "sampled_token", "token_id": 74636, "token_piece": " Probe"}
        elif step == 2:
            resp = {"status": "sampled_token", "token_id": 60, "token_piece": "]"}
        elif step == 3:
            resp = {"status": "sampled_token", "token_id": 1001, "token_piece": " Long answer.\n"}
        else:
            time.sleep(0.025)
            resp = {"status": "sampled_token", "token_id": 2001, "token_piece": "word "}
    else:
        resp = {"status": "unknown_op", "op": str(op)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    );

    let driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(db_path.clone()),
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    let schema = driver.inspect_schema().unwrap();
    let tui_state = TwoPaneTuiState::new(
        db_path.display().to_string(),
        "Qwen/Qwen3.5-0.8B-Base",
        "none",
        schema,
    );
    let mut actor = spawn_session_actor(driver, worker, tui_state, 4, None);
    let mut rx = actor.take_event_rx().unwrap();

    actor
        .cmd_tx
        .send(UiToWorkerMsg::SubmitInput(
            "Stream a very long explanation".to_string(),
        ))
        .unwrap();

    let saw_streaming = rt.block_on(async {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while let Ok(Some(ev)) = tokio::time::timeout_at(deadline, rx.recv()).await {
            if let WorkerToUiEvent::StateSnapshot(snap) = ev {
                if snap.is_streaming && !snap.interactions.is_empty() {
                    return true;
                }
            }
        }
        false
    });
    assert!(saw_streaming);

    actor.cancel_in_flight_turn();
    let cancelled_snap = wait_until_idle_snapshot(&rt, &mut rx, |s| {
        s.interactions.iter().any(|it| {
            matches!(
                it,
                InteractionItem::HarnessNote { title, .. } if title == "Turn Cancelled"
            )
        })
    });
    assert!(!cancelled_snap.is_streaming);
    assert!(cancelled_snap.context_spans.is_empty());
    assert!(!cancelled_snap
        .interactions
        .iter()
        .any(|it| matches!(it, InteractionItem::AssistantTurn { .. })));

    actor.shutdown();
    let _ = std::fs::remove_file(db_path);
}

#[test]
fn session_actor_cancel_during_ask_breakpoint_wakes_tokio_select_immediately() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let db_path = temp_test_path("cancel_ask_select", "sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT NOT NULL);
             INSERT INTO items VALUES (1, 'orig');",
        )
        .unwrap();

    let worker = spawn_python_mock_worker(
        r#"import json, sys

turns = [
    [[74636, " Probe"], [60, "]"], [1000, " Probe.\n"], [2000, "DESCRIBE items;\n</sql>"]],
    [[4310, " Read"], [60, "]"], [1001, " Read.\n"], [2001, "SELECT id, val FROM items;\n</sql>"]],
    [[9357, " Write"], [60, "]"], [1002, " Write.\n"], [2002, "UPDATE items SET val = 'new' WHERE id = 1;\n</sql>"]],
]
t_i = 0
k_i = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op in ("reset_session", "prefill"):
        if op == "reset_session":
            t_i = 0
            k_i = 0
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1]}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    elif op == "generate_raw_tokens":
        resp = {"status": "unknown_op", "op": "generate_raw_tokens"}
    elif op == "clone_kv_slot":
        resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
    elif op == "drop_kv_slot":
        resp = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
    elif op == "sample_token":
        tid, piece = turns[t_i][k_i]
        k_i += 1
        if k_i >= len(turns[t_i]):
            t_i += 1
            k_i = 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece}
    else:
        resp = {"status": "unknown_op", "op": str(op)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    );

    let driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(db_path.clone()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let schema = driver.inspect_schema().unwrap();
    let tui_state = TwoPaneTuiState::new(
        db_path.display().to_string(),
        "Qwen/Qwen3.5-0.8B-Base",
        "none",
        schema,
    );
    let mut actor = spawn_session_actor(driver, worker, tui_state, 6, None);
    let mut rx = actor.take_event_rx().unwrap();

    actor
        .cmd_tx
        .send(UiToWorkerMsg::SubmitInput("Update item 1".to_string()))
        .unwrap();

    // Hold `held_reply_tx` alive so the channel does NOT close; only `cancel_in_flight_turn()` wakes `tokio::select!`.
    let held_reply_tx = rt.block_on(async {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while let Ok(Some(ev)) = tokio::time::timeout_at(deadline, rx.recv()).await {
            if let WorkerToUiEvent::AskRequested { reply_tx, .. } = ev {
                return reply_tx;
            }
        }
        panic!("expected AskRequested breakpoint");
    });

    let t0 = Instant::now();
    actor.cancel_in_flight_turn();
    let cancelled_snap = wait_until_idle_snapshot(&rt, &mut rx, |s| {
        s.interactions.iter().any(|it| {
            matches!(
                it,
                InteractionItem::HarnessNote { title, .. } if title == "Turn Cancelled"
            )
        })
    });
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "cancel_in_flight_turn must wake AskRequested promptly"
    );
    assert!(!cancelled_snap.is_streaming);
    drop(held_reply_tx);
    actor.shutdown();
    let _ = std::fs::remove_file(db_path);
}

#[test]
fn session_actor_cancel_after_committed_write_emits_inline_receipt_and_durable_banner() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let db_path = temp_test_path("cancel_after_write", "sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE accounts (id INTEGER PRIMARY KEY, balance INTEGER NOT NULL);
             INSERT INTO accounts VALUES (1, 100);",
        )
        .unwrap();

    let worker = spawn_python_mock_worker(
        r#"import json, sys, time

turns = [
    [[74636, " Probe"], [60, "]"], [1000, " Probe.\n"], [2000, "DESCRIBE accounts;\n</sql>"]],
    [[4310, " Read"], [60, "]"], [1001, " Read.\n"], [2001, "SELECT id, balance FROM accounts WHERE id = 1;\n</sql>"]],
    [[9357, " Write"], [60, "]"], [1002, " Credit.\n"], [2002, "UPDATE accounts SET balance = 250 WHERE id = 1;\n</sql>"]],
]
t_i = 0
k_i = 0
slow_tail = 0

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op in ("reset_session", "begin_task", "prefill"):
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1, 2]}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    elif op == "generate_raw_tokens":
        resp = {"status": "unknown_op", "op": "generate_raw_tokens"}
    elif op == "clone_kv_slot":
        resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
    elif op == "drop_kv_slot":
        resp = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
    elif op == "sample_token":
        if t_i < len(turns):
            tid, piece = turns[t_i][k_i]
            k_i += 1
            if k_i >= len(turns[t_i]):
                t_i += 1
                k_i = 0
            resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece}
        else:
            slow_tail += 1
            if slow_tail == 1:
                resp = {"status": "sampled_token", "token_id": 4310, "token_piece": " Read"}
            elif slow_tail == 2:
                resp = {"status": "sampled_token", "token_id": 60, "token_piece": "]"}
            else:
                time.sleep(0.03)
                resp = {"status": "sampled_token", "token_id": 1005, "token_piece": "Verifying "}
    else:
        resp = {"status": "unknown_op", "op": str(op)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    );

    let driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(db_path.clone()),
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    let schema = driver.inspect_schema().unwrap();
    let tui_state = TwoPaneTuiState::new(
        db_path.display().to_string(),
        "Qwen/Qwen3.5-0.8B-Base",
        "none",
        schema,
    );
    let mut actor = spawn_session_actor(driver, worker, tui_state, 6, None);
    let mut rx = actor.take_event_rx().unwrap();

    actor
        .cmd_tx
        .send(UiToWorkerMsg::SubmitInput(
            "Set balance to 250".to_string(),
        ))
        .unwrap();

    // Wait until the WRITE observation has committed into `interactions` and turn 4 begins streaming.
    rt.block_on(async {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while let Ok(Some(ev)) = tokio::time::timeout_at(deadline, rx.recv()).await {
            if let WorkerToUiEvent::StateSnapshot(snap) = ev {
                let committed_obs = snap.interactions.iter().any(|it| {
                    matches!(
                        it,
                        InteractionItem::Observation { observation, .. }
                        if observation.mode == portia_core::Mode::Write && observation.rows_affected == 1
                    )
                });
                if committed_obs && snap.is_streaming {
                    return;
                }
            }
        }
        panic!("timed out waiting for post-write streaming turn");
    });

    actor.cancel_in_flight_turn();

    let (inline_receipt, final_snap) = rt.block_on(async {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let mut inline_msg: Option<String> = None;
        let mut idle_snap: Option<TuiSessionSnapshot> = None;
        while let Ok(Some(ev)) = tokio::time::timeout_at(deadline, rx.recv()).await {
            match ev {
                WorkerToUiEvent::InlineTurnCompleted(block) => {
                    inline_msg = Some(block);
                }
                WorkerToUiEvent::StateSnapshot(snap) if !snap.is_streaming => {
                    let has_note = snap.interactions.iter().any(|it| {
                        matches!(
                            it,
                            InteractionItem::HarnessNote { detail, .. }
                            if detail.contains("Turn cancelled after 1 committed write(s) (db_version 0 -> 1); committed changes remain durable")
                        )
                    });
                    if has_note {
                        idle_snap = Some(*snap);
                        if inline_msg.is_some() {
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
        (
            inline_msg.expect("cancelled turn with committed write MUST emit InlineTurnCompleted"),
            idle_snap.expect("expected idle snapshot with durable write HarnessNote"),
        )
    });

    assert!(
        inline_receipt.contains("Applied (1 row(s) updated)"),
        "InlineTurnCompleted must include committed write receipt:\n{inline_receipt}"
    );
    assert!(
        inline_receipt.contains(
            "Turn cancelled after 1 committed write(s) (db_version 0 -> 1); committed changes remain durable"
        ),
        "InlineTurnCompleted must include durable-write cancel banner:\n{inline_receipt}"
    );
    assert!(final_snap.interactions.iter().any(|it| {
        matches!(
            it,
            InteractionItem::Observation { observation, .. }
            if observation.mode == portia_core::Mode::Write && observation.rows_affected == 1
        )
    }));

    actor.shutdown();
    let _ = std::fs::remove_file(db_path);
}

#[test]
fn session_actor_external_sqlite_writer_during_cancelled_turn_reports_zero_committed_writes() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let db_path = temp_test_path("ext_writer_cancel", "sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, status TEXT NOT NULL);
             INSERT INTO orders VALUES (1, 'pending');",
        )
        .unwrap();

    let worker = spawn_python_mock_worker(
        r#"import json, sys

turns = [
    [
        [74636, " Probe"],
        [60, "]"],
        [1000, " Probe orders.\n"],
        [2000, "DESCRIBE orders;\n</sql>"],
    ],
    [
        [9357, " Write"],
        [60, "]"],
        [1001, " Propose shipping order 1.\n"],
        [2001, "UPDATE orders SET status = 'shipped' WHERE order_id = 1;\n</sql>"],
    ],
]
t_idx = 0
tok_idx = 0

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op in ("reset_session", "begin_task"):
        t_idx = 0
        tok_idx = 0
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1]}
    elif op == "prefill":
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1, 2]}
    elif op == "generate_raw_tokens":
        resp = {"status": "unknown_op", "op": "generate_raw_tokens"}
    elif op == "clone_kv_slot":
        resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
    elif op == "drop_kv_slot":
        resp = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
    elif op == "sample_token":
        tid, piece = turns[t_idx][tok_idx]
        tok_idx += 1
        if tok_idx >= len(turns[t_idx]):
            t_idx += 1
            tok_idx = 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    else:
        resp = {"status": "unknown_op", "op": str(op)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    );

    let driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(db_path.clone()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let initial_schema = driver.inspect_schema().unwrap();
    let tui_state = TwoPaneTuiState::new(
        db_path.display().to_string(),
        "Qwen/Qwen3.5-0.8B-Base",
        "none",
        initial_schema,
    );
    let mut actor = spawn_session_actor(driver, worker, tui_state, 6, None);
    let mut rx = actor.take_event_rx().unwrap();

    actor
        .cmd_tx
        .send(UiToWorkerMsg::SubmitInput("Ship order 1".to_string()))
        .unwrap();

    let reply_tx = rt.block_on(async {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while let Ok(Some(ev)) = tokio::time::timeout_at(deadline, rx.recv()).await {
            if let WorkerToUiEvent::AskRequested { reply_tx, .. } = ev {
                return reply_tx;
            }
        }
        panic!("expected AskRequested breakpoint");
    });

    // External writer commits an INSERT on a second connection while Portia is paused:
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup("INSERT INTO orders VALUES (2, 'external');")
        .unwrap();

    let _ = reply_tx.try_send(None);
    let cancelled_snap = wait_until_idle_snapshot(&rt, &mut rx, |s| {
        s.interactions.iter().any(|it| {
            matches!(
                it,
                InteractionItem::HarnessNote { title, .. } if title == "Turn Cancelled"
            )
        })
    });

    for item in &cancelled_snap.interactions {
        if let InteractionItem::HarnessNote { detail, .. } = item {
            assert!(
                !detail.contains("committed changes remain durable"),
                "external writer must NOT trigger false durable-write banner: {detail}"
            );
        }
    }

    actor.shutdown();
    let _ = std::fs::remove_file(db_path);
}

#[test]
fn session_actor_cancel_and_reset_after_committed_write_seal_write_and_result_on_next_prompt() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let db_path = temp_test_path("cancel_seal_next_prompt", "sqlite");
    let mask_path = temp_test_path("actor_mode_masks", "jsonl");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, status TEXT NOT NULL);
             INSERT INTO orders VALUES (1, 'pending');",
        )
        .unwrap();

    let worker = spawn_python_mock_worker(&format!(
        r#"import json, pathlib, sys

mask_log = pathlib.Path({mask_path:?})

PROMPT_1 = [
    [[74636, " Probe"], [60, "]"], [1000, " List tables.\n"], [2000, "SHOW TABLES;\n</sql>"]],
    [[74636, " Probe"], [60, "]"], [1000, " Describe orders.\n"], [2000, "DESCRIBE orders;\n</sql>"]],
    [[4310, " Read"], [60, "]"], [1000, " Read orders.\n"], [2000, "SELECT order_id, status FROM orders;\n</sql>"]],
    [[9357, " Write"], [60, "]"], [1001, " Ship order 1.\n"], [2001, "UPDATE orders SET status = 'shipped' WHERE order_id = 1;\n</sql>"]],
]
PROMPT_2 = [
    [[4310, " Read"], [60, "]"], [1002, " Verify orders.\n"], [2002, "SELECT order_id, status FROM orders WHERE order_id = 1;\n</sql>"]],
    [[5536, " Result"], [60, "]"], [1003, " Report verified.\n"], [2003, '{{"rows":[{{"order_id":1,"status":"shipped"}}],"summary":"Verified shipped."}}\n</result>']],
]

active = PROMPT_1
t_idx = 0
tok_idx = 0

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    blob = json.dumps(req)
    if "Verify shipped order" in blob:
        active = PROMPT_2
        t_idx = 0
        tok_idx = 0
    if op in ("reset_session", "begin_task"):
        t_idx = 0
        tok_idx = 0
        resp = {{"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1]}}
    elif op == "prefill":
        resp = {{"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1, 2]}}
    elif op == "generate_raw_tokens":
        resp = {{"status": "unknown_op", "op": "generate_raw_tokens"}}
    elif op == "clone_kv_slot":
        resp = {{"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}}
    elif op == "drop_kv_slot":
        resp = {{"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {{"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}}
    elif op == "sample_token":
        if active is PROMPT_2 and t_idx == 0 and req.get("phase") in ("ModeLabel", "mode_label") and req.get("grammar_spec") is not None:
            mask_log.open("a").write(json.dumps({{"grammar": req.get("grammar_spec")}}) + "\n")
        if t_idx >= len(active):
            resp = {{"status": "error", "message": "exhausted mock turns before verification"}}
        else:
            tid, piece = active[t_idx][tok_idx]
            tok_idx += 1
            if tok_idx >= len(active[t_idx]):
                t_idx += 1
                tok_idx = 0
            resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    else:
        resp = {{"status": "unknown_op", "op": str(op)}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#
    ));

    let driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(db_path.clone()),
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    let initial_schema = driver.inspect_schema().unwrap();
    let tui_state = TwoPaneTuiState::new(
        db_path.display().to_string(),
        "Qwen/Qwen3.5-0.8B-Base",
        "none",
        initial_schema,
    );
    let mut actor = spawn_session_actor(driver, worker, tui_state, 6, None);
    let mut rx = actor.take_event_rx().unwrap();

    actor
        .cmd_tx
        .send(UiToWorkerMsg::SubmitInput("Ship order 1 now".to_string()))
        .unwrap();
    let _after_p1 = wait_until_idle_snapshot(&rt, &mut rx, |s| {
        s.interactions.iter().any(|it| {
            matches!(
                it,
                InteractionItem::HarnessNote { detail, .. }
                if detail.contains("committed changes remain durable")
            )
        })
    });

    actor
        .cmd_tx
        .send(UiToWorkerMsg::SubmitInput("Verify shipped order".to_string()))
        .unwrap();
    let _after_p2 = wait_until_idle_snapshot(&rt, &mut rx, |s| {
        s.interactions.iter().any(|it| {
            matches!(
                it,
                InteractionItem::AssistantTurn { mode: portia_core::Mode::Result, .. }
            )
        })
    });

    let mask_line = std::fs::read_to_string(&mask_path).unwrap();
    let parsed: serde_json::Value =
        serde_json::from_str(mask_line.lines().next().unwrap()).unwrap();
    let turn0_grammar = parsed["grammar"].to_string();
    assert!(
        !turn0_grammar.contains("Write") && !turn0_grammar.contains("Result"),
        "Turn 0 of Prompt 2 must seal Mode::Write and Mode::Result in mounted grammar: {turn0_grammar}"
    );
    assert!(
        turn0_grammar.contains("Read"),
        "Turn 0 of Prompt 2 must allow Mode::Read in mounted grammar: {turn0_grammar}"
    );

    actor.shutdown();
    let _ = std::fs::remove_file(db_path);
    let _ = std::fs::remove_file(mask_path);
}

#[test]
fn session_actor_preserves_terminal_status_in_inline_events_and_snapshots() {
    use portia_runtime::SessionOutcomeStatus;

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let worker_script = r#"import json, sys

tokens = iter([
    [74636, " Probe"], [60, "]"], [1000, " Probe.\n"], [2000, "DESCRIBE items;\n</sql>"],
    [9357, " Write"], [60, "]"], [1001, " Insert.\n"], [2001, "INSERT INTO items VALUES (2, 'new');\n</sql>"],
])

for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    if op in ("reset_session", "begin_task", "prefill"):
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1]}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    elif op == "generate_raw_tokens":
        resp = {"status": "unknown_op", "op": "generate_raw_tokens"}
    elif op == "clone_kv_slot":
        resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
    elif op == "drop_kv_slot":
        resp = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody" and not fail_before_probe:
        resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
    elif op == "sample_token" and not fail_before_probe:
        tid, piece = next(tokens)
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece}
    else:
        resp = {"status": "error", "message": "worker failed before any changes"}
    print(json.dumps(resp), flush=True)
"#;

    for (max_turns, status, detail) in [
        (
            1,
            SessionOutcomeStatus::IncompleteTurnLimit,
            "Reached the 1-turn limit.",
        ),
        (
            2,
            SessionOutcomeStatus::FailedAfterChanges,
            "committed changes remain durable",
        ),
        (
            2,
            SessionOutcomeStatus::FailedNoChanges,
            "Turn failed without changes.",
        ),
    ] {
        let fail_before_probe = if status == SessionOutcomeStatus::FailedNoChanges {
            "True"
        } else {
            "False"
        };
        let worker = spawn_python_mock_worker(&format!(
            "fail_before_probe = {fail_before_probe}\n{worker_script}"
        ));
        let driver = LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT);
             INSERT INTO items VALUES (1, 'seed');",
            portia_core::SessionWritePolicy::YoloWrites,
        )
        .unwrap();
        let state = TwoPaneTuiState::new(
            "test",
            "Qwen/Qwen3.5-0.8B-Base",
            "none",
            driver.inspect_schema().unwrap(),
        );
        let mut actor = spawn_session_actor(driver, worker, state, max_turns, None);
        let mut rx = actor.take_event_rx().unwrap();
        actor
            .cmd_tx
            .send(UiToWorkerMsg::SubmitInput("Insert a row".to_string()))
            .unwrap();

        let inline = rt.block_on(async {
            let deadline = tokio::time::Instant::now() + Duration::from_secs(8);
            while let Ok(Some(event)) = tokio::time::timeout_at(deadline, rx.recv()).await {
                if let WorkerToUiEvent::InlineTurnCompleted(body) = event {
                    return body;
                }
            }
            panic!("no inline completion for {status}");
        });
        assert!(inline.contains(status.as_str()), "{inline}");
        assert!(inline.contains(detail), "{inline}");
        let snapshot = wait_until_idle_snapshot(&rt, &mut rx, |state| {
            state.interactions.iter().any(|item| {
                matches!(
                    item,
                    InteractionItem::HarnessNote { title, detail: note }
                        if title == status.as_str() && note.contains(detail)
                )
            })
        });
        let expected_row_count = if status == SessionOutcomeStatus::FailedAfterChanges {
            2
        } else {
            1
        };
        assert_eq!(snapshot.tables[0].row_count, TableRowCount::Exact(expected_row_count));
        actor.shutdown();
    }
}
