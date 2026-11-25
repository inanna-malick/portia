use super::ui::temp_test_path;
use crate::{
    spawn_session_actor, InteractionItem, TwoPaneTuiState, UiToWorkerMsg, WorkerToUiEvent,
};
use portia_runtime::StdioQwenWorkerClient;
use portia_sql::backend::SqlQueryBudget;
use portia_sql::{DbTarget, LiveSqlSessionDriver, SqlxMultiDbBackend};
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
    predicate: impl Fn(&TwoPaneTuiState) -> bool,
) -> TwoPaneTuiState {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(8);
    let mut last_state: Option<TwoPaneTuiState> = None;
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
        [5140, " PROBE"],
        [60, "]"],
        [1000, "Probe items schema.\n"],
        [2000, "DESCRIBE items;\n</sql>"],
    ],
    [
        [45829, " WRITE"],
        [60, "]"],
        [1001, "Insert second item.\n"],
        [2001, "INSERT INTO items (id, label) VALUES (2, 'step_one');\n</sql>"],
    ],
    [
        [34549, " RESULT"],
        [60, "]"],
        [1001, "Confirm step one.\n"],
        [2001, '{"rows": [], "summary": "Inserted step_one."}\n</result>'],
    ],
    [
        [45829, " WRITE"],
        [60, "]"],
        [1001, "Insert third item.\n"],
        [2001, "INSERT INTO items (id, label) VALUES (3, 'step_two');\n</sql>"],
    ],
    [
        [34549, " RESULT"],
        [60, "]"],
        [1001, "Confirm step two.\n"],
        [2001, '{"rows": [], "summary": "Inserted step_two."}\n</result>'],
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
        resp = {"status": "prefilled", "token_ids": [1, 2]}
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

    let driver = LiveSqlSessionDriver::open_with_policy(
        &db_path,
        portia_core::SessionWritePolicy::YoloWrites {
            max_write_rows: std::num::NonZeroUsize::new(100).unwrap(),
        },
    )
    .unwrap();
    let initial_schema = driver.inspect_schema().unwrap();
    assert_eq!(initial_schema[0].row_count, 1);

    let tui_state = TwoPaneTuiState::new(
        db_path.display().to_string(),
        "Qwen/Qwen3.5-0.8B-Base",
        "none",
        initial_schema,
    );
    let mut actor = spawn_session_actor(driver, worker, tui_state, 8, None);
    let mut rx = actor.take_event_rx().unwrap();

    actor
        .cmd_tx
        .send(UiToWorkerMsg::SubmitInput("Add step_one".to_string()))
        .unwrap();
    let after_step1 = wait_until_idle_snapshot(&rt, &mut rx, |s| s.tables[0].row_count == 2);
    assert_eq!(after_step1.tables[0].row_count, 2);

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
    let after_step2 = wait_until_idle_snapshot(&rt, &mut rx, |s| s.tables[0].row_count == 3);
    assert_eq!(after_step2.tables[0].row_count, 3);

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
        resp = {"status": "prefilled", "token_ids": [1]}
    elif op == "prefill":
        resp = {"status": "prefilled", "token_ids": [1, 2]}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    elif op == "sample_token":
        step += 1
        if step == 1:
            resp = {"status": "sampled_token", "token_id": 5140, "token_piece": " PRO"}
        elif step == 2:
            resp = {"status": "sampled_token", "token_id": 11261, "token_piece": "BE"}
        elif step == 3:
            resp = {"status": "sampled_token", "token_id": 60, "token_piece": "]"}
        elif step == 4:
            resp = {"status": "sampled_token", "token_id": 1001, "token_piece": "Long answer.\n"}
        else:
            time.sleep(0.025)
            resp = {"status": "sampled_token", "token_id": 2001, "token_piece": "word "}
    else:
        resp = {"status": "unknown_op", "op": str(op)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    );

    let driver = LiveSqlSessionDriver::open_with_policy(
        &db_path,
        portia_core::SessionWritePolicy::YoloWrites {
            max_write_rows: std::num::NonZeroUsize::new(100).unwrap(),
        },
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
    [[5140, " PROBE"], [60, "]"], [1000, "Probe.\n"], [2000, "DESCRIBE items;\n</sql>"]],
    [[18104, " READ"], [60, "]"], [1001, "Read.\n"], [2001, "SELECT id, val FROM items;\n</sql>"]],
    [[37272, " WRITE"], [60, "]"], [1002, "Write.\n"], [2002, "UPDATE items SET val = 'new' WHERE id = 1;\n</sql>"]],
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
        resp = {"status": "prefilled", "token_ids": [1]}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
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

    let driver = LiveSqlSessionDriver::open(&db_path, 100).unwrap();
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
    [[5140, " PROBE"], [60, "]"], [1000, "Probe.\n"], [2000, "DESCRIBE accounts;\n</sql>"]],
    [[18104, " READ"], [60, "]"], [1001, "Read.\n"], [2001, "SELECT id, balance FROM accounts WHERE id = 1;\n</sql>"]],
    [[37272, " WRITE"], [60, "]"], [1002, "Credit.\n"], [2002, "UPDATE accounts SET balance = 250 WHERE id = 1;\n</sql>"]],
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
        resp = {"status": "prefilled", "token_ids": [1, 2]}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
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
                resp = {"status": "sampled_token", "token_id": 18104, "token_piece": " READ"}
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

    let driver = LiveSqlSessionDriver::open_with_policy(
        &db_path,
        portia_core::SessionWritePolicy::YoloWrites {
            max_write_rows: std::num::NonZeroUsize::new(100).unwrap(),
        },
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
        let mut idle_snap: Option<TwoPaneTuiState> = None;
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
