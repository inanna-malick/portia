use super::tests_harness_ui::temp_test_path;
use super::{
    spawn_session_actor, InteractionItem, TwoPaneTuiState, UiToWorkerMsg, WorkerToUiEvent,
};
use portia_runtime::StdioQwenWorkerClient;
use portia_sql::backend::SqlQueryBudget;
use portia_sql::{DbTarget, LiveSqlSessionDriver, SqlxMultiDbBackend};
use std::time::{Duration, Instant};

fn spawn_python_mock_worker(py_body: &str) -> StdioQwenWorkerClient {
    let script_path = temp_test_path("mock_worker", "py");
    std::fs::write(&script_path, py_body).expect("write mock worker script");
    let cmd = format!("python3 -u {:?}", script_path);
    StdioQwenWorkerClient::spawn_shell(&cmd).expect("spawn python3 mock worker")
}

fn wait_until_idle_snapshot(
    rx: &smol::channel::Receiver<WorkerToUiEvent>,
    predicate: impl Fn(&TwoPaneTuiState) -> bool,
) -> TwoPaneTuiState {
    let deadline = Instant::now() + Duration::from_secs(8);
    let mut last_state: Option<TwoPaneTuiState> = None;
    while Instant::now() < deadline {
        match rx.try_recv() {
            Ok(WorkerToUiEvent::StateSnapshot(snap)) => {
                let s = *snap;
                if !s.is_streaming && predicate(&s) {
                    return s;
                }
                last_state = Some(s);
            }
            Ok(
                WorkerToUiEvent::AskRequested { .. }
                | WorkerToUiEvent::InlineTurnCompleted(_)
                | WorkerToUiEvent::ExitRequested,
            ) => {}
            Err(smol::channel::TryRecvError::Empty) => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(smol::channel::TryRecvError::Closed) => break,
        }
    }
    panic!(
        "timed out waiting for expected SessionActor snapshot; last_state_notes={:?}",
        last_state.map(|s| s.interactions)
    );
}

#[test]
fn session_actor_sqlite_writes_autocommit_immediately_and_refresh_schema_across_turns() {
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
        [2001, "Inserted step_one.\n</to_user>"],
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
        [2001, "Inserted step_two.\n</to_user>"],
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

    let driver = LiveSqlSessionDriver::open(&db_path, 100)
        .unwrap()
        .with_yolo(true);
    let initial_schema = driver.inspect_schema().unwrap();
    assert_eq!(initial_schema[0].row_count, 1);

    let tui_state = TwoPaneTuiState::new(
        db_path.display().to_string(),
        "Qwen/Qwen3.5-0.8B-Base",
        "none",
        initial_schema,
    );
    let mut actor = spawn_session_actor(driver, worker, tui_state, 8, None);

    actor
        .cmd_tx
        .send_blocking(UiToWorkerMsg::SubmitInput("Add step_one".to_string()))
        .unwrap();
    let after_step1 = wait_until_idle_snapshot(&actor.event_rx, |s| s.tables[0].row_count == 2);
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
        .send_blocking(UiToWorkerMsg::SubmitInput("Add step_two".to_string()))
        .unwrap();
    let after_step2 = wait_until_idle_snapshot(&actor.event_rx, |s| s.tables[0].row_count == 3);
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

    let driver = LiveSqlSessionDriver::open(&db_path, 100)
        .unwrap()
        .with_yolo(true);
    let schema = driver.inspect_schema().unwrap();
    let tui_state = TwoPaneTuiState::new(
        db_path.display().to_string(),
        "Qwen/Qwen3.5-0.8B-Base",
        "none",
        schema,
    );
    let mut actor = spawn_session_actor(driver, worker, tui_state, 4, None);

    actor
        .cmd_tx
        .send_blocking(UiToWorkerMsg::SubmitInput(
            "Stream a very long explanation".to_string(),
        ))
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut saw_streaming = false;
    while Instant::now() < deadline {
        if let Ok(WorkerToUiEvent::StateSnapshot(snap)) = actor.event_rx.try_recv() {
            if snap.is_streaming && !snap.interactions.is_empty() {
                saw_streaming = true;
                break;
            }
        } else {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    assert!(saw_streaming);

    actor.cancel_in_flight_turn();
    let cancelled_snap = wait_until_idle_snapshot(&actor.event_rx, |s| {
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
