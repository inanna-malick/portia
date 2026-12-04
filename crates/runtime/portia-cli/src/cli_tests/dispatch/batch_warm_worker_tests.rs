use crate::*;
use clap::Parser;
use portia_sql::{DbTarget, SqlQueryBudget, SqlxMultiDbBackend};

#[test]
fn cli_batch_subcommand_reuses_single_warm_worker_across_read_confirm_and_yolo_sandbox_tasks() {
    let dir = tempfile::tempdir().unwrap();
    let db_a = dir.path().join("alpha.sqlite");
    let db_b = dir.path().join("beta.sqlite");
    let db_c = dir.path().join("gamma.sqlite");

    {
        let backend_a =
            SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_a.clone()), false).unwrap();
        backend_a
            .execute_raw_setup(
                "CREATE TABLE sensors (id INTEGER PRIMARY KEY, reading INT);
                 INSERT INTO sensors VALUES (1, 42);",
            )
            .unwrap();
    }
    {
        let backend_b =
            SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_b.clone()), false).unwrap();
        backend_b
            .execute_raw_setup(
                "CREATE TABLE jobs (id INTEGER PRIMARY KEY, status TEXT);
                 INSERT INTO jobs VALUES (7, 'pending');",
            )
            .unwrap();
    }
    {
        let backend_c =
            SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_c.clone()), false).unwrap();
        backend_c
            .execute_raw_setup(
                "CREATE TABLE jobs (id INTEGER PRIMARY KEY, status TEXT);
                 INSERT INTO jobs VALUES (9, 'queued');",
            )
            .unwrap();
    }

    let pid_log = dir.path().join("worker_pids.log");
    let rpc_log = dir.path().join("worker_rpcs.jsonl");
    let mock_py = dir.path().join("warm_batch_worker.py");
    let mock_code = r#"import hashlib, json, os, pathlib, sys
pid_path, rpc_path, cart_path = sys.argv[1], sys.argv[2], sys.argv[3]
cart_sha = hashlib.sha256(pathlib.Path(cart_path).read_bytes()).hexdigest()
with open(pid_path, "a") as pf:
    pf.write(f"{os.getpid()}\n")

turns = [
    [(74636, " Probe"), (60, "]"), (1001, " Probe alpha.\n"), (2001, "DESCRIBE sensors;"), (198, "\n</sql>")],
    [(4310, " Read"), (60, "]"), (1002, " Read sensor 1.\n"), (2002, "SELECT id, reading FROM sensors WHERE id = 1;"), (198, "\n</sql>")],
    [(5536, " Result"), (60, "]"), (1003, " Report sensor.\n"), (2003, '{"rows": [{"sensor_id": 1, "reading": 42}], "summary": "Verified."}'), (198, "\n</result>")],
    [(74636, " Probe"), (60, "]"), (1004, " Probe beta.\n"), (2004, "DESCRIBE jobs;"), (198, "\n</sql>")],
    [(4310, " Read"), (60, "]"), (1005, " Read job 7.\n"), (2005, "SELECT id, status FROM jobs WHERE id = 7;"), (198, "\n</sql>")],
    [(9357, " Write"), (60, "]"), (1007, " Update job 7.\n"), (2007, "UPDATE jobs SET status = 'done' WHERE id = 7;"), (198, "\n</sql>")],
    [(4310, " Read"), (60, "]"), (1008, " Verify job 7.\n"), (2008, "SELECT id, status FROM jobs WHERE id = 7;"), (198, "\n</sql>")],
    [(5536, " Result"), (60, "]"), (1009, " Report job 7.\n"), (2009, '{"rows": [{"job_id": 7, "status": "done"}], "summary": "Verified."}'), (198, "\n</result>")],
    [(74636, " Probe"), (60, "]"), (1010, " Probe gamma.\n"), (2010, "DESCRIBE jobs;"), (198, "\n</sql>")],
    [(9357, " Write"), (60, "]"), (1011, " Yolo update job 9.\n"), (2011, "UPDATE jobs SET status = 'shipped' WHERE id = 9;"), (198, "\n</sql>")],
    [(4310, " Read"), (60, "]"), (1013, " Verify job 9.\n"), (2013, "SELECT status FROM jobs WHERE id = 9;"), (198, "\n</sql>")],
    [(5536, " Result"), (60, "]"), (1012, " Report job 9.\n"), (2012, '{"rows": [{"status": "shipped"}], "summary": "Shipped job 9."}'), (198, "\n</result>")],
]
flat_tokens = iter([tok for turn in turns for tok in turn])

with open(rpc_path, "a") as rf:
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rf.write(json.dumps(req) + "\n")
        rf.flush()
        op = req.get("op")
        if op == "runtime_metadata":
            resp = {"status": "runtime_metadata", "provenance": {"cartridge_mounted": True, "cartridge_sha256": cart_sha}}
        elif op in ("reset_session", "begin_task", "prefill"):
            resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1, 2, 3]}
        elif op == "generate_raw_tokens":
            resp = {"status": "unknown_op", "op": "generate_raw_tokens"}
        elif op == "clone_kv_slot":
            resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
        elif op == "drop_kv_slot":
            resp = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
        elif op == "sample_token" and req.get("phase") == "ThinkingBody":
            resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
        elif op == "sample_token":
            tid, piece = next(flat_tokens)
            resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": [tid]}
        elif op == "consume_token":
            resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
        else:
            resp = {"status": "error", "message": f"unexpected op {op}"}
        print(json.dumps(resp), flush=True)
"#;
    std::fs::write(&mock_py, mock_code).unwrap();

    let tasks_jsonl = dir.path().join("tasks.jsonl");
    let out_jsonl = dir.path().join("out_receipts.jsonl");
    let trace_b = dir.path().join("trace_beta.jsonl");

    let task1 = serde_json::json!({
        "case_id": "alpha-read-01",
        "db": db_a,
        "prompt": "Check sensor 1 reading.",
        "read_only": true,
    });
    let task2 = serde_json::json!({
        "case_id": "beta-write-02",
        "db": db_b,
        "prompt": "Mark job 7 done.",
        "read_only": false,
        "ask_reply": "ALLOW",
        "trace_jsonl": trace_b,
    });
    let task3 = serde_json::json!({
        "case_id": "gamma-yolo-sandbox-03",
        "db": db_c,
        "prompt": "Ship job 9 in disposable sandbox.",
        "yolo": true,
        "isolate_copy": true,
    });
    std::fs::write(&tasks_jsonl, format!("{task1}\n{task2}\n{task3}\n")).unwrap();

    let cart_2b = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors().nth(3)
        .unwrap()
        .join("artifacts/portia_v3_unified_cartridge_2b_base.json");
    let worker_cmd_str = format!(
        "python3 -u {:?} {:?} {:?} {:?}",
        mock_py, pid_log, rpc_log, cart_2b
    );
    let cli = Cli::try_parse_from([
        "portia-cli",
        "batch",
        "--tasks-jsonl",
        tasks_jsonl.to_str().unwrap(),
        "--out-jsonl",
        out_jsonl.to_str().unwrap(),
        "--model",
        "2b-base",
        "--cartridge",
        cart_2b.to_str().unwrap(),
        "--worker-cmd",
        &worker_cmd_str,
    ])
    .expect("portia-cli batch must parse");

    let Commands::Batch {
        tasks_jsonl: parsed_tasks,
        out_jsonl: parsed_out,
        runtime,
    } = cli.command
    else {
        panic!("expected Commands::Batch");
    };

    let receipts =
        crate::batch_cmd::run_batch_command(&parsed_tasks, parsed_out.as_deref(), runtime)
            .expect("run_batch_command must succeed");
    assert_eq!(receipts.len(), 3);

    let pid_lines: Vec<String> = std::fs::read_to_string(&pid_log)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(str::to_string)
        .collect();
    assert_eq!(
        pid_lines.len(),
        1,
        "warm batch runner must spawn exactly one worker process across all tasks"
    );

    let rpcs: Vec<serde_json::Value> = std::fs::read_to_string(&rpc_log)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let reset_rpcs: Vec<&serde_json::Value> =
        rpcs.iter().filter(|r| r["op"] == "reset_session").collect();
    assert_eq!(
        reset_rpcs.len(),
        3,
        "worker.reset_session() must run per task"
    );

    let out_lines: Vec<crate::batch_cmd::BatchTaskReceipt> = std::fs::read_to_string(&out_jsonl)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(out_lines.len(), 3);
    assert_eq!(out_lines[0].case_id.as_deref(), Some("alpha-read-01"));
    assert_eq!(out_lines[0].summary.status, SessionOutcomeStatus::Completed);
    assert_eq!(out_lines[0].summary.writes_committed, 0);

    assert_eq!(out_lines[1].case_id.as_deref(), Some("beta-write-02"));
    assert_eq!(out_lines[1].summary.status, SessionOutcomeStatus::Completed);
    assert_eq!(out_lines[1].summary.writes_committed, 1);
    let beta_requests = rpcs.split(|r| r["op"] == "reset_session").nth(2).unwrap();
    let expected_forwards: Vec<_> = beta_requests.iter().filter_map(|r| {
        let ids = match r["op"].as_str()? {
            "prefill" if r["text"] == "<|im_start|>assistant\n[MODE:"
                || r["token_batches"].as_array().is_some_and(|batches| !batches.is_empty()) => {
                    return None; // Settled replay does not re-measure active captures.
                }
            "prefill" => serde_json::json!([1, 2, 3]),
            "consume_token" => serde_json::json!([r["token_id"]]),
            _ => return None,
        };
        Some((r["bank"].clone(), ids))
    }).collect();
    let mut recorded_forwards = Vec::new();
    for line in std::fs::read_to_string(&trace_b).unwrap().lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let bank = match record["event"].as_str() {
            Some("user_prompt_prefilled") => "resolved_bank",
            Some("turn") => "consumer_bank",
            _ => continue,
        };
        for span in record["spans"].as_array().unwrap() {
            recorded_forwards.push((span[bank].clone(), span["token_ids"].clone()));
        }
        if let Some(span) = record["observation_span"].as_object() {
            recorded_forwards.push((span["resolved_bank"].clone(), span["token_ids"].clone()));
        }
    }
    assert_eq!(recorded_forwards, expected_forwards);

    assert_eq!(
        out_lines[2].case_id.as_deref(),
        Some("gamma-yolo-sandbox-03")
    );
    assert_eq!(out_lines[2].summary.status, SessionOutcomeStatus::Completed);
    assert_eq!(out_lines[2].summary.writes_committed, 1);

    let backend_b =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_b.clone()), true).unwrap();
    let check_b = backend_b
        .query_readonly(
            "SELECT status FROM jobs WHERE id = 7;",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap();
    assert_eq!(check_b.rows[0][0], serde_json::json!("done"));

    let backend_c =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_c.clone()), true).unwrap();
    let check_c = backend_c
        .query_readonly(
            "SELECT status FROM jobs WHERE id = 9;",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap();
    assert_eq!(
        check_c.rows[0][0],
        serde_json::json!("queued"),
        "isolate_copy must leave original gamma.sqlite untouched"
    );
}

#[test]
fn batch_task_specs_fail_closed_on_contradictory_write_policies() {
    let dir = tempfile::tempdir().unwrap();
    let bad_task = serde_json::json!({
        "db": ":memory:",
        "prompt": "SELECT 1;",
        "read_only": true,
        "yolo": true,
    });
    let path = dir.path().join("bad_batch.jsonl");
    std::fs::write(&path, format!("{bad_task}\n")).unwrap();
    let err = crate::batch_cmd::read_batch_task_specs(&path)
        .expect_err("contradictory write policy must fail");
    assert!(err.to_string().contains("invalid write policy"), "{err}");
}

#[test]
fn batch_overrides_distinguish_absent_flags_from_explicit_false() {
    use portia_core::SessionWritePolicy::{ConfirmWrites, ReadOnly, YoloWrites};
    let mut task: batch_cmd::BatchTaskSpec = serde_json::from_value(serde_json::json!({
        "db": ":memory:", "prompt": "SELECT 1;"
    }))
    .unwrap();
    assert_eq!(task.resolve_write_policy(YoloWrites).unwrap(), YoloWrites);
    task.read_only = Some(true);
    assert_eq!(task.resolve_write_policy(YoloWrites).unwrap(), ReadOnly);
    task.read_only = None;
    task.yolo = Some(true);
    assert!(task.resolve_write_policy(ReadOnly).is_err());
    task.read_only = Some(false);
    assert_eq!(task.resolve_write_policy(ReadOnly).unwrap(), YoloWrites);
    task.yolo = Some(false);
    assert_eq!(
        task.resolve_write_policy(YoloWrites).unwrap(),
        ConfirmWrites
    );
}
