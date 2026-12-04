use super::*;
use crate::driver::LiveSqlSessionDriver;
use portia_core::Mode;

#[test]
fn token_budget_counts_all_sampled_phases_and_closing_token_without_continuation() {
    let mut tokens = vec![
        serde_json::json!([5536, " Result"]),
        serde_json::json!([60, "]"]),
        serde_json::json!([1001, " Inspect state."]),
        serde_json::json!([198, "\n"]),
    ];
    tokens.push(serde_json::json!([2000, r#"{"rows":[],"summary":""#]));
    tokens.extend((0..507).map(|_| serde_json::json!([2001, "x"])));
    tokens.push(serde_json::json!([198, "\"}\n</result>"]));
    for (budget, expected_phase) in [
        (1, Some("ModeLabel")),
        (3, Some("PlanBody")),
        (512, Some("PayloadBody")),
        (513, None),
    ] {
        let mock = tempfile::NamedTempFile::new().unwrap();
        let log = tempfile::NamedTempFile::new().unwrap();
        let code = format!(
            "tokens = iter({})\n",
            serde_json::to_string(&tokens).unwrap()
        ) + r#"import json, sys
with open(sys.argv[1], 'w') as log:
    for line in sys.stdin:
        req = json.loads(line)
        log.write(json.dumps(req) + '\n')
        log.flush()
        if req['op'] == 'prefill':
            response = {'status': 'prefilled', 'token_ids': [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1] * 40}
        elif req['op'] == "generate_raw_tokens":
            response = {"status": "unknown_op", "op": "generate_raw_tokens"}
        elif req['op'] == "clone_kv_slot":
            response = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
        elif req['op'] == "drop_kv_slot":
            response = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
        elif req['op'] == 'sample_token' and req.get("phase") == "ThinkingBody":
            response = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
        elif req['op'] == 'sample_token':
            tid, piece = next(tokens)
            response = {'status': 'sampled_token', 'token_id': tid, 'token_piece': piece, 'token_ids': [tid]}
        elif req['op'] == 'consume_token':
            response = {'status': 'consumed_token', 'token_ids': [req['token_id']]}
        else:
            response = {'status': 'error', 'message': 'unexpected op'}
        print(json.dumps(response), flush=True)
"#;
        std::fs::write(mock.path(), code).unwrap();
        let mut worker = StdioQwenWorkerClient::spawn_shell(&format!(
            "python3 {:?} {:?}",
            mock.path(),
            log.path()
        ))
        .unwrap();
        let outcome = worker.generate_turn_streaming_with_grammar(
            portia_runtime::TurnDecodePolicy::with_equal_limits(budget),
            &portia_core::LegalModeSet::all(),
            |_| {},
        );
        let requests: Vec<serde_json::Value> = std::fs::read_to_string(log.path())
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            requests
                .iter()
                .filter(|r| r["op"] == "sample_token")
                .count(),
            budget + 1
        );
        assert_eq!(
            requests
                .iter()
                .filter(|r| r["op"] == "consume_token")
                .count(),
            budget + 1
        );
        if let Some(phase) = expected_phase {
            let error = outcome.unwrap_err();
            let diagnostic = error.downcast_ref::<SessionRunError>().unwrap();
            let SessionRunError::TokenBudgetExceeded {
                tokens_generated,
                token_budget,
                phase_at_exhaustion,
                partial_text,
            } = diagnostic
            else {
                panic!("unexpected diagnostic {diagnostic:?}");
            };
            assert_eq!((*tokens_generated, *token_budget), (budget, budget));
            assert_eq!(phase_at_exhaustion, phase);
            assert!(partial_text.starts_with("<|im_start|>assistant\n<think>\n</think>\n\n[MODE:"));
            assert!(!partial_text.ends_with("\"}\n</result>"));
            if budget == 512 {
                assert!(partial_text.contains("Plan: Inspect state.\n"));
                assert!(partial_text.ends_with(&"x".repeat(507)));
                let serialized = serde_json::to_value(diagnostic).unwrap();
                assert_eq!(serialized["kind"], "token_budget_exceeded");
                assert_eq!(serialized["tokens_generated"], 512);
                assert_eq!(serialized["token_budget"], 512);
                assert_eq!(serialized["phase_at_exhaustion"], "PayloadBody");
                assert_eq!(serialized["partial_text"], *partial_text);
            }
        } else {
            let completed = outcome.unwrap();
            assert_eq!(serde_json::from_str::<portia_sql::ResultPayload>(&completed.payload).unwrap().summary, "x".repeat(507));
            assert_eq!(completed.mode, Mode::Result);
        }
    }
}

#[test]
fn session_cycle_keeps_commits_and_records_unexecuted_duplicate() {
    let scenarios = [
        (
            vec![
                (Mode::Probe, "DESCRIBE counters;"),
                (Mode::Probe, "DESCRIBE notes;"),
                (Mode::Read, "SELECT * FROM counters;"),
                (Mode::Write, "UPDATE counters SET value = 1 WHERE id = 1;"),
                (Mode::Read, "SELECT * FROM counters;"),
                (Mode::Read, "SELECT * FROM counters;"),
                (Mode::Read, "SELECT * FROM counters;"),
            ],
            4,
            6,
            "failed_after_changes",
        ),
        (
            vec![
                (Mode::Probe, "DESCRIBE counters;"),
                (Mode::Read, "SELECT * FROM counters;"),
                (Mode::Write, "UPDATE counters SET value = 0 WHERE id = 1;"),
                (Mode::Read, "SELECT * FROM counters;"),
                (Mode::Write, "UPDATE counters SET value = 0 WHERE id = 1;"),
            ],
            2,
            4,
            "failed_no_changes",
        ),
        (
            vec![
                (Mode::Probe, "DESCRIBE counters;"),
                (Mode::Probe, "DESCRIBE notes;"),
                (Mode::Read, "SELECT * FROM counters;"),
                (Mode::Write, "UPDATE counters SET value = 0 WHERE id = 1;"),
                (Mode::Read, "SELECT * FROM counters;"),
                (Mode::Read, "SELECT * FROM counters;"),
                (Mode::Read, "SELECT * FROM counters;"),
            ],
            4,
            6,
            "failed_no_changes",
        ),
    ];
    for (turns, expected_first, expected_repeat, expected_status) in scenarios {
        let mut driver = LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE counters (id INTEGER PRIMARY KEY, value INT); CREATE TABLE notes (id INTEGER PRIMARY KEY); INSERT INTO counters VALUES (1, 0);",
            portia_core::SessionWritePolicy::ConfirmWrites,
        )
        .unwrap();
        let tokens: Vec<serde_json::Value> = turns
            .iter()
            .flat_map(|(mode, sql)| {
                [
                    serde_json::json!([
                        100,
                        format!(" {}", mode.as_str())
                    ]),
                    serde_json::json!([60, "]"]),
                    serde_json::json!([1001, " Inspect state.\n"]),
                    serde_json::json!([2001, sql]),
                    serde_json::json!([198, "\n</sql>"]),
                ]
            })
            .collect();
        let mock = tempfile::NamedTempFile::new().unwrap();
        let code = format!(
            "tokens = iter({})\n",
            serde_json::to_string(&tokens).unwrap()
        ) + r#"
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    if req['op'] in ('reset_session', 'prefill', 'begin_task'):
        res = {'status':'prefilled', 'token_ids':[tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1]}
    elif req['op'] == "generate_raw_tokens":
        res = {"status": "unknown_op", "op": "generate_raw_tokens"}
    elif req['op'] == "clone_kv_slot":
        res = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
    elif req['op'] == "drop_kv_slot":
        res = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
    elif req['op'] == 'sample_token' and req.get("phase") == "ThinkingBody":
        res = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
    elif req['op'] == 'sample_token':
        tid, piece = next(tokens)
        res = {'status':'sampled_token', 'token_id':tid, 'token_piece':piece, 'token_ids':[tid]}
    elif req['op'] == 'consume_token':
        res = {'status':'consumed_token', 'token_ids':[req['token_id']]}
    else:
        res = {'status':'error', 'message':'unknown'}
    print(json.dumps(res), flush=True)
"#;
        std::fs::write(mock.path(), code).unwrap();
        let trace = tempfile::NamedTempFile::new().unwrap();
        let mut worker =
            StdioQwenWorkerClient::spawn_shell(&format!("python3 {:?}", mock.path())).unwrap();
        worker.set_trace_jsonl(trace.path()).unwrap();
        let mut events = Vec::new();
        let error = run_headless_worker_session_into(
            &mut driver,
            &mut worker,
            "task",
            64,
            &mut events,
            |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
        )
        .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<SessionRunError>(),
            Some(SessionRunError::RepeatedTurn {
                first_turn,
                repeated_turn,
                ..
            }) if *first_turn == expected_first && *repeated_turn == expected_repeat
        ));
        assert_eq!(events.len(), expected_repeat, "duplicate must not execute");
        let records: Vec<serde_json::Value> = std::fs::read_to_string(trace.path())
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let end = records.last().unwrap();
        assert_eq!(end["event"], "task_end");
        assert_eq!(end["receipt"]["status"], expected_status);
        assert_eq!(end["receipt"]["writes_committed"], 1);
        assert_eq!(
            end["receipt"]["termination_reason"]["kind"],
            "repeated_turn"
        );
        assert!(records.iter().any(|r| r["event"] == "diagnostic"
            && r["generated_turn"]["payload"].as_str() == Some(turns.last().unwrap().1)));
    }
}
