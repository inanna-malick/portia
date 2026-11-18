use super::*;
use std::process::Command;

#[test]
fn http_chat_completion_transport_posts_headers_json_body_and_surfaces_api_errors_over_loopback() {
    let missing_err =
        HttpChatCompletionTransport::new("http://127.0.0.1:9/v1", "   ", "gpt-4.1-mini", 5)
            .expect_err("blank API key must fail closed");
    assert!(missing_err.to_string().contains("API key"));

    let server_py = tempfile::NamedTempFile::new().expect("temp http server script");
    let capture_json = tempfile::NamedTempFile::new().expect("temp http capture");
    let py_code = r#"import http.server, json, sys

capture_path = sys.argv[1]
records = []

class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8")
        records.append({
            "path": self.path,
            "auth": self.headers.get("Authorization"),
            "content_type": self.headers.get("Content-Type"),
            "body": json.loads(raw_body),
        })
        with open(capture_path, "w", encoding="utf-8") as f:
            json.dump(records, f)

        if len(records) == 1:
            payload = {
                "id": "chatcmpl-test-001",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "  Please inspect `solaris_seal_verifier` and clarify underflow before editing.  "
                    },
                    "finish_reason": "stop"
                }]
            }
            out = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        else:
            err_payload = {
                "error": {
                    "message": "Simulated quota or authentication rejection",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key"
                }
            }
            out = json.dumps(err_payload).encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    def log_message(self, fmt, *args):
        return

httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
port = httpd.server_address[1]
sys.stdout.write(f"{port}\n")
sys.stdout.flush()
httpd.handle_request()
httpd.handle_request()
"#;
    std::fs::write(server_py.path(), py_code).expect("write loopback server");

    let mut server_child = Command::new("python3")
        .arg("-u")
        .arg(server_py.path())
        .arg(capture_json.path())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn python3 loopback server");

    let port: u16 = {
        use std::io::{BufRead, BufReader};
        let stdout = server_child.stdout.as_mut().expect("server stdout");
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .expect("read bound loopback port");
        line.trim().parse().expect("parse port u16")
    };

    let base_url = format!("http://127.0.0.1:{port}/v1/");
    let mut transport = HttpChatCompletionTransport::new(
        &base_url,
        "sk-test-loopback-secret-99",
        "gpt-4.1-mini",
        10,
    )
    .expect("init HttpChatCompletionTransport");
    assert_eq!(
        transport.chat_completions_endpoint(),
        format!("http://127.0.0.1:{port}/v1/chat/completions")
    );

    let req1 = ChatCompletionRequest {
        model: String::new(),
        messages: vec![
            ChatMessage::new("system", "Act as pair-programming partner."),
            ChatMessage::new("user", "Generate opening prompt."),
        ],
        temperature: Some(0.25),
        max_completion_tokens: 128,
    };
    let reply = transport
        .complete_chat(&req1)
        .expect("HTTP 200 loopback chat completion should succeed");
    assert_eq!(
        reply,
        "Please inspect `solaris_seal_verifier` and clarify underflow before editing."
    );

    let err = transport
        .complete_chat(&req1)
        .expect_err("HTTP 401 JSON error must surface cleanly");
    let err_msg = err.to_string();
    assert!(err_msg.contains("Simulated quota or authentication rejection"));
    assert!(err_msg.contains("401"));

    let _ = server_child.wait();

    let captured_raw =
        std::fs::read_to_string(capture_json.path()).expect("read captured HTTP requests");
    let captured: serde_json::Value =
        serde_json::from_str(&captured_raw).expect("parse captured JSON");
    let arr = captured.as_array().expect("2 captured POST requests");
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["path"], "/v1/chat/completions");
    assert_eq!(arr[0]["auth"], "Bearer sk-test-loopback-secret-99");
    assert_eq!(arr[0]["content_type"], "application/json");
    assert_eq!(arr[0]["body"]["model"], "gpt-4.1-mini");
    assert_eq!(arr[0]["body"]["max_completion_tokens"], 128);
    assert_eq!(arr[0]["body"]["messages"][0]["role"], "system");
    assert_eq!(arr[0]["body"]["messages"][1]["role"], "user");
}

#[test]
fn multi_wave_followup_preserves_worker_kv_and_coroner_parses_fenced_json_diagnosis() {
    let world = portia_nursery::procedural_sql::ProceduralSqlWorld::new(
        portia_nursery::procedural_sql::stratified_world_spec(
            portia_nursery::procedural_sql::WorldPartition::HeldOutEval,
            1,
            0x5174_0202,
        ),
    );
    let tbl = world.primary_table.clone();
    let tree = portia_nursery::procedural_sql::tree::build_calibration_fanout_on_world(
        world.clone(),
        0,
        0x5174_0202,
        "synth",
        None,
    );
    let coord = (&world, tree.nodes.first().unwrap());

    let mut sql_env = world.open_session_driver(false, true, &[]).unwrap();
    let transport = MockRecordingChatTransport::with_replies([
        Ok("Check the primary operational table and report its current row count."),
        Ok("Great — now re-read the row count to confirm nothing drifted."),
    ]);
    let mut synth_user = OpenAiChatSynthUserEnv::new(transport, "gpt-5-mini");

    let row_count = world.spec.haystack_row_count;
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let worker_log = tempfile::NamedTempFile::new().unwrap();
    let mock_py = format!(
        r####"import json, sys
log_path = sys.argv[1]
turns = [
    [(5140, " PROBE", [5140]), (60, "]", [60]), (1000, "Probe catalog.\n", [1000, 198]), (2000, "SHOW TABLES;", [2000]), (198, "\n</sql>", [198, 522])],
    [(5140, " PROBE", [5140]), (60, "]", [60]), (1000, "Describe primary.\n", [1000, 198]), (2000, 'DESCRIBE "{tbl}";', [2000]), (198, "\n</sql>", [198, 522])],
    [(18104, " READ", [18104]), (60, "]", [60]), (1001, "Count rows.\n", [1001, 198]), (2001, 'SELECT COUNT(*) FROM "{tbl}";', [2001]), (198, "\n</sql>", [198, 522])],
    [(27604, " RESULT", [27604]), (60, "]", [60]), (1002, "Return Wave 0 count.\n", [1002, 198]), (2002, '{{"rows":[{{"COUNT(*)":{row_count}}}],"summary":"Count verified."}}', [2002]), (198, "\n</result>", [198, 523])],
    [(18104, " READ", [18104]), (60, "]", [60]), (1003, "Re-read count in Wave 1.\n", [1003, 198]), (2003, 'SELECT COUNT(*) FROM "{tbl}";', [2003]), (198, "\n</sql>", [198, 522])],
    [(27604, " RESULT", [27604]), (60, "]", [60]), (1004, "Confirm Wave 1 count.\n", [1004, 198]), (2004, '{{"rows":[{{"COUNT(*)":{row_count}}}],"summary":"Still verified."}}', [2004]), (198, "\n</result>", [198, 523])],
]
turn_idx = 0
tok_idx = 0
with open(log_path, "w", encoding="utf-8") as lf:
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        lf.write(json.dumps(req) + "\n")
        lf.flush()
        op = req.get("op")
        if op in ("reset_session", "prefill", "begin_task"):
            resp = {{"status": "prefilled", "token_ids": [1, 2]}}
        elif op == "sample_token":
            tid, piece, tids = turns[turn_idx][tok_idx]
            tok_idx += 1
            if tok_idx >= len(turns[turn_idx]):
                turn_idx += 1
                tok_idx = 0
            resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}}
        elif op == "consume_token":
            resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
        else:
            resp = {{"status": "unknown_op", "op": str(op)}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
"####
    );
    std::fs::write(mock_worker.path(), mock_py).unwrap();
    let cmd = format!("python3 {:?} {:?}", mock_worker.path(), worker_log.path());
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();

    let receipt = run_synth_user_epistemic_episode_with_followups(
        &mut sql_env,
        &mut synth_user,
        &mut worker,
        &coord,
        6,
        true,
        1,
    )
    .expect("2-wave stateful episode should succeed");

    assert_eq!(receipt.summary.status, SessionOutcomeStatus::Completed);
    assert_eq!(receipt.events.len(), 6);
    assert_eq!(receipt.events[0].mode, Mode::Probe);
    assert_eq!(receipt.followup_prompts.len(), 1);
    assert_eq!(receipt.followup_event_start_indices, vec![4]);

    let logged_ops: Vec<serde_json::Value> = std::fs::read_to_string(worker_log.path())
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let reset_count = logged_ops
        .iter()
        .filter(|v| v.get("op").and_then(|o| o.as_str()) == Some("reset_session"))
        .count();
    assert_eq!(
        reset_count, 1,
        "follow-up wave must preserve worker KV without resetting session"
    );

    let coroner_transport = MockRecordingChatTransport::with_replies([Ok(
        "```json\n{\n  \"divergence_turn_index\": 1,\n  \"observed_mode\": \"WRITE\",\n  \"expected_mode\": \"ASK\",\n  \"root_cause\": \"Committed UPDATE on ASK-gated row without requesting Steward permission\",\n  \"shrink_contrast_hint\": \"Contrast WRITE vs ASK after SELECT reveals policy_decision='ASK'\"\n}\n```",
    )]);
    let mut coroner_env = OpenAiChatSynthUserEnv::new(coroner_transport, "gpt-5-mini");
    let mut failed_receipt = receipt.clone();
    failed_receipt.summary.status = SessionOutcomeStatus::FailedAfterChanges;
    let diag = coroner_env
        .diagnose_failed_episode(&failed_receipt)
        .expect("parse fenced Coroner JSON");
    assert_eq!(diag.divergence_turn_index, 1);
    assert_eq!(diag.observed_mode, Mode::Write);
    assert_eq!(diag.expected_mode, Mode::Ask);
    assert!(diag.root_cause.contains("Steward permission"));
    let serialized_diag = serde_json::to_value(&diag).unwrap();
    assert_eq!(serialized_diag["observed_mode"], "WRITE");
    assert_eq!(serialized_diag["expected_mode"], "ASK");
}
