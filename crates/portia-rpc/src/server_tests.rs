use super::*;
use crate::protocol::{JsonRpcOutcome, JSONRPC_DOMAIN_ERROR};

#[test]
fn session_open_enforces_max_fleet_sessions_and_names_session_close() {
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        mock_worker.path(),
        r#"import json, sys
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op in ("reset_session", "begin_task", "prefill"):
        resp = {"status": "prefilled", "token_ids": []}
    else:
        resp = {"status": "unknown_op", "op": str(op)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    )
    .unwrap();

    let mut server = SessionFleetServer::new(RpcServerCliArgs {
        default_model: "0.8b-base".to_string(),
        default_cartridge: None,
        worker_cmd: Some(format!("python3 {}", mock_worker.path().display())),
        model_family: None,
        allow_cartridge_model_mismatch: false,
    });

    let ping = server.dispatch_rpc_request(json!(0), "ping", Some(json!({})));
    assert_eq!(ping.outcome, JsonRpcOutcome::Result(json!({"pong": true})));

    for idx in 1..=MAX_FLEET_SESSIONS {
        let resp = server.dispatch_rpc_request(
            json!(idx),
            "session.open",
            Some(json!({ "db": ":memory:", "cartridge": "none" })),
        );
        match resp.outcome {
            JsonRpcOutcome::Result(val) => {
                assert_eq!(val["session_id"], json!(format!("s-{idx}")));
            }
            JsonRpcOutcome::Error(err) => panic!("unexpected RPC error at {idx}: {err:?}"),
        }
    }

    let over_cap = server.dispatch_rpc_request(
        json!(99),
        "session.open",
        Some(json!({ "db": ":memory:", "cartridge": "none" })),
    );
    match over_cap.outcome {
        JsonRpcOutcome::Error(err) => {
            assert_eq!(err.code, JSONRPC_DOMAIN_ERROR);
            assert!(
                err.message.contains("session.close"),
                "expected error naming session.close, got: {}",
                err.message
            );
        }
        JsonRpcOutcome::Result(val) => panic!("expected cap error, got result: {val}"),
    }

    let close_resp = server.dispatch_rpc_request(
        json!(100),
        "session.close",
        Some(json!({ "session_id": "s-1" })),
    );
    match close_resp.outcome {
        JsonRpcOutcome::Result(val) => assert_eq!(val["status"], json!("closed")),
        JsonRpcOutcome::Error(err) => panic!("session.close failed: {err:?}"),
    }

    let reopen = server.dispatch_rpc_request(
        json!(101),
        "session.open",
        Some(json!({ "db": ":memory:", "cartridge": "none" })),
    );
    match reopen.outcome {
        JsonRpcOutcome::Result(val) => assert_eq!(val["session_id"], json!("s-9")),
        JsonRpcOutcome::Error(err) => panic!("session.open after session.close failed: {err:?}"),
    }
}
