//! Adversarial `256`-case stateful coroutine shadow-model `proptest` suite for `portia-rpc`:
//! - Drives randomized `Open | Prompt | ResumeApprove | ResumeInvalidIndex | ResumeCancel |
//!   QueryRead | QueryWriteAttempt | Inspect | Reset | Close | List` sequences against an
//!   independent shadow state machine (`G_Model`).
//! - Verifies typestate commutation (`Prompt` only in `Idle`, `Resume` only in `AwaitingAskReply`),
//!   conversational chitchat `[MODE: ASK]` completion (`status == "idle"`), `MAX_FLEET_SESSIONS`
//!   slot conservation even after failed `Open`s, `Esc`-cancel cleanup (`total_tokens_in_kv == 0`),
//!   and `isolate_db_copy` sandbox unlinking + byte-exact source SQLite preservation.

use portia_rpc::protocol::JsonRpcOutcome;
use portia_rpc::{RpcServerCliArgs, SessionFleetServer, MAX_FLEET_SESSIONS};
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use proptest::prelude::*;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;

const STATEFUL_MOCK_WORKER_PY: &str = r#"import json, sys
def turn(m_tid, m_str, p_tid, plan, y_tid, pay, tag):
    return [(m_tid, f" {m_str}", [m_tid]), (60, "]", [60]), (p_tid, f"{plan}\n", [p_tid, 198]), (y_tid, pay, [y_tid]), (198, f"\n{tag}", [198, 523])]
CHITCHAT_SCRIPT = [turn(5574, "ASK", 101, "Greet operator.", 201, "Hello! How can I inspect widgets?", "</to_user>")]
SELECT_ASK_SCRIPT = [
    turn(5140, "PROBE", 100, "Inspect widgets.", 200, "DESCRIBE widgets;", "</sql>"),
    turn(18104, "READ", 102, "Read widgets.", 202, "SELECT id, qty FROM widgets ORDER BY id", "</sql>"),
    turn(5574, "ASK", 103, "Confirm bump.", 203, '{"select": "Approve qty bump?", "options": ["ALLOW", "DENY"]}', "</to_user>"),
    turn(37272, "WRITE", 104, "Bump qty.", 204, "UPDATE widgets SET qty = qty + 1 WHERE id = 1", "</sql>"),
    turn(27604, "RESULT", 105, "Done.", 205, '{"updated": 1}', "</to_user>"),
]
MULTI_ASK_SCRIPT = [
    turn(5140, "PROBE", 110, "Inspect widgets.", 210, "DESCRIBE widgets;", "</sql>"),
    turn(18104, "READ", 112, "Read candidates.", 212, "SELECT id, qty FROM widgets ORDER BY id", "</sql>"),
    turn(5574, "ASK", 113, "Pick rows.", 213, '{"multiselect": "Select rows:", "options": ["id=1", "id=2", "None of the above — custom"]}', "</to_user>"),
    turn(27604, "RESULT", 114, "Reported.", 214, '{"selected": true}', "</to_user>"),
]
sessions = {}
for line in sys.stdin:
    if not line.strip(): continue
    req = json.loads(line); op = req.get("op"); slot = req.get("kv_slot", "default")
    st = sessions.setdefault(slot, {"script": CHITCHAT_SCRIPT, "t": 0, "k": 0})
    blob = json.dumps(req)
    for k, scr in (("trigger_select_warm", SELECT_ASK_SCRIPT[1:]), ("trigger_select_ask", SELECT_ASK_SCRIPT),
                   ("trigger_multi_warm", MULTI_ASK_SCRIPT[1:]), ("trigger_multi_ask", MULTI_ASK_SCRIPT),
                   ("trigger_chitchat", CHITCHAT_SCRIPT)):
        if k in blob: st["script"] = scr; break
    if op == "drop_kv_slot":
        sessions.pop(slot, None); resp = {"status": "kv_slot_dropped", "kv_slot": slot, "existed": True}
    elif op in ("reset_session", "begin_task"):
        st["t"] = 0; st["k"] = 0; resp = {"status": "prefilled", "token_ids": []}
    elif op == "prefill": resp = {"status": "prefilled", "token_ids": [11, 12]}
    elif op == "sample_token":
        scr = st["script"]; t_idx = min(st["t"], len(scr) - 1)
        tid, piece, tids = scr[t_idx][st["k"]]; st["k"] += 1
        if st["k"] >= len(scr[t_idx]): st["t"] += 1; st["k"] = 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
    elif op == "consume_token": resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    else: resp = {"status": "prefilled", "token_ids": []}
    sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
"#;

struct SharedStatefulFixture {
    _dir: tempfile::TempDir,
    source_db: PathBuf,
    source_bytes: Vec<u8>,
    anchor_sid: String,
    server: SessionFleetServer,
}

fn stateful_fixture() -> &'static SharedStatefulFixture {
    static FIXTURE: OnceLock<SharedStatefulFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let dir = tempfile::Builder::new().prefix("p13c1-s-").tempdir_in("/tmp").unwrap();
        let source_db = dir.path().join("seed.sqlite");
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(source_db.clone()), false)
            .unwrap()
            .execute_raw_setup(
                "CREATE TABLE widgets (id INTEGER PRIMARY KEY, qty INTEGER);
                 INSERT INTO widgets VALUES (1, 10), (2, 20);",
            )
            .unwrap();
        let source_bytes = std::fs::read(&source_db).unwrap();
        let worker_py = dir.path().join("mock_worker.py");
        std::fs::write(&worker_py, STATEFUL_MOCK_WORKER_PY).unwrap();
        let server = SessionFleetServer::new(RpcServerCliArgs {
            default_model: "0.8b-base".into(),
            default_cartridge: None,
            worker_cmd: Some(format!("python3 -u {}", worker_py.display())),
            model_family: None,
            allow_cartridge_model_mismatch: false,
        });
        let JsonRpcOutcome::Result(val) = server
            .dispatch_rpc_request(json!(0), "session.open", Some(json!({"db": ":memory:", "cartridge": "none"})))
            .outcome
        else {
            panic!("anchor session.open failed");
        };
        let anchor_sid = val["session_id"].as_str().unwrap().to_string();
        SharedStatefulFixture { _dir: dir, source_db, source_bytes, anchor_sid, server }
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ShadowMode {
    Idle,
    AwaitingSelect,
    AwaitingMulti,
}

#[derive(Debug, Clone)]
struct ShadowSlot {
    mode: ShadowMode,
    read_only: bool,
    empty_mem: bool,
    isolated: bool,
    probed: bool,
    needs_reset: bool,
}

#[derive(Debug, Clone)]
enum RpcOp {
    Open { read_only: bool, isolate_copy: bool, bad_sqlite_emoji: bool },
    Prompt { slot_pick: usize, script: u8 },
    ResumeApprove { slot_pick: usize },
    ResumeInvalidIndex { slot_pick: usize },
    ResumeCancel { slot_pick: usize },
    QueryRead { slot_pick: usize },
    QueryWriteAttempt { slot_pick: usize },
    Inspect { slot_pick: usize },
    Reset { slot_pick: usize },
    Close { slot_pick: usize },
    List,
}

fn arb_rpc_op() -> impl Strategy<Value = RpcOp> {
    prop_oneof![
        (any::<bool>(), any::<bool>(), prop::bool::weighted(0.2))
            .prop_map(|(read_only, isolate_copy, bad_sqlite_emoji)| RpcOp::Open { read_only, isolate_copy, bad_sqlite_emoji }),
        (0usize..4, 0u8..3).prop_map(|(slot_pick, script)| RpcOp::Prompt { slot_pick, script }),
        (0usize..4).prop_map(|slot_pick| RpcOp::ResumeApprove { slot_pick }),
        (0usize..4).prop_map(|slot_pick| RpcOp::ResumeInvalidIndex { slot_pick }),
        (0usize..4).prop_map(|slot_pick| RpcOp::ResumeCancel { slot_pick }),
        (0usize..4).prop_map(|slot_pick| RpcOp::QueryRead { slot_pick }),
        (0usize..4).prop_map(|slot_pick| RpcOp::QueryWriteAttempt { slot_pick }),
        (0usize..4).prop_map(|slot_pick| RpcOp::Inspect { slot_pick }),
        (0usize..4).prop_map(|slot_pick| RpcOp::Reset { slot_pick }),
        (0usize..4).prop_map(|slot_pick| RpcOp::Close { slot_pick }),
        Just(RpcOp::List),
    ]
}

struct FleetCleanupGuard<'a>(&'a SessionFleetServer, &'a str);
impl Drop for FleetCleanupGuard<'_> {
    fn drop(&mut self) {
        if let JsonRpcOutcome::Result(val) = self.0.dispatch_rpc_request(json!(0), "session.list", Some(json!({}))).outcome {
            if let Some(arr) = val["sessions"].as_array() {
                for sid in arr.iter().filter_map(|it| it["session_id"].as_str()).filter(|&s| s != self.1) {
                    let _ = self.0.dispatch_rpc_request(json!(0), "session.close", Some(json!({"session_id": sid})));
                }
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, failure_persistence: None, .. ProptestConfig::default() })]

    #[test]
    fn stateful_rpc_coroutine_shadow_model_commutes(ops in prop::collection::vec(arb_rpc_op(), 1..=16)) {
        let fx = stateful_fixture();
        let server = &fx.server;
        let _cleanup = FleetCleanupGuard(server, &fx.anchor_sid);
        let mut shadow: BTreeMap<String, ShadowSlot> = BTreeMap::new();
        let dynamic_cap = MAX_FLEET_SESSIONS - 1;

        for (step, op) in ops.into_iter().enumerate() {
            let pick_id = |map: &BTreeMap<String, ShadowSlot>, idx: usize| -> String {
                map.keys().nth(idx % map.len().max(1)).cloned().unwrap_or_else(|| "s-999999".into())
            };
            let req_id = json!(step as u64 + 1);
            match op {
                RpcOp::Open { read_only, isolate_copy, bad_sqlite_emoji } => {
                    let db_arg = if bad_sqlite_emoji {
                        "sqlite:🦀_missing_file.sqlite".to_string()
                    } else if isolate_copy || read_only {
                        fx.source_db.display().to_string()
                    } else {
                        ":memory:".to_string()
                    };
                    let resp = server.dispatch_rpc_request(req_id, "session.open", Some(json!({
                        "db": db_arg, "cartridge": "none", "read_only": read_only, "isolate_db_copy": isolate_copy,
                    })));
                    if bad_sqlite_emoji || shadow.len() >= dynamic_cap {
                        prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_)));
                    } else {
                        let JsonRpcOutcome::Result(val) = resp.outcome else {
                            prop_assert!(false, "expected session.open ok, got {:?}", resp.outcome);
                            unreachable!();
                        };
                        let sid = val["session_id"].as_str().unwrap().to_string();
                        shadow.insert(sid, ShadowSlot { mode: ShadowMode::Idle, read_only, empty_mem: !isolate_copy && !read_only, isolated: isolate_copy, probed: false, needs_reset: true });
                    }
                }
                RpcOp::Prompt { slot_pick, script } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let warm = shadow.get(&sid).is_some_and(|s| !s.needs_reset && s.probed);
                    let marker = match (script, warm) {
                        (0, _) => "trigger_chitchat",
                        (1, true) => "trigger_select_warm",
                        (1, false) => "trigger_select_ask",
                        (_, true) => "trigger_multi_warm",
                        (_, false) => "trigger_multi_ask",
                    };
                    let resp = server.dispatch_rpc_request(req_id, "session.prompt", Some(json!({"session_id": sid, "prompt": marker})));
                    match shadow.get_mut(&sid) {
                        Some(st) if st.mode == ShadowMode::Idle => {
                            if st.needs_reset { st.probed = false; st.needs_reset = false; }
                            if st.empty_mem && script != 0 {
                                prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_)));
                                st.needs_reset = true;
                            } else {
                                let JsonRpcOutcome::Result(val) = resp.outcome else {
                                    prop_assert!(false, "Idle prompt must succeed: {:?}", resp.outcome);
                                    unreachable!();
                                };
                                match script {
                                    0 => prop_assert_eq!(val["status"].as_str(), Some("completed")),
                                    1 => { prop_assert_eq!(val["status"].as_str(), Some("awaiting_ask_reply")); st.probed = true; st.mode = ShadowMode::AwaitingSelect; }
                                    _ => { prop_assert_eq!(val["status"].as_str(), Some("awaiting_ask_reply")); st.probed = true; st.mode = ShadowMode::AwaitingMulti; }
                                }
                            }
                        }
                        _ => prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_))),
                    }
                }
                RpcOp::ResumeApprove { slot_pick } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let params = match shadow.get(&sid).map(|s| &s.mode) {
                        Some(ShadowMode::AwaitingMulti) => json!({"session_id": sid, "selected_indices": [0]}),
                        _ => json!({"session_id": sid, "decision": "ALLOW"}),
                    };
                    let resp = server.dispatch_rpc_request(req_id, "session.resume", Some(params));
                    match shadow.get_mut(&sid) {
                        Some(st) if st.mode != ShadowMode::Idle => {
                            if st.mode == ShadowMode::AwaitingSelect && st.read_only {
                                prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_)));
                                st.needs_reset = true;
                            } else {
                                prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Result(_)), "resume failed: {:?}", resp.outcome);
                            }
                            st.mode = ShadowMode::Idle;
                        }
                        _ => prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_))),
                    }
                }
                RpcOp::ResumeInvalidIndex { slot_pick } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let resp = server.dispatch_rpc_request(req_id, "session.resume", Some(json!({"session_id": sid, "selected_indices": [99]})));
                    prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_)));
                }
                RpcOp::ResumeCancel { slot_pick } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let resp = server.dispatch_rpc_request(req_id.clone(), "session.resume", Some(json!({"session_id": sid, "cancel": true})));
                    match shadow.get_mut(&sid) {
                        Some(st) if st.mode != ShadowMode::Idle => {
                            let JsonRpcOutcome::Result(val) = resp.outcome else {
                                prop_assert!(false, "cancel failed: {:?}", resp.outcome);
                                unreachable!();
                            };
                            prop_assert_eq!(&val["status"], &json!("cancelled"));
                            prop_assert_eq!(&val["state"], &json!("idle"));
                            if let JsonRpcOutcome::Result(iv) = server.dispatch_rpc_request(req_id, "session.inspect", Some(json!({"session_id": sid}))).outcome {
                                prop_assert_eq!(&iv["total_tokens_in_kv"], &json!(0));
                            }
                            st.mode = ShadowMode::Idle;
                            st.probed = false;
                            st.needs_reset = true;
                        }
                        _ => prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_))),
                    }
                }
                RpcOp::QueryRead { slot_pick } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let resp = server.dispatch_rpc_request(req_id, "session.query", Some(json!({"session_id": sid, "sql": "SELECT 1"})));
                    prop_assert_eq!(matches!(resp.outcome, JsonRpcOutcome::Result(_)), shadow.contains_key(&sid));
                }
                RpcOp::QueryWriteAttempt { slot_pick } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let resp = server.dispatch_rpc_request(req_id, "session.query", Some(json!({"session_id": sid, "sql": "DELETE FROM widgets"})));
                    prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_)));
                }
                RpcOp::Inspect { slot_pick } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let resp = server.dispatch_rpc_request(req_id, "session.inspect", Some(json!({"session_id": sid})));
                    prop_assert_eq!(matches!(resp.outcome, JsonRpcOutcome::Result(_)), shadow.contains_key(&sid));
                }
                RpcOp::Reset { slot_pick } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let resp = server.dispatch_rpc_request(req_id, "session.reset", Some(json!({"session_id": sid})));
                    if let Some(st) = shadow.get_mut(&sid) {
                        prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Result(_)));
                        st.mode = ShadowMode::Idle;
                        st.probed = false;
                        st.needs_reset = true;
                    } else {
                        prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_)));
                    }
                }
                RpcOp::Close { slot_pick } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let resp = server.dispatch_rpc_request(req_id, "session.close", Some(json!({"session_id": sid})));
                    if let Some(removed) = shadow.remove(&sid) {
                        let JsonRpcOutcome::Result(val) = resp.outcome else {
                            prop_assert!(false, "close failed: {:?}", resp.outcome);
                            unreachable!();
                        };
                        if removed.isolated {
                            prop_assert_eq!(&val["isolated_sandbox_removed"], &json!(true));
                        }
                    } else {
                        prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_)));
                    }
                }
                RpcOp::List => {
                    let resp = server.dispatch_rpc_request(req_id, "session.list", Some(json!({})));
                    let JsonRpcOutcome::Result(val) = resp.outcome else {
                        prop_assert!(false, "list failed: {:?}", resp.outcome);
                        unreachable!();
                    };
                    prop_assert_eq!(&val["count"], &json!(shadow.len() + 1));
                }
            }
        }
        prop_assert_eq!(&std::fs::read(&fx.source_db).unwrap(), &fx.source_bytes);
    }
}
