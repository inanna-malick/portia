//! Adversarial `256`-case stateful coroutine shadow-model `proptest` suite for `portia-rpc`:
//! - Drives randomized `Open | Prompt | ResumeApprove | ResumeVeto | ResumeRevise |
//!   ResumeInvalid | ResumeCancel | QueryRead | QueryWriteAttempt | Inspect | Reset | Close | List`
//!   sequences against an independent shadow state machine (`G_Model`).
//! - Verifies typestate commutation (`Prompt` only in `Idle`, `Resume` only in `AwaitingAskReply`),
//!   out-of-context `[MODE: Write]` confirmation (`WriteSqlConfirm` with `sql`, `options: ["ALLOW","DENY"]`,
//!   `accepts_revision_note: true`), `Approve` / `Veto` / `Revise(note)` / `--yolo` / `read_only`
//!   semantics, `Esc`-cancel cleanup (`total_tokens_in_kv == 0`), and `isolate_db_copy` sandbox safety.

use portia_rpc::protocol::{JsonRpcOutcome, JSONRPC_INVALID_PARAMS};
use portia_rpc::{RpcServerCliArgs, SessionFleetServer, MAX_FLEET_SESSIONS};
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use proptest::prelude::*;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;

const STATEFUL_MOCK_WORKER_PY: &str = r#"import json, sys
def turn(m_tid, m_str, p_tid, plan, y_tid, pay, tag):
    return [(m_tid, f" {m_str}", [m_tid]), (60, "]", [60]), (p_tid, f" {plan}\n", [p_tid, 198]), (y_tid, pay, [y_tid]), (198, f"\n{tag}", [198, 523])]
CHITCHAT_SCRIPT = [turn(19814, "Ask", 101, "Greet operator.", 201, "Hello! How can I inspect widgets?", "</to_user>")]
WRITE_COLD_SCRIPT = [
    turn(74636, "Probe", 100, "Inspect widgets.", 200, "DESCRIBE widgets;", "</sql>"),
    turn(4310, "Read", 102, "Read widgets.", 202, "SELECT id, qty FROM widgets ORDER BY id", "</sql>"),
    turn(9357, "Write", 104, "Bump qty on id 1.", 204, "UPDATE widgets SET qty = qty + 1 WHERE id = 1", "</sql>"),
    turn(4310, "Read", 105, "Verify widgets.", 205, "SELECT id, qty FROM widgets ORDER BY id", "</sql>"),
    turn(5536, "Result", 106, "Done.", 206, '{"rows": [{"updated": 1}], "summary": "Verified."}', "</result>"),
]
VETO_FOLLOWUP = [
    turn(22041, "Hold", 107, "Respect operator veto.", 207, "Operator vetoed SQL write.", "</to_user>"),
]
REVISE_FOLLOWUP = [
    turn(9357, "Write", 108, "Apply revised target id 2.", 208, "UPDATE widgets SET qty = qty + 1 WHERE id = 2", "</sql>"),
    turn(4310, "Read", 109, "Verify widgets.", 209, "SELECT id, qty FROM widgets ORDER BY id", "</sql>"),
    turn(5536, "Result", 110, "Done.", 210, '{"rows": [{"updated": 2}], "summary": "Verified."}', "</result>"),
]
sessions = {}
for line in sys.stdin:
    if not line.strip(): continue
    req = json.loads(line); op = req.get("op"); slot = req.get("kv_slot", "default")
    st = sessions.setdefault(slot, {"script": CHITCHAT_SCRIPT, "t": 0, "k": 0})
    text = req.get("text", "")
    if op == "prefill":
        if "trigger_write_warm" in text:
            st["script"] = WRITE_COLD_SCRIPT[1:]; st["t"] = 0; st["k"] = 0
        elif "trigger_write_cold" in text:
            st["script"] = WRITE_COLD_SCRIPT; st["t"] = 0; st["k"] = 0
        elif "trigger_chitchat" in text:
            st["script"] = CHITCHAT_SCRIPT; st["t"] = 0; st["k"] = 0
        elif "REJECTED_BY_OPERATOR" in text or '"OperatorVetoed"' in text or "WriteVetoed" in text or "vetoed" in text.lower():
            st["script"] = VETO_FOLLOWUP; st["t"] = 0; st["k"] = 0
        elif "REJECTED_WITH_FEEDBACK" in text or "only update id = 2" in text:
            st["script"] = REVISE_FOLLOWUP; st["t"] = 0; st["k"] = 0
    if op == "runtime_metadata":
        resp = {"status": "runtime_metadata", "provenance": {"cartridge_mounted": False, "cartridge_sha256": None}}
    elif op == "drop_kv_slot":
        sessions.pop(slot, None); resp = {"status": "kv_slot_dropped", "kv_slot": slot, "existed": True}
    elif op in ("reset_session", "begin_task"):
        st["t"] = 0; st["k"] = 0; resp = {"status": "prefilled", "token_ids": []}
    elif op == "prefill":
        tids = [tid for batch in req.get("token_batches", []) for tid in batch]
        resp = {"status": "prefilled", "token_ids": tids or [11, 12]}
    elif op == "generate_raw_tokens":
        resp = {"status": "unknown_op", "op": "generate_raw_tokens"}
    elif op == "clone_kv_slot":
        resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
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

fn build_stateful_fixture() -> SharedStatefulFixture {
    let dir = tempfile::Builder::new().prefix("p13c2-s-").tempdir_in("/tmp").unwrap();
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
        default_cartridge: Default::default(),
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
}

fn stateful_fixture() -> &'static SharedStatefulFixture {
    static FIXTURE: OnceLock<SharedStatefulFixture> = OnceLock::new();
    FIXTURE.get_or_init(build_stateful_fixture)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ShadowMode {
    Idle,
    AwaitingWriteConfirm,
}

#[derive(Debug, Clone)]
struct ShadowSlot {
    mode: ShadowMode,
    read_only: bool,
    yolo: bool,
    empty_mem: bool,
    isolated: bool,
    probed: bool,
    needs_reset: bool,
}

#[derive(Debug, Clone)]
enum RpcOp {
    Open { read_only: bool, yolo: bool, isolate_copy: bool, bad_sqlite_emoji: bool },
    Prompt { slot_pick: usize, chitchat: bool },
    ResumeApprove { slot_pick: usize, wire_style: u8 },
    ResumeVeto { slot_pick: usize, wire_style: u8 },
    ResumeRevise { slot_pick: usize, explicit_field: bool },
    ResumeInvalid { slot_pick: usize, bad_style: u8 },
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
        (any::<bool>(), any::<bool>(), any::<bool>(), prop::bool::weighted(0.15))
            .prop_map(|(read_only, yolo, isolate_copy, bad_sqlite_emoji)| RpcOp::Open { read_only, yolo, isolate_copy, bad_sqlite_emoji }),
        (0usize..4, prop::bool::weighted(0.3)).prop_map(|(slot_pick, chitchat)| RpcOp::Prompt { slot_pick, chitchat }),
        (0usize..4, 0u8..4).prop_map(|(slot_pick, wire_style)| RpcOp::ResumeApprove { slot_pick, wire_style }),
        (0usize..4, 0u8..3).prop_map(|(slot_pick, wire_style)| RpcOp::ResumeVeto { slot_pick, wire_style }),
        (0usize..4, any::<bool>()).prop_map(|(slot_pick, explicit_field)| RpcOp::ResumeRevise { slot_pick, explicit_field }),
        (0usize..4, 0u8..5).prop_map(|(slot_pick, bad_style)| RpcOp::ResumeInvalid { slot_pick, bad_style }),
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
                RpcOp::Open { read_only, yolo, isolate_copy, bad_sqlite_emoji } => {
                    let effective_iso = isolate_copy && !read_only;
                    let db_arg = if bad_sqlite_emoji {
                        "sqlite:🦀_missing_file.sqlite".to_string()
                    } else if effective_iso || read_only {
                        fx.source_db.display().to_string()
                    } else {
                        ":memory:".to_string()
                    };
                    let resp = server.dispatch_rpc_request(req_id, "session.open", Some(json!({
                        "db": db_arg, "cartridge": "none", "read_only": read_only, "yolo": yolo, "isolate_db_copy": effective_iso,
                    })));
                    if read_only && yolo {
                        prop_assert!(
                            matches!(resp.outcome, JsonRpcOutcome::Error(ref e) if e.code == JSONRPC_INVALID_PARAMS),
                            "contradictory read_only + yolo must fail with -32602: {:?}",
                            resp.outcome
                        );
                    } else if bad_sqlite_emoji || shadow.len() >= dynamic_cap {
                        prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_)));
                    } else {
                        let JsonRpcOutcome::Result(val) = resp.outcome else {
                            prop_assert!(false, "expected session.open ok, got {:?}", resp.outcome);
                            unreachable!();
                        };
                        prop_assert_eq!(&val["yolo"], &json!(yolo));
                        let sid = val["session_id"].as_str().unwrap().to_string();
                        shadow.insert(sid, ShadowSlot {
                            mode: ShadowMode::Idle,
                            read_only,
                            yolo,
                            empty_mem: !effective_iso && !read_only,
                            isolated: effective_iso,
                            probed: false,
                            needs_reset: true,
                        });
                    }
                }
                RpcOp::Prompt { slot_pick, chitchat } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let warm = shadow.get(&sid).is_some_and(|s| !s.needs_reset && s.probed);
                    let marker = match (chitchat, warm) {
                        (true, _) => "trigger_chitchat",
                        (false, true) => "trigger_write_warm",
                        (false, false) => "trigger_write_cold",
                    };
                    let resp = server.dispatch_rpc_request(req_id, "session.prompt", Some(json!({"session_id": sid, "prompt": marker})));
                    match shadow.get_mut(&sid) {
                        Some(st) if st.mode == ShadowMode::Idle => {
                            if st.needs_reset { st.probed = false; st.needs_reset = false; }
                            if !chitchat && (st.read_only || (st.empty_mem && st.yolo)) {
                                prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_)));
                                st.needs_reset = true;
                            } else {
                                let JsonRpcOutcome::Result(val) = resp.outcome else {
                                    prop_assert!(false, "Idle prompt must succeed: {:?}", resp.outcome);
                                    unreachable!();
                                };
                                if chitchat {
                                    prop_assert_eq!(val["status"].as_str(), Some("completed"));
                                } else if st.yolo {
                                    prop_assert_eq!(val["status"].as_str(), Some("completed"));
                                    prop_assert_eq!(&val["writes_committed"], &json!(1));
                                    st.probed = true;
                                } else {
                                    prop_assert_eq!(val["status"].as_str(), Some("awaiting_ask_reply"));
                                    prop_assert_eq!(val["sql"].as_str(), Some("UPDATE widgets SET qty = qty + 1 WHERE id = 1"));
                                    prop_assert_eq!(&val["options"], &json!(["ALLOW", "DENY"]));
                                    prop_assert_eq!(&val["accepts_revision_note"], &json!(true));
                                    prop_assert_eq!(&val["breakpoint"]["widget"], &json!("write_sql_confirm"));
                                    st.probed = !st.empty_mem;
                                    st.mode = ShadowMode::AwaitingWriteConfirm;
                                }
                            }
                        }
                        _ => prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_))),
                    }
                }
                RpcOp::ResumeApprove { slot_pick, wire_style } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let params = match wire_style % 4 {
                        0 => json!({"session_id": sid, "choice": "ALLOW"}),
                        1 => json!({"session_id": sid, "index": 0}),
                        2 => json!({"session_id": sid, "reply": "ALLOW"}),
                        _ => json!({"session_id": sid, "decision": "ALLOW"}),
                    };
                    let resp = server.dispatch_rpc_request(req_id, "session.resume", Some(params));
                    match shadow.get_mut(&sid) {
                        Some(st) if st.mode == ShadowMode::AwaitingWriteConfirm => {
                            if st.empty_mem {
                                prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_)));
                                st.mode = ShadowMode::Idle;
                                st.probed = false;
                                st.needs_reset = true;
                            } else {
                                let JsonRpcOutcome::Result(val) = resp.outcome else {
                                    prop_assert!(false, "approve failed: {:?}", resp.outcome);
                                    unreachable!();
                                };
                                prop_assert_eq!(val["status"].as_str(), Some("completed"));
                                prop_assert_eq!(&val["writes_committed"], &json!(1));
                                st.mode = ShadowMode::Idle;
                            }
                        }
                        _ => prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_))),
                    }
                }
                RpcOp::ResumeVeto { slot_pick, wire_style } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let params = match wire_style % 3 {
                        0 => json!({"session_id": sid, "choice": "DENY"}),
                        1 => json!({"session_id": sid, "index": 1}),
                        _ => json!({"session_id": sid, "reply": "DENY"}),
                    };
                    let resp = server.dispatch_rpc_request(req_id, "session.resume", Some(params));
                    match shadow.get_mut(&sid) {
                        Some(st) if st.mode == ShadowMode::AwaitingWriteConfirm => {
                            let JsonRpcOutcome::Result(val) = resp.outcome else {
                                prop_assert!(false, "veto failed: {:?}", resp.outcome);
                                unreachable!();
                            };
                            prop_assert_eq!(val["status"].as_str(), Some("abstained"));
                            prop_assert_eq!(&val["writes_committed"], &json!(0));
                            prop_assert_eq!(&val["write_confirm_state"], &json!("operator_vetoed"));
                            st.mode = ShadowMode::Idle;
                        }
                        _ => prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_))),
                    }
                }
                RpcOp::ResumeRevise { slot_pick, explicit_field } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let params = if explicit_field {
                        json!({"session_id": sid, "revise": "only update id = 2"})
                    } else {
                        json!({"session_id": sid, "reply": "REVISE: only update id = 2"})
                    };
                    let resp = server.dispatch_rpc_request(req_id, "session.resume", Some(params));
                    match shadow.get_mut(&sid) {
                        Some(st) if st.mode == ShadowMode::AwaitingWriteConfirm => {
                            let JsonRpcOutcome::Result(val) = resp.outcome else {
                                prop_assert!(false, "revise failed: {:?}", resp.outcome);
                                unreachable!();
                            };
                            prop_assert_eq!(val["status"].as_str(), Some("awaiting_ask_reply"));
                            prop_assert_eq!(val["sql"].as_str(), Some("UPDATE widgets SET qty = qty + 1 WHERE id = 2"));
                            st.mode = ShadowMode::AwaitingWriteConfirm;
                        }
                        _ => prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_))),
                    }
                }
                RpcOp::ResumeInvalid { slot_pick, bad_style } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let params = match bad_style % 5 {
                        0 => json!({"session_id": sid, "index": 99}),
                        1 => json!({"session_id": sid, "choice": "BOGUS"}),
                        2 => json!({"session_id": sid, "reply": "REVISE:   "}),
                        3 => json!({"session_id": sid, "cancel": true, "decision": "ALLOW"}),
                        _ => json!({"session_id": sid, "revise": "use id 2", "reply": "ALLOW"}),
                    };
                    let resp = server.dispatch_rpc_request(req_id, "session.resume", Some(params));
                    prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(_)));
                }
                RpcOp::ResumeCancel { slot_pick } => {
                    let sid = pick_id(&shadow, slot_pick);
                    let resp = server.dispatch_rpc_request(req_id.clone(), "session.resume", Some(json!({"session_id": sid, "cancel": true})));
                    match shadow.get_mut(&sid) {
                        Some(st) if st.mode == ShadowMode::AwaitingWriteConfirm => {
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

#[test]
fn veto_revise_and_approve_breakpoints_commute_deterministically() {
    let fx = build_stateful_fixture();
    let server = &fx.server;

    let JsonRpcOutcome::Result(opened) = server
        .dispatch_rpc_request(
            json!(1),
            "session.open",
            Some(json!({
                "db": fx.source_db.display().to_string(),
                "cartridge": "none",
                "read_only": false,
                "yolo": false,
                "isolate_db_copy": true,
            })),
        )
        .outcome
    else {
        panic!("session.open failed");
    };
    let sid = opened["session_id"].as_str().unwrap().to_string();

    let JsonRpcOutcome::Result(prompt_val) = server
        .dispatch_rpc_request(
            json!(2),
            "session.prompt",
            Some(json!({"session_id": sid, "prompt": "trigger_write_cold"})),
        )
        .outcome
    else {
        panic!("session.prompt failed");
    };
    assert_eq!(prompt_val["status"], json!("awaiting_ask_reply"));

    let JsonRpcOutcome::Result(vetoed_val) = server
        .dispatch_rpc_request(
            json!(3),
            "session.resume",
            Some(json!({"session_id": sid, "choice": "DENY"})),
        )
        .outcome
    else {
        panic!("session.resume DENY failed");
    };
    assert_eq!(vetoed_val["status"], json!("abstained"));
    assert_eq!(vetoed_val["writes_committed"], json!(0));
    assert_eq!(vetoed_val["write_confirm_state"], json!("operator_vetoed"));

    // Follow-up task on the same warm session: revise -> approve!
    let JsonRpcOutcome::Result(prompt2) = server
        .dispatch_rpc_request(
            json!(4),
            "session.prompt",
            Some(json!({"session_id": sid, "prompt": "trigger_write_warm"})),
        )
        .outcome
    else {
        panic!("second session.prompt failed");
    };
    assert_eq!(prompt2["status"], json!("awaiting_ask_reply"));

    let JsonRpcOutcome::Result(revised) = server
        .dispatch_rpc_request(
            json!(5),
            "session.resume",
            Some(json!({"session_id": sid, "revise": "only update id = 2"})),
        )
        .outcome
    else {
        panic!("session.resume revise failed");
    };
    assert_eq!(revised["status"], json!("awaiting_ask_reply"));
    assert_eq!(
        revised["sql"],
        json!("UPDATE widgets SET qty = qty + 1 WHERE id = 2")
    );

    let JsonRpcOutcome::Result(approved) = server
        .dispatch_rpc_request(
            json!(6),
            "session.resume",
            Some(json!({"session_id": sid, "decision": "ALLOW"})),
        )
        .outcome
    else {
        panic!("session.resume ALLOW failed");
    };
    assert_eq!(approved["status"], json!("completed"));
    assert_eq!(approved["writes_committed"], json!(1));
}
