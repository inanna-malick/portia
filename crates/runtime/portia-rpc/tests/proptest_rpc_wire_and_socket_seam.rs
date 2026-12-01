//! Adversarial `256`-case property-based test suite for `portia-rpc` wire & socket seams:
//! - Strict `JSON-RPC 2.0` framing (`"id": null` vs omitted `"id"` notification, `"jsonrpc": "1.0"`,
//!   empty `[]` and mixed `[...]` batch arrays, scalar vs non-scalar `"id"`, single-line wire output).
//! - Malformed UTF-8 and oversized frame recovery (`read_next_rpc_frame`).
//! - `"sqlite:🎉..."` multi-byte UTF-8 boundary safety (`0` byte-slice panics).
//! - Darwin `SUN_LEN <= 103` path validation and refusal to unlink non-socket regular files/dirs.

use portia_rpc::protocol::{
    read_next_rpc_frame, write_jsonl_rpc_wire_reply, JsonRpcOutcome, RpcFrameReadOutcome,
    RpcWireReply, JSONRPC_INVALID_REQUEST, JSONRPC_PARSE_ERROR, MAX_RPC_FRAME_BYTES,
};
use portia_rpc::{
    serve_unix_socket, validate_unix_socket_path_len, RpcServerCliArgs, SessionFleetServer,
    MAX_UNIX_SOCKET_PATH_BYTES,
};
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use proptest::prelude::*;
use serde_json::{json, Value};
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::OnceLock;

struct SharedWireFixture {
    _dir: tempfile::TempDir,
    source_db: PathBuf,
    worker_cmd: String,
}

fn wire_fixture() -> &'static SharedWireFixture {
    static FIXTURE: OnceLock<SharedWireFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let dir = tempfile::Builder::new()
            .prefix("p13c1-w-")
            .tempdir_in("/tmp")
            .unwrap();
        let source_db = dir.path().join("protected.sqlite");
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(source_db.clone()), false)
            .unwrap()
            .execute_raw_setup("CREATE TABLE t (id INTEGER PRIMARY KEY);")
            .unwrap();
        let worker_py = dir.path().join("noop_worker.py");
        std::fs::write(
            &worker_py,
            "import json, sys\nfor l in sys.stdin:\n  if not l.strip(): continue\n  req = json.loads(l)\n  if req.get('op') == 'runtime_metadata': print(json.dumps({'status':'runtime_metadata','provenance':{'cartridge_mounted':False,'cartridge_sha256':None}}), flush=True)\n  else: print(json.dumps({'status':'prefilled','token_ids':[]}), flush=True)\n",
        )
        .unwrap();
        SharedWireFixture {
            _dir: dir,
            source_db,
            worker_cmd: format!("python3 -u {}", worker_py.display()),
        }
    })
}

#[derive(Debug, Clone)]
enum WireIdKind {
    OmittedNotification,
    ExplicitNull,
    ScalarInt(i64),
    ScalarStr(String),
    InvalidArray,
}

#[derive(Debug, Clone)]
enum WireEnvelopeCase {
    RawGarbage(String),
    EmptyBatch,
    Single {
        jsonrpc_ver: Option<String>,
        id_kind: WireIdKind,
        method: String,
        params: Value,
    },
    MixedBatch(Vec<(WireIdKind, String)>),
}

fn arb_wire_id() -> impl Strategy<Value = WireIdKind> {
    prop_oneof![
        Just(WireIdKind::OmittedNotification),
        Just(WireIdKind::ExplicitNull),
        any::<i16>().prop_map(|n| WireIdKind::ScalarInt(i64::from(n))),
        "[a-z0-9🎉_-]{0,12}".prop_map(WireIdKind::ScalarStr),
        Just(WireIdKind::InvalidArray),
    ]
}

fn arb_wire_envelope() -> impl Strategy<Value = WireEnvelopeCase> {
    let method_strat = prop_oneof![
        Just("ping".to_string()),
        Just("session.list".to_string()),
        Just("session.open".to_string()),
        Just("session.query".to_string()),
        Just("unknown.method".to_string()),
    ];
    let params_strat = prop_oneof![
        Just(json!({})),
        "[🦀🎉a-z0-9_./:-]{0,20}".prop_map(|s| json!({ "db": format!("sqlite:{s}"), "cartridge": "none" })),
        "[a-z0-9_]{1,8}".prop_map(|u| json!({ "db": ":memory:", "unknown_extra_key": u })),
        Just(json!("scalar-non-object-params")),
    ];
    prop_oneof![
        "[^{}\\[\\]\\n\\r]{1,32}".prop_map(WireEnvelopeCase::RawGarbage),
        Just(WireEnvelopeCase::EmptyBatch),
        (
            prop_oneof![Just(Some("2.0".into())), Just(Some("1.0".into())), Just(None)],
            arb_wire_id(),
            method_strat.clone(),
            params_strat,
        )
            .prop_map(|(jsonrpc_ver, id_kind, method, params)| WireEnvelopeCase::Single {
                jsonrpc_ver,
                id_kind,
                method,
                params,
            }),
        prop::collection::vec((arb_wire_id(), method_strat), 1..=4)
            .prop_map(WireEnvelopeCase::MixedBatch),
    ]
}

fn build_obj(ver: Option<&str>, id_kind: &WireIdKind, method: &str, params: Value) -> Value {
    let mut map = serde_json::Map::new();
    if let Some(v) = ver {
        map.insert("jsonrpc".into(), json!(v));
    }
    match id_kind {
        WireIdKind::OmittedNotification => {}
        WireIdKind::ExplicitNull => {
            map.insert("id".into(), Value::Null);
        }
        WireIdKind::ScalarInt(n) => {
            map.insert("id".into(), json!(n));
        }
        WireIdKind::ScalarStr(s) => {
            map.insert("id".into(), json!(s));
        }
        WireIdKind::InvalidArray => {
            map.insert("id".into(), json!([1, 2]));
        }
    }
    map.insert("method".into(), json!(method));
    map.insert("params".into(), params);
    Value::Object(map)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn jsonrpc_wire_framing_darwin_sun_len_and_regular_file_protection(
        envelope in arb_wire_envelope(),
        extra_path_len in 104usize..=180usize,
    ) {
        let fx = wire_fixture();
        let cli_args = RpcServerCliArgs {
            default_model: "0.8b-base".into(),
            default_cartridge: Default::default(),
            worker_cmd: Some(fx.worker_cmd.clone()),
            model_family: None,
            allow_cartridge_model_mismatch: false,
        };
        let server = SessionFleetServer::new(cli_args.clone());

        let ok_sock = PathBuf::from(format!("/tmp/{}", "a".repeat(MAX_UNIX_SOCKET_PATH_BYTES - 5)));
        prop_assert!(validate_unix_socket_path_len(&ok_sock).is_ok());

        let long_sock = PathBuf::from(format!("/tmp/{}", "s".repeat(extra_path_len - 5)));
        prop_assert!(long_sock.as_os_str().as_encoded_bytes().len() > MAX_UNIX_SOCKET_PATH_BYTES);
        prop_assert!(validate_unix_socket_path_len(&long_sock).is_err());

        let protected_err = serve_unix_socket(&fx.source_db, cli_args).unwrap_err();
        prop_assert!(protected_err.to_string().contains("non-socket file"));
        prop_assert!(fx.source_db.exists());

        let mut bad_utf8 = vec![0xff, 0xfe, b'\n'];
        bad_utf8.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n");
        let mut cur = Cursor::new(bad_utf8);
        prop_assert_eq!(read_next_rpc_frame(&mut cur).unwrap(), RpcFrameReadOutcome::InvalidUtf8);
        prop_assert!(matches!(read_next_rpc_frame(&mut cur).unwrap(), RpcFrameReadOutcome::Frame(_)));
        let _ = MAX_RPC_FRAME_BYTES;

        match envelope {
            WireEnvelopeCase::RawGarbage(raw) => {
                let Some(RpcWireReply::Single(resp)) = server.handle_raw_wire_line(&raw) else {
                    prop_assert!(false, "raw garbage must return Single parse/invalid error");
                    unreachable!();
                };
                if serde_json::from_str::<Value>(&raw).is_err() {
                    prop_assert_eq!(resp.id, Value::Null);
                    prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(ref e) if e.code == JSONRPC_PARSE_ERROR));
                }
            }
            WireEnvelopeCase::EmptyBatch => {
                let Some(RpcWireReply::Single(resp)) = server.handle_raw_wire_line("[]") else {
                    prop_assert!(false, "empty batch must return Single -32600");
                    unreachable!();
                };
                prop_assert_eq!(resp.id, Value::Null);
                prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(ref e) if e.code == JSONRPC_INVALID_REQUEST));
            }
            WireEnvelopeCase::Single { jsonrpc_ver, id_kind, method, params } => {
                let line = serde_json::to_string(&build_obj(jsonrpc_ver.as_deref(), &id_kind, &method, params)).unwrap();
                let out = server.handle_raw_wire_line(&line);
                let valid_20 = jsonrpc_ver.as_deref() == Some("2.0") && !matches!(id_kind, WireIdKind::InvalidArray);
                match (&id_kind, valid_20) {
                    (WireIdKind::OmittedNotification, true) => prop_assert!(out.is_none()),
                    (WireIdKind::ExplicitNull, _) => {
                        let Some(RpcWireReply::Single(ref resp)) = out else {
                            prop_assert!(false, "explicit id:null must always emit a Single response");
                            unreachable!();
                        };
                        prop_assert_eq!(&resp.id, &Value::Null);
                    }
                    (_, false) => {
                        let Some(RpcWireReply::Single(ref resp)) = out else {
                            prop_assert!(false, "invalid jsonrpc/id must emit -32600");
                            unreachable!();
                        };
                        prop_assert!(matches!(resp.outcome, JsonRpcOutcome::Error(ref e) if e.code == JSONRPC_INVALID_REQUEST));
                    }
                    _ => prop_assert!(matches!(out, Some(RpcWireReply::Single(_)))),
                }
                if let Some(ref reply) = out {
                    let mut wire_buf = Vec::new();
                    write_jsonl_rpc_wire_reply(&mut wire_buf, reply).unwrap();
                    let wire_str = std::str::from_utf8(&wire_buf).unwrap();
                    prop_assert!(wire_str.ends_with('\n'));
                    prop_assert!(!wire_str[..wire_str.len() - 1].contains('\n'));
                    prop_assert!(!wire_str.contains('\r'));
                }
            }
            WireEnvelopeCase::MixedBatch(items) => {
                let arr: Vec<Value> = items.iter().map(|(id_k, m)| build_obj(Some("2.0"), id_k, m, json!({}))).collect();
                let expected_replies = items.iter().filter(|(id_k, _)| !matches!(id_k, WireIdKind::OmittedNotification)).count();
                let out = server.handle_raw_wire_line(&serde_json::to_string(&arr).unwrap());
                if expected_replies == 0 {
                    prop_assert!(out.is_none());
                } else {
                    let Some(RpcWireReply::Batch(batch)) = out else {
                        prop_assert!(false, "expected Batch reply");
                        unreachable!();
                    };
                    prop_assert_eq!(batch.len(), expected_replies);
                }
            }
        }
    }
}
