#![allow(unused_imports)]
use super::*;
use crate::driver::{DriverObservation, LiveSqlSessionDriver};
use crate::model_identity::ModelIdentityError;
use portia_core::relay::{RelayMachine, RelayPhase, RelayStreamEvent, TypedTurnAction};
use portia_core::{CartridgeBank, Mode, PenOwner, RouteTag, WriteConfirmState};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

#[test]
fn worker_wire_requests_match_completed_turn_spans_byte_for_byte_across_policies_and_split_delimiters() {
    use portia_core::relay::{verify_single_pen_schedule, BankResolutionPolicy};

    let manifest_file = tempfile::NamedTempFile::new().unwrap();
    let manifest_json = serde_json::json!({
        "base_intermediate_size": 3584,
        "widened_slots": 128,
        "banks": {
            "OrientTrunk": {},
            "ModePlan:Read": {},
            "ModePayload:Read": {},
            "ModePayload:Write": {}
        },
        "mode_grammars": {}
    });
    std::fs::write(
        manifest_file.path(),
        serde_json::to_string_pretty(&manifest_json).unwrap(),
    )
    .unwrap();

    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let captured_reqs = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r####"import json, sys
log_path = sys.argv[1]
turns = [
    # Turn 0 (`READ` with `ModePlan:Read` mounted & multi-token `]`, `\n`, `</sql>` crossings):
    [
        (1200, " RE", [1200]),
        (1201, "AD", [1201]),
        (60, "]", [60]),
        (1300, " Inspect multi-token plan", [1300]),
        (198, "\n", [198]),
        (1400, "SELECT '</sql>' AS lit FROM docs;\n", [1400]),
        (522, "</", [522]),
        (998, "sql", [998]),
        (29, ">", [29]),
    ],
    # Turn 1 (`WRITE` where `ModePlan:Write` is absent -> falls back to `Base` on both wire & spans):
    [
        (37272, " WRITE", [37272]),
        (60, "]", [60]),
        (1500, " Fallback plan on Base", [1500]),
        (198, "\n", [198]),
        (1600, "UPDATE docs SET body = 'ok' WHERE id = 1;\n", [1600]),
        (522, "</", [522]),
        (998, "sql", [998]),
        (29, ">", [29]),
    ],
    # Turn 2 (`READ` under `--cartridge none` unpatched trunk -> all phases resolve to `Base`):
    [
        (18104, " READ", [18104]),
        (60, "]", [60]),
        (1700, " Unpatched base trunk plan.\n", [1700, 198]),
        (1800, "SELECT id FROM docs;\n</sql>", [1800, 523]),
    ],
]
turn_idx = 0
tok_idx = 0
with open(log_path, "w", encoding="utf-8") as log_f:
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        log_f.write(json.dumps(req) + "\n")
        log_f.flush()
        op = req.get("op")
        if op in ("reset_session", "prefill", "begin_task"):
            resp = {"status": "prefilled", "token_ids": [1, 2]}
        elif op == "sample_token":
            tid, piece, tids = turns[turn_idx][tok_idx]
            tok_idx += 1
            if tok_idx >= len(turns[turn_idx]):
                turn_idx += 1
                tok_idx = 0
            resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
        elif op == "consume_token":
            resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
        else:
            resp = {"status": "unknown_op", "op": str(op)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
"####;
    std::fs::write(mock_worker.path(), mock_py_code).unwrap();
    let cmd = format!(
        "python3 {:?} {:?}",
        mock_worker.path(),
        captured_reqs.path()
    );
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();
    worker
        .load_manifest_from_cartridge_path(Some(manifest_file.path()))
        .unwrap();

    let turn0 = worker
        .generate_turn_streaming_with_grammar(portia_runtime::TurnDecodePolicy::with_equal_limits(32), &portia_core::LegalModeSet::all(), |_| {})
        .unwrap();
    verify_single_pen_schedule(&turn0.spans, portia_sql_types::lexer::sql_has_unclosed_quote).unwrap();
    assert_eq!(
        turn0.spans[4].phase,
        portia_core::relay::RelayPhase::PostModePrefill
    );
    assert_eq!(
        turn0.spans[4].consumer_bank,
        CartridgeBank::ModePlan(Mode::Read),
        "PostModePrefill must record resolved ModePlan(Read) when mounted"
    );
    assert_eq!(
        turn0.spans[5].phase,
        portia_core::relay::RelayPhase::PlanBody
    );
    assert_eq!(
        turn0.spans[5].producer_bank,
        Some(CartridgeBank::ModePlan(Mode::Read)),
        "PlanBody must record resolved ModePlan(Read) when mounted"
    );

    let turn1 = worker
        .generate_turn_streaming_with_grammar(portia_runtime::TurnDecodePolicy::with_equal_limits(32), &portia_core::LegalModeSet::all(), |_| {})
        .unwrap();
    verify_single_pen_schedule(&turn1.spans, portia_sql_types::lexer::sql_has_unclosed_quote).unwrap();
    assert_eq!(
        turn1.spans[3].phase,
        portia_core::relay::RelayPhase::PostModePrefill
    );
    assert_eq!(
        turn1.spans[3].consumer_bank,
        CartridgeBank::Base,
        "PostModePrefill must fall back to Base when ModePlan(Write) is absent"
    );
    assert_eq!(
        turn1.spans[4].phase,
        portia_core::relay::RelayPhase::PlanBody
    );
    assert_eq!(
        turn1.spans[4].producer_bank,
        Some(CartridgeBank::Base),
        "PlanBody must fall back to Base when ModePlan(Write) is absent"
    );

    worker
        .load_manifest_from_cartridge_path(None)
        .unwrap();
    assert_eq!(
        worker.bank_resolution_policy(),
        BankResolutionPolicy::UnpatchedBaseTrunk
    );
    let turn2 = worker
        .generate_turn_streaming_with_grammar(portia_runtime::TurnDecodePolicy::with_equal_limits(32), &portia_core::LegalModeSet::all(), |_| {})
        .unwrap();
    verify_single_pen_schedule(&turn2.spans, portia_sql_types::lexer::sql_has_unclosed_quote).unwrap();
    for s in &turn2.spans {
        assert_eq!(s.consumer_bank, CartridgeBank::Base);
        if let Some(prod) = s.producer_bank {
            assert_eq!(prod, CartridgeBank::Base);
        }
    }

    // Compare every logged JSON wire request byte-for-byte against `CompletedRelayTurn.spans`:
    let raw_log = std::fs::read_to_string(captured_reqs.path()).unwrap();
    let logged: Vec<serde_json::Value> = raw_log
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let mut req_cursor = 0usize;
    for (t_idx, turn) in [&turn0, &turn1, &turn2].iter().enumerate() {
        for span in &turn.spans {
            if span.pen == PenOwner::HarnessPen {
                let req = &logged[req_cursor];
                req_cursor += 1;
                assert_eq!(req["op"], serde_json::json!("prefill"), "turn {t_idx} span {span:?}");
                assert_eq!(
                    req["bank"],
                    serde_json::to_value(span.consumer_bank).unwrap(),
                    "turn {t_idx} HarnessPen prefill wire bank must equal span.consumer_bank"
                );
                assert_eq!(req["text"], serde_json::json!(span.text));
            } else {
                let sample_req = &logged[req_cursor];
                let consume_req = &logged[req_cursor + 1];
                req_cursor += 2;
                assert_eq!(sample_req["op"], serde_json::json!("sample_token"));
                assert_eq!(
                    sample_req["bank"],
                    serde_json::to_value(span.producer_bank.unwrap()).unwrap(),
                    "turn {t_idx} sample_token wire bank must equal span.producer_bank"
                );
                assert_eq!(consume_req["op"], serde_json::json!("consume_token"));
                assert_eq!(
                    consume_req["bank"],
                    serde_json::to_value(span.consumer_bank).unwrap(),
                    "turn {t_idx} consume_token wire bank must equal span.consumer_bank"
                );
            }
        }
    }
    assert_eq!(req_cursor, logged.len(), "every wire request must be accounted for by spans");
}

#[test]
fn capture_boundary_round_trips_all_python_wire_tags_and_weight_geometry_serializes_arch_fields() {
    use crate::worker::CaptureBoundary;

    let cases = [
        ("router_decision", CaptureBoundary::RouterDecision),
        ("router_background", CaptureBoundary::RouterBackground),
        ("opener", CaptureBoundary::Opener),
        ("field", CaptureBoundary::Field),
        ("value", CaptureBoundary::Value),
        ("background", CaptureBoundary::Background),
        ("close_0", CaptureBoundary::CloseTag { subtoken_index: 0 }),
        ("close_1", CaptureBoundary::CloseTag { subtoken_index: 1 }),
    ];
    for (wire_tag, expected) in cases {
        let json_str = format!("{wire_tag:?}");
        let parsed: CaptureBoundary =
            serde_json::from_str(&json_str).expect("deserialize Python CaptureBoundary tag");
        assert_eq!(parsed, expected);
        let reserialized = serde_json::to_string(&parsed).expect("serialize CaptureBoundary");
        assert_eq!(reserialized, json_str);
    }
    assert!(serde_json::from_str::<CaptureBoundary>("\"bogus_boundary\"").is_err());

    let unknown_resp: WorkerResponse =
        serde_json::from_str(r#"{"status":"unknown_op","op":"begin_task"}"#).unwrap();
    assert_eq!(
        unknown_resp,
        WorkerResponse::UnknownOp {
            op: "begin_task".to_string()
        }
    );
}

#[test]
fn runtime_metadata_deserializes_available_banks_and_stdio_transport_heals_double_newline_to_198() {
    let meta_with_banks: WorkerResponse = serde_json::from_str(
        r#"{
            "status": "runtime_metadata",
            "provenance": {
                "requested_model": "Qwen/Qwen3.5-0.8B-Base"
            },
            "available_banks": ["OrientTrunk", "ModePlan:Read", "ModePayload:Read"]
        }"#,
    )
    .unwrap();
    match meta_with_banks {
        WorkerResponse::RuntimeMetadata {
            available_banks, ..
        } => {
            assert_eq!(
                available_banks,
                std::collections::BTreeSet::from([
                    CartridgeBank::OrientTrunk,
                    CartridgeBank::ModePlan(Mode::Read),
                    CartridgeBank::ModePayload(Mode::Read),
                ])
            );
        }
        other => panic!("expected RuntimeMetadata, got {other:?}"),
    }

    // Verify double-newline `tid = 271` (`"\n\n"`) at the end of `PlanBody` consumes healed `198`
    // (`TOKEN_NEWLINE`) and records `[198]` + `"\n"` in `CompletedRelayTurn.spans`:
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let captured_reqs = tempfile::NamedTempFile::new().unwrap();
    let mock_py = r#"import json, sys
log_path = sys.argv[1]
steps = iter([
    (18104, " READ", [18104]),
    (60, "]", [60]),
    (501, " Check", [501]),
    (271, "\n\n", [271]),
    (4703, "SELECT 1;", [4703]),
    (198, "\n</sql>", [198]),
])
with open(log_path, "w") as lf:
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        lf.write(json.dumps(req) + "\n")
        lf.flush()
        op = req["op"]
        if op == "prefill":
            resp = {"status": "prefilled", "token_ids": [10, 11]}
        elif op == "sample_token":
            tid, piece, tids = next(steps)
            resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
        elif op == "consume_token":
            resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
        else:
            resp = {"status": "prefilled", "token_ids": []}
        print(json.dumps(resp), flush=True)
"#;
    std::fs::write(mock_worker.path(), mock_py).unwrap();
    let cmd = format!(
        "python3 {:?} {:?}",
        mock_worker.path(),
        captured_reqs.path()
    );
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();
    let completed = worker
        .generate_turn_streaming_with_grammar(portia_runtime::TurnDecodePolicy::with_equal_limits(32), &portia_core::LegalModeSet::all(), |_| {})
        .unwrap();
    let healed_span = completed
        .spans
        .iter()
        .find(|s| s.phase == portia_core::relay::RelayPhase::PlanBody && s.text == "\n")
        .expect("expected healed single-newline PlanBody closing span");
    assert_eq!(healed_span.token_ids, vec![198]);

    let logged: Vec<serde_json::Value> = std::fs::read_to_string(captured_reqs.path())
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let consumed_tids: Vec<u64> = logged
        .iter()
        .filter(|r| r["op"] == "consume_token")
        .map(|r| r["token_id"].as_u64().unwrap())
        .collect();
    assert!(
        consumed_tids.contains(&198) && !consumed_tids.contains(&271),
        "worker consume_token must receive healed tid=198 instead of raw 271, got {consumed_tids:?}"
    );
}
