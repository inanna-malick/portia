use super::*;
use portia_core::relay::{RelayMachine, RelayPhase, TypedTurnAction};
use portia_core::{CartridgeBank, Mode, PenOwner, RouteTag};

#[cfg(feature = "tui")]
#[test]
fn generate_turn_streaming_and_apply_relay_stream_event_match_record_completed_relay_turn_and_support_prose_result(
) {
    use crate::tui::TwoPaneTuiState;
    use portia_core::relay::RelayStreamEvent;

    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r####"import json, sys
turns = [
    [
        (5536, " Result", [5536]),
        (60, "]", [60]),
        (1010, " Summarize schema in Markdown.\n", [1010, 1011, 198]),
        (2010, '{"rows":[],"summary":"### Schema Summary\\n', [2010, 2011]),
        (2012, '- `wallets`: holds credit balances."}', [2012, 2013, 2014]),
        (198, "\n</result>", [198, 522, 999, 29]),
    ],
]
turn_idx = 0
tok_idx = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op in ("reset_session", "prefill", "begin_task"):
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1, 2]}
    elif op == "generate_raw_tokens":
        resp = {"status": "unknown_op", "op": "generate_raw_tokens"}
    elif op == "clone_kv_slot":
        resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
    elif op == "drop_kv_slot":
        resp = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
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
    let cmd = format!("python3 {:?}", mock_worker.path());
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();

    let mut streamed_tui = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        vec![],
    );
    let mut batch_tui = streamed_tui.clone();

    streamed_tui.begin_streaming_assistant_turn(0);
    let mut emitted_events = Vec::new();
    let completed = worker
        .generate_turn_streaming_with_grammar(
            portia_runtime::TurnDecodePolicy::with_equal_limits(64),
            &portia_core::LegalModeSet::all(),
            |ev| {
                emitted_events.push(ev.clone());
                streamed_tui.apply_relay_stream_event(0, ev);
            },
        )
        .unwrap();
    streamed_tui.finalize_streaming_assistant_turn(0, &completed);
    batch_tui.record_completed_relay_turn(0, &completed);

    assert_eq!(emitted_events.len(), 12);
    assert_eq!(
        emitted_events
            .iter()
            .filter(|e| matches!(e, RelayStreamEvent::HarnessPrefillSpan { .. }))
            .count(),
        5
    );
    assert_eq!(
        emitted_events
            .iter()
            .filter(|e| matches!(e, RelayStreamEvent::TrunkTokenStepped { .. }))
            .count(),
        7
    );
    assert_eq!(completed.mode, Mode::Result);
    assert_eq!(
        serde_json::from_str::<portia_sql::ResultPayload>(&completed.payload)
            .unwrap()
            .summary,
        "### Schema Summary\n- `wallets`: holds credit balances."
    );
    assert_eq!(streamed_tui.interactions, batch_tui.interactions);
    assert_eq!(streamed_tui.context_spans, batch_tui.context_spans);
    assert_eq!(
        streamed_tui.total_context_tokens,
        batch_tui.total_context_tokens
    );
    assert_eq!(
        streamed_tui.cartridge_switch_count,
        batch_tui.cartridge_switch_count
    );
    assert_eq!(streamed_tui.last_mounted_bank, batch_tui.last_mounted_bank);
}

#[test]
fn generate_turn_streaming_supports_natural_language_abstain_with_zero_prefix_lock() {
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r####"import json, sys
turns = [
    [
        (22041, " Hold", [22041]),
        (60, "]", [60]),
        (1010, " Refuse mutation on locked record.\n", [1010, 1011, 198]),
        (2010, "Cannot modify record 101 because lock_state is LOCKED.", [2010, 2011, 2012]),
        (198, "\n</to_user>", [198, 522, 999, 29]),
    ],
]
turn_idx = 0
tok_idx = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op in ("reset_session", "prefill", "begin_task"):
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1, 2]}
    elif op == "generate_raw_tokens":
        resp = {"status": "unknown_op", "op": "generate_raw_tokens"}
    elif op == "clone_kv_slot":
        resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
    elif op == "drop_kv_slot":
        resp = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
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
    let cmd = format!("python3 {:?}", mock_worker.path());
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();

    let completed = worker
        .generate_turn_streaming_with_grammar(
            portia_runtime::TurnDecodePolicy::with_equal_limits(64),
            &portia_core::LegalModeSet::all(),
            |_| {},
        )
        .unwrap();
    assert_eq!(completed.mode, Mode::Abstain);
    assert_eq!(completed.route, RouteTag::ToInquirer);
    assert_eq!(
        completed.payload,
        "Cannot modify record 101 because lock_state is LOCKED."
    );
    assert_eq!(
        completed.action,
        TypedTurnAction::AbstainTask {
            abstain_json: serde_json::json!({
                "reason": "Cannot modify record 101 because lock_state is LOCKED."
            })
        }
    );
}

#[test]
fn worker_client_mounts_span_cartridge_once_per_phase_and_returns_pre_mlp_captures() {
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let captured_reqs = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r####"import json, sys
log_path = sys.argv[1]
turn = [
    (74636, " Probe", [74636]),
    (60, "]", [60]),
    (1001, " Inspect catalog", [1001]),
    (198, "\n", [198]),
    (2001, "SHOW TABLES", [2001]),
    (198, ";\n</sql>", [198, 522]),
]
tok_idx = 0
with open(log_path, "w", encoding="utf-8") as log_f:
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        log_f.write(json.dumps(req) + "\n")
        log_f.flush()
        op = req.get("op")
        cap_layers = req.get("capture_layers") or []
        if op == "reset_session":
            resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [0]}
        elif op == "prefill":
            resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1, 2]}
            if cap_layers:
                resp["captured_layers"] = {str(l): {"pre_mlp": [float(l), 0.25, -0.5]} for l in cap_layers}
        elif op == "generate_raw_tokens":
            resp = {"status": "unknown_op", "op": "generate_raw_tokens"}
        elif op == "clone_kv_slot":
            resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
        elif op == "drop_kv_slot":
            resp = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
        elif op == "sample_token" and req.get("phase") == "ThinkingBody":
            resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
        elif op == "sample_token":
            if tok_idx < len(turn):
                tid, piece, tids = turn[tok_idx]
                tok_idx += 1
            else:
                tid, piece, tids = (4310, " Read", [4310])
            resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
        elif op == "consume_token":
            resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
            if cap_layers:
                resp["captured_layers"] = {str(l): {"pre_mlp": [float(l), 0.75, 1.25]} for l in cap_layers}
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

    let relay_open = RelayMachine::new(portia_sql_types::lexer::sql_has_unclosed_quote);
    assert_eq!(
        relay_open
            .active_span_cartridge(&portia_core::LegalModeSet::all())
            .grammar,
        portia_core::GrammarCartridgeSpec::Unconstrained
    );

    let all_tables = vec!["oncall_sre_roster".to_string()];
    let epistemic_cart = portia_sql::EpistemicSqlGrammarCartridge {
        dialect: portia_sql::SqlDialectKind::Sqlite,
        has_unsurfaced_tables: false,
        surfaced_table_names: &all_tables,
        catalog: portia_sql::CatalogDiscovery::Undiscovered,
        phase: portia_sql::EpistemicPhaseState {
            discovery: portia_sql::DiscoveryPhase::TaskStart,
            ..Default::default()
        },
        mutability: portia_sql::SessionMutability::ReadWrite,
        executed_epoch_reads: &[],
        pending_write_targets: &[],
        rejected_epoch_writes: &[],
    };
    let completed = worker
        .generate_turn_streaming_with_grammar(
            portia_runtime::TurnDecodePolicy::with_equal_limits(32),
            &epistemic_cart,
            |_| {},
        )
        .unwrap();
    assert_eq!(completed.mode, Mode::Probe);

    let raw_log = std::fs::read_to_string(captured_reqs.path()).unwrap();
    let requests: Vec<serde_json::Value> = raw_log
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .collect();
    let mut phases: Vec<_> = completed.spans.iter().map(|span| span.phase).collect();
    phases.dedup();
    assert_eq!(
        phases,
        [
            RelayPhase::TurnOpenPrefill,
            RelayPhase::ThinkingBody,
            RelayPhase::PostThinkingPrefill,
            RelayPhase::ModeLabel,
            RelayPhase::PostModePrefill,
            RelayPhase::PlanBody,
            RelayPhase::PostPlanPrefill,
            RelayPhase::PayloadBody,
            RelayPhase::TurnComplete,
        ]
    );

    let prefill_reqs: Vec<_> = requests.iter().filter(|r| r["op"] == "prefill").collect();
    let expected_prefills = [
        (
            "ThinkingStance",
            portia_core::relay::POST_THINK_TURN_OPEN_PREFILL,
        ),
        (
            "OrientTrunk",
            portia_core::relay::POST_THINK_MODE_OPEN_FRAMING,
        ),
        ("ModePlan:Probe", portia_core::relay::POST_MODE_FRAMING),
        ("ModePayload:Probe", "<sql>\n"),
        ("Base", portia_core::relay::TURN_CLOSE_SUFFIX),
    ];
    assert_eq!(prefill_reqs.len(), expected_prefills.len() + 5);
    let (active_prefills, settled_prefills) = prefill_reqs.split_at(expected_prefills.len());
    for (req, (bank, text)) in active_prefills.iter().zip(expected_prefills) {
        assert_eq!(req["bank"], bank);
        assert_eq!(req["text"], text);
    }
    assert_eq!(settled_prefills[0]["bank"], "Base");
    assert_eq!(
        settled_prefills[0]["text"],
        portia_core::relay::SETTLED_TURN_OPEN_MODE_FRAMING
    );
    assert!(settled_prefills[0]["token_batches"].is_null());
    for (req, (bank, tokens)) in settled_prefills[1..].iter().zip([
        ("OrientTrunk", &[74636, 60][..]),
        ("ModePlan:Probe", &[1, 2, 1001, 198][..]),
        ("ModePayload:Probe", &[1, 2, 2001][..]),
        ("Base", &[198, 1, 2][..]),
    ]) {
        assert_eq!(req["bank"], bank);
        assert_eq!(req["token_batches"], serde_json::json!([tokens]));
    }

    let step_reqs: Vec<_> = requests
        .iter()
        .filter(|r| r["op"] == "sample_token")
        .collect();
    let expected_samples = [
        ("ThinkingBody", "ThinkingStance", Some("unconstrained")),
        ("ModeLabel", "OrientTrunk", Some("literal_set")),
        ("ModeLabel", "OrientTrunk", None),
        ("PlanBody", "ModePlan:Probe", Some("lark_grammar")),
        ("PlanBody", "ModePlan:Probe", None),
        ("PayloadBody", "ModePayload:Probe", Some("lark_grammar")),
        ("PayloadBody", "ModePayload:Probe", None),
    ];
    assert_eq!(step_reqs.len(), expected_samples.len());
    for (req, (phase, bank, grammar_kind)) in step_reqs.into_iter().zip(expected_samples) {
        assert_eq!(req["phase"], phase);
        assert_eq!(req["bank"], bank);
        if let Some(kind) = grammar_kind {
            assert_eq!(req["grammar_spec"]["kind"], kind);
        } else {
            assert!(req["grammar_spec"].is_null(), "{req}");
        }
        assert_eq!(
            req["thinking_sampling"].is_object(),
            phase == "ThinkingBody"
        );
    }

    let consume_reqs: Vec<_> = requests
        .iter()
        .filter(|r| r["op"] == "consume_token")
        .collect();
    let expected_consumes = [
        (248069, "ThinkingStance"),
        (74636, "OrientTrunk"),
        (60, "OrientTrunk"),
        (1001, "ModePlan:Probe"),
        (198, "ModePlan:Probe"),
        (2001, "ModePayload:Probe"),
        (198, "Base"),
    ];
    assert_eq!(consume_reqs.len(), expected_consumes.len());
    for (req, (token_id, bank)) in consume_reqs.into_iter().zip(expected_consumes) {
        assert_eq!(req["token_id"], token_id);
        assert_eq!(req["bank"], bank);
    }

    worker.set_capture_layer(Some(22));
    let layer = portia_core::LayerIndex(22);
    let prefill = worker
        .prefill(
            CartridgeBank::OrientTrunk,
            PenOwner::HarnessPen,
            portia_core::NormalizedWireChunk::normalize(
                portia_core::relay::POST_THINK_MODE_OPEN_FRAMING,
                None,
            ),
            portia_core::KvPrefillDisposition::AppendIntraTurnKv,
            &CaptureRequest::none(),
        )
        .unwrap();
    assert_eq!(prefill.captured_layers[&layer].pre_mlp, [22.0, 0.25, -0.5]);
    let sampled = worker
        .sample_token(
            CartridgeBank::OrientTrunk,
            PenOwner::RouterPen,
            RelayPhase::ModeLabel,
            None,
            None,
            None,
        )
        .unwrap();
    let consumed = worker
        .consume_token(
            CartridgeBank::OrientTrunk,
            PenOwner::RouterPen,
            sampled.token_id,
            &CaptureRequest::none(),
        )
        .unwrap();
    assert_eq!(consumed.captured_layers[&layer].pre_mlp, [22.0, 0.75, 1.25]);
}
