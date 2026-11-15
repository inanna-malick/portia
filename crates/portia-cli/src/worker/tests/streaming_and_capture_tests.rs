#![allow(unused_imports)]
use super::*;
use crate::driver::{DriverObservation, LiveSqlSessionDriver};
use crate::model_identity::ModelIdentityError;
use crate::tui::{InteractionItem, TwoPaneTuiState};
use portia_core::relay::{RelayMachine, RelayPhase, RelayStreamEvent, TypedTurnAction};
use portia_core::{CartridgeBank, Mode, PenOwner, RouteTag, StewardAuthState};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

#[test]
fn generate_turn_streaming_and_apply_relay_stream_event_match_record_completed_relay_turn_and_support_prose_result(
) {
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r####"import json, sys
turns = [
    [
        (27604, " RESULT", [27604]),
        (60, "]", [60]),
        (1010, "Summarize schema in Markdown.\n", [1010, 1011, 198]),
        (2010, "### Schema Summary\n", [2010, 2011]),
        (2012, "- `wallets`: holds credit balances.", [2012, 2013, 2014]),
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
        .generate_turn_streaming_with_grammar(64, &portia_core::LegalModeSet::all(), |ev| {
            emitted_events.push(ev.clone());
            streamed_tui.apply_relay_stream_event(0, ev);
        })
        .unwrap();
    streamed_tui.finalize_streaming_assistant_turn(0, &completed);
    batch_tui.record_completed_relay_turn(0, &completed);

    // 4 HarnessPrefillSpan events (TurnOpen, PostMode, PostPlan, TurnComplete) + 6 TrunkTokenStepped = 10 events:
    assert_eq!(emitted_events.len(), 10);
    assert_eq!(
        emitted_events
            .iter()
            .filter(|e| matches!(e, RelayStreamEvent::HarnessPrefillSpan { .. }))
            .count(),
        4
    );
    assert_eq!(
        emitted_events
            .iter()
            .filter(|e| matches!(e, RelayStreamEvent::TrunkTokenStepped { .. }))
            .count(),
        6
    );
    assert_eq!(completed.mode, Mode::Result);
    assert_eq!(
        completed.payload,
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
        (13732, " AB", [13732]),
        (759, "ST", [759]),
        (6622, "AIN", [6622]),
        (60, "]", [60]),
        (1010, "Refuse mutation on locked record.\n", [1010, 1011, 198]),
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
    let cmd = format!("python3 {:?}", mock_worker.path());
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();

    let completed = worker
        .generate_turn_streaming_with_grammar(64, &portia_core::LegalModeSet::all(), |_| {})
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
fn worker_client_mounts_span_cartridge_once_per_phase_and_captures_pre_mlp_trace() {
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let captured_reqs = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r####"import json, sys
log_path = sys.argv[1]
turn = [
    (1234, " PRO", [1234]),
    (5678, "BE", [5678]),
    (60, "]", [60]),
    (1001, "Inspect catalog", [1001]),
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
        cap_layer = cap_layers[0] if cap_layers else req.get("capture_layer")
        if op == "reset_session":
            resp = {"status": "prefilled", "token_ids": [0]}
        elif op == "prefill":
            resp = {"status": "prefilled", "token_ids": [1, 2]}
            if cap_layer is not None:
                resp["captured_pre_mlp"] = [float(cap_layer), 0.25, -0.5]
        elif op == "sample_token":
            if tok_idx < len(turn):
                tid, piece, tids = turn[tok_idx]
                tok_idx += 1
            else:
                tid, piece, tids = (18104, " READ", [18104])
            resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
        elif op == "consume_token":
            resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
            if cap_layer is not None:
                resp["captured_pre_mlp"] = [float(cap_layer), 0.75, 1.25]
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

    let relay_open = RelayMachine::new();
    assert_eq!(
        relay_open
            .active_span_cartridge(&portia_core::LegalModeSet::all())
            .grammar,
        portia_core::GrammarCartridgeSpec::Unconstrained
    );

    // 1. `generate_turn_streaming_with_grammar` mounts `Some(span_cart.grammar)` on the first
    //    token of each trunk phase (`ModeLabel`, `PlanBody`, `PayloadBody`) and `None` on
    //    subsequent tokens within the same phase:
    let all_tables = vec!["oncall_sre_roster".to_string()];
    let epistemic_cart = portia_sql::EpistemicSqlGrammarCartridge {
        dialect: portia_sql::SqlDialectKind::Sqlite,
        all_table_names: &all_tables,
        catalog: portia_sql::CatalogDiscovery::Undiscovered,
        steward: portia_sql::StewardWindow::default(),
        ambiguous_candidates: &[],
        mutability: portia_sql::SessionMutability::ReadWrite,
    };
    let completed = worker
        .generate_turn_streaming_with_grammar(32, &epistemic_cart, |_| {})
        .unwrap();
    assert_eq!(completed.mode, Mode::Probe);

    let raw_log = std::fs::read_to_string(captured_reqs.path()).unwrap();
    let step_reqs: Vec<serde_json::Value> = raw_log
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .filter(|r| r["op"] == "sample_token")
        .collect();
    let consume_reqs: Vec<serde_json::Value> = raw_log
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .filter(|r| r["op"] == "consume_token")
        .collect();
    // 3 ModeLabel steps + 2 PlanBody steps + 2 PayloadBody steps = 7 steps:
    assert_eq!(step_reqs.len(), 7);
    assert_eq!(consume_reqs.len(), 7);
    // Closing `\n</sql>` token (step 6) must be consumed under `CartridgeBank::Base`!
    assert_eq!(
        consume_reqs[5]["bank"],
        serde_json::json!({"ModePayload": "Probe"})
    );
    assert_eq!(consume_reqs[6]["bank"], serde_json::json!("Base"));
    assert!(step_reqs[0]["grammar_spec"].is_object());
    assert!(step_reqs[1]["grammar_spec"].is_null());
    assert!(step_reqs[2]["grammar_spec"].is_null());
    assert!(step_reqs[3]["grammar_spec"].is_object());
    assert!(step_reqs[4]["grammar_spec"].is_null());
    assert!(step_reqs[5]["grammar_spec"].is_object());
    assert!(step_reqs[6]["grammar_spec"].is_null());

    // 2. Activation capture hook (`set_capture_layer` & `take_captured_pre_mlp_trace`):
    worker.set_capture_layer(Some(22));
    worker
        .prefill_chunk(
            CartridgeBank::OrientTrunk,
            PenOwner::HarnessPen,
            "<|im_start|>assistant\n<think>\n[MODE:",
        )
        .unwrap();
    worker
        .step_one_token(
            CartridgeBank::OrientTrunk,
            PenOwner::RouterPen,
            RelayPhase::ModeLabel,
        )
        .unwrap();
    let trace = worker.take_captured_pre_mlp_trace();
    assert_eq!(
        trace,
        vec![vec![22.0f32, 0.25, -0.5], vec![22.0f32, 0.75, 1.25]]
    );
    assert!(worker.take_captured_pre_mlp_trace().is_empty());

    // 3. `reset_session` clears `captured_pre_mlp_trace`:
    worker
        .prefill_chunk(CartridgeBank::Base, PenOwner::HarnessPen, "warmup")
        .unwrap();
    assert_eq!(worker.captured_layer_trace().len(), 1);
    worker.reset_session().unwrap();
    assert!(worker.take_captured_pre_mlp_trace().is_empty());
}

#[test]
fn live_turn_loop_seals_a_sampled_mode_outside_the_mounted_grammar() {
    // T1-3 regression lock: the production turn loop binds `grammar.legal_modes()` for every router
    // decision, so a sampled label the mounted cartridge seals fails closed with a typed
    // `CoreProtocolError::IllegalModeForState` instead of reaching a payload grammar.
    //
    // A fresh session has discovered nothing, so `Mode::Read` is sealed; this scripted worker
    // emits ` READ]` anyway (a sampler that ignores its grammar).
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL);
         INSERT INTO wallets VALUES (101, 'Inanna');",
        5,
    )
    .unwrap();
    assert_eq!(
        driver.legal_modes().unwrap().as_slice(),
        &[Mode::Probe, Mode::Ask, Mode::Abstain]
    );

    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r#"import json, sys
turns = [
    [(18104, " READ", [18104]), (60, "]", [60]), (1001, "Read.\n", [1001]), (2001, "SELECT 1;\n</sql>", [2001])],
]
turn_idx = 0
tok_idx = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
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
"#;
    std::fs::write(mock_worker.path(), mock_py_code).unwrap();
    let mut worker = StdioQwenWorkerClient::spawn_shell(&format!("python3 {:?}", mock_worker.path()))
        .unwrap();

    let mut events = Vec::new();
    let err = run_live_worker_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Inspect wallet 101.",
        4,
        true,
        None,
        &mut events,
        |_| Ok("ALLOW".to_string()),
    )
    .expect_err("a sealed mode must abort the turn");
    let err_text = format!("{err:#}");
    assert!(
        err_text.contains("sealed for the current state"),
        "expected the mode seal to fire, got: {err_text}"
    );
    assert!(events.is_empty(), "the sealed turn must execute nothing");
}

