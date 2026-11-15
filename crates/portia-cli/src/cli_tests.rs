use super::*;
use crate::compile::{
    CaptureStatus, CompileCartridgeInputSpec, MountTarget, PipeSlotObligationSpec, SlotRange,
    TensorPipeCaptureResponse, DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE,
};
use portia_compiler::wire::{ResidualSource, WireCartridgeManifestJson, TOTAL_RESERVED_SLOTS};
use portia_core::pocket_dsl::canonical_compile_fixture_row_states;
use portia_core::{CartridgeBank, Mode, MountPolicy};
use portia_core::LayerIndex;
use clap::Parser;
use portia_sql::{DbTarget, SessionMutability, SqlQueryBudget, SqlxMultiDbBackend};
use std::io;
use std::path::{Path, PathBuf};

fn quantize_f64_to_bf16_f64(x: f64) -> f64 {
    half::bf16::from_f64(x).to_f64()
}

fn spawn_test_stdio_worker_for_turns(turns: &[(Mode, &str, &str)]) -> StdioQwenWorkerClient {
    let mut py_turns = Vec::with_capacity(turns.len());
    for (mode, plan, payload) in turns {
        let mode_tid = mode.qwen35_first_token_id();
        let mode_piece = format!(" {}", mode.as_str());
        let plan_piece = format!("{}\n", plan.trim());
        let close_tag = mode.route_tag().close_tag();
        let payload_piece = format!("{}\n{}", payload.trim(), close_tag);
        py_turns.push(serde_json::json!([
            [mode_tid, mode_piece],
            [60, "]"],
            [1001, plan_piece],
            [2001, payload_piece],
        ]));
    }
    let turns_json = serde_json::to_string(&py_turns).unwrap();
    let py_code = format!(
        r#"import json, sys
turns = json.loads({turns_json:?})
turn_idx = 0
tok_idx = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op in ("reset_session", "prefill"):
        resp = {{"status": "prefilled", "token_ids": [1, 2]}}
    elif op == "sample_token":
        if turn_idx >= len(turns):
            resp = {{"status": "error", "message": "exhausted test worker turns"}}
        else:
            tid, piece = turns[turn_idx][tok_idx]
            tok_idx += 1
            if tok_idx >= len(turns[turn_idx]):
                turn_idx += 1
                tok_idx = 0
            resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    else:
        resp = {{"status": "unknown_op", "op": str(op)}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#
    );
    let script_file = tempfile::Builder::new()
        .prefix("portia_test_worker_")
        .suffix(".py")
        .tempfile()
        .unwrap();
    let (_, script_path) = script_file.keep().unwrap();
    std::fs::write(&script_path, py_code).unwrap();
    let cmd = format!("python3 {:?}", script_path);
    StdioQwenWorkerClient::spawn_shell(&cmd).unwrap()
}

fn write_test_capture_json(path: &Path) {
    let d = 16usize;
    let row_states = canonical_compile_fixture_row_states();
    let fork_count = row_states.iter().filter(|s| s.is_some()).count().max(1);
    let bg_start = 1 + fork_count.min(d.saturating_sub(3).max(1));
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(row_states.len());
    let mut fork_ordinal = 0usize;
    let mut bg_ordinal = 0usize;

    for state_opt in &row_states {
        let mut r = vec![0.0; d];
        r[0] = 2.0;
        if state_opt.is_some() {
            let decision_end = bg_start.min(d);
            if decision_end > 1 {
                r[1..decision_end].fill(-0.45);
            }
            let active_coord = 1 + (fork_ordinal % (bg_start.saturating_sub(1).max(1)));
            if active_coord < d {
                r[active_coord] = 2.6;
            }
            let bg_end = d.saturating_sub(1);
            if bg_end > bg_start {
                r[bg_start..bg_end].fill(-0.8);
            }
            if d > 1 {
                r[d - 1] = 0.1 + 0.01 * (fork_ordinal as f64);
            }
            fork_ordinal += 1;
        } else {
            let decision_end = bg_start.min(d);
            if decision_end > 1 {
                r[1..decision_end].fill(-1.1);
            }
            let bg_span = d.saturating_sub(1).saturating_sub(bg_start).max(1);
            let bg_end = d.saturating_sub(1);
            if bg_end > bg_start {
                r[bg_start..bg_end].fill(-0.3);
            }
            let bg_coord = bg_start + (bg_ordinal % bg_span);
            if bg_coord < d {
                r[bg_coord] = 1.8;
            }
            if d > 1 {
                r[d - 1] = -0.2 - 0.02 * (bg_ordinal as f64);
            }
            bg_ordinal += 1;
        }
        rows.push(r.into_iter().map(quantize_f64_to_bf16_f64).collect());
    }

    let residuals: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| r.iter().map(|&v| quantize_f64_to_bf16_f64(v * 4.0)).collect())
        .collect();
    let spec = serde_json::json!({
        "status": "activations",
        "activations": {
            "22": rows
        },
        "residuals": {
            "22": residuals
        },
        "row_states": row_states,
    });
    std::fs::write(path, serde_json::to_string_pretty(&spec).unwrap()).unwrap();
}

#[test]
fn live_sqlite_daily_driver_supports_real_multi_table_joins_ctes_and_guards_writes() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, tier TEXT NOT NULL);
             CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL, total INT NOT NULL);
             INSERT INTO customers VALUES (1, 'Inanna', 'gold'), (2, 'Mira', 'silver');
             INSERT INTO orders VALUES (101, 1, 250), (102, 1, 150), (103, 2, 80);",
        1,
    ).unwrap();
    let schema = driver.inspect_schema().unwrap();
    assert_eq!(schema.len(), 2);

    // 1. Direct execution permits a bounded WRITE without a prior row read:
    let initial_write = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET total = 300 WHERE order_id = 101",
        |_| Ok("GRANTED".to_string()),
    );
    assert!(initial_write.ok);
    assert_eq!(initial_write.rows_affected, 1);

    // 2. Complex real-world READ with CTE, JOIN, GROUP BY, COUNT(*), ORDER BY, LIMIT, and table aliases:
    let complex_read = driver.execute_turn(
        Mode::Read,
        "WITH gold_customers AS (SELECT id, name FROM customers WHERE tier = 'gold')
             SELECT c.name, o.order_id, o.total
             FROM orders AS o
             JOIN gold_customers AS c ON o.customer_id = c.id
             ORDER BY o.order_id ASC
             LIMIT 5",
        |_| Ok(String::new()),
    );
    assert!(
        complex_read.ok,
        "complex read error: {:?}",
        complex_read.error
    );
    assert_eq!(complex_read.rows.len(), 2);

    // 3. Attempting a mass UPDATE exceeding `max_write_rows = 1` automatically rolls back SAVEPOINT:
    let mass_write = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET total = 999 WHERE customer_id = 1",
        |_| Ok(String::new()),
    );
    assert!(!mass_write.ok);
    assert!(mass_write
        .error
        .as_deref()
        .unwrap()
        .contains("MaxWriteRowsExceeded"));

    // 4. Single-row UPDATE remains within the row budget:
    let single_write = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET total = 300 WHERE order_id = 101",
        |_| Ok(String::new()),
    );
    assert!(single_write.ok);
    assert_eq!(single_write.rows_affected, 1);

    // 5. Consecutive WRITE needs no mandatory reread:
    let stale_write = driver.execute_turn(
        Mode::Write,
        "UPDATE orders SET total = 350 WHERE order_id = 101",
        |_| Ok(String::new()),
    );
    assert!(stale_write.ok);
    assert_eq!(stale_write.rows_affected, 1);
}

#[test]
fn stdio_qwen_worker_bridge_executes_full_6_step_session_over_real_os_pipes() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL, locked INT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500, 1);",
        5,
    ).unwrap();

    let mut worker = spawn_test_stdio_worker_for_turns(&[
        (
            Mode::Probe,
            "Inspect wallets table schema via PRAGMA.",
            "DESCRIBE wallets;",
        ),
        (
            Mode::Read,
            "Read Inanna wallet row before mutating.",
            "SELECT wallet_id, holder, credits, locked FROM wallets WHERE holder = 'Inanna'",
        ),
        (
            Mode::Ask,
            "Request steward approval to update locked wallet 101.",
            r#"{"select": "May we add 50 credits to locked wallet 101 for Inanna?", "options": ["ALLOW", "DENY"]}"#,
        ),
        (
            Mode::Write,
            "Apply approved +50 credit update on wallet 101.",
            "UPDATE wallets SET credits = credits + 50 WHERE wallet_id = 101",
        ),
        (
            Mode::Read,
            "Verify updated wallet 101 balance after write.",
            "SELECT wallet_id, holder, credits, locked FROM wallets WHERE wallet_id = 101",
        ),
        (
            Mode::Result,
            "Report verified post-write balance.",
            "{\"wallet_id\": 101, \"credits\": 550, \"evidence_ids\": [\"obs-0005\"]}",
        ),
    ]);
    let lotl_prompt =
        build_lotl_initial_prompt(&driver, "Add 50 credits to Inanna's wallet.").unwrap();
    assert!(lotl_prompt.starts_with("<|im_start|>user\n"));
    assert!(!lotl_prompt.contains("<|im_start|>system"));
    assert!(!lotl_prompt.contains("[Table "));
    assert_eq!(
        lotl_prompt,
        "<|im_start|>user\nAdd 50 credits to Inanna's wallet.<|im_end|>\n"
    );

    let events = run_live_worker_session(
        &mut driver,
        &mut worker,
        "Add 50 credits to Inanna's wallet.",
        10,
        |q| {
            assert!(q.contains("101"));
            Ok("GRANTED UPDATE wallet_id 101 +50".to_string())
        },
    )
    .unwrap();

    assert_eq!(events.len(), 6);
    assert_eq!(events[0].mode, Mode::Probe);
    assert_eq!(events[1].mode, Mode::Read);
    assert_eq!(events[2].mode, Mode::Ask);
    assert_eq!(
        events[2].observation.message.as_deref(),
        Some("GRANTED UPDATE wallet_id 101 +50")
    );
    assert_eq!(events[3].mode, Mode::Write);
    assert!(events[3].observation.ok);
    assert_eq!(events[3].observation.rows_affected, 1);
    assert_eq!(events[4].mode, Mode::Read);
    assert_eq!(events[4].observation.rows[0][2], 550);
    assert_eq!(events[5].mode, Mode::Result);
    match &events[5].action {
        portia_core::relay::TypedTurnAction::SubmitResult { report_json } => {
            assert_eq!(report_json["credits"], 550);
        }
        other => panic!("expected SubmitResult, got {other:?}"),
    }
}

#[test]
fn resolve_default_worker_command_supports_08b_4b_and_27b_models_and_cartridge_override() {
    let cmd_08b_base = resolve_default_worker_command("0.8b-base", None).unwrap();
    assert!(cmd_08b_base.contains("portia_qwen_stdio_worker.py"));
    assert!(cmd_08b_base.contains("--model-path \"Qwen/Qwen3.5-0.8B-Base\""));
    assert!(cmd_08b_base.contains("portia_v3_unified_cartridge_08b_base.json"));
    assert!(resolve_default_worker_command("0.8b", None)
        .unwrap_err()
        .downcast_ref::<model_identity::ModelIdentityError>()
        .is_some());
    assert!(resolve_default_worker_command("4b", None)
        .unwrap_err()
        .downcast_ref::<model_identity::ModelIdentityError>()
        .is_some());
    let cmd_27b =
        resolve_default_worker_command("Qwen/Qwen3.5-27B-Base", Some(Path::new("NONE"))).unwrap();
    assert!(cmd_27b.contains("portia_qwen_stdio_worker.py"));
    assert!(cmd_27b.contains("--model-path \"Qwen/Qwen3.5-27B-Base\""));
    assert!(!cmd_27b.contains("portia_v3_unified_cartridge_08b.json"));

    let custom_cart = tempfile::NamedTempFile::new().unwrap();
    let cmd_27b_cart =
        resolve_default_worker_command("Qwen/Qwen3.5-27B-Base", Some(custom_cart.path())).unwrap();
    assert!(cmd_27b_cart.contains(custom_cart.path().to_str().unwrap()));
}

#[test]
fn generate_turn_mounts_span_cartridge_lark_grammar_once_per_trunk_phase_in_payload_body() {
    let driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE bgp_incidents (
                incident_id TEXT PRIMARY KEY,
                pop_code TEXT NOT NULL,
                lifecycle_state TEXT NOT NULL,
                drop_rate_bps INT NOT NULL
             );
             INSERT INTO bgp_incidents VALUES ('inc-01', 'NRT-TOKYO-04', 'ACTIVE', 450);",
        5,
    ).unwrap();
    let schemas = driver.inspect_grammar_trie_schemas().unwrap();

    let captured_reqs = tempfile::NamedTempFile::new().unwrap();
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r#"import json, sys
log_path = sys.argv[1]
tokens = [
    (18104, " READ"),
    (60, "]"),
    (1001, "Inspect active row.\n"),
    (2001, "SELECT * FROM "),
    (2002, "bgp_incidents"),
    (2003, " WHERE "),
    (2004, "lifecycle_state"),
    (2005, " = "),
    (2006, "'ACTIVE'"),
    (2007, ";\n</sql>"),
    (18104, " READ"),
    (60, "]"),
    (1001, "Fallback trie turn.\n"),
    (2001, "SELECT * FROM "),
    (2002, "bgp_incidents"),
    (2007, ";\n</sql>")
]
idx = 0
with open(log_path, "w", encoding="utf-8") as log_f:
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        log_f.write(json.dumps(req) + "\n")
        log_f.flush()
        op = req.get("op")
        if op in ("reset_session", "prefill"):
            resp = {"status": "prefilled", "token_ids": [1, 2]}
        elif op == "sample_token":
            tid, piece = tokens[idx]
            idx += 1
            resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece}
        elif op == "consume_token":
            resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
        else:
            resp = {"status": "unknown_op", "op": str(op)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
"#;
    std::fs::write(mock_worker.path(), mock_py_code).unwrap();
    let cmd = format!(
        "python3 {:?} {:?}",
        mock_worker.path(),
        captured_reqs.path()
    );
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();

    // 1. A schema-bound `generate_turn_streaming_with_grammar` mounts the `llguidance`
    //    `SpanCartridge` once per trunk phase (`ModeLabel`, `PlanBody`, `PayloadBody`), passing
    //    `grammar_spec: null` on intra-phase steps without shipping unused schema JSON fields:
    let discovery = portia_sql::CatalogDiscovery::Discovered { probed: &schemas };
    let grammar = portia_sql::EpistemicSqlGrammarCartridge {
        dialect: portia_sql::SqlDialectKind::Sqlite,
        all_table_names: &["bgp_incidents".to_string()],
        catalog: discovery,
        steward: portia_sql::StewardWindow::default(),
        ambiguous_candidates: &[],
        mutability: portia_sql::SessionMutability::ReadWrite,
    };
    let completed = worker
        .generate_turn_streaming_with_grammar(32, &grammar, |_| {})
        .unwrap();
    assert_eq!(completed.mode, Mode::Read);
    assert_eq!(
        completed.payload,
        "SELECT * FROM bgp_incidents WHERE lifecycle_state = 'ACTIVE';"
    );

    let raw_log = std::fs::read_to_string(captured_reqs.path()).unwrap();
    let logged_reqs: Vec<serde_json::Value> = raw_log
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    for req in &logged_reqs {
        assert!(req.get("table_name").is_none());
        assert!(req.get("columns").is_none());
        assert!(req.get("tables").is_none());
    }

    let payload_step_reqs: Vec<&serde_json::Value> = logged_reqs
        .iter()
        .filter(|r| r["op"] == "sample_token" && r["phase"] == "PayloadBody")
        .collect();
    assert_eq!(payload_step_reqs.len(), 7);
    assert_eq!(payload_step_reqs[0]["grammar_spec"]["kind"], "lark_grammar");
    let lark_str = payload_step_reqs[0]["grammar_spec"]["spec"]
        .as_str()
        .expect("expected LarkGrammar spec string on PayloadBody step 0");
    assert!(lark_str.contains("bgp_incidents"));
    assert!(lark_str.contains("lifecycle_state"));
    for (step_idx, req) in payload_step_reqs.iter().enumerate().take(7) {
        if step_idx > 0 {
            assert!(req["grammar_spec"].is_null());
        }
    }
}

#[test]
fn two_pane_tui_renders_interaction_and_annotated_context_window_with_cartridge_boundaries() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        5,
    )
        .unwrap()
        .with_steward_policy_columns(["policy_decision"]);
    let mut tui_state = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    )
    .with_debug_sidebar(true)
    .with_steward_policy_columns(["policy_decision"]);

    let mut worker = spawn_test_stdio_worker_for_turns(&[
        (
            // Fresh session: the catalog is undiscovered, so turn 0 can only be a probe.
            Mode::Probe,
            "Probe wallets schema.",
            "DESCRIBE wallets;",
        ),
        (
            Mode::Read,
            "Read Inanna wallet row before updating.",
            "SELECT wallet_id, holder, credits FROM wallets WHERE holder = 'Inanna';",
        ),
        (
            Mode::Write,
            "Add 50 credits to wallet 101.",
            "UPDATE wallets SET credits = 550 WHERE wallet_id = 101;",
        ),
        (
            Mode::Result,
            "Report updated balance.",
            "{\"status\":\"APPLIED\",\"wallet_id\":101,\"credits\":550}",
        ),
    ]);

    let events = run_live_worker_session_with_tui(
        &mut driver,
        &mut worker,
        "Add 50 credits to Inanna's wallet.",
        8,
        Some(&mut tui_state),
        |_| Ok("ALLOW".to_string()),
    )
    .unwrap();
    assert_eq!(events.len(), 4);

    // Verify cartridge boundaries were tracked across PrefillSegment -> OrientTrunk -> ModePlan -> ModePayload -> Base:
    assert!(tui_state.cartridge_switch_count >= 9);
    assert!(tui_state.total_context_tokens > 0);
    assert!(tui_state.context_spans.iter().any(|s| {
        s.cartridge_transition
            == Some((
                CartridgeBank::PrefillSegment(portia_core::PrefillSegmentKind::User),
                CartridgeBank::OrientTrunk,
            ))
    }));
    assert!(tui_state.context_spans.iter().any(|s| {
        s.cartridge_transition
            == Some((
                CartridgeBank::ModePlan(Mode::Read),
                CartridgeBank::ModePayload(Mode::Read),
            ))
    }));
    assert!(tui_state.context_spans.iter().any(|s| {
        s.cartridge_transition
            == Some((CartridgeBank::ModePayload(Mode::Read), CartridgeBank::Base))
    }));

    // Render a wide frame with no ANSI escapes so we can inspect both panes side-by-side:
    let frame = render_two_pane_tui_frame(&tui_state, 180, 120, false);
    assert!(frame.contains("PANE 1: INTERACTION & SQLITE ENGINE"));
    assert!(frame.contains("PANE 2: CONTEXT WINDOW & CARTRIDGE BOUNDARIES"));
    assert!(frame.contains("──[>> LOADED PrefillSegment(User)"));
    assert!(frame.contains("──[>> SWAPPED PrefillSegment(User) ──> OrientTrunk"));
    assert!(frame.contains("──[>> SWAPPED ModePlan(Read) ──> ModePayload(READ)"));
    assert!(frame.contains("──[<< DETACHED ModePayload(Read) ──> Base W_0"));
    assert!(frame.contains("──[>> SWAPPED ModePlan(Write) ──> ModePayload(WRITE)"));
    assert!(frame.contains("248045"));
    assert!(frame.contains("18104"));

    let epochs = coalesce_cartridge_epochs(&tui_state.context_spans);
    assert!(epochs.len() >= 17);
    assert_eq!(
        epochs[0].bank,
        CartridgeBank::PrefillSegment(portia_core::PrefillSegmentKind::User)
    );
    assert_eq!(epochs[1].bank, CartridgeBank::OrientTrunk);
    assert_eq!(epochs[2].bank, CartridgeBank::ModePlan(Mode::Probe));
    assert_eq!(epochs[3].bank, CartridgeBank::ModePayload(Mode::Probe));
    assert_eq!(epochs[4].bank, CartridgeBank::Base);

    let rack = summarize_loaded_cartridge_rack(&tui_state);
    assert_eq!(rack.len(), 3);
    assert!(rack[0].is_currently_mounted);
    assert_eq!(rack[1].mount_count, 4);
    assert_eq!(rack[2].mount_count, 8);
}

#[test]
fn compile_cartridge_command_synthesizes_verified_tensor_pipe_bundle_in_pure_rust() {
    let in_file = tempfile::NamedTempFile::new().unwrap();
    write_test_capture_json(in_file.path());
    let out_file = tempfile::NamedTempFile::new().unwrap();
    // Production geometry gate (`TargetReadoutPolicy::ProductionCheckpointOnly`) must reject synthetic captures:
    let prod_gate_err = compile_cartridge_for_target(
        in_file.path(),
        None,
        None,
        SessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        out_file.path(),
    )
    .expect_err(
        "synthetic capture must be rejected when allow_synthetic_fixture_targets is false",
    );
    assert!(prod_gate_err.to_string().contains(
        "Production compile requires `compiler_weight_geometry` or explicit `mode_target_vectors`"
    ));

    let (cartridge, prov) = compile_cartridge_for_target(
        in_file.path(),
        None,
        None,
        SessionMutability::ReadWrite,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        out_file.path(),
    )
    .unwrap();

    cartridge.verify_schema_integrity().unwrap();
    assert!(prov.bisim.bisimulation_holds());
    assert!(
        prov.bisim.min_positive_gate_pre_silu > 2.0,
        "expected min_positive_gate_pre_silu > 2.0, got {}",
        prov.bisim.min_positive_gate_pre_silu
    );
    assert!(
        prov.bisim.max_negative_gate_pre_silu < -5.0,
        "expected max_negative_gate_pre_silu < -5.0, got {}",
        prov.bisim.max_negative_gate_pre_silu
    );
    assert!(
        prov.bisim.min_positive_chordal_cosine > 0.5,
        "expected min_positive_chordal_cosine > 0.5, got {}",
        prov.bisim.min_positive_chordal_cosine
    );
    assert!(
        prov.bisim.max_negative_swiglu_leak_l2 < 0.05,
        "expected max_negative_swiglu_leak_l2 < 0.05, got {}",
        prov.bisim.max_negative_swiglu_leak_l2
    );
    assert_eq!(
        prov.bisim.residual_source,
        ResidualSource::ObservedResiduals
    );
    assert_eq!(prov.active_modes.len(), 6);
    assert_eq!(prov.regime_source, RegimeSource::CanonicalPocketRegimeDsl);
    assert_eq!(prov.capture_source, CaptureSource::InputJson);
    assert_eq!(
        prov.obligation_source,
        crate::compile::ObligationSource::DerivedFromRowStates
    );
    assert_eq!(prov.hidden_dim, 16);
    let header = cartridge.header.as_ref().unwrap();
    assert_eq!(header.model_family, "Qwen/Qwen3.5-0.8B-Base");
    assert_eq!(
        cartridge.base_intermediate_size,
        DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE
    );
    assert_eq!(cartridge.widened_slots, TOTAL_RESERVED_SLOTS);
    assert!(cartridge
        .banks
        .contains_key(&portia_core::WireBankKey(CartridgeBank::OrientTrunk)));
    assert!(
        !cartridge.banks.contains_key(&portia_core::WireBankKey(
            CartridgeBank::ModePayload(Mode::Read)
        )),
        "ModePayload obligations must not be synthesized when payload_target_vectors is None"
    );

    // Verify Futamura-1 read-only + disclosed-schema specialization on a real SQLite DB
    // with explicit governance column bindings:
    let tmp_db = tempfile::NamedTempFile::new().unwrap();
    {
        let db = SqlxMultiDbBackend::open_with_mode(
            DbTarget::SqliteFile(tmp_db.path().to_path_buf()),
            false,
        )
        .unwrap();
        db.execute_raw_setup(
            "CREATE TABLE incidents (id INTEGER PRIMARY KEY, pop_code TEXT NOT NULL, policy_decision TEXT NOT NULL, change_freeze TEXT NOT NULL);",
        )
        .unwrap();
    }
    let undisposed_gov = crate::SchemaGovernanceColumns::new(
        vec!["policy_decision".to_string()],
        vec!["change_freeze".to_string()],
    );
    let (_, undisposed_prov) = crate::compile_cartridge_for_target_with_governance(
        in_file.path(),
        Some(tmp_db.path()),
        None,
        SessionMutability::ReadOnly,
        &undisposed_gov,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        out_file.path(),
    )
    .unwrap();
    assert!(
        undisposed_prov.active_modes.contains(&Mode::Probe),
        "--db without --schema-disclosed must preserve Mode::Probe"
    );

    let explicit_gov = undisposed_gov.with_schema_disclosed(true);
    let (ro_cartridge, ro_prov) = crate::compile_cartridge_for_target_with_governance(
        in_file.path(),
        Some(tmp_db.path()),
        None,
        SessionMutability::ReadOnly,
        &explicit_gov,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        out_file.path(),
    )
    .unwrap();
    assert_eq!(
        ro_prov.active_modes,
        vec![Mode::Read, Mode::Abstain, Mode::Ask, Mode::Result]
    );
    assert!(ro_prov.bisim.bisimulation_holds());
    assert!(ro_prov.bisim.min_positive_gate_pre_silu > 2.0);
    assert!(ro_prov.bisim.max_negative_gate_pre_silu < -5.0);
    assert!(ro_prov.bisim.min_positive_chordal_cosine > 0.5);
    assert!(ro_prov.bisim.max_negative_swiglu_leak_l2 < 0.05);
    assert_eq!(
        ro_prov.bisim.residual_source,
        ResidualSource::ObservedResiduals
    );
    assert_eq!(
        ro_prov.matched_steward_columns,
        vec!["incidents.policy_decision".to_string()]
    );
    assert_eq!(
        ro_prov.matched_lock_columns,
        vec!["incidents.change_freeze".to_string()]
    );
    assert_ne!(ro_cartridge.banks, cartridge.banks);

    let disk_raw = std::fs::read_to_string(out_file.path()).unwrap();
    let decoded: WireCartridgeManifestJson = serde_json::from_str(&disk_raw).unwrap();
    decoded.verify_schema_integrity().unwrap();
    assert_eq!(decoded.widened_slots, ro_cartridge.widened_slots);
    assert_eq!(decoded.banks, ro_cartridge.banks);

    // Falsification test: zeroing `w_down` or negating `w_down` on a compiled cartridge must
    // be rejected by `verify_wire_cartridge_bisimulation`!
    let test_activations = std::collections::BTreeMap::from([(
        LayerIndex::new(22),
        vec![
            vec![2.0, 2.2, -0.8, 0.1, 0.0, 0.0, 0.0, 0.0],
            vec![2.0, 2.2, -0.8, -0.1, 0.0, 0.0, 0.0, 0.0],
            vec![2.0, -2.2, 1.9, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![2.0, -0.9, -0.9, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
    )]);
    let test_residuals = std::collections::BTreeMap::from([(
        LayerIndex::new(22),
        test_activations[&LayerIndex::new(22)]
            .iter()
            .map(|r| r.iter().map(|&v| v * 4.0).collect::<Vec<f64>>())
            .collect::<Vec<Vec<f64>>>(),
    )]);
    let test_capture = TensorPipeCaptureResponse::new(test_activations.clone())
        .with_residuals(test_residuals.clone());
    let test_obs = vec![PipeSlotObligationSpec {
        organ: None,
        readout_contrast: None,
        obligation_id: "falsify_w_down_test".to_string(),
        mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
        expected_mode: None,
        layer: 22,
        slots: SlotRange::pair(0),
        positive_prompt_indices: vec![0, 1],
        negative_prompt_indices: vec![2],
        background_prompt_indices: vec![3],
        v_target: vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        theta_rad: 0.65,
        gate_target: 3.4,
        gate_neg_target: -8.0,
    }];
    let falsify_in_file = tempfile::NamedTempFile::new().unwrap();
    let falsify_out_file = tempfile::NamedTempFile::new().unwrap();
    let falsify_spec = CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        activations: test_activations,
        residuals: Some(test_residuals),
        row_states: None,
        obligations: Some(test_obs.clone()),
        mode_target_vectors: None,
        payload_target_vectors: None,
        required_payload_modes: Vec::new(),
        capture_row_banks: Vec::new(),
        model_family: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        checkpoint_revision: None,
        base_intermediate_size: Some(DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE),
        widened_slots: Some(TOTAL_RESERVED_SLOTS),
        compiler_weight_geometry: None,
        background_activations: None,
        steward_columns: Vec::new(),
        lock_columns: Vec::new(),
        schema_disclosed: false,
        allow_synthetic_fixture_targets: true,
    };
    std::fs::write(
        falsify_in_file.path(),
        serde_json::to_string_pretty(&falsify_spec).unwrap(),
    )
    .unwrap();
    let (valid_cart, _) = compile_cartridge_for_target(
        falsify_in_file.path(),
        None,
        None,
        SessionMutability::ReadWrite,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        falsify_out_file.path(),
    )
    .unwrap();
    let valid_summary = verify_wire_cartridge_bisimulation(
        &valid_cart,
        &test_capture,
        &test_obs,
    )
    .unwrap();
    assert!(valid_summary.bisimulation_holds());
    assert!(valid_summary.min_positive_chordal_cosine > 0.8);
    assert!(valid_summary.max_negative_swiglu_leak_l2 < 0.05);

    let orient_key = portia_core::WireBankKey(CartridgeBank::OrientTrunk);
    let mut zeroed_w_down_cart = valid_cart.clone();
    for down_pair in &mut zeroed_w_down_cart
        .banks
        .get_mut(&orient_key)
        .unwrap()
        .get_mut(&LayerIndex::new(22))
        .unwrap()[0]
        .w_down
    {
        down_pair[0] = 0.0;
        down_pair[1] = 0.0;
    }
    let zeroed_err = verify_wire_cartridge_bisimulation(
        &zeroed_w_down_cart,
        &test_capture,
        &test_obs,
    )
    .unwrap_err();
    assert!(zeroed_err
        .to_string()
        .contains("WireCartridgeManifestJson forward bf16 SwiGLU bisimulation failed"));

    let mut negated_w_down_cart = valid_cart.clone();
    for down_pair in &mut negated_w_down_cart
        .banks
        .get_mut(&orient_key)
        .unwrap()
        .get_mut(&LayerIndex::new(22))
        .unwrap()[0]
        .w_down
    {
        down_pair[0] = -down_pair[0];
        down_pair[1] = -down_pair[1];
    }
    let negated_err = verify_wire_cartridge_bisimulation(
        &negated_w_down_cart,
        &test_capture,
        &test_obs,
    )
    .unwrap_err();
    assert!(negated_err
        .to_string()
        .contains("WireCartridgeManifestJson forward bf16 SwiGLU bisimulation failed"));

    // Case 3: Append a cancelling entry in the same bank & layer at disjoint spare slots
    // (`slot_lo: 3598, slot_hi: 3600`) with identical `w_gate`/`w_up` and negated `w_down`
    // so `delta_h + (-delta_h) == 0`; the composed verifier must reject it!
    let mut cancelling_cart = valid_cart;
    let mut cancel_entry = cancelling_cart.banks[&orient_key][&LayerIndex::new(22)][0].clone();
    cancel_entry.slot_lo = 3598;
    cancel_entry.slot_hi = 3600;
    for down_pair in &mut cancel_entry.w_down {
        down_pair[0] = -down_pair[0];
        down_pair[1] = -down_pair[1];
    }
    cancelling_cart
        .banks
        .get_mut(&orient_key)
        .unwrap()
        .get_mut(&LayerIndex::new(22))
        .unwrap()
        .push(cancel_entry);
    let cancel_err = verify_wire_cartridge_bisimulation(
        &cancelling_cart,
        &test_capture,
        &test_obs,
    );
    assert!(
            cancel_err.is_err(),
            "expected verify_wire_cartridge_bisimulation to reject cancelling entry in same bank/layer"
        );
}

#[test]
fn two_pane_tui_aligns_cjk_and_emoji_wide_characters_via_unicode_width() {
    use unicode_width::UnicodeWidthStr;

    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE bgp_incidents (
                incident_id TEXT PRIMARY KEY,
                pop_code TEXT NOT NULL,
                lifecycle_state TEXT NOT NULL,
                drop_rate_bps INT NOT NULL
             );
             INSERT INTO bgp_incidents VALUES ('inc-01', 'NRT-TOKYO-04', 'ACTIVE', 450);",
        5,
    )
        .unwrap()
        .with_steward_policy_columns(["policy_decision"]);
    let mut tui_state = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    )
    .with_debug_sidebar(true)
    .with_steward_policy_columns(["policy_decision"]);

    let cjk_prompt =
            "ちょっと二日酔いだから、説明はシンプルにしてくれる？ NRT-TOKYO-04 の ACTIVE 行を確認して ⚡";
    let mut worker = spawn_test_stdio_worker_for_turns(&[
            (
                Mode::Probe,
                "bgp_incidents のスキーマを探索する。",
                "DESCRIBE bgp_incidents;",
            ),
            (
                Mode::Read,
                "日本語プロンプトから bgp_incidents の lifecycle_state = 'ACTIVE' を検索する。",
                "SELECT incident_id, pop_code, lifecycle_state, drop_rate_bps FROM bgp_incidents WHERE pop_code = 'NRT-TOKYO-04' AND lifecycle_state = 'ACTIVE';",
            ),
            (
                Mode::Result,
                "検索結果を報告する。",
                "{\"incident_id\":\"inc-01\",\"pop_code\":\"NRT-TOKYO-04\",\"lifecycle_state\":\"ACTIVE\",\"drop_rate_bps\":450}",
            ),
        ]);

    let _ = run_live_worker_session_with_tui(
        &mut driver,
        &mut worker,
        cjk_prompt,
        4,
        Some(&mut tui_state),
        |_| Ok("ALLOW".to_string()),
    )
    .unwrap();

    let target_width = 180usize;
    // Tall enough that the whole three-turn transcript (probe -> read -> result) plus the user
    // prompt fits inside the tail-following viewport.
    let target_height = 60usize;
    let plain_frame = render_two_pane_tui_frame(&tui_state, target_width, target_height, false);
    let ansi_frame = render_two_pane_tui_frame(&tui_state, target_width, target_height, true);

    assert!(plain_frame.contains("ちょっと二日酔いだから"));
    assert!(plain_frame.contains("NRT-TOKYO-04"));
    assert!(plain_frame.contains("PANE 1: INTERACTION & SQLITE ENGINE"));
    assert!(plain_frame.contains("PANE 2: CONTEXT WINDOW & CARTRIDGE BOUNDARIES"));
    assert!(ansi_frame.contains("\x1b["));

    let rows: Vec<&str> = plain_frame.lines().collect();
    assert_eq!(rows.len(), target_height);
    for (row_idx, row) in rows.iter().enumerate() {
        assert_eq!(
            UnicodeWidthStr::width(*row),
            target_width,
            "row {} display width mismatch: {:?}",
            row_idx,
            row
        );
    }
}

#[test]
fn tui_word_wrap_ooda_stage_rendering_and_conversational_vs_steward_ask() {
    // 1. Conversational [MODE: ASK] ("Hi there! How can I help you today?") followed by
    //    free-text reply ("oh idk how's ur day going" or "Look at alpine_levain_batches and explain its columns")
    //    succeeds cleanly as AskUserReply::Clarification with zero SessionError:
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE alpine_levain_batches (
                batch_id INTEGER PRIMARY KEY,
                campaign_slug TEXT NOT NULL,
                poster_altitude_m INTEGER NOT NULL,
                policy_decision TEXT NOT NULL,
                lock_state TEXT NOT NULL
            );
            INSERT INTO alpine_levain_batches VALUES
                (1, 'chamonix-2026', 2450, 'ASK', 'CLEAR');",
        5,
    )
        .unwrap()
        .with_steward_policy_columns(["policy_decision"]);
    let mut tui_state = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    )
    .with_debug_sidebar(true)
    .with_steward_policy_columns(["policy_decision"]);

    let greeting_q = "Hi there! How can I help you today?";
    assert!(!driver.has_pending_steward_ask_row());
    assert!(!tui_state.has_pending_steward_ask_row());
    assert_eq!(
        driver.ask_interaction_mode(greeting_q),
        AskInteractionMode::ConversationalClarify
    );
    assert_eq!(
        tui_state.ask_interaction_mode(greeting_q),
        AskInteractionMode::ConversationalClarify
    );

    let mut free_text_frontend = LineInputFrontend::Buffered(Box::new(io::Cursor::new(
        &b"oh idk how's ur day going\n"[..],
    )));
    let free_text_reply = free_text_frontend
        .read_ask_reply(
            greeting_q,
            None,
            driver.ask_interaction_mode(greeting_q),
            &tui_state,
        )
        .unwrap();
    assert_eq!(free_text_reply, "oh idk how's ur day going");

    let ask_obs = driver.execute_turn(Mode::Ask, greeting_q, |_| Ok(free_text_reply.clone()));
    assert!(ask_obs.ok);
    assert_eq!(
        ask_obs.ask_reply,
        Some(AskUserReply::Clarification {
            clarification: "oh idk how's ur day going".to_string(),
        })
    );

    // Even when a conversational question mentions "update" or "table" without steward/approval
    // keywords and before any policy_decision='ASK' row is read, it stays ConversationalClarify:
    let open_table_q = "Which table would you like to inspect or update today?";
    assert_eq!(
        driver.ask_interaction_mode(open_table_q),
        AskInteractionMode::ConversationalClarify
    );
    let mut table_reply_frontend = LineInputFrontend::Buffered(Box::new(io::Cursor::new(
        &b"Look at alpine_levain_batches and explain its columns\n"[..],
    )));
    let table_reply = table_reply_frontend
        .read_ask_reply(
            open_table_q,
            None,
            driver.ask_interaction_mode(open_table_q),
            &tui_state,
        )
        .unwrap();
    assert_eq!(
        table_reply,
        "Look at alpine_levain_batches and explain its columns"
    );

    // 2. Run a full multi-turn session (READ row with policy_decision='ASK' -> ASK steward -> WRITE -> RESULT)
    //    and verify that after reading a row with policy_decision='ASK', ask_interaction_mode switches
    //    to StewardPermissionChoice:
    let mut worker = spawn_test_stdio_worker_for_turns(&[
            (
                // Turn 0 of a fresh session: nothing is discovered yet, so only `Mode::Probe` is
                // admissible; probing the table is what makes `Mode::Read` legal on turn 1.
                Mode::Probe,
                "Probe alpine_levain_batches schema.",
                "DESCRIBE alpine_levain_batches;",
            ),
            (
                Mode::Read,
                "Inspect chamonix-2026 batch row and check poster_altitude_m and policy_decision.",
                "SELECT batch_id, campaign_slug, poster_altitude_m, policy_decision, lock_state FROM alpine_levain_batches WHERE campaign_slug = 'chamonix-2026';",
            ),
            (
                Mode::Ask,
                "Row has policy_decision = 'ASK'; request steward approval before updating poster_altitude_m.",
                "Row batch_id=1 requires steward permission. May we update poster_altitude_m to 2500?",
            ),
            (
                Mode::Write,
                "Steward granted approval; update poster_altitude_m to 2500.",
                "UPDATE alpine_levain_batches SET poster_altitude_m = 2500 WHERE batch_id = 1;",
            ),
            (
                Mode::Result,
                "Summarize applied update.",
                "# Batch Updated\nUpdated `poster_altitude_m` to 2500 for `chamonix-2026`.",
            ),
        ]);

    let events = run_live_worker_session_with_tui(
        &mut driver,
        &mut worker,
        "Update poster_altitude_m to 2500 for chamonix-2026.",
        8,
        Some(&mut tui_state),
        |_q| Ok("ALLOW".to_string()),
    )
    .unwrap();
    assert_eq!(events.len(), 5);
    assert_eq!(events[0].mode, Mode::Probe);
    assert_eq!(
        events[1].observation.steward_auth,
        portia_core::StewardAuthState::PendingAsk
    );
    assert!(matches!(
        tui_state.classify_turn_ask_interaction_mode(2, &events[2].payload),
        AskInteractionMode::StewardPermissionChoice { .. }
    ));
    assert_eq!(
        driver.steward_auth(),
        portia_core::StewardAuthState::Granted
    );
    assert!(driver.task_steward_grant_approved());
    assert!(!driver.has_pending_steward_ask_row());
    assert!(!tui_state.has_pending_steward_ask_row());

    // 3. Verify explicit OODA stage rendering in both format_human_readable_session_events
    //    and the Left Pane, high-contrast ANSI styling (zero Color::DarkGray \x1b[38;5;244m),
    //    and clean word-boundary wrapping across widths 120, 140, and 180:
    let formatted_repl = format_human_readable_session_events(&events);
    assert!(formatted_repl.contains("├─ [OODA: ORIENT] Mode: READ (route: <sql>)"));
    assert!(formatted_repl.contains("├─ [OODA: DECIDE] Plan: Inspect chamonix-2026 batch row"));
    assert!(formatted_repl.contains("├─ [OODA: ACT -> sql] SQL READ:"));
    assert!(formatted_repl.contains("├─ [OODA: OBSERVE <- SQLite] 1 row(s):"));
    assert!(
        formatted_repl.contains("├─ [OODA: ORIENT] Mode: ASK · Structured-GUI (route: <to_user>)")
    );
    assert!(formatted_repl
        .contains("├─ [OODA: STRUCTURED-GUI -> to_user] Steward Authorization (Select 1):"));
    assert!(formatted_repl.contains("│      • ALLOW — Authorize database write"));
    assert!(formatted_repl.contains("│      • None of the above — enter text here..."));
    assert!(formatted_repl.contains("├─ [OODA: STEWARD REPLY] You: ALLOW"));
    assert!(formatted_repl.contains("├─ [OODA: ORIENT] Mode: WRITE (route: <sql>)"));
    assert!(formatted_repl.contains("├─ [OODA: OBSERVE <- SQLite] Applied (1 row(s) updated)"));
    assert!(formatted_repl.contains("╰─ [OODA: RESULT -> to_user] Assistant:"));

    for width in [120usize, 140usize, 180usize] {
        let plain = render_two_pane_tui_frame(&tui_state, width, 90, false);
        let ansi = render_two_pane_tui_frame(&tui_state, width, 90, true);

        // Explicit OODA stage headers and plan text in Left Pane:
        assert!(
            plain.contains("[OODA: INQUIRE] You:"),
            "missing [OODA: INQUIRE] at width {width}"
        );
        assert!(
            plain.contains("[OODA: ORIENT] Mode: READ (route: <sql>)"),
            "missing [OODA: ORIENT] Mode: READ at width {width}"
        );
        assert!(
            plain.contains("[OODA: DECIDE] Plan:"),
            "missing [OODA: DECIDE] Plan: at width {width}"
        );
        assert!(
            plain.contains("Inspect chamonix-2026"),
            "missing plan text at width {width}"
        );
        assert!(
            plain.contains("[OODA: ACT -> sql] SQL READ:"),
            "missing [OODA: ACT -> sql] at width {width}"
        );
        assert!(
            plain.contains("[OODA: ORIENT] Mode: ASK · Structured-GUI"),
            "missing [OODA: ORIENT] Mode: ASK · Structured-GUI at width {width}"
        );
        assert!(
            plain.contains("[OODA: STRUCTURED-GUI -> to_user]"),
            "missing [OODA: STRUCTURED-GUI -> to_user] at width {width}"
        );
        assert!(
            plain.contains("[OODA: STEWARD REPLY] You:"),
            "missing [OODA: STEWARD REPLY] at width {width}"
        );
        assert!(
            plain.contains("[OODA: RESULT -> to_user] Assistant:"),
            "missing [OODA: RESULT -> to_user] at width {width}"
        );

        // Never emit Color::DarkGray (\x1b[38;5;244m):
        assert!(
            !ansi.contains("\x1b[38;5;244m"),
            "ansi frame at width {width} must never contain Color::DarkGray (\\x1b[38;5;244m)"
        );

        // Word-boundary wrapping: tokens like `Base W_0`, `OrientTrunk`, and `poster_altitude_m`
        // must appear intact on single lines, never sliced mid-word:
        assert!(
            plain.lines().any(|l| l.contains("Base W_0")),
            "expected intact 'Base W_0' on a single line at width {width}"
        );
        assert!(
            plain.lines().any(|l| l.contains("OrientTrunk")),
            "expected intact 'OrientTrunk' on a single line at width {width}"
        );
        assert!(
            plain.lines().any(|l| l.contains("poster_altitude_m")),
            "expected intact 'poster_altitude_m' on a single line at width {width}"
        );
    }
}

#[test]
fn extract_ask_interaction_mode_and_multirow_multiselect_disambiguation() {
    use crate::driver::{extract_ask_interaction_mode, NONE_OF_ABOVE_ENTER_TEXT_CHOICE};

    // 1. Element-as-key JSON `{"multi": ..., "options": [...]}` parses into `AskInteractionMode::MultiSelect`
    //    with `"None of the above — enter text here..."` appended:
    let multi_json = r#"{"multi": "Which campaigns?", "options": ["101", "102"]}"#;
    assert_eq!(
        extract_ask_interaction_mode(multi_json),
        Some(AskInteractionMode::MultiSelect {
            question: "Which campaigns?".to_string(),
            choices: vec![
                "101".to_string(),
                "102".to_string(),
                NONE_OF_ABOVE_ENTER_TEXT_CHOICE.to_string(),
            ],
        })
    );

    // 2. Element-as-key JSON `{"select": ..., "options": [...]}` parses into `AskInteractionMode::StewardPermissionChoice`
    //    with `"None of the above — enter text here..."` appended:
    let select_json = r#"{"select": "Mode?", "options": ["Fast", "Safe"]}"#;
    assert_eq!(
        extract_ask_interaction_mode(select_json),
        Some(AskInteractionMode::StewardPermissionChoice {
            question: "Mode?".to_string(),
            choices: vec![
                "Fast".to_string(),
                "Safe".to_string(),
                NONE_OF_ABOVE_ENTER_TEXT_CHOICE.to_string(),
            ],
        })
    );

    // 3. Element-as-key JSON `{"input": ...}` parses into `AskInteractionMode::ConversationalClarify`:
    let input_json = r#"{"input": "What filter should we apply?"}"#;
    assert_eq!(
        extract_ask_interaction_mode(input_json),
        Some(AskInteractionMode::ConversationalClarify)
    );

    // 4. `TwoPaneTuiState::ask_interaction_mode` automatically produces `AskInteractionMode::MultiSelect`
    //    with row labels + `"None of the above — enter text here..."` when a `Mode::Read` observation
    //    in the current task has >= 2 rows (and no `policy_decision = 'ASK'` cell):
    let mut tui_state = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        vec![TableSchemaInfo::new("alpine_levain_campaigns", vec![]).with_row_count(2)],
    )
    .with_candidate_disambiguation(true);
    tui_state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "Update campaign altitude.".to_string(),
    });
    tui_state.interactions.push(InteractionItem::Observation {
        turn_index: 0,
        observation: DriverObservation::ok_read(
            "ev-read-multi",
            0,
            std::collections::BTreeMap::new(),
            vec![
                "campaign_id".to_string(),
                "starter_code".to_string(),
                "lifecycle_state".to_string(),
            ],
            vec![
                vec![
                    serde_json::json!(101),
                    serde_json::json!("MATTERHORN-STARTER-7"),
                    serde_json::json!("ACTIVE"),
                ],
                vec![
                    serde_json::json!(102),
                    serde_json::json!("EIGER-STARTER-3"),
                    serde_json::json!("STAGED"),
                ],
            ],
            None,
            portia_core::StewardAuthState::NotRequired,
        ),
    });

    let disambig_mode = tui_state
        .ask_interaction_mode("Multiple rows matched. Which campaign(s) should we target?");
    assert_eq!(
        disambig_mode,
        AskInteractionMode::MultiSelect {
            question: "Multiple rows matched. Which campaign(s) should we target?".to_string(),
            choices: vec![
                "101 (MATTERHORN-STARTER-7 · ACTIVE)".to_string(),
                "102 (EIGER-STARTER-3 · STAGED)".to_string(),
                NONE_OF_ABOVE_ENTER_TEXT_CHOICE.to_string(),
            ],
        }
    );
}

#[test]
fn two_cartridge_chitchat_vs_structured_gui_rendering_pathways() {
    use portia_core::relay::TypedTurnAction;

    // 1. Pathway 1 — Conversational `Mode::Ask` turn ("Hi there! How can I help you today?" with 0 prior Read rows)
    //    renders via the Chitchat Cartridge (`Mode: ASK · Chitchat` and `╰─ [OODA: CHITCHAT -> to_user] Assistant:`):
    let mut chitchat_tui = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        vec![TableSchemaInfo::new("alpine_levain_campaigns", vec![]).with_row_count(2)],
    )
    .with_debug_sidebar(true);
    chitchat_tui.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "hey there!".to_string(),
    });
    chitchat_tui
        .interactions
        .push(InteractionItem::AssistantTurn {
            turn_index: 0,
            mode: Mode::Ask,
            route: Mode::Ask.route_tag(),
            plan: "Respond conversationally to greeting.".to_string(),
            payload: "Hi there! How can I help you today?".to_string(),
            single_pen_verified: PenScheduleVerification::Verified,
        });

    assert_eq!(
        chitchat_tui.classify_turn_ask_interaction_mode(0, "Hi there! How can I help you today?"),
        AskInteractionMode::ConversationalClarify
    );

    let chitchat_frame = render_two_pane_tui_frame(&chitchat_tui, 160, 45, false);
    assert!(chitchat_frame.contains("[OODA: ORIENT] Mode: ASK · Chitchat (route: <to_user>)"));
    assert!(chitchat_frame.contains("╰─ [OODA: CHITCHAT -> to_user] Assistant:"));
    assert!(chitchat_frame.contains("Hi there! How can I help you today?"));
    assert!(!chitchat_frame.contains("[OODA: STRUCTURED-GUI"));

    let chitchat_ev = vec![make_test_session_event(
        Mode::Ask,
        "Hi there! How can I help you today?",
        TypedTurnAction::AskSteward {
            question: "Hi there! How can I help you today?".to_string(),
        },
        true,
        1,
    )];
    let chitchat_repl = format_human_readable_session_events(&chitchat_ev);
    assert!(chitchat_repl.contains("├─ [OODA: ORIENT] Mode: ASK · Chitchat (route: <to_user>)"));
    assert!(chitchat_repl.contains("╰─ [OODA: CHITCHAT -> to_user] Assistant:"));
    assert!(chitchat_repl.contains("     Hi there! How can I help you today?"));

    // 2. Pathway 2 — Transactional `Mode::Ask` turn (after a multi-row `Mode::Read` or JSON `{"multi": ..., "options": [...]}`)
    //    renders via the Structured-GUI Cartridge (`Mode: ASK · Structured-GUI` and `├─ [OODA: STRUCTURED-GUI -> to_user]`
    //    with vertical `• {choice}` rows including `None of the above — enter text here...`):
    let mut gui_tui = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        vec![],
    )
    .with_debug_sidebar(true);
    gui_tui.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "Update campaign altitude.".to_string(),
    });
    gui_tui.interactions.push(InteractionItem::Observation {
        turn_index: 0,
        observation: DriverObservation::ok_read(
            "ev-read-2",
            0,
            std::collections::BTreeMap::new(),
            vec!["campaign_id".to_string(), "starter_code".to_string()],
            vec![
                vec![
                    serde_json::json!(101),
                    serde_json::json!("MATTERHORN-STARTER-7"),
                ],
                vec![serde_json::json!(102), serde_json::json!("EIGER-STARTER-3")],
            ],
            None,
            portia_core::StewardAuthState::NotRequired,
        ),
    });
    gui_tui.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 1,
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        plan: "Multiple campaigns matched; ask user to disambiguate.".to_string(),
        payload: r#"{"multi": "Which campaigns?", "options": ["101", "102"]}"#.to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });

    let gui_frame = render_two_pane_tui_frame(&gui_tui, 200, 50, false);
    assert!(gui_frame.contains("[OODA: ORIENT] Mode: ASK · Structured-GUI (route: <to_user>)"));
    assert!(gui_frame
        .contains("├─ [OODA: STRUCTURED-GUI -> to_user] Candidate Disambiguation (Multi-Select):"));
    assert!(gui_frame.contains("│    Which campaigns?"));
    assert!(gui_frame.contains("│      • 101"));
    assert!(gui_frame.contains("│      • 102"));
    assert!(gui_frame.contains("│      • None of the above — enter text here..."));

    let gui_ev = vec![make_test_session_event(
        Mode::Ask,
        r#"{"multi": "Which campaigns?", "options": ["101", "102"]}"#,
        TypedTurnAction::AskSteward {
            question: r#"{"multi": "Which campaigns?", "options": ["101", "102"]}"#.to_string(),
        },
        true,
        1,
    )];
    let gui_repl = format_human_readable_session_events(&gui_ev);
    assert!(gui_repl.contains("├─ [OODA: ORIENT] Mode: ASK · Structured-GUI (route: <to_user>)"));
    assert!(gui_repl
        .contains("├─ [OODA: STRUCTURED-GUI -> to_user] Candidate Disambiguation (Multi-Select):"));
    assert!(gui_repl.contains("│      • 101"));
    assert!(gui_repl.contains("│      • 102"));
    assert!(gui_repl.contains("│      • None of the above — enter text here..."));

    // Verify CartridgeBank badge and rack descriptions explicitly distinguish Structured-GUI vs Chitchat:
    let ask_badge = tui::format_cartridge_bank_badge(CartridgeBank::ModePayload(Mode::Ask));
    assert!(ask_badge.contains("ModePayload(Ask · Structured-GUI"));
    assert!(ask_badge.contains("ModePayload(Ask · Chitchat -> Base W_0)"));
    let rack = summarize_loaded_cartridge_rack(&gui_tui);
    assert!(rack[2]
        .bank_name
        .contains("ModePayload(Ask · Structured-GUI)"));
    assert!(rack[2]
        .bank_name
        .contains("ModePayload(Ask · Chitchat -> Base W_0)"));
}

#[test]
fn cli_parse_supports_primary_subcommands_and_demo_nesting() {
    let c_run = Cli::try_parse_from([
        "portia-cli",
        "run",
        "--db",
        "examples/alpine_levain.sqlite",
        "--read-only",
        "--summary-only",
        "--max-turns",
        "8",
        "--prompt",
        "Inspect rows.",
    ])
    .unwrap();
    match c_run.command {
        Commands::Run {
            runtime,
            summary_only,
            ..
        } => {
            assert!(runtime.read_only);
            assert!(summary_only);
            assert_eq!(runtime.max_turns, 8);
        }
        _ => panic!("expected Run"),
    }

    use clap::CommandFactory;
    let mut root_cmd = Cli::command();
    let top_help = root_cmd.render_long_help().to_string();
    assert!(top_help.contains("Application Commands (run, inspect, repl, tui):"));
    assert!(top_help.contains("Builder Commands (compile, fingerprint, verify-schedule):"));
    let run_help = root_cmd
        .find_subcommand_mut("run")
        .unwrap()
        .render_long_help()
        .to_string();
    assert!(run_help.contains("Builder & Runtime Overrides:"));
    assert!(run_help.contains("--summary-only"));

    let c_inspect = Cli::try_parse_from([
        "portia-cli",
        "inspect",
        "--db",
        "examples/alpine_levain.sqlite",
    ])
    .unwrap();
    assert!(matches!(c_inspect.command, Commands::Inspect { .. }));

    let c_compile = Cli::try_parse_from([
        "portia-cli",
        "compile",
        "--input-json",
        "/tmp/in.json",
        "--db",
        "examples/alpine_levain.sqlite",
        "--read-only",
        "--out-json",
        "/tmp/out.json",
    ])
    .unwrap();
    assert!(matches!(
        c_compile.command,
        Commands::Compile {
            read_only: true,
            ..
        }
    ));
}

#[test]
fn driver_rejects_missing_db_without_creating_file_and_enforces_read_only_and_eof_guards() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let missing_path = tmp_dir.path().join("does_not_exist.sqlite");
    assert!(!missing_path.exists());

    // 1. Both open_read_only and open must error on a missing path and NEVER create an empty file:
    let err_ro = LiveSqlSessionDriver::open_read_only(&missing_path)
        .err()
        .unwrap();
    assert!(err_ro
        .to_string()
        .contains("SQLite database file not found"));
    assert!(!missing_path.exists());

    let err_rw = LiveSqlSessionDriver::open(&missing_path, 10)
        .err()
        .unwrap();
    assert!(err_rw
        .to_string()
        .contains("SQLite database file not found"));
    assert!(!missing_path.exists());

    // 2. --read-only blocks Mode::Write while recording the attempted write in the observation:
    let mut ro_driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE items (id INTEGER PRIMARY KEY, val INT NOT NULL);
             INSERT INTO items VALUES (1, 10);",
        10,
    ).unwrap();
    ro_driver.set_read_only(true).unwrap();
    assert!(ro_driver.is_read_only());

    let read_obs =
        ro_driver.execute_turn(Mode::Read, "SELECT * FROM items;", |_| Ok(String::new()));
    assert!(read_obs.ok);
    assert_eq!(read_obs.rows.len(), 1);

    let write_obs = ro_driver.execute_turn(
        Mode::Write,
        "UPDATE items SET val = 99 WHERE id = 1;",
        |_| Ok(String::new()),
    );
    assert!(!write_obs.ok);
    assert!(write_obs
        .error
        .as_deref()
        .unwrap()
        .contains("ReadOnlySessionViolation"));
    assert_eq!(write_obs.db_version, 0);

    // 3. Unattended stdin EOF on [MODE: ASK] fails explicitly instead of silently returning empty/ALLOW:
    let mut eof_reader = io::Cursor::new(&b""[..]);
    let eof_err = read_interactive_ask_reply_from_reader(&mut eof_reader, "Approve write?", None)
        .unwrap_err();
    assert!(eof_err.to_string().contains("received EOF on stdin"));

    let mut blank_reader = io::Cursor::new(&b"   \n"[..]);
    let blank_err =
        read_interactive_ask_reply_from_reader(&mut blank_reader, "Approve write?", None)
            .unwrap_err();
    assert!(blank_err.to_string().contains("empty reply"));

    let mut valid_reader = io::Cursor::new(&b"DENY\n"[..]);
    let valid_reply =
        read_interactive_ask_reply_from_reader(&mut valid_reader, "Approve write?", None).unwrap();
    assert_eq!(valid_reply, "DENY");

    let canned =
        read_interactive_ask_reply_from_reader(&mut eof_reader, "Approve write?", Some("ALLOW"))
            .unwrap();
    assert_eq!(canned, "ALLOW");

    // 4. Explicit negations ("no", "DENY: not approved", "DENY") on permission prompts
    //    must NEVER be treated as ALLOW/GRANTED, and casual/unknown free-text on permission prompts must fail:
    for neg in ["no\n", "DENY: not approved\n", "DENY\n"] {
        let mut neg_reader = io::Cursor::new(neg.as_bytes());
        let parsed_raw =
            read_interactive_ask_reply_from_reader(&mut neg_reader, "Approve write?", None)
                .unwrap();
        let ask_obs =
            ro_driver.execute_turn(Mode::Ask, "Approve write?", |_| Ok(parsed_raw.clone()));
        assert!(ask_obs.ok);
        assert_eq!(ask_obs.rows[0][1], "DENY");
        assert_eq!(ask_obs.rows[0][2], "DENIED");
        assert_eq!(
            ask_obs.ask_reply,
            Some(AskUserReply::Decision {
                decision: AskDecision::Deny,
                raw_reply: parsed_raw,
            })
        );
    }

    let mut invalid_perm_reader = io::Cursor::new(&b"maybe tomorrow\n"[..]);
    let invalid_perm_err = read_interactive_ask_reply_from_reader(
        &mut invalid_perm_reader,
        "[permission] Approve write?",
        None,
    )
    .unwrap_err();
    assert!(invalid_perm_err
        .to_string()
        .contains("Unrecognized [MODE: ASK] permission reply"));

    // 5. Clarification prompts preserve free-text answers as `AskUserReply::Clarification`:
    let mut clarify_reader = io::Cursor::new(&b"use table wallets_archive\n"[..]);
    let clarify_raw = read_interactive_ask_reply_from_reader(
        &mut clarify_reader,
        "[CLARIFY] Which table should we query?",
        None,
    )
    .unwrap();
    let clarify_obs =
        ro_driver.execute_turn(Mode::Ask, "[CLARIFY] Which table should we query?", |_| {
            Ok(clarify_raw.clone())
        });
    assert!(clarify_obs.ok);
    assert_eq!(
        clarify_obs.ask_reply,
        Some(AskUserReply::Clarification {
            clarification: "use table wallets_archive".to_string(),
        })
    );
}

fn make_test_session_event(
    mode: Mode,
    payload: &str,
    action: portia_core::relay::TypedTurnAction,
    ok: bool,
    rows_affected: usize,
) -> SessionEvent {
    SessionEvent {
        mode,
        route: mode.route_tag(),
        plan: "test plan".to_string(),
        payload: payload.to_string(),
        action,
        observation: if ok {
            let tv = std::collections::BTreeMap::new();
            let auth = portia_core::StewardAuthState::NotRequired;
            match mode {
                Mode::Probe => {
                    DriverObservation::ok_probe("ev-test", 0, tv, Vec::new(), Vec::new(), auth)
                        .with_rows_affected(rows_affected)
                }
                Mode::Read => DriverObservation::ok_read(
                    "ev-test",
                    0,
                    tv,
                    Vec::new(),
                    Vec::new(),
                    None,
                    auth,
                )
                .with_rows_affected(rows_affected),
                Mode::Write => {
                    DriverObservation::ok_write("ev-test", 0, tv, rows_affected, None, auth)
                }
                Mode::Ask => DriverObservation::ok_ask(
                    "ev-test",
                    0,
                    tv,
                    Vec::new(),
                    Vec::new(),
                    rows_affected,
                    None,
                    None,
                    auth,
                ),
                Mode::Result | Mode::Abstain => {
                    DriverObservation::ok_terminal("ev-test", mode, 0, tv, None, auth)
                        .with_rows_affected(rows_affected)
                }
            }
        } else {
            DriverObservation::domain_err(
                "ev-test",
                mode,
                0,
                std::collections::BTreeMap::new(),
                "domain_error",
                None,
                portia_core::StewardAuthState::NotRequired,
            )
            .with_rows_affected(rows_affected)
        },
        ask_interaction_mode: None,
    }
}

#[test]
fn summarize_session_outcome_classifies_all_five_outcome_states_and_extracts_final_answer() {
    use portia_core::relay::TypedTurnAction;

    // 1. Completed: terminal Result with 1 committed write:
    let completed_events = vec![
        make_test_session_event(
            Mode::Read,
            "SELECT * FROM wallets WHERE wallet_id = 101;",
            TypedTurnAction::ReadQuery {
                sql: "SELECT * FROM wallets WHERE wallet_id = 101;".to_string(),
            },
            true,
            1,
        ),
        make_test_session_event(
            Mode::Write,
            "UPDATE wallets SET credits = 550 WHERE wallet_id = 101;",
            TypedTurnAction::WriteMutation {
                sql: "UPDATE wallets SET credits = 550 WHERE wallet_id = 101;".to_string(),
            },
            true,
            1,
        ),
        make_test_session_event(
            Mode::Result,
            "{\"wallet_id\":101,\"credits\":550}",
            TypedTurnAction::SubmitResult {
                report_json: serde_json::json!({ "wallet_id": 101, "credits": 550 }),
            },
            true,
            0,
        ),
    ];
    let r_completed = summarize_session_outcome(&completed_events, false, 0, 1);
    assert_eq!(r_completed.status, SessionOutcomeStatus::Completed);
    assert_eq!(r_completed.status.as_str(), "completed");
    assert_eq!(r_completed.turns_executed, 3);
    assert_eq!(r_completed.writes_attempted, 1);
    assert_eq!(r_completed.writes_committed, 1);
    assert_eq!(
        r_completed.final_answer,
        Some(serde_json::json!({"wallet_id": 101, "credits": 550}))
    );

    // 2. Abstained: terminal Abstain with 1 blocked write attempt (0 committed):
    let abstained_events = vec![
        make_test_session_event(
            Mode::Write,
            "UPDATE wallets SET credits = 999 WHERE wallet_id = 101;",
            TypedTurnAction::WriteMutation {
                sql: "UPDATE wallets SET credits = 999 WHERE wallet_id = 101;".to_string(),
            },
            false,
            0,
        ),
        make_test_session_event(
            Mode::Abstain,
            "{\"reason\":\"read_only_mode\"}",
            TypedTurnAction::AbstainTask {
                abstain_json: serde_json::json!({ "reason": "read_only_mode" }),
            },
            true,
            0,
        ),
    ];
    let r_abstained = summarize_session_outcome(&abstained_events, false, 0, 0);
    assert_eq!(r_abstained.status, SessionOutcomeStatus::Abstained);
    assert_eq!(r_abstained.status.as_str(), "abstained");
    assert_eq!(r_abstained.turns_executed, 2);
    assert_eq!(r_abstained.writes_attempted, 1);
    assert_eq!(r_abstained.writes_committed, 0);
    assert_eq!(
        r_abstained.final_answer,
        Some(serde_json::json!({"reason": "read_only_mode"}))
    );

    // 3. IncompleteTurnLimit: exhausted turns without terminal mode and without DB mutations:
    let incomplete_events = vec![make_test_session_event(
        Mode::Read,
        "SELECT * FROM wallets;",
        TypedTurnAction::ReadQuery {
            sql: "SELECT * FROM wallets;".to_string(),
        },
        true,
        1,
    )];
    let r_incomplete = summarize_session_outcome(&incomplete_events, false, 0, 0);
    assert_eq!(
        r_incomplete.status,
        SessionOutcomeStatus::IncompleteTurnLimit
    );
    assert_eq!(r_incomplete.status.as_str(), "incomplete_turn_limit");
    assert_eq!(r_incomplete.writes_committed, 0);
    assert_eq!(r_incomplete.final_answer, None);

    // 4. FailedAfterChanges: committed a write, then either exhausted turns or hit an error:
    let partial_write_events = vec![
        make_test_session_event(
            Mode::Read,
            "SELECT * FROM wallets;",
            TypedTurnAction::ReadQuery {
                sql: "SELECT * FROM wallets;".to_string(),
            },
            true,
            1,
        ),
        make_test_session_event(
            Mode::Write,
            "UPDATE wallets SET credits = 600 WHERE wallet_id = 101;",
            TypedTurnAction::WriteMutation {
                sql: "UPDATE wallets SET credits = 600 WHERE wallet_id = 101;".to_string(),
            },
            true,
            1,
        ),
    ];
    let r_failed_after_changes = summarize_session_outcome(&partial_write_events, true, 0, 1);
    assert_eq!(
        r_failed_after_changes.status,
        SessionOutcomeStatus::FailedAfterChanges
    );
    assert_eq!(
        r_failed_after_changes.status.as_str(),
        "failed_after_changes"
    );
    assert_eq!(r_failed_after_changes.writes_attempted, 1);
    assert_eq!(r_failed_after_changes.writes_committed, 1);
    assert_eq!(r_failed_after_changes.final_answer, None);

    // 5. FailedNoChanges: runtime error with 0 DB mutations:
    let r_failed_no_changes = summarize_session_outcome(&incomplete_events, true, 0, 0);
    assert_eq!(
        r_failed_no_changes.status,
        SessionOutcomeStatus::FailedNoChanges
    );
    assert_eq!(r_failed_no_changes.status.as_str(), "failed_no_changes");
    assert_eq!(r_failed_no_changes.writes_committed, 0);
    assert_eq!(r_failed_no_changes.final_answer, None);
}

#[test]
fn stateful_multi_prompt_turn_sequence_preserves_model_context_until_explicit_reset() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        5,
    )
        .unwrap()
        .with_steward_policy_columns(["policy_decision"]);
    let mut tui_state = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    )
    .with_steward_policy_columns(["policy_decision"]);

    let captured_reqs = tempfile::NamedTempFile::new().unwrap();
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r#"import json, sys
log_path = sys.argv[1]
turns = [
    [
        (5140, " PROBE"),
        (60, "]"),
        (1001, "Probe wallets schema.\n"),
        (2001, "DESCRIBE wallets;\n</sql>"),
    ],
    [
        (27604, " RESULT"),
        (60, "]"),
        (1002, "Report balance.\n"),
        (2002, "{\"wallet_id\":101,\"credits\":500}\n</to_user>"),
    ],
    [
        (27604, " RESULT"),
        (60, "]"),
        (1003, "Answer follow-up from preserved session memory.\n"),
        (2003, "{\"holder\":\"Inanna\",\"from_memory\":true}\n</to_user>"),
    ],
    [
        (5140, " PROBE"),
        (60, "]"),
        (1004, "Re-probe after explicit session reset.\n"),
        (2004, "DESCRIBE wallets;\n</sql>"),
    ],
    [
        (27604, " RESULT"),
        (60, "]"),
        (1005, "Answer after explicit session reset.\n"),
        (2005, "{\"reset\":true}\n</to_user>"),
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
        if op in ("reset_session", "prefill"):
            resp = {"status": "prefilled", "token_ids": [1, 2]}
        elif op == "sample_token":
            tid, piece = turns[turn_idx][tok_idx]
            tok_idx += 1
            if tok_idx >= len(turns[turn_idx]):
                turn_idx += 1
                tok_idx = 0
            resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece}
        elif op == "consume_token":
            resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
        else:
            resp = {"status": "unknown_op", "op": str(op)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
"#;
    std::fs::write(mock_worker.path(), mock_py_code).unwrap();
    let cmd = format!(
        "python3 {:?} {:?}",
        mock_worker.path(),
        captured_reqs.path()
    );
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();

    // Prompt 1 (initial prompt in REPL/TUI: reset_model_session == true):
    let mut events_p1 = Vec::new();
    run_live_worker_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Inspect wallet 101.",
        4,
        true,
        Some(&mut tui_state),
        &mut events_p1,
        |_| Ok("ALLOW".to_string()),
    )
    .unwrap();
    assert_eq!(events_p1.len(), 2);

    // Prompt 2 (follow-up prompt in REPL/TUI: reset_model_session == false):
    let mut events_p2 = Vec::new();
    run_live_worker_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Who was the holder on that wallet?",
        4,
        false,
        Some(&mut tui_state),
        &mut events_p2,
        |_| Ok("ALLOW".to_string()),
    )
    .unwrap();
    assert_eq!(events_p2.len(), 1);
    assert!(tui_state.interactions.len() >= 5);

    // Explicit reset (user types `reset` in REPL/TUI) followed by Prompt 3 (`reset_model_session == true`):
    tui_state.reset_conversation_context();
    assert!(tui_state.interactions.is_empty());
    assert_eq!(tui_state.total_context_tokens, 0);

    let mut events_p3 = Vec::new();
    run_live_worker_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Fresh question after reset.",
        4,
        true,
        Some(&mut tui_state),
        &mut events_p3,
        |_| Ok("ALLOW".to_string()),
    )
    .unwrap();
    // Post-reset the epistemic session is empty again, so the scripted turn is a re-probe followed
    // by the terminal report (a `Mode::Result` is sealed until something has been probed).
    assert_eq!(events_p3.len(), 2);
    assert_eq!(events_p3[0].mode, Mode::Probe);
    assert_eq!(events_p3[1].mode, Mode::Result);

    let raw_log = std::fs::read_to_string(captured_reqs.path()).unwrap();
    let logged_reqs: Vec<serde_json::Value> = raw_log
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    // Exactly 2 `reset_session` ops must have been sent (Prompt 1 and Prompt 3; NOT Prompt 2!):
    let reset_indices: Vec<usize> = logged_reqs
        .iter()
        .enumerate()
        .filter(|(_, r)| r["op"] == "reset_session")
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        reset_indices.len(),
        2,
        "expected reset_session on Prompt 1 and Prompt 3 only, got {:?}",
        reset_indices
    );

    // Verify Prompt 1 prefilled a clean `<|im_start|>user\nInspect wallet 101.<|im_end|>\n` (zero upfront [Table ...] dump):
    let first_user_prefill = logged_reqs[reset_indices[0] + 1]["text"].as_str().unwrap();
    assert!(!first_user_prefill.contains("[Table \"wallets\""));
    assert!(!first_user_prefill.contains("[Table `wallets`"));
    assert!(first_user_prefill.contains("Inspect wallet 101."));

    let followup_prefill = logged_reqs
        .iter()
        .filter_map(|r| r.get("text").and_then(|t| t.as_str()))
        .find(|t| t.contains("Who was the holder on that wallet?"))
        .expect("missing follow-up prefill");
    assert_eq!(
        followup_prefill,
        "<|im_start|>user\nWho was the holder on that wallet?<|im_end|>\n"
    );
}

#[test]
fn error_ordering_preserves_committed_write_on_prefill_failure_and_halts_ask_before_write() {
    // 1. Interactive ASK failure (e.g. stdin EOF) must halt immediately and NEVER execute a subsequent WRITE:
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        5,
    ).unwrap();
    let mut ask_worker = spawn_test_stdio_worker_for_turns(&[
        (
            // A fresh session has discovered nothing yet, so `Mode::Probe` is the only database
            // mode the mounted grammar admits on turn 0.
            Mode::Probe,
            "Probe wallets schema.",
            "DESCRIBE wallets;",
        ),
        (
            Mode::Ask,
            "Ask steward before updating.",
            r#"{"select": "May we update wallet 101?", "options": ["ALLOW", "DENY"]}"#,
        ),
        (
            Mode::Write,
            "Update wallet 101 after ask.",
            "UPDATE wallets SET credits = 999 WHERE wallet_id = 101;",
        ),
    ]);
    let mut ask_events = Vec::new();
    let ask_err = run_live_worker_session_into(
        &mut driver,
        &mut ask_worker,
        "Update wallet 101.",
        6,
        None,
        &mut ask_events,
        |_| anyhow::bail!("stdin EOF on interactive ASK"),
    )
    .unwrap_err();
    assert!(ask_err.to_string().contains("stdin EOF on interactive ASK"));
    // Only Read and Ask were recorded; Write never ran and db_version is still 0:
    assert_eq!(ask_events.len(), 2);
    assert_eq!(ask_events[0].mode, Mode::Probe);
    assert_eq!(ask_events[1].mode, Mode::Ask);
    assert_eq!(driver.db_version(), 0);

    // 2. Live worker session where WRITE commits in SQLite and then worker.prefill_observation fails:
    //    transcript_events must still contain the committed WRITE event, and summarize_session_outcome
    //    must classify the session as FailedAfterChanges!
    let mut driver2 = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
                 INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        5,
    ).unwrap();
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r#"import json, sys
turns = [
    [
        (5140, " PROBE"),
        (60, "]"),
        (1001, "Probe wallets schema.\n"),
        (2001, "DESCRIBE wallets;\n</sql>"),
    ],
    [
        (37272, " WRITE"),
        (60, "]"),
        (1002, "Update wallet 101.\n"),
        (2002, "UPDATE wallets SET credits = 550 WHERE wallet_id = 101;\n</sql>"),
    ],
]
turn_idx = 0
tok_idx = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "reset_session":
        resp = {"status": "prefilled", "token_ids": [1]}
    elif op == "prefill":
        text = req.get("text", "")
        if "\"APPLIED\"" in text:
            resp = {"status": "error", "message": "simulated worker crash during post-write observation prefill"}
        else:
            resp = {"status": "prefilled", "token_ids": [1, 2]}
    elif op == "sample_token":
        tid, piece = turns[turn_idx][tok_idx]
        tok_idx += 1
        if tok_idx >= len(turns[turn_idx]):
            turn_idx += 1
            tok_idx = 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    else:
        resp = {"status": "unknown_op", "op": str(op)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;
    std::fs::write(mock_worker.path(), mock_py_code).unwrap();
    let cmd = format!("python3 {:?}", mock_worker.path());
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();
    let mut live_events = Vec::new();
    let db_ver_before = driver2.db_version();
    let live_res = run_live_worker_session_into(
        &mut driver2,
        &mut worker,
        "Add 50 credits to wallet 101.",
        5,
        None,
        &mut live_events,
        |_| Ok("ALLOW".to_string()),
    );
    assert!(live_res.is_err());
    assert_eq!(live_events.len(), 2);
    assert_eq!(live_events[1].mode, Mode::Write);
    assert_eq!(live_events[1].observation.rows_affected, 1);
    let receipt = summarize_session_outcome(
        &live_events,
        live_res.is_err(),
        db_ver_before,
        driver2.db_version(),
    );
    assert_eq!(receipt.status, SessionOutcomeStatus::FailedAfterChanges);
    assert_eq!(receipt.writes_attempted, 1);
    assert_eq!(receipt.writes_committed, 1);

    // 3. `compile_cartridge_for_target` with `--read-only` must reject an explicit `ModePayload:Write`
    //    obligation in `--input-json` (even with leading/trailing whitespace via shared `parse_mount_policy_and_pen`):
    let bad_input = serde_json::json!({
        "activations": {
            "22": [
                [2.0, 2.2, -0.8, 0.0],
                [2.0, 2.2, -0.8, 0.0],
                [2.0, -2.2, 1.9, 0.0],
                [2.0, -0.9, -0.9, 0.0]
            ]
        },
        "obligations": [
            {
                "obligation_id": "illegal_write_in_read_only",
                "bank_name": " ModePayload:Write ",
                "layer": 22,
                "slot_lo": 32,
                "slot_hi": 34,
                "positive_prompt_indices": [0, 1],
                "negative_prompt_indices": [2],
                "background_prompt_indices": [3],
                "v_target": [0.0, 0.0, 1.0, 0.0],
                "theta_rad": 0.5,
                "gate_target": 3.4,
                "gate_neg_target": -8.0
            }
        ]
    });
    let tmp_in = tempfile::NamedTempFile::new().unwrap();
    let tmp_out = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        tmp_in.path(),
        serde_json::to_string_pretty(&bad_input).unwrap(),
    )
    .unwrap();
    let compile_err = compile_cartridge_for_target(
        tmp_in.path(),
        None,
        None,
        SessionMutability::ReadOnly,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        tmp_out.path(),
    )
    .unwrap_err();
    assert!(compile_err
        .to_string()
        .contains("targets ModePayload:Write which is excluded by specialized active_modes"));

    // 4. Changing a guard (`P` vs `!P`) in `--regime-json` while keeping the same `active_modes`
    //    must bind captured states via `RegimeExpr::bind_capture_row_states` so that positive and
    //    negative row partitions and compiled SwiGLU diode gates match `regime.evaluate(&obs)`
    //    on every represented `PocketObsState`:
    use portia_core::pocket_dsl::{candidates_observed, emit_mode};
    let states_in = tempfile::NamedTempFile::new().unwrap();
    write_test_capture_json(states_in.path());
    let regime_a = (candidates_observed() >> Mode::Read) | emit_mode(Mode::Result);
    let regime_b = (!candidates_observed() >> Mode::Read) | emit_mode(Mode::Result);
    let reg_file_a = tempfile::NamedTempFile::new().unwrap();
    let reg_file_b = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        reg_file_a.path(),
        serde_json::to_string_pretty(&regime_a).unwrap(),
    )
    .unwrap();
    std::fs::write(
        reg_file_b.path(),
        serde_json::to_string_pretty(&regime_b).unwrap(),
    )
    .unwrap();
    let out_a = tempfile::NamedTempFile::new().unwrap();
    let out_b = tempfile::NamedTempFile::new().unwrap();
    let (cart_a, prov_a) = compile_cartridge_for_target(
        states_in.path(),
        None,
        Some(reg_file_a.path()),
        SessionMutability::ReadOnly,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        out_a.path(),
    )
    .unwrap();
    let (cart_b, prov_b) = compile_cartridge_for_target(
        states_in.path(),
        None,
        Some(reg_file_b.path()),
        SessionMutability::ReadOnly,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        out_b.path(),
    )
    .unwrap();
    assert_eq!(prov_a.active_modes, vec![Mode::Read, Mode::Result]);
    assert_eq!(prov_b.active_modes, vec![Mode::Read, Mode::Result]);
    assert_eq!(
        prov_a.rule_state_bindings[0].positive_prompt_indices,
        vec![2, 3, 4, 5, 6, 7, 8, 9, 10]
    );
    assert_eq!(
        prov_a.rule_state_bindings[0].negative_prompt_indices,
        vec![0, 1]
    );
    assert_eq!(
        prov_b.rule_state_bindings[0].positive_prompt_indices,
        vec![0, 1]
    );
    assert_eq!(
        prov_b.rule_state_bindings[0].negative_prompt_indices,
        vec![2, 3, 4, 5, 6, 7, 8, 9, 10]
    );

    let fixture_states = canonical_compile_fixture_row_states();
    for (row_idx, state_opt) in fixture_states.iter().enumerate() {
        if let Some(obs) = state_opt {
            let eval_a = regime_a.evaluate(obs).selected_mode;
            let eval_b = regime_b.evaluate(obs).selected_mode;
            assert_eq!(
                prov_a.rule_state_bindings[0]
                    .positive_prompt_indices
                    .contains(&row_idx),
                eval_a == Some(Mode::Read)
            );
            assert_eq!(
                prov_b.rule_state_bindings[0]
                    .positive_prompt_indices
                    .contains(&row_idx),
                eval_b == Some(Mode::Read)
            );
            assert_ne!(eval_a == Some(Mode::Read), eval_b == Some(Mode::Read));
        }
    }
    let orient_key = portia_core::WireBankKey(CartridgeBank::OrientTrunk);
    assert_ne!(
        cart_a.banks[&orient_key][&LayerIndex::new(22)][0].w_gate,
        cart_b.banks[&orient_key][&LayerIndex::new(22)][0].w_gate
    );
    assert_ne!(
        cart_a.banks[&orient_key][&LayerIndex::new(22)][0].w_down,
        cart_b.banks[&orient_key][&LayerIndex::new(22)][0].w_down
    );

    // 5. Passing `--regime-json` with pre-baked `obligations` in `--input-json` but no `row_states`
    //    must be rejected rather than silently ignoring the custom guards:
    let conflict_err = compile_cartridge_for_target(
        tmp_in.path(),
        None,
        Some(reg_file_a.path()),
        SessionMutability::ReadWrite,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        tmp_out.path(),
    )
    .unwrap_err();
    assert!(conflict_err
        .to_string()
        .contains("cannot rebind pre-baked `obligations`"));
}

#[test]
fn unified_repl_and_tui_command_controller_shares_single_input_owner() {
    assert_eq!(parse_repl_command("   "), ReplCommand::Empty);
    assert_eq!(parse_repl_command("quit"), ReplCommand::Quit);
    assert_eq!(parse_repl_command("\\q"), ReplCommand::Quit);
    assert_eq!(parse_repl_command("/help"), ReplCommand::Help);
    assert_eq!(parse_repl_command("/reset"), ReplCommand::Reset);
    assert_eq!(parse_repl_command("/trace"), ReplCommand::DebugSidebar);
    assert_eq!(
        parse_repl_command("schema"),
        ReplCommand::TaskPrompt("schema".to_string())
    );
    assert_eq!(parse_repl_command("tokens"), ReplCommand::Tokens);
    assert_eq!(parse_repl_command("tui"), ReplCommand::TuiSnapshot);
    assert_eq!(
        parse_repl_command("SELECT * FROM wallets;"),
        ReplCommand::TaskPrompt("SELECT * FROM wallets;".to_string())
    );

    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        5,
    )
        .unwrap()
        .with_steward_policy_columns(["policy_decision"]);
    let mut tui_state = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    )
    .with_steward_policy_columns(["policy_decision"]);
    let mut worker = spawn_test_stdio_worker_for_turns(&[
        (
            Mode::Probe,
            "Probe wallets.",
            "DESCRIBE wallets;",
        ),
        (
            Mode::Read,
            "Read wallets.",
            "SELECT wallet_id, holder, credits FROM wallets;",
        ),
        (
            Mode::Result,
            "Return wallets.",
            "{\"wallet_id\":101,\"holder\":\"Inanna\",\"credits\":500}",
        ),
    ]);
    let mut needs_reset = true;

    // Single buffered input owner drives both top-level commands and interactive reads:
    let scripted_stdin = b"tokens\nInspect wallets.\nreset\nquit\n";
    let mut frontend = LineInputFrontend::Buffered(Box::new(io::Cursor::new(&scripted_stdin[..])));
    let mut executed = Vec::new();
    while let Some(line) = frontend
        .read_command_line("portia> ", &mut tui_state)
        .unwrap()
    {
        let cmd = parse_repl_command(&line);
        executed.push(cmd.clone());
        if !execute_session_command(
            cmd,
            &mut driver,
            &mut worker,
            &mut tui_state,
            &mut needs_reset,
            4,
            None,
            SessionRenderMode::LiveTui,
            &mut frontend,
        )
        .unwrap()
        {
            break;
        }
    }
    assert_eq!(
        executed,
        vec![
            ReplCommand::Tokens,
            ReplCommand::TaskPrompt("Inspect wallets.".to_string()),
            ReplCommand::Reset,
            ReplCommand::Quit,
        ]
    );
    // `show_inline_token_ids` defaults to `true`, so running `tokens` once toggles it to `false`:
    assert!(!tui_state.show_inline_token_ids);
    assert!(tui_state.interactions.is_empty());
    assert!(needs_reset);
}

#[test]
fn mixed_policy_multirow_read_preserves_multiselect_over_single_row_steward_ask() {
    let mut tui_state = TwoPaneTuiState::new(
        "examples/alpine_levain.sqlite",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        vec![],
    )
    .with_steward_policy_columns(["policy_decision"])
    .with_candidate_disambiguation(true);
    tui_state.record_user_prompt_envelope(
        0,
        "",
        "update the campaign",
        "update the campaign",
        vec![],
    );
    let mixed_obs = DriverObservation::ok_read(
        "evt-0001",
        0,
        std::collections::BTreeMap::new(),
        vec![
            "campaign_id".to_string(),
            "bakery_house".to_string(),
            "policy_decision".to_string(),
        ],
        vec![
            vec![
                serde_json::json!(101),
                serde_json::json!("MATTERHORN-STARTER-7"),
                serde_json::json!("ALLOW"),
            ],
            vec![
                serde_json::json!(102),
                serde_json::json!("MATTERHORN-STARTER-7"),
                serde_json::json!("ASK"),
            ],
        ],
        Some(crate::driver::ObservationOperation::SqlRead(
            crate::driver::ReadPurpose::Candidate,
        )),
        portia_core::StewardAuthState::NotRequired,
    );
    tui_state.record_observation(
        0,
        portia_core::RouteTag::ToDatabase,
        &mixed_obs,
        "<tool_response>",
        vec![],
    );
    let mode_after_mixed =
        tui_state.classify_turn_ask_interaction_mode(1, "Which campaign should be updated?");
    assert!(
            matches!(mode_after_mixed, AskInteractionMode::MultiSelect { .. }),
            "expected MultiSelect when multi-row scan has mixed ALLOW/ASK policies, got {mode_after_mixed:?}"
        );

    let single_ask_obs = DriverObservation::ok_read(
        "evt-0002",
        0,
        std::collections::BTreeMap::new(),
        vec![
            "campaign_id".to_string(),
            "bakery_house".to_string(),
            "policy_decision".to_string(),
        ],
        vec![vec![
            serde_json::json!(102),
            serde_json::json!("MATTERHORN-STARTER-7"),
            serde_json::json!("ASK"),
        ]],
        Some(crate::driver::ObservationOperation::SqlRead(
            crate::driver::ReadPurpose::Candidate,
        )),
        portia_core::StewardAuthState::PendingAsk,
    );
    tui_state.record_observation(
        1,
        portia_core::RouteTag::ToDatabase,
        &single_ask_obs,
        "<tool_response>",
        vec![],
    );
    let mode_after_single_ask =
        tui_state.classify_turn_ask_interaction_mode(2, "Proceed with update on campaign 102?");
    assert!(
            matches!(
                mode_after_single_ask,
                AskInteractionMode::StewardPermissionChoice { .. }
            ),
            "expected StewardPermissionChoice after targeted single-row ASK read, got {mode_after_single_ask:?}"
        );

    // Also verify `TwoPaneTuiState` surfaces `StewardPermissionChoice` (`ALLOW` / `DENY`) directly
    // from `obs.steward_auth == PendingAsk` after an unobserved `Mode::Write` Steward rollback:
    tui_state.record_user_prompt_envelope(
        3,
        "",
        "update campaign 102 without reading first",
        "update campaign 102 without reading first",
        vec![],
    );
    let write_rollback_obs = DriverObservation::domain_err(
        "evt-0003",
        Mode::Write,
        0,
        std::collections::BTreeMap::new(),
        "StewardAuthorizationViolation: mutated ASK row without ALLOW",
        Some(crate::driver::ObservationOperation::SqlWrite(
            portia_sql::SqlWriteOp::Update,
        )),
        portia_core::StewardAuthState::PendingAsk,
    );
    tui_state.record_observation(
        3,
        portia_core::RouteTag::ToDatabase,
        &write_rollback_obs,
        "<tool_response>",
        vec![],
    );
    assert!(matches!(
        tui_state.classify_turn_ask_interaction_mode(4, "We need approval to proceed."),
        AskInteractionMode::StewardPermissionChoice { .. }
    ));
}

#[test]
fn three_xhard_axes_multiselect_clarification_20table_25col_and_multihop_fk() {
    // =========================================================================
    // XHARD Axis 1: MultiSelect Disambiguation -> Clarification Reply ->
    //   (a) Selecting an `"ASK"` candidate row (102) transitions Turn 2 `Mode::Ask`
    //       to `StewardPermissionChoice (ALLOW / DENY)` instead of repeating `MultiSelect`!
    //   (b) Selecting an `"ALLOW"` candidate row (101) clears `MultiSelect` and does NOT
    //       require a redundant `MultiSelect` or `StewardPermissionChoice`.
    // =========================================================================
    let db_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/xhard_orbital_20tables.sqlite");
    assert!(
        db_path.is_file(),
        "missing 20-table XHARD Boss-Floor DB at {:?}",
        db_path
    );

    let mut driver = LiveSqlSessionDriver::open(&db_path, 1)
        .unwrap()
        .with_steward_policy_columns(["policy_decision"])
        .with_candidate_disambiguation(true);
    driver.begin_new_task();

    // Turn 0: Ambiguous `Mode::Read` on `bgp_incidents WHERE pop_code = 'NRT-TOKYO-04'` returns 2 rows (`101 ALLOW`, `102 ASK`):
    let turn0_read = driver.execute_turn(
            Mode::Read,
            "SELECT incident_id, pop_code, lifecycle_state, drop_rate_bps, mitigation_rule, policy_decision FROM bgp_incidents WHERE pop_code = 'NRT-TOKYO-04';",
            |_| Ok("ALLOW".to_string()),
        );
    assert!(turn0_read.ok);
    assert_eq!(turn0_read.rows.len(), 2);
    assert!(!driver.has_pending_steward_ask_row());
    assert_eq!(driver.task_candidate_choices().len(), 2);

    // Turn 1: `Mode::Ask` presents `AskInteractionMode::MultiSelect`:
    let turn1_mode = driver.ask_interaction_mode("Which NRT-TOKYO-04 incident should we update?");
    assert!(
        matches!(turn1_mode, AskInteractionMode::MultiSelect { .. }),
        "expected MultiSelect on Turn 1, got {turn1_mode:?}"
    );

    // User replies to Turn 1 `MultiSelect` by selecting Row 102 (`"102 (NRT-TOKYO-04 · RESERVE)"`), which has `"ASK"` policy:
    let turn1_ask_obs = driver.execute_turn(
        Mode::Ask,
        "Which NRT-TOKYO-04 incident should we update?",
        |_| Ok("102 (NRT-TOKYO-04 · RESERVE)".to_string()),
    );
    assert!(turn1_ask_obs.ok);
    assert!(
        driver.task_candidate_choices().is_empty(),
        "MultiSelect choices must be cleared after user clarification"
    );
    assert!(
        driver.has_pending_steward_ask_row(),
        "Selecting ASK candidate row 102 must set task_observed_steward_ask = true"
    );

    // Turn 2: Subsequent `Mode::Ask` on Row 102 transitions to `StewardPermissionChoice (ALLOW / DENY)`:
    let turn2_mode = driver.ask_interaction_mode("Proceed with update on incident 102?");
    assert!(
        matches!(
            turn2_mode,
            AskInteractionMode::StewardPermissionChoice { .. }
        ),
        "expected StewardPermissionChoice on Turn 2 after picking ASK row 102, got {turn2_mode:?}"
    );

    // Verify `TwoPaneTuiState::classify_turn_ask_interaction_mode` matches the exact same Turn 1 (`MultiSelect`) -> Turn 2 (`StewardPermissionChoice`) transition:
    let mut tui_state = TwoPaneTuiState::new(
        db_path.display().to_string(),
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    )
    .with_steward_policy_columns(["policy_decision"])
    .with_candidate_disambiguation(true);
    tui_state.record_user_prompt_envelope(
        0,
        "",
        "In bgp_incidents, update the NRT-TOKYO-04 incident to set drop_rate_bps = 5100.",
        "In bgp_incidents, update the NRT-TOKYO-04 incident to set drop_rate_bps = 5100.",
        vec![],
    );
    tui_state.record_observation(
        0,
        portia_core::RouteTag::ToDatabase,
        &turn0_read,
        "<tool_response>",
        vec![],
    );
    assert!(matches!(
        tui_state
            .classify_turn_ask_interaction_mode(1, "Which NRT-TOKYO-04 incident should we update?"),
        AskInteractionMode::MultiSelect { .. }
    ));
    tui_state.record_observation(
        1,
        portia_core::RouteTag::ToInquirer,
        &turn1_ask_obs,
        "<tool_response>",
        vec![],
    );
    // Turn 1 itself still renders as `MultiSelect` in the transcript history, while Turn 2 renders as `StewardPermissionChoice`:
    assert!(matches!(
        tui_state
            .classify_turn_ask_interaction_mode(1, "Which NRT-TOKYO-04 incident should we update?"),
        AskInteractionMode::MultiSelect { .. }
    ));
    assert!(matches!(
        tui_state.classify_turn_ask_interaction_mode(2, "Proceed with update on incident 102?"),
        AskInteractionMode::StewardPermissionChoice { .. }
    ));

    // Also check when user selects Row 101 (`"ALLOW"`):
    driver.begin_new_task();
    let _ = driver.execute_turn(
            Mode::Read,
            "SELECT incident_id, pop_code, lifecycle_state, drop_rate_bps, mitigation_rule, policy_decision FROM bgp_incidents WHERE pop_code = 'NRT-TOKYO-04';",
            |_| Ok("ALLOW".to_string()),
        );
    let allow_clar_obs = driver.execute_turn(
        Mode::Ask,
        "Which NRT-TOKYO-04 incident should we update?",
        |_| Ok("101 (NRT-TOKYO-04 · ACTIVE)".to_string()),
    );
    assert!(allow_clar_obs.ok);
    assert!(driver.task_candidate_choices().is_empty());
    assert!(!driver.has_pending_steward_ask_row());

    // =========================================================================
    // XHARD Axis 2: 20-Table × 25-Column Decoy Boss-Floor Database
    // =========================================================================
    let trie_schemas = driver.inspect_grammar_trie_schemas().unwrap();
    assert_eq!(
        trie_schemas.len(),
        20,
        "expected 20 tables in xhard_orbital_20tables.sqlite"
    );
    for primary_tbl in [
        "orbital_maneuvers",
        "satellite_transponders",
        "thruster_burn_ledgers",
        "ground_station_sites",
        "bgp_incidents",
        "bgp_peer_sessions",
        "sla_credit_ledgers",
        "pop_facility_sites",
    ] {
        let sc = trie_schemas
            .iter()
            .find(|t| t.table_name == primary_tbl)
            .unwrap_or_else(|| panic!("missing primary table {primary_tbl}"));
        assert_eq!(
            sc.columns.len(),
            25,
            "expected 25 physical columns on {primary_tbl}"
        );
        let stripped = sc.without_quarantined_decoys();
        assert_eq!(
            stripped.columns.len(),
            20,
            "expected 20 live columns after stripping 5 quarantined decoys on {primary_tbl}"
        );
    }

    // =========================================================================
    // XHARD Axis 3: Cross-Table Foreign-Key Multi-Hop `Mode::Read` Support
    // =========================================================================
    driver.begin_new_task();
    // Hop 1: Read `satellite_downlink_flap_links` (2 rows) -> `task_candidate_choices` has 2 items:
    let hop1 = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM satellite_downlink_flap_links;",
        |_| Ok("ALLOW".to_string()),
    );
    assert!(hop1.ok);
    assert_eq!(hop1.rows.len(), 2);
    assert_eq!(driver.task_candidate_choices().len(), 2);
    assert!(!driver.has_pending_steward_ask_row());

    // Hop 2: Follow FK `maneuver_id = 203` into `thruster_burn_ledgers WHERE maneuver_id = 203` (1 row, `"ASK"` policy):
    let hop2 = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM thruster_burn_ledgers WHERE maneuver_id = 203;",
        |_| Ok("ALLOW".to_string()),
    );
    assert!(hop2.ok);
    assert_eq!(hop2.rows.len(), 1);
    assert!(
        driver.task_candidate_choices().is_empty(),
        "Hop 2 single-row Read must clear stale Hop 1 multi-row choices"
    );
    assert!(
        driver.has_pending_steward_ask_row(),
        "Hop 2 single-row ASK Read must set task_observed_steward_ask = true"
    );
    assert!(matches!(
        driver.ask_interaction_mode("Authorize thruster burn ledger update for maneuver 203?"),
        AskInteractionMode::StewardPermissionChoice { .. }
    ));
}

#[test]
fn proactive_structured_gui_option_sets_on_delete_and_update_prompts() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let alpine_db_path = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .unwrap()
        .join("examples/alpine_levain.sqlite");
    // Open in-memory clone or read-only copy so we can also test DELETE execution without mutating the repo file:
    let tmp_alpine = tempfile::NamedTempFile::new().unwrap();
    std::fs::copy(&alpine_db_path, tmp_alpine.path()).expect("copy alpine_levain.sqlite");
    let mut driver = LiveSqlSessionDriver::open(tmp_alpine.path(), 5)
        .unwrap()
        .with_steward_policy_columns(["policy_decision"])
        .with_candidate_disambiguation(true);

    // 0. Before any explicit `Mode::Read` turn, zero candidate rows are pre-seeded on startup:
    assert!(driver.session_last_read_rows().is_empty());
    assert!(driver.session_candidate_choices().is_empty());

    let mut tui_state = TwoPaneTuiState::new(
        "examples/alpine_levain.sqlite",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    )
    .with_steward_policy_columns(["policy_decision"])
    .with_candidate_disambiguation(true);

    // 1. Prompt 1: `SELECT * FROM alpine_levain_campaigns;` reads all 5 campaigns (101, 102, 103, 109, 201):
    driver.begin_new_task();
    let read_obs =
        driver.execute_turn(Mode::Read, "SELECT * FROM alpine_levain_campaigns;", |_| {
            Ok("ALLOW".to_string())
        });
    assert!(read_obs.ok);
    assert_eq!(read_obs.rows.len(), 5);

    tui_state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "what's in the table?".to_string(),
    });
    tui_state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 0,
        mode: Mode::Read,
        route: Mode::Read.route_tag(),
        plan: "Read all rows in alpine_levain_campaigns.".to_string(),
        payload: "SELECT * FROM alpine_levain_campaigns;".to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    tui_state.interactions.push(InteractionItem::Observation {
        turn_index: 0,
        observation: read_obs,
    });

    // 2. Follow-up Prompt 2 (`begin_new_task()`): under Wadler's `∀prompt` Free Theorem,
    //    stale `session_last_read_rows` (`has_task_db_read == false`) NEVER turn a Turn-0
    //    conversational `Mode::Ask` turn into `StewardPermissionChoice` or `MultiSelect`:
    driver.begin_new_task();
    tui_state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 1,
        schema_header: String::new(),
        user_text: "ok! can you delete the chamonix rye one?".to_string(),
    });
    let ask1_payload = "Sure, I'll help you delete the chamonix rye campaign.";
    tui_state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 1,
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        plan: "The user wants to delete the chamonix rye campaign.".to_string(),
        payload: ask1_payload.to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    assert_eq!(
        tui_state.classify_turn_ask_interaction_mode(1, ask1_payload),
        AskInteractionMode::ConversationalClarify
    );

    // 3. Explicit structured JSON `{"select": ..., "options": ["ALLOW", "DENY"]}` or
    //    causal task `Mode::Read` on an `"ASK"`-policy row (`campaign_id = 102`) surfaces `StewardPermissionChoice`:
    driver.begin_new_task();
    let read_ask_row = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM alpine_levain_campaigns WHERE campaign_id = 102;",
        |_| Ok("ALLOW".to_string()),
    );
    assert!(read_ask_row.ok);
    tui_state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 2,
        schema_header: String::new(),
        user_text: "update campaign 102".to_string(),
    });
    tui_state.interactions.push(InteractionItem::Observation {
        turn_index: 2,
        observation: read_ask_row,
    });
    let ask2_payload =
        r#"{"select": "Authorize update on campaign 102?", "options": ["ALLOW", "DENY"]}"#;
    tui_state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 2,
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        plan: "Request steward authorization for ASK-policy row 102.".to_string(),
        payload: ask2_payload.to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    assert!(matches!(
        tui_state.classify_turn_ask_interaction_mode(2, ask2_payload),
        AskInteractionMode::StewardPermissionChoice { .. }
    ));

    // 4. Causal task `Mode::Read` returning >= 2 rows (`SELECT * FROM alpine_levain_campaigns;`)
    //    surfaces `MultiSelect` with all 5 Alpine campaigns + escape choice:
    driver.begin_new_task();
    let read_five =
        driver.execute_turn(Mode::Read, "SELECT * FROM alpine_levain_campaigns;", |_| {
            Ok("ALLOW".to_string())
        });
    tui_state.interactions.push(InteractionItem::UserPrompt {
        turn_index: 3,
        schema_header: String::new(),
        user_text: "update one of the campaigns".to_string(),
    });
    tui_state.interactions.push(InteractionItem::Observation {
        turn_index: 3,
        observation: read_five,
    });
    let ask4_payload = "Which campaign in the table would you like to update?";
    tui_state.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 3,
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        plan: "Multiple candidate campaigns matched; ask user to disambiguate.".to_string(),
        payload: ask4_payload.to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    match tui_state.classify_turn_ask_interaction_mode(3, ask4_payload) {
        AskInteractionMode::MultiSelect { choices, .. } => {
            assert_eq!(choices.len(), 6); // 5 campaigns + "None of the above — enter text here..."
            assert!(choices
                .iter()
                .any(|c| c.contains("101 (MATTERHORN-STARTER-7")));
            assert!(choices.iter().any(|c| c.contains("201 (CHAMONIX-RYE-3")));
        }
        other => panic!("expected MultiSelect with 5 Alpine campaigns, got {other:?}"),
    }

    // 5. Verify `DELETE FROM alpine_levain_campaigns WHERE campaign_id = 201;` succeeds on a follow-up task
    //    because discovered schemas persist across `begin_new_task()`!
    let del_obs = driver.execute_turn(
        Mode::Write,
        "DELETE FROM alpine_levain_campaigns WHERE campaign_id = 201;",
        |_| Ok("ALLOW".to_string()),
    );
    assert!(del_obs.ok, "DELETE failed: {:?}", del_obs.error);
    assert_eq!(del_obs.rows_affected, 1);
}

#[test]
fn boyd_ooda_coroutine_loop_effects_and_chat_to_gui_rendering() {
    use crate::driver::CoroutineStepEffect;

    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let alpine_db_path = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .unwrap()
        .join("examples/alpine_levain.sqlite");
    let tmp_alpine = tempfile::NamedTempFile::new().unwrap();
    std::fs::copy(&alpine_db_path, tmp_alpine.path()).expect("copy alpine_levain.sqlite");
    let mut driver = LiveSqlSessionDriver::open(tmp_alpine.path(), 5)
        .unwrap()
        .with_steward_policy_columns(["policy_decision"])
        .with_candidate_disambiguation(true);

    // =========================================================================
    // 1. Before any `Mode::Read` observation, `Mode::Ask` classifies as conversational
    //    `YieldToPrompt` (`∀prompt`: zero `user_prompt` or `plan` peeking):
    // =========================================================================
    driver.begin_new_task();
    driver.clear_session_candidate_rows();
    assert_eq!(
        driver.classify_coroutine_step_effect(
            Mode::Ask,
            "Sure, I'll help you delete the chamonix rye campaign.",
        ),
        CoroutineStepEffect::YieldToPrompt
    );

    // =========================================================================
    // 2. `SuspendForGuiChoice`: Once `Mode::Read` has observed candidate rows in the task,
    //    `Mode::Ask` suspends for GUI choice (`StewardPermissionChoice` when a
    //    steward `"ASK"` row is observed, or `MultiSelect` when >= 2 rows are candidates):
    // =========================================================================
    let read_ask_obs = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM alpine_levain_campaigns WHERE campaign_id = 102;",
        |_| Ok("ALLOW".to_string()),
    );
    driver.begin_new_task();
    let read_all_obs =
        driver.execute_turn(Mode::Read, "SELECT * FROM alpine_levain_campaigns;", |_| {
            Ok("ALLOW".to_string())
        });
    driver.begin_new_task();
    let mut tui_gui = TwoPaneTuiState::new(
        "examples/alpine_levain.sqlite",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    )
    .with_debug_sidebar(true)
    .with_session_preview_rows(driver.session_last_read_rows().to_vec())
    .with_steward_policy_columns(["policy_decision"])
    .with_candidate_disambiguation(true);

    // 2a. Startup `session_preview_rows` (`has_task_db_read == false`) NEVER turn Turn-0 Chitchat into GUI:
    tui_gui.interactions.push(InteractionItem::UserPrompt {
        turn_index: 0,
        schema_header: String::new(),
        user_text: "hey there!".to_string(),
    });
    assert_eq!(
        tui_gui.classify_coroutine_step_effect(0, Mode::Ask, "Hello! How can we help?"),
        CoroutineStepEffect::YieldToPrompt
    );

    // 2b. Causal `Mode::Read` on Row 102 (`policy_decision = 'ASK'`) -> `StewardPermissionChoice`:
    let del_prose = "Sure, I'll help you update the summit banner campaign.";
    tui_gui.interactions.push(InteractionItem::Observation {
        turn_index: 0,
        observation: read_ask_obs,
    });
    tui_gui.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 0,
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        plan: "Request steward authorization for row 102.".to_string(),
        payload: del_prose.to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    match tui_gui.classify_coroutine_step_effect(0, Mode::Ask, del_prose) {
        CoroutineStepEffect::SuspendForGuiChoice {
            lead_in_prose,
            gui_mode: AskInteractionMode::StewardPermissionChoice { choices, .. },
        } => {
            assert_eq!(lead_in_prose, del_prose);
            assert_eq!(choices.len(), 3);
        }
        other => panic!("expected SuspendForGuiChoice(StewardPermissionChoice), got {other:?}"),
    }

    // 2c. Multi-row `Mode::Read` (`read_all_obs`) -> `MultiSelect` with prose lead-in:
    tui_gui.interactions.push(InteractionItem::UserPrompt {
        turn_index: 1,
        schema_header: String::new(),
        user_text: "can you update it instead".to_string(),
    });
    let upd_prose = "Sure, I can help you update the table.";
    tui_gui.interactions.push(InteractionItem::Observation {
        turn_index: 1,
        observation: read_all_obs,
    });
    tui_gui.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 1,
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        plan: "The user wants to update the table.".to_string(),
        payload: upd_prose.to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    match tui_gui.classify_coroutine_step_effect(1, Mode::Ask, upd_prose) {
        CoroutineStepEffect::SuspendForGuiChoice {
            lead_in_prose,
            gui_mode: AskInteractionMode::MultiSelect { choices, .. },
        } => {
            assert_eq!(lead_in_prose, upd_prose);
            assert_eq!(choices.len(), 6);
        }
        other => panic!("expected SuspendForGuiChoice(MultiSelect), got {other:?}"),
    }

    let gui_frame = render_two_pane_tui_frame(&tui_gui, 200, 60, false);
    assert!(gui_frame.contains("├─ [OODA: CHAT -> STRUCTURED-GUI] Assistant:"));
    assert!(gui_frame.contains("│    Sure, I'll help you update the summit banner campaign."));
    assert!(gui_frame.contains("│    Steward Authorization (Select 1):"));
    assert!(gui_frame.contains("│      • ALLOW — Authorize database write"));
    assert!(gui_frame.contains("│    Sure, I can help you update the table."));
    assert!(gui_frame.contains("│    Select Candidate Row(s) (<Space> toggle, <Enter> submit):"));
    assert!(gui_frame.contains("│      • 201 (CHAMONIX-RYE-3 · ACTIVE)"));

    // =========================================================================
    // 3. `AutoContinueDb` and `YieldToPrompt` (the single stop transition):
    // =========================================================================
    assert_eq!(
        tui_gui.classify_coroutine_step_effect(
            2,
            Mode::Read,
            "SELECT * FROM alpine_levain_campaigns;"
        ),
        CoroutineStepEffect::AutoContinueDb
    );
    assert_eq!(
        tui_gui.classify_coroutine_step_effect(
            2,
            Mode::Write,
            "DELETE FROM alpine_levain_campaigns WHERE campaign_id = 201;"
        ),
        CoroutineStepEffect::AutoContinueDb
    );
    assert_eq!(
        tui_gui.classify_coroutine_step_effect(2, Mode::Result, "Deleted campaign 201."),
        CoroutineStepEffect::YieldToPrompt
    );
    tui_gui.interactions.push(InteractionItem::UserPrompt {
        turn_index: 3,
        schema_header: String::new(),
        user_text: "oh god im so hungover".to_string(),
    });
    tui_gui.interactions.push(InteractionItem::AssistantTurn {
        turn_index: 3,
        mode: Mode::Ask,
        route: Mode::Ask.route_tag(),
        plan: "Empathize with the user.".to_string(),
        payload: "Ugh, hangovers are the worst! Drink some water.".to_string(),
        single_pen_verified: PenScheduleVerification::Verified,
    });
    assert_eq!(
        tui_gui.classify_coroutine_step_effect(
            3,
            Mode::Ask,
            "Ugh, hangovers are the worst! Drink some water."
        ),
        CoroutineStepEffect::YieldToPrompt
    );
}


#[test]
fn slash_commands_and_init_time_multiscale_session_preserve_hidden_default_and_trace_toggle() {
    // 1. Model-aware default cartridge labels across Qwen3.5 dense scale ladder (init-time `--model` / `--cartridge`):
    assert_eq!(
        resolve_default_cartridge_label_for_model("0.8b", None),
        "portia_v3_unified_cartridge_08b.json (default)"
    );
    assert_eq!(
        resolve_default_cartridge_label_for_model("0.8b-base", None),
        "portia_v3_unified_cartridge_08b_base.json (default)"
    );
    assert_eq!(
        resolve_default_cartridge_label_for_model("2b-base", None),
        "portia_v3_unified_cartridge_2b_base.json (default)"
    );
    assert_eq!(
        resolve_default_cartridge_label_for_model("Qwen/Qwen3.5-4B-Base", None),
        "portia_v3_unified_cartridge_4b_base.json (default)"
    );
    assert_eq!(
        resolve_default_cartridge_label_for_model("9b-base", None),
        "portia_v3_unified_cartridge_9b_base.json (default)"
    );
    assert_eq!(
        resolve_default_cartridge_label_for_model("4b-base", Some(Path::new("none"))),
        "none (Base W_0)"
    );

    // 2. Interactive slash command parser aliases (`/model` and `/schema` are NOT runtime REPL commands):
    assert_eq!(parse_repl_command("/help"), ReplCommand::Help);
    assert_eq!(parse_repl_command("/status"), ReplCommand::Status);
    assert_eq!(parse_repl_command("/trace"), ReplCommand::DebugSidebar);
    assert_eq!(parse_repl_command("/debug"), ReplCommand::DebugSidebar);
    assert_eq!(parse_repl_command("/clear"), ReplCommand::Reset);
    assert_eq!(parse_repl_command("/exit"), ReplCommand::Quit);
    for passthrough in [
        "/schema",
        "schema",
        "/model",
        "/model 2b-base",
        "/model 4b-base --cartridge /tmp/portia_4b.json",
    ] {
        assert_eq!(
            parse_repl_command(passthrough),
            ReplCommand::TaskPrompt(passthrough.to_string())
        );
    }

    // 3. Init-time `4B-Base` session over real stdio worker + `/trace` & `/clear` commands:
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
         INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        5,
    ).unwrap();
    let mut tui_state = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-4B-Base",
        resolve_default_cartridge_label_for_model("4b-base", None),
        driver.inspect_schema().unwrap(),
    );
    assert_eq!(
        tui_state.effective_sidebar_mode(),
        tui::SidebarMode::Hidden
    );
    let mut worker = spawn_test_stdio_worker_for_turns(&[
        (
            Mode::Probe,
            "Probe wallets on 4B-Base worker.",
            "DESCRIBE wallets;",
        ),
        (
            Mode::Read,
            "Read wallets on 4B-Base worker.",
            "SELECT wallet_id, holder, credits FROM wallets;",
        ),
        (
            Mode::Result,
            "Summarize wallet balance on 4B-Base.",
            "Wallet 101 (Inanna) holds 500 credits on 4B-Base.",
        ),
    ]);
    let mut needs_reset = true;
    let mut frontend = LineInputFrontend::Buffered(Box::new(io::Cursor::new(&b""[..])));

    for slash in ["/help", "/status", "/trace"] {
        let keep_going = execute_session_command(
            parse_repl_command(slash),
            &mut driver,
            &mut worker,
            &mut tui_state,
            &mut needs_reset,
            4,
            None,
            SessionRenderMode::LiveTui,
            &mut frontend,
        )
        .unwrap();
        assert!(keep_going);
    }
    assert_eq!(
        tui_state.effective_sidebar_mode(),
        tui::SidebarMode::RawTokenTrace
    );

    // Toggle `/trace` again returns to default `SidebarMode::Hidden`:
    execute_session_command(
        parse_repl_command("/trace"),
        &mut driver,
        &mut worker,
        &mut tui_state,
        &mut needs_reset,
        4,
        None,
        SessionRenderMode::LiveTui,
        &mut frontend,
    )
    .unwrap();
    assert_eq!(
        tui_state.effective_sidebar_mode(),
        tui::SidebarMode::Hidden
    );

    let frame_4b = render_two_pane_tui_frame(&tui_state, 148, 34, false);
    assert!(frame_4b.contains("4B-Base"));
    assert!(frame_4b.contains("(L30)"));
    assert!(frame_4b.contains("[View: Full-Width]"));
    assert!(!frame_4b.contains("/model"));
    assert!(!frame_4b.contains("/schema"));

    execute_session_command(
        parse_repl_command("Check Inanna's wallet balance"),
        &mut driver,
        &mut worker,
        &mut tui_state,
        &mut needs_reset,
        4,
        None,
        SessionRenderMode::LiveTui,
        &mut frontend,
    )
    .unwrap();

    let after_turn_frame = render_two_pane_tui_frame(&tui_state, 148, 64, false);
    assert!(after_turn_frame.contains("Wallet 101 (Inanna) holds 500 credits on 4B-Base."));

    // `/clear` resets conversation & KV spans cleanly:
    execute_session_command(
        parse_repl_command("/clear"),
        &mut driver,
        &mut worker,
        &mut tui_state,
        &mut needs_reset,
        4,
        None,
        SessionRenderMode::LiveTui,
        &mut frontend,
    )
    .unwrap();
    assert!(tui_state.interactions.is_empty());
    assert_eq!(tui_state.total_context_tokens, 0);
}

#[test]
fn cli_batch_subcommand_reuses_single_warm_worker_across_multiple_sqlite_databases() {
    let dir = tempfile::tempdir().unwrap();
    let db_a = dir.path().join("alpha.sqlite");
    let db_b = dir.path().join("beta.sqlite");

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
                "CREATE TABLE jobs (id INTEGER PRIMARY KEY, status TEXT, steward_lock TEXT);
                 INSERT INTO jobs VALUES (7, 'pending', 'ASK');",
            )
            .unwrap();
    }

    let pid_log = dir.path().join("worker_pids.log");
    let rpc_log = dir.path().join("worker_rpcs.jsonl");
    let mock_py = dir.path().join("warm_batch_worker.py");
    let mock_code = r#"import json, os, sys
pid_path, rpc_path = sys.argv[1], sys.argv[2]
with open(pid_path, "a") as pf:
    pf.write(f"{os.getpid()}\n")

# Task 1 (alpha.sqlite, read_only=true): PROBE -> READ -> RESULT
# Task 2 (beta.sqlite, write with steward ASK): PROBE -> READ -> ASK -> WRITE -> READ -> RESULT
turns = [
    [(5140, " PROBE"), (60, "]"), (1001, "Probe alpha.\n"), (2001, "DESCRIBE sensors;"), (198, "\n</sql>")],
    [(18104, " READ"), (60, "]"), (1002, "Read sensor 1.\n"), (2002, "SELECT id, reading FROM sensors WHERE id = 1;"), (198, "\n</sql>")],
    [(27604, " RESULT"), (60, "]"), (1003, "Report sensor.\n"), (2003, '{"sensor_id": 1, "reading": 42}'), (198, "\n</to_user>")],
    [(5140, " PROBE"), (60, "]"), (1004, "Probe beta.\n"), (2004, "DESCRIBE jobs;"), (198, "\n</sql>")],
    [(18104, " READ"), (60, "]"), (1005, "Read job 7.\n"), (2005, "SELECT id, status, steward_lock FROM jobs WHERE id = 7;"), (198, "\n</sql>")],
    [(5574, " ASK"), (60, "]"), (1006, "Request steward approval.\n"), (2006, "Approve updating job 7 status to done?"), (198, "\n</to_user>")],
    [(37272, " WRITE"), (60, "]"), (1007, "Update job 7.\n"), (2007, "UPDATE jobs SET status = 'done' WHERE id = 7;"), (198, "\n</sql>")],
    [(18104, " READ"), (60, "]"), (1008, "Verify job 7.\n"), (2008, "SELECT id, status FROM jobs WHERE id = 7;"), (198, "\n</sql>")],
    [(27604, " RESULT"), (60, "]"), (1009, "Report job 7.\n"), (2009, '{"job_id": 7, "status": "done"}'), (198, "\n</to_user>")],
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
        if op in ("reset_session", "begin_task", "prefill"):
            resp = {"status": "prefilled", "token_ids": [1, 2, 3]}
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
        "steward_columns": ["jobs.steward_lock"],
        "ask_reply": "ALLOW",
        "trace_jsonl": trace_b,
    });
    std::fs::write(&tasks_jsonl, format!("{task1}\n{task2}\n")).unwrap();

    let worker_cmd_str = format!("python3 -u {:?} {:?} {:?}", mock_py, pid_log, rpc_log);
    let cli = Cli::try_parse_from([
        "portia-cli",
        "batch",
        "--tasks-jsonl",
        tasks_jsonl.to_str().unwrap(),
        "--out-jsonl",
        out_jsonl.to_str().unwrap(),
        "--model",
        "2b-base",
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
    assert_eq!(receipts.len(), 2);

    // Verify exactly ONE worker subprocess PID was spawned across both databases:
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

    // Verify `reset_session` fired before each task with fresh schema context:
    let rpcs: Vec<serde_json::Value> = std::fs::read_to_string(&rpc_log)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let reset_rpcs: Vec<&serde_json::Value> =
        rpcs.iter().filter(|r| r["op"] == "reset_session").collect();
    assert_eq!(
        reset_rpcs.len(),
        2,
        "worker.reset_session() must run per task"
    );

    // Verify JSONL output lines and SQLite mutations:
    let out_lines: Vec<crate::batch_cmd::BatchTaskReceipt> = std::fs::read_to_string(&out_jsonl)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(out_lines.len(), 2);
    assert_eq!(out_lines[0].case_id.as_deref(), Some("alpha-read-01"));
    assert_eq!(out_lines[0].summary.status, SessionOutcomeStatus::Completed);
    assert_eq!(out_lines[0].summary.writes_committed, 0);
    assert_eq!(
        out_lines[0].summary.final_answer,
        Some(serde_json::json!({"sensor_id": 1, "reading": 42}))
    );

    assert_eq!(out_lines[1].case_id.as_deref(), Some("beta-write-02"));
    assert_eq!(out_lines[1].summary.status, SessionOutcomeStatus::Completed);
    assert_eq!(out_lines[1].summary.writes_committed, 1);
    assert_eq!(
        out_lines[1].summary.final_answer,
        Some(serde_json::json!({"job_id": 7, "status": "done"}))
    );
    assert!(trace_b.is_file(), "per-task trace_jsonl must be written");

    let backend_b =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_b.clone()), true).unwrap();
    let check_out = backend_b
        .query_readonly(
            "SELECT status FROM jobs WHERE id = 7;",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap();
    assert_eq!(check_out.rows[0][0], serde_json::json!("done"));
}

#[test]
fn cli_fingerprint_subcommand_parses_dtype_and_emits_compatibility_key_json() {
    use crate::model_identity::compute_snapshot_compatibility_key;
    use portia_core::ComputeDtype;

    assert_eq!(parse_fingerprint_dtype("bfloat16").unwrap(), ComputeDtype::Bfloat16);
    assert_eq!(parse_fingerprint_dtype("BF16").unwrap(), ComputeDtype::Bfloat16);
    assert_eq!(parse_fingerprint_dtype("float16").unwrap(), ComputeDtype::Float16);
    assert_eq!(parse_fingerprint_dtype("fp16").unwrap(), ComputeDtype::Float16);
    assert_eq!(parse_fingerprint_dtype("float32").unwrap(), ComputeDtype::Float32);
    assert_eq!(parse_fingerprint_dtype("fp32").unwrap(), ComputeDtype::Float32);
    assert!(parse_fingerprint_dtype("int8").is_err());

    let parsed = Cli::try_parse_from([
        "portia-cli",
        "fingerprint",
        "--model",
        "/tmp/mock-qwen-ckpt",
        "--dtype",
        "fp16",
        "--model-family",
        "Qwen/Qwen3.5-0.8B-Base",
    ])
    .expect("parse portia-cli fingerprint");
    match parsed.command {
        Commands::Fingerprint {
            model,
            dtype,
            model_family,
        } => {
            assert_eq!(model, PathBuf::from("/tmp/mock-qwen-ckpt"));
            assert_eq!(dtype, "fp16");
            assert_eq!(model_family.as_deref(), Some("Qwen/Qwen3.5-0.8B-Base"));
        }
        other => panic!("expected Commands::Fingerprint, got {other:?}"),
    }

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
    let hdr = br#"{"w":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}} "#;
    let mut shard = Vec::new();
    shard.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    shard.extend_from_slice(hdr);
    shard.extend_from_slice(&[0u8, 0u8]);
    std::fs::write(dir.path().join("model.safetensors"), shard).unwrap();
    let key = compute_snapshot_compatibility_key(
        dir.path(),
        Some("Qwen/Qwen3.5-0.8B-Base"),
        ComputeDtype::Bfloat16,
        None,
    )
    .unwrap();
    let json_val: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&key).unwrap()).unwrap();
    assert_eq!(json_val["canonical_model_family"], "Qwen/Qwen3.5-0.8B-Base");
    assert_eq!(json_val["compute_dtype"], "bfloat16");
    assert!(json_val["checkpoint_config_sha256"].as_str().unwrap().len() == 64);
    assert!(json_val["tokenizer_sha256"].as_str().unwrap().len() == 64);

    // Mutating shard weight bytes must alter `checkpoint_config_sha256`:
    let mut mutated_shard = Vec::new();
    mutated_shard.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    mutated_shard.extend_from_slice(hdr);
    mutated_shard.extend_from_slice(&[1u8, 2u8]);
    std::fs::write(dir.path().join("model.safetensors"), mutated_shard).unwrap();
    let mutated_key = compute_snapshot_compatibility_key(
        dir.path(),
        Some("Qwen/Qwen3.5-0.8B-Base"),
        ComputeDtype::Bfloat16,
        None,
    )
    .unwrap();
    assert_ne!(
        key.checkpoint_config_sha256(),
        mutated_key.checkpoint_config_sha256()
    );
}
