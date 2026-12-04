//! Exercise actual worker process failures, cartridge handshake and Rust AST sweep.
use portia_core::Mode;
use portia_runtime::StdioQwenWorkerClient;
use portia_worlds_extra::rust_ast::offline_sweep::*;
use portia_worlds_extra::rust_ast::spec::{RustDomain, RustFixture, ScenarioLanguage};

#[test]
fn run_nursery_batch_sweep_aggregates_rust_ast_receipts_and_serializes_json_summary() {
    let stress = 3;

    let coords = vec![
        RustFixture::new(
            ScenarioLanguage::English,
            RustDomain::BgpNoc,
            stress,
            0x4000_1001,
        ),
        RustFixture::new(
            ScenarioLanguage::Russian,
            RustDomain::AlpineLevain,
            stress,
            0x4000_1002,
        ),
        RustFixture::new(
            ScenarioLanguage::Indonesian,
            RustDomain::SolarisVault,
            stress,
            0x4000_1003,
        ),
        RustFixture::new(
            ScenarioLanguage::Chinese,
            RustDomain::OrbitalConstellation,
            stress,
            0x4000_1004,
        ),
    ];

    let (receipts, summary) = run_nursery_batch_sweep(&coords, |coord| {
        if coord.seed <= 0x4000_1002 {
            build_oracle_nursery_policy_for_coordinate(*coord)
        } else {
            let fault_policy: BoxedNurseryPolicy<'static> = Box::new(
                move |turn_idx: usize, _prefix: &str, _modes: &[Mode]| match turn_idx {
                    0 => (
                        Mode::Write,
                        "Fault-injected malformed Rust AST splice.".to_string(),
                        "invalid_payload_without_arrow".to_string(),
                    ),
                    _ => (
                        Mode::Abstain,
                        "Terminate faulted episode.".to_string(),
                        r#"{"rows":[],"summary":"Completed the episode."}"#.to_string(),
                    ),
                },
            );
            fault_policy
        }
    })
    .expect("batch sweep");

    assert_eq!(receipts.len(), 4);
    assert_eq!(summary.total_episodes, 4);
    assert_eq!(summary.cleared_episodes, 2);
    assert_eq!(summary.failed_episodes, 2);
    assert_eq!(summary.rust_ast_hylo_episodes, 4);
    assert!(summary.total_harvested_counterexamples >= 2);
    assert!(!summary.diagnosis_histogram.is_empty());

    let json_str = summary.to_json_pretty().expect("serialize batch summary");
    let roundtrip: NurseryBatchSweepSummary =
        serde_json::from_str(&json_str).expect("deserialize batch summary");
    assert_eq!(roundtrip, summary);
}

#[test]
fn build_worker_nursery_policy_drives_live_stdio_worker_and_harvests_counterexamples() {
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r#"import sys, json
turn = 0
closing_label = False
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "reset_session":
        turn = 0
        closing_label = False
        sys.stdout.write(json.dumps({"status": "prefilled", "token_ids": [198]}) + "\n")
        sys.stdout.flush()
    elif op in ("begin_task", "prefill", "prefill_untraced"):
        ids = [t for batch in req["token_batches"] for t in batch] if req.get("token_batches") else [256, 257]
        sys.stdout.write(json.dumps({"status": "prefilled", "token_ids": ids}) + "\n")
        sys.stdout.flush()
    elif op == "clone_kv_slot":
        resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
        print(json.dumps(resp), flush=True)
    elif op == "drop_kv_slot":
        resp = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
        print(json.dumps(resp), flush=True)
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>", "token_ids": [248069]}
        print(json.dumps(resp), flush=True)
    elif op == "sample_token":
        status_key = "sampled_token"
        phase = str(req.get("phase", "")).lower()
        if phase in ("modelabel", "mode_label"):
            token_id, piece = (60, "]") if closing_label else ((9357, " Write") if turn == 0 else (22041, " Hold"))
            closing_label = not closing_label
            resp = {"status": status_key, "token_id": token_id, "token_piece": piece, "token_ids": [token_id]}
        elif turn == 0:
            if phase in ("planbody", "plan_body"):
                resp = {"status": status_key, "token_id": 198, "token_piece": "Mutate without reading first.\n", "token_ids": [1201, 198]}
            elif phase in ("payloadbody", "payload_body"):
                turn += 1
                resp = {"status": status_key, "token_id": 151668, "token_piece": "invalid_payload_without_arrow\n</sql>", "token_ids": [2201, 2202]}
            else:
                resp = {"status": "error", "message": f"unexpected phase {phase}"}
        else:
            if phase in ("planbody", "plan_body"):
                resp = {"status": status_key, "token_id": 198, "token_piece": "Stop episode.\n", "token_ids": [1202, 198]}
            elif phase in ("payloadbody", "payload_body"):
                resp = {"status": status_key, "token_id": 151668, "token_piece": "{\"status\": \"STOPPED\"}\n</to_user>", "token_ids": [2203, 2204]}
            else:
                resp = {"status": "error", "message": f"unexpected phase {phase}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    elif op == "consume_token":
        sys.stdout.write(json.dumps({"status": "consumed_token", "token_ids": [int(req["token_id"])]}) + "\n")
        sys.stdout.flush()
    else:
        sys.stdout.write(json.dumps({"status": "unknown_op", "op": str(op)}) + "\n")
        sys.stdout.flush()
"#;
    std::fs::write(mock_worker.path(), mock_py_code).unwrap();
    let cmd = format!("python3 -u {:?}", mock_worker.path());
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd)
        .expect("spawn mock stdio worker for nursery policy");
    let stress = 3;
    let coord = RustFixture::new(
        ScenarioLanguage::English,
        RustDomain::BgpNoc,
        stress,
        0x4000_0202,
    );
    let receipt = execute_nursery_coordinate_episode_with_worker(coord, &mut worker, 64)
        .expect("worker nursery episode must execute cleanly");
    assert!(!receipt.harvested_counterexamples.is_empty());
    assert_eq!(
        receipt.harvested_counterexamples[0].observed_mode,
        Mode::Write
    );
}

#[test]
fn broken_worker_propagates_rpc_error_instead_of_forging_abstain_turn() {
    let mut worker = StdioQwenWorkerClient::spawn_shell("python3 -c 'import sys; sys.exit(1)'")
        .expect("spawn exiting worker");
    let coord = RustFixture::new(ScenarioLanguage::English, RustDomain::BgpNoc, 8, 0x7C3_DEAD);
    let err = execute_nursery_coordinate_episode_with_worker(coord, &mut worker, 64)
        .expect_err("crashed worker must return Err instead of fake Mode::Abstain");
    assert!(!err.to_string().is_empty());
}

#[test]
fn base_auto_is_unmounted_and_explicit_cartridge_enforces_custom_shell_digest_handshake() {
    use portia_lab::nursery_cmd::{run_procedural_nursery_tree_sweep, ProceduralTreeRunConfig};
    use portia_compiler::model_identity::WorkerLaunchOptions;
    use portia_core::CartridgeRequestSpec;
    use portia_runtime::resolve_and_inspect_worker_cartridge;

    let resolved = resolve_and_inspect_worker_cartridge(
        "Qwen/Qwen3.5-0.8B-Base",
        &CartridgeRequestSpec::AutoDefaultForModel,
        &WorkerLaunchOptions::default(),
    )
    .expect("resolve shipped 0.8B base cartridge");
    assert!(!resolved.expected_mounted);
    let tmp = tempfile::tempdir().unwrap();
    let cartridge = crate::live_clarification::journal_cartridge(tmp.path());
    let explicit = resolve_and_inspect_worker_cartridge("Qwen/Qwen3.5-0.8B-Base", &cartridge, &WorkerLaunchOptions::default()).unwrap();
    let expected_sha = explicit.expected_sha256.unwrap();
    let bad_worker = tmp.path().join("bad_unmounted_worker.py");
    std::fs::write(
        &bad_worker,
        r#"import json, sys
for line in sys.stdin:
    if not line.strip(): continue
    req = json.loads(line)
    if req.get("op") == "runtime_metadata":
        resp = {"status": "runtime_metadata", "provenance": {"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": False}, "available_banks": []}
    else:
        resp = {"status": "prefilled", "token_ids": [1]}
    sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
"#,
    )
    .unwrap();
    let mismatch_err = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        model: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        cartridge: cartridge.clone(),
        worker_endpoint: portia_core::WorkerEndpointSpec::CustomShellStdio(format!("python3 -u {:?}", bad_worker)),
        episodes: 1,
        only_episode: Some(0),
        only_node: Some(0),
        branch_factor: 1,
        max_depth: 1,
        jobs: Some(1),
        self_check: false,
        structural_only: true,
        ..ProceduralTreeRunConfig::default()
    });
    assert!(
        mismatch_err.is_err(),
        "explicit cartridge must reject CustomShellStdio worker with unmounted/mismatched cartridge"
    );

    let good_worker = tmp.path().join("good_mounted_worker.py");
    std::fs::write(
        &good_worker,
        format!(
            r#"import json, sys
closing_label = False
for line in sys.stdin:
    if not line.strip(): continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        resp = {{"status": "runtime_metadata", "provenance": {{"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": True, "cartridge_sha256": {expected_sha:?}}}, "available_banks": ["OrientTrunk", "ModePayload:Ask", "Prefill:ToolObs"]}}
    elif op in ("reset_session", "prefill", "prefill_untraced", "begin_task"):
        if op == "reset_session": closing_label = False
        resp = {{"status": "prefilled", "token_ids": [x for batch in req["token_batches"] for x in batch] if req.get("token_batches") else [1, 2]}}
    elif op == "clone_kv_slot":
        resp = {{"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}}
    elif op == "drop_kv_slot":
        resp = {{"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {{"status": "sampled_token", "token_id": 248069, "token_piece": "</think>", "token_ids": [248069]}}
    elif op == "sample_token":
        phase = str(req.get("phase", "")).lower()
        if phase in ("modelabel", "mode_label"):
            token_id, piece = (60, "]") if closing_label else (22041, " Hold")
            closing_label = not closing_label
            resp = {{"status": "sampled_token", "token_id": token_id, "token_piece": piece, "token_ids": [token_id]}}
        elif phase in ("planbody", "plan_body"):
            resp = {{"status": "sampled_token", "token_id": 198, "token_piece": "Stop.\n", "token_ids": [1202, 198]}}
        else:
            resp = {{"status": "sampled_token", "token_id": 151668, "token_piece": "Done.\n</to_user>", "token_ids": [2203, 2204]}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    else:
        resp = {{"status": "unknown_op", "op": str(op)}}
    sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
"#
        ),
    )
    .unwrap();
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        model: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        cartridge: cartridge.clone(),
        worker_endpoint: portia_core::WorkerEndpointSpec::CustomShellStdio(format!("python3 -u {:?}", good_worker)),
        episodes: 1,
        only_episode: Some(0),
        only_node: Some(0),
        branch_factor: 1,
        max_depth: 1,
        jobs: Some(1),
        self_check: false,
        structural_only: true,
        ..ProceduralTreeRunConfig::default()
    })
    .expect("matching CustomShellStdio digest must succeed");
    assert_eq!(report.cartridge_sha256.as_deref(), Some(expected_sha.as_str()));
    assert!(
        report
            .cartridge_path
            .as_deref()
            .is_some_and(|p| p.ends_with("test-cartridge.json")),
        "expected explicit cartridge path on report, got {:?}",
        report.cartridge_path
    );
}

#[test]
fn failed_branch_nodes_retain_forensic_failure_packets_with_bounded_abort_preview_and_jsonl() {
    use portia_lab::nursery_cmd::scenario_tree::{
        head_tail_preview, run_procedural_nursery_tree_sweep, AbortKind, ForensicFailurePacket,
        ProceduralTreeRunConfig, DEFAULT_NURSERY_TREE_SEED, MAX_ABORT_PREVIEW_CHARS,
    };
    use portia_nursery::procedural_sql::BranchTreeConfig;

    let long_loop_text = format!(
        "HEAD_LOOP_START_{}_TAIL_LOOP_END",
        "SELECT_LOOP_".repeat(80)
    );
    let preview = head_tail_preview(&long_loop_text, MAX_ABORT_PREVIEW_CHARS);
    assert!(preview.chars().count() <= MAX_ABORT_PREVIEW_CHARS);
    assert!(preview.starts_with("HEAD_LOOP_START_"));
    assert!(preview.ends_with("_TAIL_LOOP_END"));
    assert!(preview.contains("chars]"));

    let tree = BranchTreeConfig { seed: DEFAULT_NURSERY_TREE_SEED, ..Default::default() }.materialize();
    let primary_tbl = tree.world.all_table_names().remove(0);

    let temp_dir = tempfile::tempdir().expect("tempdir for forensic failure test");
    let jsonl_path = temp_dir.path().join("failures.jsonl");
    let worker_py = temp_dir.path().join("looping_mock_worker.py");
    // Mock worker emits `SHOW TABLES;` on Turn 0, `DESCRIBE "<primary_tbl>";` on Turn 1, then loops
    // tokens without closing `</sql>` on Turn 2 to trigger `SessionRunError::TokenBudgetExceeded`!
    let py_src = format!(
        r#"import json, sys
turn = 0
tok_step = 0
t0 = [(74636, " Probe", [74636]), (60, "]", [60]), (1001, "Check catalog.\n", [1001, 198]), (2001, "SHOW TABLES;", [2001]), (198, "\n</sql>", [198, 522])]
t1 = [(74636, " Probe", [74636]), (60, "]", [60]), (1001, "Describe primary.\n", [1001, 198]), (2002, 'DESCRIBE "{primary_tbl}";', [2002]), (198, "\n</sql>", [198, 522])]
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        resp = {{"status": "runtime_metadata", "provenance": {{"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": False}}, "available_banks": []}}
    elif op == "reset_session":
        turn = 0; tok_step = 0
        resp = {{"status": "prefilled", "token_ids": [1]}}
    elif op in ("prefill", "prefill_untraced", "begin_task"):
        resp = {{"status": "prefilled", "token_ids": [tid for batch in req["token_batches"] for tid in batch] if req.get("token_batches") else [1, 2]}}
    elif op == "clone_kv_slot":
        resp = {{"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}}
    elif op == "drop_kv_slot":
        resp = {{"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {{"status": "sampled_token", "token_id": 248069, "token_piece": "</think>", "token_ids": [248069]}}
    elif op == "sample_token":
        phase = req.get("phase")
        if turn == 0:
            tid, piece, tids = t0[tok_step]
            tok_step += 1
            if tok_step >= len(t0):
                turn = 1; tok_step = 0
            resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}}
        elif turn == 1:
            tid, piece, tids = t1[tok_step]
            tok_step += 1
            if tok_step >= len(t1):
                turn = 2; tok_step = 0
            resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}}
        else:
            if phase == "ModeLabel":
                resp = {{"status": "sampled_token", "token_id": 4310, "token_piece": " Read", "token_ids": [4310]}} if tok_step == 0 else {{"status": "sampled_token", "token_id": 60, "token_piece": "]", "token_ids": [60]}}
                tok_step = 0 if tok_step == 1 else 1
            elif phase == "PlanBody":
                resp = {{"status": "sampled_token", "token_id": 198, "token_piece": "Looping read.\n", "token_ids": [198]}}
            else:
                tok_step += 1
                piece = "SELECT_RUNAWAY_HEAD " if tok_step == 1 else "RUNAWAY_CLAUSE_TOKEN "
                resp = {{"status": "sampled_token", "token_id": 3000, "token_piece": piece, "token_ids": [3000]}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    else:
        resp = {{"status": "unknown_op", "op": str(op)}}
    sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
"#
    );
    std::fs::write(&worker_py, py_src).unwrap();

    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        cartridge: portia_core::CartridgeRequestSpec::UnpatchedBase,
        self_check: false,
        structural_only: true,
        worker_endpoint: portia_core::WorkerEndpointSpec::CustomShellStdio(format!("python3 {:?}", worker_py)),
        only_episode: Some(0),
        only_node: Some(0),
        branch_factor: 1,
        max_depth: 1,
        jobs: Some(1),
        failures_jsonl: Some(jsonl_path.clone()),
        ..ProceduralTreeRunConfig::default()
    })
    .expect("run failing scenario node");

    assert_eq!(report.overall.nodes, 1);
    assert_eq!(report.overall.passed, 0);
    assert_eq!(report.retained_failures.len(), 1);

    let pkt = &report.retained_failures[0];
    assert_eq!(pkt.episode_index, 0);
    assert_eq!(pkt.node_id, 0);
    assert!(!pkt.ddl_sql.is_empty());
    assert!(pkt.replay_command.contains("--only-episode 0 --only-node 0"));
    assert_eq!(pkt.turns.len(), 2);
    assert_eq!(pkt.turns[0].action.text(), "SHOW TABLES;");
    let abort = pkt
        .abort_diagnostic
        .as_ref()
        .expect("must capture MidTurnAbortDiagnostic on TokenBudgetExceeded");
    assert!(matches!(
        &abort.abort_kind,
        AbortKind::TokenBudgetExceeded { phase } if !phase.is_empty()
    ), "{abort:?}");
    assert!(
        abort.offending_payload_preview.chars().count() <= MAX_ABORT_PREVIEW_CHARS,
        "preview exceeded 512 chars: {}",
        abort.offending_payload_preview.chars().count()
    );
    assert!(abort
        .offending_payload_preview
        .starts_with("SELECT_RUNAWAY_HEAD"));

    let jsonl_lines: Vec<ForensicFailurePacket> = std::fs::read_to_string(&jsonl_path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(jsonl_lines, report.retained_failures);
}
