use portia_cli::{
    run_epistemic_env_turn_sequence_streaming_into, summarize_session_outcome, EpistemicDomainEnv,
    SessionOutcomeStatus, StdioQwenWorkerClient, TwoPaneTuiState,
};
use portia_core::Mode;
use portia_lab::LiveRustAstDailyDriver;

#[test]
fn epistemic_env_turn_sequence_drives_live_rust_ast_driver_probe_read_write_result_over_os_pipes() {
    let rust_source = r#"
/// Clamp metric to floor and add delta without saturating overflow.
pub fn compute_clamped_metric(metric: u64, floor: u64, delta: u64) -> u64 {
    todo!("clamp metric to at least floor and saturating_add delta")
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn clamped_metric_respects_floor_and_delta() {
        assert_eq!(compute_clamped_metric(3, 10, 5), 15);
        assert_eq!(compute_clamped_metric(20, 10, 5), 25);
    }
}
"#;
    let synced_rs = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(synced_rs.path(), rust_source).unwrap();

    let mut rust_env = LiveRustAstDailyDriver::from_rust_source(
        "clamped_metric_mod",
        rust_source,
        Some(synced_rs.path().to_path_buf()),
    )
    .unwrap()
    .with_rustc_verification(true);

    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let captured_reqs = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r####"import json, sys
log_path = sys.argv[1]
turns = [
    [
        (5140, " PRO", [5140]),
        (11261, "BE", [11261]),
        (60, "]", [60]),
        (1001, "Inspect Rust AST outline.\n", [1001, 198]),
        (2001, "inspect rust ast outline", [2001]),
        (198, "\n</sql>", [198, 522]),
    ],
    [
        (18104, " READ", [18104]),
        (60, "]", [60]),
        (1002, "Inspect compute_clamped_metric hole.\n", [1002, 198]),
        (2002, "fn compute_clamped_metric", [2002]),
        (198, "\n</sql>", [198, 522]),
    ],
    [
        (37272, " WRITE", [37272]),
        (60, "]", [60]),
        (1003, "Splice compute_clamped_metric body.\n", [1003, 198]),
        (2003, "compute_clamped_metric => metric.max(floor).saturating_add(delta)", [2003]),
        (198, "\n</sql>", [198, 522]),
    ],
    [
        (27604, " RESULT", [27604]),
        (60, "]", [60]),
        (1004, "Report verified Rust AST splice.\n", [1004, 198]),
        (2004, "{\"status\":\"SPLICED_AND_VERIFIED\",\"module\":\"clamped_metric_mod\"}", [2004]),
        (198, "\n</to_user>", [198, 523]),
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
            resp = {"status": "error", "message": "unknown"}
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
    let mut tui_state = TwoPaneTuiState::new(
        "clamped_metric_mod.rs",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        vec![],
    );

    let mut events = Vec::new();
    let mut frame_count = 0usize;
    run_epistemic_env_turn_sequence_streaming_into(
        &mut rust_env,
        &mut worker,
        "Implement compute_clamped_metric so tests pass.",
        6,
        true,
        Some(&mut tui_state),
        &mut events,
        |_| Ok("ALLOW".to_string()),
        |_tui| {
            frame_count += 1;
        },
    )
    .unwrap();

    assert_eq!(events.len(), 4);
    assert_eq!(
        events.iter().map(|e| e.mode).collect::<Vec<_>>(),
        vec![Mode::Probe, Mode::Read, Mode::Write, Mode::Result]
    );
    assert!(events.iter().all(|e| e.observation.ok));
    assert_eq!(rust_env.state_version(), 1);
    assert!(rust_env.remaining_todo_holes().unwrap().is_empty());
    assert!(frame_count >= 20);

    let synced_disk = std::fs::read_to_string(synced_rs.path()).unwrap();
    assert!(synced_disk.contains("metric.max(floor).saturating_add(delta)"));
    assert!(!synced_disk.contains("todo!"));

    let receipt = summarize_session_outcome(&events, false, 0, rust_env.state_version());
    assert_eq!(receipt.status, SessionOutcomeStatus::Completed);
    assert_eq!(receipt.turns_executed, 4);
    assert_eq!(receipt.writes_attempted, 1);
    assert_eq!(receipt.writes_committed, 1);

    // Verify prompt-blind causal ModeLabel & PayloadBody SpanCartridge grammars across all 4 turns:
    let raw_log = std::fs::read_to_string(captured_reqs.path()).unwrap();
    let step_reqs: Vec<serde_json::Value> = raw_log
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .filter(|r| r["op"] == "sample_token" || r["op"] == "step_token")
        .collect();

    let mode_grammar_reqs: Vec<&serde_json::Value> = step_reqs
        .iter()
        .filter(|r| r["phase"] == "ModeLabel" && r["grammar_spec"].is_object())
        .collect();
    assert_eq!(mode_grammar_reqs.len(), 4);
    // Turn 0 (unprobed): only PROBE, ASK, ABSTAIN are epistemically legal:
    assert_eq!(
        mode_grammar_reqs[0]["grammar_spec"]["spec"],
        serde_json::json!([" PROBE]", " ASK]", " ABSTAIN]"])
    );
    // Turn 1 (probed, 1 hole remaining): READ & WRITE unlocked, RESULT gated:
    assert_eq!(
        mode_grammar_reqs[1]["grammar_spec"]["spec"],
        serde_json::json!([" PROBE]", " READ]", " ASK]", " WRITE]", " ABSTAIN]"])
    );
    // Turn 2 (probed, 1 hole remaining): WRITE still active, RESULT still gated:
    assert_eq!(
        mode_grammar_reqs[2]["grammar_spec"]["spec"],
        serde_json::json!([" PROBE]", " READ]", " ASK]", " WRITE]", " ABSTAIN]"])
    );
    // Turn 3 (probed, 0 holes remaining): WRITE gated out, RESULT unlocked:
    assert_eq!(
        mode_grammar_reqs[3]["grammar_spec"]["spec"],
        serde_json::json!([" PROBE]", " READ]", " ASK]", " RESULT]", " ABSTAIN]"])
    );

    let payload_grammar_reqs: Vec<&serde_json::Value> = step_reqs
        .iter()
        .filter(|r| r["phase"] == "PayloadBody" && r["grammar_spec"].is_object())
        .collect();
    assert_eq!(payload_grammar_reqs.len(), 4);
    assert!(payload_grammar_reqs[0]["grammar_spec"]["spec"]
        .as_str()
        .unwrap()
        .contains("\\n</sql>"));
    assert!(payload_grammar_reqs[1]["grammar_spec"]["spec"]
        .as_str()
        .unwrap()
        .contains("\"compute_clamped_metric\""));
    assert!(payload_grammar_reqs[2]["grammar_spec"]["spec"]
        .as_str()
        .unwrap()
        .contains("=>"));
    assert!(payload_grammar_reqs[3]["grammar_spec"]["spec"]
        .as_str()
        .unwrap()
        .contains("\\n</to_user>"));
}

