use super::{spawn_test_stdio_worker_for_turns, write_test_capture_json};
use crate::*;
use portia_core::pocket_dsl::{candidates_observed, canonical_compile_fixture_row_states, emit_mode};
use portia_core::{CartridgeBank, LayerIndex, Mode};
use portia_sql::SessionMutability;

#[test]
fn error_ordering_preserves_committed_write_on_prefill_failure_and_halts_ask_before_write() {
    // 1. Interactive ASK failure (e.g. stdin EOF) must halt immediately and NEVER execute a subsequent WRITE:
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        5,
    )
    .unwrap();
    let mut ask_worker = spawn_test_stdio_worker_for_turns(&[
        (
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
    assert_eq!(ask_events.len(), 2);
    assert_eq!(ask_events[0].mode, Mode::Probe);
    assert_eq!(ask_events[1].mode, Mode::Ask);
    assert_eq!(driver.db_version(), 0);

    // 2. Live worker session where WRITE commits in SQLite and then worker.prefill_observation fails:
    let mut driver2 = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
                 INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        5,
    )
    .unwrap();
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

    // 3. `compile_cartridge_for_target` with `--read-only` must reject an explicit `ModePayload:Write` obligation:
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

    // 4. Changing a guard (`P` vs `!P`) in `--regime-json` rebinds captured states via `RegimeExpr::bind_capture_row_states`:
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

    // 5. Passing `--regime-json` with pre-baked `obligations` in `--input-json` but no `row_states` must be rejected:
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
