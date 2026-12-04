use super::spawn_test_stdio_worker_for_turns;
use crate::*;
use portia_compiler::cartridge_compile::{
    realize_native_leaves, CompileCartridgeInputSpec, CompileSessionMutability, MountTarget,
    PipeSlotObligationSpec, SlotRange, TargetReadoutPolicy,
};
use portia_compiler::wire::canonical_mode_readout_vector;
use portia_core::{CartridgeBank, LayerIndex, Mode, MountPolicy};

#[test]
fn error_ordering_preserves_committed_write_on_prefill_failure_and_halts_ask_before_write() {
    // 1. Out-of-context `[MODE: Write]` confirmation failure (e.g. stdin EOF) must halt immediately and NEVER commit SQL:
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    let mut ask_worker = spawn_test_stdio_worker_for_turns(&[
        (
            Mode::Probe,
            "Probe wallets schema.",
            "DESCRIBE wallets;",
        ),
        (
            Mode::Write,
            "Propose wallet 101 update requiring operator confirmation.",
            "UPDATE wallets SET credits = 999 WHERE wallet_id = 101;",
        ),
    ]);
    let mut ask_events = Vec::new();
    let ask_err = run_headless_worker_session_into(
        &mut driver,
        &mut ask_worker,
        "Update wallet 101.",
        6,
        &mut ask_events,
        |_| anyhow::bail!("stdin EOF on interactive WRITE confirmation"),
    )
    .unwrap_err();
    assert!(ask_err
        .to_string()
        .contains("stdin EOF on interactive WRITE confirmation"));
    assert_eq!(ask_events.len(), 2);
    assert_eq!(ask_events[0].mode, Mode::Probe);
    assert_eq!(ask_events[1].mode, Mode::Write);
    assert!(!ask_events[1].observation.ok);
    assert_eq!(driver.db_version(), 0);

    // 2. Live worker session where WRITE commits in SQLite and then worker.prefill_observation fails:
    let mut driver2 = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
                 INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r#"import json, sys
turns = [
    [
        (74636, " Probe"),
        (60, "]"),
        (1001, " Probe wallets schema.\n"),
        (2001, "DESCRIBE wallets;\n</sql>"),
    ],
    [
        (9357, " Write"),
        (60, "]"),
        (1002, " Update wallet 101.\n"),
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
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1]}
    elif op == "prefill":
        text = req.get("text", "")
        if "UPDATE 1 (APPLIED)" in text:
            resp = {"status": "error", "message": "simulated worker crash during post-write observation prefill"}
        else:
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
    let live_res = run_headless_worker_session_into(
        &mut driver2,
        &mut worker,
        "Add 50 credits to wallet 101.",
        5,
        &mut live_events,
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    let failure = live_res.unwrap_err();
    assert!(format!("{failure:#}").contains("simulated worker crash during post-write observation prefill"), "{failure:#}");
    assert_eq!(live_events.len(), 2);
    assert_eq!(live_events[1].mode, Mode::Write);
    assert_eq!(live_events[1].observation.rows_affected, 1);
    let receipt = summarize_session_outcome(
        &live_events,
        true,
        db_ver_before,
        driver2.db_version(),
    );
    assert_eq!(receipt.status, SessionOutcomeStatus::FailedAfterChanges);
    assert_eq!(receipt.writes_attempted, 1);
    assert_eq!(receipt.writes_committed, 1);

    // 3. read-only native realization must reject an explicit `ModePayload:Write` obligation:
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
                "bank_name": "ModePayload:Write",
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

    std::fs::write(
        tmp_in.path(),
        serde_json::to_string_pretty(&bad_input).unwrap(),
    )
    .unwrap();
    let compile_err = realize_native_leaves(
        tmp_in.path(),
        CompileSessionMutability::ReadOnly,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        CompileCartridgeInputSpec::reject_embedded_plan,
    )
        .unwrap_err();
    assert!(compile_err
        .to_string()
        .contains("no active obligations remain after active_modes="), "{compile_err:#}");

    // 4. Flipping positive/negative prompt index partitions across explicit `PipeSlotObligationSpec`
    // fixtures produces distinct compiled `OrientTrunk` gates & down-projections that both satisfy bisimulation:
    let rows = vec![
        vec![2.0, 2.5, -1.2, -0.8, 0.1, 0.0, 0.0, 0.0],
        vec![2.0, 2.5, -1.2, -0.8, -0.1, 0.0, 0.0, 0.0],
        vec![2.0, -1.2, 2.5, -0.8, 0.1, 0.0, 0.0, 0.0],
        vec![2.0, -1.2, 2.5, -0.8, -0.1, 0.0, 0.0, 0.0],
        vec![2.0, -1.3, -1.3, 1.8, -0.2, 0.0, 0.0, 0.0],
        vec![2.0, -1.3, -1.3, 1.6, -0.3, 0.0, 0.0, 0.0],
    ];
    let residuals: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| r.iter().map(|&v| v * 4.0).collect())
        .collect();
    let make_partition_spec = |read_pos: Vec<usize>, res_pos: Vec<usize>| {
        serde_json::json!({
            "status": "activations",
            "activations": { "22": rows },
            "residuals": { "22": residuals },
            "obligations": [
                PipeSlotObligationSpec {
                    organ: None,
                    readout_contrast: None,
                    obligation_id: "orient_read".to_string(),
                    mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
                    expected_mode: Some(Mode::Read),
                    layer: portia_core::LayerIndex::new(22),
                    slots: SlotRange::pair(0),
                    positive_prompt_indices: read_pos.clone(),
                    negative_prompt_indices: res_pos.clone(),
                    background_prompt_indices: vec![4, 5],
                    v_target: canonical_mode_readout_vector(Mode::Read, rows[0].len()).unwrap(),
                    theta_rad: 0.65,
                    gate_target: 3.4,
                    gate_neg_target: -8.0,
                },
                PipeSlotObligationSpec {
                    organ: None,
                    readout_contrast: None,
                    obligation_id: "orient_result".to_string(),
                    mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
                    expected_mode: Some(Mode::Result),
                    layer: portia_core::LayerIndex::new(22),
                    slots: SlotRange::pair(1),
                    positive_prompt_indices: res_pos,
                    negative_prompt_indices: read_pos,
                    background_prompt_indices: vec![4, 5],
                    v_target: canonical_mode_readout_vector(Mode::Result, rows[0].len()).unwrap(),
                    theta_rad: 0.65,
                    gate_target: 3.4,
                    gate_neg_target: -8.0,
                }
            ]
        })
    };

    let in_a = tempfile::NamedTempFile::new().unwrap();
    let in_b = tempfile::NamedTempFile::new().unwrap();

    std::fs::write(
        in_a.path(),
        serde_json::to_string_pretty(&make_partition_spec(vec![0, 1], vec![2, 3])).unwrap(),
    )
    .unwrap();
    std::fs::write(
        in_b.path(),
        serde_json::to_string_pretty(&make_partition_spec(vec![2, 3], vec![0, 1])).unwrap(),
    )
    .unwrap();

    let (cart_a, prov_a) = realize_native_leaves(
        in_a.path(),
        CompileSessionMutability::ReadOnly,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        CompileCartridgeInputSpec::reject_embedded_plan,
    )
        .unwrap();
    let (cart_b, prov_b) = realize_native_leaves(
        in_b.path(),
        CompileSessionMutability::ReadOnly,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        CompileCartridgeInputSpec::reject_embedded_plan,
    )
        .unwrap();
    assert!(prov_a.bisim.bisimulation_holds());
    assert!(prov_b.bisim.bisimulation_holds());

    let orient_key = portia_core::WireBankKey(CartridgeBank::OrientTrunk);
    assert_ne!(
        cart_a.banks[&orient_key][&LayerIndex::new(22)][0].w_gate,
        cart_b.banks[&orient_key][&LayerIndex::new(22)][0].w_gate
    );
    assert_ne!(
        cart_a.banks[&orient_key][&LayerIndex::new(22)][0].w_down,
        cart_b.banks[&orient_key][&LayerIndex::new(22)][0].w_down
    );
}
