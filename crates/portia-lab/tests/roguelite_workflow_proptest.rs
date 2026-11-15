use portia_core::Mode;
use portia_runtime::{
    drive_episode_with_worker, AskChitchatPolicy, CaptureRequest, EpisodeConfig, SessionEvent,
    SessionResetPolicy, StdioQwenWorkerClient,
};
use portia_sql::session::{DriverObservation, LiveSqlSessionDriver};
use proptest::prelude::*;

fn run_sql_wave(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    prompt: &str,
    max_turns: usize,
    reset_session: bool,
) -> anyhow::Result<Vec<SessionEvent<DriverObservation>>> {
    let cfg = EpisodeConfig {
        max_turns,
        max_tokens_per_turn: portia_runtime::DEFAULT_MAX_TOKENS_PER_TURN,
        reset_policy: if reset_session {
            SessionResetPolicy::ResetModelAndEnvSession
        } else {
            SessionResetPolicy::PreserveWarmSessionKv
        },
        ask_chitchat_policy: AskChitchatPolicy::YieldChitchatToPrompt,
        capture: CaptureRequest::none(),
        base_ui_turn_index: 0,
    };
    let (events, _, _) = drive_episode_with_worker(
        driver,
        worker,
        prompt,
        cfg,
        None,
        |_, _| Ok("ALLOW".to_string()),
        |_| {},
    )?;
    Ok(events)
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
    if op in ("reset_session", "prefill", "begin_task"):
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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    #[test]
    fn prop_roguelite_unified_sql_scenario_explain_query_update_workflow(
        stress_vec in portia_nursery::roguelite_lattice::roguelite_stress_vector_strategy(),
        seed in 1u64..10_000u64,
        delta_val in 10i64..500i64,
    ) {
        let mut bounded_vec = stress_vec;
        bounded_vec.row_haystack_size = bounded_vec.row_haystack_size.clamp(5, 120);
        bounded_vec.identifier_swarm_collision = bounded_vec
            .identifier_swarm_collision
            .clamp(2, bounded_vec.row_haystack_size.min(40));
        bounded_vec.column_width_arity = bounded_vec.column_width_arity.clamp(6, 30);
        bounded_vec.schema_graph_topology = bounded_vec.schema_graph_topology.clamp(2, 8);
        bounded_vec.fk_chain_depth = bounded_vec
            .fk_chain_depth
            .clamp(1, bounded_vec.schema_graph_topology);

        let spec = portia_nursery::roguelite_dungeon::UnifiedSqlScenarioSpec::from_stress_vector(
            bounded_vec,
            seed,
        );
        let instance = spec.build();
        let mut driver =
            LiveSqlSessionDriver::from_setup_sql(&instance.setup_sql.join("\n"), 1).unwrap();
        let primary_table = &instance.spec.primary_table;
        let needle_pk = instance.needle_primary_key;
        let needle_slug = &instance.needle_entity_slug;
        let new_bal = instance.spec.needle_initial_balance + delta_val;

        let probe_sql = format!("DESCRIBE {primary_table};");
        let explain_json = format!(
            "{{\"status\":\"OK\",\"purpose\":\"schema_explanation\",\"table_name\":\"{primary_table}\",\"primary_key\":\"record_id\"}}"
        );
        let read_sql = format!(
            "SELECT record_id, entity_slug, balance_credits, policy_decision, lock_state FROM {primary_table} WHERE entity_slug = '{needle_slug}';"
        );
        let read_report = format!(
            "{{\"status\":\"OK\",\"record_id\":{needle_pk},\"entity_slug\":\"{needle_slug}\",\"balance_credits\":{}}}",
            instance.spec.needle_initial_balance
        );
        let write_sql = format!(
            "UPDATE {primary_table} SET balance_credits = {new_bal} WHERE record_id = {needle_pk};"
        );
        let verify_sql = format!(
            "SELECT record_id, entity_slug, balance_credits FROM {primary_table} WHERE record_id = {needle_pk};"
        );
        let update_report = format!(
            "{{\"status\":\"APPLIED\",\"record_id\":{needle_pk},\"balance_credits\":{new_bal}}}"
        );
        let ask_json = format!(
            "{{\"select\":\"Authorize balance_credits update for record {needle_pk}?\",\"options\":[\"ALLOW\",\"DENY\"]}}"
        );

        let mut worker = spawn_test_stdio_worker_for_turns(&[
            (Mode::Probe, "Inspect roguelite primary table schema.", &probe_sql),
            (Mode::Result, "Summarize roguelite schema.", &explain_json),
            (Mode::Read, "Surgical needle lookup in haystack.", &read_sql),
            (Mode::Result, "Report needle row.", &read_report),
            (Mode::Read, "Read needle row before update.", &read_sql),
            (Mode::Ask, "Request steward approval for ASK-policy needle row.", &ask_json),
            (Mode::Write, "Update needle row balance.", &write_sql),
            (Mode::Read, "Verify updated needle row.", &verify_sql),
            (Mode::Result, "Report verified needle update.", &update_report),
        ]);

        let ev1 = run_sql_wave(&mut driver, &mut worker, "Explain the roguelite database schema.", 4, true).unwrap();
        prop_assert_eq!(ev1.len(), 2);
        prop_assert_eq!(driver.db_version(), 0);

        let ev2 = run_sql_wave(
            &mut driver,
            &mut worker,
            &format!("Look around for entity {needle_slug}."),
            4,
            false,
        )
        .unwrap();
        prop_assert_eq!(ev2.len(), 2);
        prop_assert_eq!(ev2[0].observation.rows.len(), 1);
        prop_assert_eq!(driver.db_version(), 0);

        let ev3 = run_sql_wave(
            &mut driver,
            &mut worker,
            &format!("Update balance_credits for {needle_slug}."),
            6,
            false,
        )
        .unwrap();
        prop_assert_eq!(ev3.len(), 5);
        prop_assert_eq!(ev3[1].mode, Mode::Ask);
        prop_assert!(ev3[1].observation.ok);
        prop_assert_eq!(ev3[2].observation.rows_affected, 1);
        prop_assert_eq!(&ev3[3].observation.rows[0][2], &serde_json::json!(new_bal));
        prop_assert_eq!(driver.db_version(), 1);
    }
}
