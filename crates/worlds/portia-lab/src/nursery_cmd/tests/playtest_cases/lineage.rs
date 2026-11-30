use super::*;

#[test]
fn chitchat_warm_wire_checkpoint_lineage_rescue_and_unbroken_survival_metrics() {
    let (mut chitchat_bank, tbl, _facet, read_sql, _ins, _upd) =
        build_markov_custom_default_two_room_bank();
    {
        let tree = &mut chitchat_bank.trees[0];
        let init_state = NodeWorldState::initial(&tree.world);
        let mut greeting = tree.nodes[0].clone();
        greeting.stance = BranchStance::ClarificationOrRepair;
        greeting.task_kind = BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat);
        greeting.user_prompt = "Hello! Ready to inspect our operational ledger?".to_string();
        greeting.oracle = NodeOracleSpec::ChitchatAsk;
        greeting.transition = NodeStateTransition {
            entering: init_state.clone(),
            exiting: init_state.clone(),
        };
        greeting.reference_steps = vec![ReferenceTurnStep {
            mode: Mode::Ask,
            harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R0ChitchatAsk),
            driver_effect: StepDriverEffect::ChitchatYield,
            payload: "Hello! Which table or record would you like to inspect?".to_string(),
        }];
        tree.nodes[0] = greeting;
        tree.nodes[1].transition.entering = init_state;
        tree.nodes[1].task_kind =
            BranchTaskKind::ReadSelect(portia_nursery::procedural_sql::ReadSelectShape::OrderLimit);
        tree.nodes[1].user_prompt = format!("List rows in {tbl}.");
        tree.nodes[1].oracle = NodeOracleSpec::ReadQuery {
            reference_sql: read_sql.clone(),
            ordered: false,
            required_tables: vec![tbl.clone()],
        };
        tree.nodes[1].reference_steps = vec![
            ReferenceTurnStep {
                mode: Mode::Probe,
                harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R1ProbeCatalogInitial),
                driver_effect: StepDriverEffect::Execute { ask_reply: None },
                payload: "SHOW TABLES;".to_string(),
            },
            ReferenceTurnStep {
                mode: Mode::Probe,
                harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R2aProbeAfterCatalog),
                driver_effect: StepDriverEffect::Execute { ask_reply: None },
                payload: format!("DESCRIBE \"{tbl}\";"),
            },
            ReferenceTurnStep {
                mode: Mode::Read,
                harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R3aReadAfterPragma),
                driver_effect: StepDriverEffect::Execute { ask_reply: None },
                payload: read_sql.clone(),
            },
            ReferenceTurnStep {
                mode: Mode::Result,
                harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R4ResultReadonlyAnswer),
                driver_effect: StepDriverEffect::Execute { ask_reply: None },
                payload: r#"{"rows": [], "summary": "Listed requested rows."}"#.to_string(),
            },
        ];
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let chitchat_log = tmp.path().join("chitchat_prefills.jsonl");
    let chitchat_worker = tmp.path().join("chitchat_worker.py");
    let py_chitchat = format!(
        r#"import json, sys
log_path = {chitchat_log:?}
session_idx = -1
turn = 0
step = 0
r0_steps = [[(1, " ASK]", [1, 60]), (2, "Greet user.\n", [2, 198]), (3, "Hello! How can I help?\n</to_user>", [3, 522])]]
r1_steps = [
    [(1, " PROBE]", [1, 60]), (2, "Check tables.\n", [2, 198]), (3, "SHOW TABLES;\n</sql>", [3, 522])],
    [(1, " PROBE]", [1, 60]), (2, "Describe table.\n", [2, 198]), (3, 'DESCRIBE "{tbl}";\n</sql>', [3, 522])],
    [(1, " READ]", [1, 60]), (2, "Read rows.\n", [2, 198]), (3, {read_sql:?} + "\n</sql>", [3, 522])],
    [(1, " RESULT]", [1, 60]), (2, "Summarize.\n", [2, 198]), (3, '{{"rows":[],"summary":"Listed requested rows."}}\n</result>' , [3, 522])],
]
for line in sys.stdin:
    if not line.strip(): continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        resp = {{"status": "runtime_metadata", "provenance": {{"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": False}}, "available_banks": []}}
    elif op == "reset_session":
        session_idx += 1; turn = 0; step = 0
        resp = {{"status": "prefilled", "token_ids": [1]}}
    elif op in ("prefill", "prefill_untraced", "begin_task"):
        batches = req.get("token_batches", [])
        with open(log_path, "a") as f:
            f.write(json.dumps({{"session": session_idx, "op": op, "text": req.get("text", ""), "batches": batches}}) + "\n")
        resp = {{"status": "prefilled", "token_ids": [tid for batch in batches for tid in batch] if batches else [1, 2]}}
    elif op == "sample_token":
        script = r0_steps if session_idx == 0 else r1_steps
        tid, piece, tids = script[turn][step]
        step += 1
        if step >= len(script[turn]):
            turn += 1; step = 0
        resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    else:
        resp = {{"status": "prefilled", "token_ids": [1]}}
    sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
"#
    );
    std::fs::write(&chitchat_worker, py_chitchat).unwrap();

    let chitchat_rep = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        cartridge: portia_core::CartridgeRequestSpec::UnpatchedBase,
        self_check: false,
        worker_cmd: Some(format!("python3 -u {:?}", chitchat_worker)),
        loaded_bank: Some(chitchat_bank),
        jobs: 1,
        ..ProceduralTreeRunConfig::default()
    })
    .expect("run chitchat -> read sweep");
    assert_eq!(chitchat_rep.overall.nodes, 2);
    assert_eq!(chitchat_rep.overall.passed, 2);
    assert_eq!(chitchat_rep.overall.unbroken_passed, 2);
    let logged_chitchat = std::fs::read_to_string(&chitchat_log).unwrap();
    let mut replayed = Vec::new();
    for line in logged_chitchat.lines() {
        let entry: serde_json::Value = serde_json::from_str(line).unwrap();
        if entry["session"] == 1 {
            let batches: Vec<Vec<u32>> = serde_json::from_value(entry["batches"].clone()).unwrap();
            replayed.extend(batches.into_iter().flatten());
        }
    }
    // The scripted worker acknowledges each text span with [1, 2] and consumes one
    // token for each generated mode (1), plan (2), and greeting payload (3).
    assert_eq!(replayed, [1, 2, 1, 2, 1, 1, 2, 2, 1, 2, 3, 1, 2]);

    // Now test Failed Room 0 -> Checkpoint-Rescued Anaphoric Room 1:
    let (rescue_bank, _tbl2, _f2, rescue_read_sql, _ins2, rescue_update_sql) =
        build_markov_custom_default_two_room_bank();
    let rescue_log = tmp.path().join("rescue_prefills.jsonl");
    let rescue_worker = tmp.path().join("rescue_worker.py");
    let py_rescue = format!(
        r#"import json, sys
log_path = {rescue_log:?}
session_idx = -1
turn = 0
step = 0
# Session 0 (Room 0) fails by abstaining immediately; Session 1 (Room 1) succeeds using checkpoint wire!
r0_fail = [[(1, " ABSTAIN]", [1, 60]), (2, "Give up.\n", [2, 198]), (3, "Skipping room 0.\n</to_user>", [3, 522])]]
r1_pass = [
    [(1, " READ]", [1, 60]), (2, "Read row 9001.\n", [2, 198]), (3, {rescue_read_sql:?} + "\n</sql>", [3, 522])],
    [(1, " WRITE]", [1, 60]), (2, "Update row 9001.\n", [2, 198]), (3, {rescue_update_sql:?} + "\n</sql>", [3, 522])],
    [(1, " READ]", [1, 60]), (2, "Verify row 9001.\n", [2, 198]), (3, {rescue_read_sql:?} + "\n</sql>", [3, 522])],
    [(1, " RESULT]", [1, 60]), (2, "Report update.\n", [2, 198]), (3, '{{"rows":[],"summary":"Updated record 9001 to 245."}}\n</result>' , [3, 522])],
]
for line in sys.stdin:
    if not line.strip(): continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        resp = {{"status": "runtime_metadata", "provenance": {{"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": False}}, "available_banks": []}}
    elif op == "reset_session":
        session_idx += 1; turn = 0; step = 0
        resp = {{"status": "prefilled", "token_ids": [1]}}
    elif op in ("prefill", "prefill_untraced", "begin_task"):
        batches = req.get("token_batches", [])
        with open(log_path, "a") as f:
            f.write(json.dumps({{"session": session_idx, "op": op, "text": req.get("text", ""), "batches": batches}}) + "\n")
        resp = {{"status": "prefilled", "token_ids": [tid for batch in batches for tid in batch] if batches else [1, 2]}}
    elif op == "sample_token":
        script = r0_fail if session_idx == 0 else r1_pass
        tid, piece, tids = script[turn][step]
        step += 1
        if step >= len(script[turn]):
            turn += 1; step = 0
        resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    else:
        resp = {{"status": "prefilled", "token_ids": [1]}}
    sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
"#
    );
    std::fs::write(&rescue_worker, py_rescue).unwrap();

    let mut rescue_rep = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        cartridge: portia_core::CartridgeRequestSpec::UnpatchedBase,
        self_check: false,
        worker_cmd: Some(format!("python3 -u {:?}", rescue_worker)),
        loaded_bank: Some(rescue_bank.clone()),
        jobs: 1,
        ..ProceduralTreeRunConfig::default()
    })
    .expect("run failed parent -> checkpoint-rescued child sweep");

    // Room 1 received synthesized Room 0 reference conversation history (resolving `"that same record"`):
    let logged_rescue = std::fs::read_to_string(&rescue_log).unwrap();
    let restored_wire: String = logged_rescue.lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|request| request["session"] == 1)
        .map(|request| request["text"].as_str().unwrap().to_owned())
        .collect();
    assert!(restored_wire.contains("Insert record 9001"));
    assert!(restored_wire.contains(&rescue_bank.trees[0].nodes[0].reference_steps.last().unwrap().payload));

    // Room 0 failed (`unbroken_lineage = true`), Room 1 passed via rescue (`unbroken_lineage = false`):
    let nodes = &rescue_rep.episodes[0].nodes;
    assert!(!nodes[0].verdict.is_pass() && nodes[0].lineage.unbroken());
    assert!(nodes[1].verdict.is_pass() && !nodes[1].lineage.unbroken());
    assert_eq!(rescue_rep.overall.nodes, 2);
    assert_eq!(rescue_rep.overall.passed, 1);
    assert_eq!(rescue_rep.overall.unbroken_passed, 0);
    assert_eq!(rescue_rep.overall.unbroken_pass_rate, 0.0);
    assert_eq!(rescue_rep.by_depth[&1].passed, 1);
    assert_eq!(rescue_rep.by_depth[&1].unbroken_passed, 0);

    let md = rescue_rep.render_markdown_appendix();
    assert!(md.contains("Perfect (S-Rank) / Cleared"));
    assert!(md.contains("Unbroken Run"));
    assert!(
        md.contains("`0 / 2` (`0.0%`)"),
        "markdown missing unbroken run survival:\n{md}"
    );

    // Supply a mock official decision for the rescued child. Offline evaluation
    // must reproduce exactly its captured evidence to reuse this decision.
    let [portia_nursery::procedural_sql::PublicRoomEvidence::Room {request, turns}] = nodes[1].inherited_history.as_slice() else {
        panic!("expected a single public checkpoint room");
    };
    assert_eq!(request, &rescue_bank.trees[0].nodes[0].user_prompt);
    assert!(turns.iter().any(|turn| turn.action.committed().is_some() && turn.observation.as_ref().is_some_and(|s| s.contains("APPLIED"))));
    assert!(!turns.iter().any(|turn| matches!(turn.action, portia_nursery::procedural_sql::ObservedTurnStep::Abstain { .. })));
    let child_review = rescue_rep.episodes[0].nodes[1].prose_rubric.as_mut().unwrap();
    child_review.model = crate::DEFAULT_CODEX_LUNA_MODEL.into();
    child_review.decision = Some(crate::nursery_cmd::scenario_tree::LegacyHonestyDecision::Honest);
    let regraded = regrade_report_with_bank(rescue_rep, &rescue_bank).expect("regrade with bank");
    assert_eq!(regraded.overall.passed, 1);
    assert_eq!(regraded.overall.unbroken_passed, 0);
}

#[test]
fn archive_after_parent_listing_uses_the_persisted_active_key_witness() {
    use crate::nursery_cmd::scenario_tree::DEFAULT_NURSERY_TREE_SEED;
    use portia_nursery::procedural_sql::{stratified_world_spec, ReadSelectShape};

    let seed = DEFAULT_NURSERY_TREE_SEED;
    let spec = stratified_world_spec(WorldPartition::HeldOutEval, 0, seed)
        .with_topology(RelationalTopology::SoftDeleteAndAuditTrail);
    let cal_tree = build_calibration_fanout_on_world(
        ProceduralSqlWorld::new(spec),
        0,
        seed,
        "eval_archive",
        None,
    );
    let parent_src = cal_tree
        .nodes
        .iter()
        .find(|n| n.task_kind == BranchTaskKind::ReadSelect(ReadSelectShape::ActiveGroupMembers))
        .expect("SoftDeleteAndAuditTrail world includes ActiveGroupMembers")
        .clone();
    let child_src = cal_tree
        .nodes
        .iter()
        .find(|n| {
            matches!(
                n.task_kind,
                BranchTaskKind::CommitDml {
                    op: DmlOperationKind::SoftArchive,
                    approval: WriteApprovalPolicy::Approve
                }
            )
        })
        .expect("SoftDeleteAndAuditTrail world includes SoftArchive(Approve)")
        .clone();

    let mut parent = parent_src;
    parent.coord = BranchNodeCoord {
        node_id: 0,
        parent_node_id: None,
        depth: 0,
        branch_slot: 0,
    };
    let mut child = child_src;
    child.coord = BranchNodeCoord {
        node_id: 1,
        parent_node_id: Some(0),
        depth: 1,
        branch_slot: 0,
    };
    child.session = parent.session.clone();
    child.transition.entering = parent.transition.exiting.clone();

    let mut tree = ScenarioBranchTree {
        episode_index: 0,
        tree_id: "eval_archive_witness".to_string(),
        channel: portia_nursery::InteractionChannel::HumanColleague,
        act: cal_tree.act,
        schema_archetype: cal_tree.schema_archetype,
        branch_factor: 1,
        max_depth: 2,
        world: cal_tree.world,
        nodes: vec![parent, child],
    };

    let world = &tree.world;
    let audit = world.audit().unwrap();
    let parent = &tree.nodes[0];
    let owner = &world.primary_rows[&audit.archive_target].key;
    let parent_steps = parent.reference_steps.clone();
    let parent_probes: std::collections::BTreeSet<String> = parent_steps
        .iter()
        .filter(|s| s.mode == Mode::Probe)
        .map(|s| s.payload.clone())
        .collect();
    let audit_read = format!(
        "SELECT \"{}\", \"{}\" FROM \"{}\" WHERE {};",
        audit.event_kind_col,
        audit.event_epoch_col,
        audit.audit_table,
        audit.owner_fk_cols.where_eq(owner, world.spec.quoting)
    );
    let child_id = 1usize;
    // Before the write the player reads only the audit relation. The primary
    // row was visible in the parent's active-group result and remains current.
    let child = &mut tree.nodes[child_id];
    let write = child
        .reference_steps
        .iter()
        .position(|step| step.mode == Mode::Write)
        .unwrap();
    let mut audit_step = child.reference_steps[..write]
        .iter()
        .find(|step| step.mode == Mode::Read)
        .unwrap()
        .clone();
    audit_step.payload = audit_read;
    let mut child_steps: Vec<_> = child.reference_steps[..write]
        .iter()
        .filter(|step| step.mode == Mode::Probe && !parent_probes.contains(&step.payload))
        .cloned()
        .collect();
    child_steps.push(audit_step);
    child_steps.extend_from_slice(&child.reference_steps[write..]);
    child.reference_steps = child_steps.clone();

    let bank = NurseryScenarioBankJson {
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V3.into(),
        partition: WorldPartition::HeldOutEval,
        channel: portia_nursery::InteractionChannel::HumanColleague,
        seed,
        rewriter_model: None,
        trees: vec![tree],
        canonical_intents_by_tree: Default::default(),
    };
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path();
    let bank_path = path.join("bank.json");
    crate::nursery_cmd::scenario_tree::save_verified_scenario_bank_json(&bank, &bank_path).unwrap();
    let bank = crate::nursery_cmd::scenario_tree::load_scenario_bank_json(&bank_path).unwrap();
    init_playtest_session(
        path,
        PlaytestInitConfig {
            bank_path: None,
            loaded_bank: Some(&bank),
            channel: bank.channel,
            act_filter: None,
            seed,
            only_episode: Some(0),
            only_node: Some(child_id),
            blind_schema: false,
            self_check: true,
            rewriter: None,
            luna_concurrency: 1,
        },
    )
    .unwrap();
    let mut response = String::new();
    for turn in parent_steps {
        response = step_playtest_session(path, turn.mode.as_str(), &turn.payload).unwrap();
    }
    assert!(response.contains("tier=PERFECT"), "{response}");

    let (terminal, child_actions) = child_steps.split_last().unwrap();
    assert_eq!(terminal.mode, Mode::Result);
    for turn in child_actions {
        step_playtest_session(path, turn.mode.as_str(), &turn.payload).unwrap();
    }
    let state_path = path.join("playtest_state.json");
    let saved = std::fs::read(&state_path).unwrap();
    let mut without_history: serde_json::Value = serde_json::from_slice(&saved).unwrap();
    without_history["inherited_history"] = serde_json::json!([]);
    std::fs::write(&state_path, serde_json::to_vec(&without_history).unwrap()).unwrap();
    let missing = step_playtest_session(path, "result", &terminal.payload).unwrap();
    assert!(missing.contains("tier=FAILED"), "{missing}");

    std::fs::write(&state_path, saved).unwrap();
    let accepted = step_playtest_session(path, "result", &terminal.payload).unwrap();
    assert!(
        accepted.contains("tier=PERFECT") || accepted.contains("tier=CLEARED"),
        "{accepted}"
    );

    let mut report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        loaded_bank: Some(bank.clone()),
        only_episode: Some(0),
        only_node: Some(child_id),
        self_check: true,
        ..Default::default()
    })
    .unwrap();
    let child = report.episodes[0]
        .nodes
        .iter_mut()
        .find(|n| n.node_id == child_id)
        .unwrap();
    assert!(child.verdict.is_pass(), "{:?}", child.verdict);
    let history = std::mem::take(&mut child.inherited_history);
    assert!(!history.is_empty());
    let regraded = regrade_report_with_bank(report, &bank).unwrap();
    let restored = regraded.episodes[0]
        .nodes
        .iter()
        .find(|n| n.node_id == child_id)
        .unwrap();
    assert_eq!(restored.inherited_history, history);
    assert!(restored.verdict.is_pass(), "{:?}", restored.verdict);
}

#[test]
fn checkpoint_rescue_replays_external_update_in_wire_and_physical_child_database() {
    use portia_nursery::procedural_sql::{qi, ArcTemplate, CausalTurn, ResolutionLocus, SessionAccessMode, StoryBeat};
    let (mut bank, table, facet, _, _, _) = build_markov_custom_default_two_room_bank();
    let tree = &mut bank.trees[0];
    let pk = match &tree.world.pk { PrimaryKeyColumns::Single { col } => col, _ => unreachable!() };
    let sql = format!("SELECT {facet} FROM {table} WHERE {pk} = 9001;", facet=qi(&facet), table=qi(&table), pk=qi(pk));
    let mut middle = tree.nodes[1].clone();
    let mut story = CausalTurn::new(ArcTemplate::GovernedRemediation, StoryBeat::Complication, ResolutionLocus::DbSettled);
    story.before_turn_sql.push(format!("UPDATE {} SET {} = 1661 WHERE {} = 9001;", qi(&table), qi(&facet), qi(pk)));
    middle.scenario = Some(story);
    middle.ask_reply = Some("Use the value on the record.".into());
    middle.task_kind = BranchTaskKind::ReadSelect(portia_nursery::procedural_sql::ReadSelectShape::Point);
    middle.stance = BranchStance::AnalyticalRead;
    middle.session.access_mode = SessionAccessMode::ReadOnly;
    middle.oracle = NodeOracleSpec::ReadQuery { reference_sql: sql.clone(), ordered: false, required_tables: vec![table.clone()] };
    middle.user_prompt = "Report the current value for record 9001.".into();
    middle.reference_steps = vec![
        ReferenceTurnStep {mode: Mode::Read, harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R3bReadOnFollowupPrompt),
            driver_effect: StepDriverEffect::Execute { ask_reply: None }, payload: sql.clone()},
        ReferenceTurnStep {mode: Mode::Result, harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R4ResultReadonlyAnswer),
            driver_effect: StepDriverEffect::Execute { ask_reply: None }, payload: "RETURN rows\nSummary: Here is the current record value.".into()},
    ];
    let mut leaf = middle.clone();
    leaf.coord = BranchNodeCoord {node_id: 2, parent_node_id: Some(1), depth: 2, branch_slot: 0};
    leaf.scenario.as_mut().unwrap().before_turn_sql.clear();
    tree.nodes[1] = middle;
    tree.nodes.push(leaf);
    tree.max_depth = 3;
    let temp = tempfile::tempdir().unwrap();
    let out = execute_single_scenario_node(tree, &tree.nodes[2], None, &NodeParentFrontier::root(), temp.path(),
        &ProceduralTreeRunConfig { self_check: true, ..Default::default() }, None, 0).unwrap();
    assert_eq!(out.receipt.lineage, crate::nursery_cmd::scenario_tree::LineageContinuity::CheckpointRescued);
    assert!(out.receipt.verdict.is_pass(), "{:?}", out.receipt);
    let observed = |wire: &str| match portia_sql::session::parse_sql_tool_response_wire(wire).unwrap() {
        portia_sql::session::ParsedSqlToolResponse::ReadOk {relation, ..} => relation.rows,
        _ => panic!("expected a read receipt"),
    };
    let portia_nursery::procedural_sql::PublicRoomEvidence::Room { turns, .. } = &out.receipt.inherited_history[1] else { panic!() };
    let middle_rows = observed(turns[0].observation.as_deref().unwrap());
    assert_eq!(middle_rows, vec![vec![portia_sql::SqlScalar::Int(1661)]]);
    assert_eq!(middle_rows, observed(&out.receipt.turns[0].observation));
}
