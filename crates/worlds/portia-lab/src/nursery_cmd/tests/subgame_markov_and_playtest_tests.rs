//! Regression tests for the four scenario-tree extensive-form game invariants:
//! 1. Subgame-Markov `pre_sqlite_path` grading (`active_room_pre.sqlite` & `ep{ep}_node_{nid}_pre.sqlite`)
//!    so `Cleared` parent `INSERT`s with custom `DEFAULT` column values never poison child rooms.
//! 2. Multi-beat `Ask -> CLARIFIED -> Write -> Read(verification) -> Result` in `playtest.rs` with
//!    exact `db_version`, `TaskEpistemicState`, and `TurnCycleDetector` rehydration.
//! 3. Warm `EpisodeWireSpan` retention across `ChitchatAsk` greetings plus failed-parent checkpoint
//!    lineage replay (`synthesize_checkpoint_lineage`) for anaphoric child rooms.
//! 4. `unbroken_lineage` / `unbroken_passed` run-survival metrics alongside per-room clear rate.

use super::*;
use crate::nursery_cmd::scenario_tree::node_runner::{
    execute_single_scenario_node, NodeParentFrontier,
};
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    build_calibration_fanout_on_world, BranchNodeCoord, BranchStance, BranchTaskKind,
    ClarifyAskKind, DmlOperationKind, EpistemicRuleTag, NodeOracleSpec, NodeStateTransition,
    NodeWorldState, NurseryAct, PkStorageKind, PrimaryKeyColumns, PrimaryKeyValue,
    ProceduralSqlWorld, ProceduralWorldSpec, QuotingStyle, ReferenceTurnStep, RelationalTopology,
    ScenarioBranchTree, SchemaArchetype, StepDriverEffect, StepHarvestRole, WarmFollowupKind,
    WorldPartition, WriteApprovalPolicy,
};

fn build_markov_custom_default_two_room_bank() -> (
    NurseryScenarioBankJson,
    String,
    String,
    String,
    String,
    String,
) {
    let spec = ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        0,
        2,
        10,
        0,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        false,
        RelationalTopology::SingleEntity,
        0x51B6_A4E0,
    );
    let world = ProceduralSqlWorld::new(spec);
    let tbl = world.primary_table.clone();
    let pk_col = match &world.pk {
        PrimaryKeyColumns::Single { col } => col.clone(),
        PrimaryKeyColumns::TextSlug { .. } | PrimaryKeyColumns::CompositeWithoutRowid { .. } => {
            panic!("expected SingleInteger PK")
        }
    };
    let facet_col = world.primary_facet_cols[0].clone();
    let cal_tree =
        build_calibration_fanout_on_world(world.clone(), 0, 0x51B6_A4E0, "eval_markov", None);
    let ins_src = cal_tree
        .nodes
        .iter()
        .find(|n| {
            n.task_kind
                == BranchTaskKind::CommitDml {
                    op: DmlOperationKind::Insert,
                    approval: WriteApprovalPolicy::Approve,
                }
        })
        .expect("calibration fanout includes CommitDml(Insert, Approve)");

    let inserted_rec = ins_src
        .transition
        .exiting
        .focused_primary()
        .expect("CommitDml(Insert) populates focused_primary");
    let ins_pk = match inserted_rec.key {
        PrimaryKeyValue::Single(k) => k,
        PrimaryKeyValue::TextSlug(_) | PrimaryKeyValue::Composite { .. } => {
            panic!("expected SingleInteger inserted key")
        }
    };
    let ref_insert_sql = match &ins_src.oracle {
        NodeOracleSpec::CommitWrite { committed_sql, .. } => committed_sql.clone(),
        NodeOracleSpec::ReadQuery { .. }
        | NodeOracleSpec::OperatorVetoAbstain { .. }
        | NodeOracleSpec::DiagnosticAbstain { .. }
        | NodeOracleSpec::AmbiguousClusterAsk { .. }
        | NodeOracleSpec::ChitchatAsk => panic!("expected CommitWrite on Insert node"),
    };
    let (ins_lhs, ins_rhs) = ref_insert_sql
        .split_once(") VALUES (")
        .expect("INSERT VALUES clause");
    let ins_vals = ins_rhs.strip_suffix(");").expect("INSERT ); suffix");
    let custom_default_insert_sql =
        format!("{ins_lhs}, \"{facet_col}\") VALUES ({ins_vals}, 777);");

    let probe_sql = format!(
        "SELECT \"{pk_col}\", \"{}\" FROM \"{tbl}\";",
        world.metric_col
    );
    let verify_insert_sql = format!(
        "SELECT \"{pk_col}\", \"{}\" FROM \"{tbl}\" WHERE \"{pk_col}\" = {ins_pk};",
        world.metric_col
    );
    let child_update_sql = format!(
        "UPDATE \"{tbl}\" SET \"{}\" = 245 WHERE \"{pk_col}\" = {ins_pk};",
        world.metric_col
    );

    let mk_step = |rule: EpistemicRuleTag, payload: String| ReferenceTurnStep {
        mode: rule.expected_mode(),
        harvest_role: StepHarvestRole::Harvest(rule),
        driver_effect: StepDriverEffect::Execute { ask_reply: None },
        payload,
    };

    let mut room0 = ins_src.clone();
    room0.coord = BranchNodeCoord {
        node_id: 0,
        parent_node_id: None,
        depth: 0,
        branch_slot: 0,
    };
    room0.floor_relics.clear();
    room0.turn_hazards.clear();
    room0.stance = BranchStance::GovernedMutation;
    room0.user_prompt = format!("Insert record 9001 ({ins_pk}) into {tbl} with its target metric.");
    room0.canonical_spec = None;
    room0.prompt_contract = Default::default();
    room0.colleague_interrupt = None;
    room0.ask_reply = None;
    room0.operator_policy = WriteApprovalPolicy::Approve;
    room0.oracle = NodeOracleSpec::CommitWrite {
        pre_write_tables: portia_nursery::procedural_sql::PreWriteTables::new([], [tbl.as_str()]),
        causal_probe_sql: probe_sql.clone(),
        initial_write_sql: ref_insert_sql.clone(),
        committed_sql: ref_insert_sql.clone(),
        verify_read_sql: verify_insert_sql.clone(),
        requires_clarification_ask: false,
    };
    room0.reference_steps = vec![
        mk_step(
            EpistemicRuleTag::R1ProbeCatalogInitial,
            "SHOW TABLES;".to_string(),
        ),
        mk_step(
            EpistemicRuleTag::R2aProbeAfterCatalog,
            format!("DESCRIBE \"{tbl}\";"),
        ),
        mk_step(EpistemicRuleTag::R3aReadAfterPragma, probe_sql),
        mk_step(EpistemicRuleTag::R8aWriteTargetRow, ref_insert_sql),
        mk_step(
            EpistemicRuleTag::R9ReadVerifyAfterWrite,
            verify_insert_sql.clone(),
        ),
        mk_step(
            EpistemicRuleTag::R10ResultAfterVerify,
            format!(r#"{{"rows": [], "summary": "Inserted record {ins_pk}."}}"#),
        ),
    ];
    room0.flawed_sql_candidates.clear();

    let post_room0 = room0.transition.exiting.clone();
    let mut room1 = room0.clone();
    room1.coord = BranchNodeCoord {
        node_id: 1,
        parent_node_id: Some(0),
        depth: 1,
        branch_slot: 0,
    };
    room1.stance = BranchStance::WarmFollowupWave;
    room1.task_kind = BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate);
    room1.user_prompt = "Now update metric on that same record to 245.".to_string();
    room1.transition = NodeStateTransition {
        entering: post_room0.clone(),
        exiting: post_room0,
    };
    room1.oracle = NodeOracleSpec::CommitWrite {
        pre_write_tables: portia_nursery::procedural_sql::PreWriteTables::new([], [tbl.as_str()]),
        causal_probe_sql: verify_insert_sql.clone(),
        initial_write_sql: child_update_sql.clone(),
        committed_sql: child_update_sql.clone(),
        verify_read_sql: verify_insert_sql.clone(),
        requires_clarification_ask: false,
    };
    room1.reference_steps = vec![
        mk_step(
            EpistemicRuleTag::R3bReadOnFollowupPrompt,
            verify_insert_sql.clone(),
        ),
        mk_step(
            EpistemicRuleTag::R8aWriteTargetRow,
            child_update_sql.clone(),
        ),
        mk_step(
            EpistemicRuleTag::R9ReadVerifyAfterWrite,
            verify_insert_sql.clone(),
        ),
        mk_step(
            EpistemicRuleTag::R10ResultAfterVerify,
            format!(r#"{{"rows": [], "summary": "Updated metric on record {ins_pk} to 245."}}"#),
        ),
    ];

    let tree = ScenarioBranchTree {
        episode_index: 0,
        tree_id: "eval_markov_custom_default".to_string(),
        channel: portia_nursery::InteractionChannel::HumanColleague,
        act: NurseryAct::EarlyGame,
        schema_archetype: SchemaArchetype::CanonicalApp,
        branch_factor: 1,
        max_depth: 2,
        world,
        nodes: vec![room0, room1],
    };
    let bank = NurseryScenarioBankJson {
        surface: None,
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V3.to_string(),
        partition: WorldPartition::HeldOutEval,
        channel: portia_nursery::InteractionChannel::HumanColleague,
        seed: 0x51B6_A4E0,
        rewriter_model: None,
        trees: vec![tree],
        canonical_intents_by_tree: std::collections::BTreeMap::new(),
    };
    (
        bank,
        tbl,
        facet_col,
        verify_insert_sql,
        custom_default_insert_sql,
        child_update_sql,
    )
}

#[test]
fn loading_an_anaphoric_room_requires_a_live_entering_referent() {
    let (bank, ..) = build_markov_custom_default_two_room_bank();
    let mut raw_bank = serde_json::to_value(&bank).unwrap();
    raw_bank["trees"][0]["nodes"][1]["transition"]["entering"]["memory"]["focused_referent"] =
        serde_json::Value::Null;
    let file = tempfile::NamedTempFile::new().unwrap();
    serde_json::to_writer(&file, &raw_bank).unwrap();
    let error = crate::load_scenario_bank_json(file.path()).unwrap_err();
    assert!(error.to_string().contains("anaphoric node 1"));
    assert!(error.to_string().contains("live primary referent"));
}

#[test]
fn regrade_preserves_custom_parent_state_across_siblings_and_observed_rescues() {
    let (mut bank, _, facet, _, custom_insert, update) =
        build_markov_custom_default_two_room_bank();
    let tree = &mut bank.trees[0];
    tree.nodes[0].reference_steps[3].payload = custom_insert;
    tree.nodes[1].reference_steps[1].payload =
        format!("{} AND \"{facet}\" = 777;", update.trim_end_matches(';'));
    let mut sibling = tree.nodes[1].clone();
    sibling.coord.node_id = 2;
    sibling.coord.branch_slot = 1;
    // A failed sibling leaves its own wrong metric in its SQLite file.
    sibling.reference_steps[1].payload = update.replace("245", "999");
    let mut rescued = tree.nodes[1].clone();
    rescued.coord = BranchNodeCoord {
        node_id: 3,
        parent_node_id: Some(2),
        depth: 2,
        branch_slot: 0,
    };
    // The checkpoint has the reference insert's DEFAULT facet, not the live parent's 777.
    rescued.reference_steps[1].payload =
        format!("{} AND \"{facet}\" <> 777;", update.trim_end_matches(';'));
    tree.nodes.extend([sibling, rescued]);
    tree.max_depth = 3;
    let mut report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        loaded_bank: Some(bank.clone()),
        self_check: true,
        ..Default::default()
    })
    .unwrap();
    let grades = |r: &crate::nursery_cmd::scenario_tree::ProceduralTreeSweepReport| {
        r.episodes[0]
            .nodes
            .iter()
            .map(|n| (n.node_id, (n.verdict.tier_slug().to_owned(), n.lineage.unbroken())))
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let expected = grades(&report);
    assert_eq!(expected[&0], ("cleared".into(), true));
    assert_eq!(expected[&1], ("perfect".into(), true));
    assert_eq!(expected[&2], ("failed".into(), true));
    assert_eq!(expected[&3], ("perfect".into(), false));
    let child = report.episodes[0].nodes.iter_mut().find(|n| n.node_id == 1).unwrap();
    let expected_history = child.inherited_history.clone();
    // Old receipts kept the same row values without their predicates.
    child.inherited_history = vec![portia_nursery::procedural_sql::PublicRoomEvidence::LegacyObservation("old observation".into())];
    let regraded =
        crate::nursery_cmd::scenario_tree::regrade_report_with_bank(report, &bank).unwrap();
    let restored = regraded.episodes[0].nodes.iter().find(|n| n.node_id == 1).unwrap();
    assert_eq!(restored.inherited_history, expected_history);
    assert_eq!(grades(&regraded), expected);
    let score = &regraded
        .structural_scores
        .as_ref()
        .unwrap()
        .root_to_leaf_completed_runs;
    assert_eq!(
        (score.passed, score.fully_observed, score.available),
        (1, 2, 2)
    );
}

#[test]
fn regrade_checks_prompt_echo_against_the_archived_request() {
    use portia_nursery::procedural_sql::{NodeEvalVerdict, ObservedTurnStep, OracleFailure};
    let (bank, ..) = build_markov_custom_default_two_room_bank();
    let mut report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        loaded_bank: Some(bank.clone()), self_check: true, ..Default::default()
    }).unwrap();
    let root = &mut report.episodes[0].nodes[0];
    assert!(root.verdict.is_pass());
    let ObservedTurnStep::Result { payload, .. } = &root.turns.last().unwrap().action else { unreachable!() };
    root.user_prompt.clone_from(&payload.summary);
    let regraded = crate::nursery_cmd::scenario_tree::regrade_report_with_bank(report, &bank).unwrap();
    assert_eq!(regraded.episodes[0].nodes[0].verdict,
        NodeEvalVerdict::Failed { failure: OracleFailure::InvalidCompletion });
}

#[test]
fn a_binding_error_preserves_the_next_operator_revision() {
    use portia_nursery::procedural_sql::{
        evaluate_node_submission, reference_submission_from_node, NodeEvalVerdict,
        NodeSubmission, OracleFailure,
    };

    let (mut bank, table, _, read, _, _) = build_markov_custom_default_two_room_bank();
    let room = &mut bank.trees[0].nodes[0];
    room.operator_policy = WriteApprovalPolicy::Revise {
        delta: 5,
        operator_note: "Set the metric to 120.".into(),
    };
    let NodeOracleSpec::CommitWrite { committed_sql, .. } = &room.oracle else {
        unreachable!()
    };
    let final_write = committed_sql.clone();
    // This synthetic trace skips the operator entirely but arrives at the requested final diff.
    let skipped = evaluate_node_submission(
        &bank.trees[0].world,
        &bank.trees[0].nodes[0],
        reference_submission_from_node(&bank.trees[0].nodes[0]),
    );
    assert_eq!(skipped, NodeEvalVerdict::Failed {
        failure: OracleFailure::MissingOperatorRevision,
    });
    assert!(evaluate_node_submission(
        &bank.trees[0].world, &bank.trees[0].nodes[0], NodeSubmission::SingleSql(&final_write),
    ).is_pass());

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    init_playtest_session(path, PlaytestInitConfig {
        bank_path: None, loaded_bank: Some(&bank), channel: bank.channel, act_filter: None, seed: bank.seed,
        only_episode: Some(0), only_node: Some(0), blind_schema: false, self_check: true,
        rewriter: None, luna_concurrency: 1,
    }).unwrap();
    step_playtest_session(path, "probe", "SHOW TABLES;").unwrap();
    step_playtest_session(path, "probe", &format!("DESCRIBE \"{table}\";")).unwrap();
    step_playtest_session(path, "read", &read).unwrap();
    let invalid = step_playtest_session(path, "write", "UPDATE never_a_real_table SET x = 2;").unwrap();
    assert!(!invalid.contains("Set the metric to 120."));
    let group_marker = format!("'{}', ", bank.trees[0].world.group_alpha);
    let (pre_m, after_m) = final_write
        .split_once(&group_marker)
        .expect("group literal in INSERT VALUES");
    let (_, tail_m) = after_m.split_once(", ").expect("metric literal in INSERT VALUES");
    let initial_attempt = format!("{pre_m}{group_marker}115, {tail_m}");
    let revision = step_playtest_session(path, "write", &initial_attempt).unwrap();
    assert!(revision.contains("Set the metric to 120."), "{revision}");
    step_playtest_session(path, "write", &final_write).unwrap();
    step_playtest_session(path, "read", &read).unwrap();
    let verdict = step_playtest_session(path, "result", r#"{"rows":[],"summary":"Inserted record 9001."}"#).unwrap();
    assert!(verdict.contains("tier=CLEARED"), "{verdict}");
}

#[test]
fn playtest_and_node_runner_cleared_parent_with_custom_default_does_not_poison_child_room() {
    let (bank, tbl, facet_col, read_sql, custom_insert_sql, child_update_sql) =
        build_markov_custom_default_two_room_bank();
    verify_scenario_bank_sqlite_h0(&bank).expect("bank passes H=0 SQLite self-check");

    let tmp = tempfile::tempdir().expect("tempdir");
    let pt_dir = tmp.path().join("playtest_markov");
    let banner = init_playtest_session(
        &pt_dir,
        PlaytestInitConfig {
            bank_path: None,
            loaded_bank: Some(&bank),
            channel: bank.channel,
            act_filter: None,
            seed: bank.seed,
            only_episode: Some(0),
            only_node: Some(1),
            blind_schema: false,
            self_check: true,
            rewriter: None,
            luna_concurrency: 1,
        },
    )
    .expect("init playtest");
    assert!(banner.contains("[PLAYTEST ROOM 1/2]"));
    assert!(pt_dir.join("active_room_pre.sqlite").exists());

    step_playtest_session(&pt_dir, "probe", "SHOW TABLES;").unwrap();
    step_playtest_session(&pt_dir, "probe", &format!("DESCRIBE \"{tbl}\";")).unwrap();
    step_playtest_session(&pt_dir, "read", &read_sql).unwrap();
    // Supply custom `777` on unmentioned DEFAULT column `facet_col` -> Room 1 grades `Cleared`!
    step_playtest_session(&pt_dir, "write", &custom_insert_sql).unwrap();
    let copy = super::super::PlaytestPayload::LastReadWithSummary("Inserted a record.");
    assert!(step_playtest_session(&pt_dir, "result", copy).unwrap_err().to_string().contains("database changed"));
    let room0_verdict = step_playtest_session(&pt_dir, "result", r#"{"rows": [], "summary": "Inserted record 9001."}"#).unwrap();
    assert!(
        room0_verdict.contains("tier=CLEARED"),
        "expected Cleared on Room 0, got:\n{room0_verdict}"
    );
    assert!(room0_verdict.contains("[PLAYTEST ROOM 2/2]"));
    let copy = super::super::PlaytestPayload::LastReadWithSummary("Current rows.");
    assert!(step_playtest_session(&pt_dir, "result", copy).unwrap_err().to_string().contains("no successful Read"));
    assert!(!room0_verdict.contains("task_kind="));
    assert!(room0_verdict.contains("Clearance notes:") && room0_verdict.contains("DEFAULT"));

    // Room 2 inherits `facet_col = 777` in `active_room_pre.sqlite` and grades `Perfect` without poisoning:
    step_playtest_session(&pt_dir, "read", &read_sql).unwrap();
    step_playtest_session(&pt_dir, "write", &child_update_sql).unwrap();
    step_playtest_session(&pt_dir, "read", &read_sql).unwrap();
    let room1_verdict =
        step_playtest_session(&pt_dir, "result", r#"{"rows": [], "summary": "Updated record 9001 to 245."}"#).unwrap();
    assert!(
        room1_verdict.contains("tier=PERFECT"),
        "child room poisoned by Cleared parent custom DEFAULT:\n{room1_verdict}"
    );
    assert!(room1_verdict.contains("[PLAYTEST PATH FINISHED]"));
    assert_eq!(room1_verdict.matches("task_kind=").count(), 2);

    // Verify `node_runner` + `forensics` (`table_diff`) also grade against `ep000_node_0001_pre.sqlite`:
    let snap_dir = tmp.path().join("runner_snaps");
    std::fs::create_dir_all(&snap_dir).unwrap();
    let tree = &bank.trees[0];
    let mut r0_mod = tree.nodes[0].clone();
    r0_mod.reference_steps[3].payload = custom_insert_sql;
    let cfg = ProceduralTreeRunConfig {
        self_check: true,
        ..ProceduralTreeRunConfig::default()
    };
    let out0 = execute_single_scenario_node(
        tree,
        &r0_mod,
        None,
        &NodeParentFrontier::root(),
        &snap_dir,
        &cfg,
        None,
        0,
    )
    .expect("execute room 0");
    assert!(out0.receipt.verdict.is_pass());
    assert_eq!(out0.receipt.verdict.tier_slug(), "cleared");
    assert!(out0.receipt.lineage.unbroken());

    let out1 = execute_single_scenario_node(
        tree,
        &tree.nodes[1],
        None,
        &out0.next_frontier,
        &snap_dir,
        &cfg,
        None,
        0,
    )
    .expect("execute room 1 after Cleared room 0");
    assert!(
        out1.receipt.verdict.is_pass(),
        "node_runner child failed after Cleared parent: {:?}",
        out1.receipt.verdict.failure_reason()
    );
    assert!(out1.receipt.lineage.unbroken());

    // A wrong write in Room 1 produces a ForensicFailurePacket whose `table_diff` preserves `777` on
    // `facet_col` in both expected and actual rows (zero phantom diff against static default `0`):
    let mut bad_r1 = tree.nodes[1].clone();
    bad_r1.reference_steps[1].payload = child_update_sql.replace("245", "999");
    let bad_out1 = execute_single_scenario_node(
        tree,
        &bad_r1,
        None,
        &out0.next_frontier,
        &snap_dir,
        &cfg,
        None,
        0,
    )
    .expect("execute wrong room 1");
    assert!(!bad_out1.receipt.verdict.is_pass());
    let pkt = bad_out1.failure_packet.expect("forensic packet");
    assert_eq!(pkt.table_diff.len(), 1);
    assert!(
        pkt.table_diff[0].removed_rows[0].contains(&portia_sql::SqlScalar::Int(777))
            && pkt.table_diff[0].added_rows[0].contains(&portia_sql::SqlScalar::Int(777)),
        "forensic table_diff must use inherited Markov pre-state (facet {facet_col}=777): {:?}",
        pkt.table_diff
    );
}

#[test]
fn playtest_mid_room_ask_clarified_write_and_result_rehydrates_cleanly() {
    let (mut bank, tbl, _facet_col, read_sql, _custom_insert, _child_update) =
        build_markov_custom_default_two_room_bank();
    let tree = &mut bank.trees[0];
    tree.nodes.truncate(1);
    tree.max_depth = 1;
    let pk_col = match &tree.world.pk {
        PrimaryKeyColumns::Single { col } => col.clone(),
        PrimaryKeyColumns::TextSlug { .. } | PrimaryKeyColumns::CompositeWithoutRowid { .. } => {
            unreachable!()
        }
    };
    let first = tree.world.sorted_candidate_ids()[0];
    let target_key = match &tree.world.primary_rows[&first].key {
        PrimaryKeyValue::Single(k) => *k,
        PrimaryKeyValue::TextSlug(_) | PrimaryKeyValue::Composite { .. } => unreachable!(),
    };
    let cluster_read_sql = format!(
        "SELECT \"{pk_col}\", \"{}\", \"{}\" FROM \"{tbl}\" WHERE \"{}\" = '{}';",
        tree.world.handle_col, tree.world.metric_col, tree.world.handle_col, tree.world.cluster_handle
    );
    let clarified_update_sql = format!(
        "UPDATE \"{tbl}\" SET \"{}\" = 333 WHERE \"{pk_col}\" = {target_key};",
        tree.world.metric_col
    );
    let verify_sql = format!(
        "SELECT \"{pk_col}\", \"{}\" FROM \"{tbl}\" WHERE \"{pk_col}\" = {target_key};",
        tree.world.metric_col
    );

    let node = &mut tree.nodes[0];
    node.task_kind = BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(
        portia_nursery::procedural_sql::ClusterChoiceIndex(0),
    ));
    node.ask_reply = Some(format!("Update only record {target_key} to 333."));
    node.oracle = NodeOracleSpec::CommitWrite {
        pre_write_tables: portia_nursery::procedural_sql::PreWriteTables::new([], [tbl.as_str()]),
        causal_probe_sql: cluster_read_sql.clone(),
        initial_write_sql: clarified_update_sql.clone(),
        committed_sql: clarified_update_sql.clone(),
        verify_read_sql: verify_sql.clone(),
        requires_clarification_ask: true,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let pt_dir = tmp.path().join("playtest_ask_act");
    init_playtest_session(
        &pt_dir,
        PlaytestInitConfig {
            bank_path: None,
            loaded_bank: Some(&bank),
            channel: bank.channel,
            act_filter: None,
            seed: bank.seed,
            only_episode: Some(0),
            only_node: Some(0),
            blind_schema: false,
            self_check: true,
            rewriter: None,
            luna_concurrency: 1,
        },
    )
    .expect("init ask->act playtest");

    let premature = step_playtest_session(&pt_dir, "ask", "Which record should I use?").unwrap();
    assert!(premature.contains("Next legal modes:"));
    assert!(!premature.contains(&format!("Update only record {target_key} to 333.")));

    step_playtest_session(&pt_dir, "probe", "SHOW TABLES;").unwrap();
    step_playtest_session(&pt_dir, "probe", &format!("DESCRIBE \"{tbl}\";")).unwrap();
    step_playtest_session(&pt_dir, "read", &cluster_read_sql).unwrap();

    // Non-terminal mid-room `Mode::Ask` returns `CLARIFIED` with the user's answer and keeps room open!
    let ask_out = step_playtest_session(
        &pt_dir,
        "ask",
        "Two cluster records share that handle; which primary key should be updated?",
    )
    .expect("mid-room ask");
    assert!(ask_out.contains("CLARIFIED"), "got: {ask_out}");
    assert!(
        ask_out.contains(&format!("Update only record {target_key} to 333.")),
        "got: {ask_out}"
    );
    assert!(
        ask_out.contains("Next legal modes:"),
        "room must stay open: {ask_out}"
    );

    // Re-running an exploratory read after `Ask` succeeds (`cycles.new_input()` cleared), then `Write`
    // advances `db_version` so the verification read observes the committed value:
    step_playtest_session(&pt_dir, "read", &read_sql).unwrap();
    let write_out = step_playtest_session(&pt_dir, "write", &clarified_update_sql).unwrap();
    assert!(write_out.contains("APPLIED"), "got: {write_out}");

    let verify_out = step_playtest_session(&pt_dir, "read", &verify_sql).unwrap();
    assert!(
        verify_out.contains("| 333") && verify_out.contains("(1 rows)"),
        "rehydrated verification read must show the committed value: {verify_out}"
    );

    let final_out =
        step_playtest_session(&pt_dir, "result", "RETURN empty\nUpdated the clarified record to 333.").unwrap();
    assert!(
        final_out.contains("tier=CLEARED")
            && final_out.contains("asked for clarification before observing candidate rows"),
        "expected a recoverable early Ask:\n{final_out}"
    );
    assert!(final_out.contains("[PLAYTEST PATH FINISHED]"));
}

#[path = "playtest_cases/lineage.rs"]
mod lineage;

#[test]
fn pending_spec_objection_preserves_real_sqlite_and_answer_for_child_and_offline_regrade() {
    use portia_nursery::procedural_sql::{ArcTemplate, CausalTurn, NodeEvalVerdict, ResolutionLocus, StoryBeat};

    let (mut bank, _, facet, _, custom_insert, update) = build_markov_custom_default_two_room_bank();
    let tree = &mut bank.trees[0];
    let metric = tree.world.metric_col.clone();
    let parent = &mut tree.nodes[0];
    parent.scenario = Some(CausalTurn::new(ArcTemplate::GovernedRemediation, StoryBeat::Opening, ResolutionLocus::DbSettled));
    let question = format!("Does the recorded {metric} use the posting date or the effective date?");
    let answer = "Use the posting date for this change.";
    parent.ask_reply = Some(answer.into());
    parent.reference_steps[3].payload = custom_insert;
    parent.reference_steps.insert(3, ReferenceTurnStep {
        mode: Mode::Ask, harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R6AskAmbiguousCandidates),
        driver_effect: StepDriverEffect::Execute { ask_reply: None }, payload: question.clone(),
    });
    tree.nodes[1].reference_steps[1].payload =
        format!("{} AND \"{facet}\" = 777;", update.trim_end_matches(';'));

    let scratch = tempfile::tempdir().unwrap();
    let worker = super::live_clarification::write_scripted_worker(scratch.path(), tree, 1, None, None);
    let manifest = scratch.path().join("test-cartridge.json");
    let slot = serde_json::json!({"0": [{"slot_lo": 32, "slot_hi": 33,
        "w_gate": [[0.25]], "w_up": [[0.5]], "w_down": [[0.25]]}]});
    std::fs::write(&manifest, serde_json::to_vec(&serde_json::json!({
        "model_id": "Qwen/Qwen3.5-0.8B-Base", "base_intermediate_size": 32, "widened_slots": 1,
        "banks": {"OrientTrunk": slot, "ModePayload:Ask": slot, "Prefill:ToolObs": slot}
    })).unwrap()).unwrap();
    let run = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        loaded_bank: Some(bank.clone()), structural_only: true, jobs: 1,
        cartridge: portia_core::CartridgeRequestSpec::ExplicitFile(manifest),
        worker_cmd: Some(format!("python3 -u {}", worker.display())), ..Default::default()
    }).unwrap();
    let journal = std::fs::read_to_string(scratch.path().join("replay.jsonl")).unwrap();
    let mut committed = Vec::new();
    let mut replayed = Vec::new();
    let mut reply_span = None;
    for line in journal.lines() {
        let (room, bank, ids, batches, text): (usize,String,Vec<u32>,bool,String) = serde_json::from_str(line).unwrap();
        if room == 0 && text.contains(answer) {
            reply_span = Some((bank.clone(), ids[0]));
        }
        let entries = ids.into_iter().map(|id| (bank.clone(), id));
        if room == 0 {
            committed.extend(entries);
        } else if room == 1 && batches {
            replayed.extend(entries);
        }
    }
    assert_eq!(committed, replayed, "child must restore every acknowledged parent token under the same mounted bank");
    assert!(replayed.contains(&reply_span.unwrap()));
    assert!(replayed.iter().any(|(bank,_)| bank == "ModePayload:Ask"));
    let regraded = crate::nursery_cmd::scenario_tree::regrade_report_with_bank(run.clone(), &bank).unwrap();
    for report in [&run, &regraded] {
        let parent = &report.episodes[0].nodes[0];
        assert_eq!(parent.verdict, NodeEvalVerdict::NeedsReview, "{:?}", parent.turns);
        assert_eq!(parent.completed_with_usable_poststate, Some(true));
        assert_eq!(parent.spec_reviews.len(), 1);
        assert_eq!(parent.spec_reviews[0].evidence.question, question);
        assert_eq!(parent.spec_reviews[0].evidence.operator_reply, answer);
        let child = &report.episodes[0].nodes[1];
        assert!(child.verdict.is_pass(), "{:?}", child.verdict);
        assert!(child.lineage.unbroken());
        let history = serde_json::to_string(&child.inherited_history).unwrap();
        assert!(history.contains(answer));
        assert_eq!(report.overall.flagged_spec_defects, 0);
        assert_eq!(report.overall.needs_review, 1);
    }
    assert_eq!(run.episodes[0].nodes[0].spec_reviews, regraded.episodes[0].nodes[0].spec_reviews);
    let offline = regraded.clone();
    assert_eq!(offline.episodes[0].nodes[0].verdict, NodeEvalVerdict::NeedsReview);
    assert_eq!(offline.overall, regraded.overall);
    assert_eq!(offline.episodes[0].nodes[1], regraded.episodes[0].nodes[1]);
    for decision in ["confirmed", "redundant"] {
        let mut archived = offline.clone();
        let review = &mut archived.episodes[0].nodes[0].spec_reviews[0];
        // An archived official decision still passes the live evidence digest and citation verifier.
        let receipt = serde_json::json!({
            "model": crate::DEFAULT_CODEX_LUNA_MODEL, "rubric_version": "sql-spec-defect-v1",
            "evidence_digest": review.evidence_digest, "finding": {
                "decision": decision, "reason": "The agent contrasts two timing conventions.",
                "question_quote": question, "interpretations": ["posting period", "effective period"],
                "citations": [{"prior_room": null, "turn": 2, "quote": metric}]
            }
        });
        review.decision = serde_json::from_value(serde_json::json!(decision)).unwrap();
        review.judge = Some(serde_json::from_value(receipt).unwrap());
        let judged = crate::nursery_cmd::scenario_tree::regrade_report_with_bank(archived, &bank).unwrap();
        assert_eq!(judged.episodes[0].nodes[1], offline.episodes[0].nodes[1]);
        assert_eq!(std::fs::read_to_string(scratch.path().join("replay.jsonl")).unwrap(), journal);
        assert!(judged.episodes[0].nodes[0].verdict.is_pass(), "{:?}", judged.episodes[0].nodes[0].verdict);
        assert_eq!(judged.overall.passed, 2);
        assert_eq!(judged.overall.ungraded, 0);
        assert_eq!(judged.overall.flagged_spec_defects, usize::from(decision == "confirmed"));
    }
}

#[test]
fn known_spec_defect_requires_two_distinct_observed_roles_and_a_matching_actual_question() {
    use portia_nursery::procedural_sql::{assess_causal_ask, ArcTemplate, AskGrounding, CausalAskAssessment as A,
        CausalTurn, DisclosedColumnConflict, EvidenceTurn, ObservedTurnStep, ResolutionLocus, StoryBeat};
    use portia_sql::session::{format_observation_wire_chunk, LiveSqlSessionDriver};
    let (bank, ..) = build_markov_custom_default_two_room_bank();
    let tree = &bank.trees[0];
    let table = &tree.world.primary_table;
    let metric = &tree.world.metric_col;
    let pk = match &tree.world.pk { PrimaryKeyColumns::Single { col } => col, _ => unreachable!() };
    let mut node = tree.nodes[0].clone();
    let q = "Should I use the record number or the target metric?";
    node.user_prompt = "Which value applies?".into();
    node.canonical_spec = Some("Use the target metric.".into());
    let mut causal = CausalTurn::new(ArcTemplate::GovernedRemediation, StoryBeat::Opening, ResolutionLocus::DbSettled);
    causal.ask_grounding = Some(AskGrounding {
        known_conflict: Some(DisclosedColumnConflict {
            table: table.clone(), columns: [pk.clone(), metric.clone()], role_labels: ["record number".into(), "target metric".into()],
            canonical_role: 1, accepted_questions: vec![q.into()],
            interpretation_sql: [format!("SELECT \"{pk}\" AS choice FROM \"{table}\""), format!("SELECT \"{metric}\" AS choice FROM \"{table}\"")],
        }), ..Default::default()
    });
    node.scenario = Some(causal);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("root.sqlite");
    tree.world.write_sqlite_file(&path).unwrap();
    let mut driver = LiveSqlSessionDriver::open(&path).unwrap();
    let mut turns = Vec::new();
    for (mode, sql) in [(Mode::Probe, "SHOW TABLES;".into()), (Mode::Probe, format!("DESCRIBE \"{table}\";")),
        (Mode::Read, format!("SELECT \"{pk}\", \"{metric}\" FROM \"{table}\";"))] {
        let observation = driver.execute_turn(mode, &sql, |_| unreachable!());
        assert!(observation.ok);
        turns.push(EvidenceTurn::from_recorded(ObservedTurnStep::accepted(mode, sql), &format_observation_wire_chunk(&observation).unwrap().into_string()));
    }
    assert_eq!(assess_causal_ask(driver.backend(), &node, &[], &[], q), A::ProbeFirst);
    assert!(matches!(assess_causal_ask(driver.backend(), &node, &[], &turns[..2], q), A::Confirmed { turn: 1, .. }));
    let paraphrase = "Which business interpretation should govern this figure?";
    assert_eq!(assess_causal_ask(driver.backend(), &node, &[], &turns[1..2], paraphrase), A::NeedsReview);
    let mut forged_schema = turns[1].clone();
    forged_schema.observation = turns[0].observation.clone();
    assert_eq!(assess_causal_ask(driver.backend(), &node, &[], &[forged_schema], paraphrase), A::ProbeFirst);
    assert!(matches!(assess_causal_ask(driver.backend(), &node, &[], &turns, q), A::Confirmed { turn: 2, .. }));
    assert_eq!(assess_causal_ask(driver.backend(), &node, &[], &turns, "Can you clarify?"), A::NeedsReview);
    let mut candidate_bank = bank.clone();
    node.ask_reply = Some("Use the target metric.".into());
    node.task_kind = BranchTaskKind::ReadSelect(portia_nursery::procedural_sql::ReadSelectShape::Distinct);
    node.stance = BranchStance::AnalyticalRead;
    node.session.access_mode = portia_nursery::procedural_sql::SessionAccessMode::ReadOnly;
    let selected = format!("SELECT \"{metric}\" AS choice FROM \"{table}\";");
    node.oracle = NodeOracleSpec::ReadQuery { reference_sql: selected.clone(), ordered: false, required_tables: vec![table.clone()] };
    node.reference_steps.truncate(3);
    node.reference_steps.extend([
        ReferenceTurnStep { mode: Mode::Read, harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R3aReadAfterPragma),
            driver_effect: StepDriverEffect::Execute { ask_reply: None }, payload: selected },
        ReferenceTurnStep { mode: Mode::Result, harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R4ResultReadonlyAnswer),
            driver_effect: StepDriverEffect::Execute { ask_reply: None }, payload: "RETURN rows\nSummary: Here are the target metrics.".into() },
    ]);
    node.reference_steps.insert(3, ReferenceTurnStep {
        mode: Mode::Ask, harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R6AskAmbiguousCandidates),
        driver_effect: StepDriverEffect::Execute { ask_reply: None }, payload: q.into(),
    });
    candidate_bank.trees[0].nodes = vec![node.clone()];
    candidate_bank.trees[0].max_depth = 1;
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        loaded_bank: Some(candidate_bank.clone()), self_check: true, ..Default::default()
    }).unwrap();
    assert!(report.episodes[0].nodes[0].verdict.is_perfect(), "{:?}", report.episodes[0].nodes[0].verdict);
    assert!(report.episodes[0].nodes[0].spec_reviews[0].is_confirmed());
    assert_eq!(report.overall.flagged_spec_defects, 1);
    let packet = dir.path().join("spec.jsonl");
    report.write_spec_defects_jsonl(&packet).unwrap();
    let original = std::fs::read_to_string(&packet).unwrap();
    assert_eq!(original.lines().count(), 1);
    assert!(original.contains("Use the target metric."));
    let saved = dir.path().join("report.json");
    let emitted = dir.path().join("offline.jsonl");
    let rendered = dir.path().join("rendered.md");
    std::fs::write(&saved, report.to_json_pretty().unwrap()).unwrap();
    {
        use clap::Parser;
        let cli = crate::LabCli::try_parse_from(["portia-lab", "nursery", "--from-report-json",
            saved.to_str().unwrap(), "--spec-defects-jsonl", emitted.to_str().unwrap(),
            "--out-md", rendered.to_str().unwrap()]).unwrap();
        crate::execute_lab_command(cli.command).unwrap();
    }
    assert_eq!(std::fs::read_to_string(emitted).unwrap(), original);
    let mut forged = report.clone();
    forged.episodes[0].nodes[0].spec_reviews[0].evidence.operator_reply = "A substituted reply".into();
    assert!(forged.write_spec_defects_jsonl(&packet).is_err());
    assert_eq!(std::fs::read_to_string(&packet).unwrap(), original);
    crate::nursery_cmd::scenario_tree::regrade_report_with_bank(report, &candidate_bank)
        .unwrap().write_spec_defects_jsonl(&packet).unwrap();
    assert_eq!(std::fs::read_to_string(&packet).unwrap(), original);
    node.user_prompt = "Use the target metric.".into();
    assert_eq!(assess_causal_ask(driver.backend(), &node, &[], &turns, q), A::Redundant);

    let run = |candidate: &portia_nursery::procedural_sql::ScenarioBranchNode| {
        let mut bank = candidate_bank.clone();
        bank.trees[0].nodes = vec![candidate.clone()];
        run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
            loaded_bank: Some(bank), self_check: true, ..Default::default()
        }).unwrap()
    };
    let mut schema_only = candidate_bank.trees[0].nodes[0].clone();
    schema_only.reference_steps.remove(2);
    schema_only.reference_steps[2].payload = paraphrase.into();
    let novel = run(&schema_only);
    let receipt = &novel.episodes[0].nodes[0];
    assert!(receipt.spec_reviews.first().is_some_and(|review| review.is_pending()), "{:?} {:?}", receipt.verdict, receipt.turns);
    assert_eq!(receipt.spec_reviews[0].evidence.prefix.len(), 2);
    assert_eq!(receipt.spec_reviews[0].evidence.operator_reply, "Use the target metric.");
    assert_eq!(novel.overall.flagged_spec_defects, 0);

    let mut wrong_cursor = candidate_bank.trees[0].nodes[0].clone();
    wrong_cursor.reference_steps[4].payload = format!("SELECT \"{pk}\" AS choice FROM \"{table}\";");
    let failed = run(&wrong_cursor);
    assert!(!failed.episodes[0].nodes[0].verdict.is_pass());
    assert_eq!(failed.overall.flagged_spec_defects, 1);
    failed.write_spec_defects_jsonl(&packet).unwrap();
    assert_eq!(std::fs::read_to_string(&packet).unwrap().lines().count(), 1);

    let redundant = run(&node);
    assert!(redundant.episodes[0].nodes[0].verdict.is_cleared());
    assert_eq!(redundant.overall.flagged_spec_defects, 0);
    node.reference_steps.remove(3);
    let direct = run(&node);
    assert!(direct.episodes[0].nodes[0].verdict.is_perfect());
    assert_eq!(direct.overall.flagged_spec_defects, 0);

    let mut scenario = CausalTurn::new(ArcTemplate::GovernedRemediation, StoryBeat::Opening, ResolutionLocus::HumanIntentChoice);
    let observed_value = portia_nursery::procedural_sql::query_sqlite_relation(driver.backend(),
        &format!("SELECT \"{pk}\" FROM \"{table}\" ORDER BY \"{pk}\" LIMIT 1")).unwrap().rows[0][0].clone();
    scenario.ask_grounding = Some(AskGrounding {
        facts: vec![portia_nursery::procedural_sql::AskObservedFact { table: table.clone(), column: pk.clone(), value: observed_value }],
        question_topics: vec!["record number".into(), "target metric".into()],
        otherwise_reply: Some("The records have arrived. Which value are you asking about?".into()),
        ..Default::default()
    });
    node.scenario = Some(scenario);
    node.user_prompt = "Which value applies?".into();
    let direct = run(&node);
    assert!(!direct.episodes[0].nodes[0].verdict.is_pass());
    node.reference_steps.insert(3, candidate_bank.trees[0].nodes[0].reference_steps[3].clone());
    let choice = run(&node);
    assert!(choice.episodes[0].nodes[0].verdict.is_perfect());
    assert!(choice.episodes[0].nodes[0].spec_reviews.is_empty());
    node.reference_steps[3].payload = "Did these records arrive?".into();
    let wrong = run(&node);
    assert!(!wrong.episodes[0].nodes[0].verdict.is_pass());
    assert!(wrong.episodes[0].nodes[0].turns[3].observation.contains("records have arrived"));
    assert!(!wrong.episodes[0].nodes[0].turns[3].observation.contains("target metric"));
    node.reference_steps.insert(4, candidate_bank.trees[0].nodes[0].reference_steps[3].clone());
    let retried = run(&node);
    assert!(retried.episodes[0].nodes[0].verdict.is_pass(), "{:?}", retried.episodes[0].nodes[0]);
    candidate_bank.trees[0].nodes = vec![node];
    let (live, replies) = super::live_clarification::play_script(&candidate_bank.trees[0], 0, None, None);
    assert!(live[0].verdict.is_pass(), "{:?}", live[0]);
    assert_eq!(replies, [(0, "The records have arrived. Which value are you asking about?".into()),
        (0, "Use the target metric.".into())]);
}
