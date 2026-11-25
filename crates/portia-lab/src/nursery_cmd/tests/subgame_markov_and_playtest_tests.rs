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
        pkt.table_diff[0].removed_rows[0].contains(&portia_core::SqlScalar::Int(777))
            && pkt.table_diff[0].added_rows[0].contains(&portia_core::SqlScalar::Int(777)),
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
    // advances `db_version` so post-write `Read` reports `purpose = "verification"`:
    step_playtest_session(&pt_dir, "read", &read_sql).unwrap();
    let write_out = step_playtest_session(&pt_dir, "write", &clarified_update_sql).unwrap();
    assert!(write_out.contains("APPLIED"), "got: {write_out}");

    let verify_out = step_playtest_session(&pt_dir, "read", &verify_sql).unwrap();
    assert!(
        verify_out.contains("Read  OK  verification"),
        "rehydrated post-Write Read must preserve db_version & pending_verification_tables: {verify_out}"
    );

    let final_out =
        step_playtest_session(&pt_dir, "result", r#"{"rows": [], "summary": "Updated the clarified record to 333."}"#).unwrap();
    assert!(
        final_out.contains("tier=CLEARED")
            && final_out.contains("asked for clarification before observing candidate rows"),
        "expected a recoverable early Ask:\n{final_out}"
    );
    assert!(final_out.contains("[PLAYTEST PATH FINISHED]"));
}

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
