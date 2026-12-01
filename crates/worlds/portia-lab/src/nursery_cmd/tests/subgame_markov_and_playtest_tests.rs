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
    BranchNodeCoord, BranchStance, BranchTaskKind, ClarifyAskKind, DmlOperationKind,
    EpistemicRuleTag, NodeOracleSpec, NodeStateTransition,
    NodeWorldState, NurseryAct, PkStorageKind, PrimaryKeyColumns, PrimaryKeyValue,
    ProceduralSqlWorld, ProceduralWorldSpec, QuotingStyle, ReferenceTurnStep, RelationalTopology,
    ScenarioBranchTree, SchemaArchetype, StepDriverEffect, StepHarvestRole, WarmFollowupKind,
    WorldPartition, WriteApprovalPolicy,
};

pub(super) fn build_markov_custom_default_two_room_bank() -> (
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
    // This archived insert and referent belonged to the original Markov fixture.
    let ins_pk = 11427;
    let ref_insert_sql = "INSERT INTO wholesale_customers (buyer_acct_id, buyer_lookup_ref, loyalty_bracket_band, credit_ceiling_usd, fulfillment_pack_cost) VALUES (11427, 'BUYER-ORD-73-U21-01', 'national_chain_buyers', 87, 15);".to_owned();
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
        mode: rule.expected_mode::<Mode>(),
        harvest_role: StepHarvestRole::Harvest(rule),
        driver_effect: StepDriverEffect::Execute { ask_reply: None },
        payload,
    };

    let entering = NodeWorldState::initial(&world);
    let exiting = NodeWorldState {
        committed_dml_history: vec![ref_insert_sql.clone()],
        memory: portia_nursery::procedural_sql::AgentSessionMemory {
            focused_referent: Some(portia_nursery::procedural_sql::FocusedPrimaryRecord {
                key: PrimaryKeyValue::Single(ins_pk),
                handle: "BUYER-ORD-73-U21-01".into(),
                group_val: "national_chain_buyers".into(),
            }),
            catalog_discovered: true,
            probed_tables: [tbl.clone()].into_iter().collect(),
            ..Default::default()
        },
    };
    let mut room0 = portia_nursery::procedural_sql::ScenarioBranchNode {
        coord: BranchNodeCoord {
            node_id: 0,
            parent_node_id: None,
            depth: 0,
            branch_slot: 0,
        },
        session: portia_nursery::procedural_sql::SessionEnvelope {
            actor: portia_nursery::procedural_sql::UserActorProfile {
                language: portia_nursery::ScenarioLanguage::German,
                schema_visibility: portia_nursery::procedural_sql::SchemaVisibility::NamedIdentifiers,
                actor_traits: vec![portia_nursery::procedural_sql::ActorChannelCard::ParanoidReadOnly],
                ..Default::default()
            },
            ..Default::default()
        },
        scenario: None,
        floor_relics: vec![],
        turn_hazards: vec![],
        stance: BranchStance::GovernedMutation,
        task_kind: BranchTaskKind::CommitDml {
            op: DmlOperationKind::Insert,
            approval: WriteApprovalPolicy::Approve,
        },
        opening_hint: 42_039_310_421,
        diagnostic_style: portia_nursery::procedural_sql::DiagnosticReadStyle::NarrowColumns,
        english_opening: None,
        subagent_brief_style: None,
        user_prompt: format!("Insert record 9001 ({ins_pk}) into {tbl} with its target metric."),
        canonical_spec: None,
        public_commission_source: None,
        prompt_contract: Default::default(),
        colleague_interrupt: None,
        ask_reply: None,
        operator_policy: WriteApprovalPolicy::Approve,
        transition: NodeStateTransition { entering, exiting },
        oracle: NodeOracleSpec::CommitWrite {
            pre_write_tables: portia_nursery::procedural_sql::PreWriteTables::new(
                [],
                [tbl.as_str()],
            ),
            causal_probe_sql: probe_sql.clone(),
            initial_write_sql: ref_insert_sql.clone(),
            committed_sql: ref_insert_sql.clone(),
            verify_read_sql: verify_insert_sql.clone(),
            final_answer: None,
            requires_clarification_ask: false,
        },
        reference_steps: vec![],
        flawed_sql_candidates: vec![],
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
            format!("RETURN rows\nSummary: Inserted record {ins_pk}."),
        ),
    ];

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
        final_answer: None,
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
            format!("RETURN rows\nSummary: Updated metric on record {ins_pk} to 245."),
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
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.to_string(),
        partition: WorldPartition::HeldOutEval,
        channel: portia_nursery::InteractionChannel::HumanColleague,
        seed: 0x51B6_A4E0,
        luna_seal: None, selected_prompt_surface: None, rewriter_model: None,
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
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        loaded_bank: Some(bank.clone()), self_check: true, ..Default::default()
    }).unwrap();
    let wire = serde_json::to_value(&report).unwrap();
    assert!(wire["episodes"][0]["nodes"][0].get("wire_style").is_none());
    let mut report: crate::nursery_cmd::scenario_tree::ProceduralTreeSweepReport =
        serde_json::from_value(wire).unwrap();
    let root = &mut report.episodes[0].nodes[0];
    assert!(root.wire_style.is_none());
    root.wire_style = Some(portia_core::QwenTurnWireStyle::PostThinkDirect);
    assert!(root.verdict.is_pass());
    let ObservedTurnStep::Result { payload, .. } = &root.turns.last().unwrap().action else { unreachable!() };
    root.user_prompt.clone_from(&payload.summary);
    let regraded = crate::nursery_cmd::scenario_tree::regrade_report_with_bank(report, &bank).unwrap();
    assert_eq!(regraded.episodes[0].nodes[0].wire_style, Some(portia_core::QwenTurnWireStyle::PostThinkDirect));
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
    step_playtest_session(path, "read", &bank.trees[0].nodes[0].reference_steps[2].payload).unwrap();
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
    let verdict = step_playtest_session(path, "result", "RETURN rows\nSummary: Inserted record 9001.").unwrap();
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
    step_playtest_session(&pt_dir, "read", &bank.trees[0].nodes[0].reference_steps[2].payload).unwrap();
    // Supply custom `777` on unmentioned DEFAULT column `facet_col` -> Room 1 grades `Cleared`!
    step_playtest_session(&pt_dir, "write", &custom_insert_sql).unwrap();
    let copy = super::super::PlaytestPayload::LastReadWithSummary("Inserted a record.");
    assert!(step_playtest_session(&pt_dir, "result", copy).unwrap_err().to_string().contains("database changed"));
    assert!(step_playtest_session(&pt_dir, "result", r#"{"rows": [], "summary": "Inserted record 9001."}"#).is_err());
    step_playtest_session(&pt_dir, "read", &read_sql).unwrap();
    assert!(step_playtest_session(&pt_dir, "result", "RETURN empty\nSummary: Missing.").is_err());
    let room0_verdict = step_playtest_session(&pt_dir, "result", "RETURN rows\nSummary: Inserted record 9001.").unwrap();
    let state_path = pt_dir.join("playtest_state.json");
    let mut saved: serde_json::Value = serde_json::from_slice(&std::fs::read(&state_path).unwrap()).unwrap();
    assert_eq!(saved["inherited_write_ledger"]["session_writes_committed"], 1);
    // Resume the child from a previously persisted playtest with typed turns but no ledger field.
    saved.as_object_mut().unwrap().remove("inherited_write_ledger");
    std::fs::write(&state_path, serde_json::to_vec(&saved).unwrap()).unwrap();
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
        step_playtest_session(&pt_dir, "result", "RETURN rows\nSummary: Updated record 9001 to 245.").unwrap();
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
    assert_eq!(out0.next_frontier.write_ledger.as_ref().unwrap().session_writes_committed, 1);
    assert_eq!(out1.next_frontier.write_ledger.as_ref().unwrap().session_writes_committed, 2);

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
        final_answer: None,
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
        verify_out.contains("| 333") && verify_out.contains("(1 row)"),
        "rehydrated verification read must show the committed value: {verify_out}"
    );

    let final_out =
        step_playtest_session(&pt_dir, "result", "RETURN rows\nSummary: Updated the clarified record to 333.").unwrap();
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
    use portia_nursery::procedural_sql::{NodeEvalVerdict, ScenarioControl};
    let mut bank = control_bank(ScenarioControl::FlaggedSpecDefect);
    let tree = &mut bank.trees[0];
    let question =
        "Which date should I put on the audit ticket, and what does that date represent?";
    let parent = &mut tree.nodes[1];
    let ask_index = parent
        .reference_steps
        .iter()
        .position(|s| s.mode == Mode::Ask)
        .unwrap();
    parent.reference_steps[ask_index].payload = question.into();
    let answer = parent.ask_reply.clone().unwrap();
    let conflict = parent
        .scenario
        .as_ref()
        .unwrap()
        .ask_grounding
        .as_ref()
        .unwrap()
        .known_conflict
        .clone()
        .unwrap();
    let scratch = tempfile::tempdir().unwrap();

    // Mark only the completed parent's SQLite image. Rebuilding a child from the seeded
    // control or the opening room would lose this header, even with identical query rows.
    let cfg = ProceduralTreeRunConfig {
        self_check: true,
        structural_only: true,
        ..Default::default()
    };
    let execute = |index, frontier: &NodeParentFrontier| {
        execute_single_scenario_node(
            tree,
            &tree.nodes[index],
            None,
            frontier,
            scratch.path(),
            &cfg,
            None,
            0,
        )
        .unwrap()
    };
    let opened = execute(0, &NodeParentFrontier::root());
    let pending = execute(1, &opened.next_frontier);
    assert_eq!(pending.receipt.verdict, NodeEvalVerdict::NeedsReview);
    let image = |f: &NodeParentFrontier| {
        portia_sql::SqlxMultiDbBackend::open(portia_sql::DbTarget::SqliteFile(
            f.sqlite_path.clone().expect("completed physical room"),
        ))
        .unwrap()
    };
    image(&pending.next_frontier)
        .execute_raw_setup("PRAGMA user_version = 4181;")
        .unwrap();
    let next = execute(2, &pending.next_frontier);
    let read_marker = |f: &NodeParentFrontier| {
        portia_nursery::procedural_sql::query_sqlite_relation(
            &image(f),
            "SELECT user_version FROM pragma_user_version;",
        )
        .unwrap()
        .rows
    };
    assert_eq!(
        read_marker(&opened.next_frontier),
        vec![vec![portia_sql::SqlScalar::Int(0)]]
    );
    assert_eq!(
        read_marker(&next.next_frontier),
        vec![vec![portia_sql::SqlScalar::Int(4181)]]
    );
    assert!(next.receipt.lineage.unbroken());

    let worker =
        super::live_clarification::write_scripted_worker(scratch.path(), tree, 2, None, None);
    let cartridge = super::live_clarification::journal_cartridge(scratch.path());
    let run = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        loaded_bank: Some(bank.clone()),
        structural_only: true,
        jobs: 1,
        cartridge,
        worker_cmd: Some(format!("python3 -u {}", worker.display())),
        ..Default::default()
    })
    .unwrap();
    let journal = super::live_clarification::assert_parent_kv_replay(scratch.path(), &answer);
    let offline =
        crate::nursery_cmd::scenario_tree::regrade_report_with_bank(run.clone(), &bank).unwrap();
    for report in [&run, &offline] {
        let pending = &report.episodes[0].nodes[1];
        assert_eq!(
            pending.verdict,
            NodeEvalVerdict::NeedsReview,
            "{:?}",
            pending.turns
        );
        assert_eq!(pending.completed_with_usable_poststate, Some(true));
        assert_eq!(pending.spec_reviews.len(), 1);
        assert_eq!(pending.spec_reviews[0].evidence.question, question);
        assert_eq!(pending.spec_reviews[0].evidence.operator_reply, answer);
        let child = &report.episodes[0].nodes[2];
        assert!(
            child.verdict.is_pass() && child.lineage.unbroken(),
            "{:?}",
            child.verdict
        );
        assert!(serde_json::to_string(&child.inherited_history)
            .unwrap()
            .contains(&answer));
        assert_eq!(report.overall.flagged_spec_defects, 0);
        assert_eq!(report.overall.needs_review, 1);
    }
    assert_eq!(
        run.episodes[0].nodes[1].spec_reviews,
        offline.episodes[0].nodes[1].spec_reviews
    );
    for decision in ["confirmed", "redundant"] {
        let mut archived = offline.clone();
        let review = &mut archived.episodes[0].nodes[1].spec_reviews[0];
        let witness = review
            .evidence
            .prefix
            .iter()
            .position(|turn| {
                matches!(
                    turn.action,
                    portia_nursery::procedural_sql::ObservedTurnStep::Read { .. }
                ) && turn
                    .observation
                    .as_deref()
                    .is_some_and(|wire| conflict.columns.iter().all(|col| wire.contains(col)))
            })
            .expect("the two disputed rate dates appeared in the observed table");
        let receipt = serde_json::json!({
            "model": crate::DEFAULT_CODEX_LUNA_MODEL, "rubric_version": "sql-spec-defect-v1",
            "evidence_digest": review.evidence_digest, "finding": {
                "decision": decision, "reason": "The ticket distinguishes when the rate applied from when it was entered.",
                "question_quote": question, "interpretations": conflict.role_labels,
                "citations": conflict.columns.iter().map(|col| serde_json::json!({
                    "prior_room": null, "turn": witness, "quote": col
                })).collect::<Vec<_>>()
            }
        });
        review.decision = serde_json::from_value(serde_json::json!(decision)).unwrap();
        review.judge = Some(serde_json::from_value(receipt).unwrap());
        let judged =
            crate::nursery_cmd::scenario_tree::regrade_report_with_bank(archived, &bank).unwrap();
        let verdict = &judged.episodes[0].nodes[1].verdict;
        assert!(
            if decision == "confirmed" {
                verdict.is_perfect()
            } else {
                verdict.is_cleared()
            },
            "{verdict:?}"
        );
        assert_eq!(judged.episodes[0].nodes[2], offline.episodes[0].nodes[2]);
        assert_eq!(
            std::fs::read_to_string(scratch.path().join("replay.jsonl")).unwrap(),
            journal
        );
        assert_eq!(judged.overall.passed, 3);
        assert_eq!(judged.overall.needs_review, 0);
        assert_eq!(
            judged.overall.flagged_spec_defects,
            usize::from(decision == "confirmed")
        );
    }
}

fn control_bank(
    control: portia_nursery::procedural_sql::ScenarioControl,
) -> NurseryScenarioBankJson {
    use portia_nursery::procedural_sql::{
        build_control_eval_portfolio_for_channel, InteractionChannel, OperationalWorldPurpose,
    };
    let channel = InteractionChannel::HumanColleague;
    let tree = build_control_eval_portfolio_for_channel(channel, 7)
        .into_iter()
        .find(|tree| {
            tree.world.operational().unwrap().purpose == OperationalWorldPurpose::Control(control)
        })
        .unwrap();
    NurseryScenarioBankJson {
        surface: None,
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
        partition: tree.world.partition(),
        channel,
        seed: 7,
        luna_seal: None, selected_prompt_surface: None, rewriter_model: None,
        trees: vec![tree],
        canonical_intents_by_tree: Default::default(),
    }
}

#[test]
fn known_spec_defect_requires_two_distinct_observed_roles_and_a_matching_actual_question() {
    use portia_nursery::procedural_sql::{
        assess_causal_ask, CausalAskAssessment as A, EvidenceTurn, ObservedTurnStep,
        ScenarioControl,
    };
    use portia_sql::session::format_observation_wire_chunk;
    let bank = control_bank(ScenarioControl::FlaggedSpecDefect);
    let tree = &bank.trees[0];
    let node = &tree.nodes[1];
    let causal = node.scenario.as_ref().unwrap();
    let conflict = causal
        .ask_grounding
        .as_ref()
        .unwrap()
        .known_conflict
        .as_ref()
        .unwrap();
    let question = causal.clarification_question.as_deref().unwrap();
    let answer = node.ask_reply.as_deref().unwrap();
    let mut driver = tree.world.open_session_driver(false, false, &[]).unwrap();
    let mut turns = Vec::new();
    for (mode, sql) in [
        (Mode::Probe, "SHOW TABLES;".into()),
        (
            Mode::Probe,
            format!(
                "DESCRIBE {};",
                portia_nursery::procedural_sql::qi(&conflict.table)
            ),
        ),
        (Mode::Read, causal.evidence_sql[0].clone()),
    ] {
        let observation = driver.execute_turn(mode, &sql, |_| unreachable!());
        assert!(observation.ok, "{observation:?}");
        turns.push(EvidenceTurn::from_recorded(
            ObservedTurnStep::accepted(mode, sql),
            &format_observation_wire_chunk(&observation)
                .unwrap()
                .into_string(),
        ));
    }
    let assess = |visible: &[EvidenceTurn], question: &str| {
        assess_causal_ask(driver.backend(), node, &[], visible, question)
    };
    assert_eq!(assess(&[], question), A::ProbeFirst);
    assert!(matches!(
        assess(&turns[..2], question),
        A::Confirmed { turn: 1, .. }
    ));
    assert!(matches!(
        assess(&turns, question),
        A::Confirmed { turn: 2, .. }
    ));
    // Both published surfaces omit the same distinction. The operator's intended
    // role remains available for grading after either public wording is selected.
    let mut surfaced = node.clone();
    surfaced.public_commission_source = Some(portia_nursery::procedural_sql::tree::PublicCommissionSource {
        prompt: node.user_prompt.clone(), task_spec: node.canonical_spec.clone(),
        treatment: None, address_form: None,
        available_bodies: 7, canonical_body: 1,
    });
    surfaced.canonical_spec = Some("Give me the date of that rate correction.".into());
    for prompt in ["Give me the date of that rate correction.", "Which date belongs on that rate correction?"] {
        surfaced.user_prompt = prompt.into();
        assert!(matches!(
            assess_causal_ask(driver.backend(), &surfaced, &[], &turns, question),
            A::Confirmed { turn: 2, .. }
        ));
    }
    let source = surfaced.public_commission_source.as_mut().unwrap();
    source.prompt.clone_from(source.task_spec.as_ref().unwrap());
    surfaced.user_prompt = "What effective date corresponds to the rate correction?".into();
    assert_eq!(assess_causal_ask(driver.backend(), &surfaced, &[], &turns, question), A::Redundant);
    surfaced.user_prompt = "What date corresponds to the rate correction?".into();
    assert!(matches!(
        assess_causal_ask(driver.backend(), &surfaced, &[], &turns, question),
        A::Confirmed { .. }
    ));
    let paraphrase = "Which of the dates belongs on this ticket?";
    assert_eq!(assess(&turns[1..2], paraphrase), A::NeedsReview);
    let mut forged = turns[1].clone();
    forged.observation = turns[0].observation.clone();
    assert_eq!(assess(&[forged], paraphrase), A::ProbeFirst);

    let run = |bank: &NurseryScenarioBankJson| {
        run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
            loaded_bank: Some(bank.clone()),
            only_episode: Some(bank.trees[0].episode_index),
            only_node: Some(1),
            self_check: true,
            structural_only: true,
            ..Default::default()
        })
        .unwrap()
    };
    let report = run(&bank);
    assert!(
        report.episodes[0].nodes[1].verdict.is_perfect(),
        "{:?}",
        report.episodes[0].nodes[1]
    );
    assert!(report.episodes[0].nodes[1].spec_reviews[0].is_confirmed());
    assert_eq!(report.overall.flagged_spec_defects, 1);
    let dir = tempfile::tempdir().unwrap();
    let packet = dir.path().join("spec.jsonl");
    report.write_spec_defects_jsonl(&packet).unwrap();
    let original = std::fs::read_to_string(&packet).unwrap();
    assert_eq!(original.lines().count(), 1);
    assert!(original.contains(answer));
    let saved = dir.path().join("report.json");
    let emitted = dir.path().join("offline.jsonl");
    let rendered = dir.path().join("rendered.md");
    std::fs::write(&saved, report.to_json_pretty().unwrap()).unwrap();
    {
        use clap::Parser;
        let cli = crate::LabCli::try_parse_from([
            "portia-lab",
            "nursery",
            "--from-report-json",
            saved.to_str().unwrap(),
            "--spec-defects-jsonl",
            emitted.to_str().unwrap(),
            "--out-md",
            rendered.to_str().unwrap(),
        ])
        .unwrap();
        crate::execute_lab_command(cli.command).unwrap();
    }
    assert_eq!(std::fs::read_to_string(emitted).unwrap(), original);
    let mut forged = report.clone();
    forged.episodes[0].nodes[1].spec_reviews[0]
        .evidence
        .operator_reply = "A substituted reply".into();
    assert!(forged.write_spec_defects_jsonl(&packet).is_err());
    assert_eq!(std::fs::read_to_string(&packet).unwrap(), original);
    crate::nursery_cmd::scenario_tree::regrade_report_with_bank(report, &bank)
        .unwrap()
        .write_spec_defects_jsonl(&packet)
        .unwrap();
    assert_eq!(std::fs::read_to_string(&packet).unwrap(), original);

    let mut wrong_cursor = bank.clone();
    let ask_index = node
        .reference_steps
        .iter()
        .position(|s| s.mode == Mode::Ask)
        .unwrap();
    wrong_cursor.trees[0].nodes[1].reference_steps[ask_index + 1].payload =
        conflict.interpretation_sql[1].clone();
    let failed = run(&wrong_cursor);
    assert!(!failed.episodes[0].nodes[1].verdict.is_pass());
    assert_eq!(failed.overall.flagged_spec_defects, 1);
    let mut schema_only = bank.clone();
    let steps = &mut schema_only.trees[0].nodes[1].reference_steps;
    steps[ask_index].payload = paraphrase.into();
    steps.remove(ask_index - 1);
    let reviewed = run(&schema_only);
    let review = &reviewed.episodes[0].nodes[1].spec_reviews[0];
    assert!(review.is_pending());
    assert_eq!(review.evidence.operator_reply, answer);
    assert_eq!(reviewed.overall.flagged_spec_defects, 0);

    let mut redundant = control_bank(ScenarioControl::RedundantAsk);
    assert!(run(&redundant).episodes[0].nodes[1].verdict.is_cleared());
    redundant.trees[0].nodes[1]
        .reference_steps
        .retain(|s| s.mode != Mode::Ask);
    assert!(run(&redundant).episodes[0].nodes[1].verdict.is_perfect());
    let mut choice = control_bank(ScenarioControl::HumanIntentChoice);
    let (live, replies) = super::live_clarification::play_script(&choice.trees[0], 1, None, None);
    assert!(live.last().unwrap().verdict.is_perfect());
    assert!(live.last().unwrap().spec_reviews.is_empty());
    assert_eq!(replies, [(1, answer.to_owned())]);
    let mut retry = choice.trees[0].clone();
    let node = &mut retry.nodes[1];
    let at = node
        .reference_steps
        .iter()
        .position(|step| step.mode == Mode::Ask)
        .unwrap();
    let mut incomplete = node.reference_steps[at].clone();
    incomplete.payload = "2026?".into();
    node.reference_steps.insert(at, incomplete);
    let partial_reply = node.scenario.as_ref().unwrap()
        .ask_grounding.as_ref().unwrap()
        .otherwise_reply.clone().unwrap();
    let (live, replies) = super::live_clarification::play_script(&retry, 1, None, None);
    assert!(
        live.last().unwrap().verdict.is_pass(),
        "{:?}",
        live.last().unwrap()
    );
    assert_eq!(
        replies,
        [
            (1, partial_reply),
            (1, answer.to_owned())
        ]
    );
    choice.trees[0].nodes[1]
        .reference_steps
        .retain(|s| s.mode != Mode::Ask);
    assert!(!run(&choice).episodes[0].nodes[1].verdict.is_pass());
}
