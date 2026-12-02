use super::*;

#[test]
fn checkpoint_rescue_replays_external_update_in_wire_and_physical_child_database() {
    use portia_nursery::procedural_sql::NurseryDialect;
    for dialect in [NurseryDialect::Sqlite, NurseryDialect::Postgres] {
        check_rescued_room(dialect);
    }
}

fn check_rescued_room(dialect: portia_nursery::procedural_sql::NurseryDialect) {
    use portia_nursery::procedural_sql::{
        query_native_relation, tree::try_operational_tree, CausalWorldState, DbProjectionOp,
        InteractionChannel, NurseryDatabaseSweep, ObservedTurnStep, ProceduralSqlWorld, PublicRoomEvidence, WorldPartition,
    };

    // A settled invoice permits the operator to revise the proposal down to the
    // failing production webhook while its healthy staging peer remains enabled.
    let world = ProceduralSqlWorld::from_causal(WorldPartition::HeldOutEval, 77, CausalWorldState {
        projection: DbProjectionOp::Workspace { open_invoice: false, staging_failure: false },
        operational_rows: std::num::NonZeroU16::new(160).unwrap(),
        disturbances: Default::default(),
    });
    let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap().for_dialect(dialect).unwrap();
    let middle = &tree.nodes[1];
    let NodeOracleSpec::CommitWrite {
        committed_sql,
        verify_read_sql,
        ..
    } = &middle.oracle
    else {
        panic!("expected the webhook revision");
    };
    let sweep = NurseryDatabaseSweep::start(dialect).unwrap();
    let room = sweep.world(&tree.world).unwrap().fork().unwrap();
    let db = room.open().unwrap();
    let original = query_native_relation(&db, verify_read_sql).unwrap();
    let events = &middle.scenario.before_turn_sql;
    assert!(!events.is_empty());
    for event in events {
        db.execute_raw_setup(event).unwrap();
    }
    let migrated = query_native_relation(&db, verify_read_sql).unwrap();
    assert_ne!(original, migrated);
    db.execute_raw_setup(committed_sql).unwrap();
    let revised = query_native_relation(&db, verify_read_sql).unwrap();
    assert_ne!(migrated, revised);

    let out = execute_single_scenario_node(
        &tree,
        &tree.nodes[2],
        None,
        &NodeParentFrontier::root(),
        &sweep,
        &ProceduralTreeRunConfig {
            self_check: true, dialect,
            ..Default::default()
        },
        None,
        0,
        None,
    )
    .unwrap();
    assert_eq!(
        out.receipt.lineage,
        crate::nursery_cmd::scenario_tree::LineageContinuity::CheckpointRescued
    );
    assert!(out.receipt.verdict.is_pass(), "{:?}", out.receipt);
    let PublicRoomEvidence { turns, .. } = &out.receipt.inherited_history[1];
    let observed: Vec<_> = turns
        .iter()
        .filter_map(|turn| {
            if !matches!(&turn.action, ObservedTurnStep::Read { sql } if sql == verify_read_sql) {
                return None;
            }
            match portia_sql::session::parse_sql_tool_response_wire(
                turn.observation.as_deref().unwrap(),
            )
            .unwrap()
            {
                portia_sql::session::ParsedSqlToolResponse::ReadOk { relation, .. } => {
                    Some(relation.rows)
                }
                other => panic!("expected webhook read, got {other:?}"),
            }
        })
        .collect();
    assert_eq!(observed, [migrated.rows, revised.rows.clone()]);
    let child = out.next_frontier.physical.unwrap();
    assert_eq!(child.dialect(), dialect);
    let child_db = child.open().unwrap();
    assert_eq!(
        query_native_relation(&child_db, verify_read_sql).unwrap(),
        revised
    );
}

#[test]
fn sibling_writes_preserve_the_parent_sqlite_and_regrade_uses_the_observed_checkpoint() {
    use portia_nursery::procedural_sql::{
        query_sqlite_relation, tree::try_operational_tree, CausalWorldState, DbProjectionOp,
        InteractionChannel, ProceduralSqlWorld, WorldPartition,
    };
    let channel = InteractionChannel::HumanColleague;
    let world = ProceduralSqlWorld::from_causal(WorldPartition::HeldOutEval, 77, CausalWorldState {
        projection: DbProjectionOp::Workspace { open_invoice: false, staging_failure: false },
        operational_rows: std::num::NonZeroU16::new(160).unwrap(),
        disturbances: Default::default(),
    });
    let mut tree = try_operational_tree(world, channel, 0).unwrap();
    assert_eq!(tree.nodes.len(), 3);
    let mut sibling = tree.nodes[1].clone();
    sibling.coord.node_id = 3;
    sibling.coord.branch_slot = 1;
    let mut descendant = tree.nodes[2].clone();
    descendant.coord.node_id = 4;
    descendant.coord.parent_node_id = Some(3);
    tree.nodes.extend([sibling, descendant]);
    tree.branch_factor = 2;
    tree.validate_topology().unwrap();
    let NodeOracleSpec::CommitWrite { initial_write_sql, committed_sql, verify_read_sql, .. } = &tree.nodes[1].oracle
        else { panic!("workspace complication must revise a write") };

    let db = tree.world.open_in_memory().unwrap();
    let original = query_sqlite_relation(&db, verify_read_sql).unwrap();
    for change in &tree.nodes[1].scenario.before_turn_sql {
        db.execute_raw_setup(change).unwrap();
    }
    db.execute_raw_setup(committed_sql).unwrap();
    let expected = query_sqlite_relation(&db, verify_read_sql).unwrap();

    // The candidate ignores the narrower operator revision and commits its original,
    // broader proposal. Keep the registered checkpoint pristine for the rescued child.
    let mut attempted = tree.nodes[3].clone();
    attempted.reference_steps.iter_mut()
        .find(|step| step.payload == *committed_sql)
        .expect("approved revision in the public transcript").payload.clone_from(initial_write_sql);
    let config = ProceduralTreeRunConfig { self_check: true, structural_only: true, ..Default::default() };
    let sweep = portia_nursery::procedural_sql::NurseryDatabaseSweep::start(Default::default()).unwrap();
    let run = |node, parent: &NodeParentFrontier| execute_single_scenario_node(
        &tree, node, None, parent, &sweep, &config, None, 0,
        None,
    ).unwrap();
    let parent = run(&tree.nodes[0], &NodeParentFrontier::root());
    let failed = run(&attempted, &parent.next_frontier);
    let cleared = run(&tree.nodes[1], &parent.next_frontier);
    let rescued = run(&tree.nodes[4], &failed.next_frontier);
    let page = |frontier: &NodeParentFrontier| {
        let db = frontier.physical.as_ref().unwrap().open().unwrap();
        query_sqlite_relation(&db, verify_read_sql).unwrap()
    };
    assert!(!failed.receipt.verdict.is_pass());
    assert!(cleared.receipt.verdict.is_pass(), "{:?}", cleared.receipt.verdict);
    assert!(rescued.receipt.verdict.is_pass(), "{:?}", rescued.receipt.verdict);
    assert_eq!(page(&parent.next_frontier), original);
    assert_ne!(page(&failed.next_frontier), expected);
    assert_eq!(page(&cleared.next_frontier), expected);
    assert_eq!(page(&rescued.next_frontier), expected);
    assert_eq!(rescued.receipt.lineage, crate::nursery_cmd::scenario_tree::LineageContinuity::CheckpointRescued);

    let bank = NurseryScenarioBankJson {
        surface: None, schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
        partition: tree.world.partition(), channel, seed: 77, luna_seal: None,
        selected_prompt_surface: None, rewriter_model: None, trees: vec![tree],
        canonical_intents_by_tree: Default::default(),
    };
    let mut report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        loaded_bank: Some(bank.clone()), self_check: true, structural_only: true, jobs: 1, ..Default::default()
    }).unwrap();
    for observed in [failed.receipt, rescued.receipt] {
        let slot = report.episodes[0].nodes.iter_mut().find(|rec| rec.node_id == observed.node_id).unwrap();
        *slot = observed;
    }
    let regraded = crate::nursery_cmd::scenario_tree::regrade_report_with_bank(report, &bank).unwrap();
    let nodes = &regraded.episodes[0].nodes;
    let grade = |id| nodes.iter().find(|rec| rec.node_id == id).unwrap();
    assert!(grade(1).verdict.is_pass() && grade(1).lineage.unbroken());
    assert!(!grade(3).verdict.is_pass());
    assert!(grade(4).verdict.is_pass());
    assert_eq!(grade(4).lineage, crate::nursery_cmd::scenario_tree::LineageContinuity::CheckpointRescued);
}
