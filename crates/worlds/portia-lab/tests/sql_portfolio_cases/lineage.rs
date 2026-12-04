use portia_lab::nursery_cmd::scenario_tree::{LineageContinuity, ProceduralTreeRunConfig};
use portia_lab::test_support::{execute_single_scenario_node, NodeParentFrontier};
use portia_nursery::procedural_sql::NodeOracleSpec;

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
        LineageContinuity::CheckpointRescued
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
