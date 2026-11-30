use super::*;
use crate::procedural_sql::{DispatchFrontier, ReceiptEvidence, WorldPartition};
use portia_sql::{DbTarget, SqlQueryBudget, SqlxMultiDbBackend};

fn check_read_and_mutants(t: &Tracer, turn: Turn) {
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup(&format!("PRAGMA foreign_keys=ON;{}{}", t.ddl(), t.seed()))
        .unwrap();
    for sql in &turn.causal.before_turn_sql {
        db.execute_raw_setup(sql).unwrap();
    }
    let prefix: Vec<_> = turn
        .causal
        .evidence_sql
        .iter()
        .map(|sql| {
            db.query_readonly(sql, SqlQueryBudget::default(), None)
                .unwrap()
                .rows
        })
        .collect();
    if turn.causal.clarification_question.is_some() {
        assert!(!prefix.is_empty() && !turn.reply.is_empty());
        assert!(turn
            .causal
            .ask_grounding
            .as_ref()
            .is_some_and(|g| !g.facts.is_empty()));
    }
    let NodeOracleSpec::ReadQuery { reference_sql, .. } = &turn.oracle else {
        let NodeOracleSpec::CommitWrite {
            causal_probe_sql,
            committed_sql,
            verify_read_sql,
            ..
        } = &turn.oracle
        else {
            panic!("unexpected operational oracle")
        };
        assert!(!db
            .query_readonly(causal_probe_sql, SqlQueryBudget::default(), None)
            .unwrap()
            .rows
            .is_empty());
        db.execute_raw_setup(committed_sql).unwrap();
        db.execute_raw_setup(committed_sql).unwrap();
        assert_eq!(
            db.query_readonly(verify_read_sql, SqlQueryBudget::default(), None)
                .unwrap()
                .rows,
            vec![vec![serde_json::json!(0)]]
        );
        return;
    };
    let query = || {
        db.query_readonly(reference_sql, SqlQueryBudget::default(), None)
            .unwrap()
            .rows
    };
    let baseline = query();
    let mut killed_constant = false;
    for mutant in turn.causal.mutants {
        db.execute_raw_setup("SAVEPOINT variation;").unwrap();
        db.execute_raw_setup(&mutant.sql).unwrap();
        let changed = query();
        killed_constant |= changed != baseline;
        db.execute_raw_setup("ROLLBACK TO variation; RELEASE variation;")
            .unwrap();
        assert_eq!(query(), baseline);
    }
    assert!(
        killed_constant,
        "constant result survived {:?} {:?}: {reference_sql}",
        t.projection, turn.causal.beat
    );
}

#[test]
fn every_dispatch_beat_completes_on_sqlite_and_rejects_a_constant_cursor() {
    for frontier in [
        DispatchFrontier::ShiftComplete,
        DispatchFrontier::IngestLagging,
    ] {
        for observed_miss in [false, true] {
            let t = Tracer::new(
                WorldPartition::CalibrationTrain,
                13,
                DbProjectionOp::Dispatch {
                    frontier,
                    observed_miss,
                },
                155,
            );
            for beat in StoryBeat::ALL {
                check_read_and_mutants(&t, dispatch::turn(&t, beat, frontier, observed_miss));
            }
        }
    }
}

#[test]
fn every_receiving_beat_checks_stock_conservation_and_rejects_a_constant_cursor() {
    for evidence in [
        ReceiptEvidence::LinkedPosted,
        ReceiptEvidence::LinkedMissing,
        ReceiptEvidence::UnlinkedMovement,
        ReceiptEvidence::OffDatabase,
    ] {
        for seed in [12, 13] {
            let t = Tracer::new(
                WorldPartition::CalibrationTrain,
                seed,
                DbProjectionOp::Receiving { evidence },
                155,
            );
            for beat in StoryBeat::ALL {
                check_read_and_mutants(&t, receiving::turn(&t, beat, evidence));
            }
        }
    }
}

#[test]
fn operational_tracer_reference_steps_replay_and_grade_the_live_cursor() {
    use crate::procedural_sql::{
        tree::try_operational_tree, evaluate_node_submission, replay_lineage_on_live_driver,
        CausalWorldState, InteractionChannel, NodeSubmission, TraceSteps,
    };
    let ops = [
        DbProjectionOp::Dispatch {frontier: DispatchFrontier::ShiftComplete,observed_miss:false},
        DbProjectionOp::Dispatch {frontier: DispatchFrontier::ShiftComplete,observed_miss:true},
        DbProjectionOp::Dispatch {frontier: DispatchFrontier::IngestLagging,observed_miss:false},
        DbProjectionOp::Dispatch {frontier: DispatchFrontier::IngestLagging,observed_miss:true},
        DbProjectionOp::Receiving {evidence: ReceiptEvidence::LinkedPosted},
        DbProjectionOp::Receiving {evidence: ReceiptEvidence::LinkedMissing},
        DbProjectionOp::Receiving {evidence: ReceiptEvidence::UnlinkedMovement},
        DbProjectionOp::Receiving {evidence: ReceiptEvidence::OffDatabase},
    ];
    for projection in ops {
        let world=ProceduralSqlWorld::try_from_causal(
            WorldPartition::CalibrationTrain,37,
            CausalWorldState {projection,operational_rows:160u16.try_into().unwrap()}
        ).unwrap();
        let tree=try_operational_tree(world,InteractionChannel::HumanColleague,0).unwrap();
        for node in &tree.nodes {
            let replay=replay_lineage_on_live_driver(&tree,node.node_id())
                .unwrap_or_else(|e|panic!("{projection:?}/{}: {e:#}",node.node_id()));
            let verdict=evaluate_node_submission(&tree.world,node,NodeSubmission::TurnTrace{
                inherited_history:&replay.inherited_history,
                steps:TraceSteps::Recorded(&replay.observed_steps),
                pre_sqlite_path:None,post_sqlite_path:None,
            });
            assert!(verdict.is_perfect(),"{projection:?}/{}: {verdict:?}",node.node_id());
        }
    }
}
