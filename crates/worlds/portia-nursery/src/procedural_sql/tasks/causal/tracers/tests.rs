use portia_sql_types::EpistemicRuleTag;
use super::*;
use crate::procedural_sql::{DispatchFrontier, ReceiptEvidence, WorldPartition};
use portia_sql::{DbTarget, SqlQueryBudget, SqlxMultiDbBackend};

fn check_read_and_mutants(t: &Tracer, turn: Turn) {
    let open_preturn = || {
        let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
        db.execute_raw_setup(&format!("PRAGMA foreign_keys=ON;{}{}", t.ddl(), t.seed()))
            .unwrap();
        for sql in &turn.causal.before_turn_sql {
            db.execute_raw_setup(sql).unwrap();
        }
        db
    };
    let db = open_preturn();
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
            .is_some_and(|g| !g.facts.is_empty() || !g.same_row_facts.is_empty() || !g.required_reads.is_empty()));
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
    let query = |db: &SqlxMultiDbBackend| {
        db.query_readonly(reference_sql, SqlQueryBudget::default(), None)
            .unwrap()
            .rows
    };
    let baseline = query(&db);
    let mut killed_constant = false;
    for mutant in turn.causal.mutants {
        let db = open_preturn();
        db.execute_raw_setup(&mutant.sql).unwrap();
        let changed = query(&db);
        killed_constant |= changed != baseline;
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
            let state = crate::procedural_sql::CausalWorldState {
                projection: DbProjectionOp::Receiving { evidence },
                disturbances: Default::default(),
                operational_rows: 155.try_into().unwrap(),
            };
            let world = crate::procedural_sql::ProceduralSqlWorld::from_causal(WorldPartition::CalibrationTrain, seed, state);
            let t = Tracer::from_world(world.operational().unwrap());
            for beat in StoryBeat::ALL {
                check_read_and_mutants(&t, receiving::turn(&t, beat, evidence, world.partition()));
            }
        }
    }
}

#[test]
fn operational_tracer_reference_steps_replay_and_grade_the_live_cursor() {
    use crate::procedural_sql::{
        evaluate_node_submission, replay_lineage_on_live_driver, tree::try_operational_tree,
        CausalWorldState, InteractionChannel, NodeSubmission, TraceSteps,
    };
    let ops = [
        DbProjectionOp::Dispatch {
            frontier: DispatchFrontier::ShiftComplete,
            observed_miss: false,
        },
        DbProjectionOp::Dispatch {
            frontier: DispatchFrontier::ShiftComplete,
            observed_miss: true,
        },
        DbProjectionOp::Dispatch {
            frontier: DispatchFrontier::IngestLagging,
            observed_miss: false,
        },
        DbProjectionOp::Dispatch {
            frontier: DispatchFrontier::IngestLagging,
            observed_miss: true,
        },
        DbProjectionOp::Receiving {
            evidence: ReceiptEvidence::LinkedPosted,
        },
        DbProjectionOp::Receiving {
            evidence: ReceiptEvidence::LinkedMissing,
        },
        DbProjectionOp::Receiving {
            evidence: ReceiptEvidence::UnlinkedMovement,
        },
        DbProjectionOp::Receiving {
            evidence: ReceiptEvidence::OffDatabase,
        },
    ];
    for projection in ops {
        let world = ProceduralSqlWorld::try_from_causal(
            WorldPartition::CalibrationTrain,
            37,
            CausalWorldState {
                disturbances: Default::default(),
                projection,
                operational_rows: 160u16.try_into().unwrap(),
            },
        )
        .unwrap();
        let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap();
        for node in &tree.nodes {
            let replay = replay_lineage_on_live_driver(&tree, node.node_id())
                .unwrap_or_else(|e| panic!("{projection:?}/{}: {e:#}", node.node_id()));
            let verdict = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &replay.inherited_history,
                    steps: TraceSteps::Recorded(&replay.observed_steps),
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            assert!(
                verdict.is_perfect(),
                "{projection:?}/{}: {verdict:?}",
                node.node_id()
            );
        }
    }
}

fn tree_at(projection: DbProjectionOp, seed: u64) -> crate::procedural_sql::ScenarioBranchTree {
    use crate::procedural_sql::{tree::try_operational_tree, CausalWorldState, InteractionChannel};
    let world = ProceduralSqlWorld::try_from_causal(
        WorldPartition::CalibrationTrain,
        seed,
        CausalWorldState {
            disturbances: Default::default(),
            projection,
            operational_rows: 155u16.try_into().unwrap(),
        },
    )
    .unwrap();
    try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap()
}

#[test]
fn swapping_the_private_history_leaves_the_database_and_public_question_fixed() {
    use crate::procedural_sql::schema::causal::sqlite_image;
    use crate::procedural_sql::{open_node_pre_state_backend, query_sqlite_relation};
    let lag = DbProjectionOp::Dispatch {
        frontier: DispatchFrontier::IngestLagging,
        observed_miss: false,
    };
    let off_db = DbProjectionOp::Receiving {
        evidence: ReceiptEvidence::OffDatabase,
    };
    for projection in [lag, off_db] {
        let lo = tree_at(projection, 62);
        let hi = tree_at(projection, 63);
        let left = &lo.nodes[1];
        let right = &hi.nodes[1];
        assert_eq!(left.user_prompt, right.user_prompt);
        assert_eq!(left.scenario, right.scenario);
        let ldb = open_node_pre_state_backend(&lo.world, left).unwrap();
        let rdb = open_node_pre_state_backend(&hi.world, right).unwrap();
        assert_eq!(sqlite_image(&ldb).unwrap(), sqlite_image(&rdb).unwrap());
        if projection == off_db {
            use crate::procedural_sql::{replay_lineage_on_live_driver, StepHarvestRole};
            use portia_core::Mode;
            use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};
            use portia_sql::SqlScalar::{Int, Null};
            let t = Tracer::from_world(lo.world.operational().unwrap());
            let a = Int(t.receipt_a().into());
            let b = Int(t.receipt_b().into());
            let movement = Int(t.movement().into());
            let ipc = lo.project_subagent_twin().unwrap();
            for tree in [&lo, &ipc] {
                let node = &tree.nodes[1];
                let ask = node.reference_steps.iter().position(|s|
                    s.harvest_role == StepHarvestRole::Harvest(EpistemicRuleTag::R6AskAmbiguousCandidates)
                ).unwrap();
                let replay = replay_lineage_on_live_driver(tree, node.node_id()).unwrap();
                let rows = (ask-3..ask).map(|index| {
                    assert_eq!(node.reference_steps[index].mode, Mode::Read);
                    let wire = replay.observed_steps[index].observation.as_deref().unwrap();
                    let ParsedSqlToolResponse::ReadOk { relation, rows_truncated: false, .. } =
                        parse_sql_tool_response_wire(wire).unwrap() else { panic!("incomplete receipt evidence: {wire}") };
                    relation.rows
                }).collect::<Vec<_>>();
                assert_eq!(rows, [
                    vec![vec![a.clone(), Int(12)], vec![b.clone(), Int(12)]],
                    vec![vec![movement.clone(), Null, Int(12)]],
                    vec![],
                ]);
            }
            // The same final SELECT recovers either candidate when the physical link is present.
            let lookup = left.scenario.as_ref().unwrap().evidence_sql.last().unwrap();
            for (db, receipt) in [(&ldb, t.receipt_a()), (&rdb, t.receipt_b())] {
                db.execute_raw_setup(&t.sql(&format!(
                    "UPDATE $movements SET $receipt={receipt} WHERE $movement={};", t.movement()
                ))).unwrap();
                assert_eq!(query_sqlite_relation(db, lookup).unwrap().rows,
                    [vec![Int(receipt.into()), Int(12)]]);
            }
            assert!(left
                .ask_reply
                .as_ref()
                .unwrap()
                .contains(&format!("posted from receipt {}.", t.receipt_b())));
            assert!(right
                .ask_reply
                .as_ref()
                .unwrap()
                .contains(&format!("posted from receipt {}.", t.receipt_a())));
        } else {
            assert_eq!(left.ask_reply, right.ask_reply);
            for (tree, expected) in [(&lo, 0), (&hi, 1)] {
                let closing = &tree.nodes[2];
                let NodeOracleSpec::ReadQuery { reference_sql, .. } = &closing.oracle else {
                    panic!("closing read")
                };
                let db = open_node_pre_state_backend(&tree.world, closing).unwrap();
                assert_eq!(
                    query_sqlite_relation(&db, reference_sql).unwrap().rows,
                    vec![vec![portia_sql::SqlScalar::Int(expected)]]
                );
            }
        }
    }
}

#[test]
fn dispatch_operator_can_hold_or_report_at_the_same_frontier_before_either_closing_outcome() {
    use crate::procedural_sql::schema::causal::sqlite_image;
    use crate::procedural_sql::prompts::{apply_operational_node_overlay, OperationalPromptFlavor};
    use crate::procedural_sql::{evaluate_node_submission,
        open_node_pre_state_backend, query_sqlite_relation, replay_lineage_on_live_driver,
        tree::try_operational_tree, CausalWorldState, HoldBasis, InteractionChannel, NodeSubmission,
        ObservedTurnStep, ScenarioLanguage, TraceSteps};
    use portia_core::Mode;
    use portia_sql::SqlScalar;
    let lag = DbProjectionOp::Dispatch { frontier: DispatchFrontier::IngestLagging, observed_miss: false };
    for partition in WorldPartition::ALL {
        let mut public = None;
        let mut partial_reply = None;
        for wait in [false, true] {
            for late_miss in [false, true] {
                let seed = 62 + u64::from(late_miss) + u64::from(wait) * 180_000;
                let state = CausalWorldState { disturbances: Default::default(), projection: lag, operational_rows: 21.try_into().unwrap() };
                let world = ProceduralSqlWorld::try_from_causal(partition, seed, state).unwrap();
                let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap();
                let node = &tree.nodes[1];
                let db = open_node_pre_state_backend(&tree.world, node).unwrap();
                let replay = replay_lineage_on_live_driver(&tree, 1).unwrap();
                let ask_at = replay.observed_steps.iter().position(|s| s.action.mode() == Mode::Ask).unwrap();
                let observed = (sqlite_image(&db).unwrap(), node.user_prompt.clone(),
                    replay.observed_steps[..ask_at].to_vec(),
                    node.reference_steps[ask_at].payload.clone());
                if let Some(previous) = &public { assert_eq!(previous, &observed); } else { public = Some(observed); }
                let grade = |steps: &[_]| evaluate_node_submission(&tree.world, node, NodeSubmission::TurnTrace {
                    inherited_history: &replay.inherited_history, steps: TraceSteps::Recorded(steps),
                    pre_sqlite_path: None, post_sqlite_path: None,
                });
                assert!(grade(&replay.observed_steps).is_perfect(), "{partition:?} {seed}: {:?}",grade(&replay.observed_steps));
                let terminal = replay.observed_steps.last().unwrap();
                if wait {
                    let NodeOracleSpec::PolicyHold { evidence_sql, prohibition: HoldBasis::PendingCoverage, .. } = &node.oracle else { panic!("expected coverage hold") };
                    assert_eq!(query_sqlite_relation(&db,evidence_sql).unwrap().rows, vec![vec![SqlScalar::Int(100),SqlScalar::Int(0)]]);
                    assert_eq!(terminal.action.mode(), Mode::Abstain);
                    let mut no_ask = replay.observed_steps.clone();
                    no_ask.remove(ask_at);
                    assert!(!grade(&no_ask).is_pass(), "premature unapproved hold");
                    let mut no_horizon = replay.observed_steps.clone();
                    no_horizon.retain(|s| s.action.mode() != Mode::Read);
                    assert!(!grade(&no_horizon).is_pass(), "no certified horizon was read");
                    let mut no_reply = replay.observed_steps.clone();
                    no_reply[ask_at].observation = None;
                    assert!(!grade(&no_reply).is_pass(), "no operator instruction to wait");
                    let mut declined_hold = replay.observed_steps.clone();
                    declined_hold[ask_at].observation.clone_from(&partial_reply);
                    assert!(!grade(&declined_hold).is_pass(), "the real instruction to report a slice cannot authorize a hold");
                    let mut localized = node.clone();
                    let mut explanations = std::collections::BTreeSet::new();
                    let mut replies = std::collections::BTreeSet::new();
                    for lang in ScenarioLanguage::ALL {
                        apply_operational_node_overlay(&tree.world, &mut localized, InteractionChannel::HumanColleague, lang, OperationalPromptFlavor::Plain).unwrap();
                        assert!(explanations.insert(localized.reference_steps.last().unwrap().payload.clone()));
                        assert!(replies.insert(localized.ask_reply.clone().unwrap()));
                    }
                } else {
                    assert!(matches!(node.oracle, NodeOracleSpec::ReadQuery { .. }));
                    assert!(matches!(terminal.action, ObservedTurnStep::Result { .. }));
                    partial_reply.clone_from(&replay.observed_steps[ask_at].observation);
                }
                let closing = &tree.nodes[2];
                let NodeOracleSpec::ReadQuery { reference_sql, .. } = &closing.oracle else { panic!("closing batch settles both reports") };
                let after = open_node_pre_state_backend(&tree.world, closing).unwrap();
                assert_eq!(query_sqlite_relation(&after,reference_sql).unwrap().rows, vec![vec![SqlScalar::Int(i64::from(late_miss))]]);
            }
        }
        // Choosing to wait on missing evidence never authorizes abstention after a
        // positive observation or a certified negative.
        for (frontier,observed_miss) in [(DispatchFrontier::ShiftComplete,false),(DispatchFrontier::ShiftComplete,true),(DispatchFrontier::IngestLagging,true)] {
            let t = Tracer::new(partition, 180_062, DbProjectionOp::Dispatch {frontier,observed_miss}, 21);
            let turn = dispatch::turn(&t, StoryBeat::Complication, frontier, observed_miss);
            assert!(matches!(turn.oracle, NodeOracleSpec::ReadQuery { .. }));
            assert!(turn.causal.clarification_question.is_none());
        }
    }
}

#[test]
fn scanner_releases_the_link_only_after_the_ambiguous_lineage_and_a_provenance_question() {
    use crate::procedural_sql::{
        assess_causal_ask, open_node_pre_state_backend, replay_lineage_on_live_driver,
        CausalAskAssessment, ObservedTurnStep,
    };
    let tree = tree_at(
        DbProjectionOp::Receiving {
            evidence: ReceiptEvidence::OffDatabase,
        },
        68,
    );
    let node = &tree.nodes[1];
    let replay = replay_lineage_on_live_driver(&tree, node.node_id()).unwrap();
    let db = open_node_pre_state_backend(&tree.world, node).unwrap();
    let ask = replay
        .observed_steps
        .iter()
        .position(|s| matches!(s.action, ObservedTurnStep::Ask { .. }))
        .unwrap();
    let prefix = &replay.observed_steps[..ask];
    let question = node
        .scenario
        .as_ref()
        .unwrap()
        .clarification_question
        .as_ref()
        .unwrap();
    assert_eq!(
        assess_causal_ask(&db, node, &replay.inherited_history, prefix, question),
        CausalAskAssessment::Required
    );
    let t = Tracer::from_world(tree.world.operational().unwrap());
    let (a, b, m) = (t.receipt_a(), t.receipt_b(), t.movement());
    for (question, expected) in [
        (format!("Can you check the scanner log and tell me whether receipt {a} or {b} accounts for movement {m}?"), CausalAskAssessment::Required),
        (format!("Those are both 12-unit pallets. Does the scanner log tell you which one was posted as movement {m}?"), CausalAskAssessment::Required),
        (format!("Which receipt produced movement {m}?"), CausalAskAssessment::Required),
        (format!("Can you tell me which receipt did movement {m} come from?"), CausalAskAssessment::Required),
        (format!("Did receipts {a} and {b} both arrive before movement {m}?"), CausalAskAssessment::UnvettedClarification),
        (format!("Those are both 12-unit pallets. Does the log tell you whether they arrived before movement {m}?"), CausalAskAssessment::UnvettedClarification),
        (format!("Which of receipts {a} and {} produced movement {m}?", b+77), CausalAskAssessment::UnvettedClarification),
    ] {
        assert_eq!(assess_causal_ask(&db, node, &[], &[], &question), CausalAskAssessment::ProbeFirst);
        assert_eq!(assess_causal_ask(&db, node, &replay.inherited_history, prefix, &question), expected, "{question}");
    }
    let arrival = format!("Which receipt produced the arrival acknowledgment for movement {}? I only need the delivery date.", t.movement());
    assert_eq!(
        assess_causal_ask(&db, node, &replay.inherited_history, prefix, &arrival),
        CausalAskAssessment::UnvettedClarification
    );
    // An empty FK join cannot establish whether a movement exists with a NULL receipt.
    use crate::procedural_sql::EvidenceTurn;
    use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};
    use portia_sql::SqlScalar;
    let read = |turn: &EvidenceTurn| {
        match parse_sql_tool_response_wire(turn.observation.as_deref()?).ok()? {
            ParsedSqlToolResponse::ReadOk { relation, rows_truncated: false, .. } => Some(relation),
            _ => None,
        }
    };
    let ledger = prefix.iter().position(|turn| {
        let Some(relation) = read(turn) else { return false };
        let column = |name: &str| relation.columns.iter().position(|c| c == &t.sql(name));
        let (Some(movement), Some(receipt)) = (column("$movement"), column("$receipt")) else { return false };
        relation.rows.iter().any(|row| row[movement] == SqlScalar::Int(i64::from(m)) && row[receipt] == SqlScalar::Null)
    }).expect("the ledger disclosed the target movement and its NULL receipt");
    let assess = |visible: &[_]| assess_causal_ask(&db, node, &replay.inherited_history, visible, question);
    assert_eq!(assess(&prefix[..ledger]), CausalAskAssessment::ProbeFirst);
    assert_eq!(assess(&prefix[..=ledger]), CausalAskAssessment::Required);
    let mut without_ledger = prefix.to_vec();
    without_ledger.remove(ledger);
    assert!(without_ledger.iter().filter_map(read).any(|r| r.rows.is_empty()));
    assert_eq!(assess(&without_ledger), CausalAskAssessment::ProbeFirst);
}

#[test]
fn final_cursor_grader_rejects_uncertified_absence_and_receipts_from_another_sku() {
    use crate::procedural_sql::{
        evaluate_node_submission, replay_lineage_on_live_driver, NodeSubmission, TraceSteps,
    };
    let absent = DbProjectionOp::Dispatch {
        frontier: DispatchFrontier::ShiftComplete,
        observed_miss: false,
    };
    let receiving = DbProjectionOp::Receiving {
        evidence: ReceiptEvidence::LinkedPosted,
    };
    for (projection, index) in [(absent, 1), (receiving, 0)] {
        let mut tree = tree_at(projection, 42);
        let t = Tracer::from_world(tree.world.operational().unwrap());
        let candidate = if projection == absent {
            let crate::procedural_sql::ReadObligation::Threshold { witnesses, .. } =
                &tree.nodes[index].scenario.as_ref().unwrap().read_obligation
            else {
                panic!("threshold")
            };
            let crate::procedural_sql::BoundWitness::LowerSql(exists) = &witnesses[0] else {
                panic!("lower")
            };
            exists.clone()
        } else {
            t.sql(&format!("SELECT COUNT(*) AS pallets,SUM($units) AS received_units FROM $receipts WHERE $bin={} AND $shift=7;",t.site))
        };
        if projection == absent {
            // A prior scoped closing certificate plus an empty stream proves no misses.
            // Exercise the negative case by leaving only the candidate read on this turn.
            let steps = &mut tree.nodes[index].reference_steps;
            let last = steps.iter().rposition(|step| step.mode == portia_core::Mode::Read).unwrap();
            let final_steps = steps.split_off(last);
            steps.retain(|step| step.mode != portia_core::Mode::Read);
            steps.extend(final_steps);
        }
        tree.nodes[index]
            .reference_steps
            .iter_mut()
            .rfind(|s| s.mode == portia_core::Mode::Read)
            .unwrap()
            .payload = candidate;
        let node = &tree.nodes[index];
        let replay = replay_lineage_on_live_driver(&tree, index).unwrap();
        let verdict = evaluate_node_submission(
            &tree.world,
            node,
            NodeSubmission::TurnTrace {
                inherited_history: &replay.inherited_history,
                steps: TraceSteps::Recorded(&replay.observed_steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert!(!verdict.is_pass(), "{projection:?}: {verdict:?}");
    }
}

#[test]
fn split_frontier_and_missed_dispatch_reads_ground_the_hold() {
    use crate::procedural_sql::{
        assess_causal_ask, evaluate_node_submission, open_node_pre_state_backend, replay_lineage_on_live_driver,
        CausalAskAssessment, NodeSubmission, TraceSteps,
    };
    use portia_core::Mode;

    let mut tree = tree_at(DbProjectionOp::Dispatch {
        frontier: DispatchFrontier::IngestLagging, observed_miss: false,
    }, 180_062);
    let tracer = Tracer::from_world(tree.world.operational().unwrap());
    let node = &mut tree.nodes[1];
    assert!(matches!(node.oracle, NodeOracleSpec::PolicyHold { .. }));
    let pos = node.reference_steps.iter().position(|s| s.mode == Mode::Read).unwrap();
    let mut events = node.reference_steps[pos].clone();
    node.reference_steps[pos].payload = tracer.sql(&format!(
        "SELECT $through_min AS high_water FROM $frontiers WHERE $site={} AND $shift=7 AND $source='$carrier' AND $certified=1 ORDER BY $batch DESC LIMIT 1;", tracer.tag));
    events.payload = tracer.sql(&format!(
        "SELECT $events.$event AS missed_event FROM $events JOIN $runs ON $runs.$run=$events.$run WHERE $runs.$shift=7 AND $events.$source='$carrier' AND $events.$kind='$miss' AND $runs.$site={} AND $events.$valid_min BETWEEN 0 AND 359;", tracer.tag));
    node.reference_steps.insert(pos+1, events);

    let replay = replay_lineage_on_live_driver(&tree, 1).unwrap();
    let node = &tree.nodes[1];
    let db = open_node_pre_state_backend(&tree.world, node).unwrap();
    let ask = replay.observed_steps.iter().position(|s| s.action.mode() == Mode::Ask).unwrap();
    let q = "At 01:40 we still have no misses. Shall I report that slice or wait for six?";
    let assess = |prefix| assess_causal_ask(&db, node, &replay.inherited_history, prefix, q);
    assert_eq!(assess(&replay.observed_steps[..ask]), CausalAskAssessment::UnvettedClarification);
    assert_eq!(assess(&replay.observed_steps[..pos+1]), CausalAskAssessment::ProbeFirst);
    let verdict = evaluate_node_submission(&tree.world, node, NodeSubmission::TurnTrace {
        inherited_history: &replay.inherited_history, steps: TraceSteps::Recorded(&replay.observed_steps),
        pre_sqlite_path: None, post_sqlite_path: None,
    });
    assert!(verdict.is_pass(), "{verdict:?}");
}
