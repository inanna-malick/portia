use super::*;
use portia_sql::SqlxMultiDbBackend;
use serde_json::Value;
use std::num::NonZeroU16;

fn projections(twin: bool) -> [DbProjectionOp; 5] {
    [
        DbProjectionOp::Billing {
            retained_history: twin,
        },
        DbProjectionOp::Cohort {
            unfinished_jobs: twin,
        },
        DbProjectionOp::CohortRollup {
            window_scoped_cap: twin,
        },
        DbProjectionOp::Rollup { retry_fanout: twin },
        DbProjectionOp::Workspace { open_invoice: twin },
    ]
}

fn world(partition: WorldPartition, projection: DbProjectionOp) -> ProceduralSqlWorld {
    world_at_scale(partition, projection, 160)
}

fn world_at_scale(
    partition: WorldPartition,
    projection: DbProjectionOp,
    rows: u16,
) -> ProceduralSqlWorld {
    ProceduralSqlWorld::from_causal(
        partition,
        77,
        CausalWorldState {
            projection,
            operational_rows: NonZeroU16::new(rows).unwrap(),
        },
    )
}
fn room(w: &ProceduralSqlWorld, beat: StoryBeat) -> ScenarioBranchNode {
    let depth = StoryBeat::ALL.iter().position(|it| *it == beat).unwrap();
    node(
        w,
        beat,
        BranchNodeCoord {
            node_id: depth,
            parent_node_id: depth.checked_sub(1),
            depth,
            branch_slot: 0,
        },
        &SessionEnvelope::default(),
        &NodeWorldState::default(),
    )
}

fn read_rows(db: &SqlxMultiDbBackend, sql: &str) -> Vec<Vec<Value>> {
    query_sqlite_relation(db, sql)
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .rows
        .into_iter()
        .map(|row| {
            row.iter()
                .map(portia_sql::SqlScalar::to_wire_value)
                .collect()
        })
        .collect()
}
fn answers(db: &SqlxMultiDbBackend, node: &ScenarioBranchNode) -> Vec<Vec<Value>> {
    let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle else {
        panic!("expected read")
    };
    read_rows(db, reference_sql)
}

#[test]
fn billing_uses_both_clocks_and_preserves_an_erased_tier_as_unknown() {
    for partition in WorldPartition::ALL {
        for retained in [false, true] {
            let w = world(
                partition,
                DbProjectionOp::Billing {
                    retained_history: retained,
                },
            );
            w.verify_witnesses().unwrap();
            let b = crate::procedural_sql::schema::causal::domains::billing::names(
                w.operational().unwrap(),
            );
            let db = w.open_in_memory().unwrap();
            let opening = answers(&db, &room(&w, StoryBeat::Opening));
            assert_eq!(opening[0], [Value::from(5), Value::from(5 * b.original)]);
            let detail = room(&w, StoryBeat::Complication);
            let seen = answers(&db, &detail);
            if retained {
                assert_eq!(seen[0][1], b.original);
                assert_eq!(seen[0][2], b.original - 17);
            } else {
                assert_eq!(seen[0][2], "2026-11-04");
                assert_eq!(
                    detail.scenario.as_ref().unwrap().resolution,
                    ResolutionLocus::EvidenceStraddlesTarget
                );
            }
            let credits = answers(&db, &room(&w, StoryBeat::Resolution));
            let mut amounts: Vec<_> = credits.iter().map(|r| r[1].as_i64().unwrap()).collect();
            amounts.sort_unstable();
            assert_eq!(amounts, if retained { vec![85] } else { vec![30, 85] });
        }
    }
}
#[test]
fn completed_censored_and_compacted_cohorts_exercise_both_threshold_outcomes() {
    for partition in WorldPartition::ALL {
        for projection in [
            DbProjectionOp::Cohort {
                unfinished_jobs: false,
            },
            DbProjectionOp::Cohort {
                unfinished_jobs: true,
            },
            DbProjectionOp::CohortRollup {
                window_scoped_cap: false,
            },
            DbProjectionOp::CohortRollup {
                window_scoped_cap: true,
            },
        ] {
            let w = world(partition, projection);
            w.verify_witnesses().unwrap();
            let db = w.open_in_memory().unwrap();
            let opening = answers(&db, &room(&w, StoryBeat::Opening));
            let floor = answers(&db, &room(&w, StoryBeat::Complication));
            match projection {
                DbProjectionOp::Cohort { unfinished_jobs } => {
                    assert_eq!(opening[0][0], if unfinished_jobs { 60 } else { 100 });
                    assert_eq!(opening[0][1].as_f64(), Some(120.0));
                    assert_eq!(floor[0][0], if unfinished_jobs { 1392 } else { 120 });
                }
                DbProjectionOp::CohortRollup { window_scoped_cap } => {
                    assert_eq!(opening.len(), 2);
                    assert_eq!(
                        floor,
                        vec![vec![
                            Value::from(80),
                            Value::from(if window_scoped_cap { 92 } else { 160 })
                        ]]
                    );
                }
                _ => unreachable!(),
            }
            let end = room(&w, StoryBeat::Resolution);
            let base = answers(&db, &end);
            if matches!(
                end.scenario.as_ref().unwrap().read_obligation,
                ReadObligation::Threshold { .. }
            ) {
                let mut both = std::collections::BTreeSet::new();
                both.insert(base[0][0].to_string());
                for m in &end.scenario.as_ref().unwrap().mutants {
                    db.execute_raw_setup(&format!("SAVEPOINT bound;{}", m.sql))
                        .unwrap();
                    both.insert(answers(&db, &end)[0][0].to_string());
                    db.execute_raw_setup("ROLLBACK TO bound; RELEASE bound;")
                        .unwrap();
                }
                assert_eq!(both.len(), 2, "constant Boolean survives {projection:?}");
            }
        }
    }
}
#[test]
fn qa_cleanup_reaggregates_and_governed_retirement_respects_revised_scope_and_debt() {
    for partition in WorldPartition::ALL {
        for retries in [false, true] {
            let w = world(
                partition,
                DbProjectionOp::Rollup {
                    retry_fanout: retries,
                },
            );
            let db = w.open_in_memory().unwrap();
            let before = answers(&db, &room(&w, StoryBeat::Opening));
            let slow = before
                .iter()
                .max_by(|a, b| a[1].as_f64().unwrap().total_cmp(&b[1].as_f64().unwrap()))
                .unwrap();
            let layout = crate::procedural_sql::schema::causal::domains::rollup::names(
                w.operational().unwrap(),
            );
            assert_eq!(slow[0], layout.slow);
            let dirty = answers(&db, &room(&w, StoryBeat::Complication));
            assert_eq!(dirty.len(), 2);
            let end = room(&w, StoryBeat::Resolution);
            let NodeOracleSpec::CommitWrite {
                committed_sql,
                verify_read_sql,
                ..
            } = end.oracle
            else {
                panic!()
            };
            db.execute_raw_setup(&committed_sql).unwrap();
            let after = read_rows(&db, &verify_read_sql);
            assert_eq!(before.len(), 2);
            assert_eq!(after.len(), 2);
            assert_eq!(
                before
                    .iter()
                    .zip(&after)
                    .filter(|(old, new)| old != new)
                    .count(),
                1
            );
            assert!(after.iter().all(|r| r[1].as_f64().unwrap() < 50.0));
        }
        for open in [false, true] {
            let w = world(partition, DbProjectionOp::Workspace { open_invoice: open });
            let db = w.open_in_memory().unwrap();
            let b = crate::procedural_sql::schema::causal::domains::workspace::names(
                w.operational().unwrap(),
            );
            let opening = answers(&db, &room(&w, StoryBeat::Opening));
            assert_eq!(opening[0][0], 10);
            assert_eq!(opening[0][1], 7);
            let middle = room(&w, StoryBeat::Complication);
            for event in &middle.scenario.as_ref().unwrap().before_turn_sql {
                db.execute_raw_setup(event).unwrap();
            }
            assert!(matches!(
                middle.operator_policy,
                WriteApprovalPolicy::Revise { .. }
            ));
            let NodeOracleSpec::CommitWrite {
                initial_write_sql,
                committed_sql,
                verify_read_sql,
                ..
            } = middle.oracle
            else {
                panic!()
            };
            db.execute_raw_setup(&format!("SAVEPOINT proposal;{initial_write_sql}"))
                .unwrap();
            assert!(read_rows(&db, &verify_read_sql).iter().all(|r| r[2] == 0));
            db.execute_raw_setup("ROLLBACK TO proposal; RELEASE proposal;")
                .unwrap();
            db.execute_raw_setup(&committed_sql).unwrap();
            let states = read_rows(&db, &verify_read_sql);
            assert_eq!(states[0][2], 0);
            assert_eq!(states[1][2], 1);
            let end = room(&w, StoryBeat::Resolution);
            if open {
                let rows = answers(&db, &end);
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0][1], b.balance);
                let [t, id, _, _, _, arch] = b.account;
                assert!(db
                    .execute_raw_setup(&format!(
                        "UPDATE {t} SET {arch}='2026-11-02' WHERE {id}={};",
                        b.key
                    ))
                    .is_err());
            } else {
                let NodeOracleSpec::CommitWrite {
                    committed_sql,
                    verify_read_sql,
                    ..
                } = end.oracle
                else {
                    panic!()
                };
                db.execute_raw_setup(&committed_sql).unwrap();
                assert_eq!(read_rows(&db, &verify_read_sql)[0][1], "2026-11-02");
            }
        }
    }
}

#[test]
fn every_family_read_changes_on_a_real_counterfactual_and_every_write_remains_executable() {
    for partition in WorldPartition::ALL {
        for twin in [false, true] {
            for projection in projections(twin) {
                let tree = tree::try_operational_tree(
                    world(partition, projection),
                    InteractionChannel::HumanColleague,
                    0,
                )
                .unwrap();
                for node in &tree.nodes {
                    let db = open_node_pre_state_backend(&tree.world, node).unwrap();
                    let scenario = node.scenario.as_ref().unwrap();
                    let mut outcomes = std::collections::BTreeSet::new();
                    let required = scenario
                        .ask_grounding
                        .as_ref()
                        .map(|g| g.required_reads.as_slice())
                        .unwrap_or_default();
                    let mut observed = vec![std::collections::BTreeSet::new(); required.len()];
                    for perturbation in
                        std::iter::once(None).chain(scenario.mutants.iter().map(Some))
                    {
                        db.execute_raw_setup("SAVEPOINT family;").unwrap();
                        if let Some(m) = perturbation {
                            db.execute_raw_setup(&m.sql).unwrap_or_else(|e| {
                                panic!("{projection:?} {:?}: {}: {e}", scenario.beat, m.sql)
                            });
                        }
                        let mut cells = Vec::new();
                        for evidence in &scenario.evidence_sql {
                            let rows = read_rows(&db, evidence);
                            if let Some(index) = required.iter().position(|sql| sql == evidence) {
                                observed[index].insert(serde_json::to_string(&rows).unwrap());
                            }
                            cells.extend(rows.into_iter().flatten());
                        }
                        if perturbation.is_none() {
                            if let Some(grounding) = &scenario.ask_grounding {
                                for fact in &grounding.required_citations {
                                    assert!(
                                        cells.contains(&fact.to_wire_value()),
                                        "missing pre-Ask witness {fact:?} in {projection:?}"
                                    );
                                }
                            }
                        }
                        match &node.oracle {
                            NodeOracleSpec::ReadQuery { reference_sql, .. } => {
                                outcomes.insert(
                                    serde_json::to_string(&read_rows(&db, reference_sql)).unwrap(),
                                );
                            }
                            NodeOracleSpec::CommitWrite {
                                causal_probe_sql,
                                committed_sql,
                                verify_read_sql,
                                ..
                            } => {
                                read_rows(&db, causal_probe_sql);
                                db.execute_raw_setup(committed_sql).unwrap();
                                read_rows(&db, verify_read_sql);
                            }
                            _ => unreachable!(),
                        }
                        db.execute_raw_setup("ROLLBACK TO family; RELEASE family;")
                            .unwrap();
                    }
                    for (query, results) in required.iter().zip(observed) {
                        assert!(
                            results.len() > 1,
                            "constant or undisclosed pre-Ask evidence {projection:?}: {query}"
                        );
                    }
                    if matches!(node.oracle, NodeOracleSpec::ReadQuery { .. }) {
                        assert!(
                            outcomes.len() > 1,
                            "invariant exact relation on {projection:?} {:?}",
                            scenario.beat
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn matched_projections_have_identical_catalog_descriptions_and_unfiltered_previews() {
    use portia_sql::session::{
        render_describe_table_ddl_sketch, render_show_tables_catalog_sql, MAX_WIRE_OBSERVATION_ROWS,
    };
    for partition in WorldPartition::ALL {
        for (left, right) in projections(false).into_iter().zip(projections(true)) {
            for rows in [150, 600] {
                let [a, b] = [left, right]
                    .map(|p| world_at_scale(partition, p, rows).open_in_memory().unwrap());
                let [schemas_a, schemas_b] = [&a, &b].map(|db| db.discover_schemas().unwrap());
                assert_eq!(
                    render_show_tables_catalog_sql(&schemas_a),
                    render_show_tables_catalog_sql(&schemas_b),
                    "{left:?}"
                );
                for (sa, sb) in schemas_a.iter().zip(&schemas_b) {
                    assert_eq!(
                        render_describe_table_ddl_sketch(Some(&a), sa),
                        render_describe_table_ddl_sketch(Some(&b), sb),
                        "DESCRIBE {} in {left:?}",
                        sa.table_name
                    );
                    let sql = format!(
                        "SELECT * FROM {} LIMIT {MAX_WIRE_OBSERVATION_ROWS}",
                        qi(&sa.table_name)
                    );
                    assert_eq!(
                        read_rows(&a, &sql),
                        read_rows(&b, &sql),
                        "preview {} in {left:?}",
                        sa.table_name
                    );
                }
            }
        }
    }
}

#[test]
fn every_expanded_reference_replays_and_scores_on_the_live_three_beat_driver() {
    for partition in WorldPartition::ALL {
        for projection in [false, true].into_iter().flat_map(projections) {
            for channel in InteractionChannel::ALL {
                let tree =
                    tree::try_operational_tree(world(partition, projection), channel, 0).unwrap();
                for node in &tree.nodes {
                    let replay = replay_lineage_on_live_driver(&tree, node.node_id())
                        .unwrap_or_else(|error| {
                            panic!(
                                "{partition:?}/{projection:?}/{channel:?}/{}: {error:#}",
                                node.node_id()
                            )
                        });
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
                        "{partition:?}/{projection:?}/{channel:?}/{}: {verdict:?}",
                        node.node_id()
                    );
                }
            }
        }
    }
}

#[test]
fn twenty_of_forty_unfinished_jobs_prove_the_threshold_through_the_final_scalar_cursor() {
    use crate::procedural_sql::{
        evaluate_node_submission, EvidenceTurn, NodeSubmission, ObservedTurnStep, TraceSteps,
    };
    for partition in WorldPartition::ALL {
        let w = world(
            partition,
            DbProjectionOp::Cohort {
                unfinished_jobs: true,
            },
        );
        let node = room(&w, StoryBeat::Resolution);
        let b =
            crate::procedural_sql::schema::causal::domains::jobs::names(w.operational().unwrap());
        let [deploy, did, tag, clock] = b.release;
        let [lease, lid] = b.lease;
        let [jobs, id, start, end] = b.run;
        let source=format!("FROM {deploy} deployment JOIN {lease} permit ON permit.{did}=deployment.{did} JOIN {jobs} j ON j.{lid}=permit.{lid} WHERE deployment.{tag}='{}'", b.scope);
        let selected = format!("j.{end} IS NULL AND j.{id} % 2 = 0");
        let numerator =
            format!("SUM(CASE WHEN {selected} THEN deployment.{clock} - j.{start} ELSE 0 END)");
        let partial = format!("SELECT {numerator}/COUNT(*) AS floor {source}");
        let mut driver = w.open_session_driver(false, false, &[]).unwrap();
        driver.mark_all_tables_probed().unwrap();
        let read = driver.execute_turn(portia_core::Mode::Read, &partial, |_| unreachable!());
        assert!(read.ok, "{:?}", read.error);
        assert_eq!(read.rows, vec![vec![Value::from(660)]]);
        let seen = EvidenceTurn::from_recorded(
            ObservedTurnStep::accepted(portia_core::Mode::Read, &partial),
            &portia_sql::session::format_observation_wire_chunk(&read).unwrap(),
        );
        let reply="RETURN rows\nSummary: The selected running jobs alone put the cohort above 120 seconds.";
        let terminal = driver.execute_turn(portia_core::Mode::Result, reply, |_| unreachable!());
        let last = EvidenceTurn::from_recorded(
            ObservedTurnStep::resolved_result(reply, *terminal.resolved_result.unwrap()),
            "",
        );
        let grade = evaluate_node_submission(
            &w,
            &node,
            NodeSubmission::TurnTrace {
                steps: TraceSteps::Recorded(&[seen, last]),
                inherited_history: &[],
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert!(grade.is_pass(), "{grade:?}");
        for wrong in [
            format!("SELECT 660 {source} LIMIT 1"),
            format!("SELECT {numerator}/COUNT(CASE WHEN {selected} THEN 1 END) {source}"),
        ] {
            assert!(
                !evaluate_node_submission(&w, &node, NodeSubmission::SingleSql(&wrong)).is_pass(),
                "{wrong}"
            );
        }
    }
}

#[test]
fn compound_write_reports_only_the_requested_relation_from_the_final_postcommit_cursor() {
    use crate::procedural_sql::oracle::{
        evaluate_node_submission_with_ancestry, LineageReplayReceipt,
    };
    use portia_core::Mode;
    use portia_sql::ResultRowSource;

    let mut tree = tree::try_operational_tree(
        world(
            WorldPartition::HeldOutEval,
            DbProjectionOp::Rollup { retry_fanout: true },
        ),
        InteractionChannel::HumanColleague,
        4,
    )
    .unwrap();
    let target = 2;
    let grade = |tree: &ScenarioBranchTree, replay: &LineageReplayReceipt| {
        evaluate_node_submission_with_ancestry(
            &tree.world,
            &tree.nodes[target],
            NodeSubmission::TurnTrace {
                inherited_history: &replay.inherited_history,
                steps: TraceSteps::Recorded(&replay.observed_steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
            &tree.ancestors_of(target).unwrap(),
        )
    };
    let canonical = replay_lineage_on_live_driver(&tree, target).unwrap();
    assert_eq!(grade(&tree, &canonical), NodeEvalVerdict::Perfect);

    let mut write_only = canonical.clone();
    let ObservedTurnStep::Result {
        row_source,
        payload,
    } = &mut write_only.observed_steps.last_mut().unwrap().action
    else {
        panic!("expected returned report");
    };
    *row_source = ResultRowSource::ReturnEmpty;
    payload.rows.clear();
    payload.summary = "The test deliveries have been flagged.".into();
    let missing_report = NodeEvalVerdict::Failed {
        failure: OracleFailure::ResultMismatch,
    };
    assert_eq!(grade(&tree, &write_only), missing_report);
    // A v4 sealed bank without the field retains its original wire identity.
    let mut legacy = serde_json::to_value(&tree.nodes[target].oracle).unwrap();
    legacy["commit_write"]
        .as_object_mut()
        .unwrap()
        .remove("final_answer")
        .unwrap();
    tree.nodes[target].oracle = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(
        serde_json::to_value(&tree.nodes[target].oracle).unwrap(),
        legacy
    );
    assert_eq!(grade(&tree, &write_only), missing_report);

    let mut no_fresh_cursor = canonical.clone();
    let post_read = no_fresh_cursor
        .observed_steps
        .iter()
        .rposition(|s| matches!(s.action, ObservedTurnStep::Read { .. }))
        .unwrap();
    no_fresh_cursor.observed_steps.remove(post_read);
    assert!(!grade(&tree, &no_fresh_cursor).is_pass());
    let mut forged_provenance = canonical.clone();
    let ObservedTurnStep::Result { payload, .. } =
        &mut forged_provenance.observed_steps.last_mut().unwrap().action
    else {
        unreachable!()
    };
    payload.verified_sql = Some("SELECT 1".into());
    assert!(!grade(&tree, &forged_provenance).is_pass());

    let i = tree.nodes[target]
        .reference_steps
        .iter()
        .rposition(|s| s.mode == Mode::Read)
        .unwrap();
    let sql = tree.nodes[target].reference_steps[i].payload.clone();
    let equivalent = format!("{} DESC;", sql.trim_end_matches(';'));
    tree.nodes[target].reference_steps[i].payload = equivalent;
    let reverse = replay_lineage_on_live_driver(&tree, target).unwrap();
    assert_eq!(grade(&tree, &reverse), NodeEvalVerdict::Perfect);
    let NodeOracleSpec::CommitWrite { final_answer, .. } = &mut tree.nodes[target].oracle else {
        unreachable!()
    };
    *final_answer = Some(WriteAnswerObligation::ReturnVerifiedRelation {
        ordered: true,
        alternate_projections: vec![],
    });
    assert!(
        !grade(&tree, &reverse).is_pass(),
        "an explicitly requested sort must be preserved"
    );

    // A second post-write read can copy the two correct answers as constants. Its native
    // cursor and verified SQL genuinely correspond, and the original verification still ran.
    let query_parts = crate::procedural_sql::schema::causal::domains::rollup::names(
        tree.world.operational().unwrap(),
    );
    let [groups, _, label] = query_parts.group;
    let ObservedTurnStep::Result { payload, .. } = &canonical.observed_steps.last().unwrap().action
    else {
        unreachable!()
    };
    let copied = |index: usize| {
        let fields: Vec<_> = payload.rows[index].iter().collect();
        let (name, val) = fields.iter().find(|(name, _)| *name != label).unwrap();
        let route = fields
            .iter()
            .find(|(name, _)| *name == label)
            .unwrap()
            .1
            .to_wire_value();
        (
            route.as_str().unwrap().replace('\'', "''"),
            val.to_wire_value(),
            (*name).to_owned(),
        )
    };
    let (first, value_a, column) = copied(0);
    let (second, value_b, _) = copied(1);
    let mut copied_step = tree.nodes[target].reference_steps[i].clone();
    copied_step.payload = format!("SELECT {label},CASE WHEN {label}='{first}' THEN {value_a} ELSE {value_b} END AS \"{column}\" FROM {groups} WHERE {label} IN ('{first}','{second}') ORDER BY {label};");
    tree.nodes[target].reference_steps[i].payload = sql.clone();
    tree.nodes[target]
        .reference_steps
        .insert(i + 1, copied_step);
    let hardcoded = replay_lineage_on_live_driver(&tree, target).unwrap();
    let ObservedTurnStep::Result {
        payload: displayed, ..
    } = &hardcoded.observed_steps.last().unwrap().action
    else {
        unreachable!()
    };
    assert_eq!(displayed.rows, payload.rows);
    assert!(!grade(&tree, &hardcoded).is_pass());
    tree.nodes[target].reference_steps.remove(i + 1);

    // This changed window returns exactly the same data on the original poststate. The
    // calibrated boundary moves a delivery to 06:59:59, separating its result from October.
    tree.nodes[target].reference_steps[i].payload =
        sql.replace("2026-11-01T07:00:00Z", "2026-11-01T06:59:59Z");
    let wrong_window = replay_lineage_on_live_driver(&tree, target).unwrap();
    let rows = |receipt: &LineageReplayReceipt| match &receipt.observed_steps.last().unwrap().action
    {
        ObservedTurnStep::Result { payload, .. } => payload.rows.clone(),
        _ => unreachable!(),
    };
    assert_eq!(rows(&canonical), rows(&wrong_window));
    assert!(!grade(&tree, &wrong_window).is_pass());
}

#[test]
fn compound_write_accepts_a_status_projection_and_preserves_write_only_consent() {
    use portia_core::Mode;

    let mut tree = tree::try_operational_tree(
        world(
            WorldPartition::HeldOutEval,
            DbProjectionOp::Workspace {
                open_invoice: false,
            },
        ),
        InteractionChannel::HumanColleague,
        5,
    )
    .unwrap();
    let grade = |tree: &ScenarioBranchTree, target| {
        let replay = replay_lineage_on_live_driver(tree, target).unwrap();
        let verdict = evaluate_node_submission_with_ancestry(
            &tree.world,
            &tree.nodes[target],
            NodeSubmission::TurnTrace {
                inherited_history: &replay.inherited_history,
                steps: TraceSteps::Recorded(&replay.observed_steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
            &tree.ancestors_of(target).unwrap(),
        );
        (verdict, replay)
    };
    let i = tree.nodes[1]
        .reference_steps
        .iter()
        .rposition(|s| s.mode == Mode::Read)
        .unwrap();
    let sql = &tree.nodes[1].reference_steps[i].payload;
    let (_, source) = sql.split_once(" FROM ").unwrap();
    let parts = crate::procedural_sql::schema::causal::domains::workspace::names(
        tree.world.operational().unwrap(),
    );
    let [_, _, environment, enabled, _] = parts.hook;
    tree.nodes[1].reference_steps[i].payload =
        format!("SELECT {environment},{enabled} FROM {source}");
    let (status, replay) = grade(&tree, 1);
    assert_eq!(status, NodeEvalVerdict::Perfect);
    assert!(replay.observed_steps.iter().any(|s| matches!(
        s.action,
        ObservedTurnStep::Write {
            resolution: WriteResolution::OperatorRevised,
            ..
        }
    )));
    // No blocking bill exists, so retiring the account only requires confirmation.
    tree.nodes[2].reference_steps.last_mut().unwrap().payload =
        "RETURN empty\nSummary: The account has been retired.".into();
    let (retired, _) = grade(&tree, 2);
    assert_eq!(retired, NodeEvalVerdict::Perfect);
}
