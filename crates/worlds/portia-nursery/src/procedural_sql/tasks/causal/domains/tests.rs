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
                    assert_eq!(floor[0][0].as_f64(), Some(if unfinished_jobs { 1392.0 } else { 120.0 }));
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
fn cohort_means_preserve_the_fraction_in_every_standard_world_and_mutant() {
    // Seed 7 has three completed deployments and their three right-censored peers.
    for episode_index in [3, 9, 27, 33, 51, 57] {
        let tree = BranchTreeConfig { seed: 7, episode_index, ..Default::default() }.materialize();
        let world = tree.world.operational().unwrap();
        let DbProjectionOp::Cohort { unfinished_jobs } = world.state.projection else { panic!() };
        let b = crate::procedural_sql::schema::causal::domains::jobs::names(world);
        let [release, release_key, tag, clock] = b.release;
        let [lease, lease_key] = b.lease;
        let [jobs, _, start, end] = b.run;
        let source = format!("FROM {jobs} j JOIN {lease} l ON j.{lease_key}=l.{lease_key} JOIN {release} d ON l.{release_key}=d.{release_key} WHERE d.{tag}='{}'", b.scope);
        let elapsed = if unfinished_jobs {
            format!("COALESCE(j.{end},d.{clock})-j.{start}")
        } else {
            format!("j.{end}-j.{start}")
        };
        let avg = format!("SELECT AVG({elapsed}) {source}");
        let divided = format!("SELECT 1.0 * SUM({elapsed}) / COUNT(*) {source}");
        let truncated = format!("SELECT SUM({elapsed}) / COUNT(*) {source}");
        let decision = format!("SELECT AVG({elapsed})<=120 {source}");
        let db = tree.world.open_in_memory().unwrap();
        let mean = &tree.nodes[1];
        let threshold = &tree.nodes[2];
        let turn = threshold.scenario.as_ref().unwrap();
        let mut fractional_mutants = 0;
        for (index, mutation) in std::iter::once(None).chain(turn.mutants.iter().map(Some)).enumerate() {
            db.execute_raw_setup("SAVEPOINT compare_means").unwrap();
            if let Some(mutation) = mutation { db.execute_raw_setup(&mutation.sql).unwrap(); }
            let sufficient = read_rows(&db, &format!("SELECT SUM({elapsed}), COUNT(*) {source}"));
            let sum = sufficient[0][0].as_i64().unwrap();
            let count = sufficient[0][1].as_i64().unwrap();
            let exact = sum as f64 / count as f64;
            for candidate in [&avg, &divided] {
                assert_eq!(read_rows(&db, candidate)[0][0].as_f64(), Some(exact));
            }
            // The last threshold-only mutant can finish every job. Both choices of
            // duration expression still agree and the comparison uses the exact sum.
            assert_eq!(answers(&db, mean)[0][0].as_f64(), Some(exact), "episode {episode_index}, input {index}");
            assert_eq!(answers(&db, threshold)[0][0].as_i64(), Some(i64::from(sum <= 120 * count)));
            if sum % count != 0 { fractional_mutants += 1; }
            if index == 2 && !unfinished_jobs { assert_eq!(exact, 122.4); }
            db.execute_raw_setup("ROLLBACK TO compare_means; RELEASE compare_means").unwrap();
        }
        assert!(fractional_mutants > 0);
        // Drive each replacement SQL through the whole warm lineage, including any
        // required clarification, then score the recorded final SQLite cursor.
        let grade = |stored: &ScenarioBranchTree, observed: &ScenarioBranchTree, node_id: usize, sql: &str| {
            let mut candidate = observed.clone();
            let last_read = candidate.nodes[node_id].reference_steps.iter_mut().rev()
                .find(|step| step.mode == portia_core::Mode::Read).unwrap();
            last_read.payload = sql.to_owned();
            let replay = replay_lineage_on_live_driver(&candidate, node_id).unwrap();
            evaluate_node_submission(&stored.world, &stored.nodes[node_id], NodeSubmission::TurnTrace {
                inherited_history: &replay.inherited_history,
                steps: TraceSteps::Recorded(&replay.observed_steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            })
        };
        for sql in [&avg, &divided] {
            assert!(grade(&tree, &tree, 1, sql).is_pass(), "episode {episode_index}: {sql}");
            assert!(grade(&tree, &tree, 2, sql).is_pass(), "episode {episode_index}: {sql}");
        }
        assert!(grade(&tree, &tree, 2, &decision).is_pass());
        assert!(!grade(&tree, &tree, 1, &truncated).is_pass());
        if !unfinished_jobs {
            assert!(!grade(&tree, &tree, 2, &truncated).is_pass(), "truncation cannot prove a point at the threshold");
            let rounded_decision = format!("SELECT SUM({elapsed})/COUNT(*)<=120 {source}");
            assert!(!grade(&tree, &tree, 2, &rounded_decision).is_pass());
        }

        // The published v4 SQL used integer division for points, rays, and the
        // aggregate observation grounding the operator's reply. Keep those bytes
        // intact while grading an accurate submission against the same physical rows.
        let mut archive = tree.clone();
        let complication = &mut archive.nodes[1];
        let NodeOracleSpec::ReadQuery { reference_sql, .. } = &mut complication.oracle else { panic!() };
        *reference_sql = truncated.clone();
        let turn = complication.scenario.as_mut().unwrap();
        if let Some(grounding) = &mut turn.ask_grounding {
            let old = format!("SELECT COUNT(*)-COUNT(j.{end}),SUM({elapsed})/COUNT(*),COUNT(*) {source}");
            let original_step = complication.reference_steps.iter_mut()
                .find(|step| step.payload == turn.evidence_sql[0]).unwrap();
            original_step.payload = old.clone();
            turn.evidence_sql = vec![old.clone()];
            grounding.required_reads = vec![old];
        }
        let endpoint_step = complication.reference_steps.iter_mut().rev()
            .find(|step| step.mode == portia_core::Mode::Read).unwrap();
        endpoint_step.payload = truncated.clone();
        let ReadObligation::Threshold { witnesses, .. } = &mut archive.nodes[2].scenario.as_mut().unwrap().read_obligation else { panic!() };
        witnesses[0] = BoundWitness::LowerSql(truncated.clone());
        let old_coarse = format!("SELECT SUM(CASE WHEN j.{end} IS NULL THEN d.{clock}-j.{start} ELSE 0 END)/COUNT(*) {source}");
        witnesses[1] = BoundWitness::LowerSql(old_coarse);
        if !unfinished_jobs { *witnesses.last_mut().unwrap() = BoundWitness::PointSql(truncated.clone()); }
        let sealed = serde_json::to_vec(&archive).unwrap();
        let stored: ScenarioBranchTree = serde_json::from_slice(&sealed).unwrap();
        assert!(grade(&stored, &tree, 1, &avg).is_pass());
        assert!(grade(&stored, &tree, 2, &divided).is_pass());
        assert!(!grade(&stored, &tree, 1, &truncated).is_pass());
        if !unfinished_jobs {
            assert!(!grade(&stored, &tree, 2, &truncated).is_pass());
        }
        assert_eq!(serde_json::to_vec(&stored).unwrap(), sealed);
    }
}

#[test]
fn fractional_points_rays_and_partial_mean_witnesses_retain_their_threshold_side() {
    use std::num::NonZeroU64;
    for unfinished_jobs in [false, true] {
        let w = world(WorldPartition::HeldOutEval, DbProjectionOp::Cohort { unfinished_jobs });
        let b = crate::procedural_sql::schema::causal::domains::jobs::names(w.operational().unwrap());
        let [deploy, did, tag, clock] = b.release;
        let [lease, lid] = b.lease;
        let [jobs, key, start, end] = b.run;
        let first = b.key + b.rows + 1;
        let last = first + b.launches - 1;
        let source = format!("FROM {jobs} j JOIN {lease} l ON j.{lid}=l.{lid} JOIN {deploy} d ON d.{did}=l.{did} WHERE d.{tag}='{}'", b.scope);
        let elapsed = format!("COALESCE(j.{end},d.{clock})-j.{start}");
        let contribution = format!("CASE WHEN j.{key}={first} THEN {elapsed} ELSE 0 END");
        let whole = format!("SELECT AVG({elapsed}) {source}");
        let partial = format!("SELECT AVG({contribution}) {source}");
        let real_division = format!("SELECT SUM({contribution}) / CAST(COUNT(*) AS REAL) {source}");
        let promoted_sum = format!("SELECT 1.0 * SUM({contribution}) / COUNT(*) {source}");
        let truncated = format!("SELECT SUM({contribution}) / COUNT(*) {source}");
        let mut node = room(&w, StoryBeat::Resolution);
        let turn = node.scenario.as_mut().unwrap();
        // One job supplies 12000+1 seconds, another supplies 2 and the rest 0.
        // At the observation time all 100 launches count, including a pending job.
        turn.before_turn_sql = vec![format!(
            "UPDATE {jobs} SET {start}={}, {end}={} + CASE {key} WHEN {first} THEN 12001 WHEN {} THEN 2 ELSE 0 END WHERE {key} BETWEEN {first} AND {last}",
            b.clock, b.clock, first + 1
        )];
        if unfinished_jobs {
            turn.before_turn_sql.push(format!("UPDATE {jobs} SET {end}=NULL WHERE {key}={last}"));
        }
        let endpoint = BoundValue::from_ratio(12003, NonZeroU64::new(100).unwrap());
        let law = AlgebraicBoundLaw::NonNegativeElapsedFloor;
        turn.bound = Some(if unfinished_jobs {
            SharpBoundSpec::LowerBoundedRay { lo: endpoint, law }
        } else {
            SharpBoundSpec::Point { value: endpoint, law }
        });
        let db = open_node_pre_state_backend(&w, &node).unwrap();
        assert_eq!(read_rows(&db, &whole)[0][0].as_f64(), Some(120.03));
        assert_eq!(read_rows(&db, &partial)[0][0].as_f64(), Some(120.01));
        let grade = |node: &ScenarioBranchNode, sql: &str| evaluate_node_submission(&w, node, NodeSubmission::SingleSql(sql));
        for sql in [&whole, &partial, &real_division, &promoted_sum] {
            let verdict = grade(&node, sql);
            assert!(verdict.is_pass(), "{sql}: {verdict:?}");
        }
        assert!(!grade(&node, &truncated).is_pass());

        // A fractional scalar can also prove the registered one-sided or point law
        // in its own right, without falling back to the member-projection proof.
        let ReadObligation::Threshold { witnesses, .. } = &mut node.scenario.as_mut().unwrap().read_obligation else { panic!() };
        witnesses.retain(|w| !matches!(w, BoundWitness::NonNegativeMeanRowsSql(_)));
        assert!(grade(&node, &whole).is_pass());

        node.scenario.as_mut().unwrap().read_obligation = ReadObligation::SharpBound;
        node.oracle = room(&w, StoryBeat::Complication).oracle;
        assert!(grade(&node, &whole).is_pass());
        assert!(!grade(&node, &partial).is_pass());
        if unfinished_jobs {
            let limits = BoundedAnswerEvidence::for_node(&node).unwrap();
            assert_eq!((limits.minimum_possible, limits.maximum_possible), (endpoint, None));
            let wire = serde_json::to_value(limits).unwrap();
            assert_eq!(wire["minimum_possible"], serde_json::json!({"numerator": 12003, "denominator": 100}));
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
