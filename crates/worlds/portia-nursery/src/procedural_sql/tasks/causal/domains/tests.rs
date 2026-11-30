use super::*;
use portia_sql::SqlxMultiDbBackend;
use serde_json::Value;
use std::num::NonZeroU16;

fn world(partition: WorldPartition, projection: DbProjectionOp) -> ProceduralSqlWorld {
    ProceduralSqlWorld::from_causal(
        partition,
        77,
        CausalWorldState {
            projection,
            operational_rows: NonZeroU16::new(160).unwrap(),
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
    db.query_readonly(sql, Default::default(), None)
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .rows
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
