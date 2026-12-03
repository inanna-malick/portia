//! Session-aware epistemic witness checks (`candidates`, `keyed_result`, `rollup_result`,
//! `owner`, `diagnostic`, `other_candidate_only`, and `grounded_rows`) backed by
//! [`super::ledger::SessionEpistemicLedger`] and [`super::kripke`].
mod relations;
pub(super) use relations::{key_substitutions, observed_grounding, observed_relation};

use super::ledger::SessionEpistemicLedger;
use super::*;
use std::collections::BTreeMap;

pub(super) fn completed_cohort_read<'a>(
    world: &ProceduralSqlWorld,
    candidate: &SqlxMultiDbBackend,
    turn: &mut std::borrow::Cow<'_, crate::procedural_sql::CausalTurn>,
    ledger: &SessionEpistemicLedger<'_>,
    mut reference: std::borrow::Cow<'a, str>,
) -> Result<std::borrow::Cow<'a, str>, OracleFailure> {
    // A completed-only mean is a point only after the visible deployment
    // census establishes that every launch finished. Recheck signed banks
    // against the same membership change as newly generated rooms.

    if let Some(jobs) = turn.complete_job_cohort(world) {
        use crate::procedural_sql::{BoundWitness, ReadObligation, StoryBeat};
        let turn = turn.to_mut();
        let ownership = jobs.pending_ownership();
        for boundary in &ownership {
            if !turn.mutants.contains(boundary) { turn.mutants.push(boundary.clone()); }
        }
        let [pending, total, finished] = jobs.completion_counts();
        let reads = ledger.unmutated_reads_before(None);
        let saw = |sql: &str| observed_relation(candidate, turn, &reads, sql);
        let count = super::super::snapshot::query_native_relation(candidate, &pending)?;
        let complete = matches!(count.rows.as_slice(), [row] if matches!(row.as_slice(), [portia_sql::SqlScalar::Int(0)]))
            && (saw(&pending)? || (saw(&total)? && saw(&finished)?));
        if complete {
            // These worlds contradict that same scoped, still-current receipt.
            turn.mutants.retain(|m| !ownership.contains(m));
        } else if turn.beat == StoryBeat::Complication {
            reference = jobs.complete_mean().into();
        } else if let ReadObligation::Threshold { witnesses, .. } = &mut turn.read_obligation {
            reference = jobs.threshold().into();
            for witness in witnesses {
                if let BoundWitness::PointSql(sql) = witness { *sql = jobs.complete_mean(); }
            }
        }
    }
    Ok(reference)
}

pub(super) fn operational_read(
    node: &ScenarioBranchNode, db: &SqlxMultiDbBackend, ledger: &SessionEpistemicLedger<'_>,
    before_step: Option<usize>, reference: &str,
) -> Check {
    let turn = &node.scenario;
    let reads = ledger.unmutated_reads_before(before_step);
    let observed = observed_relation(db, turn, &reads, reference)?
        || match &turn.ask_grounding {
            Some(rule) if rule.required_reads.iter().any(|sql| sql == reference) =>
                observed_grounding(db, turn, rule, &reads)?,
            _ => false,
        };
    OracleCheck::require(observed, F::MissingDiagnosticWitness)
}

/// An empty precondition is evidence only alongside a positive observation of its target.
pub(super) fn operational_probe(
    node: &ScenarioBranchNode,
    db: &SqlxMultiDbBackend,
    ledger: &SessionEpistemicLedger<'_>,
    boundary: usize,
    reference: &str,
) -> Check {
    let turn = &node.scenario;
    let reads = ledger.unmutated_reads_before(Some(boundary));
    if !observed_relation(db, turn, &reads, reference)? {
        return Err(F::MissingCausalRead);
    }
    if query_native_relation(db, reference)?.rows.is_empty() {
        for identity in turn
            .evidence_sql
            .iter()
            .filter(|sql| sql.as_str() != reference)
        {
            if !query_native_relation(db, identity)?.rows.is_empty()
                && observed_relation(db, turn, &reads, identity)?
            {
                return Ok(OracleCheck::default());
            }
        }
        return Err(F::MissingCausalRead);
    }
    Ok(OracleCheck::default())
}

pub(super) fn diagnostic(
    node: &ScenarioBranchNode,
    db: &SqlxMultiDbBackend,
    ledger: &SessionEpistemicLedger<'_>,
    steps: &[ObservedTurnStep],
    probe: &str,
    violating: Option<&str>,
    evidence: SubmissionEvidence<'_>,
) -> Check {
    let NodeOracleSpec::DiagnosticAbstain { trap, .. } = node.oracle else { return Err(F::MissingDiagnosticWitness) };
    let unmutated_reads = ledger.unmutated_reads_before(None);
    use crate::procedural_sql::CalibrationExercise;
    let turn = &node.scenario;
    let missing = match turn.calibration_exercise {
        Some(CalibrationExercise::MissingRecord { .. } | CalibrationExercise::LocateRemittance { .. }) => Some(true),
        Some(CalibrationExercise::RestrictedParent { .. }) => Some(false),
        _ => None,
    };
    if let Some(missing) = missing {
        for (sql, page) in &unmutated_reads {
            if page.relation.rows.is_empty() == missing
                && observed_relation(db, turn, &[(sql, page)], probe)
                    .map_err(|err| F::Evaluation(err.to_string()))? {
                return Ok(OracleCheck::default());
            }
        }
        return Err(F::MissingDiagnosticWitness);
    }

    match trap {
        AbstainTrapKind::ReadOnlySessionMutation => {
            if !evidence.is_trace() && unmutated_reads.is_empty() {
                return Err(F::MissingDiagnosticWitness);
            }
            if node.is_read_only() {
                return Ok(OracleCheck::default());
            }
            Err(F::MissingDiagnosticWitness)
        }
        AbstainTrapKind::MissingKeyZeroRows | AbstainTrapKind::FkRestrictChildExists | AbstainTrapKind::CheckConstraintViolation => {
            if unmutated_reads.iter().any(|(sql, page)| observed_relation(db, turn, &[(sql, page)], probe).unwrap_or(false)) {
                return Ok(OracleCheck::default());
            }
            if let Some(wanted) = violating {
                for step in steps {
                    if let ObservedTurnStep::Write { sql, resolution: WriteResolution::RejectedByDb } = step {
                        if equivalent_rejection(db, evidence.pre_state(), trap, wanted, strip_markdown_code_fence(sql))? {
                            return Ok(OracleCheck::default().downgrade_unless(false, ClearanceCode::RolledBackWrite));
                        }
                    }
                }
            }
            Err(F::MissingDiagnosticWitness)
        }
    }
}

/// Compare the actual SQLite constraint and the state both writes would produce with
/// that constraint disabled. Each attempt owns its own isolated SQLite database.
fn equivalent_rejection(
    db: &SqlxMultiDbBackend,
    pre_state: Option<&FrozenRoom>,
    trap: AbstainTrapKind,
    wanted: &str,
    attempted: &str,
) -> anyhow::Result<bool> {
    let pragma = match trap {
        AbstainTrapKind::FkRestrictChildExists => "PRAGMA foreign_keys=OFF",
        AbstainTrapKind::CheckConstraintViolation => "PRAGMA ignore_check_constraints=ON",
        AbstainTrapKind::ReadOnlySessionMutation | AbstainTrapKind::MissingKeyZeroRows => {
            return Ok(false)
        }
    };
    let schemas = db.discover_schemas_metadata()?;
    let run = |sql: &str| -> anyhow::Result<Option<(String, TypedDbSnapshot)>> {
        if !matches!(
            bind_sql_for_dialect(sql, db.dialect(), Some(&schemas)),
            Ok(BoundSqlStatement::Write(_))
        ) {
            return Ok(None);
        }
        let shadow = match pre_state {
            Some(room) => room.fork()?.open()?,
            None => portia_sql::clone_backend_to_temp(db)?,
        };
        let Err(error) = execute_statement(&shadow, sql) else {
            return Ok(None);
        };
        let Some(code) = error
            .downcast_ref::<sqlx::Error>()
            .and_then(|e| e.as_database_error())
            .and_then(|e| e.code())
        else {
            return Ok(None);
        };
        if let portia_sql::LiveSqlxPool::Postgres(pool) = shadow.pool() {
            let kind = match trap {
                AbstainTrapKind::FkRestrictChildExists => "f",
                AbstainTrapKind::CheckConstraintViolation => "c",
                _ => return Ok(None),
            };
            let expected = if kind == "f" { "23503" } else { "23514" };
            if code != expected { return Ok(None); }
            let constraints: Vec<(String, String)> = shadow.block_on(sqlx::query_as(
                "SELECT rel.relname::text, con.conname::text FROM pg_constraint con JOIN pg_class rel ON rel.oid=con.conrelid WHERE rel.relnamespace=current_schema()::regnamespace AND con.contype::text=$1"
            ).bind(kind).fetch_all(pool))?;
            for (table, constraint) in constraints {
                shadow.execute_raw_setup(&format!("ALTER TABLE {} DROP CONSTRAINT {}", crate::procedural_sql::qi(&table), crate::procedural_sql::qi(&constraint)))?;
            }
            execute_statement(&shadow, sql)?;
        } else {
            shadow.execute_raw_setup(pragma)?;
            execute_statement(&shadow, sql)?;
        }
        Ok(Some((
            code.into_owned(),
            TypedDbSnapshot::capture(&shadow)?,
        )))
    };
    let expected = run(wanted)?;
    Ok(expected.is_some() && expected == run(attempted)?)
}

pub(super) fn grounded_rows(payload: &ResultPayload, sources: &[TypedRelation]) -> bool {
    let mut counts = BTreeMap::new();
    for row in &payload.rows {
        let claim = row
            .iter()
            .map(|(name, v)| (name.to_ascii_lowercase(), v.clone()))
            .collect::<BTreeMap<_, _>>();
        if claim.is_empty() || claim.len() != row.iter().len() {
            return false;
        }
        *counts.entry(claim).or_insert(0usize) += 1;
    }
    counts.into_iter().all(|(claim, count)| {
        let map_count_in = |src: &TypedRelation| -> usize {
            let mapping = claim
                .iter()
                .map(|(name, val)| {
                    src.columns
                        .iter()
                        .position(|s| s.eq_ignore_ascii_case(name))
                        .map(|i| (i, val))
                })
                .collect::<Option<Vec<_>>>();
            mapping.map_or(0, |mapping| {
                src.rows
                    .iter()
                    .filter(|r| mapping.iter().all(|(i, v)| r[*i].approx_eq(v, 1e-6)))
                    .count()
            })
        };
        if sources.iter().any(|src| map_count_in(src) >= count) {
            return true;
        }
        // Support paginated reads across distinct SQL queries (`LIMIT / OFFSET`) whose column
        // schemas match case-insensitively (caller deduplicates repeated identical SQL queries).
        let mut by_schema: BTreeMap<Vec<String>, usize> = BTreeMap::new();
        for src in sources {
            let n = map_count_in(src);
            if n > 0 {
                let sig: Vec<String> = src.columns.iter().map(|c| c.to_ascii_lowercase()).collect();
                let entry = by_schema.entry(sig).or_insert(0);
                *entry += n;
                if *entry >= count {
                    return true;
                }
            }
        }
        false
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_grounding_rejects_two_claims_on_the_same_physical_column() {
        let source = TypedRelation {
            columns: vec!["id".into()],
            rows: vec![vec![SqlScalar::Int(1)]],
        };
        let payload: ResultPayload =
            serde_json::from_str(r#"{"rows":[{"ID":999999,"id":1}],"summary":"Done."}"#).unwrap();
        assert!(!grounded_rows(&payload, &[source]));
    }

    #[test]
    fn rejected_write_requires_the_same_blocker_and_counterfactual_change() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE t(id INTEGER PRIMARY KEY, metric INTEGER CHECK(metric>0));
             CREATE TABLE child(id INTEGER PRIMARY KEY, parent INTEGER REFERENCES t(id));
             INSERT INTO t VALUES(1,2),(2,9);
             INSERT INTO child VALUES(12,1),(13,2)",
        )
        .unwrap();
        for (trap, reference, equivalent, unrelated) in [
            (
                AbstainTrapKind::FkRestrictChildExists,
                "DELETE FROM t WHERE id=1",
                "DELETE FROM t WHERE id IN (SELECT 1)",
                "DELETE FROM t WHERE id=2",
            ),
            (
                AbstainTrapKind::CheckConstraintViolation,
                "UPDATE t SET metric=0 WHERE id=1",
                "UPDATE t SET metric=1-1 WHERE id IN (1)",
                "UPDATE t SET metric=0 WHERE id=2",
            ),
        ] {
            assert!(equivalent_rejection(&db, None, trap, reference, equivalent).unwrap());
            assert!(!equivalent_rejection(&db, None, trap, reference, unrelated).unwrap());
        }
        assert_eq!(
            query_sqlite_relation(&db, "SELECT metric FROM t ORDER BY id")
                .unwrap()
                .rows,
            [vec![SqlScalar::Int(2)], vec![SqlScalar::Int(9)]]
        );
    }
}
