//! Causal read obligations are checked on the actual final cursor in the live state and
//! each independent predicate-boundary SQLite world. Earlier exploration cannot substitute.
pub(in crate::procedural_sql::oracle::grading) mod covered_slice;
mod subset_mean;
mod event_rows;
mod event_context;
mod projections;
#[cfg(test)]
mod physical_tests;

use super::super::super::snapshot::sqlite_pool;
use super::super::archive::SessionEpistemicLedger;
use super::super::{read_tables, Check, OracleCheck, OracleFailure as F, WireVisiblePage};
use crate::procedural_sql::{
    BoundWitness, CausalTurn, ReadObligation, SharpBoundSpec, ThresholdComparison,
};
use futures::StreamExt;
use portia_sql::{ResultPayload, ResultRowSource, SqlScalar, SqlxMultiDbBackend, TypedRelation};
use sqlx::{Column, Connection, Executor, SqliteConnection, Statement};
use std::collections::BTreeSet;

fn integer(cell: &SqlScalar) -> Option<i64> {
    match cell {
        SqlScalar::Bool(b) => Some(i64::from(*b)),
        SqlScalar::Int(v) => Some(*v),
        SqlScalar::UInt(v) => i64::try_from(*v).ok(),
        SqlScalar::Real(r) => {
            let v = r.get();
            (v.fract() == 0.0 && v >= i64::MIN as f64 && v < -(i64::MIN as f64)).then_some(v as i64)
        }
        _ => None,
    }
}

fn single_cell(relation: &TypedRelation) -> Option<&SqlScalar> {
    let [row] = relation.rows.as_slice() else { return None };
    let [cell] = row.as_slice() else { return None };
    Some(cell)
}

fn scalar(relation: &TypedRelation) -> Option<i64> {
    integer(single_cell(relation)?)
}

/// Keep the on-wire value exact when testing a scalar witness against an integer target.
fn number(cell: &SqlScalar) -> Option<num_rational::BigRational> {
    use num_rational::BigRational;
    Some(match cell {
        SqlScalar::Int(n) => BigRational::from_integer((*n).into()),
        SqlScalar::UInt(n) => BigRational::from_integer((*n).into()),
        SqlScalar::Bool(b) => BigRational::from_integer(i64::from(*b).into()),
        SqlScalar::Real(r) => BigRational::from_float(r.get())?,
        _ => return None,
    })
}

fn meets(cmp: ThresholdComparison, order: std::cmp::Ordering) -> bool {
    match cmp {
        ThresholdComparison::AtMost => order.is_le(),
        ThresholdComparison::LessThan => order.is_lt(),
        ThresholdComparison::AtLeast => order.is_ge(),
        ThresholdComparison::GreaterThan => order.is_gt(),
    }
}

fn test_threshold(cmp: ThresholdComparison, numerator: i128, denominator: i128, target: i64) -> bool {
    meets(cmp, numerator.cmp(&(i128::from(target) * denominator)))
}

/// A lower/upper witness settles a decision only if the same answer holds beyond it.
fn entailed(cmp: ThresholdComparison, lower: Option<bool>, decision: bool) -> Option<bool> {
    let increasing = matches!(cmp, ThresholdComparison::AtLeast | ThresholdComparison::GreaterThan);
    lower.is_none_or(|lower| decision == (lower == increasing)).then_some(decision)
}

fn one_sided(lower: bool, cmp: ThresholdComparison, num: i128, den: i128, target: i64) -> Option<bool> {
    entailed(cmp, Some(lower), test_threshold(cmp, num, den, target))
}

fn fiber_decision(bound: &SharpBoundSpec, cmp: ThresholdComparison, target: i64) -> Option<bool> {
    let test = |value: crate::procedural_sql::BoundValue| {
        let (n, d) = value.ratio();
        test_threshold(cmp, n, d, target)
    };
    match *bound {
        SharpBoundSpec::Point { value, .. } => Some(test(value)),
        SharpBoundSpec::ClosedInterval { lo, hi, .. } if lo <= hi && test(lo) == test(hi) => Some(test(lo)),
        SharpBoundSpec::ClosedInterval { .. } => None,
        SharpBoundSpec::LowerBoundedRay { lo, .. } => entailed(cmp, Some(true), test(lo)),
    }
}

fn is_sharp(bound: &SharpBoundSpec, relation: &TypedRelation) -> bool {
    match *bound {
        SharpBoundSpec::Point { value, .. } => single_cell(relation).is_some_and(|cell| value.matches(cell)),
        SharpBoundSpec::LowerBoundedRay { lo, .. } => single_cell(relation).is_some_and(|cell| lo.matches(cell)),
        SharpBoundSpec::ClosedInterval { lo, hi, .. } => matches!(relation.rows.as_slice(), [row]
            if matches!(row.as_slice(), [a,b] if lo.matches(a) && hi.matches(b) && lo <= hi)),
    }
}

/// Published rooms retain their original reference steps for replay and hashing.
pub(in crate::procedural_sql::oracle::grading) fn witness_sql<'a>(turn: &CausalTurn, sql: &'a str) -> std::borrow::Cow<'a, str> {
    use crate::procedural_sql::AlgebraicBoundLaw::NonNegativeElapsedFloor;
    match turn.bound {
        Some(SharpBoundSpec::Point { law: NonNegativeElapsedFloor, .. }
            | SharpBoundSpec::LowerBoundedRay { law: NonNegativeElapsedFloor, .. }) => subset_mean::exact_reference(sql),
        _ => sql.into(),
    }
}

fn member_floor<'a>(rows: impl Iterator<Item = &'a Vec<SqlScalar>>) -> Option<(i128, i128)> {
    let mut contribution = 0_i128;
    let mut population = None;
    let mut members = std::collections::BTreeMap::new();
    for row in rows {
        let [key, floor, total] = row.as_slice() else {
            return None;
        };
        let floor = integer(floor)?;
        let total = integer(total)?;
        if key == &SqlScalar::Null
            || floor < 0
            || total <= 0
            || population.replace(total).is_some_and(|p| p != total)
        {
            return None;
        }
        if let Some(earlier) = members.insert(key, floor) {
            if earlier != floor {
                return None;
            }
        } else {
            contribution += i128::from(floor);
        }
    }
    let population = population?;
    (i128::try_from(members.len()).ok()? <= i128::from(population))
        .then_some((contribution, i128::from(population)))
}

pub(in crate::procedural_sql::oracle::grading) fn physically_equal(a: &TypedRelation, b: &TypedRelation, ordered: bool) -> bool {
    if a.columns.len() != b.columns.len() || a.rows.len() != b.rows.len() {
        return false;
    }
    // Canonicalize numerically identical integral storage classes before sorting a bag.
    // In particular, INTEGER 2 must remain aligned with REAL 2.0 in a mixed result.
    let rows = |relation: &TypedRelation| {
        let mut rows = relation.rows.clone();
        for cell in rows.iter_mut().flatten() {
            if matches!(cell, SqlScalar::UInt(_) | SqlScalar::Real(_)) {
                if let Some(n) = integer(cell) {
                    *cell = SqlScalar::Int(n);
                }
            }
        }
        if !ordered {
            rows.sort_unstable();
        }
        rows
    };
    rows(a) == rows(b)
}

/// SQLite SUM emits NULL on an empty input. With zero pallet receipts, the
/// additive total of their non-null physical unit counts is also zero.
fn equivalent_empty_receipt_totals(turn: &CausalTurn, actual: &TypedRelation, reference: &TypedRelation) -> bool {
    use crate::procedural_sql::{ArcTemplate, StoryBeat};
    let empty_receipt_total = |relation: &TypedRelation| {
        let [row] = relation.rows.as_slice() else { return false };
        let [count, units] = row.as_slice() else { return false };
        count.key_eq(&SqlScalar::Int(0)) && (units == &SqlScalar::Null || units.key_eq(&SqlScalar::Int(0)))
    };
    turn.arc == ArcTemplate::PalletReconciliation
        && turn.beat == StoryBeat::Opening
        && turn.calibration_exercise.is_none()
        && empty_receipt_total(actual)
        && empty_receipt_total(reference)
}

pub(in crate::procedural_sql::oracle::grading) async fn query(conn: &mut SqliteConnection, sql: &str) -> anyhow::Result<TypedRelation> {
    let stmt = conn.prepare(sql).await?;
    let columns = stmt.columns().iter().map(|c| c.name().to_owned()).collect();
    let budget = portia_sql::SqlQueryBudget::default();
    let mut rows = Vec::new();
    let mut materialized = 0;
    let mut stream = stmt.query().fetch(&mut *conn);
    let deadline = std::time::Instant::now() + budget.max_elapsed;
    while let Some(row) = stream.next().await {
        let (cells, bytes) = portia_sql::backend::decode_sqlite_row_cells(&row?)?;
        materialized += bytes;
        anyhow::ensure!(
            rows.len() < budget.max_materialized_rows
                && materialized <= budget.max_materialized_bytes
                && std::time::Instant::now() <= deadline,
            "incomplete query in causal oracle"
        );
        rows.push(
            cells
                .into_iter()
                .map(SqlScalar::try_from)
                .collect::<Result<_, _>>()?,
        );
    }
    Ok(TypedRelation { columns, rows })
}

struct Candidate<'a> {
    turn: &'a CausalTurn,
    reference: &'a str,
    sql: &'a str,
    visible: &'a WireVisiblePage,
    prior: Vec<(&'a str, &'a WireVisiblePage)>,
    /// Each member law retains just the earlier reads certified on every world so far.
    prior_candidates: Vec<Vec<usize>>,
    subset_projections: Vec<Option<String>>,
    exact_projection: projections::Projections,
    scalar_projections: Vec<projections::Projections>,
    event_proofs: Vec<event_rows::EventProof>,
    event_fields: Vec<Option<Vec<String>>>,
    event_columns: event_rows::EventColumns,
    coverage_seen: Vec<bool>,
    ordered: bool,
    relations: Vec<projections::RelationWorld>,
    rank_sql: Option<String>,
    covered_count_sql: Option<String>,
}

impl Candidate<'_> {
    /// Retain the same physical explanation across the base and every mutant.
    async fn consistent(
        &mut self,
        conn: &mut SqliteConnection,
        base: bool,
        surviving: &mut [bool],
    ) -> anyhow::Result<()> {
        let actual = query(conn, self.sql).await?;
        let visible_matches = !self.visible.rows_truncated
            && (actual.rows.is_empty() && self.visible.relation.rows.is_empty()
                || physically_equal(&self.visible.relation, &actual, true));
        let reference = query(conn, self.reference).await?;
        let mut exact = physically_equal(&actual, &reference, self.ordered);
        match &self.turn.read_obligation {
            ReadObligation::ExactRelation => {
                exact |= equivalent_empty_receipt_totals(self.turn, &actual, &reference);
                if matches!(self.turn.bound, Some(SharpBoundSpec::Point { .. })) {
                    if let Some(value) = single_cell(&reference) {
                        exact = self.exact_projection.retain(projections::scalar(&actual, value));
                    }
                }
                if base {
                    exact &= visible_matches;
                }
                if let Some(count_sql) = &self.covered_count_sql {
                    let value = single_cell(&reference).ok_or_else(|| anyhow::anyhow!("covered-slice decision requires one cell"))?;
                    let count = query(conn, count_sql).await?;
                    let mut paths = self.exact_projection.decision_paths(&actual, value);
                    if let (Some(reported), Some(physical)) = (scalar(&actual), scalar(&count)) {
                        if reported == physical { paths.insert(projections::Projection::EventCountDecision); }
                    }
                    exact = self.exact_projection.retain(paths) && (!base || visible_matches);
                } else if !matches!(self.turn.bound, Some(SharpBoundSpec::Point { .. })) {
                    if base && !visible_matches { surviving.fill(false); return Ok(()); }
                    if self.ordered && base {
                        self.rank_sql = portia_sql::reference_order_rank_sql(self.reference, &reference.columns, portia_sql::SqlDialectKind::Sqlite)?;
                    }
                    let mut expected = reference;
                    let ranks = if let Some(sql) = &self.rank_sql {
                        let mut ranked = query(conn, sql).await?;
                        ranked.columns.pop();
                        let ranks = ranked.rows.iter_mut().map(|r| r.pop().as_ref().and_then(integer)
                            .ok_or_else(|| anyhow::anyhow!("invalid reference dense rank"))).collect::<anyhow::Result<Vec<_>>>()?;
                        anyhow::ensure!(ranks.is_sorted() && physically_equal(&ranked, &expected, false), "ranked reference differs");
                        expected = ranked;
                        ranks
                    } else { Vec::new() };
                    let actual = if equivalent_empty_receipt_totals(self.turn, &actual, &expected) {
                        TypedRelation { rows: expected.rows.clone(), ..actual }
                    } else { actual };
                    self.relations.push(projections::RelationWorld { actual, expected, ranks });
                    exact = true;
                }
            }
            ReadObligation::SharpBound => {
                let bound = self.turn.bound.as_ref().ok_or_else(|| anyhow::anyhow!("missing sharp bound"))?;
                exact = match reference.rows.as_slice() {
                    [row] => match (bound, row.as_slice()) {
                        (SharpBoundSpec::ClosedInterval { .. }, [lo, hi]) => {
                            self.exact_projection.retain(projections::interval(&actual, lo, hi))
                        }
                        (SharpBoundSpec::LowerBoundedRay { .. } | SharpBoundSpec::Point { .. }, [v]) => {
                            self.exact_projection.retain(projections::scalar(&actual, v))
                        }
                        _ => false,
                    },
                    [] => !base && actual.rows.is_empty(),
                    _ => false,
                };
                if base {
                    exact &= is_sharp(bound, &reference) && visible_matches;
                }
            }
            ReadObligation::ClaimJustification { comparison, target, bound_sql } => {
                let bound = self.turn.bound.as_ref().ok_or_else(|| anyhow::anyhow!("claim lacks a certified bound"))?;
                let value = single_cell(&reference).ok_or_else(|| anyhow::anyhow!("claim requires a scalar decision"))?;
                if base {
                    let warranted = fiber_decision(bound, *comparison, *target) == Some(true);
                    anyhow::ensure!(integer(value) == Some(i64::from(warranted)), "claim decision contradicts the certified bound");
                }
                let bounds = query(conn, bound_sql).await?;
                let [endpoints] = bounds.rows.as_slice() else { anyhow::bail!("claim requires one scoped interval") };
                let [lo, hi] = endpoints.as_slice() else { anyhow::bail!("claim requires both endpoints") };
                exact = (!base || visible_matches && is_sharp(bound, &bounds))
                    && self.exact_projection.retain_claim(&actual, value, lo, hi, *comparison);
            }
            ReadObligation::Threshold {
                comparison,
                target,
                witnesses,
            } => {
                let bound = self
                    .turn
                    .bound
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("threshold lacks a certified bound"))?;
                let Some(decision) = fiber_decision(bound, *comparison, *target) else {
                    surviving.fill(false);
                    return Ok(());
                };
                exact = matches!(self.event_columns, event_rows::EventColumns::Ordinary) && single_cell(&reference)
                    .is_some_and(|value| self.exact_projection.retain_decision(&actual, value));
                if base {
                    anyhow::ensure!(
                        scalar(&reference) == Some(i64::from(decision)),
                        "threshold reference disagrees with the fiber"
                    );
                    exact &= visible_matches;
                }
                for (index, (((eligible, law), prior_indices), projection)) in surviving[1..]
                    .iter_mut()
                    .zip(witnesses)
                    .zip(&mut self.prior_candidates)
                    .zip(&self.subset_projections).enumerate()
                {
                    if !*eligible {
                        continue;
                    }
                    // A disclosed tally and its decision must both agree with the actual
                    // event population. A lone scalar cannot validate a contradictory pair.
                    if !matches!(self.event_columns, event_rows::EventColumns::Ordinary) && !matches!(law, BoundWitness::EventRows { .. }) {
                        *eligible = false;
                        continue;
                    }
                    let (sql, direction) = match law {
                        BoundWitness::LowerSql(sql) => (sql, Some(true)),
                        BoundWitness::UpperSql(sql) => (sql, Some(false)),
                        BoundWitness::PointSql(sql) => (sql, None),
                        BoundWitness::EventRows { sql, negative_coverage } => {
                            if *comparison != ThresholdComparison::AtLeast || *target != 1
                                || !decision && !self.coverage_seen[index] || self.visible.rows_truncated {
                                *eligible = false;
                                continue;
                            }
                            let events = query(conn, sql).await?;
                            if base && (events.rows.is_empty() == decision
                                || !visible_matches) {
                                *eligible = false;
                                continue;
                            }
                            let guard = match (self.event_columns, negative_coverage) {
                                (event_rows::EventColumns::WithPossibleCoverage { .. }, Some((sql, _, _))) => Some(query(conn, sql).await?),
                                _ => None,
                            };
                            let paths = self.event_proofs[index].inspect(&actual, &events, self.event_fields[index].as_deref(), self.event_columns, guard.as_ref().and_then(single_cell));
                            *eligible = self.scalar_projections[index].retain(paths);
                            continue;
                        }
                        BoundWitness::NonNegativeMeanRowsSql(sql) => {
                            let members = query(conn, sql).await?;
                            if let Some(projection) = projection {
                                let proof = match query(conn, projection).await {
                                    Ok(inputs) => {
                                        subset_mean::lower_bound(&members, &inputs, &actual)
                                    }
                                    Err(_) => None,
                                };
                                *eligible = proof.is_some_and(|(sum, n)| {
                                    !base
                                        || (self.visible.relation.rows == actual.rows
                                            && one_sided(true, *comparison, sum, n, *target)
                                                == Some(decision))
                                });
                                continue;
                            }
                            let set: BTreeSet<_> = members.rows.iter().collect();
                            *eligible = actual.columns.len() == 3
                                && actual.rows.iter().all(|r| set.contains(r));
                            if !*eligible || self.visible.relation.rows.is_empty() {
                                *eligible = false;
                                continue;
                            }
                            let mut certified = Vec::with_capacity(prior_indices.len());
                            for index in prior_indices.drain(..) {
                                let (sql, _) = self.prior[index];
                                if query(conn, sql).await.is_ok_and(|r| {
                                    r.columns.len() == 3
                                        && r.rows.iter().all(|row| set.contains(row))
                                }) {
                                    certified.push(index);
                                }
                            }
                            *prior_indices = certified;
                            let rows = self.visible.relation.rows.iter().chain(
                                prior_indices
                                    .iter()
                                    .flat_map(|&i| self.prior[i].1.relation.rows.iter()),
                            );
                            *eligible &= member_floor(rows)
                                .and_then(|(sum, n)| one_sided(true, *comparison, sum, n, *target))
                                == Some(decision);
                            continue;
                        }
                    };
                    let support = query(conn, &witness_sql(self.turn, sql)).await?;
                    *eligible = single_cell(&support).is_some_and(|value| {
                        self.scalar_projections[index].retain(projections::scalar(&actual, value))
                    });
                    if base {
                        let target = num_rational::BigRational::from_integer((*target).into());
                        let observed = single_cell(&support).and_then(number)
                            .and_then(|n| entailed(*comparison, direction, meets(*comparison, n.cmp(&target))));
                        *eligible &= observed == Some(decision) && visible_matches;
                    }
                }
            }
        }
        surviving[0] &= exact;
        Ok(())
    }
}

/// Validate each constituent DML statement before running the original batch on its savepoint.
/// sqlparser's lexer keeps quoted semicolons, escaped identifiers, and comments together.
pub(in crate::procedural_sql::oracle::grading) fn validate_mutant(batch: &str) -> anyhow::Result<()> {
    use sqlparser::{
        dialect::SQLiteDialect,
        tokenizer::{Token, Tokenizer},
    };
    let tokens = Tokenizer::new(&SQLiteDialect {}, batch)
        .with_unescape(false)
        .tokenize()?;
    let mut writes = 0;
    for statement in tokens.split(|t| t == &Token::SemiColon) {
        if statement.iter().all(|t| matches!(t, Token::Whitespace(_))) {
            continue;
        }
        let sql = statement
            .iter()
            .map(ToString::to_string)
            .collect::<String>();
        anyhow::ensure!(
            matches!(
                portia_sql::bind_sql_for_dialect(&sql, portia_sql::SqlDialectKind::Sqlite, None)?,
                portia_sql::BoundSqlStatement::Write(_)
            ),
            "predicate perturbations must be DML"
        );
        writes += 1;
    }
    anyhow::ensure!(writes > 0, "empty predicate perturbation");
    Ok(())
}

fn validate_read(sql: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        matches!(
            portia_sql::bind_sql_for_dialect(sql, portia_sql::SqlDialectKind::Sqlite, None)?,
            portia_sql::BoundSqlStatement::Read(_)
        ),
        "causal reference and witness queries must be reads"
    );
    Ok(())
}

/// RETURN rows preserves the driver's output names and exact observed cell values, even when a
/// recorder has changed the order of fields in a JSON object.
fn copies_cursor(payload: &ResultPayload, page: &WireVisiblePage) -> bool {
    let names = portia_sql::session::allocate_unique_json_column_keys(&page.relation.columns);
    payload.rows.len() == page.relation.rows.len()
        && payload.rows.iter().zip(&page.relation.rows).all(|(reported, observed)| {
            reported.iter().len() == names.len()
                && names.iter().zip(observed).all(|(name, value)|
                    reported.iter().any(|(reported_name, cell)| reported_name == name && cell.key_eq(value)))
        })
}

pub(in crate::procedural_sql::oracle::grading) fn check(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    ledger: &SessionEpistemicLedger<'_>,
    result: (&ResultPayload, ResultRowSource),
    recorded: bool,
    reference: &str,
    output_shape: (bool, &[Vec<usize>]),
) -> Check {
    let check_cursor = |key_lookup: Option<&str>| {
        check_cursor(db, turn, ledger, result, recorded, reference, output_shape, key_lookup)
    };
    let direct = check_cursor(None);
    if !matches!(direct, Err(F::ResultMismatch)) || turn.read_obligation != ReadObligation::ExactRelation { return direct; }
    let receipt = ledger.current_cursor().ok_or(F::MissingTableRead)?;
    let prior = ledger.unmutated_reads_before(receipt.step_idx);
    for sql in super::super::evidence::key_substitutions(db, &prior, receipt.sql)? {
        match check_cursor(Some(&sql)) {
            Err(F::ResultMismatch) => {}
            other => return other,
        }
    }
    direct
}

#[allow(clippy::too_many_arguments)]
fn check_cursor(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    ledger: &SessionEpistemicLedger<'_>,
    result: (&ResultPayload, ResultRowSource),
    recorded: bool,
    reference: &str,
    output_shape: (bool, &[Vec<usize>]),
    key_lookup: Option<&str>,
) -> Check {
    let (ordered, alternate_projections) = output_shape;
    let receipt = ledger.current_cursor().ok_or(F::MissingTableRead)?;
    let (payload, source) = result;
    if recorded
        && (source == ResultRowSource::ExplicitRows
            || payload.verified_sql.as_deref().map(str::trim) != Some(receipt.sql.trim()))
    {
        return Err(F::UngroundedReadRows);
    }
    if source == ResultRowSource::LastReadCursor && !copies_cursor(payload, &receipt.page) {
        return Err(F::ResultMismatch);
    }
    if source == ResultRowSource::ExplicitRows {
        let reported = TypedRelation::try_from(payload.rows.as_slice())?;
        if !reported.cells_sequence_eq(&receipt.page.relation) {
            return Err(F::ResultMismatch);
        }
    }
    if source == ResultRowSource::ReturnEmpty
        && (!payload.rows.is_empty() || !receipt.page.relation.rows.is_empty())
    {
        return Err(F::ResultMismatch);
    }
    if turn.mutants.is_empty() {
        return Err(F::Evaluation(
            "causal read lacks predicate-boundary mutants".into(),
        ));
    }
    if read_tables(db, [receipt.sql])
        .map_err(F::Evaluation)?
        .is_empty()
    {
        return Err(F::UngroundedReadRows);
    }
    let witnesses = match &turn.read_obligation {
        ReadObligation::Threshold { witnesses, .. } => witnesses.as_slice(),
        _ => &[],
    };
    validate_read(reference)?;
    let negative_threshold = matches!((&turn.read_obligation, &turn.bound),
        (ReadObligation::Threshold { comparison, target, .. }, Some(bound))
            if fiber_decision(bound, *comparison, *target) == Some(false));
    let mut coverage_seen = Vec::with_capacity(witnesses.len());
    let mut event_fields = Vec::with_capacity(witnesses.len());
    for witness in witnesses {
        let mut coverage = true;
        let mut fields = None;
        match witness {
            BoundWitness::EventRows { sql, negative_coverage } => {
                validate_read(sql)?;
                fields = event_rows::fields(db, receipt.sql, sql)?;
                if let Some((guard, comparison, cutoff)) = negative_coverage {
                    validate_read(guard)?;
                    if negative_threshold {
                        let relation = crate::procedural_sql::query_sqlite_relation(db, guard)?;
                        let target = num_rational::BigRational::from_integer((*cutoff).into());
                        coverage = single_cell(&relation).and_then(number)
                            .is_some_and(|n| meets(*comparison, n.cmp(&target)))
                            && super::super::evidence::observed_relation(db, turn, &ledger.unmutated_reads_before(None), guard)?;
                    }
                }
            }

            BoundWitness::LowerSql(sql)
            | BoundWitness::UpperSql(sql)
            | BoundWitness::PointSql(sql)
            | BoundWitness::NonNegativeMeanRowsSql(sql) => validate_read(sql)?,
        }
        coverage_seen.push(coverage);
        event_fields.push(fields);
    }
    for mutant in &turn.mutants {
        validate_mutant(&mutant.sql)?;
    }
    let mut prior = Vec::new();
    if witnesses
        .iter()
        .any(|w| matches!(w, BoundWitness::NonNegativeMeanRowsSql(_)))
    {
        for (sql, page) in ledger.unmutated_reads_before(None) {
            if !std::ptr::eq(page, &receipt.page)
                && page.relation.columns.len() == 3
                && !page.relation.rows.is_empty()
                && !read_tables(db, [sql]).map_err(F::Evaluation)?.is_empty()
            {
                prior.push((sql, page));
            }
        }
    }
    let reference = witness_sql(turn, reference);
    let rebound = covered_slice::rebound_sql(db, turn, ledger, &reference, receipt.sql)?;
    let mut candidate = Candidate {
        turn,
        reference: &reference,
        sql: key_lookup.or(rebound.as_deref()).unwrap_or(receipt.sql),
        visible: &receipt.page,
        event_fields,
        event_columns: if matches!(&turn.read_obligation, ReadObligation::Threshold {
            comparison: ThresholdComparison::AtLeast, target: 1, ..
        }) && witnesses.iter().any(|w| matches!(w, BoundWitness::EventRows { .. })) {
            event_rows::EventColumns::inspect(db, receipt.sql, receipt.page.relation.columns.len(), ledger, witnesses)?
        } else { Default::default() },
        event_proofs: witnesses.iter().map(|_| Default::default()).collect(),
        exact_projection: Default::default(),
        scalar_projections: witnesses.iter().map(|_| Default::default()).collect(),
        coverage_seen,
        ordered,
        relations: Vec::new(),
        rank_sql: None,
        covered_count_sql: ledger.covered_slice_directive_at.and_then(|_| covered_slice::count_reference(&reference)),
        subset_projections: witnesses
            .iter()
            .map(|w| match w {
                BoundWitness::NonNegativeMeanRowsSql(sql) => {
                    subset_mean::inputs_sql(receipt.sql, sql)
                }
                _ => None,
            })
            .collect(),
        prior_candidates: witnesses
            .iter()
            .map(|w| match w {
                BoundWitness::NonNegativeMeanRowsSql(_) => (0..prior.len()).collect(),
                _ => Vec::new(),
            })
            .collect(),
        prior,
    };
    let alternatives = witnesses.len() + 1;
    let mut surviving = vec![true; alternatives];
    let pool = sqlite_pool(db)?;
    db.block_on(async {
        let mut transaction = pool.begin().await?;
        candidate
            .consistent(&mut transaction, true, &mut surviving)
            .await?;
        for mutant in &turn.mutants {
            if !surviving.iter().any(|&s| s) {
                break;
            }
            let mut sp = transaction.begin().await?;
            sqlx::raw_sql(&mutant.sql).execute(&mut *sp).await?;
            candidate.consistent(&mut sp, false, &mut surviving).await?;
            sp.rollback().await?;
        }
        transaction.rollback().await?;
        anyhow::Ok(())
    })?;
    if let Some(first) = candidate.relations.first() {
        let width = first.actual.columns.len();
        let mut key = vec![false; width];
        // Resolve physical keys from SQLite metadata, including aliased output names.
        let all: Vec<_> = (0..first.expected.columns.len()).collect();
        if width > all.len() || alternate_projections.iter().any(|p| p.len() < width) {
            let reference_tables = read_tables(db, [reference.as_ref()]).map_err(F::Evaluation)?;
            for table in read_tables(db, [receipt.sql]).map_err(F::Evaluation)?.intersection(&reference_tables) {
                let schema = db.discover_table_schema(table)?;
                for (i, origin) in portia_sql::projected_origins(db, receipt.sql, table).map_err(|e| F::Evaluation(e.to_string()))?.into_iter().enumerate() {
                    key[i] |= origin.is_some_and(|name| schema.columns.iter().any(|c| c.name.eq_ignore_ascii_case(&name) && c.is_primary_key()));
                }
            }
        }
        let mut extra = None;
        for required in std::iter::once(&all).chain(alternate_projections) {
            if let Some(mapping) = projections::relation_mapping(&candidate.relations, required, &key) {
                let perfect = (0..width).all(|i| mapping.contains(&i) || key[i]);
                if perfect { return Ok(OracleCheck::default()); }
                extra = Some(OracleCheck::default().downgrade_unless(false, crate::procedural_sql::ClearanceCode::ExtraProjection));
            }
        }
        return extra.ok_or(F::ResultMismatch);
    }
    surviving[0] &= candidate.exact_projection.unambiguous();
    for (i, witness) in witnesses.iter().enumerate() {
        surviving[i + 1] &= candidate.scalar_projections[i].unambiguous();
        if matches!(witness, BoundWitness::EventRows { .. }) {
            surviving[i + 1] &= candidate.event_proofs[i].contrasted(candidate.event_columns);
        }
    }
    OracleCheck::require(surviving.into_iter().any(|s| s), F::ResultMismatch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedural_sql::AlgebraicBoundLaw;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn integer_fiber_decision_agrees_with_all_possible_values(lo in -10i64..=10, span in 0i64..=20, target in -20i64..=20) {
            let law = AlgebraicBoundLaw::EligiblePopulation;
            for cmp in [ThresholdComparison::AtMost, ThresholdComparison::LessThan, ThresholdComparison::AtLeast, ThresholdComparison::GreaterThan] {
                for (bound, upper) in [(SharpBoundSpec::Point{value:lo.into(),law},lo),
                    (SharpBoundSpec::ClosedInterval{lo:lo.into(),hi:(lo+span).into(),law},lo+span),
                    (SharpBoundSpec::LowerBoundedRay{lo:lo.into(),law},(target+1).max(lo))] {
                    let outcomes = (lo..=upper).map(|n| test_threshold(cmp,n.into(),1,target)).collect::<BTreeSet<_>>();
                    let expected = (outcomes.len()==1).then(|| *outcomes.first().unwrap());
                    prop_assert_eq!(fiber_decision(&bound,cmp,target),expected);
                }
            }
        }
    }

    #[test]
    fn exact_fractional_bounds_survive_bank_round_trips_and_near_integer_thresholds() {
        use crate::procedural_sql::BoundValue;
        use std::num::NonZeroU64;
        let law = AlgebraicBoundLaw::NonNegativeElapsedFloor;
        let fraction = |n, d| BoundValue::from_ratio(n, NonZeroU64::new(d).unwrap());
        assert_eq!(serde_json::to_string(&fraction(240, 2)).unwrap(), "120");
        assert_eq!(serde_json::from_str::<BoundValue>("120").unwrap(), 120.into());
        assert!(serde_json::from_str::<BoundValue>(r#"{"numerator":9,"denominator":0}"#).is_err());
        for endpoint in [fraction(612, 5), fraction(-3, 2), fraction(i64::MAX, u64::MAX)] {
            let encoded = serde_json::to_vec(&endpoint).unwrap();
            assert_eq!(serde_json::from_slice::<BoundValue>(&encoded).unwrap(), endpoint);
        }
        // This rational lies just above one. Its SQLite REAL rounds to 1.0.
        let d = 1_i64 << 60;
        let almost_one = fraction(d + 1, d as u64);
        let ray = SharpBoundSpec::LowerBoundedRay { lo: almost_one, law };
        assert_eq!(fiber_decision(&ray, ThresholdComparison::AtMost, 1), Some(false));
        assert_eq!(fiber_decision(&ray, ThresholdComparison::GreaterThan, 1), Some(true));
        assert_eq!(fiber_decision(&ray, ThresholdComparison::LessThan, 2), None);
        let interval = SharpBoundSpec::ClosedInterval { lo: fraction(-3, 2), hi: fraction(1, 2), law };
        assert_eq!(fiber_decision(&interval, ThresholdComparison::AtLeast, 0), None);
        assert_eq!(fiber_decision(&interval, ThresholdComparison::LessThan, 1), Some(true));
    }

    #[test]
    fn predicate_batches_stay_inside_the_oracles_savepoint() {
        assert!(validate_mutant("WITH RECURSIVE seq(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<5) INSERT INTO log SELECT x FROM seq; UPDATE log SET msg='a;it''s b';").is_ok());
        for sql in [
            ";",
            "UPDATE log SET n=2; COMMIT;",
            "CREATE TABLE x(n);",
            "UPDATE log SET msg='a;b'; RELEASE xyz",
        ] {
            assert!(validate_mutant(sql).is_err(), "{sql}");
        }
        assert!(validate_read("DELETE FROM log").is_err());
    }

    #[test]
    fn boolean_witnesses_and_null_have_distinct_threshold_meanings() {
        for (value, expected) in [
            (SqlScalar::Bool(false), Some(0)),
            (SqlScalar::Int(0), Some(0)),
            (SqlScalar::Bool(true), Some(1)),
            (SqlScalar::Int(1), Some(1)),
            (SqlScalar::Null, None),
        ] {
            assert_eq!(integer(&value), expected);
        }
    }
}
