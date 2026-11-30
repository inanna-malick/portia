//! Causal read obligations are checked on the actual final cursor in the live state and
//! each independent predicate-boundary SQLite world. Earlier exploration cannot substitute.
mod subset_mean;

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

fn scalar(relation: &TypedRelation) -> Option<i64> {
    let [row] = relation.rows.as_slice() else {
        return None;
    };
    let [cell] = row.as_slice() else { return None };
    integer(cell)
}

fn test_threshold(
    cmp: ThresholdComparison,
    numerator: i128,
    denominator: i128,
    target: i64,
) -> bool {
    let threshold = i128::from(target) * denominator;
    match cmp {
        ThresholdComparison::AtMost => numerator <= threshold,
        ThresholdComparison::LessThan => numerator < threshold,
        ThresholdComparison::AtLeast => numerator >= threshold,
        ThresholdComparison::GreaterThan => numerator > threshold,
    }
}

/// Return a decision only if every value above the lower or below the upper endpoint agrees.
fn one_sided(
    lower: bool,
    cmp: ThresholdComparison,
    num: i128,
    den: i128,
    target: i64,
) -> Option<bool> {
    let decision = test_threshold(cmp, num, den, target);
    let increasing = matches!(
        cmp,
        ThresholdComparison::AtLeast | ThresholdComparison::GreaterThan
    );
    (decision == (lower == increasing)).then_some(decision)
}

fn fiber_decision(bound: &SharpBoundSpec, cmp: ThresholdComparison, target: i64) -> Option<bool> {
    let test = |v| test_threshold(cmp, i128::from(v), 1, target);
    match *bound {
        SharpBoundSpec::Point { value, .. } => Some(test(value)),
        SharpBoundSpec::ClosedInterval { lo, hi, .. } if lo <= hi && test(lo) == test(hi) => {
            Some(test(lo))
        }
        SharpBoundSpec::ClosedInterval { .. } => None,
        SharpBoundSpec::LowerBoundedRay { lo, .. } => {
            one_sided(true, cmp, i128::from(lo), 1, target)
        }
    }
}

fn is_sharp(bound: &SharpBoundSpec, relation: &TypedRelation) -> bool {
    match *bound {
        SharpBoundSpec::Point { value, .. } => scalar(relation) == Some(value),
        SharpBoundSpec::LowerBoundedRay { lo, .. } => scalar(relation) == Some(lo),
        SharpBoundSpec::ClosedInterval { lo, hi, .. } => matches!(relation.rows.as_slice(), [row]
            if matches!(row.as_slice(), [a,b] if integer(a) == Some(lo) && integer(b) == Some(hi) && lo <= hi)),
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

fn physically_equal(a: &TypedRelation, b: &TypedRelation, ordered: bool) -> bool {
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

async fn query(conn: &mut SqliteConnection, sql: &str) -> anyhow::Result<TypedRelation> {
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
    ordered: bool,
    alternate_projections: &'a [Vec<usize>],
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
        let reference = query(conn, self.reference).await?;
        let mut exact = physically_equal(&actual, &reference, self.ordered);
        match &self.turn.read_obligation {
            ReadObligation::ExactRelation => {
                if base {
                    exact &= !self.visible.rows_truncated;
                }
                for (eligible, columns) in surviving[1..].iter_mut().zip(self.alternate_projections) {
                    if !*eligible {
                        continue;
                    }
                    anyhow::ensure!(
                        !columns.is_empty() && columns.iter().all(|&i| i < reference.columns.len()),
                        "write answer projection is outside the verification relation"
                    );
                    let selected = TypedRelation {
                        columns: columns
                            .iter()
                            .map(|&i| reference.columns[i].clone())
                            .collect(),
                        rows: reference
                            .rows
                            .iter()
                            .map(|row| columns.iter().map(|&i| row[i].clone()).collect())
                            .collect(),
                    };
                    *eligible = (!base || !self.visible.rows_truncated)
                        && physically_equal(&actual, &selected, self.ordered);
                }
            }
            ReadObligation::SharpBound => {
                if base {
                    exact &= self
                        .turn
                        .bound
                        .as_ref()
                        .is_some_and(|b| is_sharp(b, &self.visible.relation));
                }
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
                // SQLite may expose a Boolean as INTEGER 0/1 or a typed BOOLEAN column.
                exact = scalar(&actual).is_some()
                    && scalar(&actual) == scalar(&reference)
                    && matches!(scalar(&reference), Some(0 | 1));
                if base {
                    anyhow::ensure!(
                        scalar(&reference) == Some(i64::from(decision)),
                        "threshold reference disagrees with the fiber"
                    );
                    exact &= scalar(&self.visible.relation) == Some(i64::from(decision));
                }
                for (((eligible, law), prior_indices), projection) in surviving[1..]
                    .iter_mut()
                    .zip(witnesses)
                    .zip(&mut self.prior_candidates)
                    .zip(&self.subset_projections)
                {
                    if !*eligible {
                        continue;
                    }
                    let (sql, direction) = match law {
                        BoundWitness::LowerSql(sql) => (sql, Some(true)),
                        BoundWitness::UpperSql(sql) => (sql, Some(false)),
                        BoundWitness::PointSql(sql) => (sql, None),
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
                    let support = query(conn, sql).await?;
                    *eligible = scalar(&actual).is_some() && scalar(&actual) == scalar(&support);
                    if base {
                        let observed =
                            scalar(&self.visible.relation).and_then(|n| match direction {
                                Some(lower) => {
                                    one_sided(lower, *comparison, i128::from(n), 1, *target)
                                }
                                None => {
                                    Some(test_threshold(*comparison, i128::from(n), 1, *target))
                                }
                            });
                        *eligible &= observed == Some(decision);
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
fn validate_mutant(batch: &str) -> anyhow::Result<()> {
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

/// Compare an actual pre-Ask page with the authored aggregate on an isolated SQLite clone.
/// The same candidate must agree before and after every independent perturbation.
pub(in crate::procedural_sql::oracle::grading) fn equivalent_witness_read(
    db: &SqlxMultiDbBackend, turn: &CausalTurn, sql: &str, visible: &WireVisiblePage, reference: &str,
) -> anyhow::Result<bool> {
    if visible.relation.rows.is_empty() { return Ok(false); }
    equivalent_diagnostic_read(db, turn, sql, visible, reference)
}

/// Missing targets can be proved by observing the correctly scoped empty relation.
pub(in crate::procedural_sql::oracle::grading) fn equivalent_diagnostic_read(
    db: &SqlxMultiDbBackend, turn: &CausalTurn, sql: &str, visible: &WireVisiblePage, reference: &str,
) -> anyhow::Result<bool> {
    if visible.rows_truncated { return Ok(false); }
    let sources = read_tables(db, [reference]).map_err(anyhow::Error::msg)?;
    if sources.is_empty() || !sources.is_subset(&read_tables(db, [sql]).map_err(anyhow::Error::msg)?) {
        return Ok(false);
    }
    let schemas = db.discover_schemas_metadata()?;
    let bind = |query| match portia_sql::bind_sql_for_dialect(query, db.dialect(), Some(&schemas))? {
        portia_sql::BoundSqlStatement::Read(bound) => Ok(bound),
        _ => anyhow::bail!("Ask evidence requires a read"),
    };
    let expected_sources = bind(reference)?;
    let actual_sources = bind(sql)?;
    if !expected_sources.column_refs.is_subset(&actual_sources.column_refs) {
        return Ok(false);
    }
    let parse = |query: &str| sqlparser::parser::Parser::parse_sql(&sqlparser::dialect::SQLiteDialect {}, query);
    let identical = parse(sql)? == parse(reference)?;
    // An identical bound expression has the same behavior under all inputs. Alternate expressions
    // need a witness on which the answer changes, in addition to agreement on every supplied world.
    if identical { return Ok(true); }
    for mutant in &turn.mutants { validate_mutant(&mutant.sql)?; }
    let clone = db.clone_sqlite_isolated()?;
    let pool = sqlite_pool(&clone)?;
    clone.block_on(async {
        let mut tx = pool.begin().await?;
        let base_reference = query(&mut tx, reference).await?;
        if !physically_equal(&base_reference, &visible.relation, false) { return Ok(false); }
        let mut changes = false;
        for mutant in &turn.mutants {
            let mut sp = tx.begin().await?;
            sqlx::raw_sql(&mutant.sql).execute(&mut *sp).await?;
            let expected = query(&mut sp, reference).await?;
            let actual = query(&mut sp, sql).await?;
            sp.rollback().await?;
            if !physically_equal(&actual, &expected, false) { return Ok(false); }
            changes |= !physically_equal(&base_reference, &expected, false);
        }
        tx.rollback().await?;
        Ok(changes)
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
    let (ordered, alternate_projections) = output_shape;
    let receipt = ledger.current_cursor().ok_or(F::MissingTableRead)?;
    let (payload, source) = result;
    if recorded
        && (source == ResultRowSource::ExplicitRows
            || payload.verified_sql.as_deref().map(str::trim) != Some(receipt.sql.trim()))
    {
        return Err(F::UngroundedReadRows);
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
    for witness in witnesses {
        match witness {
            BoundWitness::LowerSql(sql)
            | BoundWitness::UpperSql(sql)
            | BoundWitness::PointSql(sql)
            | BoundWitness::NonNegativeMeanRowsSql(sql) => validate_read(sql)?,
        }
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
    let mut candidate = Candidate {
        turn,
        reference,
        sql: receipt.sql,
        visible: &receipt.page,
        ordered,
        alternate_projections,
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
    let alternatives = witnesses.len() + alternate_projections.len() + 1;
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
                for (bound, upper) in [(SharpBoundSpec::Point{value:lo,law},lo),
                    (SharpBoundSpec::ClosedInterval{lo,hi:lo+span,law},lo+span),
                    (SharpBoundSpec::LowerBoundedRay{lo,law},(target+1).max(lo))] {
                    let outcomes = (lo..=upper).map(|n| test_threshold(cmp,n.into(),1,target)).collect::<BTreeSet<_>>();
                    let expected = (outcomes.len()==1).then(|| *outcomes.first().unwrap());
                    prop_assert_eq!(fiber_decision(&bound,cmp,target),expected);
                }
            }
        }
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
