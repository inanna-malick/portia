//! Causal read obligations are checked on the actual final cursor in the live state and
//! each independent predicate-boundary SQLite world. Earlier exploration cannot substitute.
use super::super::super::snapshot::sqlite_pool;
use super::super::archive::SessionReadReceipt;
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

fn member_floor(page: &TypedRelation) -> Option<(i128, i128)> {
    let mut contribution = 0_i128;
    let mut population = None;
    let mut members = BTreeSet::new();
    for row in &page.rows {
        let [key, floor, total] = row.as_slice() else {
            return None;
        };
        let floor = integer(floor)?;
        let total = integer(total)?;
        if key == &SqlScalar::Null
            || !members.insert(key)
            || floor < 0
            || total <= 0
            || population.replace(total).is_some_and(|p| p != total)
        {
            return None;
        }
        contribution += i128::from(floor);
    }
    let population = population?;
    (i128::try_from(members.len()).ok()? <= i128::from(population))
        .then_some((contribution, i128::from(population)))
}

fn physically_equal(a: &TypedRelation, b: &TypedRelation, ordered: bool) -> bool {
    if a.columns.len() != b.columns.len() || a.rows.len() != b.rows.len() {
        return false;
    }
    let same = |a: &[SqlScalar], b: &[SqlScalar]| {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.key_eq(b))
    };
    let mut a: Vec<_> = a.rows.iter().collect();
    let mut b: Vec<_> = b.rows.iter().collect();
    if !ordered {
        a.sort_unstable();
        b.sort_unstable();
    }
    a.into_iter().zip(b).all(|(a, b)| same(a, b))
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
    ordered: bool,
}

impl Candidate<'_> {
    /// Retain the same physical explanation across the base and every mutant.
    async fn consistent(
        &self,
        conn: &mut SqliteConnection,
        base: bool,
        surviving: &mut [bool],
    ) -> anyhow::Result<()> {
        let actual = query(conn, self.sql).await?;
        let reference = query(conn, self.reference).await?;
        let mut exact = physically_equal(&actual, &reference, self.ordered);
        match &self.turn.read_obligation {
            ReadObligation::ExactRelation => {
                if base { exact &= !self.visible.rows_truncated; }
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
                for (eligible, law) in surviving[1..].iter_mut().zip(witnesses) {
                    if !*eligible {
                        continue;
                    }
                    let (sql, direction) = match law {
                        BoundWitness::LowerSql(sql) => (sql, Some(true)),
                        BoundWitness::UpperSql(sql) => (sql, Some(false)),
                        BoundWitness::PointSql(sql) => (sql, None),
                        BoundWitness::NonNegativeMeanRowsSql(sql) => {
                            let members = query(conn, sql).await?;
                            let set: BTreeSet<_> = members.rows.iter().collect();
                            *eligible = actual.columns.len() == 3
                                && actual.rows.iter().all(|r| set.contains(r));
                            if base {
                                *eligible &=
                                    member_floor(&self.visible.relation).and_then(|(sum, n)| {
                                        one_sided(true, *comparison, sum, n, *target)
                                    }) == Some(decision);
                            }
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

pub(in crate::procedural_sql::oracle::grading) fn check(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    receipt: &SessionReadReceipt<'_>,
    result: (&ResultPayload, ResultRowSource),
    recorded: bool,
    reference: &str,
    ordered: bool,
) -> Check {
    let (payload, source) = result;
    if recorded
        && (source == ResultRowSource::ExplicitRows
            || payload.verified_sql.as_deref().map(str::trim) != Some(receipt.sql.trim()))
    {
        return Err(F::UngroundedReadRows);
    }
    if source == ResultRowSource::ReturnEmpty && (!payload.rows.is_empty() || !receipt.page.relation.rows.is_empty()) {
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
    let candidate = Candidate {
        turn,
        reference,
        sql: receipt.sql,
        visible: &receipt.page,
        ordered,
    };
    let alternatives = match &turn.read_obligation {
        ReadObligation::Threshold { witnesses, .. } => witnesses.len() + 1,
        _ => 1,
    };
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
