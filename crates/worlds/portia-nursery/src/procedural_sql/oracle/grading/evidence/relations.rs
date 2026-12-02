//! Evidence relations observed by the operator. A single query can reveal several facts.
//! A fixed projection must work on the recorded database and every independent mutant.
mod filtered;
mod grouped;
mod join;
pub(in crate::procedural_sql::oracle::grading) use join::key_substitutions;
mod keyed;
mod population;
mod projection;

use super::super::kripke::fiber::{physically_equal, query, validate_mutant, witness_sql};
use super::super::{read_tables, WireVisiblePage};
use super::super::kripke::FiberTransaction;
use crate::procedural_sql::oracle::snapshot::wire_relation;
use crate::procedural_sql::{AskGrounding, CausalTurn};
use anyhow::Result;
use portia_sql::{BoundSqlStatement, SqlDialectKind, SqlxMultiDbBackend, TypedRelation};
use projection::{expand_wildcard, expression, parse, scoped_projection, select};
use sqlparser::ast::{
    Expr, FunctionArg, FunctionArgExpr, FunctionArguments, GroupByExpr, Query, SelectItem, SetExpr,
};

type Reads<'a> = &'a [(&'a str, &'a WireVisiblePage)];

/// A displayed key can identify another row only when its full value was disclosed.
fn query_complete_receipt(db: &SqlxMultiDbBackend, sql: &str) -> Result<TypedRelation> {
    let result = db.query_readonly(sql, Default::default(), None)?;
    anyhow::ensure!(result.rows.iter().flatten().all(|cell|
        portia_runtime::truncate_wire_cell_value(cell) == *cell),
        "wire receipt contains a clipped cell");
    wire_relation(result)
}

// PostgreSQL room handles allow rollback-only fibers even when their session policy is
// read-only. A SQLite file opened OS-read-only needs a writable snapshot first.
fn writable_sqlite_copy(db: &SqlxMultiDbBackend) -> Result<Option<SqlxMultiDbBackend>> {
    (db.is_read_only() && db.dialect() == SqlDialectKind::Sqlite)
        .then(|| db.clone_sqlite_isolated()).transpose()
}

fn catalog_key(name: &str, dialect: SqlDialectKind) -> String {
    match dialect {
        SqlDialectKind::Sqlite => name.to_ascii_lowercase(),
        SqlDialectKind::Postgres | SqlDialectKind::MySql => name.to_owned(),
    }
}

fn project(relation: &TypedRelation, columns: &[usize]) -> TypedRelation {
    TypedRelation {
        columns: columns
            .iter()
            .map(|&i| relation.columns[i].clone())
            .collect(),
        rows: relation
            .rows
            .iter()
            .map(|row| columns.iter().map(|&i| row[i].clone()).collect())
            .collect(),
    }
}

struct Observation<'a> {
    sql: &'a str,
    page: &'a WireVisiblePage,
    syntax: Box<Query>,
    worlds: Vec<TypedRelation>,
    supported: Vec<bool>,
}

fn same_column(
    values: &[TypedRelation],
    expected: &[TypedRelation],
    col: usize,
    target: usize,
) -> bool {
    values.iter().zip(expected).all(|(actual, reference)| {
        actual.rows.len() == reference.rows.len()
            && physically_equal(
                &project(actual, &[col]),
                &project(reference, &[target]),
                false,
            )
    })
}

fn witnessed_columns(
    candidate: &Observation<'_>,
    reference: &Query,
    expected: &[TypedRelation],
    dialect: SqlDialectKind,
) -> Vec<Option<usize>> {
    let width = candidate.page.relation.columns.len();
    (0..expected[0].columns.len())
        .map(|target| {
            if !candidate.supported.get(target).copied().unwrap_or(false) {
                return None;
            }
            let wanted = scoped_projection(reference, target, dialect);
            let varying = expected[1..].iter().any(|world| {
                !physically_equal(
                    &project(world, &[target]),
                    &project(&expected[0], &[target]),
                    false,
                )
            });
            let mut possible = Vec::new();
            for i in 0..width {
                let direct = wanted.is_some() && scoped_projection(&candidate.syntax, i, dialect) == wanted;
                // The entire population can vary while a literal projected next to a real column
                // stays fixed. A copied constant cannot establish the origin of that field.
                let literal = select(&candidate.syntax)
                    .and_then(|s| s.projection.get(i))
                    .and_then(expression)
                    .is_some_and(|expr| matches!(expr, Expr::Value(_)));
                let same_origin = select(reference)
                    .and_then(|s| s.projection.get(target))
                    .and_then(expression)
                    .zip(
                        select(&candidate.syntax)
                            .and_then(|s| s.projection.get(i))
                            .and_then(expression),
                    )
                    .is_some_and(|(a, b)| a == b && !literal);
                let column_in_varying_tuple = same_origin
                    && expected[0].columns.len() > 1
                    && expected[1..]
                        .iter()
                        .any(|r| !physically_equal(r, &expected[0], false));
                if (direct || !literal && (varying || column_in_varying_tuple))
                    && same_column(&candidate.worlds, expected, i, target)
                {
                    possible.push((i, direct, same_origin));
                }
            }
            // Distinct columns that happen to have the same cells need a physical disambiguator.
            for preference in [2, 1, 0] {
                let mut preferred =
                    possible
                        .iter()
                        .filter(|(_, direct, origin)| match preference {
                            2 => *direct,
                            1 => *origin,
                            _ => true,
                        });
                if let Some((i, ..)) = preferred.next() {
                    return preferred.next().is_none().then_some(*i);
                }
            }
            None
        })
        .collect()
}

fn counts_rows(q: &Query) -> bool {
    let Some(s) = select(q) else {
        return false;
    };
    let [item] = s.projection.as_slice() else {
        return false;
    };
    let Some(Expr::Function(f)) = expression(item) else {
        return false;
    };
    f.name.to_string().eq_ignore_ascii_case("count")
        && f.over.is_none()
        && f.filter.is_none()
        && matches!(&f.args, FunctionArguments::List(list) if list.duplicate_treatment.is_none()
            && list.clauses.is_empty() && matches!(list.args.as_slice(), [FunctionArg::Unnamed(FunctionArgExpr::Wildcard)]))
        && matches!(&s.group_by, GroupByExpr::Expressions(v, _) if v.is_empty())
}

fn proves_cardinality(candidate: &Observation<'_>, expected: &[TypedRelation]) -> bool {
    // A complete scoped relation proves COUNT(*), including zero. Require a population-changing
    // witness so an unrelated empty query cannot stand in for the missing target.
    candidate.supported == [true] && expected[1..].iter().any(|r| !physically_equal(r, &expected[0], false))
        && candidate.worlds.iter().zip(expected).all(|(actual, wanted)| matches!(wanted.rows.as_slice(),
            [row] if matches!(row.as_slice(), [portia_sql::SqlScalar::Int(n)] if usize::try_from(*n) == Ok(actual.rows.len()))))
}

fn proof(observations: &[Observation<'_>], reference: &Query, expected: &[TypedRelation], dialect: SqlDialectKind) -> bool {
    let mut disclosed = vec![false; expected[0].columns.len()];
    for observation in observations {
        if counts_rows(reference) && proves_cardinality(observation, expected) {
            return true;
        }
        let map = witnessed_columns(observation, reference, expected, dialect);
        for (covered, column) in disclosed.iter_mut().zip(&map) {
            *covered |= column.is_some();
        }
        if let Some(projection) = map.into_iter().collect::<Option<Vec<_>>>() {
            if observation
                .worlds
                .iter()
                .zip(expected)
                .all(|(actual, wanted)| {
                    physically_equal(&project(actual, &projection), wanted, false)
                })
            {
                return true;
            }
        }
    }
    // Independent scalar reads belong to the same singleton. Multi-row facts have to
    // preserve their associations; two independently reordered bags do not prove a tuple.
    !disclosed.is_empty()
        && disclosed.into_iter().all(|found| found)
        && expected.iter().all(|r| r.rows.len() == 1)
}

/// Authenticate the numerator and the non-NULL count of a mean independently,
/// preserving the scope and contribution expression on every world.
fn mean_components(q: &Query, dialect: SqlDialectKind) -> Option<[String; 3]> {
    if select(q)?.projection.len() != 1 {
        return None;
    }
    let mut q = scoped_projection(q, 0, dialect)?;
    let SetExpr::Select(s) = q.body.as_mut() else {
        return None;
    };
    let [SelectItem::UnnamedExpr(Expr::Function(f))] = s.projection.as_mut_slice() else {
        return None;
    };
    if !f.name.to_string().eq_ignore_ascii_case("AVG") || f.filter.is_some() || f.over.is_some() {
        return None;
    }
    let FunctionArguments::List(args) = &f.args else {
        return None;
    };
    if args.duplicate_treatment.is_some()
        || !args.clauses.is_empty()
        || !matches!(
            args.args.as_slice(),
            [FunctionArg::Unnamed(FunctionArgExpr::Expr(_))]
        )
    {
        return None;
    }
    let mut count = f.clone();
    count.name.0[0] = sqlparser::ast::Ident::new("COUNT");
    let mut population = count.clone();
    let FunctionArguments::List(args) = &mut population.args else {
        unreachable!()
    };
    args.args = vec![FunctionArg::Unnamed(FunctionArgExpr::Wildcard)];
    f.name.0[0] = sqlparser::ast::Ident::new(match dialect {
        SqlDialectKind::Sqlite => "TOTAL",
        SqlDialectKind::Postgres | SqlDialectKind::MySql => "SUM",
    });
    let components = [f.clone(), count, population].map(|function| {
        let mut q = q.clone();
        let SetExpr::Select(s) = q.body.as_mut() else {
            unreachable!()
        };
        s.projection = vec![SelectItem::UnnamedExpr(Expr::Function(function))];
        q.to_string()
    });
    Some(components)
}

/// Project only genuinely observed aggregate operands. A clock displayed in an
/// adjacent column must not supply the dependencies of a hardcoded elapsed total.
fn aggregate_receipts(reads: Reads<'_>, names: &[&str], dialect: SqlDialectKind) -> Vec<(String, WireVisiblePage)> {
    let mut operands = Vec::new();
    for &(sql, page) in reads {
        let Some(q) = parse(sql, dialect).filter(|_| !page.rows_truncated && page.relation.rows.len() == 1)
        else {
            continue;
        };
        let Some(select) = select(&q) else { continue };
        for (index, item) in select.projection.iter().enumerate() {
            let Some(Expr::Function(f)) = expression(item) else {
                continue;
            };
            if index >= page.relation.columns.len()
                || f.over.is_some()
                || !names
                    .iter()
                    .any(|name| f.name.to_string().eq_ignore_ascii_case(name))
            {
                continue;
            }
            if let Some(projected) = scoped_projection(&q, index, dialect) {
                operands.push((
                    projected.to_string(),
                    WireVisiblePage {
                        null_elimination: Default::default(),
                        relation: project(&page.relation, &[index]),
                        rows_truncated: false,
                    },
                ));
            }
        }
    }
    operands
}

/// A complete zero count on the scoped population entails the empty relation.
/// Keep the original FROM and WHERE, and replay that count on every mutant,
/// including worlds where a previously settled bill becomes an open balance.
fn empty_from_count(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    reads: Reads<'_>,
    reference: &Query,
) -> Result<bool> {
    let mut counted = reference.clone();
    let SetExpr::Select(s) = counted.body.as_mut() else {
        return Ok(false);
    };
    if s.projection.is_empty()
        || !s.projection.iter().all(|item| {
            matches!(
                expression(item),
                Some(Expr::Identifier(_) | Expr::CompoundIdentifier(_))
            )
        })
        || s.distinct.is_some()
        || s.having.is_some()
        || counted.limit.is_some()
        || counted.offset.is_some()
        || counted.fetch.is_some()
        || !matches!(&s.group_by, GroupByExpr::Expressions(groups, _) if groups.is_empty())
    {
        return Ok(false);
    }
    let counts = aggregate_receipts(reads, &["COUNT"], db.dialect());
    let zero = portia_sql::SqlScalar::Int(0);
    let observed: Vec<_> = counts.iter()
        .filter(|(_, p)| matches!(p.relation.rows.as_slice(), [row] if matches!(row.as_slice(), [n] if n.key_eq(&zero))))
        .map(|(sql, page)| (sql.as_str(), page)).collect();
    if observed.is_empty() {
        return Ok(false);
    }
    let projection = parse("SELECT COUNT(*)", db.dialect()).expect("static COUNT projection");
    s.projection = select(&projection)
        .expect("static SELECT")
        .projection
        .clone();
    counted.order_by = None;
    observed_query(db, turn, &observed, &counted.to_string(), None)
}

/// Inputs are authenticated wire pages retained in the ledger's current epoch.
/// Only read SQL already observed by the agent is compared with the declared physical fact.
pub(in crate::procedural_sql::oracle::grading) fn observed_relation(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    reads: Reads<'_>,
    reference: &str,
) -> Result<bool> {
    let reference = witness_sql(turn, reference, db.dialect());
    if observed_query(db, turn, reads, &reference, None)? {
        return Ok(true);
    }
    for (index, &(sql, page)) in reads.iter().enumerate().skip(1) {
        if page.rows_truncated { continue; }
        for lifted in key_substitutions(db, &reads[..index], sql)? {
            if observed_query(db, turn, &[(lifted.as_str(), page)], &reference, None)? { return Ok(true); }
        }
    }
    let Some(syntax) = parse(&reference, db.dialect()) else {
        return Ok(false);
    };
    if let Some(broader) = projection::before_displayed_filter(&syntax) {
        if observed_query(db, turn, reads, &broader.to_string(), None)? {
            return Ok(true);
        }
    }
    let Some([total, count, population]) = mean_components(&syntax, db.dialect()) else {
        return Ok(grouped::observed(db, turn, reads, &syntax)?
            || empty_from_count(db, turn, reads, &syntax)?
            || join::observed(db, turn, reads, &syntax)?);
    };
    let totals = aggregate_receipts(reads, &["SUM", "TOTAL"], db.dialect());
    let counts = aggregate_receipts(reads, &["COUNT"], db.dialect());
    if totals.is_empty() || counts.is_empty() {
        return Ok(false);
    }
    let totals: Vec<_> = totals.iter().map(|(s, p)| (s.as_str(), p)).collect();
    let counts: Vec<_> = counts.iter().map(|(s, p)| (s.as_str(), p)).collect();
    Ok(observed_query(db, turn, &totals, &total, None)?
        && observed_query(db, turn, &counts, &count, Some(&population))?)
}

/// For the denominator of AVG, the whole-population count may establish the
/// non-NULL count only if the values coincide and remain positive on every replay.
fn observed_query(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    reads: Reads<'_>,
    reference: &str,
    population: Option<&str>,
) -> Result<bool> {
    let Some(syntax) = parse(reference, db.dialect()) else {
        return Ok(false);
    };
    let scope = population.and_then(|sql| parse(sql, db.dialect()));
    let dependencies = scope.as_deref().unwrap_or(&syntax);
    let sources = read_tables(db, [reference]).map_err(anyhow::Error::msg)?;
    if sources.is_empty() {
        return Ok(false);
    }
    if population.is_none()
        && reads
            .iter()
            .any(|(sql, page)| !page.rows_truncated && sql.trim() == reference.trim())
    {
        return Ok(true);
    }
    let schemas = db.discover_schemas_metadata()?;
    let bind =
        |s: &str| match portia_sql::bind_sql_for_dialect(s, db.dialect(), Some(&schemas)).ok()? {
            BoundSqlStatement::Read(read) => Some(read),
            _ => None,
        };
    let Some(required) = bind(reference) else {
        return Ok(false);
    };
    let disclosed = filtered::disclosed_null_columns(db, turn, reads, &required)?;
    let width = select(&syntax).map_or(0, |s| s.projection.len());
    let mut requirements = Vec::new();
    for index in 0..width {
        let mut projected = dependencies.clone();
        let SetExpr::Select(s) = projected.body.as_mut() else {
            unreachable!()
        };
        s.projection = vec![s.projection[index].clone()];
        let sql = projected.to_string();
        let columns = bind(&sql).unwrap_or_else(|| required.clone()).column_refs;
        let dependencies = read_tables(db, [sql.as_str()]).unwrap_or_else(|_| sources.clone());
        requirements.push((dependencies, columns));
    }
    let mut candidates = Vec::new();
    for &(sql, page) in reads {
        if page.rows_truncated {
            continue;
        }
        let Some(mut actual) = parse(sql, db.dialect()) else {
            continue;
        };
        // Identical parsed reads on verified wire pages entail the same relation on any world.
        if population.is_none() && actual == syntax {
            return Ok(true);
        }
        expand_wildcard(&mut actual, &page.relation.columns, db.dialect());
        let actual_sources = read_tables(db, [sql]).map_err(anyhow::Error::msg)?;
        let Some(bound) = bind(sql) else { continue };
        let supported: Vec<_> = requirements
            .iter()
            .map(|(tables, columns)| {
                tables.is_subset(&actual_sources)
                    && columns.iter().all(|(t, c)| {
                        (c.is_none() && bound.referenced_tables.contains(t))
                            || bound.column_refs.contains(&(t.clone(), c.clone()))
                            || bound.column_refs.contains(&(t.clone(), None))
                            || c.as_ref().is_some_and(|name| disclosed.contains(&(catalog_key(t.as_str(), db.dialect()), catalog_key(name, db.dialect()))))
                    })
            })
            .collect();
        if supported.iter().any(|b| *b) {
            candidates.push(Observation {
                sql,
                page,
                syntax: actual,
                worlds: Vec::new(),
                supported,
            });
        }
    }
    if candidates.is_empty() {
        return Ok(false);
    }
    for mutant in &turn.mutants {
        validate_mutant(&mutant.sql, db.dialect())?;
    }
    let copy = writable_sqlite_copy(db)?;
    let db = copy.as_ref().unwrap_or(db);
    let mut expected = Vec::new();
    let proven: bool = db.block_on(async {
        let mut tx = FiberTransaction::open(db).await?;
        expected.push(query(&mut tx, reference).await?);
        for candidate in &mut candidates {
            if let Ok(actual) = query(&mut tx, candidate.sql).await {
                if physically_equal(&actual, &candidate.page.relation, false) {
                    candidate.worlds.push(actual);
                }
            }
        }
        candidates.retain(|c| !c.worlds.is_empty());
        for mutant in &turn.mutants {
            let mut sp = tx.begin().await?;
            sp.execute(&mutant.sql).await?;
            expected.push(query(&mut sp, reference).await?);
            for candidate in &mut candidates {
                if let Ok(actual) = query(&mut sp, candidate.sql).await {
                    candidate.worlds.push(actual);
                }
            }
            candidates.retain(|c| c.worlds.len() == expected.len());
            sp.rollback().await?;
        }
        tx.rollback().await?;
        if let Some(scope) = scope {
            let positive = expected.iter().all(|r| {
                matches!(r.rows.as_slice(), [row]
                if matches!(row.as_slice(), [portia_sql::SqlScalar::Int(n)] if *n > 0))
            });
            return anyhow::Ok(positive
                && (proof(&candidates, &scope, &expected, db.dialect())
                    || proof(&candidates, &syntax, &expected, db.dialect())));
        }
        Ok(proof(&candidates, &syntax, &expected, db.dialect()))
    })?;
    if proven || population.is_some() {
        return Ok(proven);
    }
    if counts_rows(&syntax) && filtered::observed_null_count(db, turn, &candidates, &syntax, &schemas)? {
        return Ok(true);
    }
    keyed::observed(db, turn, &candidates, &syntax, reference, &schemas, &expected)
}

/// The complete dated assignment history also establishes both the surviving tier and
/// the absence of Saturday coverage. Recover its account scope from the signed read.
fn membership_history(turn: &CausalTurn, rule: &AskGrounding, dialect: SqlDialectKind) -> Option<String> {
    use crate::procedural_sql::{ArcTemplate, ResolutionLocus, StoryBeat};
    use sqlparser::ast::BinaryOperator;
    if (turn.arc, turn.beat, turn.resolution) != (
        ArcTemplate::BitemporalBilling, StoryBeat::Complication, ResolutionLocus::EvidenceStraddlesTarget,
    ) {
        return None;
    }
    let [_, current] = rule.required_reads.as_slice() else { return None };
    let [start_fact] = rule.facts.as_slice() else { return None };
    let mut history = parse(current, dialect)?;
    let SetExpr::Select(s) = history.body.as_mut() else { return None };
    let Expr::BinaryOp { left: account, op: BinaryOperator::And, right } = s.selection.take()? else {
        return None;
    };
    let Expr::IsNull(end) = *right else { return None };
    let Expr::CompoundIdentifier(names) = end.as_ref() else { return None };
    let [table, _] = names.as_slice() else { return None };
    if portia_sql::TableName::from_ast_ident(table, dialect)
        != portia_sql::TableName::for_dialect(&start_fact.table, dialect) || s.projection.len() != 3 {
        return None;
    }
    s.projection.push(SelectItem::UnnamedExpr(*end));
    s.selection = Some(*account);
    Some(history.to_string())
}

/// Exact decimals travel as quoted text on the wire. Only PostgreSQL's description of
/// the original read can distinguish a displayed decimal from a text identifier.
fn observed_citation(db: &SqlxMultiDbBackend, reads: Reads<'_>, wanted: &portia_sql::SqlScalar) -> Result<bool> {
    use portia_sql::{LiveSqlxPool, SqlScalar};
    use sqlx::{Column, Executor, TypeInfo};

    if reads.iter().any(|(_, page)| page.relation.rows.iter().flatten().any(|cell| cell.key_eq(wanted))) {
        return Ok(true);
    }
    let LiveSqlxPool::Postgres(pool) = db.pool() else { return Ok(false) };
    if !matches!(wanted, SqlScalar::Int(_) | SqlScalar::UInt(_) | SqlScalar::Real(_)) {
        return Ok(false);
    }
    for &(sql, page) in reads {
        let candidate_columns: std::collections::BTreeSet<_> = page.relation.rows.iter()
            .flat_map(|row| row.iter().enumerate()).filter_map(|(i, cell)| {
                let SqlScalar::Text(raw) = cell else { return None };
                super::super::super::snapshot::snapshot_decimal(raw).key_eq(wanted).then_some(i)
            }).collect();
        if !candidate_columns.is_empty() {
            let result = db.block_on(pool.describe(sql))?;
            if candidate_columns.into_iter().any(|i|
                result.columns().get(i).is_some_and(|column| column.type_info().name() == "NUMERIC")) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub(in crate::procedural_sql::oracle::grading) fn observed_grounding(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    rule: &AskGrounding,
    reads: Reads<'_>,
) -> Result<bool> {
    let mut seen_citations = true;
    for value in &rule.required_citations {
        if !observed_citation(db, reads, value)? {
            seen_citations = false;
            break;
        }
    }
    for arm in std::iter::once(&rule.required_reads)
        .filter(|_| seen_citations)
        .chain(&rule.alternative_reads)
    {
        if arm.is_empty() {
            continue;
        }
        let mut complete = true;
        for reference in arm {
            if !observed_relation(db, turn, reads, reference)? {
                complete = false;
                break;
            }
        }
        if complete {
            return Ok(true);
        }
    }
    if let Some(history) = membership_history(turn, rule, db.dialect()).filter(|_| seen_citations) {
        if observed_relation(db, turn, reads, &history)? {
            return Ok(true);
        }
    }
    Ok((rule.required_reads.is_empty() && rule.alternative_reads.is_empty() && seen_citations)
        || population::observed(db, turn, rule, reads)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedural_sql::{
        query_sqlite_relation, ArcTemplate, PredicateBoundary, PredicateMutant, ResolutionLocus,
        StoryBeat,
    };
    use portia_sql::DbTarget;

    #[test]
    fn postgres_mean_requires_the_observed_numeric_column_on_every_mutant() -> Result<()> {
        use crate::procedural_sql::{tree::BranchTreeConfig, NurseryDatabaseSweep, NurseryDialect};

        let sweep = NurseryDatabaseSweep::start(NurseryDialect::Postgres)?;
        let world = BranchTreeConfig::default().materialize().world;
        let db = sweep.world(&world)?.fork()?.open()?;
        db.execute_raw_setup(r#"CREATE TABLE "GraderPair" (id INTEGER PRIMARY KEY,
            "Amount" NUMERIC(8,2), amount NUMERIC(8,2));
            INSERT INTO "GraderPair" VALUES (1,8.25,8.25),(2,8.25,8.25),(3,NULL,NULL);"#)?;
        let mut turn = CausalTurn::new(ArcTemplate::GovernedRemediation, StoryBeat::Resolution,
            ResolutionLocus::DbSettled);
        turn.mutants.push(PredicateMutant {
            kind: PredicateBoundary::MissingFilter,
            sql: r#"UPDATE "GraderPair" SET "Amount"=18.25 WHERE id=1;"#.into(),
        });
        let numerator = r#"SELECT SUM("Amount") FROM "GraderPair""#;
        let other = r#"SELECT SUM(amount) FROM "GraderPair""#;
        let denominator = r#"SELECT COUNT("Amount") FROM "GraderPair""#;
        let page = |sql| -> Result<WireVisiblePage> {
            Ok(WireVisiblePage { null_elimination: Default::default(),
                relation: query_complete_receipt(&db, sql)?, rows_truncated: false })
        };
        let expected = r#"SELECT AVG("Amount") FROM "GraderPair""#;
        let sum = page(numerator)?;
        let wrong = page(other)?;
        let count = page(denominator)?;
        assert_eq!(sum.relation.rows, wrong.relation.rows);
        assert!(observed_relation(&db, &turn, &[(numerator, &sum), (denominator, &count)], expected)?);
        assert!(!observed_relation(&db, &turn, &[(other, &wrong), (denominator, &count)], expected)?);
        assert_eq!(page(numerator)?.relation, sum.relation);
        let numeric = "SELECT CAST(160 AS NUMERIC)";
        let text = "SELECT CAST('160' AS TEXT)";
        let numeric_page = page(numeric)?;
        let text_page = page(text)?;
        assert_eq!(numeric_page.relation.rows, text_page.relation.rows);
        let wanted = portia_sql::SqlScalar::Int(160);
        assert!(observed_citation(&db, &[(numeric, &numeric_page)], &wanted)?);
        assert!(!observed_citation(&db, &[(text, &text_page)], &wanted)?);

        Ok(())
    }

    #[test]
    fn separate_scalars_compose_without_crossing_rows_or_scopes() {
        let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
        db.execute_raw_setup(
            "CREATE TABLE sample(id INTEGER PRIMARY KEY,a INTEGER,b INTEGER);
            INSERT INTO sample VALUES(1,10,20),(2,11,21);",
        )
        .unwrap();
        let mut turn = CausalTurn::new(
            ArcTemplate::GovernedRemediation,
            StoryBeat::Resolution,
            ResolutionLocus::DbSettled,
        );
        turn.mutants.push(PredicateMutant {
            kind: PredicateBoundary::MissingFilter,
            sql: "UPDATE sample SET b=30 WHERE id=1;".into(),
        });
        let evidence = |queries: &[&str], reference| {
            let pages: Vec<_> = queries
                .iter()
                .map(|s| WireVisiblePage {
                    null_elimination: Default::default(),
                    relation: query_sqlite_relation(&db, s).unwrap(),
                    rows_truncated: false,
                })
                .collect();
            let reads: Vec<_> = queries.iter().copied().zip(&pages).collect();
            observed_relation(&db, &turn, &reads, reference).unwrap()
        };
        assert!(evidence(
            &[
                "SELECT a AS lo FROM sample WHERE id=1",
                "SELECT b AS hi FROM sample WHERE id=1"
            ],
            "SELECT a,b FROM sample WHERE id=1"
        ));
        assert!(!evidence(
            &[
                "SELECT a AS lo FROM sample WHERE id=1",
                "SELECT 20 AS hi FROM sample WHERE id=1"
            ],
            "SELECT a,b FROM sample WHERE id=1"
        ));
        assert!(evidence(
            &["SELECT b,id,a FROM sample"],
            "SELECT a,b FROM sample"
        ));
        assert!(!evidence(
            &["SELECT b FROM sample", "SELECT a FROM sample"],
            "SELECT a,b FROM sample"
        ));
        assert!(evidence(
            &["SELECT id FROM sample WHERE b=30"],
            "SELECT COUNT(*) FROM sample WHERE b=30"
        ));
        assert!(!evidence(
            &["SELECT id FROM sample WHERE b=30 AND 0"],
            "SELECT COUNT(*) FROM sample WHERE b=30"
        ));

        db.execute_raw_setup("INSERT INTO sample VALUES (3,12,NULL)")
            .unwrap();
        assert!(evidence(
            &["SELECT SUM(b) FROM sample", "SELECT COUNT(b) FROM sample"],
            "SELECT AVG(b) FROM sample"
        ));
        assert!(!evidence(
            &["SELECT SUM(b) FROM sample", "SELECT COUNT(*) FROM sample"],
            "SELECT AVG(b) FROM sample"
        ));
        assert!(!evidence(
            &[
                "SELECT TOTAL(b) FROM sample WHERE id=3",
                "SELECT COUNT(b) FROM sample WHERE id=3"
            ],
            "SELECT AVG(b) FROM sample WHERE id=3"
        ));
    }
}
