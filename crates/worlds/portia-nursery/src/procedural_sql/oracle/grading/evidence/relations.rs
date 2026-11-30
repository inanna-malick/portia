//! Evidence relations observed by the operator. A single query can reveal several facts.
//! A fixed projection must work on the recorded database and every independent mutant.
mod filtered;
mod join;
mod keyed;
mod population;

use super::super::kripke::fiber::{physically_equal, query, validate_mutant, witness_sql};
use super::super::{read_tables, WireVisiblePage};
use crate::procedural_sql::oracle::snapshot::sqlite_pool;
use crate::procedural_sql::{AskGrounding, CausalTurn};
use anyhow::Result;
use portia_sql::{BoundSqlStatement, SqlxMultiDbBackend, TypedRelation};
use sqlparser::ast::{
    Expr, FunctionArg, FunctionArgExpr, FunctionArguments, GroupByExpr, Query, Select, SelectItem,
    SetExpr, Statement,
};
use sqlparser::{dialect::SQLiteDialect, parser::Parser};
use sqlx::Connection;

type Reads<'a> = &'a [(&'a str, &'a WireVisiblePage)];

fn parse(sql: &str) -> Option<Box<Query>> {
    let mut statements = Parser::parse_sql(&SQLiteDialect {}, sql).ok()?;
    match statements.pop()? {
        Statement::Query(query) if statements.is_empty() => Some(query),
        _ => None,
    }
}

fn select(q: &Query) -> Option<&Select> {
    match q.body.as_ref() {
        SetExpr::Select(s) => Some(s),
        _ => None,
    }
}

fn expression(item: &SelectItem) -> Option<&Expr> {
    match item {
        SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => Some(expr),
        _ => None,
    }
}

// On a single physical table SQLite labels every wildcard field by its real column.
// The ledger already authenticated those labels and the complete visible page.
fn expand_wildcard(q: &mut Query, columns: &[String]) {
    let SetExpr::Select(s) = q.body.as_mut() else {
        return;
    };
    let [source] = s.from.as_slice() else { return };
    if q.with.is_some()
        || !source.joins.is_empty()
        || !matches!(
            source.relation,
            sqlparser::ast::TableFactor::Table { args: None, .. }
        )
        || !matches!(
            s.projection.as_slice(),
            [SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(_, _)]
        )
    {
        return;
    }
    s.projection = columns
        .iter()
        .map(|col| {
            SelectItem::UnnamedExpr(Expr::Identifier(sqlparser::ast::Ident::new(col.clone())))
        })
        .collect();
}

fn aggregate(expr: &Expr) -> bool {
    matches!(expr, Expr::Function(f) if f.over.is_none()
        && ["count", "avg", "sum", "min", "max", "total"].iter()
            .any(|name| f.name.to_string().eq_ignore_ascii_case(name)))
}

/// SQLite resolves a qualified column on a single physical table identically through
/// that table's alias. Stop at a nested query, which introduces a new name scope.
struct SingleTableColumns(String);

impl sqlparser::ast::VisitorMut for SingleTableColumns {
    type Break = ();

    fn pre_visit_query(&mut self, _: &mut Query) -> std::ops::ControlFlow<()> {
        std::ops::ControlFlow::Break(())
    }

    fn post_visit_expr(&mut self, expr: &mut Expr) -> std::ops::ControlFlow<()> {
        let column = match expr {
            Expr::Identifier(column) => Some(column),
            Expr::CompoundIdentifier(names) => match names.as_mut_slice() {
                [table, column] if table.value.eq_ignore_ascii_case(&self.0) => Some(column),
                _ => None,
            },
            _ => None,
        };
        if let Some(column) = column {
            *expr = Expr::Identifier(sqlparser::ast::Ident::new(
                column.value.to_ascii_lowercase(),
            ));
        }
        std::ops::ControlFlow::Continue(())
    }
}

fn normalize_single_table(s: &mut Select) -> bool {
    let [from] = s.from.as_mut_slice() else {
        return true;
    };
    if !from.joins.is_empty() {
        return true;
    }
    let sqlparser::ast::TableFactor::Table {
        name,
        alias,
        args: None,
        ..
    } = &mut from.relation
    else {
        return true;
    };
    let [table] = name.0.as_mut_slice() else {
        return true;
    };
    if alias.as_ref().is_some_and(|a| !a.columns.is_empty()) {
        return false;
    }
    let qualifier = alias
        .take()
        .map_or_else(|| table.value.clone(), |a| a.name.value);
    *table = sqlparser::ast::Ident::new(table.value.to_ascii_lowercase());
    sqlparser::ast::VisitMut::visit(s, &mut SingleTableColumns(qualifier)).is_continue()
}

// Structural shortcut for unaliased, unbounded scopes where dropping other select items
// preserves row multiplicity. Other SQL shapes go through the independent SQLite replays.
fn scoped_projection(q: &Query, index: usize) -> Option<Query> {
    let mut q = q.clone();
    let SetExpr::Select(s) = q.body.as_mut() else {
        return None;
    };
    if s.distinct.is_some()
        || s.having.is_some()
        || q.limit.is_some()
        || q.offset.is_some()
        || q.fetch.is_some()
        || !matches!(&s.group_by, GroupByExpr::Expressions(exprs, _) if exprs.is_empty())
    {
        return None;
    }
    let expr = expression(s.projection.get(index)?)?.clone();
    if !aggregate(&expr)
        && s.projection.iter().enumerate().any(|(i, item)| {
            i != index
                && !matches!(
                    expression(item),
                    Some(Expr::Identifier(_) | Expr::CompoundIdentifier(_) | Expr::Value(_))
                )
        })
    {
        return None;
    }
    s.projection = vec![SelectItem::UnnamedExpr(expr)];
    q.order_by = None;
    if q.with.is_none() && !normalize_single_table(s) {
        return None;
    }
    Some(q)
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
) -> Vec<Option<usize>> {
    let width = candidate.page.relation.columns.len();
    (0..expected[0].columns.len())
        .map(|target| {
            if !candidate.supported.get(target).copied().unwrap_or(false) {
                return None;
            }
            let wanted = scoped_projection(reference, target);
            let varying = expected[1..].iter().any(|world| {
                !physically_equal(
                    &project(world, &[target]),
                    &project(&expected[0], &[target]),
                    false,
                )
            });
            let mut possible = Vec::new();
            for i in 0..width {
                let direct = wanted.is_some() && scoped_projection(&candidate.syntax, i) == wanted;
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

fn proof(observations: &[Observation<'_>], reference: &Query, expected: &[TypedRelation]) -> bool {
    let mut disclosed = vec![false; expected[0].columns.len()];
    for observation in observations {
        if counts_rows(reference) && proves_cardinality(observation, expected) {
            return true;
        }
        let map = witnessed_columns(observation, reference, expected);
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

/// A scalar SQLite AVG is TOTAL(x) / COUNT(x). Authenticate the two operands
/// independently, preserving the scope and contribution expression on every world.
fn mean_components(q: &Query) -> Option<[String; 3]> {
    if select(q)?.projection.len() != 1 {
        return None;
    }
    let mut q = scoped_projection(q, 0)?;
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
    f.name.0[0] = sqlparser::ast::Ident::new("TOTAL");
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
fn aggregate_receipts(reads: Reads<'_>, names: &[&str]) -> Vec<(String, WireVisiblePage)> {
    let mut operands = Vec::new();
    for &(sql, page) in reads {
        let Some(q) = parse(sql).filter(|_| !page.rows_truncated && page.relation.rows.len() == 1)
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
            if let Some(projected) = scoped_projection(&q, index) {
                operands.push((
                    projected.to_string(),
                    WireVisiblePage {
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
    let counts = aggregate_receipts(reads, &["COUNT"]);
    let zero = portia_sql::SqlScalar::Int(0);
    let observed: Vec<_> = counts.iter()
        .filter(|(_, p)| matches!(p.relation.rows.as_slice(), [row] if matches!(row.as_slice(), [n] if n.key_eq(&zero))))
        .map(|(sql, page)| (sql.as_str(), page)).collect();
    if observed.is_empty() {
        return Ok(false);
    }
    let projection = parse("SELECT COUNT(*)").expect("static COUNT projection");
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
    let reference = witness_sql(turn, reference);
    if observed_query(db, turn, reads, &reference, None)? {
        return Ok(true);
    }
    let Some(syntax) = parse(&reference) else {
        return Ok(false);
    };
    let Some([total, count, population]) = mean_components(&syntax) else {
        return Ok(empty_from_count(db, turn, reads, &syntax)?
            || join::observed(db, turn, reads, &syntax)?);
    };
    let totals = aggregate_receipts(reads, &["SUM", "TOTAL"]);
    let counts = aggregate_receipts(reads, &["COUNT"]);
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
    let Some(syntax) = parse(reference) else {
        return Ok(false);
    };
    let scope = population.and_then(parse);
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
        let Some(mut actual) = parse(sql) else {
            continue;
        };
        // Identical parsed reads on verified wire pages entail the same relation on any world.
        if population.is_none() && actual == syntax {
            return Ok(true);
        }
        expand_wildcard(&mut actual, &page.relation.columns);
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
        validate_mutant(&mutant.sql)?;
    }
    let clone = db.clone_sqlite_isolated()?;
    let pool = sqlite_pool(&clone)?;
    let mut expected = Vec::new();
    let proven: bool = clone.block_on(async {
        let mut tx = pool.begin().await?;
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
            sqlx::raw_sql(&mutant.sql).execute(&mut *sp).await?;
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
                && (proof(&candidates, &scope, &expected)
                    || proof(&candidates, &syntax, &expected)));
        }
        Ok(proof(&candidates, &syntax, &expected))
    })?;
    if proven || population.is_some() {
        return Ok(proven);
    }
    if counts_rows(&syntax) && filtered::observed_null_count(&clone, turn, &candidates, &syntax, &schemas)? {
        return Ok(true);
    }
    keyed::observed(&clone, turn, &candidates, &syntax, reference, &schemas, &expected)
}

/// The complete dated assignment history also establishes both the surviving tier and
/// the absence of Saturday coverage. Recover its account scope from the signed read.
fn membership_history(turn: &CausalTurn, rule: &AskGrounding) -> Option<String> {
    use crate::procedural_sql::{ArcTemplate, ResolutionLocus, StoryBeat};
    use sqlparser::ast::BinaryOperator;
    if (turn.arc, turn.beat, turn.resolution) != (
        ArcTemplate::BitemporalBilling, StoryBeat::Complication, ResolutionLocus::EvidenceStraddlesTarget,
    ) {
        return None;
    }
    let [_, current] = rule.required_reads.as_slice() else { return None };
    let [start_fact] = rule.facts.as_slice() else { return None };
    let mut history = parse(current)?;
    let SetExpr::Select(s) = history.body.as_mut() else { return None };
    let Expr::BinaryOp { left: account, op: BinaryOperator::And, right } = s.selection.take()? else {
        return None;
    };
    let Expr::IsNull(end) = *right else { return None };
    let Expr::CompoundIdentifier(names) = end.as_ref() else { return None };
    let [table, _] = names.as_slice() else { return None };
    if !table.value.eq_ignore_ascii_case(&start_fact.table) || s.projection.len() != 3 {
        return None;
    }
    s.projection.push(SelectItem::UnnamedExpr(*end));
    s.selection = Some(*account);
    Some(history.to_string())
}

pub(in crate::procedural_sql::oracle::grading) fn observed_grounding(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    rule: &AskGrounding,
    reads: Reads<'_>,
) -> Result<bool> {
    let seen_citations = rule.required_citations.iter().all(|value| {
        reads.iter().any(|(_, p)| {
            p.relation
                .rows
                .iter()
                .flatten()
                .any(|cell| cell.key_eq(value))
        })
    });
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
    if let Some(history) = membership_history(turn, rule).filter(|_| seen_citations) {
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
