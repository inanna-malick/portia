//! Rebind a cutoff disclosed by the covered-slice directive to its authenticated prior read.
use super::super::super::{
    ledger::SessionEpistemicLedger, evidence::observed_relation, WireVisiblePage,
};
use crate::procedural_sql::schema::causal::tracers::{DispatchReportPolicy, Tracer};
use crate::procedural_sql::{
    AlgebraicBoundLaw, ArcTemplate, CausalTurn, DbProjectionOp, ProceduralSqlWorld,
    ResolutionLocus, SharpBoundSpec, StoryBeat,
};
use anyhow::Result;
use portia_sql::{SqlScalar, SqlxMultiDbBackend, TypedRelation};
use sqlparser::ast::{
    visit_expressions, BinaryOperator, Expr, FunctionArg, FunctionArgExpr, FunctionArguments,
    Query, SelectItem, SetExpr, Statement, TableFactor, Value, VisitMut, VisitorMut,
};
use sqlparser::{dialect::SQLiteDialect, parser::Parser};
use std::ops::ControlFlow;

pub(in crate::procedural_sql::oracle::grading) fn is_directive(
    world: &ProceduralSqlWorld,
    turn: &CausalTurn,
) -> bool {
    turn.arc == ArcTemplate::DispatchWatermark
        && turn.beat == StoryBeat::Complication
        && turn.resolution == ResolutionLocus::EvidenceStraddlesTarget
        && matches!(
            turn.bound,
            Some(SharpBoundSpec::ClosedInterval {
                law: AlgebraicBoundLaw::CertifiedAppendOnlyCoverage,
                ..
            })
        )
        && matches!(world.causal_state().projection, DbProjectionOp::Dispatch { .. })
        && Tracer::from_world(world.operational()).dispatch_policy == DispatchReportPolicy::CoveredSlice
}

pub(super) fn parsed(sql: &str) -> Option<Box<Query>> {
    let mut statements = Parser::parse_sql(&SQLiteDialect {}, sql).ok()?;
    match statements.pop()? {
        Statement::Query(q) if statements.is_empty() => Some(q),
        _ => None,
    }
}

pub(super) fn frontier_field(q: &Query) -> Option<(&str, &str)> {
    let SetExpr::Select(s) = q.body.as_ref() else {
        return None;
    };
    let [from] = s.from.as_slice() else {
        return None;
    };
    let TableFactor::Table {
        name, alias: None, ..
    } = &from.relation
    else {
        return None;
    };
    let [table] = name.0.as_slice() else {
        return None;
    };
    let [SelectItem::UnnamedExpr(Expr::Function(f))] = s.projection.as_slice() else {
        return None;
    };
    if !f.name.to_string().eq_ignore_ascii_case("max") {
        return None;
    }
    let FunctionArguments::List(args) = &f.args else {
        return None;
    };
    let [FunctionArg::Unnamed(FunctionArgExpr::Expr(Expr::Identifier(field)))] =
        args.args.as_slice()
    else {
        return None;
    };
    Some((&table.value, &field.value))
}

// Fixed civil cutoffs do not contain this comparison in the declared answer. Obtain the
// physical event clock from the reference comparison to the certified frontier.
fn event_clock(reference: &Query, table: &str, field: &str) -> Option<(String, String)> {
    let mut clock = None;
    let multiple = visit_expressions(reference, |expr| {
        if let Expr::BinaryOp {
            left,
            op: BinaryOperator::Lt,
            right,
        } = expr
        {
            if let (Expr::CompoundIdentifier(left), Expr::CompoundIdentifier(right)) =
                (left.as_ref(), right.as_ref())
            {
                if let ([events, valid], [frontier, through]) = (left.as_slice(), right.as_slice())
                {
                    if frontier.value.eq_ignore_ascii_case(table)
                        && through.value.eq_ignore_ascii_case(field)
                        && clock
                            .replace((events.value.clone(), valid.value.clone()))
                            .is_some()
                    {
                        return ControlFlow::Break(());
                    }
                }
            }
        }
        ControlFlow::Continue(())
    });
    multiple.is_continue().then_some(clock).flatten()
}

/// Replace the reference EXISTS by a count over exactly the same event population.
pub(super) fn count_reference(sql: &str) -> Option<String> {
    let mut q = parsed(sql)?;
    let SetExpr::Select(s) = q.body.as_mut() else {
        return None;
    };
    let [item] = &mut s.projection[..] else {
        return None;
    };
    let expr = match item {
        SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => e,
        _ => return None,
    };
    let Expr::Exists {
        subquery,
        negated: false,
    } = expr
    else {
        return None;
    };
    let SetExpr::Select(events) = subquery.body.as_mut() else {
        return None;
    };
    let count = parsed("SELECT COUNT(*)")?;
    let SetExpr::Select(count) = *count.body else {
        return None;
    };
    events.projection = count.projection;
    *expr = Expr::Subquery(subquery.clone());
    Some(q.to_string())
}

/// Identify the scoped clock and (for BETWEEN) its independent inclusive lower bound.
fn cutoff_comparison(expr: &Expr, cutoff: i64) -> Option<(&Expr, Option<&Expr>)> {
    let (clock, limit, inclusive, low) = match expr {
        Expr::BinaryOp { left, op: BinaryOperator::Lt, right } => (left, right, false, None),
        Expr::BinaryOp { left, op: BinaryOperator::LtEq, right } => (left, right, true, None),
        Expr::BinaryOp { left, op: BinaryOperator::Gt, right } => (right, left, false, None),
        Expr::BinaryOp { left, op: BinaryOperator::GtEq, right } => (right, left, true, None),
        Expr::Between { expr, negated: false, low, high } => (expr, high, true, Some(low.as_ref())),
        _ => return None,
    };
    let Expr::Value(Value::Number(n, _)) = limit.as_ref() else { return None };
    let expected = if inclusive { cutoff.checked_sub(1)? } else { cutoff };
    (matches!(clock.as_ref(), Expr::Identifier(_) | Expr::CompoundIdentifier(_))
        && n.parse::<i64>().ok() == Some(expected)).then_some((clock, low))
}

// Bind only a conjunct on the authenticated event clock. Other occurrences of
// the same integer, including unrelated bounds, retain their literal meaning.
fn replace_bound(expr: &mut Expr, clock: &Expr, cutoff: i64, subquery: &Query) -> usize {
    match expr {
        Expr::Nested(inner) => replace_bound(inner, clock, cutoff, subquery),
        Expr::BinaryOp { left, op: BinaryOperator::And, right } => {
            replace_bound(left, clock, cutoff, subquery) + replace_bound(right, clock, cutoff, subquery)
        }
        _ => {
            let Some((field, low)) = cutoff_comparison(expr, cutoff) else { return 0 };
            if field != clock { return 0; }
            let upper = Expr::BinaryOp { left: Box::new(clock.clone()), op: BinaryOperator::Lt,
                right: Box::new(Expr::Subquery(Box::new(subquery.clone()))) };
            *expr = match low {
                None => upper,
                Some(low) => Expr::BinaryOp {
                    left: Box::new(Expr::BinaryOp { left: Box::new(clock.clone()),
                        op: BinaryOperator::GtEq, right: Box::new(low.clone()) }),
                    op: BinaryOperator::And, right: Box::new(upper),
                },
            };
            1
        }
    }
}

fn bind_clock(
    db: &SqlxMultiDbBackend,
    cursor: &Query,
    table: &str,
    column: &str,
    cutoff: i64,
    operand: &Query,
) -> Option<String> {
    struct Bind<'a> {
        db: &'a SqlxMultiDbBackend,
        table: &'a str,
        column: &'a str,
        cutoff: i64,
        operand: &'a Query,
        replaced: usize,
        with: &'a Option<sqlparser::ast::With>,
    }
    impl VisitorMut for Bind<'_> {
        type Break = ();
        fn post_visit_query(&mut self, q: &mut Query) -> ControlFlow<()> {
            let SetExpr::Select(s) = q.body.as_ref() else {
                return ControlFlow::Continue(());
            };
            let Some(predicate) = s.selection.as_ref() else {
                return ControlFlow::Continue(());
            };
            let mut fields = Vec::new();
            let _ = visit_expressions(predicate, |part| {
                if let Some((clock, _)) = cutoff_comparison(part, self.cutoff) {
                    if !fields.contains(clock) { fields.push(clock.clone()); }
                }
                ControlFlow::<()>::Continue(())
            });
            for field in fields {
                let mut projected = q.clone();
                if projected.with.is_none() {
                    projected.with.clone_from(self.with);
                }
                let SetExpr::Select(s) = projected.body.as_mut() else {
                    continue;
                };
                s.projection = vec![SelectItem::UnnamedExpr(field.clone())];
                let origin =
                    portia_sql::projected_origins(self.db, &projected.to_string(), self.table);
                if matches!(origin.as_deref(), Ok([Some(c)]) if c.eq_ignore_ascii_case(self.column))
                {
                    let SetExpr::Select(s) = q.body.as_mut() else {
                        continue;
                    };
                    if let Some(predicate) = &mut s.selection {
                        self.replaced +=
                            replace_bound(predicate, &field, self.cutoff, self.operand);
                    }
                }
            }
            ControlFlow::Continue(())
        }
    }
    let mut rebound = cursor.clone();
    let mut bind = Bind {
        db,
        table,
        column,
        cutoff,
        operand,
        replaced: 0,
        with: &cursor.with,
    };
    let _ = rebound.visit(&mut bind);
    (bind.replaced == 1).then(|| rebound.to_string())
}

pub(super) fn rebound_sql(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    ledger: &SessionEpistemicLedger<'_>,
    reference: &str,
    sql: &str,
) -> Result<Option<String>> {
    let Some(index) = ledger.covered_slice_directive_at else {
        return Ok(None);
    };
    if ledger
        .current_cursor()
        .and_then(|receipt| receipt.step_idx)
        .is_none_or(|step| step <= index)
    {
        return Ok(None);
    }
    let (Some(reference), Some(cursor), Some(rule)) =
        (parsed(reference), parsed(sql), &turn.ask_grounding)
    else {
        return Ok(None);
    };
    let reads = ledger.unmutated_reads_before(Some(index));
    for guard in rule.alternative_reads.iter().filter_map(|arm| arm.first()) {
        let Some(q) = parsed(guard) else { continue };
        let Some((table, field)) = frontier_field(&q) else {
            continue;
        };
        let Some((events, valid)) = event_clock(&reference, table, field) else {
            continue;
        };
        for &(read, page) in &reads {
            let [row] = page.relation.rows.as_slice() else {
                continue;
            };
            if page.rows_truncated {
                continue;
            }
            let Some(source) = parsed(read) else { continue };
            // A computed SQL column may lack an alias. SQLite derives its name from the exact
            // source whitespace; bind the recorded cell by ordinal across AST re-rendering.
            let aliases = (0..row.len())
                .map(|i| format!("cell_{i}"))
                .collect::<Vec<_>>()
                .join(",");
            for (ordinal, cell) in row.iter().enumerate() {
                let SqlScalar::Int(value) = cell else {
                    continue;
                };
                let label = format!("cell_{ordinal}");
                let projection = format!("WITH observed_frontier({aliases}) AS ({source}) SELECT {label} FROM observed_frontier");
                let Some(operand) = parsed(&projection) else {
                    continue;
                };
                let Some(rebound) = bind_clock(db, &cursor, &events, &valid, *value, &operand)
                else {
                    continue;
                };
                let observed = WireVisiblePage {
                    null_elimination: Default::default(),
                    relation: TypedRelation {
                        columns: vec![label],
                        rows: vec![vec![cell.clone()]],
                    },
                    rows_truncated: false,
                };
                if observed_relation(db, turn, &[(projection.as_str(), &observed)], guard)? {
                    return Ok(Some(rebound));
                }
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedural_sql::{
        query_sqlite_relation, AskGrounding, PredicateBoundary, PredicateMutant,
    };

    #[test]
    fn only_an_observed_scoped_frontier_can_bind_the_strict_event_clock() {
        let db = SqlxMultiDbBackend::open(portia_sql::DbTarget::SqliteMemory).unwrap();
        db.execute_raw_setup("CREATE TABLE frontiers(site,shift,feed,certified,through);
            CREATE TABLE events(valid,recorded); INSERT INTO events VALUES(125,75);
            INSERT INTO frontiers VALUES('A',7,'carrier',1,100),('A',8,'carrier',1,100),('A',7,'test',1,100),('B',7,'carrier',1,100);").unwrap();
        let guard = "SELECT MAX(through) FROM frontiers WHERE site='A' AND shift=7 AND feed='carrier' AND certified=1";
        let reference = "SELECT EXISTS(SELECT 1 FROM events WHERE events.valid<frontiers.through) FROM frontiers WHERE site='A' AND shift=7 AND feed='carrier' AND certified=1";
        let cursor = "SELECT COUNT(*)>0 FROM events e WHERE e.valid<100 AND e.recorded<=100";
        let read = "SELECT feed AS kind,MAX(CASE WHEN certified=1 THEN through END) AS end_time FROM frontiers WHERE site='A' AND shift=7 AND feed='carrier' GROUP BY feed";
        let mut turn = CausalTurn::new(
            ArcTemplate::DispatchWatermark,
            StoryBeat::Complication,
            ResolutionLocus::EvidenceStraddlesTarget,
        );
        turn.ask_grounding = Some(AskGrounding {
            alternative_reads: vec![vec![guard.to_owned()]],
            ..Default::default()
        });
        turn.mutants = vec![PredicateMutant { kind: PredicateBoundary::WindowBoundary,
            sql: "UPDATE frontiers SET through=50 WHERE site='A' AND shift=7 AND feed='carrier'; UPDATE events SET valid=75".into() }];
        let rebind = |sql: &str, final_sql: &str, declared: &str, released: Option<usize>| {
            let page = |sql| WireVisiblePage {
                null_elimination: Default::default(),
                relation: query_sqlite_relation(&db, sql).unwrap(),
                rows_truncated: false,
            };
            let mut ledger = SessionEpistemicLedger::default();
            ledger.record_current_read(0, sql, page(sql));
            ledger.record_current_read(2, final_sql, page(final_sql));
            ledger.covered_slice_directive_at = released;
            rebound_sql(&db, &turn, &ledger, declared, final_sql).unwrap()
        };
        let positive = rebind(read, cursor, reference, Some(1)).unwrap();
        for nested in [
            "SELECT EXISTS(SELECT 1 FROM events e WHERE e.valid<=99 AND e.recorded<=100)",
            "SELECT COUNT(*) FROM events WHERE 100>valid AND recorded<=100",
            "SELECT COUNT(*) FROM events WHERE 99>=valid AND recorded<=100",
            "SELECT COUNT(*) FROM events WHERE valid BETWEEN 0 AND 99 AND recorded<=100",
            "WITH found AS (SELECT * FROM events WHERE valid<100 AND recorded<=100) SELECT COUNT(*) FROM found",
        ] {
            assert!(rebind(read, nested, reference, Some(1)).is_some(), "{nested}");
        }
        for wrong in [
            read.replace("shift=7", "shift=8"),
            read.replace("feed='carrier'", "feed='test'"),
            read.replace("site='A'", "site='B'"),
            "SELECT 100 AS end_time".into(),
            "SELECT MAX(recorded)+25 FROM events".into(),
        ] {
            assert!(
                rebind(&wrong, cursor, reference, Some(1)).is_none(),
                "{wrong}"
            );
        }
        for wrong in [
            cursor.replace("e.valid<100", "e.valid BETWEEN 0 AND 100"),
            cursor.replace("e.valid<100", "e.valid NOT BETWEEN 0 AND 99"),
            cursor.replace("e.valid<100", "e.valid<=100"),
            cursor.replace("e.valid<100", "e.recorded<100"),
            cursor.replace("e.valid<100", "e.valid<125"),
            cursor.replace(" AND ", " OR "),
        ] {
            assert!(
                rebind(read, &wrong, reference, Some(1)).is_none(),
                "{wrong}"
            );
        }
        assert!(rebind(read, cursor, reference, None).is_none());
        assert!(rebind(read, cursor, reference, Some(0)).is_none());
        assert!(rebind(read, cursor, reference, Some(2)).is_none());
        assert!(rebind(
            read,
            cursor,
            &reference.replace("events.valid<frontiers.through", "events.valid<100"),
            Some(1)
        )
        .is_none());
        db.execute_raw_setup(&turn.mutants[0].sql).unwrap();
        assert_eq!(
            query_sqlite_relation(&db, &positive).unwrap().rows,
            query_sqlite_relation(&db, reference).unwrap().rows
        );
        assert_ne!(
            query_sqlite_relation(&db, cursor).unwrap().rows,
            query_sqlite_relation(&db, reference).unwrap().rows
        );
        db.execute_raw_setup("UPDATE events SET valid=40,recorded=75")
            .unwrap();
        assert_eq!(
            query_sqlite_relation(&db, &positive).unwrap().rows,
            query_sqlite_relation(&db, reference).unwrap().rows
        );
        db.execute_raw_setup("UPDATE events SET valid=50").unwrap();
        assert_eq!(
            query_sqlite_relation(&db, &positive).unwrap().rows,
            query_sqlite_relation(&db, reference).unwrap().rows
        );
    }
}
