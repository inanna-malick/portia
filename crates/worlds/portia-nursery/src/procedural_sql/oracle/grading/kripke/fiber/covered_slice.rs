//! Rebind a cutoff disclosed by the covered-slice directive to its authenticated prior read.
use super::super::super::{
    archive::SessionEpistemicLedger, evidence::observed_relation, WireVisiblePage,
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
    Query, SelectItem, SetExpr, Statement, TableFactor, Value,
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
        && world.operational().is_some_and(|w| {
            matches!(w.state.projection, DbProjectionOp::Dispatch { .. })
                && Tracer::from_world(w).dispatch_policy == DispatchReportPolicy::CoveredSlice
        })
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

// Only a strict upper bound applied conjunctively to the real event clock is a
// frontier operand. Another occurrence of the same integer keeps its literal meaning.
fn replace_bound(expr: &mut Expr, clock: &Expr, cutoff: i64, subquery: &Query) -> usize {
    match expr {
        Expr::Nested(inner) => replace_bound(inner, clock, cutoff, subquery),
        Expr::BinaryOp {
            left,
            op: BinaryOperator::And,
            right,
        } => {
            replace_bound(left, clock, cutoff, subquery)
                + replace_bound(right, clock, cutoff, subquery)
        }
        Expr::BinaryOp {
            left,
            op: BinaryOperator::Lt,
            right,
        } if left.as_ref() == clock
            && matches!(right.as_ref(), Expr::Value(Value::Number(n, _)) if n.parse::<i64>() == Ok(cutoff)) =>
        {
            **right = Expr::Subquery(Box::new(subquery.clone()));
            1
        }
        _ => 0,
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
    let SetExpr::Select(s) = cursor.body.as_ref() else {
        return None;
    };
    let selection = s.selection.as_ref()?;
    let mut fields = Vec::new();
    let _ = visit_expressions(selection, |part| {
        if let Expr::BinaryOp {
            left,
            op: BinaryOperator::Lt,
            right,
        } = part
        {
            if matches!(right.as_ref(), Expr::Value(Value::Number(n, _)) if n.parse::<i64>() == Ok(cutoff))
                && matches!(
                    left.as_ref(),
                    Expr::Identifier(_) | Expr::CompoundIdentifier(_)
                )
                && !fields.contains(left)
            {
                fields.push(left.clone());
            }
        }
        ControlFlow::<()>::Continue(())
    });
    let mut rebound = cursor.clone();
    let SetExpr::Select(s) = rebound.body.as_mut() else {
        return None;
    };
    let mut replaced = 0;
    for field in fields {
        let mut projection = cursor.clone();
        let SetExpr::Select(projected) = projection.body.as_mut() else {
            return None;
        };
        projected.projection = vec![SelectItem::UnnamedExpr(*field.clone())];
        let origins = portia_sql::projected_origins(db, &projection.to_string(), table).ok()?;
        if matches!(origins.as_slice(), [Some(c)] if c.eq_ignore_ascii_case(column)) {
            replaced += replace_bound(s.selection.as_mut()?, &field, cutoff, operand);
        }
    }
    (replaced == 1).then(|| rebound.to_string())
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
