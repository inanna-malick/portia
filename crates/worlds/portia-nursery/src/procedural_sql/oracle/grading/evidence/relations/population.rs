//! Observe the operands of a two-day distinct-population bound on its declared scope.
use super::{
    aggregate_receipts, counts_rows, expression, observed_query, observed_relation, parse, select,
    Reads,
};
use crate::procedural_sql::{AlgebraicBoundLaw, AskGrounding, CausalTurn, SharpBoundSpec};
use anyhow::Result;
use portia_sql::{SqlDialectKind, SqlScalar, SqlxMultiDbBackend};
use sqlparser::ast::{
    BinaryOperator, Expr, FunctionArg, FunctionArgExpr, FunctionArguments, Ident, SelectItem,
    SetExpr, Value,
};

/// The two-day interval is [max(daily), sum(daily)], additionally capped by an eligible roster.
/// The same dated-relation, registry, and population declarations are used for sealed banks.
pub(super) fn observed(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    rule: &AskGrounding,
    reads: Reads<'_>,
) -> Result<bool> {
    if !matches!(
        turn.bound,
        Some(SharpBoundSpec::ClosedInterval {
            law: AlgebraicBoundLaw::EligiblePopulation,
            ..
        })
    ) {
        return Ok(false);
    }
    let [daily, census] = rule.required_reads.as_slice() else {
        return Ok(false);
    };
    let [basis] = rule.facts.as_slice() else {
        return Ok(false);
    };
    let Some(targets) = daily_aggregates(daily, census, db.dialect()) else {
        return Ok(false);
    };
    let operands = aggregate_receipts(reads, &["MAX", "SUM"], db.dialect());
    let operands: Vec<_> = operands.iter().map(|(s, p)| (s.as_str(), p)).collect();
    for target in targets {
        if !observed_query(db, turn, &operands, &target, None)? {
            return Ok(false);
        }
    }
    // Read the authored scoped registry arm. Other arms may instead join by separately
    // disclosed keys; those remain available in the general observed-grounding proof.
    for arm in &rule.alternative_reads {
        let [dated, registry, roster @ ..] = arm.as_slice() else {
            continue;
        };
        if dated != daily || roster.len() > 1 || !observed_relation(db, turn, reads, registry)? {
            continue;
        }
        let [roster] = roster else { return Ok(true) };
        if observed_relation(db, turn, reads, roster)? {
            return Ok(true);
        }
        // A candidate may count only the qualifying population. When the roster changes its
        // basis the count becomes zero, while the unrestricted count remains positive.
        let Some(mut eligible) = parse(roster, db.dialect()).filter(|q| counts_rows(q)) else {
            continue;
        };
        let SetExpr::Select(s) = eligible.body.as_mut() else {
            continue;
        };
        let Some(scope) = s.selection.take() else {
            continue;
        };
        let SqlScalar::Text(value) = &basis.value else {
            continue;
        };
        let qualifier = Expr::CompoundIdentifier(
            [&basis.table, &basis.column]
                .map(|n| Ident::with_quote('"', n))
                .to_vec(),
        );
        s.selection = Some(Expr::BinaryOp {
            left: Box::new(Expr::Nested(Box::new(scope))),
            op: BinaryOperator::And,
            right: Box::new(Expr::BinaryOp {
                left: Box::new(qualifier),
                op: BinaryOperator::Eq,
                right: Box::new(Expr::Value(Value::SingleQuotedString(value.clone()))),
            }),
        });
        if observed_relation(db, turn, reads, &eligible.to_string())? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Project the bound's MAX and SUM over the declared dated rows. The census identifies
/// the measured column, so a neighboring date or an unrelated numeric field cannot supply it.
fn daily_aggregates(daily: &str, census: &str, dialect: SqlDialectKind) -> Option<[String; 2]> {
    let daily = parse(daily, dialect)?;
    let [_, count] = select(&daily)?.projection.as_slice() else {
        return None;
    };
    let count = expression(count)?;
    if !matches!(count, Expr::Identifier(_) | Expr::CompoundIdentifier(_)) {
        return None;
    }
    let census = parse(census, dialect)?;
    let [lower, _] = select(&census)?.projection.as_slice() else {
        return None;
    };
    let Expr::Function(lower) = expression(lower)? else {
        return None;
    };
    let FunctionArguments::List(args) = &lower.args else {
        return None;
    };
    if !lower.name.to_string().eq_ignore_ascii_case("MAX")
        || lower.filter.is_some()
        || lower.over.is_some()
        || !args.clauses.is_empty()
        || args.duplicate_treatment.is_some()
        || !matches!(args.args.as_slice(), [FunctionArg::Unnamed(FunctionArgExpr::Expr(e))] if e == count)
    {
        return None;
    }
    let mut target = daily;
    target.order_by = None;
    Some(["MAX", "SUM"].map(|name| {
        let SetExpr::Select(s) = target.body.as_mut() else {
            unreachable!()
        };
        let mut f = lower.clone();
        f.name.0[0] = Ident::new(name);
        s.projection = vec![SelectItem::UnnamedExpr(Expr::Function(f))];
        target.to_string()
    }))
}
