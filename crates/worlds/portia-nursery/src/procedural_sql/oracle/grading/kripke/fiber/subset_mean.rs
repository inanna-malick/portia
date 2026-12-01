//! Recover the actual inputs to an observed SUM/COUNT or AVG. The projection keeps
//! the submitted joins, filters and CASE. Each nonzero summand needs a distinct,
//! authentic member and its certified elapsed floor. Zero is sound for any member.
use super::{integer, SqlScalar, ThresholdComparison, TypedRelation};
use sqlparser::ast::{
    BinaryOperator, DataType, DuplicateTreatment, Expr, FunctionArg, FunctionArgExpr, FunctionArguments,
    GroupByExpr, Ident, ObjectName, Query, Select, SelectItem, SetExpr, Statement, TableFactor,
    Value,
};
use sqlparser::{dialect::SQLiteDialect, parser::Parser};
use std::collections::{BTreeMap, BTreeSet};

fn select_query(sql: &str) -> Option<Box<Query>> {
    let mut statements = Parser::parse_sql(&SQLiteDialect {}, sql).ok()?;
    match statements.pop()? {
        Statement::Query(query) if statements.is_empty() => Some(query),
        _ => None,
    }
}

fn projection(item: &SelectItem) -> Option<&Expr> {
    match item {
        SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => Some(expr),
        _ => None,
    }
}

fn unwrapped(mut expr: &Expr) -> &Expr {
    while let Expr::Nested(inner) = expr {
        expr = inner;
    }
    expr
}

/// A type promotion leaves the membership and integer summands intact. The
/// result still has to agree with their independently recomputed mean.
fn promoted_operand(expr: &Expr) -> &Expr {
    let one = |expr: &Expr| matches!(unwrapped(expr),
        Expr::Value(Value::Number(n, _)) if n.parse::<f64>() == Ok(1.0));
    match unwrapped(expr) {
        Expr::Cast { expr, data_type: DataType::Numeric(_) | DataType::Decimal(_) | DataType::Real | DataType::Float(_) | DataType::Double | DataType::DoublePrecision, .. } =>
            promoted_operand(expr),
        Expr::BinaryOp { left, op: BinaryOperator::Multiply, right } if one(left) => promoted_operand(right),
        Expr::BinaryOp { left, op: BinaryOperator::Multiply, right } if one(right) => promoted_operand(left),
        other => other,
    }
}

fn call<'a>(expr: &'a Expr, names: &[&str]) -> Option<(&'a [FunctionArg], Option<&'a Expr>)> {
    let Expr::Function(f) = unwrapped(expr) else { return None };
    let [ident] = f.name.0.as_slice() else { return None };
    if !names.iter().any(|name| ident.value.eq_ignore_ascii_case(name)) || f.over.is_some() {
        return None;
    }
    let FunctionArguments::List(list) = &f.args else { return None };
    if list.duplicate_treatment == Some(DuplicateTreatment::Distinct) || !list.clauses.is_empty() {
        return None;
    }
    Some((&list.args, f.filter.as_deref()))
}

fn aggregate_input(expr: &Expr, names: &[&str]) -> Option<Expr> {
    let mut expr = promoted_operand(expr);
    if let Some(([FunctionArg::Unnamed(FunctionArgExpr::Expr(value)),
        FunctionArg::Unnamed(FunctionArgExpr::Expr(Expr::Value(Value::Number(n, _))))], None)) =
        call(expr, &["coalesce", "ifnull"]) {
        if n.parse::<i64>().ok()? != 0 { return None; }
        expr = promoted_operand(value);
    }
    let ([FunctionArg::Unnamed(arg)], filter) = call(expr, names)? else { return None };
    let input = match arg {
        FunctionArgExpr::Expr(e) => e.clone(),
        FunctionArgExpr::Wildcard if names == ["count"] => Expr::Value(Value::Number("1".into(), false)),
        _ => return None,
    };
    Some(match filter {
        Some(predicate) => Expr::Case { operand: None, conditions: vec![predicate.clone()],
            results: vec![input], else_result: None },
        None => input,
    })
}

/// Historical elapsed-mean references divided two SQLite INTEGER aggregates.
/// Replay their original population, summands and NULL handling with real division.
pub(super) fn exact_reference(sql: &str) -> std::borrow::Cow<'_, str> {
    let Some(mut query) = select_query(sql) else { return sql.into() };
    let SetExpr::Select(select) = query.body.as_mut() else { return sql.into() };
    let mut changed = false;
    for item in &mut select.projection {
        let (SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. }) = item else { continue };
        let Expr::BinaryOp { left, op: BinaryOperator::Divide, right } = expr else { continue };
        if matches!(call(left, &["sum"]), Some(([FunctionArg::Unnamed(FunctionArgExpr::Expr(_))], None)))
            && matches!(call(right, &["count"]), Some(([FunctionArg::Unnamed(FunctionArgExpr::Wildcard)], None)))
        {
            **left = Expr::Cast {
                kind: sqlparser::ast::CastKind::Cast,
                expr: left.clone(),
                data_type: DataType::Real,
                format: None,
            };
            changed = true;
        }
    }
    if changed { query.to_string().into() } else { sql.into() }
}

fn tables(select: &Select) -> impl Iterator<Item = (&ObjectName, &Ident)> {
    select
        .from
        .iter()
        .flat_map(|s| std::iter::once(&s.relation).chain(s.joins.iter().map(|j| &j.relation)))
        .filter_map(|t| match t {
            TableFactor::Table { name, alias, .. } => Some((
                name,
                alias.as_ref().map(|a| &a.name).or_else(|| name.0.last())?,
            )),
            _ => None,
        })
}

fn member_key(source: &Select, candidate: &Select) -> Option<Expr> {
    match unwrapped(projection(source.projection.first()?)?) {
        Expr::Identifier(key) => Some(Expr::Identifier(key.clone())),
        Expr::CompoundIdentifier(names) => {
            let [qualifier, key] = names.as_slice() else {
                return None;
            };
            let (relation, _) = tables(source)
                .find(|(_, alias)| alias.value.eq_ignore_ascii_case(&qualifier.value))?;
            let mut bindings = tables(candidate).filter(|(table, _)| table == &relation);
            let (_, alias) = bindings.next()?;
            if bindings.next().is_some() {
                return None;
            }
            Some(Expr::CompoundIdentifier(vec![alias.clone(), key.clone()]))
        }
        _ => None,
    }
}

pub(super) struct AggregateInputs {
    pub sql: String,
    comparison: Option<(ThresholdComparison, i64)>,
}

pub(super) fn inputs_sql(submitted: &str, support: &str, question: (ThresholdComparison, i64)) -> Option<AggregateInputs> {
    let mut query = select_query(submitted)?;
    let source = select_query(support)?;
    let (SetExpr::Select(candidate), SetExpr::Select(source)) =
        (query.body.as_mut(), source.body.as_ref())
    else {
        return None;
    };
    if !matches!(&candidate.group_by, GroupByExpr::Expressions(groups, _) if groups.is_empty())
        || candidate.having.is_some()
        || candidate.distinct.is_some()
    {
        return None;
    }
    let [item] = candidate.projection.as_slice() else {
        return None;
    };
    let numerator = |e: &Expr| aggregate_input(e, &["sum", "total"]);
    let count = |e: &Expr| aggregate_input(e, &["count"]);
    let (contribution, counted, comparison) = match promoted_operand(projection(item)?) {
        Expr::BinaryOp { left, op: BinaryOperator::Divide, right } => (numerator(left)?, count(right)?, None),
        Expr::BinaryOp { left, op, right } => {
            let comparison = match op {
                BinaryOperator::LtEq => ThresholdComparison::AtMost,
                BinaryOperator::Lt => ThresholdComparison::LessThan,
                BinaryOperator::GtEq => ThresholdComparison::AtLeast,
                BinaryOperator::Gt => ThresholdComparison::GreaterThan,
                _ => return None,
            };
            let Expr::BinaryOp { left: a, op: BinaryOperator::Multiply, right: b } = unwrapped(right)
                else { return None };
            let constant = |e: &Expr| match unwrapped(e) {
                Expr::Value(Value::Number(n, _)) => n.parse::<i64>().ok(), _ => None,
            };
            let (target, counted) = if let Some(n) = constant(a) { (n, count(b)?) } else { (constant(b)?, count(a)?) };
            if (comparison, target) != question { return None; }
            (numerator(left)?, counted, Some(question))
        }
        expr => {
            let value = aggregate_input(expr, &["avg"])?;
            (value.clone(), value, None)
        }
    };
    let key = member_key(source, candidate)?;
    candidate.projection = [key, contribution, counted]
        .into_iter()
        .map(SelectItem::UnnamedExpr)
        .collect();
    // These clauses act on the single aggregate output, not on its input rows.
    query.order_by = None;
    query.limit = None;
    query.offset = None;
    Some(AggregateInputs { sql: query.to_string(), comparison })
}

/// Validates the integer witness law using the actual physical membership, without
/// assuming a particular selection predicate or trusting an arbitrary reported scalar.
pub(super) fn lower_bound(
    source: &AggregateInputs,
    members: &TypedRelation,
    inputs: &TypedRelation,
    result: &TypedRelation,
) -> Option<(i128, i128)> {
    let total = i64::try_from(members.rows.len()).ok().filter(|n| *n > 0)?;
    let mut floors = BTreeMap::new();
    for row in &members.rows {
        let [key, floor, population] = row.as_slice() else {
            return None;
        };
        let floor = integer(floor)?;
        if key == &SqlScalar::Null
            || floor < 0
            || integer(population)? != total
            || floors.insert(key, floor).is_some()
        {
            return None;
        }
    }
    let mut included = BTreeSet::new();
    let mut sum = 0_i128;
    for row in &inputs.rows {
        let [key, value, counted] = row.as_slice() else {
            return None;
        };
        let floor = *floors.get(key)?;
        if !included.insert(key) || counted == &SqlScalar::Null {
            return None;
        }
        let contribution = if value == &SqlScalar::Null {
            0
        } else {
            integer(value)?
        };
        if contribution != 0 && contribution != floor {
            return None;
        }
        sum += i128::from(contribution);
    }
    if included.len() != floors.len() {
        return None;
    }
    let [row] = result.rows.as_slice() else {
        return None;
    };
    let [value] = row.as_slice() else { return None };
    let denominator = i128::from(total);
    if let Some((cmp, target)) = source.comparison {
        let decision = super::test_threshold(cmp, sum, denominator, target);
        return (integer(value) == Some(i64::from(decision))).then_some((sum, denominator));
    }
    match value {
        // Integer SQL division truncates. The weaker number actually seen is the witness.
        SqlScalar::Int(n) if i128::from(*n) == sum / denominator => Some((i128::from(*n), 1)),
        SqlScalar::Real(r) if num_traits::ToPrimitive::to_f64(&num_rational::Ratio::new_raw(sum, denominator)) == Some(r.get()) => Some((sum, denominator)),
        _ => None,
    }
}
