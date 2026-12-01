//! Parse SQLite SELECTs and derive comparable, scope-preserving column projections.
use sqlparser::ast::{Expr, GroupByExpr, Query, Select, SelectItem, SetExpr, Statement};
use sqlparser::{dialect::SQLiteDialect, parser::Parser};

pub(super) fn parse(sql: &str) -> Option<Box<Query>> {
    let mut statements = Parser::parse_sql(&SQLiteDialect {}, sql).ok()?;
    match statements.pop()? {
        Statement::Query(query) if statements.is_empty() => Some(query),
        _ => None,
    }
}

pub(super) fn select(q: &Query) -> Option<&Select> {
    match q.body.as_ref() {
        SetExpr::Select(s) => Some(s),
        _ => None,
    }
}

pub(super) fn expression(item: &SelectItem) -> Option<&Expr> {
    match item {
        SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => Some(expr),
        _ => None,
    }
}

/// If a complete public relation exposes a predicate's operands, its reader
/// can select the matching rows. Keep all filters on undisclosed fields. LIMIT
/// and aggregation do not commute with that selection.
pub(super) fn before_displayed_filter(q: &Query) -> Option<Query> {
    use sqlparser::ast::{BinaryOperator, Value};
    let s = select(q)?;
    if q.limit.is_some() || q.offset.is_some() || q.fetch.is_some()
        || s.distinct.is_some() || !super::join::row_projection(s)
    {
        return None;
    }
    let shown = |e: &Expr| s.projection.iter().any(|item| expression(item) == Some(e));
    let literal = |e: &Expr| matches!(e,
        Expr::Value(Value::Number(_, _) | Value::SingleQuotedString(_)));
    let mut terms = Vec::new();
    fn conjuncts<'a>(expr: &'a Expr, terms: &mut Vec<&'a Expr>) {
        match expr {
            Expr::Nested(inner) => conjuncts(inner, terms),
            Expr::BinaryOp { left, op: BinaryOperator::And, right } => {
                conjuncts(left, terms);
                conjuncts(right, terms);
            }
            _ => terms.push(expr),
        }
    }
    conjuncts(s.selection.as_ref()?, &mut terms);
    let count = terms.len();
    terms.retain(|term| !match term {
        Expr::BinaryOp { left, op: BinaryOperator::Eq, right } =>
            (shown(left) && literal(right)) || (shown(right) && literal(left)),
        Expr::IsNull(e) | Expr::IsNotNull(e) => shown(e),
        _ => false,
    });
    if terms.len() == count { return None; }
    let mut broader = q.clone();
    let SetExpr::Select(select) = broader.body.as_mut() else { return None; };
    select.selection = terms.into_iter().cloned().reduce(|left, right| Expr::BinaryOp {
        left: Box::new(Expr::Nested(Box::new(left))),
        op: BinaryOperator::And,
        right: Box::new(Expr::Nested(Box::new(right))),
    });
    Some(broader)
}

// On a single physical table SQLite labels every wildcard field by its real column.
// The ledger already authenticated those labels and the complete visible page.
pub(super) fn expand_wildcard(q: &mut Query, columns: &[String]) {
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
pub(super) fn scoped_projection(q: &Query, index: usize) -> Option<Query> {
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
