//! Derive comparable, scope-preserving projections under native identifier rules.
use portia_sql::{SqlDialectKind, TableName};
use sqlparser::ast::{Expr, GroupByExpr, Ident, Query, Select, SelectItem, SetExpr, Statement};
use sqlparser::parser::Parser;

pub(super) fn parse(sql: &str, dialect: SqlDialectKind) -> Option<Box<Query>> {
    let mut statements = Parser::parse_sql(dialect.sqlparser_dialect(), sql).ok()?;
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

// A single physical table labels every wildcard field by its real column.
// The ledger already authenticated those labels and the complete visible page.
pub(super) fn expand_wildcard(q: &mut Query, columns: &[String], dialect: SqlDialectKind) {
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
            let ident = match dialect {
                SqlDialectKind::Sqlite => Ident::new(col.clone()),
                SqlDialectKind::Postgres | SqlDialectKind::MySql => Ident::with_quote('"', col.clone()),
            };
            SelectItem::UnnamedExpr(Expr::Identifier(ident))
        })
        .collect();
}

fn aggregate(expr: &Expr) -> bool {
    matches!(expr, Expr::Function(f) if f.over.is_none()
        && ["count", "avg", "sum", "min", "max", "total"].iter()
            .any(|name| f.name.to_string().eq_ignore_ascii_case(name)))
}

/// A base table and its alias introduce the same source within a single-table scope.
struct SingleTableColumns {
    qualifier: TableName,
    dialect: SqlDialectKind,
}

fn canonical_ident(ident: &Ident, dialect: SqlDialectKind) -> Ident {
    match dialect {
        SqlDialectKind::Sqlite => Ident::new(ident.value.to_ascii_lowercase()),
        SqlDialectKind::Postgres | SqlDialectKind::MySql => {
            Ident::with_quote('"', TableName::from_ast_ident(ident, dialect).into_inner())
        }
    }
}

impl sqlparser::ast::VisitorMut for SingleTableColumns {
    type Break = ();

    fn pre_visit_query(&mut self, _: &mut Query) -> std::ops::ControlFlow<()> {
        std::ops::ControlFlow::Break(())
    }

    fn post_visit_expr(&mut self, expr: &mut Expr) -> std::ops::ControlFlow<()> {
        let column = match expr {
            Expr::Identifier(column) => Some(column),
            Expr::CompoundIdentifier(names) => match names.as_mut_slice() {
                [table, column] if TableName::from_ast_ident(table, self.dialect) == self.qualifier => Some(column),
                _ => None,
            },
            _ => None,
        };
        if let Some(column) = column {
            *expr = Expr::Identifier(canonical_ident(column, self.dialect));
        }
        std::ops::ControlFlow::Continue(())
    }
}

fn normalize_single_table(s: &mut Select, dialect: SqlDialectKind) -> bool {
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
    let local = alias.take().map_or_else(|| table.clone(), |a| a.name);
    let qualifier = TableName::from_ast_ident(&local, dialect);
    *table = canonical_ident(table, dialect);
    sqlparser::ast::VisitMut::visit(s, &mut SingleTableColumns { qualifier, dialect }).is_continue()
}

// Structural shortcut for unaliased, unbounded scopes where dropping other select items
// preserves row multiplicity. Other SQL shapes go through the native replays.
pub(super) fn scoped_projection(q: &Query, index: usize, dialect: SqlDialectKind) -> Option<Query> {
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
    if q.with.is_none() && !normalize_single_table(s, dialect) {
        return None;
    }
    Some(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_uses_native_quoted_identifier_identity() {
        let projection = |sql, dialect| {
            scoped_projection(&parse(sql, dialect).unwrap(), 0, dialect).unwrap()
        };
        let upper = r#"SELECT x."SKU" FROM "Stock" AS x"#;
        let lower = r#"SELECT x.sku FROM "Stock" AS x"#;
        let native = r#"SELECT "Stock"."SKU" FROM "Stock""#;
        assert_eq!(projection(upper, SqlDialectKind::Postgres), projection(native, SqlDialectKind::Postgres));
        assert_ne!(projection(upper, SqlDialectKind::Postgres), projection(lower, SqlDialectKind::Postgres));
        assert_eq!(projection(upper, SqlDialectKind::Sqlite), projection(lower, SqlDialectKind::Sqlite));
    }
}
