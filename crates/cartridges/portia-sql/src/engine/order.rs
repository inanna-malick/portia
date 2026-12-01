//! Recover SQL tie groups using the backend's own ordering, collation and NULL semantics.
use super::types::scalar_from_wire_json;
use super::EngineError;
use crate::{bind_sql_for_dialect, BoundSqlStatement, SqlxMultiDbBackend};
use portia_sql_types::SqlScalar;
use sqlparser::ast::{
    visit_expressions, visit_relations, Expr, Ident, OrderByExpr, Query, SelectItem, SetExpr,
    Statement, Value,
};
use sqlparser::parser::Parser;
use std::collections::{BTreeMap, VecDeque};
use std::ops::ControlFlow;

/// One dense SQL rank per reference row, including LIMIT and OFFSET. Unordered results
/// share a single rank. Fail if execution is truncated or an output cannot be aligned.
pub fn reference_order_ranks(db: &SqlxMultiDbBackend, sql: &str) -> Result<Vec<i64>, EngineError> {
    let dialect = db.dialect();
    if !matches!(
        bind_sql_for_dialect(sql, dialect, None),
        Ok(BoundSqlStatement::Read(_))
    ) {
        return Err(EngineError::Backend("ranks require a single SELECT".into()));
    }
    let baseline = db.query_readonly(sql, Default::default(), None)?;
    if baseline.limit_hit.is_some() {
        return Err(EngineError::Backend("reference result truncated".into()));
    }
    let Some(ranked_sql) = reference_order_rank_sql(sql, &baseline.columns, dialect)? else {
        return Ok(vec![1; baseline.rows.len()]);
    };
    let ranked = db.query_readonly(&ranked_sql, Default::default(), None)?;
    if ranked.limit_hit.is_some() || ranked.rows.len() != baseline.rows.len() {
        return Err(EngineError::Backend(
            "ranked reference result truncated or inconsistent".into(),
        ));
    }
    let mut rank_by_row = BTreeMap::<Vec<SqlScalar>, VecDeque<i64>>::new();
    for row in &ranked.rows {
        let (rank, cells) = row
            .split_last()
            .ok_or_else(|| EngineError::Backend("empty rank row".into()))?;
        let rank = rank
            .as_i64()
            .ok_or_else(|| EngineError::Backend("invalid dense rank".into()))?;
        let row_key: Vec<SqlScalar> = cells.iter().map(scalar_from_wire_json).collect();
        rank_by_row.entry(row_key).or_default().push_back(rank);
    }
    let ranks: Vec<_> = baseline
        .rows
        .iter()
        .map(|row| {
            let row_key: Vec<SqlScalar> = row.iter().map(scalar_from_wire_json).collect();
            rank_by_row
                .get_mut(&row_key)
                .and_then(VecDeque::pop_front)
                .ok_or_else(|| EngineError::Backend("ranked reference row set differs".into()))
        })
        .collect::<Result<_, _>>()?;
    if !ranks.is_sorted() {
        return Err(EngineError::Backend(
            "ranked reference ordering differs".into(),
        ));
    }
    Ok(ranks)
}

/// Construct the ranked reference for execution on the same connection as a counterfactual.
pub fn reference_order_rank_sql(sql: &str, labels: &[String], dialect: crate::SqlDialectKind) -> Result<Option<String>, EngineError> {
    let mut ast = Parser::parse_sql(dialect.sqlparser_dialect(), sql)
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    let [Statement::Query(q)] = &mut ast[..] else {
        return Err(EngineError::Backend("ranks require a single SELECT".into()));
    };
    let Some(order) = &q.order_by else {
        return Ok(None);
    };
    let mut exprs = order.exprs.clone();
    // An ordinal references the expanded result position, including stars in joins.
    // Name every position explicitly so duplicate output labels stay unambiguous.
    let all_ordinals = exprs
        .iter()
        .all(|term| matches!(term.expr, Expr::Value(Value::Number(_, _))));
    let has_window = matches!(q.body.as_ref(), SetExpr::Select(_))
        && visit_expressions(q.as_ref(), |expr| {
            if matches!(expr, Expr::Function(call) if call.over.is_some()) {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .is_break();
    let ranked_sql = if all_ordinals || has_window {
        rank_returned_page(q, labels, &mut exprs, dialect)?
    } else {
        match q.body.as_mut() {
            SetExpr::Select(select) => {
                for term in &mut exprs {
                    let target = match &term.expr {
                    Expr::Identifier(id) => select.projection.iter().find(|p| matches!(p, SelectItem::ExprWithAlias {alias, ..} if alias.value.eq_ignore_ascii_case(&id.value))),
                    Expr::Value(Value::Number(s,_)) => s.parse::<usize>().ok().and_then(|i| i.checked_sub(1)).and_then(|i| select.projection.get(i)),
                    _ => None,
                };
                    if let Some(
                        SelectItem::ExprWithAlias { expr, .. } | SelectItem::UnnamedExpr(expr),
                    ) = target
                    {
                        term.expr = expr.clone();
                    } else if let Expr::Value(Value::Number(s, _)) = &term.expr {
                        // Positional ORDER BY after wildcard expansion.
                        let col = s
                            .parse::<usize>()
                            .ok()
                            .and_then(|n| n.checked_sub(1))
                            .and_then(|n| labels.get(n))
                            .ok_or_else(|| {
                                EngineError::Backend("unresolved ORDER BY ordinal".into())
                            })?;
                        term.expr =
                            Expr::Identifier(sqlparser::ast::Ident::with_quote('"', col.clone()));
                    }
                }
                let order_sql = exprs
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                let rank = Parser::new(dialect.sqlparser_dialect())
                    .try_with_sql(&format!("DENSE_RANK() OVER (ORDER BY {order_sql})"))
                    .and_then(|mut p| p.parse_expr())
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                select.projection.push(SelectItem::UnnamedExpr(rank));
                q.to_string()
            }
            _ => {
                for term in &mut exprs {
                    if let Expr::Value(Value::Number(s, _)) = &term.expr {
                        let col = s
                            .parse::<usize>()
                            .ok()
                            .and_then(|n| n.checked_sub(1))
                            .and_then(|i| labels.get(i))
                            .ok_or_else(|| {
                                EngineError::Backend("unresolved ORDER BY ordinal".into())
                            })?;
                        term.expr =
                            Expr::Identifier(sqlparser::ast::Ident::with_quote('"', col.clone()));
                    }
                }
                let keys = exprs
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("SELECT ranked_input.*, DENSE_RANK() OVER (ORDER BY {keys}) FROM ({q}) AS ranked_input ORDER BY {keys}")
            }
        }
    };
    Ok(Some(ranked_sql))
}

fn rank_returned_page(
    query: &mut Query,
    labels: &[String],
    terms: &mut [OrderByExpr],
    dialect: crate::SqlDialectKind,
) -> Result<String, EngineError> {
    let mut columns: Vec<_> = (0..labels.len())
        .map(|index| format!("rank_column_{index}"))
        .collect();
    let projection = columns.join(", ");
    let mut hidden = Vec::new();
    for term in &mut *terms {
        if let Expr::Value(Value::Number(value, _)) = &term.expr {
            let column = value
                .parse::<usize>()
                .ok()
                .and_then(|index| index.checked_sub(1))
                .and_then(|index| columns[..labels.len()].get(index))
                .ok_or_else(|| EngineError::Backend("unresolved ORDER BY ordinal".into()))?;
            term.expr = Expr::Identifier(Ident::new(column));
        } else if let SetExpr::Select(select) = query.body.as_ref() {
            if let Some(key) =
                projected_sort_key(&term.expr, &select.projection, labels, dialect, true)
            {
                term.expr = key;
            } else if select.distinct.is_some() {
                return Err(EngineError::Backend(format!("cannot grade SELECT DISTINCT window query: ORDER BY key `{}` is not available from its projected outputs", term.expr)));
            } else {
                let name = format!("rank_column_{}", columns.len());
                hidden.push(SelectItem::UnnamedExpr(std::mem::replace(
                    &mut term.expr,
                    Expr::Identifier(Ident::new(&name)),
                )));
                columns.push(name);
            }
        }
    }
    if let SetExpr::Select(select) = query.body.as_mut() {
        select.projection.extend(hidden);
    }
    let mut input = String::from("ranked_input");
    while visit_relations(query, |relation| {
        if relation
            .0
            .last()
            .is_some_and(|ident| ident.value.eq_ignore_ascii_case(&input))
        {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })
    .is_break()
    {
        input.push('_');
    }
    let keys = terms
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    Ok(format!("WITH {input}({}) AS ({query}) SELECT {projection}, DENSE_RANK() OVER (ORDER BY {keys}) FROM {input} ORDER BY {keys}", columns.join(", ")))
}

fn projected_sort_key(
    key: &Expr,
    projection: &[SelectItem],
    labels: &[String],
    dialect: crate::SqlDialectKind,
    allow_output_label: bool,
) -> Option<Expr> {
    let reference = |index| Expr::Identifier(Ident::new(format!("rank_column_{index}")));
    if let (true, Expr::Identifier(ident)) = (allow_output_label, key) {
        let label = labels.iter().position(|label| match dialect {
            crate::SqlDialectKind::Postgres if ident.quote_style.is_some() => label == &ident.value,
            crate::SqlDialectKind::Postgres => label == &ident.value.to_ascii_lowercase(),
            crate::SqlDialectKind::Sqlite | crate::SqlDialectKind::MySql => {
                label.eq_ignore_ascii_case(&ident.value)
            }
        });
        if let Some(index) = label {
            return Some(reference(index));
        }
    }
    let wildcard = |item: &SelectItem| {
        matches!(
            item,
            SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(..)
        )
    };
    for (index, item) in projection.iter().enumerate() {
        if matches!(item, SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias {expr, ..} if expr == key)
        {
            if !projection[..index].iter().any(wildcard) {
                return Some(reference(index));
            }
            if !projection[index + 1..].iter().any(wildcard) {
                return labels
                    .len()
                    .checked_sub(projection.len() - index)
                    .map(reference);
            }
        }
    }
    if let Expr::Nested(inner) = key {
        return projected_sort_key(inner, projection, labels, dialect, allow_output_label)
            .map(|e| Expr::Nested(Box::new(e)));
    }
    if let Expr::Collate { expr, collation } = key {
        return Some(Expr::Collate {
            expr: Box::new(projected_sort_key(
                expr,
                projection,
                labels,
                dialect,
                allow_output_label,
            )?),
            collation: collation.clone(),
        });
    }
    let operand =
        |expr| projected_sort_key(expr, projection, labels, dialect, allow_output_label).map(Box::new);
    if let Expr::BinaryOp { left, op, right } = key {
        return Some(Expr::BinaryOp {
            left: operand(left)?,
            op: op.clone(),
            right: operand(right)?,
        });
    }
    if let Expr::UnaryOp { op, expr } = key {
        return Some(Expr::UnaryOp {
            op: *op,
            expr: operand(expr)?,
        });
    }
    if matches!(key, Expr::Value(_)) {
        return Some(key.clone());
    }
    None
}
