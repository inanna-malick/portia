//! Recover SQL tie groups using the backend's own ordering, collation and NULL semantics.
use super::types::scalar_from_wire_json;
use super::EngineError;
use crate::{bind_sql_for_dialect, BoundSqlStatement, SqlxMultiDbBackend};
use portia_sql_types::SqlScalar;
use sqlparser::ast::{Expr, SelectItem, SetExpr, Statement, Value};
use sqlparser::parser::Parser;
use std::collections::{BTreeMap, VecDeque};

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
    let mut ast = Parser::parse_sql(dialect.sqlparser_dialect(), sql)
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    let [Statement::Query(q)] = &mut ast[..] else {
        unreachable!("validated SELECT")
    };
    let Some(order) = &q.order_by else {
        return Ok(vec![1; baseline.rows.len()]);
    };
    let mut exprs = order.exprs.clone();
    // An ordinal references the expanded result position, including stars in joins.
    // Name every position explicitly so duplicate output labels stay unambiguous.
    let all_ordinals = exprs
        .iter()
        .all(|term| matches!(term.expr, Expr::Value(Value::Number(_, _))));
    let ranked_sql = if all_ordinals {
        let columns: Vec<_> = (0..baseline.columns.len())
            .map(|i| format!("rank_column_{i}"))
            .collect();
        for term in &mut exprs {
            let Expr::Value(Value::Number(value, _)) = &term.expr else {
                unreachable!()
            };
            let column = value
                .parse::<usize>()
                .ok()
                .and_then(|n| n.checked_sub(1))
                .and_then(|i| columns.get(i))
                .ok_or_else(|| EngineError::Backend("unresolved ORDER BY ordinal".into()))?;
            term.expr = Expr::Identifier(sqlparser::ast::Ident::new(column));
        }
        let keys = exprs
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        format!("WITH ranked_input({}) AS ({q}) SELECT ranked_input.*, DENSE_RANK() OVER (ORDER BY {keys}) FROM ranked_input ORDER BY {keys}", columns.join(", "))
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
                            .and_then(|n| baseline.columns.get(n))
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
                            .and_then(|i| baseline.columns.get(i))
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
