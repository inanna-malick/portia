//! A projected scope literal needs a public physical row with the matching bindings.
use super::{integer, read_tables, SessionEpistemicLedger, SqlScalar};
use portia_sql::SqlxMultiDbBackend;
use sqlparser::ast::{BinaryOperator, Expr, SelectItem, SetExpr, Statement, Value};
use sqlparser::{dialect::SQLiteDialect, parser::Parser};

fn expression(item: &SelectItem) -> Option<&Expr> {
    match item {
        SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => Some(expr),
        _ => None,
    }
}

fn scalar(expr: &Expr) -> Option<SqlScalar> {
    match expr {
        Expr::Value(Value::Number(n, _)) => n.parse().ok().map(SqlScalar::Int),
        Expr::Value(Value::SingleQuotedString(s)) => Some(SqlScalar::Text(s.clone())),
        _ => None,
    }
}

fn bindings<'a>(predicate: &'a Expr, found: &mut Vec<(&'a Expr, SqlScalar)>) {
    match predicate {
        Expr::Nested(inner) => bindings(inner, found),
        Expr::BinaryOp {
            left,
            op: BinaryOperator::And,
            right,
        } => {
            bindings(left, found);
            bindings(right, found);
        }
        Expr::BinaryOp {
            left,
            op: BinaryOperator::Eq,
            right,
        } => {
            for (field, value) in [(left, right), (right, left)] {
                if matches!(
                    field.as_ref(),
                    Expr::Identifier(_) | Expr::CompoundIdentifier(_)
                ) {
                    if let Some(value) = scalar(value) {
                        found.push((field, value));
                    }
                }
            }
        }
        _ => {}
    }
}

/// Authenticate the submitted scope against the visible ledger. Require one row
/// to carry every literal-bound field of the same table together. A coincident
/// value on another entity or an empty final aggregate cannot supply that row.
pub(super) fn certify_literals(
    db: &SqlxMultiDbBackend,
    sql: &str,
    ledger: &SessionEpistemicLedger<'_>,
    physical: &mut [bool],
) -> anyhow::Result<()> {
    let Ok(statements) = Parser::parse_sql(&SQLiteDialect {}, sql) else {
        return Ok(());
    };
    let [Statement::Query(query)] = statements.as_slice() else {
        return Ok(());
    };
    let SetExpr::Select(select) = query.body.as_ref() else {
        return Ok(());
    };
    if select.projection.len() != physical.len() {
        return Ok(());
    }
    let literals = select
        .projection
        .iter()
        .enumerate()
        .filter_map(|(index, item)| {
            let value = scalar(expression(item)?)?;
            // A constant Boolean cannot be authenticated as an ancillary decision.
            (!matches!(integer(&value), Some(0 | 1))).then_some((index, value))
        })
        .collect::<Vec<_>>();
    if literals.is_empty() {
        return Ok(());
    }
    let mut conditions = Vec::new();
    if let Some(predicate) = &select.selection {
        bindings(predicate, &mut conditions);
    }
    if conditions.is_empty() {
        return Ok(());
    }
    let mut binding_query = query.clone();
    let SetExpr::Select(binding_select) = binding_query.body.as_mut() else {
        return Ok(());
    };
    binding_select.projection = conditions
        .iter()
        .map(|(field, _)| SelectItem::UnnamedExpr((*field).clone()))
        .collect();
    binding_query.order_by = None;
    let binding_sql = binding_query.to_string();
    let tables = read_tables(db, [sql]).map_err(anyhow::Error::msg)?;
    for table in tables {
        let targets = portia_sql::projected_origins(db, &binding_sql, &table)?
            .into_iter()
            .zip(&conditions)
            .filter_map(|(origin, (_, value))| Some((origin?, value)))
            .collect::<Vec<_>>();
        if !targets
            .iter()
            .any(|(_, value)| literals.iter().any(|(_, l)| l.key_eq(value)))
        {
            continue;
        }
        for (read, page) in ledger.unmutated_reads_before(None) {
            if page.relation.rows.is_empty() {
                continue;
            }
            let origins = portia_sql::projected_origins(db, read, &table)?;
            let Some(indices) = targets
                .iter()
                .map(|(field, _)| origins.iter().position(|o| o.as_ref() == Some(field)))
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            if page.relation.rows.iter().any(|row| {
                targets
                    .iter()
                    .zip(&indices)
                    .all(|((_, value), &i)| row.get(i).is_some_and(|cell| cell.key_eq(value)))
            }) {
                for (index, literal) in &literals {
                    physical[*index] |= targets.iter().any(|(_, v)| literal.key_eq(v));
                }
                break;
            }
        }
    }
    Ok(())
}
