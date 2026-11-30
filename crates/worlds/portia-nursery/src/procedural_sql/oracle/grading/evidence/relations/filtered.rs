//! Count nullable fields from a complete physical population displayed on the wire.
use super::{
    join::{base_table, column},
    keyed::Layout,
    project, query, sqlite_pool, Observation,
};
use crate::procedural_sql::CausalTurn;
use anyhow::Result;
use portia_sql::{schema::TableSchema, SqlScalar, SqlxMultiDbBackend};
use sqlparser::ast::{BinaryOperator, Expr, Ident, Query, SelectItem, SetExpr, Value};
use sqlx::Connection;
use std::collections::BTreeSet;

#[derive(Default)]
struct Scope {
    fields: BTreeSet<String>,
    conditions: Vec<Expr>,
    null_checked: bool,
}

impl Scope {
    /// Keep the equality filters. Lift the nullable field into the visible population
    /// so admitting a read of only the already-linked rows cannot certify coverage.
    fn collect(&mut self, expr: &Expr, alias: &str) -> bool {
        let field = match expr {
            Expr::Nested(inner) => return self.collect(inner, alias),
            Expr::BinaryOp {
                left,
                op: BinaryOperator::And,
                right,
            } => return self.collect(left, alias) && self.collect(right, alias),
            Expr::IsNull(value) if !self.null_checked => {
                self.null_checked = true;
                column(value, alias)
            }
            Expr::BinaryOp {
                left,
                op: BinaryOperator::Eq,
                right,
            } => {
                self.conditions.push(expr.clone());
                [(left, right), (right, left)]
                    .into_iter()
                    .find_map(|(name, value)| {
                        matches!(
                            value.as_ref(),
                            Expr::Value(Value::Number(_, _) | Value::SingleQuotedString(_))
                        )
                        .then(|| column(name, alias))
                        .flatten()
                    })
            }
            _ => return false,
        };
        field.is_some_and(|f| {
            self.fields.insert(f.to_ascii_lowercase());
            true
        })
    }
}

pub(super) fn observed_null_count(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    candidates: &[Observation<'_>],
    counted: &Query,
    schemas: &[TableSchema],
) -> Result<bool> {
    let mut population = counted.clone();
    let SetExpr::Select(s) = population.body.as_mut() else {
        return Ok(false);
    };
    let [from] = s.from.as_slice() else {
        return Ok(false);
    };
    if !from.joins.is_empty()
        || population.with.is_some()
        || population.limit.is_some()
        || population.offset.is_some()
        || population.fetch.is_some()
        || s.having.is_some()
        || s.distinct.is_some()
    {
        return Ok(false);
    }
    let Some((table, alias)) = base_table(&from.relation) else {
        return Ok(false);
    };
    let Some(schema) = schemas
        .iter()
        .find(|t| t.table_name.eq_ignore_ascii_case(table))
    else {
        return Ok(false);
    };
    let mut scope = Scope::default();
    if !s
        .selection
        .as_ref()
        .is_some_and(|expr| scope.collect(expr, &alias.name.value))
        || !scope.null_checked
    {
        return Ok(false);
    }
    let mut fields: Vec<_> = schema
        .columns
        .iter()
        .filter(|c| c.is_primary_key())
        .map(|c| c.name.to_ascii_lowercase())
        .collect();
    let key_width = fields.len();
    if key_width == 0 {
        return Ok(false);
    }
    for name in scope.fields {
        if !fields.contains(&name) {
            fields.push(name)
        }
    }
    let wanted: Vec<_> = fields
        .iter()
        .map(|f| (table.to_ascii_lowercase(), f.clone()))
        .collect();
    s.projection = fields
        .iter()
        .map(|f| {
            SelectItem::UnnamedExpr(Expr::CompoundIdentifier(vec![
                alias.name.clone(),
                Ident::with_quote('"', f),
            ]))
        })
        .collect();
    s.selection = scope.conditions.into_iter().reduce(|a, b| Expr::BinaryOp {
        left: Box::new(a),
        op: BinaryOperator::And,
        right: Box::new(b),
    });
    population.order_by = None;
    let population = population.to_string();
    let mut observations = Vec::new();
    for c in candidates {
        let Some(layout) = Layout::inspect(db, &c.syntax, c.sql, schemas)? else {
            continue;
        };
        if let Some(indices) = layout.indices(&wanted) {
            observations.push((&c.worlds, indices));
        }
    }
    if observations.is_empty() {
        return Ok(false);
    }
    let pool = sqlite_pool(db)?;
    db.block_on(async {
        let mut tx = pool.begin().await?;
        for (world, mutation) in std::iter::once(None)
            .chain(turn.mutants.iter().map(Some))
            .enumerate()
        {
            let mut sp = tx.begin().await?;
            if let Some(m) = mutation {
                sqlx::raw_sql(&m.sql).execute(&mut *sp).await?;
            }
            let Ok(required) = query(&mut sp, &population).await else {
                return Ok(false);
            };
            if (world == 0 && required.rows.is_empty())
                || required
                    .rows
                    .iter()
                    .any(|r| r[..key_width].contains(&SqlScalar::Null))
            {
                return Ok(false);
            }
            // Additional rows remain distinguishable by the observed scope columns.
            // The full key prevents a peer's coincident values from replacing a missing row.
            observations.retain(|(worlds, indices)| {
                let rows: BTreeSet<_> = project(&worlds[world], indices).rows.into_iter().collect();
                required.rows.iter().all(|row| rows.contains(row))
            });
            sp.rollback().await?;
            if observations.is_empty() {
                return Ok(false);
            }
        }
        tx.rollback().await?;
        Ok(true)
    })
}
