//! Count nullable fields from a complete physical population displayed on the wire.
use super::{
    expression,
    join::{base_table, column},
    keyed::Layout,
    parse, physically_equal, project, query, sqlite_pool, validate_mutant, Observation, Reads,
    WireVisiblePage,
};
use crate::procedural_sql::{qi, query_sqlite_relation, CausalTurn};
use anyhow::Result;
use portia_sql::{schema::TableSchema, SqlScalar, SqlxMultiDbBackend};
use sqlparser::ast::{
    BinaryOperator, Distinct, Expr, Ident, Query, Select, SelectItem, SetExpr, SetOperator, Value,
};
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

fn null_domain_arm<'a>(s: &'a Select, page: &WireVisiblePage) -> Option<(&'a str, &'a str)> {
    let [from] = s.from.as_slice() else {
        return None;
    };
    let (table, alias) = base_table(&from.relation)?;
    if !from.joins.is_empty()
        || s.distinct != Some(Distinct::Distinct)
        || s.selection.is_some()
        || s.having.is_some()
        || !matches!(&s.group_by, sqlparser::ast::GroupByExpr::Expressions(v, _) if v.is_empty())
    {
        return None;
    }
    let (tag, projected) = match s.projection.as_slice() {
        [item] => (None, item),
        [tag, item] => {
            let Expr::Value(Value::SingleQuotedString(label)) = expression(tag)? else {
                return None;
            };
            (Some(label), item)
        }
        _ => return None,
    };
    let field = column(expression(projected)?, &alias.name.value)?;
    let mut cells = page
        .relation
        .rows
        .iter()
        .filter_map(|row| match row.as_slice() {
            [value] if tag.is_none() => Some(value),
            [SqlScalar::Text(label), value] if tag == Some(label) => Some(value),
            _ => None,
        });
    (cells.next() == Some(&SqlScalar::Null) && cells.all(|v| v == &SqlScalar::Null))
        .then_some((table, field))
}

/// A complete SELECT DISTINCT column, optionally tagged inside a UNION, discloses a
/// column's whole domain. Filtering another page need not re-read a field known to be
/// NULL for every physical row. Keep that support only while it holds in every mutant.
pub(super) fn disclosed_null_columns(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    reads: Reads<'_>,
    required: &portia_sql::BoundReadQuery,
) -> Result<BTreeSet<(String, String)>> {
    let mut fields = BTreeSet::new();
    for &(sql, page) in reads {
        if page.rows_truncated
            || !page
                .relation
                .rows
                .iter()
                .any(|row| row.last() == Some(&SqlScalar::Null))
        {
            continue;
        }
        let Some(q) = parse(sql) else { continue };
        if q.with.is_some() || q.limit.is_some() || q.offset.is_some() || q.fetch.is_some() {
            continue;
        }
        let mut branches = vec![q.body.as_ref()];
        let mut found = BTreeSet::new();
        while let Some(branch) = branches.pop() {
            if let SetExpr::SetOperation {
                op: SetOperator::Union,
                left,
                right,
                ..
            } = branch
            {
                branches.extend([left.as_ref(), right.as_ref()]);
                continue;
            }
            let SetExpr::Select(s) = branch else { continue };
            if let Some((table, field)) = null_domain_arm(s, page) {
                if required.column_refs.iter().any(|(t, c)| {
                    t.as_str().eq_ignore_ascii_case(table)
                        && c.as_deref().is_some_and(|c| c.eq_ignore_ascii_case(field))
                }) {
                    found.insert((table.to_ascii_lowercase(), field.to_ascii_lowercase()));
                }
            }
        }
        if !found.is_empty()
            && query_sqlite_relation(db, sql)
                .is_ok_and(|visible| physically_equal(&visible, &page.relation, false))
        {
            fields.extend(found);
        }
    }
    if fields.is_empty() {
        return Ok(fields);
    }
    let clone = db.clone_sqlite_isolated()?;
    let pool = sqlite_pool(&clone)?;
    clone.block_on(async {
        let mut tx = pool.begin().await?;
        for mutation in std::iter::once(None).chain(turn.mutants.iter().map(Some)) {
            let mut sp = tx.begin().await?;
            if let Some(m) = mutation {
                validate_mutant(&m.sql)?;
                sqlx::raw_sql(&m.sql).execute(&mut *sp).await?;
            }
            let mut supported = BTreeSet::new();
            for (table, field) in fields {
                let sql = format!(
                    "SELECT EXISTS(SELECT 1 FROM {} WHERE {} IS NOT NULL)",
                    qi(&table),
                    qi(&field)
                );
                let (non_null,): (i64,) = sqlx::query_as(&sql).fetch_one(&mut *sp).await?;
                if non_null == 0 {
                    supported.insert((table, field));
                }
            }
            fields = supported;
            sp.rollback().await?;
            if fields.is_empty() {
                break;
            }
        }
        tx.rollback().await?;
        Ok(fields)
    })
}

#[cfg(test)]
mod tests {
    use super::super::observed_relation;
    use super::*;
    use crate::procedural_sql::{
        ArcTemplate, PredicateBoundary, PredicateMutant, ResolutionLocus, StoryBeat,
    };

    #[test]
    fn disclosed_null_domain_supports_an_earlier_scoped_population() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE delivery(id INTEGER PRIMARY KEY, category TEXT, cancellation TEXT);
            INSERT INTO delivery VALUES (1,'test',NULL),(2,'regular',NULL),(3,'regular',NULL);",
        )
        .unwrap();
        let mut turn = CausalTurn::new(
            ArcTemplate::RollupCleanup,
            StoryBeat::Resolution,
            ResolutionLocus::DbSettled,
        );
        turn.mutants.push(PredicateMutant {
            kind: PredicateBoundary::MissingFilter,
            sql: "UPDATE delivery SET category='test' WHERE id=2".into(),
        });
        let target="SELECT id FROM delivery WHERE category='test' AND COALESCE(cancellation,'')<>'withdrawn'";
        let population = "SELECT id,category FROM delivery WHERE category='test'";
        let domains="SELECT DISTINCT 'category' AS kind,category AS value FROM delivery UNION SELECT DISTINCT 'reason',cancellation FROM delivery";
        let proves = |turn: &CausalTurn, sql: &[&str]| {
            let pages: Vec<_> = sql
                .iter()
                .map(|q| WireVisiblePage {
                    null_elimination: Default::default(),
                    relation: query_sqlite_relation(&db, q).unwrap(),
                    rows_truncated: false,
                })
                .collect();
            let reads: Vec<_> = sql.iter().copied().zip(&pages).collect();
            observed_relation(&db, turn, &reads, target).unwrap()
        };
        assert!(proves(&turn, &[domains, population]));
        assert!(!proves(&turn, &[population]));
        assert!(!proves(
            &turn,
            &["SELECT DISTINCT 'reason',NULL FROM delivery", population]
        ));
        assert!(!proves(
            &turn,
            &[
                "SELECT DISTINCT cancellation FROM delivery WHERE cancellation IS NULL",
                population
            ]
        ));
        assert!(!proves(
            &turn,
            &[domains, "SELECT id,category FROM delivery WHERE id=1"]
        ));
        turn.mutants.push(PredicateMutant {
            kind: PredicateBoundary::NullExclusion,
            sql: "UPDATE delivery SET cancellation='withdrawn' WHERE id=1".into(),
        });
        assert!(!proves(&turn, &[domains, population]));
    }
}
