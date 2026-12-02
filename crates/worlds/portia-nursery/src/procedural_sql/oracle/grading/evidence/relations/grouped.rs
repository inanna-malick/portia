//! Factor one grouped parent/child/status singleton into the observations that establish it.
use super::{
    aggregate_receipts, expression, join::base_table, observed_query, observed_relation,
    physically_equal, query, select, sqlite_pool, validate_mutant, Reads,
};
use crate::procedural_sql::{query_sqlite_relation, CausalTurn};
use anyhow::Result;
use portia_sql::{schema::TableSchema, SqlxMultiDbBackend};
use sqlparser::ast::{
    BinaryOperator, Expr, FunctionArg, FunctionArgExpr, FunctionArguments, GroupByExpr,
    JoinConstraint, JoinOperator, Query, Value,
};
use sqlx::Connection;

fn field<'a>(expr: &'a Expr, qualifier: &str) -> Option<&'a str> {
    let Expr::CompoundIdentifier(parts) = expr else {
        return None;
    };
    match parts.as_slice() {
        [table, col] if table.value.eq_ignore_ascii_case(qualifier) => Some(&col.value),
        _ => None,
    }
}

fn selector<'a>(predicate: &'a Expr, qualifier: &str) -> Option<&'a Expr> {
    let Expr::BinaryOp {
        left,
        op: BinaryOperator::Eq,
        right,
    } = predicate
    else {
        return None;
    };
    (field(left, qualifier).is_some()
        && matches!(
            right.as_ref(),
            Expr::Value(Value::SingleQuotedString(_) | Value::Number(_, _))
        ))
    .then_some(left)
}

enum Field {
    Parent(usize),
    Status(usize),
    Count,
}

struct Components {
    parent: String,
    status: String,
    count: String,
    fields: Vec<Field>,
}

fn counts_non_null_child(
    expr: &Expr,
    alias: &str,
    table: &str,
    schemas: &[TableSchema],
) -> Option<()> {
    let Expr::Function(f) = expr else {
        return None;
    };
    let FunctionArguments::List(list) = &f.args else {
        return None;
    };
    if !f.name.to_string().eq_ignore_ascii_case("COUNT")
        || f.over.is_some()
        || f.filter.is_some()
        || list.duplicate_treatment.is_some()
        || !list.clauses.is_empty()
    {
        return None;
    }
    let [FunctionArg::Unnamed(FunctionArgExpr::Expr(counted))] = list.args.as_slice() else {
        return None;
    };
    let counted = field(counted, alias)?;
    if !schemas.iter().any(|t| {
        t.table_name.eq_ignore_ascii_case(table)
            && t.columns
                .iter()
                .any(|c| c.name.eq_ignore_ascii_case(counted) && c.constraint.is_not_null())
    }) {
        return None;
    }
    Some(())
}

impl Components {
    fn from_query(reference: &Query, schemas: &[TableSchema]) -> Option<Self> {
        let s = select(reference)?;
        let GroupByExpr::Expressions(groups, _) = &s.group_by else {
            return None;
        };
        if groups.is_empty()
            || reference.with.is_some()
            || reference.limit.is_some()
            || reference.offset.is_some()
            || reference.fetch.is_some()
            || s.distinct.is_some()
            || s.having.is_some()
        {
            return None;
        }
        let [from] = s.from.as_slice() else {
            return None;
        };
        let [status, child] = from.joins.as_slice() else {
            return None;
        };
        let (
            JoinOperator::Inner(JoinConstraint::On(status_join)),
            JoinOperator::LeftOuter(JoinConstraint::On(child_join)),
        ) = (&status.join_operator, &child.join_operator)
        else {
            return None;
        };
        let (parent_table, parent_alias) = base_table(&from.relation)?;
        let (status_table, status_alias) = base_table(&status.relation)?;
        let (child_table, child_alias) = base_table(&child.relation)?;
        if parent_table.eq_ignore_ascii_case(status_table)
            || parent_table.eq_ignore_ascii_case(child_table)
            || child_table.eq_ignore_ascii_case(status_table)
        {
            return None;
        }
        let Expr::BinaryOp {
            left,
            op: BinaryOperator::And,
            right,
        } = s.selection.as_ref()?
        else {
            return None;
        };
        let (parent_pred, status_pred) =
            [(left, right), (right, left)].into_iter().find(|(p, q)| {
                selector(p, &parent_alias.name.value).is_some()
                    && selector(q, &status_alias.name.value).is_some()
            })?;
        let status_field = selector(status_pred, &status_alias.name.value)?;
        let mut parent_fields = Vec::new();
        let mut status_fields = vec![status_field.to_string()];
        let mut counted = false;
        let mut fields = Vec::new();
        for item in &s.projection {
            let expr = expression(item)?;
            if field(expr, &parent_alias.name.value).is_some() && groups.contains(expr) {
                fields.push(Field::Parent(parent_fields.len()));
                parent_fields.push(expr.to_string());
            } else if field(expr, &status_alias.name.value).is_some() && groups.contains(expr) {
                let value = expr.to_string();
                let index = status_fields
                    .iter()
                    .position(|e| e == &value)
                    .unwrap_or(status_fields.len());
                if index == status_fields.len() {
                    status_fields.push(value);
                }
                fields.push(Field::Status(index));
            } else {
                counts_non_null_child(expr, &child_alias.name.value, child_table, schemas)?;
                counted = true;
                fields.push(Field::Count);
            }
        }
        if !counted
            || parent_fields.is_empty()
            || !fields.iter().any(|f| matches!(f, Field::Status(_)))
        {
            return None;
        }
        let parent_fields = parent_fields.join(",");
        let status_fields = status_fields.join(",");
        let parent = &from.relation;
        let st = &status.relation;
        let ch = &child.relation;
        Some(Self {
            fields,
            parent:format!("SELECT {parent_fields} FROM {parent} WHERE {parent_pred}"),
            status:format!("SELECT {status_fields} FROM {st} JOIN {parent} ON {status_join} WHERE {parent_pred} AND {status_pred}"),
            count:format!("SELECT COUNT(*) FROM {ch} JOIN {parent} ON {child_join} WHERE {parent_pred}"),
        })
    }
}

/// Preserve the original relation and column order on every world. The child count
/// replaces LEFT JOIN/COUNT(non-null child key) only after all three scoped pages
/// were proved independently and each supplies exactly one associated row.
pub(super) fn observed(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    reads: Reads<'_>,
    reference: &Query,
) -> Result<bool> {
    if !select(reference)
        .is_some_and(|s| matches!(&s.group_by, GroupByExpr::Expressions(v,_) if !v.is_empty()))
    {
        return Ok(false);
    }
    let schemas = db.discover_schemas_metadata()?;
    let Some(parts) = Components::from_query(reference, &schemas) else {
        return Ok(false);
    };
    // A correlated JOIN involving the removed side has no independent operand.
    if [&parts.parent, &parts.status, &parts.count]
        .iter()
        .any(|sql| portia_sql::bind_sql_for_dialect(sql, db.dialect(), Some(&schemas)).is_err())
    {
        return Ok(false);
    }
    let current: Vec<_> = reads
        .iter()
        .copied()
        .filter(|(sql, page)| {
            !page.rows_truncated
                && query_sqlite_relation(db, sql)
                    .is_ok_and(|actual| physically_equal(&actual, &page.relation, false))
        })
        .collect();
    let counts = aggregate_receipts(&current, &["COUNT"]);
    let counts: Vec<_> = counts.iter().map(|(s, p)| (s.as_str(), p)).collect();
    if counts.is_empty()
        || !observed_query(db, turn, &counts, &parts.count, None)?
        || !observed_relation(db, turn, &current, &parts.parent)?
        || !observed_relation(db, turn, &current, &parts.status)?
    {
        return Ok(false);
    }
    let clone = db.clone_sqlite_isolated()?;
    let pool = sqlite_pool(&clone)?;
    let sql = reference.to_string();
    clone.block_on(async {
        let mut tx = pool.begin().await?;
        for mutation in std::iter::once(None).chain(turn.mutants.iter().map(Some)) {
            let mut sp = tx.begin().await?;
            if let Some(m) = mutation {
                validate_mutant(&m.sql)?;
                sqlx::raw_sql(&m.sql).execute(&mut *sp).await?;
            }
            let target = query(&mut sp, &sql).await?;
            let parent = query(&mut sp, &parts.parent).await?;
            let status = query(&mut sp, &parts.status).await?;
            let count = query(&mut sp, &parts.count).await?;
            let ([target], [parent], [status], [count]) = (
                target.rows.as_slice(),
                parent.rows.as_slice(),
                status.rows.as_slice(),
                count.rows.as_slice(),
            ) else {
                return Ok(false);
            };
            if !target.iter().zip(&parts.fields).all(|(value, field)| {
                value.key_eq(match *field {
                    Field::Parent(i) => &parent[i],
                    Field::Status(i) => &status[i],
                    Field::Count => &count[0],
                })
            }) {
                return Ok(false);
            }
            sp.rollback().await?;
        }
        tx.rollback().await?;
        Ok(true)
    })
}

#[cfg(test)]
mod tests {
    use super::super::WireVisiblePage;
    use super::*;
    use crate::procedural_sql::{
        query_sqlite_relation, ArcTemplate, PredicateBoundary, PredicateMutant, ResolutionLocus,
        StoryBeat,
    };

    #[test]
    fn grouped_count_requires_the_observed_parent_state_count_and_selected_status() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup("CREATE TABLE shops(id INTEGER PRIMARY KEY, name TEXT UNIQUE, retired TEXT);
            CREATE TABLE channels(id INTEGER PRIMARY KEY, shop INTEGER, tier TEXT, live INTEGER, UNIQUE(shop,tier));
            CREATE TABLE orders(id INTEGER PRIMARY KEY, shop INTEGER, due INTEGER, paid TEXT);
            INSERT INTO shops VALUES(1,'north',NULL),(2,'peer',NULL);
            INSERT INTO channels VALUES(1,1,'primary',0),(2,1,'test',1),(3,2,'primary',0);
            INSERT INTO orders VALUES(1,1,0,NULL),(2,1,100,'yesterday'),(3,2,0,NULL);").unwrap();
        let mut turn = CausalTurn::new(
            ArcTemplate::GovernedRemediation,
            StoryBeat::Resolution,
            ResolutionLocus::DbSettled,
        );
        for sql in [
            "UPDATE shops SET retired='2026-09-01' WHERE id=1",
            "UPDATE orders SET due=15 WHERE id=1",
            "UPDATE channels SET live=1 WHERE id=1",
        ] {
            turn.mutants.push(PredicateMutant {
                kind: PredicateBoundary::MissingFilter,
                sql: sql.into(),
            });
        }
        let target="SELECT p.name,p.retired,COUNT(o.id),h.live FROM shops p JOIN channels h ON h.shop=p.id
             LEFT JOIN orders o ON o.shop=p.id AND o.due>0 AND o.paid IS NULL WHERE p.name='north' AND h.tier='primary'
             GROUP BY p.id,p.name,p.retired,h.live";
        let parent = "SELECT k.id,k.name,k.retired FROM shops k WHERE k.name='north'";
        let status="SELECT c.id,c.tier,c.live FROM channels c JOIN shops s ON c.shop=s.id WHERE s.name='north'";
        let count="SELECT COUNT(*),SUM(o.due) FROM orders o JOIN shops s ON s.id=o.shop WHERE s.name='north' AND o.due>0 AND o.paid IS NULL";
        let prove = |reads: &[&str], target: &str| {
            let pages: Vec<_> = reads
                .iter()
                .map(|q| WireVisiblePage {
                    null_elimination: Default::default(),
                    relation: query_sqlite_relation(&db, q).unwrap(),
                    rows_truncated: false,
                })
                .collect();
            let reads: Vec<_> = reads.iter().copied().zip(&pages).collect();
            observed_relation(&db, &turn, &reads, target).unwrap()
        };
        let proves = |reads: &[&str]| prove(reads, target);
        assert!(proves(&[parent, status, count]));
        assert!(prove(
            &[parent, status, count],
            &target.replace(
                "p.name,p.retired,COUNT(o.id),h.live",
                "h.live,COUNT(o.id),p.retired,p.name"
            )
        ));
        assert!(!proves(&[status, count]));
        assert!(!proves(&[parent, count]));
        assert!(!proves(&[parent, status]));
        assert!(!proves(&[
            &parent.replace("k.retired", "NULL"),
            status,
            count
        ]));
        assert!(!proves(&[parent, &status.replace("north", "peer"), count]));
        assert!(!proves(&[
            parent,
            status,
            &count.replace("o.due>0", "o.due>30")
        ]));
    }
}
