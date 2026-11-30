//! Reconstruct a joined singleton from complete, separately observed keyed rows.
use super::{expression, observed_query, parse, physically_equal, select, Reads, WireVisiblePage};
use crate::procedural_sql::{qi, query_sqlite_relation, CausalTurn};
use anyhow::Result;
use portia_sql::{BoundReadQuery, BoundSqlStatement, SqlxMultiDbBackend};
use sqlparser::ast::{
    BinaryOperator, Expr, GroupByExpr, JoinConstraint, JoinOperator, Query, Select, SelectItem,
    SetExpr, TableAlias, TableFactor, Value,
};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn base_table(source: &TableFactor) -> Option<(&str, TableAlias)> {
    let TableFactor::Table {
        name,
        alias,
        args: None,
        ..
    } = source
    else {
        return None;
    };
    let [ident] = name.0.as_slice() else {
        return None;
    };
    let alias = alias.clone().unwrap_or_else(|| TableAlias {
        name: ident.clone(),
        columns: Vec::new(),
    });
    alias.columns.is_empty().then_some((&ident.value, alias))
}

pub(super) fn row_projection(s: &Select) -> bool {
    s.having.is_none()
        && matches!(&s.group_by, GroupByExpr::Expressions(keys, _) if keys.is_empty())
        && s.projection.iter().all(|item| {
            matches!(
                item,
                SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(_, _)
            ) || matches!(
                expression(item),
                Some(Expr::Identifier(_) | Expr::CompoundIdentifier(_))
            )
        })
}

pub(super) fn column<'a>(expr: &'a Expr, qualifier: &str) -> Option<&'a str> {
    match expr {
        Expr::Identifier(id) => Some(&id.value),
        Expr::CompoundIdentifier(parts) => match parts.as_slice() {
            [table, id] if table.value.eq_ignore_ascii_case(qualifier) => Some(&id.value),
            _ => None,
        },
        _ => None,
    }
}

// A row returned by WHERE fk = <literal> discloses that join key even if the
// SELECT list omitted it. Use the agent's literal itself in the reconstruction.
fn equalities(expr: &Expr, qualifier: &str, values: &mut BTreeMap<String, String>) {
    let Expr::BinaryOp { left, op, right } = expr else {
        if let Expr::Nested(inner) = expr {
            equalities(inner, qualifier, values);
        }
        return;
    };
    match op {
        BinaryOperator::And => {
            equalities(left, qualifier, values);
            equalities(right, qualifier, values);
        }
        BinaryOperator::Eq => {
            for (lhs, rhs) in [(left, right), (right, left)] {
                if let (
                    Some(key),
                    Expr::Value(Value::SingleQuotedString(_) | Value::Number(_, _)),
                ) = (column(lhs, qualifier), rhs.as_ref())
                {
                    values.insert(key.to_ascii_lowercase(), rhs.to_string());
                }
            }
        }
        _ => {}
    }
}

struct Side<'a> {
    name: &'a str,
    alias: TableAlias,
    columns: Vec<String>,
}

impl<'a> Side<'a> {
    fn new(source: &'a TableFactor, bound: &BoundReadQuery) -> Option<Self> {
        let (name, alias) = base_table(source)?;
        let columns: Option<Vec<_>> = bound
            .column_refs
            .iter()
            .filter(|(table, _)| table.as_str().eq_ignore_ascii_case(name))
            .map(|(_, col)| col.clone())
            .collect();
        Some(Self {
            name,
            alias,
            columns: columns.filter(|c| !c.is_empty())?,
        })
    }

    fn receipts(&self, db: &SqlxMultiDbBackend, reads: Reads<'_>) -> Result<Vec<TableFactor>> {
        let mut scoped = BTreeSet::new();
        for &(sql, page) in reads {
            if page.rows_truncated || page.relation.rows.len() != 1 {
                continue;
            }
            let Some(q) = parse(sql) else { continue };
            let Some(s) = select(&q) else { continue };
            let [from] = s.from.as_slice() else { continue };
            let Some((name, alias)) = base_table(&from.relation) else {
                continue;
            };
            if !name.eq_ignore_ascii_case(self.name)
                || q.with.is_some()
                || !from.joins.is_empty()
                || !row_projection(s)
            {
                continue;
            }
            let origins = portia_sql::projected_origins(db, sql, self.name)?;
            let labels = &page.relation.columns;
            let mut available = BTreeMap::new();
            if let Some(predicate) = &s.selection {
                equalities(predicate, &alias.name.value, &mut available);
            }
            // SQLite's own origin metadata excludes invented columns and computed constants.
            for (origin, label) in origins.iter().zip(labels) {
                if let Some(origin) = origin {
                    if labels
                        .iter()
                        .filter(|x| x.eq_ignore_ascii_case(label))
                        .count()
                        == 1
                    {
                        available.insert(
                            origin.to_ascii_lowercase(),
                            format!("receipt.{}", qi(label)),
                        );
                    }
                }
            }
            let projection: Option<Vec<_>> = self
                .columns
                .iter()
                .map(|column| {
                    available
                        .get(&column.to_ascii_lowercase())
                        .map(|v| format!("{v} AS {}", qi(column)))
                })
                .collect();
            let Some(projection) = projection else {
                continue;
            };
            // Receipt ancestry can predate a between-room change. Recheck the exact visible
            // row on the effective prestate before allowing its cells to join a later read.
            if !query_sqlite_relation(db, sql)
                .is_ok_and(|r| physically_equal(&r, &page.relation, false))
            {
                continue;
            }
            scoped.insert(format!(
                "SELECT {} FROM ({q}) AS receipt",
                projection.join(", ")
            ));
        }
        Ok(scoped
            .into_iter()
            .filter_map(|sql| {
                Some(TableFactor::Derived {
                    lateral: false,
                    subquery: parse(&sql)?,
                    alias: Some(self.alias.clone()),
                })
            })
            .collect())
    }
}

pub(super) fn observed(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    reads: Reads<'_>,
    reference: &Query,
) -> Result<bool> {
    let Some(s) = select(reference) else {
        return Ok(false);
    };
    let [from] = s.from.as_slice() else {
        return Ok(false);
    };
    let [join] = from.joins.as_slice() else {
        return Ok(false);
    };
    if !row_projection(s)
        || reference.with.is_some()
        || !matches!(
            join.join_operator,
            JoinOperator::Inner(JoinConstraint::On(_))
        )
    {
        return Ok(false);
    }
    // Restrict this proof to two base sources, including any nested subqueries.
    // Every physical column used in the joined result must come from the public reads.
    let mut sources = 0;
    let _ = sqlparser::ast::visit_relations(reference, |_| {
        sources += 1;
        std::ops::ControlFlow::<()>::Continue(())
    });
    if sources != 2 {
        return Ok(false);
    }
    let reference_sql = reference.to_string();
    let schemas = db.discover_schemas_metadata()?;
    let BoundSqlStatement::Read(bound) =
        portia_sql::bind_sql_for_dialect(&reference_sql, db.dialect(), Some(&schemas))?
    else {
        return Ok(false);
    };
    let (Some(left), Some(right)) = (
        Side::new(&from.relation, &bound),
        Side::new(&join.relation, &bound),
    ) else {
        return Ok(false);
    };
    if left.name.eq_ignore_ascii_case(right.name) {
        return Ok(false);
    }
    let left = left.receipts(db, reads)?;
    if left.is_empty() {
        return Ok(false);
    }
    let right = right.receipts(db, reads)?;
    let mut joined = Vec::new();
    for l in left {
        for r in &right {
            let mut rebuilt = reference.clone();
            let SetExpr::Select(s) = rebuilt.body.as_mut() else {
                unreachable!()
            };
            s.from[0].relation = l.clone();
            s.from[0].joins[0].relation = r.clone();
            let sql = rebuilt.to_string();
            // Both inputs are authenticated single rows. The rebuilt inner join contains
            // only their disclosed values and has at most one row.
            if let Ok(relation) = query_sqlite_relation(db, &sql) {
                if relation.rows.len() == 1 {
                    joined.push((
                        sql,
                        WireVisiblePage {
                            relation,
                            rows_truncated: false,
                        },
                    ));
                }
            }
        }
    }
    let joined: Vec<_> = joined
        .iter()
        .map(|(sql, page)| (sql.as_str(), page))
        .collect();
    if joined.is_empty() {
        return Ok(false);
    }
    // The same joined observation must retain the entire physical tuple under each
    // independent boundary mutation, just like a join the agent issued directly.
    observed_query(db, turn, &joined, &reference_sql, None)
}

#[cfg(test)]
mod tests {
    use super::super::observed_relation;
    use super::*;
    use crate::procedural_sql::oracle::grading::WireVisiblePage;
    use crate::procedural_sql::{
        ArcTemplate, PredicateBoundary, PredicateMutant, ResolutionLocus, StoryBeat,
    };

    #[test]
    fn separate_period_lookup_proves_only_the_disclosed_route_and_month() {
        let db = SqlxMultiDbBackend::open(portia_sql::DbTarget::SqliteMemory).unwrap();
        db.execute_raw_setup("CREATE TABLE routes(id INTEGER PRIMARY KEY, label TEXT);
            CREATE TABLE periods(id INTEGER, month TEXT, start TEXT, until TEXT, locked TEXT, PRIMARY KEY(id,month));
            INSERT INTO routes VALUES(1,'Rosewick'),(2,'Rosebourne');
            INSERT INTO periods VALUES(1,'October','10-01','11-01',NULL),(2,'October','10-01','11-01',NULL),(1,'September','09-01','10-01',NULL);").unwrap();
        let mut turn = CausalTurn::new(
            ArcTemplate::RollupCleanup,
            StoryBeat::Resolution,
            ResolutionLocus::DbSettled,
        );
        turn.mutants.push(PredicateMutant {
            kind: PredicateBoundary::MissingFilter,
            sql: "UPDATE periods SET locked='11-02' WHERE id=1 AND month='October'".into(),
        });
        let wanted = "SELECT r.label,p.month,p.locked FROM periods p JOIN routes r ON r.id=p.id WHERE r.label='Rosewick' AND p.month='October'";
        let route = "SELECT id,label AS route_name FROM routes WHERE label='Rosewick'";
        let october = "SELECT month AS period,start,until,locked FROM periods WHERE id='1' AND start<'11-01' AND until>'10-01'";
        let evidence = |queries: &[&str], truncated: bool| {
            let pages: Vec<_> = queries
                .iter()
                .map(|sql| WireVisiblePage {
                    relation: query_sqlite_relation(&db, sql).unwrap(),
                    rows_truncated: truncated,
                })
                .collect();
            let reads: Vec<_> = queries.iter().copied().zip(&pages).collect();
            observed_relation(&db, &turn, &reads, wanted).unwrap()
        };
        // The public solver reads the three required fields directly, with two extra
        // window endpoints and independent aliases. Closing this period changes its receipt.
        let joined = "SELECT g.label AS route,w.month AS period,w.start,w.until,w.locked AS locked_on
            FROM periods w JOIN routes g ON g.id=w.id
            WHERE g.label='Rosewick' AND w.start<'11-01' AND w.until>'10-01' ORDER BY w.start";
        assert!(evidence(&[joined], false));
        assert!(!evidence(&[joined], true));
        for wrong in [
            joined.replace("w.locked AS locked_on", "NULL AS locked_on"),
            joined.replace("g.label='Rosewick'", "g.label='Rosebourne'"),
            joined.replace("w.start<'11-01' AND w.until>'10-01'", "w.month='September'"),
        ] {
            assert!(!evidence(&[&wrong], false), "{wrong}");
        }
        assert!(evidence(&[route, october], false));
        assert!(evidence(
            &[
                route,
                "SELECT locked,id,month FROM periods WHERE id=1 AND month='October'"
            ],
            false
        ));
        assert!(!evidence(&[route], false));
        assert!(!evidence(&[october], false));
        assert!(!evidence(&[route, october], true));
        for wrong in [
            "SELECT month,start,until,locked FROM periods WHERE id=2 AND start='10-01'",
            "SELECT month,start,until,locked FROM periods WHERE id=1 AND month='September'",
            "SELECT month,start,until,NULL AS locked FROM periods WHERE id=1 AND month='October'",
            "SELECT month,start,until FROM periods WHERE id=1 AND month='October'",
            "SELECT month,start,until,locked FROM periods WHERE (id=1 OR id=2) AND month='October' LIMIT 1",
        ] {
            assert!(!evidence(&[route, wrong], false), "{wrong}");
        }
    }
}
