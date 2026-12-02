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
        if let Expr::IsNull(operand) = expr {
            if let Some(name) = column(operand, qualifier) { values.insert(name.to_ascii_lowercase(), "NULL".into()); }
        }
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
            if page.rows_truncated {
                continue;
            }
            let Some(q) = parse(sql) else { continue };
            let Some(s) = select(&q) else { continue };
            let [from] = s.from.as_slice() else { continue };
            if q.with.is_some() || !row_projection(s) {
                continue;
            }
            // A key may reach this table through a public label lookup. Keep that
            // query intact so a change of label or membership replays on each mutant.
            let mut sources = std::iter::once(&from.relation)
                .chain(from.joins.iter().map(|join| &join.relation))
                .filter_map(base_table)
                .filter(|(name, _)| name.eq_ignore_ascii_case(self.name));
            let Some((_, alias)) = sources.next() else { continue };
            if sources.next().is_some() {
                continue;
            }
            let origins = portia_sql::projected_origins(db, sql, self.name)?;
            let labels = &page.relation.columns;
            let mut available = BTreeMap::new();
            // An unqualified predicate on a joined row may constrain another
            // table. Only direct physical projections supply keys in that case.
            if from.joins.is_empty() {
                if let Some(predicate) = &s.selection {
                    equalities(predicate, &alias.name.value, &mut available);
                }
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

/// Lift a literal child FK to the singleton PK previously read by the agent. SQLite
/// authenticates both column origins. Replaying this expression follows a rekeyed
/// parent through the same lookup on every counterfactual.
pub(in crate::procedural_sql::oracle::grading) fn key_substitutions(
    db: &SqlxMultiDbBackend,
    prior: Reads<'_>,
    sql: &str,
) -> Result<Vec<String>> {
    let Some(q) = parse(sql) else {
        return Ok(Vec::new());
    };
    let Some(s) = select(&q) else {
        return Ok(Vec::new());
    };
    let Some(predicate) = s.selection.as_ref() else {
        return Ok(Vec::new());
    };
    let schemas = db.discover_schemas_metadata()?;
    let mut candidates = BTreeSet::new();
    for source in s
        .from
        .iter()
        .flat_map(|f| std::iter::once(&f.relation).chain(f.joins.iter().map(|j| &j.relation)))
    {
        let Some((table, alias)) = base_table(source) else {
            continue;
        };
        let Some(schema) = schemas
            .iter()
            .find(|s| s.table_name.eq_ignore_ascii_case(table))
        else {
            continue;
        };
        let mut literals = BTreeMap::new();
        equalities(predicate, &alias.name.value, &mut literals);
        for edge in &schema.foreign_keys {
            let Some(literal) = literals.get(&edge.child_fk_column.to_ascii_lowercase()) else {
                continue;
            };
            for &(lookup, page) in prior {
                let [row] = page.relation.rows.as_slice() else {
                    continue;
                };
                if page.rows_truncated {
                    continue;
                }
                let Some(lookup_query) = parse(lookup) else {
                    continue;
                };
                let Some(parent) = select(&lookup_query) else {
                    continue;
                };
                let [from] = parent.from.as_slice() else {
                    continue;
                };
                if !from.joins.is_empty()
                    || !base_table(&from.relation)
                        .is_some_and(|(name, _)| name.eq_ignore_ascii_case(&edge.parent_table))
                    || !row_projection(parent)
                {
                    continue;
                }
                let origins = portia_sql::projected_origins(db, lookup, &edge.parent_table)?;
                for (ordinal, (origin, cell)) in origins.iter().zip(row).enumerate() {
                    if !origin
                        .as_ref()
                        .is_some_and(|name| name.eq_ignore_ascii_case(&edge.parent_pk_column))
                    {
                        continue;
                    }
                    let value = match cell {
                        portia_sql::SqlScalar::Int(i) => i.to_string(),
                        portia_sql::SqlScalar::Text(s) => crate::procedural_sql::schema::sql_str(s),
                        _ => continue,
                    };
                    if &value != literal {
                        continue;
                    }
                    if !query_sqlite_relation(db, lookup)
                        .is_ok_and(|now| physically_equal(&now, &page.relation, true))
                    {
                        continue;
                    }
                    let cells = (0..row.len())
                        .map(|i| format!("key_cell_{i}"))
                        .collect::<Vec<_>>()
                        .join(",");
                    let key = format!("WITH key_receipt({cells}) AS ({lookup_query}) SELECT MAX(key_cell_{ordinal}) FROM key_receipt HAVING COUNT(*)=1");
                    let Some(key) = parse(&key) else { continue };
                    let mut rebound = q.clone();
                    let SetExpr::Select(s) = rebound.body.as_mut() else {
                        continue;
                    };
                    if let Some(where_) = &mut s.selection {
                        if substitute_equality(
                            where_,
                            &alias.name.value,
                            &edge.child_fk_column,
                            literal,
                            &key,
                        ) == 1
                        {
                            candidates.insert(rebound.to_string());
                        }
                    }
                }
            }
        }
    }
    Ok(candidates.into_iter().collect())
}

fn substitute_equality(
    expr: &mut Expr,
    alias: &str,
    field: &str,
    literal: &str,
    key: &Query,
) -> usize {
    match expr {
        Expr::Nested(inner) => substitute_equality(inner, alias, field, literal, key),
        Expr::BinaryOp {
            left,
            op: BinaryOperator::And,
            right,
        } => {
            substitute_equality(left, alias, field, literal, key)
                + substitute_equality(right, alias, field, literal, key)
        }
        Expr::BinaryOp {
            left,
            op: BinaryOperator::Eq,
            right,
        } => {
            let is_key = |e| column(e, alias).is_some_and(|name| name.eq_ignore_ascii_case(field));
            if is_key(left) && right.to_string() == literal {
                **right = Expr::Subquery(Box::new(key.clone()));
                1
            } else if is_key(right) && left.to_string() == literal {
                **left = Expr::Subquery(Box::new(key.clone()));
                1
            } else {
                0
            }
        }
        _ => 0,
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
            // Join only the complete, authenticated relations seen in the trace.
            if let Ok(relation) = query_sqlite_relation(db, &sql) {
                joined.push((
                        sql,
                        WireVisiblePage {
                            null_elimination: Default::default(),
                            relation,
                            rows_truncated: false,
                        },
                    ));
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
    fn label_scoped_pages_prove_joined_and_filtered_facts_only_for_visible_columns() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup("CREATE TABLE bays(id INTEGER PRIMARY KEY, name TEXT UNIQUE);
            CREATE TABLE receipts(id INTEGER PRIMARY KEY, bay INTEGER REFERENCES bays(id));
            CREATE TABLE moves(id INTEGER PRIMARY KEY, bay INTEGER REFERENCES bays(id), receipt INTEGER);
            INSERT INTO bays VALUES(1,'Oak'),(2,'Ash');
            INSERT INTO receipts VALUES(11,1),(12,1),(21,2);
            INSERT INTO moves VALUES(100,1,12),(200,2,21);").unwrap();
        let mut turn = CausalTurn::new(ArcTemplate::GovernedRemediation, StoryBeat::Resolution,
            ResolutionLocus::DbSettled);
        turn.mutants.push(PredicateMutant {
            kind: PredicateBoundary::MissingLineage,
            sql: "UPDATE moves SET receipt=11 WHERE id=100; INSERT INTO receipts VALUES(13,1);".into(),
        });
        let page = |sql| WireVisiblePage {
            null_elimination: Default::default(),
            relation: query_sqlite_relation(&db, sql).unwrap(), rows_truncated: false,
        };
        let receipts = "SELECT r.id,r.bay FROM receipts r JOIN bays b ON r.bay=b.id WHERE b.name='Oak'";
        let movements = "SELECT m.receipt,m.bay FROM moves m JOIN bays b ON m.bay=b.id WHERE b.name='Oak'";
        let fact = "SELECT r.id,m.receipt FROM receipts r JOIN moves m ON r.bay=m.bay WHERE r.bay=1";
        let prove = |reads: Reads<'_>, wanted| observed_relation(&db, &turn, reads, wanted).unwrap();
        assert!(prove(&[(receipts, &page(receipts)), (movements, &page(movements))], fact));
        let missing = "SELECT r.id,r.bay FROM receipts r JOIN bays b ON r.bay=b.id WHERE b.name='Oak' AND r.id=11";
        assert!(!prove(&[(missing, &page(missing)), (movements, &page(movements))], fact));
        let clipped = WireVisiblePage { rows_truncated: true, ..page(receipts) };
        assert!(!prove(&[(receipts, &clipped), (movements, &page(movements))], fact));
        let subset = "SELECT r.id,r.bay FROM receipts r JOIN bays b ON r.bay=b.id WHERE b.name='Oak' AND r.id=12";
        assert!(prove(&[(receipts, &page(receipts))], subset));
        let hidden = "SELECT r.bay FROM receipts r JOIN bays b ON r.bay=b.id WHERE b.name='Oak'";
        assert!(!prove(&[(hidden, &page(hidden))], subset));
    }

    #[test]
    fn parent_key_substitution_keeps_the_disclosed_identity_after_rekeying() {
        let db = SqlxMultiDbBackend::open(portia_sql::DbTarget::SqliteMemory).unwrap();
        db.execute_raw_setup("CREATE TABLE teams(id INTEGER PRIMARY KEY, name TEXT);
                CREATE TABLE endpoints(pk INTEGER PRIMARY KEY, team INTEGER REFERENCES teams(id) ON UPDATE CASCADE, active INTEGER);
                INSERT INTO teams VALUES(1,'Blue'),(2,'Gold');
                INSERT INTO endpoints VALUES(10,1,1),(11,1,0),(12,2,1);").unwrap();
        let mut turn = CausalTurn::new(
            ArcTemplate::GovernedRemediation,
            StoryBeat::Complication,
            ResolutionLocus::DbSettled,
        );
        turn.mutants.push(PredicateMutant {
            kind: PredicateBoundary::MissingLineage,
            sql: "UPDATE teams SET id=8 WHERE name='Blue'".into(),
        });
        let lookup = "SELECT id AS team_key FROM teams WHERE name='Blue'";
        let child = "SELECT pk,active FROM endpoints WHERE team=1 ORDER BY pk";
        let reference = "SELECT pk,active FROM endpoints JOIN teams ON teams.id=endpoints.team WHERE teams.name='Blue' ORDER BY pk";
        let page = |sql| WireVisiblePage {
            null_elimination: Default::default(),
            relation: query_sqlite_relation(&db, sql).unwrap(),
            rows_truncated: false,
        };
        let lookup_page = page(lookup);
        let child_page = page(child);
        let observed = |reads: Reads<'_>| observed_relation(&db, &turn, reads, reference).unwrap();
        assert!(observed(&[(lookup, &lookup_page), (child, &child_page)]));
        assert!(!observed(&[(child, &child_page)]));
        let wrong = "SELECT id FROM teams WHERE name='Gold'";
        assert!(!observed(&[(wrong, &page(wrong)), (child, &child_page)]));
        let hidden = WireVisiblePage {
            rows_truncated: true,
            ..lookup_page
        };
        assert!(!observed(&[(lookup, &hidden), (child, &child_page)]));
    }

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
                    null_elimination: Default::default(),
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
