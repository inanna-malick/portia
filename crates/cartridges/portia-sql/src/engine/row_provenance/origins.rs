//! Retrieve physical result-column names from the database's compiled query.
use crate::{EngineError, LiveSqlxPool, SqlxMultiDbBackend};
use libsqlite3_sys as sqlite;
use std::ffi::{CStr, CString};

struct StmtGuard(*mut sqlite::sqlite3_stmt);

impl Drop for StmtGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was initialized by `sqlite3_prepare_v2` on a locked connection
            // handle and is finalized at most once on drop.
            unsafe {
                sqlite::sqlite3_finalize(self.0);
            }
        }
    }
}

/// Return the physical target-column origin at each output position of a read.
pub fn projected_origins(
    db: &SqlxMultiDbBackend,
    sql: &str,
    table: &str,
) -> Result<Vec<Option<String>>, EngineError> {
    let pool = match db.pool() {
        LiveSqlxPool::Sqlite(pool) => pool,
        LiveSqlxPool::Postgres(pool) => {
            use sqlx::{postgres::types::Oid, Executor, Statement};
            return db.block_on(async {
                let mut conn = pool.acquire().await?;
                let statement = conn.prepare(sql).await?;
                let fields: Vec<(Oid, i16, String)> = sqlx::query_as(
                    "SELECT c.oid, a.attnum, a.attname::text
                     FROM pg_catalog.pg_class c
                     JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                     JOIN pg_catalog.pg_attribute a ON a.attrelid = c.oid
                     WHERE n.nspname = current_schema() AND c.relname::text = $1
                       AND c.relkind IN ('r', 'p') AND a.attnum > 0 AND NOT a.attisdropped",
                ).bind(table).fetch_all(&mut *conn).await?;
                let names: std::collections::HashMap<_, _> = fields.into_iter()
                    .map(|(oid, num, name)| ((oid, num), name)).collect();
                Ok(statement.columns().iter().map(|column| {
                    names.get(&(column.relation_id()?, column.relation_attribute_no()?)).cloned()
                }).collect())
            });
        }
        LiveSqlxPool::MySql(_) => return Err(EngineError::Backend(
            "physical projection metadata unavailable for MySQL".into(),
        )),
    };
    let sql = CString::new(sql).map_err(|e| EngineError::Backend(e.to_string()))?;
    db.runtime.block_on(async {
        let mut conn = pool.acquire().await?;
        let mut handle = conn.lock_handle().await?;
        let raw = handle.as_raw_handle().as_ptr();
        let mut raw_stmt = std::ptr::null_mut();
        // SAFETY: lock_handle grants exclusive access. sql is NUL-terminated and
        // lives throughout preparation. SQLite owns the metadata strings until
        // statement finalization (`StmtGuard` Drop). We copy them before finalizing and never step SQL.
        unsafe {
            let rc = sqlite::sqlite3_prepare_v2(
                raw,
                sql.as_ptr(),
                -1,
                &mut raw_stmt,
                std::ptr::null_mut(),
            );
            let stmt = StmtGuard(raw_stmt);
            if rc != sqlite::SQLITE_OK {
                return Err(EngineError::Backend(
                    CStr::from_ptr(sqlite::sqlite3_errmsg(raw))
                        .to_string_lossy()
                        .into_owned(),
                ));
            }
            let origins = (0..sqlite::sqlite3_column_count(stmt.0))
                .map(|i| {
                    let table_name = sqlite::sqlite3_column_table_name(stmt.0, i);
                    let origin = sqlite::sqlite3_column_origin_name(stmt.0, i);
                    let db_name = sqlite::sqlite3_column_database_name(stmt.0, i);
                    if origin.is_null()
                        || table_name.is_null()
                        || db_name.is_null()
                        || CStr::from_ptr(db_name).to_bytes() != b"main"
                        || !CStr::from_ptr(table_name)
                            .to_bytes()
                            .eq_ignore_ascii_case(table.as_bytes())
                    {
                        None
                    } else {
                        Some(
                            CStr::from_ptr(origin)
                                .to_string_lossy()
                                .to_ascii_lowercase(),
                        )
                    }
                })
                .collect();
            drop(stmt);
            Ok(origins)
        }
    })
}

/// Resolve a server read through catalog view definitions in the active schema.
/// For an empty result, a target must supply a projected column. A missing
/// definition or unsupported view expression supplies no verification evidence.
pub(crate) fn server_read_base_tables(
    read: &crate::BoundReadQuery,
    schemas: &[crate::TableSchema],
    dialect: crate::SqlDialectKind,
    active_schema: &str,
    require_projection: bool,
) -> std::collections::BTreeSet<String> {
    use crate::{bind_sql_for_dialect, BoundSqlStatement, TableName};
    use std::collections::{BTreeMap, BTreeSet};

    let catalog: BTreeMap<_, _> = schemas.iter().map(|s| (s.table_name.as_str(), s)).collect();
    let mut frontier: Vec<(TableName, Option<String>)> = if require_projection {
        read.projected_origins.iter().flatten().cloned().collect()
    } else {
        read.referenced_tables.iter().map(|t| (t.clone(), None)).collect()
    };
    let mut visited = BTreeSet::new();
    let mut base = BTreeSet::new();
    let mut views = BTreeMap::new();
    while let Some((table, column)) = frontier.pop() {
        if !visited.insert((table.clone(), column.clone())) { continue; }
        let Some(schema) = catalog.get(table.as_str()) else { continue };
        if schema.relation_kind == crate::schema::RelationKind::BaseTable {
            base.insert(schema.table_name.clone());
            continue;
        }
        let definition = views.entry(schema.table_name.as_str()).or_insert_with(|| {
            let sql = schema.view_definition.as_deref()?;
            let BoundSqlStatement::Read(view) = bind_sql_for_dialect(sql, dialect, Some(schemas)).ok()? else { return None };
            // An identically named table in a different database cannot verify our target.
            view.referenced_qualified_tables.iter().all(|r| r.schema.as_deref().is_none_or(|s| s == active_schema))
                .then_some(view)
        });
        let Some(view) = definition else { continue };
        if let Some(name) = column {
            if let Some(index) = schema.columns.iter().position(|col| match dialect {
                crate::SqlDialectKind::Postgres => col.name == name,
                crate::SqlDialectKind::MySql | crate::SqlDialectKind::Sqlite => col.name.eq_ignore_ascii_case(&name),
            }) {
                if let Some(origins) = view.projected_origins.get(index) {
                    frontier.extend(origins.iter().cloned());
                }
            }
        } else {
            frontier.extend(view.referenced_tables.iter().map(|t| (t.clone(), None)));
        }
    }
    base
}

/// Extend a reference SELECT in its original scope, preserving predicates, joins,
/// ordering and limits, using ANSI double-quoted identifiers.
pub fn with_context_columns(
    db: &SqlxMultiDbBackend,
    sql: &str,
    table: Option<&str>,
    names: &[&str],
) -> Option<String> {
    use sqlparser::ast::{
        Expr, GroupByExpr, Ident, SelectItem, SetExpr, Statement, TableFactor,
    };
    use sqlparser::parser::Parser;
    let mut statements = Parser::parse_sql(db.dialect().sqlparser_dialect(), sql).ok()?;
    let [Statement::Query(query)] = statements.as_mut_slice() else {
        return None;
    };
    let SetExpr::Select(select) = query.body.as_mut() else {
        return None;
    };
    if select.distinct.is_some()
        || !matches!(&select.group_by, GroupByExpr::Expressions(g, _) if g.is_empty())
    {
        return None;
    }
    let qualifier = if let Some(table) = table {
        if query.with.as_ref().is_some_and(|w| {
            w.cte_tables
                .iter()
                .any(|cte| cte.alias.name.value.eq_ignore_ascii_case(table))
        }) {
            return None;
        }
        let mut bindings = select
            .from
            .iter()
            .flat_map(|from| {
                std::iter::once(&from.relation).chain(from.joins.iter().map(|j| &j.relation))
            })
            .filter_map(|factor| match factor {
                TableFactor::Table { name, alias, .. } => {
                    let physical = name.0.last()?;
                    physical
                        .value
                        .eq_ignore_ascii_case(table)
                        .then(|| alias.as_ref().map_or(physical, |a| &a.name).clone())
                }
                _ => None,
            });
        let only = bindings.next()?;
        if bindings.next().is_some() {
            return None;
        }
        Some(only)
    } else {
        None
    };
    select.projection.extend(names.iter().map(|name| {
        let column = Ident::with_quote('"', *name);
        SelectItem::UnnamedExpr(match &qualifier {
            Some(alias) => Expr::CompoundIdentifier(vec![alias.clone(), column]),
            None => Expr::Identifier(column),
        })
    }));
    Some(query.to_string())
}

/// A computed, explicitly labelled output may supply extra context if the
/// expression reads row data. SQLite reports direct aliases through projected_origins.
pub fn computed_context_column(db: &SqlxMultiDbBackend, sql: &str, label: &str) -> bool {
    use sqlparser::ast::{visit_expressions, Expr, SelectItem, SetExpr, Statement};
    use sqlparser::parser::Parser;
    use std::ops::ControlFlow;
    let Ok(statements) = Parser::parse_sql(db.dialect().sqlparser_dialect(), sql) else {
        return false;
    };
    let [Statement::Query(query)] = statements.as_slice() else {
        return false;
    };
    let SetExpr::Select(select) = query.body.as_ref() else {
        return false;
    };
    select.projection.iter().any(|item| {
        let (expr, name) = match item {
            SelectItem::ExprWithAlias { expr, alias } => (expr, alias.value.clone()),
            SelectItem::UnnamedExpr(expr) => (expr, expr.to_string()),
            _ => return false,
        };
        name.eq_ignore_ascii_case(label)
            && !matches!(expr, Expr::Identifier(_) | Expr::CompoundIdentifier(_))
            && visit_expressions(expr, |part| {
                if matches!(part, Expr::Identifier(_) | Expr::CompoundIdentifier(_)) {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .is_break()
    })
}

/// Return true if `sql` directly projects a declared column of a referenced [`RelationKind::View`]
/// under output column name `label` (needed because SQLite's `sqlite3_column_origin_name` returns
/// `NULL` for aggregate/expression columns defined inside a `CREATE VIEW`).
pub fn declared_view_projection_column(
    db: &SqlxMultiDbBackend,
    schemas: &[crate::schema::TableSchema],
    sql: &str,
    label: &str,
) -> bool {
    use crate::schema::{RelationKind, TableSchema};
    use sqlparser::ast::{Expr, ObjectName, SelectItem, SetExpr, Statement, TableFactor};
    use sqlparser::parser::Parser;

    let Ok(statements) = Parser::parse_sql(db.dialect().sqlparser_dialect(), sql) else {
        return false;
    };
    let [Statement::Query(query)] = statements.as_slice() else {
        return false;
    };
    let SetExpr::Select(select) = query.body.as_ref() else {
        return false;
    };

    let shadows_cte = |ident: &str| {
        query.with.as_ref().is_some_and(|w| {
            w.cte_tables
                .iter()
                .any(|cte| cte.alias.name.value.eq_ignore_ascii_case(ident))
        })
    };

    let mut ref_views: Vec<(String, &TableSchema)> = Vec::new();
    let mut collect_factor = |factor: &TableFactor| {
        if let TableFactor::Table { name, alias, .. } = factor {
            if let Some(t_ident) = name.0.last() {
                if name.0.len() == 1 && shadows_cte(&t_ident.value) {
                    return;
                }
                if let Some(vs) = schemas.iter().find(|s| {
                    s.relation_kind == RelationKind::View
                        && s.table_name.eq_ignore_ascii_case(&t_ident.value)
                }) {
                    ref_views.push((vs.table_name.clone(), vs));
                    if let Some(al) = alias {
                        ref_views.push((al.name.value.clone(), vs));
                    }
                }
            }
        }
    };
    for twj in &select.from {
        collect_factor(&twj.relation);
        for join in &twj.joins {
            collect_factor(&join.relation);
        }
    }
    if ref_views.is_empty() {
        return false;
    }

    let has_col = |vs: &TableSchema, col: &str| {
        vs.columns.iter().any(|c| c.name.eq_ignore_ascii_case(col))
    };
    let match_qualifier = |qual: &str, col: &str| {
        ref_views
            .iter()
            .any(|(q, vs)| q.eq_ignore_ascii_case(qual) && has_col(vs, col))
    };

    select.projection.iter().any(|item| match item {
        SelectItem::Wildcard(_) => ref_views.iter().any(|(_, vs)| has_col(vs, label)),
        SelectItem::QualifiedWildcard(ObjectName(parts), _) => {
            parts.last().is_some_and(|q| match_qualifier(&q.value, label))
        }
        SelectItem::UnnamedExpr(expr) => match expr {
            Expr::Identifier(id) => {
                id.value.eq_ignore_ascii_case(label)
                    && ref_views.iter().any(|(_, vs)| has_col(vs, &id.value))
            }
            Expr::CompoundIdentifier(parts) if parts.len() == 2 => {
                parts[1].value.eq_ignore_ascii_case(label)
                    && match_qualifier(&parts[0].value, &parts[1].value)
            }
            _ => false,
        },
        SelectItem::ExprWithAlias { expr, alias } if alias.value.eq_ignore_ascii_case(label) => {
            match expr {
                Expr::Identifier(id) => ref_views.iter().any(|(_, vs)| has_col(vs, &id.value)),
                Expr::CompoundIdentifier(parts) if parts.len() == 2 => {
                    match_qualifier(&parts[0].value, &parts[1].value)
                }
                _ => false,
            }
        }
        SelectItem::ExprWithAlias { .. } => false,
    })
}
