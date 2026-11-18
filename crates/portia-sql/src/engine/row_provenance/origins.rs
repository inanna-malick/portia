//! Retrieve physical result-column names from SQLite's own compiled query, including
//! columns renamed by nested CTEs, joins and derived tables.
use crate::{EngineError, LiveSqlxPool, SqlxMultiDbBackend};
use libsqlite3_sys as sqlite;
use std::ffi::{CStr, CString};

/// Return the physical target-column origin at each output position of a SQLite read.
pub fn projected_origins(
    db: &SqlxMultiDbBackend,
    sql: &str,
    table: &str,
) -> Result<Vec<Option<String>>, EngineError> {
    let LiveSqlxPool::Sqlite(pool) = db.pool() else {
        return Err(EngineError::Backend(
            "SQLite projection metadata required".into(),
        ));
    };
    let sql = CString::new(sql).map_err(|e| EngineError::Backend(e.to_string()))?;
    db.runtime.block_on(async {
        let mut conn = pool.acquire().await?;
        let mut handle = conn.lock_handle().await?;
        let raw = handle.as_raw_handle().as_ptr();
        let mut stmt = std::ptr::null_mut();
        // SAFETY: lock_handle grants exclusive access. sql is NUL-terminated and
        // lives throughout preparation. SQLite owns the metadata strings until
        // statement finalization. We copy them before finalizing and never step SQL.
        unsafe {
            if sqlite::sqlite3_prepare_v2(raw, sql.as_ptr(), -1, &mut stmt, std::ptr::null_mut())
                != sqlite::SQLITE_OK
            {
                return Err(EngineError::Backend(
                    CStr::from_ptr(sqlite::sqlite3_errmsg(raw))
                        .to_string_lossy()
                        .into_owned(),
                ));
            }
            let origins = (0..sqlite::sqlite3_column_count(stmt))
                .map(|i| {
                    let table_name = sqlite::sqlite3_column_table_name(stmt, i);
                    let origin = sqlite::sqlite3_column_origin_name(stmt, i);
                    let db_name = sqlite::sqlite3_column_database_name(stmt, i);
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
            sqlite::sqlite3_finalize(stmt);
            Ok(origins)
        }
    })
}

/// Extend a reference SELECT in its original scope, preserving predicates, joins,
/// ordering and limits. Backtick-quoted unknown identifiers fail in SQLite.
pub fn with_context_columns(
    db: &SqlxMultiDbBackend,
    sql: &str,
    table: Option<&str>,
    names: &[&str],
) -> Option<String> {
    use sqlparser::ast::{Expr, Ident, SelectItem, SetExpr, Statement, TableFactor};
    use sqlparser::parser::Parser;
    let mut statements = Parser::parse_sql(db.dialect().sqlparser_dialect(), sql).ok()?;
    let [Statement::Query(query)] = statements.as_mut_slice() else {
        return None;
    };
    let SetExpr::Select(select) = query.body.as_mut() else {
        return None;
    };
    let qualifier = if let Some(table) = table {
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
        let column = Ident::with_quote('`', *name);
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
