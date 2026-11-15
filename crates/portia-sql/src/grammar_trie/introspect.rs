//! SQLite `PRAGMA table_info` schema introspection and multi-DB catalog discovery over
//! [`SqlxMultiDbBackend`], plus opt-in decoy-column classifier re-export.

use portia_core::{normalize_sql_type_name, ColumnConstraint, ColumnSchema, TableSchema};
use sqlx::Row;

use crate::backend::{LiveSqlxPool, SqlxMultiDbBackend};
use crate::engine::EngineError;

/// Return `true` if `name` matches an opt-in synthetic benchmark decoy column (`legacy_*`, `old_*`, `archive_*`, etc.).
#[inline]
pub fn is_quarantined_grammar_trie_decoy_column(name: &str) -> bool {
    portia_core::domain::is_quarantined_decoy_column_name(name)
}

fn resolve_discovered_table_schema(schemas: Vec<TableSchema>, table_name: &str) -> TableSchema {
    if let Some(idx) = schemas.iter().position(|s| s.table_name == table_name) {
        return schemas.into_iter().nth(idx).expect("checked index");
    }
    schemas
        .into_iter()
        .find(|s| s.table_name.eq_ignore_ascii_case(table_name))
        .unwrap_or_else(|| TableSchema::new(table_name, Vec::new()))
}

/// Inspect a single table's [`TableSchema`] from a [`SqlxMultiDbBackend`].
///
/// On SQLite, queries `PRAGMA table_info(...)` directly so exact declared column types (including
/// empty `""` on untyped columns and `COLLATE ...` clauses) are preserved verbatim. On PostgreSQL
/// and MySQL, resolves the table from `discover_schemas_metadata()`, preferring an exact case match
/// before falling back to ASCII case-insensitive lookup.
pub fn inspect_table_schema(
    db: &SqlxMultiDbBackend,
    table_name: &str,
) -> Result<TableSchema, EngineError> {
    match db.pool() {
        LiveSqlxPool::Sqlite(pool) => {
            let escaped = table_name.replace('"', "\"\"");
            let pragma_sql = format!("PRAGMA table_info(\"{escaped}\");");
            let rows = db.runtime.block_on(sqlx::query(&pragma_sql).fetch_all(pool))?;
            let mut cols = Vec::with_capacity(rows.len());
            for row in rows {
                let cid: i64 = row.try_get(0)?;
                let name: String = row.try_get(1)?;
                let col_type: String = row.try_get(2)?;
                let notnull = row.try_get::<i64, _>(3).unwrap_or(0) != 0;
                let is_primary_key = row.try_get::<i64, _>(5).unwrap_or(0) > 0;
                cols.push(ColumnSchema::with_cid(
                    cid,
                    name,
                    normalize_sql_type_name(&col_type),
                    ColumnConstraint::from_pk_and_notnull(is_primary_key, notnull),
                ));
            }
            Ok(TableSchema::new(table_name, cols))
        }
        LiveSqlxPool::Postgres(_) | LiveSqlxPool::MySql(_) => {
            let schemas = db.discover_schemas_metadata()?;
            Ok(resolve_discovered_table_schema(schemas, table_name))
        }
    }
}

/// Inspect all non-system tables and valid user views in `db`.
pub fn inspect_all_table_schemas(db: &SqlxMultiDbBackend) -> Result<Vec<TableSchema>, EngineError> {
    match db.pool() {
        LiveSqlxPool::Sqlite(pool) => {
            let entries: Vec<(String, String)> = db.runtime.block_on(
                sqlx::query_as(
                    "SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name;",
                )
                .fetch_all(pool),
            )?;
            let mut schemas = Vec::with_capacity(entries.len());
            for (name, kind) in entries {
                if kind.eq_ignore_ascii_case("view") {
                    if let Ok(sc) = inspect_table_schema(db, &name) {
                        if !sc.columns.is_empty() {
                            schemas.push(sc);
                        }
                    }
                } else {
                    schemas.push(inspect_table_schema(db, &name)?);
                }
            }
            Ok(schemas)
        }
        LiveSqlxPool::Postgres(_) | LiveSqlxPool::MySql(_) => Ok(db.discover_schemas_metadata()?),
    }
}

#[cfg(test)]
mod tests {
    use super::resolve_discovered_table_schema;
    use portia_core::{normalize_sql_type_name, ColumnConstraint, ColumnSchema, TableSchema};

    #[test]
    fn resolve_discovered_table_schema_prefers_exact_case_over_case_insensitive_collision() {
        let schemas = vec![
            TableSchema::new(
                "Items",
                vec![ColumnSchema::new(
                    "upper_id",
                    normalize_sql_type_name("INTEGER"),
                    ColumnConstraint::PrimaryKey,
                )],
            ),
            TableSchema::new(
                "items",
                vec![ColumnSchema::new(
                    "lower_id",
                    normalize_sql_type_name("INTEGER"),
                    ColumnConstraint::PrimaryKey,
                )],
            ),
        ];

        let lower = resolve_discovered_table_schema(schemas.clone(), "items");
        assert_eq!(lower.table_name, "items");
        assert_eq!(lower.columns[0].name, "lower_id");

        let upper = resolve_discovered_table_schema(schemas.clone(), "Items");
        assert_eq!(upper.table_name, "Items");
        assert_eq!(upper.columns[0].name, "upper_id");

        let fallback = resolve_discovered_table_schema(schemas, "ITEMS");
        assert_eq!(fallback.table_name, "Items");
    }
}
