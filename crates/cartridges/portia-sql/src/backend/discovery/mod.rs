//! Canonical multi-dialect schema discovery (`SQLite` + `PostgreSQL` + `MySQL`),
//! populating [`TableSchema`] columns, row counts, outgoing/incoming foreign keys,
//! `CHECK`/`UNIQUE` constraints, triggers, and view definitions alongside normalized
//! `SHOW TABLES` / `DESCRIBE <table>` probe row formatters.

mod postgres_mysql;
mod sqlite;
mod sqlite_view_types;
mod type_norm;

use anyhow::Result;
use crate::schema::ForeignKeyEdge;
use crate::schema::TableSchema;

use crate::backend::{LiveSqlxPool, SqlDialectKind};
use crate::TableName;

#[cfg(test)]
pub(crate) use postgres_mysql::{
    classify_mysql_column_generation, classify_postgres_column_generation,
};
#[cfg(test)]
pub(crate) use type_norm::append_view_schemas;
pub(crate) use type_norm::parse_sqlite_ddl_for_checks;
pub use type_norm::{
    normalize_sea_mysql_type, normalize_sea_postgres_type, normalize_sea_sqlite_type,
    normalize_sql_type_name, CanonicalSqlType,
};

use postgres_mysql::{discover_mysql_schemas, discover_postgres_schemas};
use sqlite::{discover_single_sqlite_schema, discover_sqlite_schemas};

/// Populate incoming [`TableSchema::referenced_by`] edges on every parent table by inverting
/// outgoing [`TableSchema::foreign_keys`] across the discovered catalog under `dialect`.
pub(super) fn populate_incoming_referenced_by(
    schemas: &mut [TableSchema],
    dialect: SqlDialectKind,
) {
    let all_edges: Vec<ForeignKeyEdge> = schemas
        .iter()
        .flat_map(|s| s.foreign_keys.iter().cloned())
        .collect();
    for parent in schemas.iter_mut() {
        let parent_key = TableName::for_dialect(&parent.table_name, dialect);
        let mut incoming: Vec<ForeignKeyEdge> = all_edges
            .iter()
            .filter(|fk| TableName::for_dialect(&fk.parent_table, dialect) == parent_key)
            .cloned()
            .collect();
        incoming.sort();
        incoming.dedup();
        parent.referenced_by = incoming;
    }
}

pub(crate) async fn discover_all_table_schemas(
    pool: &LiveSqlxPool,
    include_counts: bool,
    include_views: bool,
) -> Result<Vec<TableSchema>> {
    match pool {
        LiveSqlxPool::Sqlite(p) => discover_sqlite_schemas(p, include_counts, include_views).await,
        LiveSqlxPool::Postgres(p) => {
            discover_postgres_schemas(p, include_counts, include_views).await
        }
        LiveSqlxPool::MySql(p) => discover_mysql_schemas(p, include_counts, include_views).await,
    }
}

pub(crate) async fn discover_single_table_schema(
    pool: &LiveSqlxPool,
    table_name: &str,
) -> Result<TableSchema> {
    match pool {
        LiveSqlxPool::Sqlite(p) => discover_single_sqlite_schema(p, table_name).await,
        LiveSqlxPool::Postgres(_) | LiveSqlxPool::MySql(_) => {
            let schemas = discover_all_table_schemas(pool, false, true).await?;
            Ok(resolve_discovered_table_schema(schemas, table_name))
        }
    }
}

/// Resolve `table_name` from a discovered schema list, preferring exact-case match before
/// falling back to ASCII case-insensitive lookup (or an empty [`TableSchema`] when absent).
#[must_use]
pub(crate) fn resolve_discovered_table_schema(
    schemas: Vec<TableSchema>,
    table_name: &str,
) -> TableSchema {
    if let Some(idx) = schemas.iter().position(|s| s.table_name == table_name) {
        return schemas.into_iter().nth(idx).expect("checked index");
    }
    schemas
        .into_iter()
        .find(|s| s.table_name.eq_ignore_ascii_case(table_name))
        .unwrap_or_else(|| TableSchema::new(table_name, Vec::new()))
}

#[must_use]
pub fn format_show_tables_rows(
    schemas: &[TableSchema],
) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
    let mut names: Vec<String> = schemas.iter().map(|s| s.table_name.clone()).collect();
    names.sort();
    let rows = names
        .into_iter()
        .map(|n| vec![serde_json::Value::String(n)])
        .collect();
    (vec!["table_name".to_string()], rows)
}

#[must_use]
pub fn format_describe_table_rows(
    schema: &TableSchema,
) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
    let rows = schema
        .columns
        .iter()
        .map(|col| {
            vec![
                serde_json::Value::from(col.cid),
                serde_json::Value::String(col.name.clone()),
                serde_json::Value::String(col.col_type.as_str().to_string()),
                serde_json::Value::from(i64::from(col.notnull())),
                serde_json::Value::from(i64::from(col.is_primary_key())),
                serde_json::Value::from(i64::from(col.is_omittable_in_insert())),
            ]
        })
        .collect();
    (
        vec![
            "cid".into(),
            "name".into(),
            "type".into(),
            "notnull".into(),
            "pk".into(),
            "has_default".into(),
        ],
        rows,
    )
}

#[cfg(test)]
mod tests {
    use super::resolve_discovered_table_schema;
    use crate::schema::{normalize_sql_type_name, ColumnConstraint, ColumnSchema, TableSchema};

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
