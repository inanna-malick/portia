//! Thin schema-validation entrypoints delegating 100% to [`crate::bound_sql::bind_sql_for_dialect`].

use portia_core::TableSchema;

use crate::backend::SqlDialectKind;
use crate::bound_sql::bind_sql_for_dialect;

/// Validate a completed SQL statement against `schemas` under `dialect` (`Sqlite`, `Postgres`, or `MySql`)
/// via the single-pass [`bind_sql_for_dialect`] binder.
#[inline]
pub fn validate_completed_sql_against_schemas_for_dialect(
    dialect: SqlDialectKind,
    sql: &str,
    schemas: &[TableSchema],
) -> Result<(), String> {
    bind_sql_for_dialect(sql, dialect, Some(schemas))
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// Validate a completed SQL statement against `schemas` under [`SqlDialectKind::Sqlite`].
#[inline]
pub fn validate_completed_sql_against_schemas(
    sql: &str,
    schemas: &[TableSchema],
) -> Result<(), String> {
    validate_completed_sql_against_schemas_for_dialect(SqlDialectKind::Sqlite, sql, schemas)
}
