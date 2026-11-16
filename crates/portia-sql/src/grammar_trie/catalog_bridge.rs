//! Thin delegation doorways onto canonical [`SqlxMultiDbBackend`] catalog discovery and
//! single-pass [`bind_sql_for_dialect`] schema validation (`0` duplicate `PRAGMA` queries).

use portia_core::TableSchema;

use crate::backend::{SqlDialectKind, SqlxMultiDbBackend};
use crate::bound_sql::bind_sql_for_dialect;
use crate::engine::EngineError;

/// Return `true` if `name` matches an opt-in synthetic benchmark decoy column (`legacy_*`, `old_*`, `archive_*`, etc.).
#[inline]
#[must_use]
pub fn is_quarantined_grammar_trie_decoy_column(name: &str) -> bool {
    portia_core::domain::is_quarantined_decoy_column_name(name)
}

/// Inspect a single table or view's [`TableSchema`] from `db` via canonical discovery.
#[inline]
pub fn inspect_table_schema(
    db: &SqlxMultiDbBackend,
    table_name: &str,
) -> Result<TableSchema, EngineError> {
    Ok(db.discover_table_schema(table_name)?)
}

/// Inspect all non-system tables and valid user views in `db` via canonical discovery.
#[inline]
pub fn inspect_all_table_schemas(db: &SqlxMultiDbBackend) -> Result<Vec<TableSchema>, EngineError> {
    Ok(db.discover_schemas_metadata()?)
}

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
