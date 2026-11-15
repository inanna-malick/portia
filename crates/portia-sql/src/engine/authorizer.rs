//! `SqlxMultiDbBackend`-backed SQLite user-table catalog helper and VDBE `EXPLAIN` read-table
//! provenance verifier (zero C authorizer callbacks).

use std::collections::BTreeSet;

use crate::backend::{SqlDialectKind, SqlxMultiDbBackend};

use super::query_ast::{
    parse_normalized_probe_command, parse_read_or_probe_tables, NormalizedProbeCommand,
};
use super::types::EngineError;

/// Default busy-wait timeout (`5,000 ms`) applied across all live, read-only, and shadow SQLite handles.
pub const DEFAULT_SQLITE_BUSY_TIMEOUT_MS: u64 = 5_000;

/// List all non-system user base tables in `db` ordered by table name.
pub fn list_sqlite_user_tables(db: &SqlxMultiDbBackend) -> Result<Vec<String>, EngineError> {
    if db.dialect() == SqlDialectKind::Sqlite {
        let entries = db.sqlite_table_ddl_entries()?;
        Ok(entries.into_iter().map(|(name, _)| name).collect())
    } else {
        let schemas = db.discover_schemas_metadata()?;
        Ok(schemas.into_iter().map(|s| s.table_name).collect())
    }
}

/// Extract every physical user table actually read by `sql` on `db`.
///
/// Validates `sql` via [`parse_read_or_probe_tables`] (rejecting DML, multi-statement SQL, and raw
/// `PRAGMA`s), handles normalized `SHOW TABLES;` / `DESCRIBE <table>;` probes against the live
/// catalog, and on SQLite compiles `EXPLAIN <sql>` inside a `query_only = ON` rolled-back
/// transaction to map VDBE `OpenRead` rootpages through `sqlite_master` (`rootpage -> tbl_name`).
/// Unused CTEs and CTEs shadowing physical table names are resolved by SQLite's own compiler.
pub fn collect_read_tables_via_sqlite_authorizer(
    db: &SqlxMultiDbBackend,
    sql: &str,
) -> Result<BTreeSet<String>, String> {
    let ast_tables = parse_read_or_probe_tables(sql)?;
    if let Some(cmd) = parse_normalized_probe_command(sql)? {
        return match cmd {
            NormalizedProbeCommand::ShowTables => Ok(BTreeSet::new()),
            NormalizedProbeCommand::DescribeTable(tbl) => {
                let lower = tbl.to_lowercase();
                let known: BTreeSet<String> = db
                    .discover_schemas_metadata()
                    .map_err(|e| format!("{e:#}"))?
                    .into_iter()
                    .map(|s| s.table_name.to_lowercase())
                    .collect();
                if !known.contains(&lower) {
                    return Err(format!("InvalidProbeSQL: unknown relation `{tbl}`"));
                }
                Ok(BTreeSet::from([lower]))
            }
        };
    }
    match db.dialect() {
        SqlDialectKind::Sqlite => db.sqlite_vdbe_read_tables(sql).map_err(|e| format!("{e:#}")),
        SqlDialectKind::Postgres | SqlDialectKind::MySql => Ok(ast_tables),
    }
}
