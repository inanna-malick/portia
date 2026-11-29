//! Thin SQLite convenience projections delegating 100% to [`crate::bound_sql`].

use std::collections::BTreeSet;

use crate::backend::SqlDialectKind;
use crate::bound_sql::bind_sql_for_dialect;
pub use crate::bound_sql::{
    insert_has_destructive_conflict_clause, parse_normalized_probe_command_typed_for_dialect,
    BoundSqlStatement, NormalizedProbeCommand, QualifiedTableRef, SqlAstError, SqlObjectNameError,
    SqlWriteOp,
};

pub fn parse_read_or_probe_tables(sql: &str) -> Result<BTreeSet<String>, String> {
    match bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, None) {
        Ok(BoundSqlStatement::Probe(NormalizedProbeCommand::ShowTables { .. })) => Ok(BTreeSet::new()),
        Ok(BoundSqlStatement::Probe(NormalizedProbeCommand::DescribeTables(tbls))) => {
            Ok(tbls.into_iter().map(|t| t.to_lowercase()).collect())
        }
        Ok(BoundSqlStatement::Read(q)) => Ok(q.referenced_table_strings(SqlDialectKind::Sqlite)),
        Ok(BoundSqlStatement::Write(w)) => Err(SqlAstError::InvalidReadSql(format!(
            "only SELECT or normalized PROBE allowed, got {}",
            w.op
        ))
        .to_string()),
        Err(e) => Err(e.into_read_or_probe_ast_error().to_string()),
    }
}

pub fn parse_single_write_target_table(sql: &str) -> Result<String, String> {
    match bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, None) {
        Ok(BoundSqlStatement::Write(w)) => Ok(w.target.to_wire_target()),
        Ok(BoundSqlStatement::Read(_) | BoundSqlStatement::Probe(_)) => {
            Err(SqlAstError::InvalidWriteSql("only INSERT/UPDATE/DELETE permitted".into()).to_string())
        }
        Err(e) => Err(e.into_write_ast_error().to_string()),
    }
}
