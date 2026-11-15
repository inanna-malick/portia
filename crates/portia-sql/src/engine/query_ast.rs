//! Thin compatibility projections delegating 100% to [`crate::bound_sql`] (`Stụds #122–#124`).

use std::collections::BTreeSet;

use sqlparser::ast::Query;

use crate::backend::SqlDialectKind;
pub use crate::bound_sql::{
    insert_has_destructive_conflict_clause, parse_normalized_probe_command_typed_for_dialect,
    BoundSqlStatement, NormalizedProbeCommand, QualifiedTableRef, SqlAstError, SqlObjectNameError,
    SqlWriteOp,
};
use crate::bound_sql::{bind_query_ast, bind_sql_for_dialect};

pub fn parse_normalized_probe_command_typed(
    sql: &str,
) -> Result<Option<NormalizedProbeCommand>, SqlAstError> {
    parse_normalized_probe_command_typed_for_dialect(sql, SqlDialectKind::Sqlite)
}

pub fn parse_normalized_probe_command_for_dialect(
    sql: &str,
    dialect: SqlDialectKind,
) -> Result<Option<NormalizedProbeCommand>, String> {
    parse_normalized_probe_command_typed_for_dialect(sql, dialect).map_err(|e| e.to_string())
}

pub fn parse_normalized_probe_command(sql: &str) -> Result<Option<NormalizedProbeCommand>, String> {
    parse_normalized_probe_command_typed(sql).map_err(|e| e.to_string())
}

pub fn collect_tables_from_sql_query_ast_for_dialect(
    query: &Query,
    dialect: SqlDialectKind,
) -> Result<BTreeSet<String>, SqlAstError> {
    bind_query_ast(query, dialect, None)
        .map(|b| b.referenced_table_strings(dialect))
        .map_err(|e| e.into_read_or_probe_ast_error())
}

pub fn collect_tables_from_sql_query_ast(query: &Query) -> Result<BTreeSet<String>, SqlAstError> {
    collect_tables_from_sql_query_ast_for_dialect(query, SqlDialectKind::Sqlite)
}

pub fn parse_read_or_probe_tables_typed_for_dialect(
    sql: &str,
    dialect: SqlDialectKind,
) -> Result<BTreeSet<String>, SqlAstError> {
    match bind_sql_for_dialect(sql, dialect, None) {
        Ok(BoundSqlStatement::Probe(NormalizedProbeCommand::ShowTables)) => Ok(BTreeSet::new()),
        Ok(BoundSqlStatement::Probe(NormalizedProbeCommand::DescribeTable(tbl))) => {
            Ok(match dialect {
                SqlDialectKind::Sqlite => BTreeSet::from([tbl.to_lowercase()]),
                SqlDialectKind::Postgres | SqlDialectKind::MySql => BTreeSet::from([tbl]),
            })
        }
        Ok(BoundSqlStatement::Read(q)) => Ok(q.referenced_table_strings(dialect)),
        Ok(BoundSqlStatement::Write(w)) => Err(SqlAstError::InvalidReadSql(format!(
            "only SELECT or normalized PROBE allowed, got {}",
            w.op
        ))),
        Err(e) => Err(e.into_read_or_probe_ast_error()),
    }
}

pub fn parse_read_or_probe_tables_typed(sql: &str) -> Result<BTreeSet<String>, SqlAstError> {
    parse_read_or_probe_tables_typed_for_dialect(sql, SqlDialectKind::Sqlite)
}

pub fn parse_read_or_probe_tables_for_dialect(
    sql: &str,
    dialect: SqlDialectKind,
) -> Result<BTreeSet<String>, String> {
    parse_read_or_probe_tables_typed_for_dialect(sql, dialect).map_err(|e| e.to_string())
}

pub fn parse_read_or_probe_tables(sql: &str) -> Result<BTreeSet<String>, String> {
    parse_read_or_probe_tables_typed(sql).map_err(|e| e.to_string())
}

pub fn parse_single_write_qualified_target_and_op_for_dialect(
    sql: &str,
    dialect: SqlDialectKind,
) -> Result<(QualifiedTableRef, SqlWriteOp), SqlAstError> {
    match bind_sql_for_dialect(sql, dialect, None) {
        Ok(BoundSqlStatement::Write(w)) => Ok((w.target, w.op)),
        Ok(BoundSqlStatement::Read(_) | BoundSqlStatement::Probe(_)) => Err(
            SqlAstError::InvalidWriteSql("only INSERT/UPDATE/DELETE permitted".to_string()),
        ),
        Err(e) => Err(e.into_write_ast_error()),
    }
}

pub fn parse_single_write_qualified_target_and_op(
    sql: &str,
) -> Result<(QualifiedTableRef, SqlWriteOp), SqlAstError> {
    parse_single_write_qualified_target_and_op_for_dialect(sql, SqlDialectKind::Sqlite)
}

pub fn parse_single_write_statement_target_and_op_for_dialect(
    sql: &str,
    dialect: SqlDialectKind,
) -> Result<(String, SqlWriteOp), String> {
    parse_single_write_qualified_target_and_op_for_dialect(sql, dialect)
        .map(|(tref, op)| (tref.to_wire_target(), op))
        .map_err(|e| e.to_string())
}

pub fn parse_single_write_statement_target_and_op(
    sql: &str,
) -> Result<(String, SqlWriteOp), String> {
    parse_single_write_qualified_target_and_op(sql)
        .map(|(tref, op)| (tref.to_wire_target(), op))
        .map_err(|e| e.to_string())
}

pub fn parse_single_write_target_table(sql: &str) -> Result<String, String> {
    parse_single_write_statement_target_and_op(sql).map(|(tbl, _)| tbl)
}
