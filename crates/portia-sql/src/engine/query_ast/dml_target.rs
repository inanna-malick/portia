//! Single-statement `INSERT`, `UPDATE`, and `DELETE` target relation and [`SqlWriteOp`] extraction.

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use sqlparser::ast::{
    FromTable, Insert, OnConflictAction, OnInsert, SqliteOnConflict, Statement, TableFactor,
};
use sqlparser::parser::Parser as SqlParser;

use crate::backend::SqlDialectKind;

use super::{strip_leading_sql_comments, QualifiedTableRef, SqlAstError};

/// Strongly-typed SQL `WRITE` DML operation (`INSERT`, `UPDATE`, `DELETE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum SqlWriteOp {
    Insert,
    Update,
    Delete,
}

impl SqlWriteOp {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Insert => "INSERT",
            Self::Update => "UPDATE",
            Self::Delete => "DELETE",
        }
    }
}

impl fmt::Display for SqlWriteOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

fn extract_dml_target_from_table_factor(
    factor: &TableFactor,
    dialect: SqlDialectKind,
) -> Result<Option<QualifiedTableRef>, SqlAstError> {
    match factor {
        TableFactor::Table { name, .. } => Ok(Some(
            QualifiedTableRef::from_object_name_checked(name, dialect)
                .map_err(|e| SqlAstError::InvalidWriteSql(e.to_string()))?,
        )),
        TableFactor::NestedJoin {
            table_with_joins, ..
        } => extract_dml_target_from_table_factor(&table_with_joins.relation, dialect),
        TableFactor::Pivot { table, .. }
        | TableFactor::Unpivot { table, .. }
        | TableFactor::MatchRecognize { table, .. } => {
            extract_dml_target_from_table_factor(table, dialect)
        }
        TableFactor::Derived { .. }
        | TableFactor::TableFunction { .. }
        | TableFactor::Function { .. }
        | TableFactor::UNNEST { .. }
        | TableFactor::JsonTable { .. } => Ok(None),
    }
}

/// Returns `true` if `ins` carries a row-mutating or row-deleting conflict clause (`REPLACE INTO`,
/// `INSERT OR REPLACE`, `ON CONFLICT DO UPDATE`, or `ON DUPLICATE KEY UPDATE`). Pure skip/abort
/// clauses (`INSERT OR IGNORE`, `ON CONFLICT DO NOTHING`) never touch existing protected rows.
#[must_use]
pub fn insert_has_destructive_conflict_clause(ins: &Insert) -> bool {
    ins.replace_into
        || matches!(ins.or, Some(SqliteOnConflict::Replace))
        || match &ins.on {
            Some(OnInsert::DuplicateKeyUpdate(_)) => true,
            Some(OnInsert::OnConflict(oc)) => !matches!(oc.action, OnConflictAction::DoNothing),
            Some(_) => true,
            None => false,
        }
}

/// Parse a single `WRITE` statement under `dialect` and extract `(QualifiedTableRef, SqlWriteOp)`,
/// folding unquoted identifiers on SQLite/PostgreSQL while preserving quoted mixed-case names on
/// PostgreSQL/MySQL and enforcing the `sqlite_*` system-table guard solely on SQLite.
pub fn parse_single_write_qualified_target_and_op_for_dialect(
    sql: &str,
    dialect: SqlDialectKind,
) -> Result<(QualifiedTableRef, SqlWriteOp), SqlAstError> {
    let trimmed = strip_leading_sql_comments(sql).trim();
    let stmts = SqlParser::parse_sql(dialect.sqlparser_dialect(), trimmed)
        .map_err(|e| SqlAstError::InvalidWriteSql(e.to_string()))?;
    if stmts.len() != 1 {
        return Err(SqlAstError::InvalidWriteSql(format!(
            "expected 1 DML statement, got {}",
            stmts.len()
        )));
    }
    match &stmts[0] {
        Statement::Insert(ins) => {
            if insert_has_destructive_conflict_clause(ins) {
                return Err(SqlAstError::InvalidWriteSql(
                    "UPSERT / REPLACE / ON CONFLICT DO UPDATE is not permitted in portable DML"
                        .to_string(),
                ));
            }
            Ok((
                QualifiedTableRef::from_object_name_checked(&ins.table_name, dialect)
                    .map_err(|e| SqlAstError::InvalidWriteSql(e.to_string()))?,
                SqlWriteOp::Insert,
            ))
        }
        Statement::Update { table, .. } => {
            let tref = extract_dml_target_from_table_factor(&table.relation, dialect)?.ok_or_else(
                || SqlAstError::InvalidWriteSql("missing UPDATE target table".to_string()),
            )?;
            Ok((tref, SqlWriteOp::Update))
        }
        Statement::Delete(del) => {
            let mut set = BTreeSet::new();
            for obj in &del.tables {
                set.insert(
                    QualifiedTableRef::from_object_name_checked(obj, dialect)
                        .map_err(|e| SqlAstError::InvalidWriteSql(e.to_string()))?,
                );
            }
            let (FromTable::WithFromKeyword(list) | FromTable::WithoutKeyword(list)) = &del.from;
            for twj in list {
                if let Some(tref) = extract_dml_target_from_table_factor(&twj.relation, dialect)? {
                    set.insert(tref);
                }
            }
            if set.len() > 1 {
                return Err(SqlAstError::InvalidWriteSql(
                    "multi-target DELETE is not permitted".to_string(),
                ));
            }
            let tref = set.into_iter().next().ok_or_else(|| {
                SqlAstError::InvalidWriteSql("missing DELETE target table".to_string())
            })?;
            Ok((tref, SqlWriteOp::Delete))
        }
        other => Err(SqlAstError::InvalidWriteSql(format!(
            "only INSERT/UPDATE/DELETE permitted, got {other:?}"
        ))),
    }
}

/// Parse a single `WRITE` statement and extract `(QualifiedTableRef, SqlWriteOp)` using portable
/// SQLite/ANSI quoting semantics (folding unquoted identifiers while preserving quoted case).
pub fn parse_single_write_qualified_target_and_op(
    sql: &str,
) -> Result<(QualifiedTableRef, SqlWriteOp), SqlAstError> {
    parse_single_write_qualified_target_and_op_for_dialect(sql, SqlDialectKind::Sqlite)
}

/// Dialect-aware wire helper extracting `(wire_target, write_op)` so mixed-case targets round-trip
/// losslessly into [`crate::backend::SqlxMultiDbBackend::execute_guarded_write`].
pub fn parse_single_write_statement_target_and_op_for_dialect(
    sql: &str,
    dialect: SqlDialectKind,
) -> Result<(String, SqlWriteOp), String> {
    parse_single_write_qualified_target_and_op_for_dialect(sql, dialect)
        .map(|(tref, op)| (tref.to_wire_target(), op))
        .map_err(|e| e.to_string())
}

/// Parse a single `WRITE` statement (`INSERT`, `UPDATE`, `DELETE`) and extract `(wire_target, write_op)`.
pub fn parse_single_write_statement_target_and_op(
    sql: &str,
) -> Result<(String, SqlWriteOp), String> {
    parse_single_write_qualified_target_and_op(sql)
        .map(|(tref, op)| (tref.to_wire_target(), op))
        .map_err(|e| e.to_string())
}

/// Parse a single `WRITE` statement (`INSERT`, `UPDATE`, `DELETE`) and extract the canonical target table name.
pub fn parse_single_write_target_table(sql: &str) -> Result<String, String> {
    parse_single_write_statement_target_and_op(sql).map(|(tbl, _)| tbl)
}
