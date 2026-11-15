//! Algebraic multi-database connection target (`DbTarget`), SQL dialect (`SqlDialectKind`),
//! WAL-safe local SQLite cloning, and dialect-aware SQL AST validation.

use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sqlparser::ast::{FromTable, Statement, TableFactor};
use sqlparser::dialect::{Dialect, MySqlDialect, PostgreSqlDialect, SQLiteDialect};
use sqlparser::keywords::Keyword;
use sqlparser::parser::Parser as SqlParser;
use sqlparser::tokenizer::Token;

use crate::engine::{
    collect_tables_from_sql_query_ast_for_dialect,
    parse_single_write_qualified_target_and_op_for_dialect, QualifiedTableRef, SqlWriteOp,
};

use super::{GuardedWriteError, ReadonlyQueryError, WriteScopeProbe};

/// Canonical SQL backend dialect supported by [`crate::backend::SqlxMultiDbBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SqlDialectKind {
    Sqlite,
    Postgres,
    MySql,
}

impl SqlDialectKind {
    pub const ALL: [Self; 3] = [Self::Sqlite, Self::Postgres, Self::MySql];

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sqlite => "sqlite",
            Self::Postgres => "postgres",
            Self::MySql => "mysql",
        }
    }

    #[inline]
    #[must_use]
    pub const fn text_cast_type(self) -> &'static str {
        match self {
            Self::Sqlite | Self::Postgres => "TEXT",
            Self::MySql => "CHAR",
        }
    }

    #[inline]
    #[must_use]
    pub const fn bigint_cast_type(self) -> &'static str {
        match self {
            Self::Sqlite | Self::Postgres => "BIGINT",
            Self::MySql => "SIGNED",
        }
    }

    #[must_use]
    pub fn quote_ident(self, ident: &str) -> String {
        match self {
            Self::Sqlite | Self::Postgres => Self::quote_ansi_ident(ident),
            Self::MySql => format!("`{}`", ident.replace('`', "``")),
        }
    }

    /// Portable ANSI SQL identifier quoting (`"ident"` with internal `"` doubled), accepted by
    /// SQLite, PostgreSQL, and `SqlxMultiDbBackend` MySQL pools (`ANSI_QUOTES` enabled on connect).
    #[must_use]
    pub fn quote_ansi_ident(ident: &str) -> String {
        format!("\"{}\"", ident.replace('"', "\"\""))
    }

    pub(crate) fn sqlparser_dialect(self) -> &'static dyn Dialect {
        match self {
            Self::Sqlite => &SQLiteDialect {},
            Self::Postgres => &PostgreSqlDialect {},
            Self::MySql => &AnsiQuotesMySqlDialect {},
        }
    }
}

/// MySQL `sqlparser` dialect reflecting
/// `SET SESSION sql_mode = CONCAT_WS(',', @@sql_mode, 'ANSI_QUOTES', 'PIPES_AS_CONCAT', 'NO_BACKSLASH_ESCAPES')`:
/// accepts both ANSI `"ident"` and MySQL `` `ident` `` delimited identifiers, treats `||` as string
/// concatenation, and disables `\` string-literal backslash escapes for 3-dialect commutation.
#[derive(Debug)]
struct AnsiQuotesMySqlDialect {}

impl Dialect for AnsiQuotesMySqlDialect {
    fn is_identifier_start(&self, ch: char) -> bool { MySqlDialect {}.is_identifier_start(ch) }
    fn is_identifier_part(&self, ch: char) -> bool { MySqlDialect {}.is_identifier_part(ch) }
    fn is_delimited_identifier_start(&self, ch: char) -> bool { ch == '"' || ch == '`' }
    fn identifier_quote_style(&self, id: &str) -> Option<char> { MySqlDialect {}.identifier_quote_style(id) }
    fn supports_string_literal_backslash_escape(&self) -> bool { false }
    fn supports_numeric_prefix(&self) -> bool { true }
    fn require_interval_qualifier(&self) -> bool { true }
    fn supports_limit_comma(&self) -> bool { true }
}

impl fmt::Display for SqlDialectKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validated connection target parsed once at CLI / worker / MCP ingress.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DbTarget {
    SqliteMemory,
    SqliteFile(PathBuf),
    SqliteUrl(String),
    PostgresUrl(String),
    MySqlUrl(String),
}

impl DbTarget {
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            bail!("InvalidDbTarget: database target string must not be empty");
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower == ":memory:" || lower == "sqlite::memory:" || lower == "sqlite://:memory:" {
            return Ok(Self::SqliteMemory);
        }
        if let Some(rest) = lower.strip_prefix("postgresql://").or_else(|| lower.strip_prefix("postgres://")) {
            if rest.trim().is_empty() {
                bail!("InvalidDbTarget: PostgreSQL URL `{trimmed}` is missing host/database");
            }
            return Ok(Self::PostgresUrl(trimmed.to_string()));
        }
        if let Some(rest) = lower.strip_prefix("mysql://").or_else(|| lower.strip_prefix("mariadb://")) {
            if rest.trim().is_empty() {
                bail!("InvalidDbTarget: MySQL/MariaDB URL `{trimmed}` is missing host/database");
            }
            return Ok(Self::MySqlUrl(trimmed.to_string()));
        }
        if let Some(rest) = lower.strip_prefix("sqlite://").or_else(|| lower.strip_prefix("sqlite:")) {
            let without_query = rest.split('?').next().unwrap_or(rest);
            if without_query.is_empty() {
                bail!("InvalidDbTarget: SQLite URL `{trimmed}` is missing path");
            }
            if without_query == ":memory:" || rest.contains("mode=memory") {
                return Ok(Self::SqliteMemory);
            }
            return Ok(Self::SqliteUrl(trimmed.to_string()));
        }
        Ok(Self::SqliteFile(PathBuf::from(trimmed)))
    }

    #[inline]
    #[must_use]
    pub const fn dialect(&self) -> SqlDialectKind {
        match self {
            Self::SqliteMemory | Self::SqliteFile(_) | Self::SqliteUrl(_) => SqlDialectKind::Sqlite,
            Self::PostgresUrl(_) => SqlDialectKind::Postgres,
            Self::MySqlUrl(_) => SqlDialectKind::MySql,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_in_memory(&self) -> bool {
        match self {
            Self::SqliteMemory => true,
            Self::SqliteFile(_) | Self::SqliteUrl(_) | Self::PostgresUrl(_) | Self::MySqlUrl(_) => false,
        }
    }

    #[must_use]
    pub fn sqlite_file_path(&self) -> Option<PathBuf> {
        match self {
            Self::SqliteFile(path) => Some(path.clone()),
            Self::SqliteUrl(url) => super::sandbox::parse_local_sqlite_url_path(url),
            Self::SqliteMemory | Self::PostgresUrl(_) | Self::MySqlUrl(_) => None,
        }
    }

    #[must_use]
    pub fn from_sqlite_path(path: &Path) -> Self {
        Self::SqliteFile(path.to_path_buf())
    }
}

pub(crate) fn validate_readonly_sql(
    dialect: SqlDialectKind,
    sql: &str,
) -> std::result::Result<BTreeSet<String>, ReadonlyQueryError> {
    let (trimmed, d) = (sql.trim(), dialect.sqlparser_dialect());
    let mut probe = SqlParser::new(d).try_with_sql(trimmed).map_err(|e| ReadonlyQueryError::InvalidReadSql(e.to_string()))?;
    while probe.consume_token(&Token::SemiColon) {}
    if probe.parse_keyword(Keyword::PRAGMA) {
        return Err(ReadonlyQueryError::AuthorizerDenied("PRAGMA is not permitted in query_readonly".to_string()));
    }
    let stmts = SqlParser::parse_sql(d, trimmed).map_err(|e| ReadonlyQueryError::InvalidReadSql(e.to_string()))?;
    if stmts.len() != 1 {
        return Err(ReadonlyQueryError::InvalidReadSql(format!("expected 1 statement, got {}", stmts.len())));
    }
    match &stmts[0] {
        Statement::Query(q) => Ok(collect_tables_from_sql_query_ast_for_dialect(q, dialect)?),
        Statement::Pragma { .. } => Err(ReadonlyQueryError::AuthorizerDenied("PRAGMA is not permitted in query_readonly".to_string())),
        _ => Err(ReadonlyQueryError::InvalidReadSql("only SELECT permitted".to_string())),
    }
}

pub(crate) fn validate_write_sql_qualified(
    dialect: SqlDialectKind,
    sql: &str,
    expected_op: SqlWriteOp,
) -> std::result::Result<(QualifiedTableRef, SqlWriteOp, WriteScopeProbe), GuardedWriteError> {
    let stmts = SqlParser::new(dialect.sqlparser_dialect())
        .try_with_sql(sql.trim())
        .and_then(|mut p| p.parse_statements())
        .map_err(|e| GuardedWriteError::InvalidWriteSql(e.to_string()))?;
    if stmts.len() != 1 {
        return Err(GuardedWriteError::InvalidWriteSql(format!(
            "expected 1 DML statement, got {}",
            stmts.len()
        )));
    }
    let (stmt_ref, parsed_op) =
        parse_single_write_qualified_target_and_op_for_dialect(sql, dialect)?;
    if parsed_op != expected_op {
        return Err(GuardedWriteError::InvalidWriteSql(format!(
            "statement op is `{parsed_op}`, expected `{expected_op}`"
        )));
    }
    let probe = match &stmts[0] {
        Statement::Insert(_) => WriteScopeProbe::InsertNoPrecheck,
        Statement::Update {
            table,
            from,
            selection,
            ..
        } => {
            if from.is_some() || !table.joins.is_empty() {
                WriteScopeProbe::JoinedOrFromClause
            } else {
                let alias = match &table.relation {
                    TableFactor::Table { alias: Some(a), .. } => Some(a.name.value.clone()),
                    _ => None,
                };
                WriteScopeProbe::SingleTableWhere {
                    alias,
                    where_sql: selection.as_ref().map(ToString::to_string),
                }
            }
        }
        Statement::Delete(del) => {
            let (FromTable::WithFromKeyword(list) | FromTable::WithoutKeyword(list)) = &del.from;
            if del.using.is_some()
                || !del.tables.is_empty()
                || list.len() != 1
                || !list[0].joins.is_empty()
            {
                WriteScopeProbe::JoinedOrFromClause
            } else {
                let alias = match &list[0].relation {
                    TableFactor::Table { alias: Some(a), .. } => Some(a.name.value.clone()),
                    _ => None,
                };
                WriteScopeProbe::SingleTableWhere {
                    alias,
                    where_sql: del.selection.as_ref().map(ToString::to_string),
                }
            }
        }
        other => {
            return Err(GuardedWriteError::InvalidWriteSql(format!(
                "unsupported DML {other:?}"
            )))
        }
    };
    Ok((stmt_ref, parsed_op, probe))
}
