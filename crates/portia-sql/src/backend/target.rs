//! Algebraic multi-database connection target (`DbTarget`), SQL dialect (`SqlDialectKind`),
//! WAL-safe local SQLite cloning, and dialect-aware SQL AST validation.

use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use sqlparser::ast::{FromTable, Statement, TableFactor};
use sqlparser::dialect::{Dialect, MySqlDialect, PostgreSqlDialect, SQLiteDialect};
use sqlparser::parser::Parser as SqlParser;

use crate::engine::{
    collect_tables_from_sql_query_ast, parse_read_or_probe_tables,
    parse_single_write_statement_target_and_op, SqlWriteOp, DEFAULT_SQLITE_BUSY_TIMEOUT_MS,
};

use super::WriteScopeProbe;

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

    /// Dialect-exact 64-bit signed integer `CAST` target (`MySQL` `SUM(...)` yields `DECIMAL`
    /// unless cast to `SIGNED`).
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
            Self::Sqlite | Self::Postgres => format!("\"{}\"", ident.replace('"', "\"\"")),
            Self::MySql => format!("`{}`", ident.replace('`', "``")),
        }
    }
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
        if let Some(rest) = lower
            .strip_prefix("postgresql://")
            .or_else(|| lower.strip_prefix("postgres://"))
        {
            if rest.trim().is_empty() {
                bail!("InvalidDbTarget: PostgreSQL URL `{trimmed}` is missing host/database");
            }
            return Ok(Self::PostgresUrl(trimmed.to_string()));
        }
        if let Some(rest) = lower
            .strip_prefix("mysql://")
            .or_else(|| lower.strip_prefix("mariadb://"))
        {
            if rest.trim().is_empty() {
                bail!("InvalidDbTarget: MySQL/MariaDB URL `{trimmed}` is missing host/database");
            }
            return Ok(Self::MySqlUrl(trimmed.to_string()));
        }
        if let Some(rest) = lower
            .strip_prefix("sqlite://")
            .or_else(|| lower.strip_prefix("sqlite:"))
        {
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
            Self::SqliteFile(_) | Self::SqliteUrl(_) | Self::PostgresUrl(_) | Self::MySqlUrl(_) => {
                false
            }
        }
    }

    #[must_use]
    pub fn sqlite_file_path(&self) -> Option<PathBuf> {
        match self {
            Self::SqliteFile(path) => Some(path.clone()),
            Self::SqliteUrl(url) => {
                let rest = url
                    .strip_prefix("sqlite://")
                    .or_else(|| url.strip_prefix("SQLITE://"))
                    .or_else(|| url.strip_prefix("sqlite:"))
                    .or_else(|| url.strip_prefix("SQLITE:"))?;
                let path_part = rest.split('?').next().unwrap_or(rest);
                (!path_part.is_empty() && !path_part.eq_ignore_ascii_case(":memory:"))
                    .then(|| PathBuf::from(path_part))
            }
            Self::SqliteMemory | Self::PostgresUrl(_) | Self::MySqlUrl(_) => None,
        }
    }

    #[must_use]
    pub fn from_sqlite_path(path: &Path) -> Self {
        Self::SqliteFile(path.to_path_buf())
    }
}

/// Clone a local SQLite database (including live WAL frames) into `dst` via SQLite Online Backup.
pub fn clone_sqlite_via_sqlx_or_backup(source: &Path, dst: &Path) -> Result<()> {
    if !source.exists() {
        bail!("SQLiteBackupMissingSource: `{}` does not exist", source.display());
    }
    if let Some(parent) = dst.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let busy = Duration::from_millis(DEFAULT_SQLITE_BUSY_TIMEOUT_MS);
    let src = rusqlite::Connection::open_with_flags(
        source,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    src.busy_timeout(busy)?;
    let mut dst_conn = rusqlite::Connection::open(dst)?;
    dst_conn.busy_timeout(busy)?;
    rusqlite::backup::Backup::new(&src, &mut dst_conn)?.run_to_completion(
        256,
        Duration::from_millis(5),
        None,
    )?;
    Ok(())
}

pub(crate) fn validate_readonly_sql(dialect: SqlDialectKind, sql: &str) -> Result<BTreeSet<String>> {
    let trimmed = sql.trim();
    if trimmed.to_ascii_uppercase().starts_with("PRAGMA") {
        if dialect != SqlDialectKind::Sqlite {
            bail!("InvalidReadSQL: PRAGMA is not supported on {dialect}");
        }
        let low = trimmed.to_ascii_lowercase();
        let allowed = ["table_info", "table_xinfo", "table_list", "foreign_key_list", "index_list", "index_info"];
        if trimmed.contains('=') || !allowed.iter().any(|p| low.contains(p)) {
            bail!("SQLReadAuthorizerDenied: mutating or non-introspection PRAGMA refused");
        }
        return parse_read_or_probe_tables(trimmed).map_err(|e| anyhow!(e));
    }
    match dialect {
        SqlDialectKind::Sqlite => parse_read_or_probe_tables(trimmed).map_err(|e| anyhow!(e)),
        SqlDialectKind::Postgres => parse_select_with_dialect(&PostgreSqlDialect {}, trimmed),
        SqlDialectKind::MySql => parse_select_with_dialect(&MySqlDialect {}, trimmed),
    }
}

fn parse_select_with_dialect(d: &dyn Dialect, sql: &str) -> Result<BTreeSet<String>> {
    let stmts = SqlParser::parse_sql(d, sql).map_err(|e| anyhow!("InvalidReadSQL: {e}"))?;
    if stmts.len() != 1 {
        bail!("InvalidReadSQL: expected 1 statement, got {}", stmts.len());
    }
    match &stmts[0] {
        Statement::Query(q) => collect_tables_from_sql_query_ast(q).map_err(|e| anyhow!(e)),
        other => bail!("InvalidReadSQL: only SELECT permitted, got {other:?}"),
    }
}

pub(crate) fn validate_write_sql(
    dialect: SqlDialectKind,
    sql: &str,
    expected_table: &str,
    expected_op: SqlWriteOp,
) -> Result<(String, SqlWriteOp, WriteScopeProbe)> {
    let d: &dyn Dialect = match dialect {
        SqlDialectKind::Sqlite => &SQLiteDialect {},
        SqlDialectKind::Postgres => &PostgreSqlDialect {},
        SqlDialectKind::MySql => &MySqlDialect {},
    };
    let stmts = SqlParser::parse_sql(d, sql.trim()).map_err(|e| anyhow!("InvalidWriteSQL: {e}"))?;
    if stmts.len() != 1 {
        bail!("InvalidWriteSQL: expected 1 DML statement, got {}", stmts.len());
    }
    let (parsed_tbl, parsed_op) = match dialect {
        SqlDialectKind::Sqlite => parse_single_write_statement_target_and_op(sql).map_err(|e| anyhow!(e))?,
        SqlDialectKind::Postgres | SqlDialectKind::MySql => extract_dml_target_and_op(&stmts[0])?,
    };
    if !parsed_tbl.eq_ignore_ascii_case(expected_table) {
        bail!("InvalidWriteSQL: statement targets `{parsed_tbl}`, expected `{expected_table}`");
    }
    if parsed_op != expected_op {
        bail!("InvalidWriteSQL: statement op is `{parsed_op}`, expected `{expected_op}`");
    }
    let probe = match &stmts[0] {
        Statement::Insert(_) => WriteScopeProbe::InsertNoPrecheck,
        Statement::Update { table, from, selection, .. } => {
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
            if del.using.is_some() || !del.tables.is_empty() || list.len() != 1 || !list[0].joins.is_empty() {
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
        other => bail!("InvalidWriteSQL: unsupported DML {other:?}"),
    };
    Ok((parsed_tbl, parsed_op, probe))
}

fn extract_dml_target_and_op(stmt: &Statement) -> Result<(String, SqlWriteOp)> {
    match stmt {
        Statement::Insert(ins) => Ok((
            ins.table_name.0.last().map(|i| i.value.to_lowercase()).unwrap_or_default(),
            SqlWriteOp::Insert,
        )),
        Statement::Update { table, .. } => match &table.relation {
            TableFactor::Table { name, .. } => Ok((
                name.0.last().map(|i| i.value.to_lowercase()).unwrap_or_default(),
                SqlWriteOp::Update,
            )),
            _ => bail!("InvalidWriteSQL: unsupported UPDATE relation"),
        },
        Statement::Delete(del) => {
            let (FromTable::WithFromKeyword(list) | FromTable::WithoutKeyword(list)) = &del.from;
            let tbl = list.first().and_then(|t| match &t.relation {
                TableFactor::Table { name, .. } => name.0.last().map(|i| i.value.to_lowercase()),
                _ => None,
            }).ok_or_else(|| anyhow!("InvalidWriteSQL: missing DELETE target"))?;
            Ok((tbl, SqlWriteOp::Delete))
        }
        other => bail!("InvalidWriteSQL: expected INSERT/UPDATE/DELETE, got {other:?}"),
    }
}
