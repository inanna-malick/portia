//! Algebraic multi-database connection target (`DbTarget`), SQL dialect (`SqlDialectKind`),
//! WAL-safe local SQLite cloning, and dialect-aware SQL AST validation.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::bound_sql::{
    bind_sql_for_dialect, BoundSqlStatement, QualifiedTableRef, SqlBindError, SqlWriteOp,
    WriteScopeProbe,
};

use crate::backend::{GuardedWriteError, ReadonlyQueryError};

pub use portia_sql_types::SqlDialectKind;

/// Validated connection target parsed once at CLI / worker / RPC ingress.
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
    match bind_sql_for_dialect(sql, dialect, None) {
        Ok(BoundSqlStatement::Read(q)) => Ok(q.referenced_table_strings(dialect)),
        Ok(BoundSqlStatement::Probe(_) | BoundSqlStatement::Write(_)) => {
            Err(ReadonlyQueryError::InvalidReadSql("only SELECT permitted".to_string()))
        }
        Err(SqlBindError::PragmaDenied) => Err(ReadonlyQueryError::AuthorizerDenied(
            "PRAGMA is not permitted in query_readonly".to_string(),
        )),
        Err(e) => Err(ReadonlyQueryError::InvalidReadSql(e.to_string())),
    }
}

pub(crate) fn validate_write_sql_qualified(
    dialect: SqlDialectKind,
    sql: &str,
    expected_op: SqlWriteOp,
) -> std::result::Result<(QualifiedTableRef, SqlWriteOp, WriteScopeProbe), GuardedWriteError> {
    match bind_sql_for_dialect(sql, dialect, None) {
        Ok(BoundSqlStatement::Write(w)) => {
            if w.op != expected_op {
                return Err(GuardedWriteError::InvalidWriteSql(format!(
                    "statement op is `{}`, expected `{expected_op}`",
                    w.op
                )));
            }
            Ok((w.target, w.op, w.scope_probe))
        }
        Ok(BoundSqlStatement::Read(_) | BoundSqlStatement::Probe(_)) => Err(
            GuardedWriteError::InvalidWriteSql("only INSERT/UPDATE/DELETE permitted".to_string()),
        ),
        Err(e) => Err(GuardedWriteError::InvalidWriteSql(e.to_string())),
    }
}
