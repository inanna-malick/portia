//! Closed algebraic domain types (`BoundSqlStatement`, `QualifiedTableRef`, `WriteScopeProbe`,
//! `SqlBindError`, `SqlAstError`) for single-pass SQL binding ().

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use sqlparser::ast::ObjectName;

use crate::backend::SqlDialectKind;
use crate::grammar_trie::is_portable_sql_reserved_keyword;
use crate::TableName;

use super::expr_binder::is_reserved_unquoted_for_dialect;

/// Closed structural error for `[schema.]table` identifier validation ().
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SqlObjectNameError {
    #[error("empty table identifier")]
    EmptyTable,
    #[error("empty schema or table identifier")]
    EmptyPart,
    #[error("expected [schema.]table, got {0} identifier parts")]
    TooManyParts(usize),
    #[error("reserved SQLite keyword `{0}` must be quoted")]
    UnquotedReservedKeyword(String),
    #[error("SQLite system table `{0}` is not writable")]
    SystemTableNotWritable(String),
}

/// Closed algebraic error domain for AST-level `READ`, `PROBE`, and `WRITE` callers ().
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SqlAstError {
    #[error("InvalidReadSQL: {0}")]
    InvalidReadSql(String),
    #[error("InvalidProbeSQL: {0}")]
    InvalidProbeSql(String),
    #[error("InvalidWriteSQL: {0}")]
    InvalidWriteSql(String),
    #[error("SQLReadAuthorizerDenied: {0}")]
    AuthorizerDenied(String),
}

impl SqlAstError {
    #[must_use]
    pub fn detail(&self) -> &str {
        match self {
            Self::InvalidReadSql(m)
            | Self::InvalidProbeSql(m)
            | Self::InvalidWriteSql(m)
            | Self::AuthorizerDenied(m) => m,
        }
    }
}

/// Unified single-pass SQL parse, bind, and schema-validation error ().
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SqlBindError {
    #[error("Empty SQL statement")]
    EmptySql,
    #[error("SQL syntax error: {0}")]
    Syntax(String),
    #[error("Expected exactly 1 SQL statement, got {0}")]
    StatementCount(usize),
    #[error("{0}")]
    Probe(String),
    #[error("PRAGMA is not permitted; use SHOW TABLES or DESCRIBE")]
    PragmaDenied,
    #[error("UPSERT / REPLACE / ON CONFLICT DO UPDATE is not permitted in portable DML")]
    DestructiveUpsert,
    #[error("view {0:?} is read-only")]
    ReadOnlyView(String),
    #[error(transparent)]
    ObjectName(#[from] SqlObjectNameError),
    #[error("{0}")]
    InvalidDmlTarget(String),
    #[error("{0}")]
    Schema(String),
    #[error("Unsupported non-DML SQL statement: {0}")]
    UnsupportedStatement(String),
}

impl SqlBindError {
    #[must_use]
    pub fn into_read_or_probe_ast_error(self) -> SqlAstError {
        match self {
            Self::PragmaDenied => SqlAstError::AuthorizerDenied(
                "raw PRAGMA is not permitted; use SHOW TABLES or DESCRIBE".to_string(),
            ),
            Self::Probe(msg) => SqlAstError::InvalidProbeSql(msg),
            Self::StatementCount(n) => {
                SqlAstError::InvalidReadSql(format!("expected 1 statement, got {n}"))
            }
            Self::Syntax(msg) => SqlAstError::InvalidReadSql(msg),
            other => SqlAstError::InvalidReadSql(other.to_string()),
        }
    }

    #[must_use]
    pub fn into_write_ast_error(self) -> SqlAstError {
        match self {
            Self::StatementCount(n) => {
                SqlAstError::InvalidWriteSql(format!("expected 1 DML statement, got {n}"))
            }
            Self::Syntax(msg) => SqlAstError::InvalidWriteSql(msg),
            other => SqlAstError::InvalidWriteSql(other.to_string()),
        }
    }
}

/// Schema-aware SQL relation reference (`[schema.]table`) preserving schema qualification across
/// `READ`, `INSERT`, `UPDATE`, and `DELETE` queries ().
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct QualifiedTableRef {
    pub schema: Option<String>,
    pub table: String,
}

impl QualifiedTableRef {
    pub fn from_object_name(name: &ObjectName) -> Result<Self, SqlObjectNameError> {
        match name.0.as_slice() {
            [] => Err(SqlObjectNameError::EmptyTable),
            [tbl] if !tbl.value.is_empty() => Ok(Self {
                schema: None,
                table: tbl.value.clone(),
            }),
            [sch, tbl] if !sch.value.is_empty() && !tbl.value.is_empty() => Ok(Self {
                schema: Some(sch.value.clone()),
                table: tbl.value.clone(),
            }),
            [_] | [_, _] => Err(SqlObjectNameError::EmptyPart),
            parts => Err(SqlObjectNameError::TooManyParts(parts.len())),
        }
    }

    /// Resolve `[schema.]table` under `dialect` for `READ` provenance without rejecting `sqlite_*`.
    pub fn from_object_name_for_read(
        name: &ObjectName,
        dialect: SqlDialectKind,
    ) -> Result<Self, SqlObjectNameError> {
        for ident in &name.0 {
            if ident.quote_style.is_none() && is_reserved_unquoted_for_dialect(&ident.value, dialect)
            {
                return Err(SqlObjectNameError::UnquotedReservedKeyword(ident.value.clone()));
            }
        }
        let raw = Self::from_object_name(name)?;
        let fold_part = |idx: usize, part: String| match dialect {
            SqlDialectKind::Sqlite | SqlDialectKind::Postgres if name.0[idx].quote_style.is_none() => {
                part.to_ascii_lowercase()
            }
            SqlDialectKind::Sqlite | SqlDialectKind::Postgres | SqlDialectKind::MySql => part,
        };
        Ok(match raw.schema {
            Some(sch) => Self {
                schema: Some(fold_part(0, sch)),
                table: fold_part(1, raw.table),
            },
            None => Self {
                schema: None,
                table: fold_part(0, raw.table),
            },
        })
    }

    /// Resolve `[schema.]table` under `dialect` for `WRITE` targets, rejecting `sqlite_*` on SQLite.
    pub fn from_object_name_checked(
        name: &ObjectName,
        dialect: SqlDialectKind,
    ) -> Result<Self, SqlObjectNameError> {
        let qref = Self::from_object_name_for_read(name, dialect)?;
        if dialect == SqlDialectKind::Sqlite && qref.table.to_ascii_lowercase().starts_with("sqlite_")
        {
            return Err(SqlObjectNameError::SystemTableNotWritable(qref.table));
        }
        Ok(qref)
    }

    fn encode_wire_part(part: &str, quote_reserved: bool) -> String {
        let is_bare_lower = !part.is_empty()
            && part.bytes().enumerate().all(|(i, b)| {
                b == b'_' || b.is_ascii_lowercase() || (i > 0 && b.is_ascii_digit())
            })
            && (!quote_reserved || !is_portable_sql_reserved_keyword(part));
        if is_bare_lower {
            part.to_string()
        } else {
            SqlDialectKind::quote_ansi_ident(part)
        }
    }

    #[must_use]
    pub fn to_wire_target(&self) -> String {
        match &self.schema {
            Some(s) if !s.is_empty() => format!(
                "{}.{}",
                Self::encode_wire_part(s, true),
                Self::encode_wire_part(&self.table, true)
            ),
            Some(_) | None => Self::encode_wire_part(&self.table, false),
        }
    }
}

impl fmt::Display for QualifiedTableRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.schema {
            Some(s) if !s.is_empty() => write!(f, "{s}.{}", self.table),
            Some(_) | None => f.write_str(&self.table),
        }
    }
}

/// Dialect-agnostic normalized `Mode::Probe` command (`SHOW TABLES;` or `DESCRIBE <t1>[, <t2> ...];`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum NormalizedProbeCommand {
    ShowTables {
        like_pattern: Option<String>,
        limit: Option<usize>,
        offset: Option<usize>,
    },
    DescribeTables(Vec<String>),
}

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

/// Algebraic classification of a validated `WRITE` statement's target scope ().
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteScopeProbe {
    InsertNoPrecheck,
    SingleTableWhere {
        alias: Option<String>,
        where_sql: Option<String>,
    },
    JoinedOrFromClause,
}

/// Single-pass bound `SELECT` / `WITH` / `UNION` / `VALUES` / `TABLE` query (`Mode::Read`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundReadQuery {
    /// Physical source columns of each output position, in SELECT order.
    pub projected_origins: Vec<BTreeSet<(TableName, Option<String>)>>,
    /// Physical references resolved with catalog metadata. None denotes a projection wildcard.
    pub column_refs: BTreeSet<(TableName, Option<String>)>,
    pub referenced_tables: BTreeSet<TableName>,
    pub referenced_qualified_tables: BTreeSet<QualifiedTableRef>,
}

impl BoundReadQuery {
    #[must_use]
    pub fn referenced_table_strings(&self, dialect: SqlDialectKind) -> BTreeSet<String> {
        self.referenced_tables
            .iter()
            .map(|t| match dialect {
                SqlDialectKind::Sqlite => t.as_str().to_ascii_lowercase(),
                SqlDialectKind::Postgres | SqlDialectKind::MySql => t.as_str().to_string(),
            })
            .collect()
    }
}

/// Explicit INSERT target list after dialect-aware identifier binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InsertColumnCheck {
    pub target_table: TableName,
    pub explicit_columns: BTreeSet<String>,
    pub has_destructive_conflict_clause: bool,
}

/// Single-pass bound `INSERT` / `UPDATE` / `DELETE` statement (`Mode::Write`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundWriteStatement {
    pub column_refs: BTreeSet<(TableName, Option<String>)>,
    pub insert_columns: Option<InsertColumnCheck>,
    pub target: QualifiedTableRef,
    pub op: SqlWriteOp,
    pub scope_probe: WriteScopeProbe,
    pub referenced_tables: BTreeSet<TableName>,
    pub referenced_qualified_tables: BTreeSet<QualifiedTableRef>,
}

/// Sealed algebraic result of single-pass SQL parsing, binding, and optional schema validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundSqlStatement {
    Probe(NormalizedProbeCommand),
    Read(BoundReadQuery),
    Write(BoundWriteStatement),
}
