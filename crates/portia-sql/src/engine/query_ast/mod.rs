//! `sqlparser::ast` table-provenance extraction for `READ`/`PROBE` queries and single-target `WRITE` DML.
//!
//! Split cleanly into:
//! - [`provenance`]: stack-safe CTE/subquery table-provenance coalgebra (`collect_tables_from_sql_query_ast`),
//! - [`dml_target`]: single-statement `INSERT`/`UPDATE`/`DELETE` target & [`SqlWriteOp`] extraction,
//! - top-level [`SqlObjectNameError`], [`SqlAstError`], [`QualifiedTableRef`], [`NormalizedProbeCommand`],
//!   and `READ`/`PROBE` dispatch (`parse_normalized_probe_command`, `parse_read_or_probe_tables`).

mod dml_target;
mod provenance;

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use sqlparser::ast::{ObjectName, Statement};
use sqlparser::dialect::Dialect;
use sqlparser::keywords::Keyword;
use sqlparser::parser::Parser as SqlParser;
use sqlparser::tokenizer::{Token, Tokenizer};

use crate::backend::SqlDialectKind;
use crate::grammar_trie::{is_portable_sql_reserved_keyword, is_sqlite_reserved_keyword};
use crate::TableName;

pub use dml_target::{
    insert_has_destructive_conflict_clause, parse_single_write_qualified_target_and_op,
    parse_single_write_qualified_target_and_op_for_dialect,
    parse_single_write_statement_target_and_op,
    parse_single_write_statement_target_and_op_for_dialect, parse_single_write_target_table,
    SqlWriteOp,
};
pub use provenance::{
    collect_tables_from_sql_query_ast, collect_tables_from_sql_query_ast_for_dialect,
};

/// Closed structural error for `[schema.]table` identifier validation (`Stụd #122`).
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

/// Closed algebraic error domain for AST-level `READ`, `PROBE`, and `WRITE` validation (`Stụd #122`).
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
            Self::InvalidReadSql(msg)
            | Self::InvalidProbeSql(msg)
            | Self::InvalidWriteSql(msg)
            | Self::AuthorizerDenied(msg) => msg,
        }
    }
}

/// Schema-aware SQL relation reference (`[schema.]table`) preserving schema qualification across
/// `INSERT`, `UPDATE`, `DELETE`, and Steward precheck queries (`Stụd #122`).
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

    pub fn from_object_name_checked(
        name: &ObjectName,
        dialect: SqlDialectKind,
    ) -> Result<Self, SqlObjectNameError> {
        for ident in &name.0 {
            if ident.quote_style.is_none() {
                let is_reserved = match dialect {
                    SqlDialectKind::Sqlite => is_sqlite_reserved_keyword(&ident.value),
                    SqlDialectKind::Postgres | SqlDialectKind::MySql => {
                        is_portable_sql_reserved_keyword(&ident.value)
                    }
                };
                if is_reserved {
                    return Err(SqlObjectNameError::UnquotedReservedKeyword(
                        ident.value.clone(),
                    ));
                }
            }
        }
        let raw = Self::from_object_name(name)?;
        let fold_part = |idx: usize, part: String| match dialect {
            SqlDialectKind::Sqlite | SqlDialectKind::Postgres => {
                if name.0[idx].quote_style.is_none() {
                    part.to_lowercase()
                } else {
                    part
                }
            }
            SqlDialectKind::MySql => part,
        };
        let qref = match raw.schema {
            Some(sch) => Self {
                schema: Some(fold_part(0, sch)),
                table: fold_part(1, raw.table),
            },
            None => Self {
                schema: None,
                table: fold_part(0, raw.table),
            },
        };
        if dialect == SqlDialectKind::Sqlite && qref.table.to_ascii_lowercase().starts_with("sqlite_") {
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

    /// Canonical wire representation preserving case/special characters via ANSI `"..."` quoting
    /// whenever an identifier is not a bare lowercase `[a-z_][a-z0-9_]*` token, while emitting bare
    /// `"table"` / `"schema.table"` for lowercase identifiers so [`Self::parse_expected`] round-trips
    /// losslessly across SQLite, PostgreSQL, and MySQL.
    #[must_use]
    pub fn to_wire_target(&self) -> String {
        match &self.schema {
            Some(s) if !s.is_empty() => {
                format!(
                    "{}.{}",
                    Self::encode_wire_part(s, true),
                    Self::encode_wire_part(&self.table, true)
                )
            }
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

pub(super) fn strip_leading_sql_comments(mut s: &str) -> &str {
    loop {
        s = s.trim_start();
        if let Some(rest) = s.strip_prefix("--") {
            let Some(nl) = rest.find('\n') else { return "" };
            s = &rest[nl + 1..];
        } else if let Some(rest) = s.strip_prefix("/*") {
            let Some(end) = rest.find("*/") else { return s };
            s = &rest[end + 2..];
        } else {
            return s;
        }
    }
}

fn has_interior_semicolon_token(dialect: &dyn Dialect, sql: &str) -> bool {
    Tokenizer::new(dialect, sql).tokenize().map_or_else(
        |_| sql.trim_end_matches(';').contains(';'),
        |tokens| {
            let non_ws: Vec<Token> = tokens
                .into_iter()
                .filter(|t| !matches!(t, Token::Whitespace(_) | Token::EOF))
                .collect();
            non_ws
                .split_last()
                .is_some_and(|(_, init)| init.iter().any(|t| matches!(t, Token::SemiColon)))
        },
    )
}

/// Dialect-agnostic normalized `Mode::Probe` command (`SHOW TABLES;` or `DESCRIBE <table>;`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum NormalizedProbeCommand {
    ShowTables,
    DescribeTable(String),
}

pub fn parse_normalized_probe_command_typed_for_dialect(
    sql: &str,
    dialect: SqlDialectKind,
) -> Result<Option<NormalizedProbeCommand>, SqlAstError> {
    let trimmed = strip_leading_sql_comments(sql).trim();
    let first = trimmed
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .next()
        .unwrap_or("");
    if !first.eq_ignore_ascii_case("SHOW") && !first.eq_ignore_ascii_case("DESCRIBE") {
        return Ok(None);
    }
    let parser_dialect = dialect.sqlparser_dialect();
    if has_interior_semicolon_token(parser_dialect, trimmed) {
        return Err(SqlAstError::InvalidProbeSql(
            "multi-statement probe command is not permitted".to_string(),
        ));
    }
    let raw = Tokenizer::new(parser_dialect, trimmed)
        .tokenize()
        .map_err(|e| SqlAstError::InvalidProbeSql(e.to_string()))?;
    let non_ws: Vec<Token> = raw
        .into_iter()
        .filter(|t| !matches!(t, Token::Whitespace(_) | Token::EOF))
        .collect();
    let tokens = non_ws.strip_suffix(&[Token::SemiColon]).unwrap_or(&non_ws);
    if first.eq_ignore_ascii_case("SHOW") {
        return match tokens {
            [Token::Word(k1), Token::Word(k2)]
                if k1.quote_style.is_none()
                    && k2.quote_style.is_none()
                    && k1.value.eq_ignore_ascii_case("SHOW")
                    && k2.value.eq_ignore_ascii_case("TABLES") =>
            {
                Ok(Some(NormalizedProbeCommand::ShowTables))
            }
            _ => Err(SqlAstError::InvalidProbeSql(
                "expected `SHOW TABLES;`".to_string(),
            )),
        };
    }
    match tokens {
        [Token::Word(k1), Token::Word(tbl)]
            if k1.quote_style.is_none() && k1.value.eq_ignore_ascii_case("DESCRIBE") =>
        {
            if tbl.value.is_empty() {
                return Err(SqlAstError::InvalidProbeSql(
                    "empty table identifier in DESCRIBE".to_string(),
                ));
            }
            if tbl.quote_style.is_none() {
                let is_reserved = match dialect {
                    SqlDialectKind::Sqlite => is_sqlite_reserved_keyword(&tbl.value),
                    SqlDialectKind::Postgres | SqlDialectKind::MySql => {
                        is_portable_sql_reserved_keyword(&tbl.value)
                    }
                };
                if is_reserved {
                    return Err(SqlAstError::InvalidProbeSql(format!(
                        "reserved SQL keyword `{}` must be quoted in DESCRIBE",
                        tbl.value
                    )));
                }
            }
            let resolved =
                TableName::from_value_and_quote_style(&tbl.value, tbl.quote_style, dialect);
            Ok(Some(NormalizedProbeCommand::DescribeTable(
                resolved.into_inner(),
            )))
        }
        [Token::Word(k1), Token::SingleQuotedString(tbl)]
            if dialect == SqlDialectKind::Sqlite
                && k1.quote_style.is_none()
                && k1.value.eq_ignore_ascii_case("DESCRIBE")
                && !tbl.is_empty() =>
        {
            Ok(Some(NormalizedProbeCommand::DescribeTable(tbl.clone())))
        }
        _ => Err(SqlAstError::InvalidProbeSql(
            "expected `DESCRIBE <table>;`".to_string(),
        )),
    }
}

pub fn parse_normalized_probe_command_typed(
    sql: &str,
) -> Result<Option<NormalizedProbeCommand>, SqlAstError> {
    parse_normalized_probe_command_typed_for_dialect(sql, SqlDialectKind::Sqlite)
}

/// Parse a normalized `Mode::Probe` statement (`SHOW TABLES;` or `DESCRIBE <table>;`) under `dialect`.
pub fn parse_normalized_probe_command_for_dialect(
    sql: &str,
    dialect: SqlDialectKind,
) -> Result<Option<NormalizedProbeCommand>, String> {
    parse_normalized_probe_command_typed_for_dialect(sql, dialect).map_err(|e| e.to_string())
}

/// Parse a normalized `Mode::Probe` statement (`SHOW TABLES;` or `DESCRIBE <table>;`), returning
/// `Ok(None)` for non-probe SQL and `Err(...)` for malformed `SHOW`/`DESCRIBE` syntax, interior
/// semicolons, or unquoted SQLite reserved keywords in `DESCRIBE <ident>`.
pub fn parse_normalized_probe_command(sql: &str) -> Result<Option<NormalizedProbeCommand>, String> {
    parse_normalized_probe_command_typed(sql).map_err(|e| e.to_string())
}

pub fn parse_read_or_probe_tables_typed_for_dialect(
    sql: &str,
    dialect: SqlDialectKind,
) -> Result<BTreeSet<String>, SqlAstError> {
    let trimmed = strip_leading_sql_comments(sql).trim();
    if let Some(cmd) = parse_normalized_probe_command_typed_for_dialect(trimmed, dialect)? {
        return Ok(match cmd {
            NormalizedProbeCommand::ShowTables => BTreeSet::new(),
            NormalizedProbeCommand::DescribeTable(tbl) => match dialect {
                SqlDialectKind::Sqlite => BTreeSet::from([tbl.to_lowercase()]),
                SqlDialectKind::Postgres | SqlDialectKind::MySql => BTreeSet::from([tbl]),
            },
        });
    }
    let parser_dialect = dialect.sqlparser_dialect();
    let mut parser = SqlParser::new(parser_dialect)
        .try_with_sql(trimmed)
        .map_err(|e| SqlAstError::InvalidReadSql(e.to_string()))?;
    while parser.consume_token(&Token::SemiColon) {}
    if parser.parse_keyword(Keyword::PRAGMA) {
        return Err(SqlAstError::AuthorizerDenied(
            "raw PRAGMA is not permitted; use SHOW TABLES or DESCRIBE".to_string(),
        ));
    }
    let stmts = SqlParser::parse_sql(parser_dialect, trimmed)
        .map_err(|e| SqlAstError::InvalidReadSql(e.to_string()))?;
    if stmts.len() != 1 {
        return Err(SqlAstError::InvalidReadSql(format!(
            "expected 1 statement, got {}",
            stmts.len()
        )));
    }
    match &stmts[0] {
        Statement::Query(q) => collect_tables_from_sql_query_ast_for_dialect(q, dialect),
        Statement::Pragma { .. } => Err(SqlAstError::AuthorizerDenied(
            "raw PRAGMA is not permitted; use SHOW TABLES or DESCRIBE".to_string(),
        )),
        other => Err(SqlAstError::InvalidReadSql(format!(
            "only SELECT or normalized PROBE allowed, got {other:?}"
        ))),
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

/// Parse a `READ` or normalized `PROBE` SQL string and extract all referenced base tables.
///
/// Raw `PRAGMA` statements are unconditionally rejected (`ΔConcepts < 0`); callers must use
/// dialect-agnostic `SHOW TABLES;` or `DESCRIBE <table>;` for schema probes.
pub fn parse_read_or_probe_tables(sql: &str) -> Result<BTreeSet<String>, String> {
    parse_read_or_probe_tables_typed(sql).map_err(|e| e.to_string())
}
