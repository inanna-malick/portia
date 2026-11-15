//! Unified single-pass SQL parser, relation/CTE/alias binder, and optional [`TableSchema`]
//! validator (`bound_sql`) across SQLite, PostgreSQL, and MySQL (`Stụds #122–#124`).

mod dml_binder;
mod expr_binder;
mod query_binder;
mod scope_cols;
mod select_binder;
mod types;

#[cfg(test)]
mod tests;

use portia_core::TableSchema;
use sqlparser::ast::{Insert, OnConflictAction, OnInsert, SqliteOnConflict, Statement};
use sqlparser::dialect::Dialect;
use sqlparser::keywords::Keyword;
use sqlparser::parser::Parser as SqlParser;
use sqlparser::tokenizer::{Token, Tokenizer};

use crate::backend::SqlDialectKind;
use crate::TableName;

pub use query_binder::bind_query_ast;
pub use types::{
    BoundReadQuery, BoundSqlStatement, BoundWriteStatement, NormalizedProbeCommand,
    QualifiedTableRef, SqlAstError, SqlBindError, SqlObjectNameError, SqlWriteOp, WriteScopeProbe,
};

use dml_binder::{bind_delete_ast, bind_insert_ast, bind_update_ast};
use expr_binder::{find_table_schema, is_reserved_unquoted_for_dialect};

pub(crate) fn strip_leading_sql_comments(mut s: &str) -> &str {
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

/// Returns `true` if `ins` carries a row-mutating or row-deleting conflict clause.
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

/// Parse a normalized `Mode::Probe` statement (`SHOW TABLES;` or `DESCRIBE <table>;`) under `dialect`.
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
            _ => Err(SqlAstError::InvalidProbeSql("expected `SHOW TABLES;`".to_string())),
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
            if tbl.quote_style.is_none() && is_reserved_unquoted_for_dialect(&tbl.value, dialect) {
                return Err(SqlAstError::InvalidProbeSql(format!(
                    "reserved SQL keyword `{}` must be quoted in DESCRIBE",
                    tbl.value
                )));
            }
            let resolved =
                TableName::from_value_and_quote_style(&tbl.value, tbl.quote_style, dialect);
            Ok(Some(NormalizedProbeCommand::DescribeTable(resolved.into_inner())))
        }
        [Token::Word(k1), Token::SingleQuotedString(tbl)]
            if dialect == SqlDialectKind::Sqlite
                && k1.quote_style.is_none()
                && k1.value.eq_ignore_ascii_case("DESCRIBE")
                && !tbl.is_empty() =>
        {
            Ok(Some(NormalizedProbeCommand::DescribeTable(tbl.clone())))
        }
        _ => Err(SqlAstError::InvalidProbeSql("expected `DESCRIBE <table>;`".to_string())),
    }
}

/// Single-pass SQL parser, CTE/alias/provenance binder, and optional [`TableSchema`] validator.
pub fn bind_sql_for_dialect(
    sql: &str,
    dialect: SqlDialectKind,
    schemas: Option<&[TableSchema]>,
) -> Result<BoundSqlStatement, SqlBindError> {
    let trimmed = strip_leading_sql_comments(sql).trim();
    if trimmed.is_empty() {
        return Err(SqlBindError::EmptySql);
    }
    let active_schemas = schemas.filter(|s| !s.is_empty());

    if let Some(cmd) = parse_normalized_probe_command_typed_for_dialect(trimmed, dialect)
        .map_err(|e| SqlBindError::Probe(e.detail().to_string()))?
    {
        if let (NormalizedProbeCommand::DescribeTable(tbl), Some(sc_list)) = (&cmd, active_schemas)
        {
            let target = TableName::for_dialect(tbl, dialect);
            if find_table_schema(sc_list, &target, dialect).is_none() {
                return Err(SqlBindError::Schema(format!("Unknown table `{tbl}` in DESCRIBE")));
            }
        }
        return Ok(BoundSqlStatement::Probe(cmd));
    }

    let mut parser = SqlParser::new(dialect.sqlparser_dialect())
        .try_with_sql(trimmed)
        .map_err(|e| SqlBindError::Syntax(e.to_string()))?;
    while parser.consume_token(&Token::SemiColon) {}
    if parser.peek_token().token == Token::EOF {
        return Err(SqlBindError::StatementCount(0));
    }
    if parser.parse_keyword(Keyword::PRAGMA) {
        return Err(SqlBindError::PragmaDenied);
    }
    let stmts = parser
        .parse_statements()
        .map_err(|e| SqlBindError::Syntax(e.to_string()))?;
    if stmts.len() != 1 {
        return Err(SqlBindError::StatementCount(stmts.len()));
    }

    match &stmts[0] {
        Statement::Query(q) => Ok(BoundSqlStatement::Read(bind_query_ast(q, dialect, active_schemas)?)),
        Statement::Insert(ins) => Ok(BoundSqlStatement::Write(bind_insert_ast(ins, dialect, active_schemas)?)),
        Statement::Update { table, assignments, from, selection, .. } => Ok(
            BoundSqlStatement::Write(bind_update_ast(
                table,
                assignments,
                from.as_ref(),
                selection.as_ref(),
                dialect,
                active_schemas,
            )?),
        ),
        Statement::Delete(del) => Ok(BoundSqlStatement::Write(bind_delete_ast(del, dialect, active_schemas)?)),
        Statement::Pragma { .. } => Err(SqlBindError::PragmaDenied),
        other => Err(SqlBindError::UnsupportedStatement(format!("{other:?}"))),
    }
}
