//! Unified single-pass SQL parser, relation/CTE/alias binder, and optional [`TableSchema`]
//! validator (`bound_sql`) across SQLite, PostgreSQL, and MySQL.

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
    BoundReadQuery, BoundSqlStatement, BoundWriteStatement, InsertColumnCheck, NormalizedProbeCommand,
    QualifiedTableRef, SqlAstError, SqlBindError, SqlObjectNameError, SqlWriteOp, WriteScopeProbe,
};

use dml_binder::{bind_delete_ast, bind_insert_ast, bind_update_ast};
use expr_binder::{find_table_schema, is_reserved_unquoted_for_dialect};

fn tokenize_non_ws(dialect: &dyn Dialect, sql: &str) -> Result<Vec<Token>, String> {
    Tokenizer::new(dialect, sql)
        .tokenize()
        .map(|tokens| {
            tokens
                .into_iter()
                .filter(|t| !matches!(t, Token::Whitespace(_) | Token::EOF))
                .collect()
        })
        .map_err(|e| e.to_string())
}

fn is_probe_verb_word(tok: Option<&Token>) -> bool {
    matches!(
        tok,
        Some(Token::Word(w))
            if w.quote_style.is_none()
                && (w.value.eq_ignore_ascii_case("SHOW")
                    || w.value.eq_ignore_ascii_case("DESCRIBE"))
    )
}

fn parse_probe_tokens(
    non_ws: &[Token],
    dialect: SqlDialectKind,
) -> Result<Option<NormalizedProbeCommand>, SqlAstError> {
    let Some(Token::Word(first)) = non_ws.first() else {
        return Ok(None);
    };
    if first.quote_style.is_some()
        || (!first.value.eq_ignore_ascii_case("SHOW")
            && !first.value.eq_ignore_ascii_case("DESCRIBE"))
    {
        return Ok(None);
    }
    if non_ws
        .split_last()
        .is_some_and(|(_, init)| init.iter().any(|t| matches!(t, Token::SemiColon)))
    {
        return Err(SqlAstError::InvalidProbeSql(
            "multi-statement probe command is not permitted".to_string(),
        ));
    }
    let tokens = non_ws.strip_suffix(&[Token::SemiColon]).unwrap_or(non_ws);
    if first.value.eq_ignore_ascii_case("SHOW") {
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
            if tbl.quote_style.is_none() && is_reserved_unquoted_for_dialect(&tbl.value, dialect) {
                return Err(SqlAstError::InvalidProbeSql(format!(
                    "reserved SQL keyword `{}` must be quoted in DESCRIBE",
                    tbl.value
                )));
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
    let parser_dialect = dialect.sqlparser_dialect();
    match tokenize_non_ws(parser_dialect, sql) {
        Ok(non_ws) => parse_probe_tokens(&non_ws, dialect),
        Err(lex_err) => {
            let pre_quote = sql.split(['\'', '"', '`']).next().unwrap_or("");
            if tokenize_non_ws(parser_dialect, pre_quote)
                .ok()
                .is_some_and(|toks| is_probe_verb_word(toks.first()))
            {
                Err(SqlAstError::InvalidProbeSql(lex_err))
            } else {
                Ok(None)
            }
        }
    }
}

/// Single-pass SQL parser, CTE/alias/provenance binder, and optional [`TableSchema`] validator.
pub fn bind_sql_for_dialect(
    sql: &str,
    dialect: SqlDialectKind,
    schemas: Option<&[TableSchema]>,
) -> Result<BoundSqlStatement, SqlBindError> {
    let parser_dialect = dialect.sqlparser_dialect();
    let non_ws = match tokenize_non_ws(parser_dialect, sql) {
        Ok(toks) => toks,
        Err(lex_err) => {
            let pre_quote = sql.split(['\'', '"', '`']).next().unwrap_or("");
            if tokenize_non_ws(parser_dialect, pre_quote)
                .ok()
                .is_some_and(|toks| is_probe_verb_word(toks.first()))
            {
                return Err(SqlBindError::Probe(lex_err));
            }
            return Err(SqlBindError::Syntax(lex_err));
        }
    };
    if non_ws.is_empty() {
        return Err(SqlBindError::EmptySql);
    }
    let active_schemas = schemas.filter(|s| !s.is_empty());

    if let Some(cmd) =
        parse_probe_tokens(&non_ws, dialect).map_err(|e| SqlBindError::Probe(e.detail().to_string()))?
    {
        if let (NormalizedProbeCommand::DescribeTable(tbl), Some(sc_list)) = (&cmd, active_schemas)
        {
            let target = TableName::for_dialect(tbl, dialect);
            if find_table_schema(sc_list, &target, dialect).is_none() {
                return Err(SqlBindError::Schema(format!(
                    "Unknown table `{tbl}` in DESCRIBE"
                )));
            }
        }
        return Ok(BoundSqlStatement::Probe(cmd));
    }

    let mut parser = SqlParser::new(parser_dialect)
        .try_with_sql(sql)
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
        Statement::Query(q) => Ok(BoundSqlStatement::Read(bind_query_ast(
            q,
            dialect,
            active_schemas,
        )?)),
        Statement::Insert(ins) => Ok(BoundSqlStatement::Write(bind_insert_ast(
            ins,
            dialect,
            active_schemas,
        )?)),
        Statement::Update {
            table,
            assignments,
            from,
            selection,
            ..
        } => Ok(BoundSqlStatement::Write(bind_update_ast(
            table,
            assignments,
            from.as_ref(),
            selection.as_ref(),
            dialect,
            active_schemas,
        )?)),
        Statement::Delete(del) => Ok(BoundSqlStatement::Write(bind_delete_ast(
            del,
            dialect,
            active_schemas,
        )?)),
        Statement::Pragma { .. } => Err(SqlBindError::PragmaDenied),
        other => Err(SqlBindError::UnsupportedStatement(format!("{other:?}"))),
    }
}
