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

use crate::schema::TableSchema;
use sqlparser::ast::{Insert, OnConflictAction, OnInsert, SqliteOnConflict, Statement};
use sqlparser::dialect::Dialect;
use sqlparser::keywords::Keyword;
use sqlparser::parser::Parser as SqlParser;
use sqlparser::tokenizer::{Token, Tokenizer};

use crate::backend::SqlDialectKind;
use crate::TableName;

pub use dml_binder::extract_dml_literal_write_relations;
pub(crate) use expr_binder::{infer_result_type, widen_non_null_types, ExprResultType};
pub use query_binder::bind_query_ast;
pub(crate) use scope_cols::UsingProjection;
pub use types::{
    BoundReadQuery, BoundSqlStatement, BoundWriteStatement, InsertColumnCheck,
    NormalizedProbeCommand, QualifiedTableRef, SqlAstError, SqlBindError, SqlObjectNameError,
    SqlWriteOp, WriteScopeProbe,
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
        let mut args = tokens[1..].iter().peekable();
        let keyword = |token: &Token, expected: &str| matches!(token, Token::Word(word)
            if word.quote_style.is_none() && word.value.eq_ignore_ascii_case(expected));
        let invalid = || SqlAstError::InvalidProbeSql(
            "expected SHOW TABLES [LIKE '<pattern>'] [LIMIT 1..40] [OFFSET 0..100000]".into());
        if args.next_if(|token| keyword(token, "TABLES")).is_none() { return Err(invalid()); }
        let like_pattern = if args.next_if(|token| keyword(token, "LIKE")).is_some() {
            let Some(Token::SingleQuotedString(pattern)) = args.next() else { return Err(invalid()); };
            if pattern.is_empty() || pattern.chars().count() > 64 || pattern.chars().any(char::is_control) {
                return Err(invalid());
            }
            Some(pattern.clone())
        } else { None };
        let mut number = |clause, min, max| {
            if args.next_if(|token| keyword(token, clause)).is_none() { return Ok(None); }
            let Some(Token::Number(raw, false)) = args.next() else { return Err(invalid()); };
            raw.parse::<usize>().ok().filter(|num| (min..=max).contains(num)).map(Some).ok_or_else(invalid)
        };
        let limit = number("LIMIT", 1, crate::session::MAX_SHOW_TABLES_PAGE_ROWS)?;
        let offset = number("OFFSET", 0, crate::session::MAX_SHOW_TABLES_OFFSET)?;
        if args.next().is_some() { return Err(invalid()); }
        return Ok(Some(NormalizedProbeCommand::ShowTables { like_pattern, limit, offset }));
    }
    let Some((Token::Word(k1), rest)) = tokens.split_first() else {
        return Err(SqlAstError::InvalidProbeSql(
            "expected `DESCRIBE <table>;`".to_string(),
        ));
    };
    if k1.quote_style.is_some() || !k1.value.eq_ignore_ascii_case("DESCRIBE") || rest.is_empty() {
        return Err(SqlAstError::InvalidProbeSql(
            "expected `DESCRIBE <table>;`".to_string(),
        ));
    }
    let mut tables = Vec::new();
    for item in rest.split(|t| matches!(t, Token::Comma)) {
        match item {
            [Token::Word(prefix), Token::Word(ident)] if prefix.quote_style.is_none()
                && prefix.value == "E" && ident.quote_style == Some('"') => {
                tables.push(TableName::decode_escaped_probe_ident(&ident.value).ok_or_else(||
                    SqlAstError::InvalidProbeSql("invalid escaped multiline DESCRIBE identifier".into()))?);
            }
            [Token::Word(tbl)] => {
                if tbl.value.is_empty() {
                    return Err(SqlAstError::InvalidProbeSql(
                        "empty table identifier in DESCRIBE".to_string(),
                    ));
                }
                if tbl.quote_style.is_none()
                    && is_reserved_unquoted_for_dialect(&tbl.value, dialect)
                {
                    return Err(SqlAstError::InvalidProbeSql(format!(
                        "reserved SQL keyword `{}` must be quoted in DESCRIBE",
                        tbl.value
                    )));
                }
                let resolved =
                    TableName::from_value_and_quote_style(&tbl.value, tbl.quote_style, dialect);
                tables.push(resolved.into_inner());
            }
            [Token::SingleQuotedString(tbl)]
                if dialect == SqlDialectKind::Sqlite && !tbl.is_empty() =>
            {
                tables.push(tbl.clone());
            }
            _ => {
                return Err(SqlAstError::InvalidProbeSql(
                    "expected `DESCRIBE <table>[, <table> ...];`".to_string(),
                ));
            }
        }
    }
    Ok(Some(NormalizedProbeCommand::DescribeTables(tables)))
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

/// Whether a standalone string is SQL, including statements the portable execution policy rejects.
/// SQLParser also accepts ordinary imperatives beginning with "show" as SHOW VARIABLE.
pub fn is_sql_utterance(input:&str,dialect:SqlDialectKind)->bool {
    parse_normalized_probe_command_typed_for_dialect(input,dialect).is_ok_and(|probe|probe.is_some())
        || sqlparser::parser::Parser::parse_sql(dialect.sqlparser_dialect(),input).is_ok_and(|stmts|
            stmts.iter().any(|s|!matches!(s,sqlparser::ast::Statement::ShowVariable{..})))
}

/// Single-pass SQL parser, CTE/alias/provenance binder, and optional [`TableSchema`] validator.
pub fn bind_sql_for_dialect(
    sql: &str,
    dialect: SqlDialectKind,
    schemas: Option<&[TableSchema]>,
) -> Result<BoundSqlStatement, SqlBindError> {
    let statement = inspect_sql_for_dialect(sql, dialect, schemas)?;
    if matches!(&statement, BoundSqlStatement::Write(write) if write.insert_columns.as_ref().is_some_and(|check| check.has_destructive_conflict_clause))
    {
        return Err(SqlBindError::DestructiveUpsert);
    }
    if let (BoundSqlStatement::Write(write), Some(catalog)) = (&statement, schemas) {
        let name = TableName::for_dialect(&write.target.table, dialect);
        if find_table_schema(catalog, &name, dialect)
            .is_some_and(|schema| schema.relation_kind == crate::schema::RelationKind::View)
        {
            return Err(SqlBindError::ReadOnlyView(name.into_inner()));
        }
    }
    Ok(statement)
}

/// Inspect a single statement, retaining destructive INSERT conflict policy for forensic callers.
pub fn inspect_sql_for_dialect(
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

    if let Some(cmd) = parse_probe_tokens(&non_ws, dialect)
        .map_err(|e| SqlBindError::Probe(e.detail().to_string()))?
    {
        if let (NormalizedProbeCommand::DescribeTables(tbls), Some(sc_list)) = (&cmd, active_schemas)
        {
            for tbl in tbls {
                let target = TableName::for_dialect(tbl, dialect);
                if find_table_schema(sc_list, &target, dialect).is_none() {
                    return Err(SqlBindError::Schema(format!(
                        "Unknown table `{tbl}` in DESCRIBE"
                    )));
                }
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
    // sqlparser 0.52 parses a leading WITH as a Query, excluding DELETE. Bind the
    // lexical CTE scope once and dispatch the body to the actual statement binder.
    let with = if parser.parse_keyword(Keyword::WITH) {
        Some(sqlparser::ast::With {
            recursive: parser.parse_keyword(Keyword::RECURSIVE),
            cte_tables: parser
                .parse_comma_separated(SqlParser::parse_cte)
                .map_err(|e| SqlBindError::Syntax(e.to_string()))?,
        })
    } else {
        None
    };
    if with.is_some() && parser.peek_token().token == Token::SemiColon {
        return Err(SqlBindError::Syntax("expected statement after CTE".into()));
    }
    let mut stmts = parser
        .parse_statements()
        .map_err(|e| SqlBindError::Syntax(e.to_string()))?;
    if stmts.len() != 1 {
        return Err(SqlBindError::StatementCount(stmts.len()));
    }

    match &mut stmts[0] {
        Statement::Query(q) => {
            if with.is_some() && q.with.is_some() {
                return Err(SqlBindError::Syntax("duplicate WITH clause".into()));
            }
            if with.is_some() {
                q.with = with;
            }
            Ok(BoundSqlStatement::Read(bind_query_ast(
                q,
                dialect,
                active_schemas,
            )?))
        }
        Statement::Insert(ins) => Ok(BoundSqlStatement::Write(bind_insert_ast(
            ins,
            dialect,
            active_schemas,
            with.as_ref(),
        )?)),
        Statement::Update {
            table,
            assignments,
            from,
            selection,
            returning,
            ..
        } => Ok(BoundSqlStatement::Write(bind_update_ast(
            table,
            assignments,
            from.as_ref(),
            selection.as_ref(),
            returning.as_deref(),
            query_binder::QueryBinder::new(dialect, active_schemas),
            with.as_ref(),
        )?)),
        Statement::Delete(del) => Ok(BoundSqlStatement::Write(bind_delete_ast(
            del,
            dialect,
            active_schemas,
            with.as_ref(),
        )?)),
        Statement::Pragma { .. } => Err(SqlBindError::PragmaDenied),
        other => Err(SqlBindError::UnsupportedStatement(format!("{other:?}"))),
    }
}
