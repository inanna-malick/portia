//! `sqlparser::ast` table-provenance extraction for `READ`/`PROBE` queries and single-target `WRITE` DML.
//!
//! `collect_tables_from_sql_query_ast` composes [`sqlparser::ast::Visit`] as a 1-step scope coalgebra
//! driven by [`portia_core::hylo::try_expand_and_collapse`], walking all `Expr` / `WindowType` /
//! `TableFactor` variants while tracking exact lexical CTE scopes downward per `Query`.

use std::collections::BTreeSet;
use std::ops::ControlFlow;
use std::rc::Rc;

use portia_core::hylo::{try_expand_and_collapse, PartiallyApplied, RoseFrame};
use serde::{Deserialize, Serialize};
use sqlparser::ast::{FromTable, ObjectName, Query, SetExpr, Statement, TableFactor, Visit, Visitor};
use sqlparser::dialect::SQLiteDialect;
use sqlparser::parser::Parser as SqlParser;
use sqlparser::tokenizer::{Token, Tokenizer};

use crate::grammar_trie::is_sqlite_reserved_keyword;

fn validated_table_leaf_lower(name: &ObjectName, err_prefix: &str) -> Result<String, String> {
    for ident in &name.0 {
        if ident.quote_style.is_none() && is_sqlite_reserved_keyword(&ident.value) {
            return Err(format!("{err_prefix}: reserved SQLite keyword `{}` must be quoted", ident.value));
        }
    }
    Ok(name.0.last().map(|i| i.value.to_lowercase()).unwrap_or_default())
}

#[derive(Clone)]
struct QueryScopeSeed {
    query: Query,
    ctes_in_scope: Rc<BTreeSet<String>>,
}

#[derive(Default)]
struct DirectQueryScopeVisitor {
    nested_query_depth: usize,
    direct_tables: BTreeSet<String>,
    child_queries: Vec<Query>,
}

impl Visitor for DirectQueryScopeVisitor {
    type Break = String;
    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<Self::Break> {
        if self.nested_query_depth == 0 {
            self.child_queries.push(query.clone());
        }
        self.nested_query_depth += 1;
        ControlFlow::Continue(())
    }
    fn post_visit_query(&mut self, _query: &Query) -> ControlFlow<Self::Break> {
        self.nested_query_depth = self.nested_query_depth.saturating_sub(1);
        ControlFlow::Continue(())
    }
    fn pre_visit_relation(&mut self, relation: &ObjectName) -> ControlFlow<Self::Break> {
        if self.nested_query_depth == 0 {
            match validated_table_leaf_lower(relation, "InvalidReadSQL") {
                Ok(leaf) if !leaf.is_empty() && !leaf.starts_with("sqlite_") => {
                    self.direct_tables.insert(leaf);
                }
                Ok(_) => {}
                Err(err) => return ControlFlow::Break(err),
            }
        }
        ControlFlow::Continue(())
    }
}

fn collect_set_expr_table_shorthand(set_expr: &SetExpr, out: &mut BTreeSet<String>) -> Result<(), String> {
    match set_expr {
        SetExpr::Table(tbl) => {
            if let Some(raw_name) = &tbl.table_name {
                if is_sqlite_reserved_keyword(raw_name) {
                    return Err(format!("InvalidReadSQL: reserved SQLite keyword `{raw_name}` must be quoted"));
                }
                let lower = raw_name.to_lowercase();
                if !lower.is_empty() && !lower.starts_with("sqlite_") {
                    out.insert(lower);
                }
            }
            Ok(())
        }
        SetExpr::SetOperation { left, right, .. } => {
            collect_set_expr_table_shorthand(left, out)?;
            collect_set_expr_table_shorthand(right, out)
        }
        SetExpr::Select(_) | SetExpr::Query(_) | SetExpr::Values(_) | SetExpr::Insert(_) | SetExpr::Update(_) => Ok(()),
    }
}

fn expand_query_scope(seed: QueryScopeSeed) -> Result<RoseFrame<BTreeSet<String>, QueryScopeSeed>, String> {
    let Query {
        with, body, order_by, limit, limit_by, offset, fetch, locks, for_clause, settings, format_clause,
    } = seed.query;
    let mut scoped_ctes: BTreeSet<String> = (*seed.ctes_in_scope).clone();
    let mut children: Vec<QueryScopeSeed> = Vec::new();
    if let Some(with_clause) = with {
        for cte in &with_clause.cte_tables {
            scoped_ctes.insert(cte.alias.name.value.to_lowercase());
        }
        let cte_env = Rc::new(scoped_ctes.clone());
        for cte in with_clause.cte_tables {
            children.push(QueryScopeSeed { query: *cte.query, ctes_in_scope: Rc::clone(&cte_env) });
        }
    }
    let mut visitor = DirectQueryScopeVisitor::default();
    collect_set_expr_table_shorthand(&body, &mut visitor.direct_tables)?;
    let visit_flow = (|| -> ControlFlow<String> {
        body.visit(&mut visitor)?;
        order_by.visit(&mut visitor)?;
        limit.visit(&mut visitor)?;
        limit_by.visit(&mut visitor)?;
        offset.visit(&mut visitor)?;
        fetch.visit(&mut visitor)?;
        locks.visit(&mut visitor)?;
        for_clause.visit(&mut visitor)?;
        settings.visit(&mut visitor)?;
        format_clause.visit(&mut visitor)
    })();
    if let ControlFlow::Break(err) = visit_flow {
        return Err(err);
    }
    visitor.direct_tables.retain(|tbl| !scoped_ctes.contains(tbl));
    let body_env = Rc::new(scoped_ctes);
    for child_query in visitor.child_queries {
        children.push(QueryScopeSeed { query: child_query, ctes_in_scope: Rc::clone(&body_env) });
    }
    Ok(RoseFrame { label: visitor.direct_tables, children })
}

/// Stack-safely extract all referenced base user tables from a parsed [`sqlparser::ast::Query`],
/// preserving lexical CTE shadowing (`WITH users AS (SELECT * FROM users)`) and excluding `sqlite_*`.
pub fn collect_tables_from_sql_query_ast(query: &Query) -> Result<BTreeSet<String>, String> {
    let root = QueryScopeSeed { query: query.clone(), ctes_in_scope: Rc::new(BTreeSet::new()) };
    try_expand_and_collapse::<RoseFrame<BTreeSet<String>, PartiallyApplied>, QueryScopeSeed, BTreeSet<String>, String>(
        root,
        expand_query_scope,
        |mut frame| {
            for child_tables in frame.children {
                frame.label.extend(child_tables);
            }
            Ok(frame.label)
        },
    )
}

/// Strongly-typed SQL `WRITE` DML operation (`INSERT`, `UPDATE`, `DELETE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum SqlWriteOp { Insert, Update, Delete }

impl SqlWriteOp {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self { Self::Insert => "INSERT", Self::Update => "UPDATE", Self::Delete => "DELETE" }
    }
}

impl std::fmt::Display for SqlWriteOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(self.as_str()) }
}

fn strip_leading_sql_comments(mut s: &str) -> &str {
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

fn unquote_sqlite_pragma_ident(raw: &str) -> String {
    let t = raw.trim();
    for (open, close) in [('"', '"'), ('\'', '\''), ('`', '`'), ('[', ']')] {
        if t.len() >= 2 && t.starts_with(open) && t.ends_with(close) {
            let body = &t[1..t.len() - 1];
            return if open == '[' { body.to_string() } else { body.replace(&format!("{open}{open}"), &open.to_string()) };
        }
    }
    t.to_string()
}

fn extract_pragma_target_table(pragma_sql: &str) -> Result<Option<String>, String> {
    let body = pragma_sql.trim().trim_end_matches(';').trim();
    let Some(after_pragma) = body.get("PRAGMA".len()..).map(str::trim_start) else { return Ok(None) };
    let lower = after_pragma.to_ascii_lowercase();
    let Some((pos, len)) = lower
        .find("table_info").map(|i| (i, "table_info".len()))
        .or_else(|| lower.find("table_xinfo").map(|i| (i, "table_xinfo".len())))
    else {
        return Ok(None);
    };
    let prefix = after_pragma[..pos].trim();
    if !prefix.is_empty() && !prefix.ends_with('.') {
        return Ok(None);
    }
    let tail = after_pragma[pos + len..].trim_start();
    let Some(arg) = tail.strip_prefix('(').and_then(|s| s.strip_suffix(')').map(str::trim)).or_else(|| tail.strip_prefix('=').map(str::trim)) else {
        return Ok(None);
    };
    if !matches!(arg.chars().next(), Some('"' | '\'' | '`' | '[')) && is_sqlite_reserved_keyword(arg) {
        return Err(format!("InvalidReadSQL: reserved SQLite keyword `{arg}` must be quoted in PRAGMA"));
    }
    let unquoted = unquote_sqlite_pragma_ident(arg).to_lowercase();
    Ok((!unquoted.is_empty()).then_some(unquoted))
}

fn has_interior_semicolon_token(dialect: &SQLiteDialect, sql: &str) -> bool {
    Tokenizer::new(dialect, sql).tokenize().map_or_else(
        |_| sql.trim_end_matches(';').contains(';'),
        |tokens| {
            let non_ws: Vec<Token> = tokens.into_iter().filter(|t| !matches!(t, Token::Whitespace(_) | Token::EOF)).collect();
            non_ws.split_last().is_some_and(|(_, init)| init.iter().any(|t| matches!(t, Token::SemiColon)))
        },
    )
}

/// Dialect-agnostic normalized `Mode::Probe` command (`SHOW TABLES;` or `DESCRIBE <table>;`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum NormalizedProbeCommand { ShowTables, DescribeTable(String) }

/// Parse a normalized `Mode::Probe` statement (`SHOW TABLES;` or `DESCRIBE <table>;`), returning
/// `Ok(None)` for non-probe SQL and `Err(...)` for malformed `SHOW`/`DESCRIBE` syntax, interior
/// semicolons, or unquoted SQLite reserved keywords in `DESCRIBE <ident>`.
pub fn parse_normalized_probe_command(sql: &str) -> Result<Option<NormalizedProbeCommand>, String> {
    let trimmed = strip_leading_sql_comments(sql).trim();
    let first = trimmed.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).next().unwrap_or("");
    if !first.eq_ignore_ascii_case("SHOW") && !first.eq_ignore_ascii_case("DESCRIBE") {
        return Ok(None);
    }
    let dialect = SQLiteDialect {};
    if has_interior_semicolon_token(&dialect, trimmed) {
        return Err("InvalidProbeSQL: multi-statement probe command is not permitted".to_string());
    }
    let raw = Tokenizer::new(&dialect, trimmed).tokenize().map_err(|e| format!("InvalidProbeSQL: {e}"))?;
    let non_ws: Vec<Token> = raw.into_iter().filter(|t| !matches!(t, Token::Whitespace(_) | Token::EOF)).collect();
    let tokens = non_ws.strip_suffix(&[Token::SemiColon]).unwrap_or(&non_ws);
    if first.eq_ignore_ascii_case("SHOW") {
        return match tokens {
            [Token::Word(k1), Token::Word(k2)]
                if k1.quote_style.is_none() && k2.quote_style.is_none()
                    && k1.value.eq_ignore_ascii_case("SHOW") && k2.value.eq_ignore_ascii_case("TABLES") =>
            {
                Ok(Some(NormalizedProbeCommand::ShowTables))
            }
            _ => Err("InvalidProbeSQL: expected `SHOW TABLES;`".to_string()),
        };
    }
    match tokens {
        [Token::Word(k1), Token::Word(tbl)] if k1.quote_style.is_none() && k1.value.eq_ignore_ascii_case("DESCRIBE") => {
            if tbl.value.is_empty() {
                return Err("InvalidProbeSQL: empty table identifier in DESCRIBE".to_string());
            }
            if tbl.quote_style.is_none() && is_sqlite_reserved_keyword(&tbl.value) {
                return Err(format!("InvalidProbeSQL: reserved SQLite keyword `{}` must be quoted in DESCRIBE", tbl.value));
            }
            Ok(Some(NormalizedProbeCommand::DescribeTable(tbl.value.clone())))
        }
        [Token::Word(k1), Token::SingleQuotedString(tbl)]
            if k1.quote_style.is_none() && k1.value.eq_ignore_ascii_case("DESCRIBE") && !tbl.is_empty() =>
        {
            Ok(Some(NormalizedProbeCommand::DescribeTable(tbl.clone())))
        }
        _ => Err("InvalidProbeSQL: expected `DESCRIBE <table>;`".to_string()),
    }
}

/// Parse a `READ` or `PROBE` SQL string and extract all referenced base tables.
pub fn parse_read_or_probe_tables(sql: &str) -> Result<BTreeSet<String>, String> {
    let trimmed = strip_leading_sql_comments(sql).trim();
    if let Some(cmd) = parse_normalized_probe_command(trimmed)? {
        return Ok(match cmd {
            NormalizedProbeCommand::ShowTables => BTreeSet::new(),
            NormalizedProbeCommand::DescribeTable(tbl) => BTreeSet::from([tbl.to_lowercase()]),
        });
    }
    let upper = trimmed.to_ascii_uppercase();
    let dialect = SQLiteDialect {};
    if upper.starts_with("PRAGMA ") || upper.starts_with("PRAGMA\t") || upper.starts_with("PRAGMA\n") {
        if has_interior_semicolon_token(&dialect, trimmed) {
            return Err("InvalidReadSQL: multi-statement PRAGMA is not permitted".to_string());
        }
        return Ok(extract_pragma_target_table(trimmed)?.into_iter().collect());
    }
    let stmts = SqlParser::parse_sql(&dialect, trimmed).map_err(|e| format!("InvalidReadSQL: {e}"))?;
    if stmts.len() != 1 {
        return Err(format!("InvalidReadSQL: expected 1 statement, got {}", stmts.len()));
    }
    match &stmts[0] {
        Statement::Query(q) => collect_tables_from_sql_query_ast(q),
        other => Err(format!("InvalidReadSQL: only SELECT or PRAGMA allowed, got {other:?}")),
    }
}

fn extract_dml_target_from_table_factor(factor: &TableFactor) -> Result<Option<String>, String> {
    match factor {
        TableFactor::Table { name, .. } => {
            let leaf = validated_table_leaf_lower(name, "InvalidWriteSQL")?;
            Ok((!leaf.is_empty() && !leaf.starts_with("sqlite_")).then_some(leaf))
        }
        TableFactor::NestedJoin { table_with_joins, .. } => {
            extract_dml_target_from_table_factor(&table_with_joins.relation)
        }
        _ => Ok(None),
    }
}

/// Parse a single `WRITE` statement (`INSERT`, `UPDATE`, `DELETE`) and extract `(target_table_lower, write_op)`.
pub fn parse_single_write_statement_target_and_op(sql: &str) -> Result<(String, SqlWriteOp), String> {
    let trimmed = strip_leading_sql_comments(sql).trim();
    let stmts = SqlParser::parse_sql(&SQLiteDialect {}, trimmed).map_err(|e| format!("InvalidWriteSQL: {e}"))?;
    if stmts.len() != 1 {
        return Err(format!("InvalidWriteSQL: expected 1 DML statement, got {}", stmts.len()));
    }
    match &stmts[0] {
        Statement::Insert(ins) => Ok((validated_table_leaf_lower(&ins.table_name, "InvalidWriteSQL")?, SqlWriteOp::Insert)),
        Statement::Update { table, .. } => {
            let tbl = extract_dml_target_from_table_factor(&table.relation)?.ok_or("InvalidWriteSQL: missing UPDATE target table")?;
            Ok((tbl, SqlWriteOp::Update))
        }
        Statement::Delete(del) => {
            let mut set = BTreeSet::new();
            for twj in &del.tables {
                set.insert(validated_table_leaf_lower(twj, "InvalidWriteSQL")?);
            }
            let (FromTable::WithFromKeyword(list) | FromTable::WithoutKeyword(list)) = &del.from;
            for twj in list {
                if let Some(leaf) = extract_dml_target_from_table_factor(&twj.relation)? {
                    set.insert(leaf);
                }
            }
            let tbl = set.into_iter().next().ok_or("InvalidWriteSQL: missing DELETE target table")?;
            Ok((tbl, SqlWriteOp::Delete))
        }
        other => Err(format!("InvalidWriteSQL: only INSERT/UPDATE/DELETE permitted, got {other:?}")),
    }
}

/// Parse a single `WRITE` statement (`INSERT`, `UPDATE`, `DELETE`) and extract the lowercase target table name.
pub fn parse_single_write_target_table(sql: &str) -> Result<String, String> {
    parse_single_write_statement_target_and_op(sql).map(|(tbl, _)| tbl)
}
