//! `sqlparser::ast` table-provenance extraction for `READ`/`PROBE` queries and single-target `WRITE` DML.
//!
//! `collect_tables_from_sql_query_ast` composes [`sqlparser::ast::Visit`] as a 1-step scope coalgebra
//! driven by [`portia_core::hylo::try_expand_and_collapse`], walking all `Expr` / `WindowType` /
//! `TableFactor` variants while expanding only referenced CTEs in their definition-site lexical scope.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::ControlFlow;
use std::rc::Rc;

use portia_core::hylo::{try_expand_and_collapse, PartiallyApplied, RoseFrame};
use serde::{Deserialize, Serialize};
use sqlparser::ast::{FromTable, ObjectName, Query, SetExpr, Statement, TableFactor, Visit, Visitor};
use sqlparser::dialect::SQLiteDialect;
use sqlparser::keywords::Keyword;
use sqlparser::parser::Parser as SqlParser;
use sqlparser::tokenizer::{Token, Tokenizer};

use crate::grammar_trie::is_sqlite_reserved_keyword;

/// Schema-aware SQL relation reference (`[schema.]table`) preserving schema qualification across
/// `INSERT`, `UPDATE`, `DELETE`, and Steward precheck queries (`Stụd #122`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct QualifiedTableRef {
    pub schema: Option<String>,
    pub table: String,
}

impl QualifiedTableRef {
    pub fn from_object_name(name: &ObjectName) -> Result<Self, String> {
        match name.0.as_slice() {
            [] => Err("InvalidWriteSQL: empty table identifier".to_string()),
            [tbl] if !tbl.value.is_empty() => Ok(Self {
                schema: None,
                table: tbl.value.clone(),
            }),
            [sch, tbl] if !sch.value.is_empty() && !tbl.value.is_empty() => Ok(Self {
                schema: Some(sch.value.clone()),
                table: tbl.value.clone(),
            }),
            [_] | [_, _] => Err("InvalidWriteSQL: empty schema or table identifier".to_string()),
            parts => Err(format!(
                "InvalidWriteSQL: expected [schema.]table, got {} identifier parts",
                parts.len()
            )),
        }
    }

    pub(crate) fn from_sqlite_object_name(name: &ObjectName, err_prefix: &str) -> Result<Self, String> {
        for ident in &name.0 {
            if ident.quote_style.is_none() && is_sqlite_reserved_keyword(&ident.value) {
                return Err(format!(
                    "{err_prefix}: reserved SQLite keyword `{}` must be quoted",
                    ident.value
                ));
            }
        }
        let mut qref = Self::from_object_name(name)?;
        if let Some(s) = &mut qref.schema {
            *s = s.to_lowercase();
        }
        qref.table = qref.table.to_lowercase();
        if qref.table.starts_with("sqlite_") {
            return Err(format!("{err_prefix}: SQLite system table `{}` is not writable", qref.table));
        }
        Ok(qref)
    }

    /// Lowercase wire representation (`"table"` when unqualified, `"schema.table"` when qualified,
    /// quoting `"\"a.b\""` only if an unqualified table identifier literally contains `.`).
    #[must_use]
    pub fn to_wire_target(&self) -> String {
        match &self.schema {
            Some(s) => format!("{}.{}", s.to_lowercase(), self.table.to_lowercase()),
            None if self.table.contains('.') => {
                format!("\"{}\"", self.table.to_lowercase().replace('"', "\"\""))
            }
            None => self.table.to_lowercase(),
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

fn validated_table_leaf_lower(name: &ObjectName, err_prefix: &str) -> Result<String, String> {
    for ident in &name.0 {
        if ident.quote_style.is_none() && is_sqlite_reserved_keyword(&ident.value) {
            return Err(format!("{err_prefix}: reserved SQLite keyword `{}` must be quoted", ident.value));
        }
    }
    Ok(name.0.last().map(|i| i.value.to_lowercase()).unwrap_or_default())
}

struct AstRelationValidator;

impl Visitor for AstRelationValidator {
    type Break = String;
    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<Self::Break> {
        let mut sink = BTreeSet::new();
        if let Err(e) = collect_set_expr_table_shorthand(&query.body, &mut sink) {
            return ControlFlow::Break(e);
        }
        ControlFlow::Continue(())
    }
    fn pre_visit_relation(&mut self, relation: &ObjectName) -> ControlFlow<Self::Break> {
        match validated_table_leaf_lower(relation, "InvalidReadSQL") {
            Ok(_) => ControlFlow::Continue(()),
            Err(err) => ControlFlow::Break(err),
        }
    }
}

struct CteDef {
    query: Query,
    lexical_env: Rc<BTreeMap<String, usize>>,
}

#[derive(Clone)]
struct QueryScopeSeed {
    query: Query,
    ctes_in_scope: Rc<BTreeMap<String, usize>>,
    registry: Rc<RefCell<Vec<CteDef>>>,
    expanded: Rc<RefCell<BTreeSet<usize>>>,
}

#[derive(Default)]
struct DirectQueryScopeVisitor {
    nested_query_depth: usize,
    direct_refs: BTreeSet<(bool, String)>,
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
                    self.direct_refs.insert((relation.0.len() == 1, leaf));
                }
                Ok(_) => {}
                Err(err) => return ControlFlow::Break(err),
            }
        }
        ControlFlow::Continue(())
    }
}

fn collect_set_expr_table_shorthand(
    set_expr: &SetExpr,
    out: &mut BTreeSet<(bool, String)>,
) -> Result<(), String> {
    match set_expr {
        SetExpr::Table(tbl) => {
            if let Some(sch) = &tbl.schema_name {
                if is_sqlite_reserved_keyword(sch) {
                    return Err(format!("InvalidReadSQL: reserved SQLite keyword `{sch}` must be quoted"));
                }
            }
            if let Some(raw_name) = &tbl.table_name {
                if is_sqlite_reserved_keyword(raw_name) {
                    return Err(format!("InvalidReadSQL: reserved SQLite keyword `{raw_name}` must be quoted"));
                }
                let lower = raw_name.to_lowercase();
                if !lower.is_empty() && !lower.starts_with("sqlite_") {
                    out.insert((tbl.schema_name.is_none(), lower));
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
    let body_env = if let Some(with_clause) = with {
        let mut scoped: BTreeMap<String, usize> = (*seed.ctes_in_scope).clone();
        let base_idx = seed.registry.borrow().len();
        let mut pending = Vec::with_capacity(with_clause.cte_tables.len());
        for (offset_idx, cte) in with_clause.cte_tables.into_iter().enumerate() {
            let cte_id = base_idx + offset_idx;
            scoped.insert(cte.alias.name.value.to_lowercase(), cte_id);
            pending.push(*cte.query);
        }
        let shared_env = Rc::new(scoped);
        let mut reg = seed.registry.borrow_mut();
        for cte_query in pending {
            reg.push(CteDef {
                query: cte_query,
                lexical_env: Rc::clone(&shared_env),
            });
        }
        shared_env
    } else {
        Rc::clone(&seed.ctes_in_scope)
    };

    let mut visitor = DirectQueryScopeVisitor::default();
    collect_set_expr_table_shorthand(&body, &mut visitor.direct_refs)?;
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

    let mut base_tables = BTreeSet::new();
    let mut children: Vec<QueryScopeSeed> = Vec::new();
    for (is_unqualified, leaf) in visitor.direct_refs {
        if is_unqualified {
            if let Some(&cte_id) = body_env.get(&leaf) {
                if seed.expanded.borrow_mut().insert(cte_id) {
                    let (cte_query, cte_env) = {
                        let reg = seed.registry.borrow();
                        let def = &reg[cte_id];
                        (def.query.clone(), Rc::clone(&def.lexical_env))
                    };
                    children.push(QueryScopeSeed {
                        query: cte_query,
                        ctes_in_scope: cte_env,
                        registry: Rc::clone(&seed.registry),
                        expanded: Rc::clone(&seed.expanded),
                    });
                }
                continue;
            }
        }
        base_tables.insert(leaf);
    }
    for child_query in visitor.child_queries {
        children.push(QueryScopeSeed {
            query: child_query,
            ctes_in_scope: Rc::clone(&body_env),
            registry: Rc::clone(&seed.registry),
            expanded: Rc::clone(&seed.expanded),
        });
    }
    Ok(RoseFrame { label: base_tables, children })
}

/// Stack-safely extract all referenced base user tables from a parsed [`sqlparser::ast::Query`],
/// expanding only referenced CTEs in their definition-site lexical scope and excluding `sqlite_*`.
pub fn collect_tables_from_sql_query_ast(query: &Query) -> Result<BTreeSet<String>, String> {
    if let ControlFlow::Break(err) = query.visit(&mut AstRelationValidator) {
        return Err(err);
    }
    let root = QueryScopeSeed {
        query: query.clone(),
        ctes_in_scope: Rc::new(BTreeMap::new()),
        registry: Rc::new(RefCell::new(Vec::new())),
        expanded: Rc::new(RefCell::new(BTreeSet::new())),
    };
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

impl fmt::Display for SqlWriteOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(self.as_str()) }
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

fn is_allowed_introspection_pragma_name(name: &ObjectName) -> bool {
    let is_info = |s: &str| s.eq_ignore_ascii_case("table_info") || s.eq_ignore_ascii_case("table_xinfo");
    match name.0.as_slice() {
        [p] => p.quote_style.is_none() && is_info(&p.value),
        [sch, p] => sch.quote_style.is_none() && p.quote_style.is_none()
            && sch.value.eq_ignore_ascii_case("main") && is_info(&p.value),
        _ => false,
    }
}

fn parse_sqlite_pragma_ast_table(parser: &mut SqlParser<'_>) -> Result<BTreeSet<String>, String> {
    let name = parser.parse_object_name(false).map_err(|e| format!("InvalidReadSQL: {e}"))?;
    if !is_allowed_introspection_pragma_name(&name) || !parser.consume_token(&Token::LParen) {
        return Err("SQLReadAuthorizerDenied: mutating or non-introspection PRAGMA refused".to_string());
    }
    let tbl = match parser.next_token().token {
        Token::Word(w) => {
            if w.quote_style.is_none() && is_sqlite_reserved_keyword(&w.value) {
                return Err(format!("InvalidReadSQL: reserved SQLite keyword `{}` must be quoted in PRAGMA", w.value));
            }
            w.value
        }
        Token::SingleQuotedString(s) | Token::DoubleQuotedString(s) => s,
        _ => return Err("SQLReadAuthorizerDenied: mutating or non-introspection PRAGMA refused".to_string()),
    };
    parser.expect_token(&Token::RParen).map_err(|e| format!("InvalidReadSQL: {e}"))?;
    while parser.consume_token(&Token::SemiColon) {}
    if parser.peek_token().token != Token::EOF {
        return Err("InvalidReadSQL: multi-statement PRAGMA is not permitted".to_string());
    }
    Ok((!tbl.is_empty()).then(|| tbl.to_lowercase()).into_iter().collect())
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
    let dialect = SQLiteDialect {};
    let mut parser = SqlParser::new(&dialect).try_with_sql(trimmed).map_err(|e| format!("InvalidReadSQL: {e}"))?;
    while parser.consume_token(&Token::SemiColon) {}
    if parser.parse_keyword(Keyword::PRAGMA) {
        return parse_sqlite_pragma_ast_table(&mut parser);
    }
    let stmts = SqlParser::parse_sql(&dialect, trimmed).map_err(|e| format!("InvalidReadSQL: {e}"))?;
    if stmts.len() != 1 {
        return Err(format!("InvalidReadSQL: expected 1 statement, got {}", stmts.len()));
    }
    match &stmts[0] {
        Statement::Query(q) => collect_tables_from_sql_query_ast(q),
        Statement::Pragma { .. } => {
            Err("SQLReadAuthorizerDenied: mutating or non-introspection PRAGMA refused".to_string())
        }
        other => Err(format!("InvalidReadSQL: only SELECT or PRAGMA allowed, got {other:?}")),
    }
}

fn extract_dml_target_from_table_factor(factor: &TableFactor) -> Result<Option<QualifiedTableRef>, String> {
    match factor {
        TableFactor::Table { name, .. } => Ok(Some(QualifiedTableRef::from_sqlite_object_name(name, "InvalidWriteSQL")?)),
        TableFactor::NestedJoin { table_with_joins, .. } => {
            extract_dml_target_from_table_factor(&table_with_joins.relation)
        }
        _ => Ok(None),
    }
}

/// Parse a single SQLite `WRITE` statement and extract `(QualifiedTableRef, SqlWriteOp)`.
pub fn parse_single_write_qualified_target_and_op(sql: &str) -> Result<(QualifiedTableRef, SqlWriteOp), String> {
    let trimmed = strip_leading_sql_comments(sql).trim();
    let stmts = SqlParser::parse_sql(&SQLiteDialect {}, trimmed).map_err(|e| format!("InvalidWriteSQL: {e}"))?;
    if stmts.len() != 1 {
        return Err(format!("InvalidWriteSQL: expected 1 DML statement, got {}", stmts.len()));
    }
    match &stmts[0] {
        Statement::Insert(ins) => Ok((
            QualifiedTableRef::from_sqlite_object_name(&ins.table_name, "InvalidWriteSQL")?,
            SqlWriteOp::Insert,
        )),
        Statement::Update { table, .. } => {
            let tref = extract_dml_target_from_table_factor(&table.relation)?
                .ok_or("InvalidWriteSQL: missing UPDATE target table")?;
            Ok((tref, SqlWriteOp::Update))
        }
        Statement::Delete(del) => {
            let mut set = BTreeSet::new();
            for obj in &del.tables {
                set.insert(QualifiedTableRef::from_sqlite_object_name(obj, "InvalidWriteSQL")?);
            }
            let (FromTable::WithFromKeyword(list) | FromTable::WithoutKeyword(list)) = &del.from;
            for twj in list {
                if let Some(tref) = extract_dml_target_from_table_factor(&twj.relation)? {
                    set.insert(tref);
                }
            }
            if set.len() > 1 {
                return Err("InvalidWriteSQL: multi-target DELETE is not permitted".to_string());
            }
            let tref = set.into_iter().next().ok_or("InvalidWriteSQL: missing DELETE target table")?;
            Ok((tref, SqlWriteOp::Delete))
        }
        other => Err(format!("InvalidWriteSQL: only INSERT/UPDATE/DELETE permitted, got {other:?}")),
    }
}

/// Parse a single `WRITE` statement (`INSERT`, `UPDATE`, `DELETE`) and extract `(target_table_lower, write_op)`.
pub fn parse_single_write_statement_target_and_op(sql: &str) -> Result<(String, SqlWriteOp), String> {
    parse_single_write_qualified_target_and_op(sql).map(|(tref, op)| (tref.to_wire_target(), op))
}

/// Parse a single `WRITE` statement (`INSERT`, `UPDATE`, `DELETE`) and extract the lowercase target table name.
pub fn parse_single_write_target_table(sql: &str) -> Result<String, String> {
    parse_single_write_statement_target_and_op(sql).map(|(tbl, _)| tbl)
}
