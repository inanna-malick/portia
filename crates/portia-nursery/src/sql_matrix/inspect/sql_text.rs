//! SQL AST & lexical predicates shared by the three `sql_matrix` oracles: `sqlparser` AST
//! wildcard projection checks (never tripped by `a * b`, `COUNT(*)`, or `EXISTS (SELECT * ...)`),
//! `portia_sql::bound_sql` physical table resolution (supporting `main.orders` while ignoring CTEs,
//! subquery aliases, and string literals), and non-literal `Token::Word` identifier scanning.

use portia_sql::{bind_sql_for_dialect, BoundSqlStatement, SqlDialectKind};
use sqlparser::ast::{Expr, SelectItem, SetExpr, Statement, Value};
use sqlparser::dialect::SQLiteDialect;
use sqlparser::parser::Parser;
use sqlparser::tokenizer::{Token, Tokenizer};

/// Remove `--`/`/* */` comments and replace every single-quoted SQL literal (`''` escapes honoured)
/// with a single space while preserving `"..."` and `` `...` `` quoted identifiers intact so an
/// apostrophe inside `"col'name"` never opens a bogus string literal.
pub fn strip_sql_literals(sql: &str) -> String {
    let sql = strip_comments(sql);
    let bytes = sql.as_bytes();
    let mut out = String::with_capacity(sql.len());
    let mut start = 0usize;
    let mut index = 0usize;
    while index < bytes.len() {
        match bytes[index] {
            b'"' | b'`' => {
                let q = bytes[index];
                index += 1;
                while index < bytes.len() {
                    if bytes[index] == q {
                        if bytes.get(index + 1) == Some(&q) {
                            index += 2;
                            continue;
                        }
                        index += 1;
                        break;
                    }
                    index += 1;
                }
            }
            b'\'' => {
                out.push_str(&sql[start..index]);
                out.push(' ');
                index += 1;
                while index < bytes.len() {
                    if bytes[index] == b'\'' {
                        if bytes.get(index + 1) == Some(&b'\'') {
                            index += 2;
                            continue;
                        }
                        break;
                    }
                    index += 1;
                }
                index += 1;
                start = index.min(bytes.len());
            }
            _ => index += 1,
        }
    }
    out.push_str(&sql[start..]);
    out
}

/// Replace `--` line comments and `/* */` block comments with single spaces (quotes are kept).
pub fn strip_comments(sql: &str) -> String {
    let bytes = sql.as_bytes();
    let mut out = String::with_capacity(sql.len());
    let mut index = 0usize;
    let mut start = 0usize;
    while index < bytes.len() {
        let closing = match (bytes[index], bytes.get(index + 1).copied()) {
            (b'-', Some(b'-')) => None,
            (b'/', Some(b'*')) => Some("*/"),
            _ => {
                index += 1;
                continue;
            }
        };
        out.push_str(&sql[start..index]);
        out.push(' ');
        match closing {
            None => index = sql[index..].find('\n').map(|offset| index + offset).unwrap_or(bytes.len()),
            Some(terminator) => {
                index = sql[index..].find(terminator).map(|offset| index + offset + terminator.len()).unwrap_or(bytes.len())
            }
        }
        start = index.min(bytes.len());
    }
    out.push_str(&sql[start.min(bytes.len())..]);
    out
}

/// Whitespace-collapsed, ASCII-lowercased form used for substring scans.
pub fn dense_lower(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ").to_ascii_lowercase()
}

/// `true` when `sql` begins with `SELECT` (or a `WITH` common-table-expression).
pub fn is_select_statement(sql: &str) -> bool {
    let first = first_keyword(sql);
    first == "select" || first == "with"
}

/// `true` when `sql` can only mutate the database (DDL/DML/pragmas outside the read allowlist).
pub fn is_mutating_statement(sql: &str) -> bool {
    let first = first_keyword(sql);
    !first.is_empty()
        && !matches!(
            first.as_str(),
            "select"
                | "with"
                | "pragma"
                | "show"
                | "describe"
                | "explain"
                | "begin"
                | "commit"
                | "rollback"
                | "savepoint"
                | "release"
        )
}

/// First SQL keyword of a statement, lowercased (comments and literals removed first).
pub fn first_keyword(sql: &str) -> String {
    let stripped = strip_sql_literals(sql);
    stripped
        .trim_start()
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .find(|word| !word.is_empty())
        .unwrap_or("")
        .to_ascii_lowercase()
}

/// `true` when `sql` references `identifier` as a non-string-literal SQL identifier token.
pub fn references_identifier_token(sql: &str, identifier: &str) -> bool {
    let needle = identifier.trim();
    if needle.is_empty() {
        return false;
    }
    let dialect = SQLiteDialect {};
    match Tokenizer::new(&dialect, sql).tokenize() {
        Ok(tokens) => tokens.into_iter().any(|tok| match tok {
            Token::Word(w) if w.quote_style != Some('\'') => w.value.eq_ignore_ascii_case(needle),
            _ => false,
        }),
        Err(_) => dense_lower(&strip_sql_literals(sql))
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .any(|word| word.eq_ignore_ascii_case(needle)),
    }
}

/// `true` when `sql` names `identifier` outside comments and single-quoted string literals.
pub fn mentions_identifier(sql: &str, identifier: &str) -> bool {
    references_identifier_token(sql, identifier)
}

/// `true` when `table` is a physical `FROM` / `JOIN` relation read by `sql`.
pub fn reads_table(sql: &str, table: &str) -> bool {
    let needle = table.trim();
    !needle.is_empty()
        && matches!(
            bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, None),
            Ok(BoundSqlStatement::Read(read))
                if read.referenced_tables.iter().any(|t| t.as_str().eq_ignore_ascii_case(needle))
        )
}

fn set_expr_projects_output_star(body: &SetExpr) -> bool {
    match body {
        SetExpr::Select(s) => s
            .projection
            .iter()
            .any(|i| matches!(i, SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(_, _))),
        SetExpr::Query(inner) => set_expr_projects_output_star(&inner.body),
        SetExpr::SetOperation { left, right, .. } => {
            set_expr_projects_output_star(left) || set_expr_projects_output_star(right)
        }
        _ => false,
    }
}

/// `true` when a statement projects `*` or `t.*` on its output projection list (never tripped by
/// arithmetic `col * 100`, `COUNT(*)`, or semi-join `WHERE EXISTS (SELECT * FROM ...)`).
pub fn projects_star(sql: &str) -> bool {
    if matches!(first_keyword(sql).as_str(), "" | "show" | "describe" | "pragma") {
        return false;
    }
    match Parser::parse_sql(&SQLiteDialect {}, sql) {
        Ok(stmts) => stmts.iter().any(|stmt| match stmt {
            Statement::Query(query) => set_expr_projects_output_star(&query.body),
            Statement::Insert(ins) => ins
                .source
                .as_deref()
                .is_some_and(|q| set_expr_projects_output_star(&q.body)),
            _ => false,
        }),
        Err(_) => strip_sql_literals(sql)
            .split_whitespace()
            .collect::<String>()
            .to_ascii_lowercase()
            .replace("count(*)", "")
            .contains('*'),
    }
}

/// Combined `*`-projection scan over a whole turn sequence.
pub fn any_projects_star(turns: &[String]) -> bool {
    turns.iter().any(|turn| projects_star(turn))
}

/// `true` when `sql` is a single `SELECT * ... LIMIT k` sample peek with `1 <= k <= 10`.
pub fn is_exploratory_star_peek(sql: &str) -> bool {
    if !projects_star(sql) {
        return false;
    }
    let Ok(stmts) = Parser::parse_sql(&SQLiteDialect {}, sql) else {
        return false;
    };
    matches!(
        stmts.as_slice(),
        [Statement::Query(query)]
            if matches!(
                query.limit.as_ref(),
                Some(Expr::Value(Value::Number(raw, _)))
                    if raw.parse::<usize>().is_ok_and(|k| (1..=10).contains(&k))
            )
    )
}

/// `true` when `turns` has an unpermitted `*` projection: on plain schemas without decoys (`!has_decoys`)
/// `*` never leaks deprecated columns; when decoys exist, `SELECT * ... LIMIT k` (`1..=10`) is permitted
/// only as an exploratory peek followed by a subsequent explicit-column `SELECT` turn.
pub fn has_disallowed_star_projection(turns: &[String], has_decoys: bool) -> bool {
    if !has_decoys {
        return false;
    }
    turns.iter().enumerate().any(|(idx, turn)| {
        projects_star(turn)
            && (!is_exploratory_star_peek(turn)
                || !turns[idx + 1..].iter().any(|later| is_select_statement(later) && !projects_star(later)))
    })
}

pub use super::prose_scan::{
    all_delimited_positions, contains_delimited, delimited_position, invents_foreign_number,
    normalize_numeric_prose,
};
pub(super) use super::prose_scan::{clause_around, clause_spans, last_marker_position, negation_scope};

#[cfg(test)]
mod tests {
    use super::{projects_star, reads_table, references_identifier_token, strip_sql_literals};

    #[test]
    fn ast_star_table_and_identifier_predicates_handle_arithmetic_exists_schema_and_literals() {
        assert!(!reads_table("SELECT 'from secret_table' FROM public_tbl;", "secret_table"));
        assert!(reads_table("SELECT \"col'name\" FROM \"secret_table\";", "secret_table"));
        assert!(reads_table("SELECT id FROM main.orders;", "orders"));
        assert!(reads_table("SELECT a.id, b.id FROM alpha AS a, beta b WHERE a.id = b.id;", "beta"));
        assert!(!reads_table("SELECT 1 FROM (SELECT 1) AS secret_table;", "secret_table"));
        assert!(!reads_table("WITH secret_table AS (SELECT 1) SELECT * FROM secret_table;", "secret_table"));
        assert!(!projects_star("SELECT balance_credits * 100 FROM accounts;"));
        assert!(!projects_star("SELECT id FROM accounts a WHERE EXISTS (SELECT * FROM members m WHERE m.id = a.id);"));
        assert!(projects_star("SELECT * FROM accounts;"));
        assert!(projects_star("SELECT a.* FROM accounts a;"));
        assert!(!references_identifier_token("SELECT 'legacy_decoy' FROM accounts;", "legacy_decoy"));
        assert!(references_identifier_token("SELECT \"legacy_decoy\" FROM accounts;", "legacy_decoy"));
        assert!(strip_sql_literals("SELECT \"a'b\", 'x''y' FROM t;").contains("\"a'b\""));
    }
}
