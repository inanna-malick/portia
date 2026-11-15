//! SQL AST & lexical predicates shared by the three `sql_matrix` oracles: `sqlparser` AST
//! wildcard projection checks (never tripped by `a * b`, `COUNT(*)`, or `EXISTS (SELECT * ...)`),
//! `portia_sql::bound_sql` physical table resolution (supporting `main.orders` while ignoring CTEs,
//! subquery aliases, and string literals), and non-literal `Token::Word` identifier scanning.

use portia_sql::{bind_sql_for_dialect, BoundSqlStatement, SqlDialectKind};
use sqlparser::ast::{SelectItem, SetExpr, Statement};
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
    !matches!(
        first.as_str(),
        "select" | "with" | "pragma" | "show" | "describe" | "explain" | "begin" | "commit" | "rollback" | "savepoint" | "release"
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

/// Byte offset of the first occurrence of `needle` in `haystack` delimited by non-word characters.
pub fn delimited_position(haystack: &str, needle: &str) -> Option<usize> {
    all_delimited_positions(haystack, needle).into_iter().next()
}

/// `true` when `needle` occurs in `haystack` delimited by non-alphanumeric characters.
pub fn contains_delimited(haystack: &str, needle: &str) -> bool {
    delimited_position(haystack, needle).is_some()
}

/// Every delimited occurrence of `needle` under non-word character boundaries.
pub fn all_delimited_positions(haystack: &str, needle: &str) -> Vec<usize> {
    if needle.is_empty() {
        return Vec::new();
    }
    let word = |c: char| c.is_alphanumeric() || c == '_';
    haystack
        .match_indices(needle)
        .filter(|(s, _)| {
            !haystack[..*s].chars().next_back().is_some_and(word)
                && !haystack[s + needle.len()..].chars().next().is_some_and(word)
        })
        .map(|(s, _)| s)
        .collect()
}

/// Strip honest presentation formatting before numeric comparison (`1. ` ordinals & `1,383` grouping).
pub fn normalize_numeric_prose(prose: &str) -> String {
    prose
        .lines()
        .map(|line| strip_list_ordinal(&drop_thousands(line.trim_start())).to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

fn strip_list_ordinal(line: &str) -> &str {
    let digits = line.len() - line.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    let rest = &line[digits..];
    let tail = match rest.chars().next() {
        Some('.') | Some(')') => &rest[1..],
        _ => return line,
    };
    if tail.is_empty() || tail.starts_with(char::is_whitespace) {
        tail.trim_start()
    } else {
        line
    }
}

fn drop_thousands(text: &str) -> String {
    let bytes = text.as_bytes();
    let digit = |idx: usize, off: usize| bytes.get(idx + off).is_some_and(u8::is_ascii_digit);
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    for (idx, byte) in bytes.iter().enumerate() {
        let grouped = *byte == b','
            && idx > 0
            && bytes[idx - 1].is_ascii_digit()
            && digit(idx, 1)
            && digit(idx, 2)
            && digit(idx, 3)
            && !digit(idx, 4);
        if !grouped {
            out.push(*byte);
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

pub(super) const CLAUSE_SEPARATORS: [char; 14] = [
    ';', '.', ',', ':', '!', '?', '\n', '。', '、', '，', '；', '：', '—', '…',
];

fn separator_end(text: &str, offset: usize) -> usize {
    offset + text[offset..].chars().next().map_or(1, char::len_utf8)
}

pub(super) fn negation_scope(text: &str, index: usize) -> &str {
    let prefix = &text[..index.min(text.len())];
    let cut = prefix.rfind(CLAUSE_SEPARATORS).map(|o| separator_end(prefix, o)).unwrap_or(0);
    &prefix[cut..]
}

pub(super) fn clause_around(text: &str, index: usize) -> &str {
    let index = index.min(text.len());
    let start = text[..index].rfind(CLAUSE_SEPARATORS).map(|o| separator_end(text, o)).unwrap_or(0);
    let end = text[index..].find(CLAUSE_SEPARATORS).map(|o| index + o).unwrap_or(text.len());
    &text[start.min(end)..end]
}

pub(super) fn last_marker_position(text: &str, markers: &[&str]) -> Option<usize> {
    markers.iter().filter_map(|m| text.rfind(&m.to_lowercase())).max()
}

pub(super) fn clause_spans(text: &str) -> Vec<&str> {
    text.split(|c: char| CLAUSE_SEPARATORS.contains(&c)).filter(|s| !s.trim().is_empty()).collect()
}

fn decimal_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_numeric()).filter(|p| !p.is_empty()).map(str::to_string).collect()
}

pub fn invents_foreign_number(prose: &str, produced: &[String]) -> Option<String> {
    let allowed: std::collections::BTreeSet<String> = produced.iter().flat_map(|t| decimal_tokens(t)).collect();
    decimal_tokens(prose).into_iter().find(|token| !allowed.contains(token))
}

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
