//! Resilient SQLite tokenizer scanning and top-level SQL clause summary inspection.

use serde::{Deserialize, Serialize};
use sqlparser::dialect::SQLiteDialect;
use sqlparser::tokenizer::{Location, Token, Tokenizer, TokenizerError, Word};

use portia_core::TableSchema;

fn strip_ident_quotes(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        return trimmed[1..trimmed.len() - 1].replace("\"\"", "\"");
    }
    if trimmed.len() >= 2 && trimmed.starts_with('`') && trimmed.ends_with('`') {
        return trimmed[1..trimmed.len() - 1].replace("``", "`");
    }
    if trimmed.len() >= 2 && trimmed.starts_with('\'') && trimmed.ends_with('\'') {
        return trimmed[1..trimmed.len() - 1].replace("''", "'");
    }
    if trimmed.len() >= 2 && trimmed.starts_with('[') && trimmed.ends_with(']') {
        return trimmed[1..trimmed.len() - 1].to_string();
    }
    trimmed.trim_matches(['`', '"']).to_string()
}

fn unescape_doubled_ident_body(body: &str, quote: char) -> String {
    match quote {
        '"' => body.replace("\"\"", "\""),
        '`' => body.replace("``", "`"),
        '\'' => body.replace("''", "'"),
        _ => body.to_string(),
    }
}

#[derive(Debug, Clone)]
pub(super) struct SpannedSqlToken {
    pub(super) token: Token,
    pub(super) start_byte: usize,
    pub(super) end_byte: usize,
}

fn location_to_byte_offset(s: &str, target: Location) -> usize {
    if target.line == 0 || target.column == 0 {
        return 0;
    }
    let (mut line, mut col) = (1u64, 1u64);
    for (byte_idx, ch) in s.char_indices() {
        if line == target.line && col == target.column {
            return byte_idx;
        }
        (line, col) = if ch == '\n' { (line + 1, 1) } else { (line, col + 1) };
    }
    s.len()
}

fn tokenize_sqlite_spanned(s: &str) -> Result<Vec<SpannedSqlToken>, TokenizerError> {
    let dialect = SQLiteDialect {};
    let raw_tokens = Tokenizer::new(&dialect, s).tokenize_with_location()?;
    let starts: Vec<usize> = raw_tokens
        .iter()
        .map(|t| location_to_byte_offset(s, t.location))
        .collect();
    let mut spanned = Vec::with_capacity(raw_tokens.len());
    for (idx, t) in raw_tokens.into_iter().enumerate() {
        let start_byte = starts[idx];
        let end_byte = starts.get(idx + 1).copied().unwrap_or(s.len());
        if !matches!(t.token, Token::Whitespace(_) | Token::EOF) {
            spanned.push(SpannedSqlToken {
                token: t.token,
                start_byte,
                end_byte,
            });
        }
    }
    Ok(spanned)
}

pub(super) fn tokenize_sqlite_resilient(s: &str) -> (Vec<SpannedSqlToken>, bool) {
    match tokenize_sqlite_spanned(s) {
        Ok(tokens) => (tokens, false),
        Err(_err) => {
            for quote_ch in ['\'', '"', '`'] {
                let closed = format!("{s}{quote_ch}");
                if let Ok(mut tokens) = tokenize_sqlite_spanned(&closed) {
                    for tok in &mut tokens {
                        tok.start_byte = tok.start_byte.min(s.len());
                        tok.end_byte = tok.end_byte.min(s.len());
                    }
                    return (tokens, true);
                }
            }
            (Vec::new(), true)
        }
    }
}

fn split_leading_ident(s: &str) -> (&str, &str, bool) {
    let trimmed = s.trim_start();
    if trimmed.is_empty() {
        return ("", "", false);
    }
    let (tokens, had_unclosed_quote) = tokenize_sqlite_resilient(trimmed);
    let Some(first) = tokens.first() else {
        return ("", trimmed, true);
    };
    if first.start_byte != 0 {
        return ("", trimmed, true);
    }
    match &first.token {
        Token::Word(Word {
            quote_style: Some(q @ ('`' | '"' | '\'' | '[')),
            ..
        }) => {
            let close_q = if *q == '[' { ']' } else { *q };
            let q_len = q.len_utf8();
            if (!had_unclosed_quote || first.end_byte < trimmed.len())
                && first.end_byte >= q_len + close_q.len_utf8()
                && trimmed[..first.end_byte].ends_with(close_q)
            {
                (
                    &trimmed[q_len..first.end_byte - close_q.len_utf8()],
                    &trimmed[first.end_byte..],
                    true,
                )
            } else {
                (&trimmed[q_len..], "", false)
            }
        }
        Token::SingleQuotedString(_) => {
            if (!had_unclosed_quote || first.end_byte < trimmed.len())
                && first.end_byte >= 2
                && trimmed[..first.end_byte].ends_with('\'')
            {
                (
                    &trimmed[1..first.end_byte - 1],
                    &trimmed[first.end_byte..],
                    true,
                )
            } else {
                (&trimmed[1..], "", false)
            }
        }
        Token::Word(Word {
            quote_style: None, ..
        }) => {
            let mut end_byte = first.end_byte;
            for next in &tokens[1..] {
                if next.start_byte == end_byte
                    && matches!(
                        &next.token,
                        Token::Word(Word {
                            quote_style: None,
                            ..
                        }) | Token::Number(_, _)
                    )
                {
                    end_byte = next.end_byte;
                } else {
                    break;
                }
            }
            let after = &trimmed[end_byte..];
            (&trimmed[..end_byte], after, !after.is_empty())
        }
        _ => ("", trimmed, true),
    }
}

/// Top-level SQL statement verb classified from the leading unquoted keyword token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SqlStatementVerb {
    Select,
    Insert,
    Update,
    Delete,
    Show,
    Describe,
    Pragma,
    Other(String),
}

impl SqlStatementVerb {
    #[must_use]
    pub fn from_unquoted_word(word: &str) -> Self {
        let up = word.to_ascii_uppercase();
        match up.as_str() {
            "SELECT" => Self::Select,
            "INSERT" => Self::Insert,
            "UPDATE" => Self::Update,
            "DELETE" => Self::Delete,
            "SHOW" => Self::Show,
            "DESCRIBE" => Self::Describe,
            "PRAGMA" => Self::Pragma,
            _ => Self::Other(up),
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Select => "SELECT",
            Self::Insert => "INSERT",
            Self::Update => "UPDATE",
            Self::Delete => "DELETE",
            Self::Show => "SHOW",
            Self::Describe => "DESCRIBE",
            Self::Pragma => "PRAGMA",
            Self::Other(kw) => kw.as_str(),
        }
    }
}

impl std::ops::Deref for SqlStatementVerb {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

/// Whether resilient tokenization observed cleanly closed quotes or recovered an unclosed quote.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SqlQuoteBalance {
    #[default]
    Closed,
    UnclosedQuoteRecovered,
}

/// Top-level `SELECT` projection structure (`ColumnsOrExprs < LeadingWildcard < OtherAggregate < CountAggregate`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SqlSelectProjectionShape {
    #[default]
    ColumnsOrExprs,
    LeadingWildcard,
    OtherAggregate,
    CountAggregate,
}

impl SqlSelectProjectionShape {
    #[must_use]
    pub const fn is_leading_wildcard(self) -> bool {
        matches!(self, Self::LeadingWildcard)
    }

    #[must_use]
    pub const fn has_aggregate(self) -> bool {
        matches!(self, Self::OtherAggregate | Self::CountAggregate)
    }
}

/// Closed algebraic `JOIN` clause state eliminating impossible `(has_left_join && !has_join)`
/// and `(has_on && !has_join)` boolean combinations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SqlJoinClauseShape {
    #[default]
    None,
    InnerWithoutOn,
    InnerOn,
    LeftWithoutOn,
    LeftOn,
}

impl SqlJoinClauseShape {
    #[must_use]
    pub const fn has_join(self) -> bool {
        !matches!(self, Self::None)
    }

    #[must_use]
    pub const fn is_inner_on(self) -> bool {
        matches!(self, Self::InnerOn)
    }

    #[must_use]
    pub const fn is_left_on(self) -> bool {
        matches!(self, Self::LeftOn)
    }
}

/// Closed ordered `WHERE` clause lattice (`None < BareWhere < SetOrNullPredicate < EqualityOnly < RangeInequalityOrLike`)
/// eliminating impossible `(has_where_comparison && !has_where)` states.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SqlWhereClauseShape {
    #[default]
    None,
    BareWhere,
    SetOrNullPredicate,
    EqualityOnly,
    RangeInequalityOrLike,
}

impl SqlWhereClauseShape {
    #[must_use]
    pub const fn is_present(self) -> bool {
        !matches!(self, Self::None)
    }

    #[must_use]
    pub const fn has_comparison_or_like(self) -> bool {
        matches!(
            self,
            Self::SetOrNullPredicate | Self::EqualityOnly | Self::RangeInequalityOrLike
        )
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopLevelSqlClauseSummary {
    pub statement_keyword: Option<SqlStatementVerb>,
    pub quote_balance: SqlQuoteBalance,
    pub primary_table: Option<String>,
    pub joined_tables: Vec<String>,
    pub projection_shape: SqlSelectProjectionShape,
    pub join_shape: SqlJoinClauseShape,
    pub where_shape: SqlWhereClauseShape,
    pub has_group_by_clause: bool,
    pub has_order_by_clause: bool,
    pub has_limit_keyword: bool,
}

/// Inspect `partial_sql` using `tokenize_sqlite_resilient` (`sqlparser::tokenizer`) so
/// SQL keywords inside string literals (`'...'`) are never confused with structural clauses.
pub fn inspect_top_level_sql_clauses(
    partial_sql: &str,
    schemas: &[TableSchema],
) -> TopLevelSqlClauseSummary {
    let (tokens, had_unclosed_quote) = tokenize_sqlite_resilient(partial_sql);
    let mut summary = TopLevelSqlClauseSummary {
        quote_balance: if had_unclosed_quote {
            SqlQuoteBalance::UnclosedQuoteRecovered
        } else {
            SqlQuoteBalance::Closed
        },
        ..TopLevelSqlClauseSummary::default()
    };
    if let Some(first) = tokens.first() {
        if let Token::Word(w) = &first.token {
            if w.quote_style.is_none() && !w.value.is_empty() {
                summary.statement_keyword = Some(SqlStatementVerb::from_unquoted_word(&w.value));
            }
        }
    }
    let find_schema_table = |raw_slice: &str, ident: &str| -> Option<String> {
        let clean = match raw_slice.trim_start().chars().next() {
            Some(q @ ('"' | '`' | '\'')) => unescape_doubled_ident_body(ident, q),
            _ => strip_ident_quotes(ident),
        };
        schemas
            .iter()
            .find(|sc| sc.table_name.eq_ignore_ascii_case(&clean))
            .map(|sc| sc.table_name.clone())
    };
    let resolve_primary_table = |tok: &SpannedSqlToken, has_after_tok: bool, delim_ch: char| {
        let raw_ident = &partial_sql[tok.start_byte..tok.end_byte];
        let (ident, _, has_delim) = split_leading_ident(raw_ident);
        let tail = &partial_sql[tok.end_byte..];
        let delimited = has_delim
            || has_after_tok
            || tail.starts_with(char::is_whitespace)
            || tail.starts_with(delim_ch);
        let tbl = find_schema_table(raw_ident, ident)?;
        let has_longer_prefix = schemas.iter().any(|sc| {
            sc.table_name.len() > tbl.len()
                && sc
                    .table_name
                    .to_ascii_lowercase()
                    .starts_with(&tbl.to_ascii_lowercase())
        });
        (delimited || !has_longer_prefix).then_some(tbl)
    };

    let next_is_kw = |i: usize, kw: &str| {
        tokens.get(i).is_some_and(|t| {
            matches!(&t.token, Token::Word(nw) if nw.quote_style.is_none() && nw.value.eq_ignore_ascii_case(kw))
        })
    };
    let mut in_where = false;
    let mut before_from = true;
    let mut pending_left_join = false;
    for (idx, tok) in tokens.iter().enumerate() {
        match &tok.token {
            Token::Mul if before_from && idx == 1 => {
                summary.projection_shape = summary
                    .projection_shape
                    .max(SqlSelectProjectionShape::LeadingWildcard);
            }
            Token::Word(w) if w.quote_style.is_none() => {
                let up = w.value.to_ascii_uppercase();
                match up.as_str() {
                    "FROM" | "UPDATE" | "INTO" => {
                        if up == "FROM" {
                            before_from = false;
                        }
                        if summary.primary_table.is_none() {
                            if let Some(next_tok) = tokens.get(idx + 1) {
                                summary.primary_table = resolve_primary_table(
                                    next_tok,
                                    tokens.get(idx + 2).is_some(),
                                    ';',
                                );
                            }
                        }
                    }
                    "DESCRIBE" if summary.primary_table.is_none() => {
                        if let Some(tbl_tok) = tokens.get(idx + 1) {
                            summary.primary_table =
                                resolve_primary_table(tbl_tok, tokens.get(idx + 2).is_some(), ';');
                        }
                    }
                    "LEFT" if next_is_kw(idx + 1, "JOIN") || next_is_kw(idx + 1, "OUTER") => {
                        pending_left_join = true;
                    }
                    "JOIN" => {
                        before_from = false;
                        summary.join_shape = if pending_left_join {
                            match summary.join_shape {
                                SqlJoinClauseShape::InnerOn | SqlJoinClauseShape::LeftOn => {
                                    SqlJoinClauseShape::LeftOn
                                }
                                SqlJoinClauseShape::None
                                | SqlJoinClauseShape::InnerWithoutOn
                                | SqlJoinClauseShape::LeftWithoutOn => {
                                    SqlJoinClauseShape::LeftWithoutOn
                                }
                            }
                        } else {
                            match summary.join_shape {
                                SqlJoinClauseShape::None => SqlJoinClauseShape::InnerWithoutOn,
                                keep => keep,
                            }
                        };
                        pending_left_join = false;
                        if let Some(next_tok) = tokens.get(idx + 1) {
                            let raw_ident = &partial_sql[next_tok.start_byte..next_tok.end_byte];
                            let (ident, _, _) = split_leading_ident(raw_ident);
                            if let Some(tbl) = find_schema_table(raw_ident, ident) {
                                summary.joined_tables.push(tbl);
                            }
                        }
                    }
                    "ON" => {
                        summary.join_shape = match summary.join_shape {
                            SqlJoinClauseShape::None => SqlJoinClauseShape::None,
                            SqlJoinClauseShape::InnerWithoutOn | SqlJoinClauseShape::InnerOn => {
                                SqlJoinClauseShape::InnerOn
                            }
                            SqlJoinClauseShape::LeftWithoutOn | SqlJoinClauseShape::LeftOn => {
                                SqlJoinClauseShape::LeftOn
                            }
                        };
                    }
                    "WHERE" => {
                        before_from = false;
                        summary.where_shape = summary.where_shape.max(SqlWhereClauseShape::BareWhere);
                        in_where = true;
                    }
                    "GROUP" if next_is_kw(idx + 1, "BY") => {
                        summary.has_group_by_clause = true;
                        in_where = false;
                    }
                    "ORDER" if next_is_kw(idx + 1, "BY") => {
                        summary.has_order_by_clause = true;
                        in_where = false;
                    }
                    "LIMIT" => {
                        summary.has_limit_keyword = true;
                        in_where = false;
                    }
                    "COUNT"
                        if before_from
                            && tokens
                                .get(idx + 1)
                                .is_some_and(|t| matches!(t.token, Token::LParen)) =>
                    {
                        summary.projection_shape = SqlSelectProjectionShape::CountAggregate;
                    }
                    "SUM" | "AVG" | "MIN" | "MAX"
                        if before_from
                            && tokens
                                .get(idx + 1)
                                .is_some_and(|t| matches!(t.token, Token::LParen)) =>
                    {
                        summary.projection_shape = summary
                            .projection_shape
                            .max(SqlSelectProjectionShape::OtherAggregate);
                    }
                    "IS" | "IN" if in_where => {
                        summary.where_shape = summary
                            .where_shape
                            .max(SqlWhereClauseShape::SetOrNullPredicate);
                    }
                    "LIKE" if in_where => {
                        summary.where_shape = SqlWhereClauseShape::RangeInequalityOrLike;
                    }
                    _ => {}
                }
            }
            Token::Eq if in_where => {
                summary.where_shape = summary.where_shape.max(SqlWhereClauseShape::EqualityOnly);
            }
            Token::Neq | Token::Lt | Token::LtEq | Token::Gt | Token::GtEq if in_where => {
                summary.where_shape = SqlWhereClauseShape::RangeInequalityOrLike;
            }
            _ => {}
        }
    }
    summary
}
