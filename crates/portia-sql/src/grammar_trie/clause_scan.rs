//! Resilient SQLite tokenizer scanning and top-level SQL clause summary inspection.
//!
//! Uses `sqlparser::tokenizer::Tokenizer` token values directly (zero manual quote-stripping or
//! O(N^2) line/column byte-offset scans) while recovering unclosed string/identifier quotes on
//! streaming partial SQL prefixes.

use portia_core::TableSchema;
use serde::{Deserialize, Serialize};
use sqlparser::dialect::SQLiteDialect;
use sqlparser::tokenizer::{Token, Tokenizer};

#[derive(Debug, Clone)]
struct ScannedToken {
    token: Token,
    delimited: bool,
}

fn tokenize_non_ws_with_delimiters(s: &str, had_unclosed_quote: bool) -> Option<Vec<ScannedToken>> {
    let mut raw = Tokenizer::new(&SQLiteDialect {}, s).tokenize().ok()?;
    if matches!(raw.last(), Some(Token::EOF)) {
        raw.pop();
    }
    let len = raw.len();
    let mut out = Vec::with_capacity(len);
    for (r_idx, token) in raw.into_iter().enumerate() {
        if matches!(token, Token::Whitespace(_) | Token::EOF) {
            continue;
        }
        let has_following = r_idx + 1 < len;
        let delimited = match &token {
            Token::Word(w) if w.quote_style.is_some() => has_following || !had_unclosed_quote,
            Token::SingleQuotedString(_) => has_following || !had_unclosed_quote,
            _ => has_following,
        };
        out.push(ScannedToken { token, delimited });
    }
    Some(out)
}

fn tokenize_sqlite_resilient(s: &str) -> (Vec<ScannedToken>, bool) {
    if let Some(tokens) = tokenize_non_ws_with_delimiters(s, false) {
        return (tokens, false);
    }
    for quote_ch in ['\'', '"', '`'] {
        if let Some(tokens) = tokenize_non_ws_with_delimiters(&format!("{s}{quote_ch}"), true) {
            return (tokens, true);
        }
    }
    (Vec::new(), true)
}

fn token_ident_str(tok: &Token) -> Option<&str> {
    match tok {
        Token::Word(w) => Some(w.value.as_str()),
        Token::SingleQuotedString(s) => Some(s.as_str()),
        _ => None,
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

/// Closed algebraic `JOIN` clause state.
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

/// Closed ordered `WHERE` clause lattice (`None < BareWhere < SetOrNullPredicate < EqualityOnly < RangeInequalityOrLike`).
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

/// Inspect `partial_sql` using resilient `sqlparser::tokenizer` scanning so SQL keywords inside
/// string literals (`'...'`) are never confused with structural clauses.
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
    if let Some(Token::Word(w)) = tokens.first().map(|t| &t.token) {
        if w.quote_style.is_none() && !w.value.is_empty() {
            summary.statement_keyword = Some(SqlStatementVerb::from_unquoted_word(&w.value));
        }
    }
    let find_schema_table = |ident: &str| -> Option<String> {
        schemas
            .iter()
            .find(|sc| sc.table_name.eq_ignore_ascii_case(ident))
            .map(|sc| sc.table_name.clone())
    };
    let resolve_primary_table = |tok: &ScannedToken| -> Option<String> {
        let tbl = find_schema_table(token_ident_str(&tok.token)?)?;
        let low = tbl.to_ascii_lowercase();
        let has_longer = schemas
            .iter()
            .any(|sc| sc.table_name.len() > tbl.len() && sc.table_name.to_ascii_lowercase().starts_with(&low));
        (tok.delimited || !has_longer).then_some(tbl)
    };
    let next_is_kw = |i: usize, kw: &str| {
        tokens.get(i).is_some_and(|t| {
            matches!(&t.token, Token::Word(nw) if nw.quote_style.is_none() && nw.value.eq_ignore_ascii_case(kw))
        })
    };

    let (mut in_where, mut before_from, mut pending_left_join) = (false, true, false);
    for (idx, tok) in tokens.iter().enumerate() {
        match &tok.token {
            Token::Mul if before_from && idx == 1 => {
                summary.projection_shape = summary.projection_shape.max(SqlSelectProjectionShape::LeadingWildcard);
            }
            Token::Word(w) if w.quote_style.is_none() => match w.value.to_ascii_uppercase().as_str() {
                verb @ ("FROM" | "UPDATE" | "INTO" | "DESCRIBE") => {
                    if verb == "FROM" {
                        before_from = false;
                    }
                    if summary.primary_table.is_none() {
                        summary.primary_table = tokens.get(idx + 1).and_then(resolve_primary_table);
                    }
                }
                "LEFT" if next_is_kw(idx + 1, "JOIN") || next_is_kw(idx + 1, "OUTER") => {
                    pending_left_join = true;
                }
                "JOIN" => {
                    before_from = false;
                    summary.join_shape = match (pending_left_join, summary.join_shape) {
                        (true, SqlJoinClauseShape::InnerOn | SqlJoinClauseShape::LeftOn) => SqlJoinClauseShape::LeftOn,
                        (true, _) => SqlJoinClauseShape::LeftWithoutOn,
                        (false, SqlJoinClauseShape::None) => SqlJoinClauseShape::InnerWithoutOn,
                        (false, keep) => keep,
                    };
                    pending_left_join = false;
                    if let Some(tbl) = tokens.get(idx + 1).and_then(|t| token_ident_str(&t.token)).and_then(find_schema_table) {
                        summary.joined_tables.push(tbl);
                    }
                }
                "ON" => {
                    summary.join_shape = match summary.join_shape {
                        SqlJoinClauseShape::None => SqlJoinClauseShape::None,
                        SqlJoinClauseShape::InnerWithoutOn | SqlJoinClauseShape::InnerOn => SqlJoinClauseShape::InnerOn,
                        SqlJoinClauseShape::LeftWithoutOn | SqlJoinClauseShape::LeftOn => SqlJoinClauseShape::LeftOn,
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
                "COUNT" if before_from && tokens.get(idx + 1).is_some_and(|t| matches!(t.token, Token::LParen)) => {
                    summary.projection_shape = SqlSelectProjectionShape::CountAggregate;
                }
                "SUM" | "AVG" | "MIN" | "MAX" if before_from && tokens.get(idx + 1).is_some_and(|t| matches!(t.token, Token::LParen)) => {
                    summary.projection_shape = summary.projection_shape.max(SqlSelectProjectionShape::OtherAggregate);
                }
                "IS" | "IN" if in_where => {
                    summary.where_shape = summary.where_shape.max(SqlWhereClauseShape::SetOrNullPredicate);
                }
                "LIKE" if in_where => {
                    summary.where_shape = SqlWhereClauseShape::RangeInequalityOrLike;
                }
                _ => {}
            },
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
