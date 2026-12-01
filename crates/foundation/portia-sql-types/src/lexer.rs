//! SQL token boundaries shared by runtime, compiler calibration and SQL dialect binders.
use crate::SqlDialectKind;
use sqlparser::dialect::{Dialect, MySqlDialect, PostgreSqlDialect, SQLiteDialect};
impl SqlDialectKind {
    #[must_use]
    pub fn sqlparser_dialect(self) -> &'static dyn Dialect {
        match self {
            Self::Sqlite => &SQLiteDialect {},
            Self::Postgres => &PostgreSqlDialect {},
            Self::MySql => &AnsiQuotesMySqlDialect {},
        }
    }
}

/// MySQL `sqlparser` dialect reflecting
/// `SET SESSION sql_mode = CONCAT_WS(',', @@sql_mode, 'ANSI_QUOTES', 'PIPES_AS_CONCAT', 'NO_BACKSLASH_ESCAPES')`:
/// accepts both ANSI `"ident"` and MySQL `` `ident` `` delimited identifiers, treats `||` as string
/// concatenation, and disables `\` string-literal backslash escapes for 3-dialect commutation.
#[derive(Debug)]
struct AnsiQuotesMySqlDialect {}

impl Dialect for AnsiQuotesMySqlDialect {
    fn is_identifier_start(&self, ch: char) -> bool {
        MySqlDialect {}.is_identifier_start(ch)
    }
    fn is_identifier_part(&self, ch: char) -> bool {
        MySqlDialect {}.is_identifier_part(ch)
    }
    fn is_delimited_identifier_start(&self, ch: char) -> bool {
        ch == '"' || ch == '`'
    }
    fn identifier_quote_style(&self, id: &str) -> Option<char> {
        MySqlDialect {}.identifier_quote_style(id)
    }
    fn supports_string_literal_backslash_escape(&self) -> bool {
        false
    }
    fn supports_numeric_prefix(&self) -> bool {
        true
    }
    fn parse_infix(
        &self,
        parser: &mut sqlparser::parser::Parser,
        expr: &sqlparser::ast::Expr,
        precedence: u8,
    ) -> Option<std::result::Result<sqlparser::ast::Expr, sqlparser::parser::ParserError>> {
        MySqlDialect {}.parse_infix(parser, expr, precedence)
    }
    fn require_interval_qualifier(&self) -> bool {
        true
    }
    fn supports_limit_comma(&self) -> bool {
        true
    }
}

use sqlparser::ast::{Expr, SelectItem};

use sqlparser::keywords::Keyword;
use sqlparser::parser::Parser;
use sqlparser::tokenizer::{Location, Token, Tokenizer, Whitespace};
use std::ops::Range;

#[derive(Debug)]
struct AnsiPolyglotSqlDialect;

impl Dialect for AnsiPolyglotSqlDialect {
    fn is_identifier_start(&self, ch: char) -> bool {
        ch.is_alphabetic() || ch == '_'
    }

    fn is_identifier_part(&self, ch: char) -> bool {
        ch.is_alphanumeric() || ch == '_' || ch == '$'
    }

    fn is_delimited_identifier_start(&self, ch: char) -> bool {
        matches!(ch, '"' | '`')
    }
}

/// Byte coordinates in the original SQL, including the spelling and quotes of the first
/// projection name. A qualified name covers every component through its last identifier or `*`.
#[derive(Debug, PartialEq, Eq)]
pub struct SelectProjectionHead {
    pub keyword_end: usize,
    pub starter_bytes: Range<usize>,
    pub is_direct_column: bool,
}

/// Locate the first projection of a statement beginning with SELECT. Parse just that item
/// so dialect-specific clauses later in the query do not determine its classification.
pub fn select_projection_head(sql: &str) -> Option<SelectProjectionHead> {
    let dialect = AnsiPolyglotSqlDialect;
    let tokens = Tokenizer::new(&dialect, sql)
        .tokenize_with_location()
        .ok()?;
    let mut significant = tokens
        .iter()
        .enumerate()
        .filter(|(_, t)| !matches!(t.token, Token::Whitespace(_)));
    let (select, keyword) = significant.next()?;
    if !matches!(&keyword.token, Token::Word(w) if w.keyword == Keyword::SELECT) {
        return None;
    }
    let (first, starter) = significant.next()?;
    let mut last = first;
    if matches!(starter.token, Token::Word(_)) {
        while let (Some((_, dot)), Some((next, part))) = (significant.next(), significant.next()) {
            if dot.token != Token::Period || !matches!(part.token, Token::Word(_) | Token::Mul) {
                break;
            }
            last = next;
        }
    }

    let source_offset = |index: usize| {
        let Some(t) = tokens.get(index) else {
            return sql.len();
        };
        let mut loc = Location { line: 1, column: 1 };
        for (byte, ch) in sql.char_indices() {
            if loc == t.location {
                return byte;
            }
            if ch == '\n' {
                loc.line += 1;
                loc.column = 1;
            } else {
                loc.column += 1;
            }
        }
        sql.len()
    };
    let keyword_end = source_offset(select + 1);
    let starter_bytes = source_offset(first)..source_offset(last + 1);
    let modifier = matches!(&starter.token, Token::Word(w)
        if matches!(w.keyword, Keyword::ALL | Keyword::DISTINCT | Keyword::TOP));
    let mut parser = Parser::new(&dialect).with_tokens_with_locations(tokens);
    parser.next_token(); // SELECT
    let is_direct_column = !modifier
        && matches!(
            parser.parse_select_item(),
            Ok(SelectItem::UnnamedExpr(Expr::Identifier(_) | Expr::CompoundIdentifier(_))
                | SelectItem::ExprWithAlias {
                    expr: Expr::Identifier(_) | Expr::CompoundIdentifier(_),
                    ..
                })
        );
    Some(SelectProjectionHead {
        keyword_end,
        starter_bytes,
        is_direct_column,
    })
}

/// True if `s` ends inside an unclosed SQL quoted literal (`'...'`, `"..."`, `` `...` ``,
/// `$tag$...$tag$`) or an unclosed SQL comment (`--...` without `\n`, or `/*...` without `*/`).
pub fn sql_has_unclosed_quote(s: &str) -> bool {
    let mut tok = Tokenizer::new(&AnsiPolyglotSqlDialect, s);
    let Ok(tokens) = tok.tokenize() else {
        return true;
    };
    tokens
        .iter()
        .rev()
        .find(|t| !matches!(t, Token::EOF))
        .is_some_and(|last| match last {
            Token::Whitespace(Whitespace::SingleLineComment { comment, .. }) => {
                !comment.ends_with('\n')
            }
            _ => false,
        })
}


#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn select_projection_head_preserves_source_byte_offsets_and_sql_roles() {
        let sql = "/*é*/\nselect\t`table`.\"a\"\"b\" AS x FROM t";
        let head = select_projection_head(sql).unwrap();
        assert_eq!(&sql[..head.keyword_end], "/*é*/\nselect");
        assert_eq!(&sql[head.starter_bytes], "`table`.\"a\"\"b\"");
        assert!(head.is_direct_column);
        for sql in ["SELECT count FROM t", "select \"DISTINCT\" from t"] {
            assert!(select_projection_head(sql).unwrap().is_direct_column);
        }
        for sql in ["SELECT count /* actual function */ (*)", "SELECT t.*", "SELECT a || b"] {
            assert!(!select_projection_head(sql).unwrap().is_direct_column);
        }
        assert!(select_projection_head("SELECTED item").is_none());
    }

}
