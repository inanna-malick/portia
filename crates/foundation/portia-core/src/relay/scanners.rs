//! `sqlparser`-backed SQL quote/comment boundary check, JSON string check, and normalized
//! wire chunk canonicalization.

use super::wire_spec::is_user_prompt_envelope;
use crate::{Mode, RouteTag};
use sqlparser::ast::{Expr, SelectItem};
use sqlparser::dialect::Dialect;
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

/// True if `s` has an unclosed double-quoted JSON string literal.
pub fn json_has_unclosed_string(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        }
        i += 1;
    }
    in_str
}

/// True if `buf` has a completed closing route tag (`</sql>`, `</to_user>`, or `</result>`) outside SQL/JSON
/// literals and comments, with a non-empty body before the tag and only whitespace after the tag.
pub fn has_completed_close_tag_outside_literals(buf: &str, mode: Mode) -> bool {
    if let Some((pos, matched_tag)) =
        find_any_close_tag_outside_literals(buf, mode, mode.route_tag())
    {
        let after_tag = &buf[pos + matched_tag.len()..];
        let prefix = &buf[..pos];
        let body_only = prefix.strip_suffix('\n').unwrap_or(prefix);
        after_tag.trim().is_empty() && !body_only.trim().is_empty()
    } else {
        false
    }
}

fn is_verbatim_structured_span(text: &str) -> bool {
    (text.starts_with("<schema>") && text.trim_end_matches('\n').ends_with("</schema>"))
        || text.starts_with("<|im_start|>assistant\n")
        || text == super::POST_THINK_MODE_OPEN_FRAMING
        || text.starts_with("</think>\n<sql>\n")
        || text.starts_with("</think>\n<to_user>\n")
        || text.starts_with("</think>\n<result>\n")
        || text.starts_with("\n<sql>\n")
        || text.starts_with("\n<to_user>\n")
        || text.starts_with("\n<result>\n")
        || (text.starts_with("\nPlan:") && text.ends_with('\n'))
        || text.ends_with("</sql>")
        || text.ends_with("</to_user>")
        || text.ends_with("</result>")
        || text.ends_with("</sql><|im_end|>\n")
        || text.ends_with("</to_user><|im_end|>\n")
        || text.ends_with("</result><|im_end|>\n")
}

fn looks_like_json_object_open(s: &str) -> bool {
    let trimmed = s.trim_start();
    let Some(after_brace) = trimmed.strip_prefix('{') else {
        return false;
    };
    let next = after_brace.trim_start();
    next.is_empty() || next.starts_with('"') || next.starts_with('}')
}

/// Canonicalize an outbound worker wire chunk into the single canonical ChatML dialect:
/// - `<|im_start|>user\n...<|im_end|>\n` user prompt envelopes pass through **verbatim** (never
///   mutating literal user text that mentions tags or framing strings),
/// - deterministic `HarnessPen` boundary shims (`"\n<|im_end|>\n"` -> `"<|im_end|>\n"` and
///   `"\nPlan: "` -> `"\nPlan:"`) are canonicalized,
/// - `<tool_response>\n{...}\n</tool_response>` observation blocks serialize compact canonical JSON
///   while **preserving SQL `SELECT` column projection order** (`serde_json/preserve_order`), and
/// - native [`super::RelayMachine`] chunks (`<|im_start|>assistant`, `<sql>...</sql>`, `<to_user>...</to_user>`,
///   `\nPlan:`, `<|im_end|>\n`) pass through untouched.
pub fn normalize_wire_chunk(text: &str, _selected_mode: Option<Mode>) -> String {
    if is_user_prompt_envelope(text) || is_verbatim_structured_span(text) {
        return text.to_string();
    }
    if text == "\n<|im_end|>\n" {
        return "<|im_end|>\n".to_string();
    }
    if text == "\nPlan: " {
        return "\nPlan:".to_string();
    }
    if let Some((before_tr, after_open)) = text.split_once("<tool_response>\n") {
        if let Some((json_body, after_close)) = after_open.rsplit_once("\n</tool_response>") {
            let trimmed_body = json_body.trim();
            if trimmed_body.starts_with('{') {
                if let Ok(parsed_val) = serde_json::from_str::<serde_json::Value>(trimmed_body) {
                    if let Ok(norm_json) = serde_json::to_string(&parsed_val) {
                        let safe_json = norm_json.replace('<', "\\u003c").replace('>', "\\u003e");
                        return format!(
                            "{before_tr}<tool_response>\n{safe_json}\n</tool_response>{after_close}"
                        );
                    }
                }
            }
        }
    }
    text.to_string()
}

fn find_close_tag_outside_literals(buf: &str, mode: Mode, close_tag: &str) -> Option<usize> {
    let mut search_from = 0;
    while let Some(rel) = buf[search_from..].find(close_tag) {
        let pos = search_from + rel;
        let prefix = &buf[..pos];
        let inside_literal = match mode {
            Mode::Probe | Mode::Read | Mode::Write => sql_has_unclosed_quote(prefix),
            Mode::Result | Mode::Abstain | Mode::Ask => {
                looks_like_json_object_open(prefix) && json_has_unclosed_string(prefix)
            }
        };
        if !inside_literal {
            return Some(pos);
        }
        search_from = pos + close_tag.len();
    }
    None
}

pub(super) fn find_any_close_tag_outside_literals(
    buf: &str,
    mode: Mode,
    route: RouteTag,
) -> Option<(usize, &'static str)> {
    for &cand_tag in route.accepted_close_tags() {
        if let Some(pos) = find_close_tag_outside_literals(buf, mode, cand_tag) {
            return Some((pos, cand_tag));
        }
    }
    None
}

pub fn validate_terminal_prose_wire_safety(payload: &str) -> Result<(), crate::CoreProtocolError> {
    portia_sql_types::validate_terminal_prose_wire_safety(payload)
        .map_err(|error| crate::CoreProtocolError::BoundaryViolation(error.into()))
}

#[cfg(test)]
mod wire_fragment_tests {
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

    #[test]
    fn rejects_trailing_json_wire_fragments_while_allowing_normal_prose() {
        for bad in [
            "Record 102 updated.,\"status\":\"OK\"}",
            "Found rows: \"rows\":[{\"id\":1}]",
            "Completed \"row_count\": 0",
            "Write \"rows_affected\": 1}",
        ] {
            assert!(
                validate_terminal_prose_wire_safety(bad).is_err(),
                "expected wire-fragment rejection for {bad:?}"
            );
        }
        for good in [
            "0 rows modified; value=\"ok\".",
            "The status is OK and 3 rows matched.",
            "Line 1.\nLine 2 {inline braces after prose ok}.",
        ] {
            validate_terminal_prose_wire_safety(good).unwrap();
        }
    }
}
