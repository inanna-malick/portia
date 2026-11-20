//! `sqlparser`-backed SQL quote/comment boundary check, JSON string check, and Pretrain-LOTL
//! wire chunk canonicalization.

use super::wire_spec::is_user_prompt_envelope;
use crate::{Mode, RouteTag};
use sqlparser::dialect::Dialect;
use sqlparser::tokenizer::{Token, Tokenizer, Whitespace};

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
        || text.starts_with("</think>\n<sql>\n")
        || text.starts_with("</think>\n<to_user>\n")
        || text.starts_with("</think>\n<result>\n")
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
pub fn normalize_lotl_wire_chunk(text: &str, _selected_mode: Option<Mode>) -> String {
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
            if let Ok(parsed_val) = serde_json::from_str::<serde_json::Value>(json_body.trim()) {
                if let Ok(norm_json) = serde_json::to_string(&parsed_val) {
                    let safe_json = norm_json.replace('<', "\\u003c").replace('>', "\\u003e");
                    return format!(
                        "{before_tr}<tool_response>\n{safe_json}\n</tool_response>{after_close}"
                    );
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
            Mode::Result => json_has_unclosed_string(prefix),
            Mode::Abstain | Mode::Ask => {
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

fn has_leaked_json_wire_fragment(payload: &str) -> bool {
    let compact: String = payload
        .chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect();
    [
        ",\"status\":\"",
        "\"status\":\"ok\"}",
        "\"status\":\"error\"}",
        "\"status\":\"applied\"}",
        "\"status\":\"zero_rows_affected\"}",
        "\"rows\":[",
        "\"row_count\":",
        "\"rows_affected\":",
        "],\"summary\":\"",
        "\"purpose\":\"schema_probe\"",
    ]
    .iter()
    .any(|frag| compact.contains(frag))
}

/// Check terminal prose for wire control tags, raw JSON dumps and excessive length.
pub fn validate_terminal_prose_wire_safety(payload: &str) -> Result<(), crate::CoreProtocolError> {
    let trimmed = payload.trim();
    let violation = if trimmed.is_empty() {
        "empty terminal prose payload"
    } else if trimmed.starts_with('{') {
        "terminal prose started with raw JSON object brace"
    } else if ["\0", "<|", "|>", "</", "<tool_", "<sql>", "<result>", "<to_user>"]
        .iter()
        .any(|tag| payload.contains(tag))
    {
        "terminal prose leaked wire control tags"
    } else if has_leaked_json_wire_fragment(payload) {
        "terminal prose leaked trailing JSON wire fragment"
    } else if payload.chars().count() > 4_096 {
        "terminal prose exceeded 4,096-char wire safety cap"
    } else {
        return Ok(());
    };
    Err(crate::CoreProtocolError::BoundaryViolation(violation.into()))
}

#[cfg(test)]
mod wire_fragment_tests {
    use super::*;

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
