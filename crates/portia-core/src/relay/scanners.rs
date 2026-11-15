//! Comment- and quote-aware SQL/JSON scanners and Pretrain-LOTL wire chunk canonicalization.

use super::wire_spec::is_user_prompt_envelope;
use crate::{Mode, RouteTag};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SqlLexState<'a> {
    Code,
    SingleQuote,
    DoubleQuote,
    BacktickQuote,
    LineComment,
    BlockComment,
    DollarQuote(&'a [u8]),
}

fn parse_dollar_quote_tag(bytes: &[u8], start: usize) -> Option<&[u8]> {
    if bytes.get(start) != Some(&b'$') {
        return None;
    }
    let mut j = start + 1;
    while j < bytes.len() {
        let b = bytes[j];
        if b == b'$' {
            return Some(&bytes[start..=j]);
        }
        let ok = if j == start + 1 {
            b == b'_' || b.is_ascii_alphabetic()
        } else {
            b == b'_' || b.is_ascii_alphanumeric()
        };
        if !ok {
            return None;
        }
        j += 1;
    }
    None
}

/// Walk `s` with a single SQL literal/comment state machine (`'...'`, `"..."`, `` `...` ``,
/// `--...\n`, `/*...*/`, and Postgres `$tag$...$tag$`), invoking `on_code_byte(idx, byte)` on
/// every top-level SQL byte outside literals and comments. Returns the terminal [`SqlLexState`].
fn scan_sql_bytes<'a>(
    s: &'a str,
    mut on_code_byte: impl FnMut(usize, u8) -> bool,
) -> SqlLexState<'a> {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    let mut state = SqlLexState::Code;
    while i < n {
        let b = bytes[i];
        match state {
            SqlLexState::Code => {
                if b == b'\'' {
                    state = SqlLexState::SingleQuote;
                    i += 1;
                } else if b == b'"' {
                    state = SqlLexState::DoubleQuote;
                    i += 1;
                } else if b == b'`' {
                    state = SqlLexState::BacktickQuote;
                    i += 1;
                } else if b == b'-' && i + 1 < n && bytes[i + 1] == b'-' {
                    state = SqlLexState::LineComment;
                    i += 2;
                } else if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
                    state = SqlLexState::BlockComment;
                    i += 2;
                } else if let Some(tag) = parse_dollar_quote_tag(bytes, i) {
                    state = SqlLexState::DollarQuote(tag);
                    i += tag.len();
                } else {
                    if on_code_byte(i, b) {
                        return state;
                    }
                    i += 1;
                }
            }
            SqlLexState::SingleQuote => {
                if b == b'\'' {
                    if i + 1 < n && bytes[i + 1] == b'\'' {
                        i += 2;
                    } else {
                        state = SqlLexState::Code;
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
            SqlLexState::DoubleQuote => {
                if b == b'"' {
                    if i + 1 < n && bytes[i + 1] == b'"' {
                        i += 2;
                    } else {
                        state = SqlLexState::Code;
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
            SqlLexState::BacktickQuote => {
                if b == b'`' {
                    if i + 1 < n && bytes[i + 1] == b'`' {
                        i += 2;
                    } else {
                        state = SqlLexState::Code;
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
            SqlLexState::LineComment => {
                if b == b'\n' {
                    state = SqlLexState::Code;
                }
                i += 1;
            }
            SqlLexState::BlockComment => {
                if b == b'*' && i + 1 < n && bytes[i + 1] == b'/' {
                    state = SqlLexState::Code;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            SqlLexState::DollarQuote(tag) => {
                if i + tag.len() <= n && &bytes[i..i + tag.len()] == tag {
                    state = SqlLexState::Code;
                    i += tag.len();
                } else {
                    i += 1;
                }
            }
        }
    }
    state
}

/// True if `s` ends inside an unclosed SQL quoted literal (`'...'`, `"..."`, `` `...` ``,
/// `$tag$...$tag$`) or an unclosed SQL comment (`--...` without `\n`, or `/*...` without `*/`).
pub fn sql_has_unclosed_quote(s: &str) -> bool {
    scan_sql_bytes(s, |_, _| false) != SqlLexState::Code
}

/// Find the byte index of the first occurrence of `target` outside SQL quoted literals and comments.
pub fn find_unquoted_sql_char(s: &str, target: char) -> Option<usize> {
    let mut encoded = [0u8; 4];
    let needle = target.encode_utf8(&mut encoded).as_bytes();
    let bytes = s.as_bytes();
    let mut found = None;
    let _ = scan_sql_bytes(s, |idx, _| {
        if idx + needle.len() <= bytes.len() && &bytes[idx..idx + needle.len()] == needle {
            found = Some(idx);
            true
        } else {
            false
        }
    });
    found
}

/// True if `s` contains an unquoted, uncommented SQL `WHERE` keyword at a word boundary.
pub fn sql_has_unquoted_where(s: &str) -> bool {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut found = false;
    let _ = scan_sql_bytes(s, |i, _| {
        if i + 5 <= n && bytes[i..i + 5].eq_ignore_ascii_case(b"WHERE") {
            let prev_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let next_ok =
                i + 5 >= n || !(bytes[i + 5].is_ascii_alphanumeric() || bytes[i + 5] == b'_');
            if prev_ok && next_ok {
                found = true;
                return true;
            }
        }
        false
    });
    found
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

/// True if `buf` has a completed closing route tag (`</sql>` or `</to_user>`) outside SQL/JSON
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
        || (text.starts_with("\nPlan:") && text.ends_with('\n'))
        || text.ends_with("</sql>")
        || text.ends_with("</to_user>")
        || text.ends_with("</sql><|im_end|>\n")
        || text.ends_with("</to_user><|im_end|>\n")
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
