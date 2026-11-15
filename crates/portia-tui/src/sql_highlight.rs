//! `iocraft` SQL syntax highlighting, XML wire-tag stripping, write-confirmation mutation cards,
//! and `<to_user>` prose paragraph extraction.

pub use super::prose_cards::{
    build_write_confirm_card_lines, format_clean_result_blocks, format_user_prose_blocks,
};
use iocraft::prelude::{Color, MixedTextContent, Weight};
use portia_rpc::sanitize_terminal_text;

const WIRE_TAGS: [&str; 6] = [
    "<sql>",
    "</sql>",
    "<to_user>",
    "</to_user>",
    "<to_code>",
    "</to_code>",
];

/// Strip XML wire route tags (`<sql>`, `</sql>`, `<to_user>`, `</to_user>`, `<to_code>`, `</to_code>`)
/// so protocol framing never leaks into the human conversation pane.
#[must_use]
pub fn strip_wire_route_tags(raw: &str) -> String {
    let mut cleaned = raw.trim().to_string();
    loop {
        let mut changed = false;
        for tag in WIRE_TAGS {
            if let Some(rest) = cleaned.strip_prefix(tag) {
                cleaned = rest.trim().to_string();
                changed = true;
            }
            if let Some(rest) = cleaned.strip_suffix(tag) {
                cleaned = rest.trim().to_string();
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for tag in WIRE_TAGS {
        if cleaned.contains(tag) {
            cleaned = cleaned.replace(tag, "");
        }
    }
    cleaned.trim().to_string()
}

fn is_sql_keyword(word: &str) -> bool {
    matches!(
        word.to_ascii_uppercase().as_str(),
        "SELECT" | "FROM" | "WHERE" | "JOIN" | "LEFT" | "RIGHT" | "INNER" | "OUTER" | "CROSS"
            | "ON" | "AS" | "AND" | "OR" | "NOT" | "IN" | "IS" | "NULL" | "LIKE" | "GLOB"
            | "BETWEEN" | "EXISTS" | "ORDER" | "BY" | "GROUP" | "HAVING" | "LIMIT" | "OFFSET"
            | "ASC" | "DESC" | "DISTINCT" | "INSERT" | "INTO" | "VALUES" | "UPDATE" | "SET"
            | "DELETE" | "RETURNING" | "CREATE" | "ALTER" | "DROP" | "TABLE" | "INDEX" | "VIEW"
            | "PRIMARY" | "KEY" | "FOREIGN" | "REFERENCES" | "PRAGMA" | "WITH" | "UNION" | "ALL"
            | "CASE" | "WHEN" | "THEN" | "ELSE" | "END" | "COUNT" | "SUM" | "AVG" | "MIN" | "MAX"
            | "COALESCE" | "CAST" | "SHOW" | "TABLES" | "DESCRIBE" | "ILIKE"
    )
}

fn is_mutation_keyword(word: &str) -> bool {
    matches!(
        word.to_ascii_uppercase().as_str(),
        "INSERT" | "UPDATE" | "DELETE" | "DROP" | "ALTER" | "TRUNCATE"
    )
}

/// Closed multi-line SQL lexical state (`|Type| == |ValidStates|`).
enum SqlMultilineState {
    Normal,
    BlockComment,
    DollarQuote(Vec<char>),
}

fn match_dollar_quote_tag(chars: &[char], start: usize) -> Option<Vec<char>> {
    if chars.get(start) != Some(&'$') {
        return None;
    }
    let mut j = start + 1;
    if j < chars.len() && chars[j] == '$' {
        return Some(vec!['$', '$']);
    }
    if j < chars.len() && (chars[j].is_ascii_alphabetic() || chars[j] == '_') {
        j += 1;
        while j < chars.len() && (chars[j].is_ascii_alphanumeric() || chars[j] == '_') {
            j += 1;
        }
        if j < chars.len() && chars[j] == '$' {
            return Some(chars[start..=j].to_vec());
        }
    }
    None
}

fn consume_until_dollar_close(chars: &[char], mut i: usize, tag: &[char]) -> (usize, bool) {
    let tlen = tag.len();
    while i + tlen <= chars.len() {
        if &chars[i..i + tlen] == tag {
            return (i + tlen, true);
        }
        i += 1;
    }
    (chars.len(), false)
}

fn tokenize_sql_line(
    line: &str,
    gutter_color: Color,
    state: &mut SqlMultilineState,
) -> Vec<MixedTextContent> {
    let mut spans = vec![MixedTextContent::new("  │ ").color(gutter_color)];
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut i = 0usize;

    while i < n {
        match state {
            SqlMultilineState::BlockComment => {
                let start = i;
                let mut closed = false;
                while i < n {
                    if chars[i] == '*' && i + 1 < n && chars[i + 1] == '/' {
                        i += 2;
                        closed = true;
                        break;
                    }
                    i += 1;
                }
                if closed {
                    *state = SqlMultilineState::Normal;
                }
                let comment: String = chars[start..i].iter().collect();
                spans.push(MixedTextContent::new(comment).color(Color::DarkGrey).italic());
                continue;
            }
            SqlMultilineState::DollarQuote(tag) => {
                let start = i;
                let (end_idx, closed) = consume_until_dollar_close(&chars, i, tag);
                i = end_idx;
                if closed {
                    *state = SqlMultilineState::Normal;
                }
                let lit: String = chars[start..i].iter().collect();
                spans.push(MixedTextContent::new(lit).color(Color::Green));
                continue;
            }
            SqlMultilineState::Normal => {}
        }

        let ch = chars[i];
        if ch == '/' && i + 1 < n && chars[i + 1] == '*' {
            let start = i;
            i += 2;
            let mut closed = false;
            while i < n {
                if chars[i] == '*' && i + 1 < n && chars[i + 1] == '/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                *state = SqlMultilineState::BlockComment;
            }
            let comment: String = chars[start..i].iter().collect();
            spans.push(MixedTextContent::new(comment).color(Color::DarkGrey).italic());
            continue;
        }
        if ch == '-' && i + 1 < n && chars[i + 1] == '-' {
            let rest: String = chars[i..].iter().collect();
            spans.push(MixedTextContent::new(rest).color(Color::DarkGrey).italic());
            break;
        }
        if let Some(tag) = match_dollar_quote_tag(&chars, i) {
            let start = i;
            let (end_idx, closed) = consume_until_dollar_close(&chars, i + tag.len(), &tag);
            i = end_idx;
            if !closed {
                *state = SqlMultilineState::DollarQuote(tag);
            }
            let lit: String = chars[start..i].iter().collect();
            spans.push(MixedTextContent::new(lit).color(Color::Green));
            continue;
        }
        if ch == '\'' {
            let start = i;
            i += 1;
            while i < n {
                if chars[i] == '\'' {
                    i += 1;
                    if i < n && chars[i] == '\'' {
                        i += 1;
                        continue;
                    }
                    break;
                }
                i += 1;
            }
            let lit: String = chars[start..i].iter().collect();
            spans.push(MixedTextContent::new(lit).color(Color::Green));
            continue;
        }
        if ch == '"' || ch == '`' || ch == '[' {
            let close_delim = if ch == '[' { ']' } else { ch };
            let start = i;
            i += 1;
            while i < n {
                if chars[i] == close_delim {
                    i += 1;
                    if i < n && chars[i] == close_delim {
                        i += 1;
                        continue;
                    }
                    break;
                }
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            spans.push(MixedTextContent::new(ident).color(Color::White));
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            i += 1;
            while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            let span = if is_mutation_keyword(&word) {
                MixedTextContent::new(word)
                    .color(Color::Yellow)
                    .weight(Weight::Bold)
            } else if is_sql_keyword(&word) {
                MixedTextContent::new(word)
                    .color(Color::Cyan)
                    .weight(Weight::Bold)
            } else {
                MixedTextContent::new(word).color(Color::White)
            };
            spans.push(span);
            continue;
        }
        if ch.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < n && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            let num: String = chars[start..i].iter().collect();
            spans.push(MixedTextContent::new(num).color(Color::Magenta));
            continue;
        }
        let start = i;
        i += 1;
        while i < n && !is_sql_special_token_start(&chars, i) {
            i += 1;
        }
        let punct: String = chars[start..i].iter().collect();
        spans.push(MixedTextContent::new(punct).color(Color::Grey));
    }

    spans
}

fn is_sql_special_token_start(chars: &[char], idx: usize) -> bool {
    let ch = chars[idx];
    let next = chars.get(idx + 1).copied();
    ch.is_ascii_alphanumeric()
        || matches!(ch, '_' | '\'' | '"' | '`' | '[' | '$')
        || (ch == '-' && next == Some('-'))
        || (ch == '/' && next == Some('*'))
}

/// Syntax-highlight a multi-line SQL or code block into lines of [`MixedTextContent`].
#[must_use]
pub fn highlight_sql_mixed_lines(payload: &str, is_write: bool) -> Vec<Vec<MixedTextContent>> {
    let cleaned = sanitize_terminal_text(&strip_wire_route_tags(payload));
    if cleaned.trim().is_empty() {
        return Vec::new();
    }
    let gutter_color = if is_write { Color::Yellow } else { Color::Cyan };
    let mut state = SqlMultilineState::Normal;
    cleaned
        .lines()
        .map(|line| tokenize_sql_line(line, gutter_color, &mut state))
        .collect()
}
