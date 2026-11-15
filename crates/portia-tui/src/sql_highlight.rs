//! `iocraft` SQL syntax highlighting, XML wire-tag stripping, write-confirmation mutation cards,
//! and `<to_user>` prose paragraph extraction.

pub use super::prose_cards::{
    build_write_confirm_card_lines, format_clean_result_blocks, format_user_prose_blocks,
};
use iocraft::prelude::{Color, MixedTextContent, Weight};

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
        "SELECT"
            | "FROM"
            | "WHERE"
            | "JOIN"
            | "LEFT"
            | "RIGHT"
            | "INNER"
            | "OUTER"
            | "CROSS"
            | "ON"
            | "AS"
            | "AND"
            | "OR"
            | "NOT"
            | "IN"
            | "IS"
            | "NULL"
            | "LIKE"
            | "GLOB"
            | "BETWEEN"
            | "EXISTS"
            | "ORDER"
            | "BY"
            | "GROUP"
            | "HAVING"
            | "LIMIT"
            | "OFFSET"
            | "ASC"
            | "DESC"
            | "DISTINCT"
            | "INSERT"
            | "INTO"
            | "VALUES"
            | "UPDATE"
            | "SET"
            | "DELETE"
            | "RETURNING"
            | "CREATE"
            | "ALTER"
            | "DROP"
            | "TABLE"
            | "INDEX"
            | "VIEW"
            | "PRIMARY"
            | "KEY"
            | "FOREIGN"
            | "REFERENCES"
            | "PRAGMA"
            | "WITH"
            | "UNION"
            | "ALL"
            | "CASE"
            | "WHEN"
            | "THEN"
            | "ELSE"
            | "END"
            | "COUNT"
            | "SUM"
            | "AVG"
            | "MIN"
            | "MAX"
            | "COALESCE"
            | "CAST"
    )
}

fn is_mutation_keyword(word: &str) -> bool {
    matches!(
        word.to_ascii_uppercase().as_str(),
        "INSERT" | "UPDATE" | "DELETE" | "DROP" | "ALTER"
    )
}

fn tokenize_sql_line(
    line: &str,
    gutter_color: Color,
    in_block_comment: &mut bool,
) -> Vec<MixedTextContent> {
    let mut spans = vec![MixedTextContent::new("  │ ").color(gutter_color)];
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut i = 0usize;

    while i < n {
        if *in_block_comment {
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
            *in_block_comment = !closed;
            let comment: String = chars[start..i].iter().collect();
            spans.push(MixedTextContent::new(comment).color(Color::DarkGrey).italic());
            continue;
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
            *in_block_comment = !closed;
            let comment: String = chars[start..i].iter().collect();
            spans.push(MixedTextContent::new(comment).color(Color::DarkGrey).italic());
            continue;
        }
        if ch == '-' && i + 1 < n && chars[i + 1] == '-' {
            let rest: String = chars[i..].iter().collect();
            spans.push(MixedTextContent::new(rest).color(Color::DarkGrey).italic());
            break;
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
        if ch == '"' || ch == '`' {
            let delim = ch;
            let start = i;
            i += 1;
            while i < n {
                if chars[i] == delim {
                    i += 1;
                    if i < n && chars[i] == delim {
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
        while i < n
            && !chars[i].is_ascii_alphabetic()
            && !chars[i].is_ascii_digit()
            && chars[i] != '_'
            && chars[i] != '\''
            && chars[i] != '"'
            && chars[i] != '`'
            && !(chars[i] == '-' && i + 1 < n && chars[i + 1] == '-')
            && !(chars[i] == '/' && i + 1 < n && chars[i + 1] == '*')
        {
            i += 1;
        }
        let punct: String = chars[start..i].iter().collect();
        spans.push(MixedTextContent::new(punct).color(Color::Grey));
    }

    spans
}

/// Syntax-highlight a multi-line SQL or code block into lines of [`MixedTextContent`].
#[must_use]
pub fn highlight_sql_mixed_lines(payload: &str, is_write: bool) -> Vec<Vec<MixedTextContent>> {
    let cleaned = strip_wire_route_tags(payload);
    if cleaned.is_empty() {
        return Vec::new();
    }
    let gutter_color = if is_write { Color::Yellow } else { Color::Cyan };
    let mut in_block_comment = false;
    cleaned
        .lines()
        .map(|line| tokenize_sql_line(line, gutter_color, &mut in_block_comment))
        .collect()
}
