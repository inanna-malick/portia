//! `iocraft` SQL syntax highlighting backed by [`sqlparser::tokenizer::Tokenizer`] + [`Keyword`],
//! and XML wire-route tag stripping.

pub use super::prose_cards::{
    build_write_confirm_card_lines, format_clean_result_blocks, format_user_prose_blocks,
};
use iocraft::prelude::{Color, MixedTextContent, Weight};
use portia_rpc::sanitize_terminal_text;
use sqlparser::dialect::Dialect;
use sqlparser::keywords::Keyword;
use sqlparser::tokenizer::{Token, Tokenizer, Whitespace};

const WIRE_TAGS: [&str; 8] = [
    "<sql>",
    "</sql>",
    "<to_user>",
    "</to_user>",
    "<result>",
    "</result>",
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

/// Multi-dialect SQL lexical rules (`"` / `` ` `` / `[` delimited identifiers + PostgreSQL `$$` dollar strings).
#[derive(Debug)]
struct HighlightSqlDialect;

impl Dialect for HighlightSqlDialect {
    fn is_identifier_start(&self, ch: char) -> bool {
        ch.is_alphabetic() || ch == '_'
    }

    fn is_identifier_part(&self, ch: char) -> bool {
        ch.is_alphanumeric() || ch == '_' || ch == '$'
    }

    fn is_delimited_identifier_start(&self, ch: char) -> bool {
        matches!(ch, '"' | '`' | '[')
    }
}

#[derive(Clone, Copy)]
struct TokenStyle {
    color: Color,
    bold: bool,
    italic: bool,
}

impl TokenStyle {
    const fn plain(color: Color) -> Self {
        Self {
            color,
            bold: false,
            italic: false,
        }
    }

    const fn bold(color: Color) -> Self {
        Self {
            color,
            bold: true,
            italic: false,
        }
    }

    const fn italic(color: Color) -> Self {
        Self {
            color,
            bold: false,
            italic: true,
        }
    }

    fn apply(self, content: String) -> MixedTextContent {
        let mut span = MixedTextContent::new(content).color(self.color);
        if self.bold {
            span = span.weight(Weight::Bold);
        }
        if self.italic {
            span = span.italic();
        }
        span
    }
}

fn classify_sql_token(token: &Token) -> TokenStyle {
    match token {
        Token::Word(w) if w.quote_style.is_none() => {
            if matches!(
                w.keyword,
                Keyword::INSERT
                    | Keyword::UPDATE
                    | Keyword::DELETE
                    | Keyword::DROP
                    | Keyword::ALTER
                    | Keyword::TRUNCATE
            ) {
                TokenStyle::bold(Color::Yellow)
            } else if w.keyword != Keyword::NoKeyword
                || matches!(w.value.to_ascii_uppercase().as_str(), "PRAGMA" | "ILIKE")
            {
                TokenStyle::bold(Color::Cyan)
            } else {
                TokenStyle::plain(Color::White)
            }
        }
        Token::Word(_) => TokenStyle::plain(Color::White),
        Token::SingleQuotedString(_)
        | Token::DollarQuotedString(_)
        | Token::NationalStringLiteral(_)
        | Token::EscapedStringLiteral(_)
        | Token::UnicodeStringLiteral(_)
        | Token::HexStringLiteral(_)
        | Token::SingleQuotedByteStringLiteral(_)
        | Token::DoubleQuotedByteStringLiteral(_) => TokenStyle::plain(Color::Green),
        Token::Number(_, _) => TokenStyle::plain(Color::Magenta),
        Token::Whitespace(
            Whitespace::SingleLineComment { .. } | Whitespace::MultiLineComment(_),
        ) => TokenStyle::italic(Color::DarkGrey),
        _ => TokenStyle::plain(Color::Grey),
    }
}

fn push_range_across_lines(
    raw_lines: &[Vec<char>],
    out_lines: &mut [Vec<MixedTextContent>],
    from: (usize, usize),
    to: (usize, usize),
    style: TokenStyle,
) {
    if from >= to || raw_lines.is_empty() {
        return;
    }
    let last_line = raw_lines.len() - 1;
    let start_l = from.0.min(last_line);
    let end_l = to.0.min(last_line);

    for l_idx in start_l..=end_l {
        let line_chars = &raw_lines[l_idx];
        let c_start = if l_idx == start_l {
            from.1.min(line_chars.len())
        } else {
            0
        };
        let c_end = if l_idx == end_l {
            to.1.min(line_chars.len())
        } else {
            line_chars.len()
        };
        if c_start < c_end {
            let text: String = line_chars[c_start..c_end].iter().collect();
            out_lines[l_idx].push(style.apply(text));
        }
    }
}

/// Syntax-highlight a multi-line SQL block into lines of [`MixedTextContent`] via `sqlparser`.
/// Falls back cleanly to uncolored guttered lines if mid-stream partial SQL has an unclosed token.
#[must_use]
pub fn highlight_sql_mixed_lines(payload: &str, is_write: bool) -> Vec<Vec<MixedTextContent>> {
    let cleaned = sanitize_terminal_text(&strip_wire_route_tags(payload));
    if cleaned.trim().is_empty() {
        return Vec::new();
    }
    let gutter_color = if is_write { Color::Yellow } else { Color::Cyan };
    let raw_lines: Vec<Vec<char>> = cleaned.split('\n').map(|l| l.chars().collect()).collect();
    let mut out_lines: Vec<Vec<MixedTextContent>> = raw_lines
        .iter()
        .map(|_| vec![MixedTextContent::new("  │ ").color(gutter_color)])
        .collect();

    let Ok(tokens) = Tokenizer::new(&HighlightSqlDialect, &cleaned).tokenize_with_location() else {
        for (l_idx, line_chars) in raw_lines.iter().enumerate() {
            if !line_chars.is_empty() {
                let text: String = line_chars.iter().collect();
                out_lines[l_idx].push(MixedTextContent::new(text).color(Color::White));
            }
        }
        return out_lines;
    };

    let mut cursor = (0usize, 0usize);
    let eof_pos = raw_lines
        .last()
        .map_or((0usize, 0usize), |last| (raw_lines.len() - 1, last.len()));
    for (idx, tok_loc) in tokens.iter().enumerate() {
        if matches!(tok_loc.token, Token::EOF) {
            break;
        }
        let start = (
            tok_loc.location.line.saturating_sub(1) as usize,
            tok_loc.location.column.saturating_sub(1) as usize,
        );
        let end = tokens
            .get(idx + 1)
            .filter(|next| !matches!(next.token, Token::EOF))
            .map_or(eof_pos, |next| {
                (
                    next.location.line.saturating_sub(1) as usize,
                    next.location.column.saturating_sub(1) as usize,
                )
            });
        if start > cursor {
            push_range_across_lines(
                &raw_lines,
                &mut out_lines,
                cursor,
                start,
                TokenStyle::plain(Color::Grey),
            );
            cursor = start;
        }
        if end > cursor {
            let style = classify_sql_token(&tok_loc.token);
            push_range_across_lines(&raw_lines, &mut out_lines, cursor, end, style);
            cursor = end;
        }
    }

    if eof_pos > cursor {
        push_range_across_lines(
            &raw_lines,
            &mut out_lines,
            cursor,
            eof_pos,
            TokenStyle::plain(Color::White),
        );
    }

    out_lines
}
