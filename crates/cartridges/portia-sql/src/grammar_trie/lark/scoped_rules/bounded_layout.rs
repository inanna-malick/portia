//! Give each parser lexeme one bounded run of layout. Terminal compositions
//! retain their raw spelling, including the whitespace owned by function opens.
use std::collections::HashMap;
use std::fmt::Write;
/// Words inside literals and regexes can coincidentally match generated rule
/// names. Visit whole Lark atoms, preserving all escapes, flags and comments.
pub(crate) fn atoms<'a>(mut s: &'a str, mut visit: impl FnMut(&'a str, bool)) {
    while let Some(&first) = s.as_bytes().first() {
        if first == b'#' || s.starts_with("//") {
            break;
        }
        let bytes = s.as_bytes();
        let (end, atom) = match first {
            b'"' | b'/' => {
                let mut i = 1;
                while i < bytes.len() {
                    let b = bytes[i];
                    i += 1;
                    if b == b'\\' {
                        i = (i + 1).min(bytes.len());
                    } else if b == first {
                        break;
                    }
                }
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
                (i, true)
            }
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => (
                bytes
                    .iter()
                    .position(|b| !b.is_ascii_alphanumeric() && *b != b'_')
                    .unwrap_or(bytes.len()),
                true,
            ),
            _ => {
                let end = s.char_indices().skip(1).find_map(|(i, c)| {
                    (c.is_ascii_alphabetic() || matches!(c, '_' | '#' | '/' | '"')).then_some(i)
                });
                (end.unwrap_or(s.len()), false)
            }
        };
        let (token, rest) = s.split_at(end);
        visit(token, atom);
        s = rest;
    }
}

#[derive(Default)]
pub(super) struct Lexemes<'a> {
    words: HashMap<&'a str, usize>,
    punctuation: [Option<usize>; 32],
    pub(super) definitions: Vec<(&'a str, String)>,
}

impl<'a> Lexemes<'a> {
    pub(super) fn intern(&mut self, word: &'a str, prefix: &str) -> &str {
        let next = self.definitions.len();
        // Most inline SQL lexemes are quoted ASCII punctuation such as ',' and ')'.
        let id = match word.as_bytes() {
            [b'"', b @ 0x20..=0x3f, b'"'] => {
                *self.punctuation[usize::from(*b - 0x20)].get_or_insert(next)
            }
            _ => *self.words.entry(word).or_insert(next),
        };
        if id == next {
            self.definitions.push((word, format!("{prefix}{id}")));
        }
        &self.definitions[id].1
    }
}

pub(crate) fn literal_end(bytes: &[u8], start: usize) -> usize {
    let delimiter = bytes[start];
    let mut i = start + 1;
    while i < bytes.len() {
        let ch = bytes[i];
        i += 1;
        if ch == delimiter {
            break;
        }
        if ch == b'\\' && i < bytes.len() {
            i += 1;
        }
    }
    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
        i += 1;
    }
    i
}

/// Find the first quote, slash or comment marker between two Lark literals.
fn next_delimiter(bytes: &[u8]) -> Option<usize> {
    const LOW_BITS: u64 = u64::from_le_bytes([1; 8]);
    const HIGH_BITS: u64 = u64::from_le_bytes([0x80; 8]);
    const QUOTES: u64 = u64::from_le_bytes([b'"'; 8]);
    const SLASHES: u64 = u64::from_le_bytes([b'/'; 8]);

    let (words, tail) = bytes.as_chunks::<8>();
    for (index, chunk) in words.iter().enumerate() {
        let word = u64::from_le_bytes(*chunk);
        // '"' and '#' differ only in their low bit. Each matching lane
        // becomes zero in one of these two words.
        let quote_or_comment = (word & !LOW_BITS) ^ QUOTES;
        let slash = word ^ SLASHES;
        // Subtraction sets the high bit of the first zero byte. A borrow can
        // also mark later lanes. Little-endian order makes the first hit exact.
        let zero_lanes = |value: u64| value.wrapping_sub(LOW_BITS) & !value & HIGH_BITS;
        let hits = zero_lanes(quote_or_comment) | zero_lanes(slash);
        if hits != 0 {
            return Some(index * 8 + hits.trailing_zeros() as usize / 8);
        }
    }
    tail.iter()
        .position(|b| matches!(b, b'"' | b'/' | b'#'))
        .map(|offset| words.len() * 8 + offset)
}

fn intern_literals<'a>(line: &'a str, prefix: &str, lexemes: &mut Lexemes<'a>, out: &mut String) {
    let bytes = line.as_bytes();
    let mut cursor = 0;
    while let Some(relative) = next_delimiter(&bytes[cursor..]) {
        let start = cursor + relative;
        if bytes[start] == b'#' || bytes[start..].starts_with(b"//") {
            break;
        }
        let end = literal_end(bytes, start);
        out.push_str(&line[cursor..start]);
        out.push_str(lexemes.intern(&line[start..end], prefix));
        cursor = end;
    }
    out.push_str(&line[cursor..]);
}

/// A terminal's uses in other lexical declarations must see its original
/// language. Only uses from the parser acquire leading layout.
fn raw_terminal(body: &str, out: &mut String) {
    atoms(body, |word, atom| {
        if atom && word.as_bytes()[0].is_ascii_uppercase() {
            out.push_str("RAW_");
        }
        out.push_str(word);
    })
}

pub(super) fn owns_leading_layout(name: &str) -> bool {
    matches!(
        name,
        "CALL_LPAREN"
            | "CALL_EMPTY_PARENS"
            | "QUALIFIER_DOT"
            | "QUALIFIED_STAR"
            | "IMPLICIT_ALIAS"
            | "AW_OPEN_IMPLICIT"
    ) || name.starts_with("NAMED_IMPLICIT_")
        || name.starts_with("WIDE_IMPLICIT_ALIAS_")
}

pub(crate) fn append(grammar: &str, prefix: &str, out: &mut String) {
    let mut lexemes = Lexemes::default();
    let mut lines = grammar.lines().peekable();
    while let Some(line) = lines.next() {
        if let Some((name, rhs)) = line
            .as_bytes()
            .first()
            .filter(|b| b.is_ascii_uppercase())
            .and_then(|_| line.split_once(':'))
        {
            let name = name.trim_end();
            out.push_str("RAW_");
            out.push_str(name);
            out.push(':');
            raw_terminal(rhs, out);
            out.push('\n');
            while let Some(next) = lines.next_if(|line| line.trim_start().starts_with('|')) {
                raw_terminal(next, out);
                out.push('\n');
            }
            let layout = if owns_leading_layout(name) {
                ""
            } else {
                r"/[ \n]{0,4}/ "
            };
            let _ = writeln!(out, "{name}: {layout}RAW_{name}");
        } else {
            if line.trim_start().starts_with('%') {
                out.push_str(line);
            } else {
                intern_literals(line, prefix, &mut lexemes, out);
            }
            out.push('\n');
        }
    }
    for (word, name) in lexemes.definitions {
        let terminal = name.to_ascii_uppercase();
        let _ = writeln!(
            out,
            "{name}: {terminal}\n{terminal}: /[ \\n]{{0,4}}/ {word}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::next_delimiter;

    #[test]
    fn first_delimiter_matches_a_byte_scan_across_word_boundaries() {
        let mut input = [b'x'; 18];
        for offset in 0..input.len() - 1 {
            for byte in 0..=u8::MAX {
                input[offset] = byte;
                input[offset + 1] = b'#';
                for len in [offset, offset + 1, offset + 2, input.len()] {
                    let slice = &input[..len];
                    let expected = slice.iter().position(|b| matches!(b, b'"' | b'/' | b'#'));
                    assert_eq!(next_delimiter(slice), expected);
                }
            }
            input[offset..=offset + 1].fill(b'x');
        }
    }
}
