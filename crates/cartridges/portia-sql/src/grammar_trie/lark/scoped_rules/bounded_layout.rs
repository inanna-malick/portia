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

fn intern_literals<'a>(line: &'a str, prefix: &str, lexemes: &mut Lexemes<'a>, out: &mut String) {
    let bytes = line.as_bytes();
    let mut cursor = 0;
    // Most generated parser productions contain only quoted punctuation. A
    // single-byte search handles those lines and leaves escaped regexes and
    // comments to the general scanner.
    let has_regex_or_comment = bytes.contains(&b'/') || bytes.contains(&b'#');
    loop {
        let tail = &bytes[cursor..];
        let next = if has_regex_or_comment {
            memchr::memchr3(b'"', b'/', b'#', tail)
        } else {
            memchr::memchr(b'"', tail)
        };
        let Some(relative) = next else { break };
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
            let layout = if matches!(name, "CALL_LPAREN" | "CALL_EMPTY_PARENS") {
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
