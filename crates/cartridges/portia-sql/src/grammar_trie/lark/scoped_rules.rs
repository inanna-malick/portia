//! Intern common EBNF and lexical fragments while retaining every concrete
//! relation scope. Distinct scopes may both be live before SQL emits FROM;
//! their Earley completions must have distinct nonterminal identities.
use std::collections::HashMap;
use std::fmt::Write;

mod projection;
mod subexpressions;

fn declaration(line: &str) -> Option<(&str, &str)> {
    let end = line.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))?;
    let name = &line[..end];
    let rest = line[end..].trim_start();
    if name.is_empty() || rest.starts_with("::") {
        return None;
    }
    Some((name, rest.strip_prefix(':')?))
}

/// Words inside literals and regexes can coincidentally match generated rule
/// names. Visit whole Lark atoms, preserving all escapes, flags and comments.
fn atoms<'a>(mut s: &'a str, mut visit: impl FnMut(&'a str, bool)) {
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

fn condition_on(field: &str, scopes: &[usize]) -> String {
    match scopes {
        [one] => format!("eq({field}, {one})"),
        [first, .., last] if last - first + 1 == scopes.len() => {
            format!("and(ge({field}, {first}), le({field}, {last}))")
        }
        _ => {
            let (left, right) = scopes.split_at(scopes.len() / 2);
            format!(
                "or({}, {})",
                condition_on(field, left),
                condition_on(field, right)
            )
        }
    }
}

fn intern_atoms<'a>(body: &'a str, lexemes: &mut HashMap<&'a str, usize>, out: &mut String) {
    atoms(body.trim(), |word, is_atom| {
        if is_atom && (word.as_bytes()[0].is_ascii_uppercase() || word.starts_with(['"', '/'])) {
            // llguidance allocates a terminal for each direct use of a lexeme;
            // references to one named parser rule all share its terminal.
            let next = lexemes.len();
            let id = lexemes.entry(word).or_insert(next);
            let _ = write!(out, "scope_token_{id}");
        } else {
            out.push_str(word);
        }
    });
}

/// The Lark asset's build verifier ensures every declaration is one line plus
/// zero or more leading-| continuations. Keep quoted strings/regexes intact.
pub(super) fn share_relation_scopes(grammar: &str) -> String {
    let mut lexemes = HashMap::new();
    let mut out = String::with_capacity(grammar.len());
    let mut lines = grammar.lines().peekable();
    while let Some(line) = lines.next() {
        let plain = declaration(line);
        let parameterized = line.split_once("::_").and_then(|(name, rest)| {
            (name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'))
                .then(|| rest.trim_start().strip_prefix(':').map(|rhs| (name, rhs)))
                .flatten()
        });
        let Some((name, rhs)) = plain.or(parameterized) else {
            let _ = writeln!(out, "{line}");
            continue;
        };
        if name.as_bytes()[0].is_ascii_uppercase() {
            let _ = writeln!(out, "{line}");
            continue;
        }
        let param = if parameterized.is_some() { "::_" } else { "" };
        let _ = write!(out, "{name}{param}: ");
        intern_atoms(rhs, &mut lexemes, &mut out);
        while let Some(next) = lines.next_if(|line| line.trim_start().starts_with('|')) {
            out.push(' ');
            intern_atoms(next, &mut lexemes, &mut out);
        }
        out.push('\n');
    }
    let mut lexemes: Vec<_> = lexemes.into_iter().collect();
    lexemes.sort_unstable_by_key(|(_, id)| *id);
    let sql_layout = grammar.lines().any(|line| line.starts_with("CALL_LPAREN:"));
    for (word, id) in lexemes {
        // Layout belongs to the upcoming lexeme. A function's punctuation owns
        // its single optional space, even when the name can also be a column.
        if sql_layout && !matches!(word, "CALL_LPAREN" | "CALL_EMPTY_PARENS") {
            let _ = writeln!(out, "scope_token_{id}: LAYOUT_TOKEN_{id}\nLAYOUT_TOKEN_{id}: /[ \\n]{{0,4}}/ {word}");
        } else {
            let _ = writeln!(out, "scope_token_{id}: {word}");
        }
    }
    let lexical = subexpressions::share_lexical_choices(&out);
    projection::share(subexpressions::share_repeated_groups(lexical), 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};

    #[test]
    fn recursive_relation_scopes_preserve_lexical_boundaries_and_reject_crossed_scopes() {
        let raw = r#"start: "a" s0_expr | "b" s1_expr
s0_expr: "(" s0_sc_expr ")" | s0_sc_expr
s1_expr: "(" s1_sc_expr ")" | s1_sc_expr
s0_sc_expr: S0_IDENT | "<" start ">" | "[" s0_expr "]"
s1_sc_expr: S1_IDENT | "<" start ">" | "[" s1_expr "]"
S0_IDENT: /s1_expr|quoted"/
S1_IDENT: "x\\y"
"#;
        let merges = [b"a(".to_vec(), b"s1_ex".to_vec(), b"<b".to_vec()];
        let make = |grammar| {
            GrammarVerifier::new(
                TokenizerHarness::synthetic_byte_bpe(&merges, b"<eos>").unwrap(),
                GrammarUnderTest::Lark(grammar),
            )
            .unwrap()
        };
        let expanded = make(raw.to_string());
        let shared = make(share_relation_scopes(raw));
        for (text, legal) in [
            ("a(s1_expr)", true),
            ("b[x\\y]", true),
            ("a(<b[x\\y]>)", true),
            ("a[quoted\"]", true),
            ("a(x\\y)", false),
            ("b(s1_expr)", false),
            ("b[<bs1_expr>]", false),
        ] {
            for verifier in [&expanded, &shared] {
                assert_eq!(
                    verifier.verify_string_greedy(text).unwrap().is_accepted(),
                    legal,
                    "{text}"
                );
            }
        }
    }
    #[test]
    fn projection_scope_survives_until_the_from_relation_disambiguates_it() {
        let raw = r#"start: s0_expr " FROM a" | s1_expr " FROM b"
s0_expr: "x" | "(" s0_expr ")"
s1_expr: "y" | "(" s1_expr ")"
"#;
        let verifier = GrammarVerifier::new(
            TokenizerHarness::synthetic_byte_bpe(&[b" FROM ".to_vec()], b"<eos>").unwrap(),
            GrammarUnderTest::Lark(share_relation_scopes(raw)),
        )
        .unwrap();
        for (input, allowed) in [
            ("x FROM a", true),
            ("y FROM b", true),
            ("x FROM b", false),
            ("y FROM a", false),
            ("(x) FROM b", false),
            ("(y) FROM b", true),
        ] {
            assert_eq!(
                verifier.verify_string_greedy(input).unwrap().is_accepted(),
                allowed,
                "{input}"
            );
        }
    }
}
