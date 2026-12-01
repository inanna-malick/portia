//! Factor residual EBNF alternatives on their common first or last term.
//! A complete group, quoted literal, or quantified symbol stays one term.
use crate::grammar_trie::lark::scoped_rules::literal_end;
use std::collections::BTreeMap;

fn terms(mut rhs: &str) -> Vec<&str> {
    let mut result = Vec::new();
    rhs = rhs.trim();
    while !rhs.is_empty() {
        let bytes = rhs.as_bytes();
        let mut end = 0;
        let mut depth = 0;
        while end < bytes.len() {
            match bytes[end] {
                b'"' | b'/' => {
                    end = literal_end(bytes, end);
                    continue;
                }
                b'(' | b'{' => depth += 1,
                b')' | b'}' => depth -= 1,
                byte if depth == 0 && byte.is_ascii_whitespace() => break,
                _ => {}
            }
            end += 1;
        }
        result.push(&rhs[..end]);
        rhs = rhs[end..].trim_start();
    }
    result
}

struct Expression {
    text: String,
    choice: bool,
}

impl Expression {
    fn in_sequence(self) -> String {
        if self.choice {
            format!("( {} )", self.text)
        } else {
            self.text
        }
    }
}

fn alternatives(mut rows: Vec<&[&str]>) -> Expression {
    let empty = rows.iter().any(|r| r.is_empty());
    rows.retain(|r| !r.is_empty());
    if rows.is_empty() {
        return Expression {
            text: String::new(),
            choice: false,
        };
    }
    let mut first = BTreeMap::new();
    let mut last = BTreeMap::new();
    for row in &rows {
        *first.entry(row[0]).or_insert(0usize) += 1;
        *last.entry(row[row.len() - 1]).or_insert(0usize) += 1;
    }
    let savings = |counts: &BTreeMap<&str, usize>| {
        counts
            .iter()
            .map(|(word, n)| (n - 1) * (word.len() + 1))
            .sum::<usize>()
    };
    let front = savings(&first);
    let back = savings(&last);
    let mut options = Vec::new();
    if front == 0 && back == 0 {
        options.extend(rows.iter().map(|r| r.join(" ")));
    } else {
        let use_front = front >= back;
        let mut groups = BTreeMap::<&str, Vec<&[&str]>>::new();
        for row in rows {
            let (end, rest) = if use_front {
                (row[0], &row[1..])
            } else {
                (row[row.len() - 1], &row[..row.len() - 1])
            };
            groups.entry(end).or_default().push(rest);
        }
        for (end, group) in groups {
            let rest = if group.len() == 1 {
                group[0].join(" ")
            } else {
                alternatives(group).in_sequence()
            };
            let option = if rest.is_empty() {
                end.to_owned()
            } else if use_front {
                format!("{end} {rest}")
            } else {
                format!("{rest} {end}")
            };
            options.push(option);
        }
    }
    let choice = options.len() > 1 && !empty;
    let mut text = options.join(" | ");
    if empty {
        text = format!("( {text} )?");
    }
    Expression { text, choice }
}

pub(super) fn factor(mut choices: Vec<String>) -> String {
    choices.sort_unstable();
    choices.dedup();
    if choices.len() <= 1 {
        return choices
            .pop()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| r#""""#.to_owned());
    }
    let rows: Vec<_> = choices.iter().map(|s| terms(s)).collect();
    alternatives(rows.iter().map(Vec::as_slice).collect()).text
}

#[cfg(test)]
mod tests {
    use super::factor;
    use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};

    #[test]
    fn factored_terms_preserve_optional_fields_and_source_returns() {
        let tokenizer = TokenizerHarness::synthetic_byte_bpe(
            &[b"ab".to_vec(), b"(|)".to_vec(), b":L".to_vec()],
            b"<eos>",
        )
        .unwrap();
        let check = |arms: &[&str], examples: &[(&str, bool)]| {
            let original = arms.join(" | ");
            let compact = factor(arms.iter().map(|s| (*s).to_owned()).collect());
            for rhs in [original, compact] {
                let grammar = format!("start: {rhs}\nA: \"a\"\nB: \"b\"\nC: \"c\"\nD: \"d\"\n");
                let verifier =
                    GrammarVerifier::new(tokenizer.clone(), GrammarUnderTest::Lark(grammar))
                        .unwrap();
                for &(input, legal) in examples {
                    let verdict = verifier.verify_string_greedy(input).unwrap();
                    assert_eq!(verdict.is_accepted(), legal, "{input:?} with {rhs}");
                }
            }
        };
        check(
            &["( A | B ) C", "D C"],
            &[
                ("ac", true),
                ("bc", true),
                ("dc", true),
                ("a", false),
                ("db", false),
            ],
        );
        check(
            &["A", "A B"],
            &[("a", true), ("ab", true), ("b", false), ("abb", false)],
        );
        // A quoted choice and a regex containing delimiters are atomic. Each
        // projected name must still return to its own physical source.
        check(
            &[r#""(|)" /[x|]/ ":L""#, r#""(|)" "y" ":R""#],
            &[
                ("(|)x:L", true),
                ("(|)|:L", true),
                ("(|)y:R", true),
                ("(|)x:R", false),
                ("(|)y:L", false),
                ("(|):L", false),
            ],
        );
    }
}
