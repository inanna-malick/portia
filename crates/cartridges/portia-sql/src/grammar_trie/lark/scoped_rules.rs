//! Intern common EBNF and lexical fragments while retaining every concrete
//! relation scope. Distinct scopes may both be live before SQL emits FROM;
//! their Earley completions must have distinct nonterminal identities.
mod bounded_layout;
pub(in crate::grammar_trie::lark) use bounded_layout::{atoms, literal_end};
use bounded_layout::Lexemes;
use std::fmt::Write;

mod projection;
mod subexpressions;

/// Generated headers are an identifier followed by either `:` or `::_:`.
fn header(line: &str) -> Option<(&str, &str, &str)> {
    if !line.as_bytes().first()?.is_ascii_alphabetic() {
        return None;
    }
    let (name, rest) = line.split_once(':')?;
    let name = name.trim_end();
    if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    if let Some(param) = rest.strip_prefix(':') {
        Some((name, "::_", param.strip_prefix('_')?.trim_start().strip_prefix(':')?))
    } else {
        Some((name, "", rest))
    }
}

fn declaration(line: &str) -> Option<(&str, &str)> {
    let (name, param, rhs) = header(line)?;
    param.is_empty().then_some((name, rhs))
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

fn intern_atoms<'a>(body: &'a str, lexemes: &mut Lexemes<'a>, out: &mut String) {
    let body = body.trim();
    let mut copied = 0;
    let mut i = 0;
    let bytes = body.as_bytes();
    while i < bytes.len() {
        let start = i;
        let first = bytes[i];
        i += 1;
        match first {
            b'#' => {
                i = start;
                break;
            }
            b'/' if bytes.get(i) == Some(&b'/') => {
                i = start;
                break;
            }
            b'"' | b'/' => {
                i = literal_end(bytes, start);
            }
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => {
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                if !first.is_ascii_uppercase() {
                    continue;
                }
            }
            _ => continue,
        }
        let word = &body[start..i];
        out.push_str(&body[copied..start]);
        out.push_str(lexemes.intern(word, "scope_token_"));
        copied = i;
    }
    out.push_str(&body[copied..i]);
}

/// Thread the native table word through callers of a scope-sensitive leaf.
/// Lexical/constant rules cannot accept a native parameter.
pub(super) fn inherit_parameter(
    out: &mut String,
    template: &str,
    prefix: &str,
    leaf: impl Fn(&str) -> bool,
    entry: impl Fn(&str) -> bool,
) {
    use std::collections::{BTreeMap, BTreeSet};
    // Native Lark rejects a parameter on schema-independent leaves. Propagate
    // it from guarded columns and nested-query terminals to their callers.
    let mut inputs = BTreeMap::<&str, Vec<&str>>::new();
    let mut budget_rules = BTreeSet::new();
    let mut rule = "";
    for line in template.lines() {
        let body = if let Some((name, parameter, rhs)) = header(line).filter(|(name, _, _)| name.starts_with(prefix)) {
            rule = name;
            if !parameter.is_empty() {
                budget_rules.insert(name);
            }
            rhs
        } else {
            line
        };
        atoms(body, |word, is_atom| {
            if is_atom && (word.starts_with(prefix) || leaf(word)) {
                inputs.entry(rule).or_default().push(word);
            }
        });
    }
    let mut inherited: BTreeSet<_> = inputs
        .values()
        .flatten()
        .copied()
        .filter(|name| leaf(name))
        .chain(budget_rules.iter().copied())
        .collect();
    loop {
        let previous = inherited.len();
        for (&name, deps) in &inputs {
            if deps.iter().any(|dep| inherited.contains(dep)) {
                inherited.insert(name);
            }
        }
        if inherited.len() == previous {
            break;
        }
    }
    let mut frame_entries = BTreeSet::new();
    for line in template.lines() {
        let (name, parameter, body) = header(line).unwrap_or(("", "", line));
        let entry = entry(name);
        if !name.is_empty() {
            out.push_str(name);
            if entry || !parameter.is_empty() || inherited.contains(name) {
                out.push_str("::_");
            }
            out.push(':');
        }
        if entry {
            out.push_str(" ( ");
        }
        let mut offset = 0;
        atoms(body, |word, is_atom| {
            offset += word.len();
            out.push_str(word);
            if is_atom && inherited.contains(word) && !body[offset..].starts_with("::") {
                if parameter.is_empty() {
                    out.push_str("::_");
                } else {
                    // The atom gets the original physical frame; a nested SQL
                    // expression inside the atom starts its own operator budget.
                    out.push_str(prefix);
                    out.push_str("_budget_frame::bit_and(0xfc0fffffffffffff)");
                    frame_entries.insert(word);
                }
            }
        });
        if entry {
            out.push_str(" ) %if le(_, 0xffffffffffffffff)");
        }
        out.push('\n');
    }
    for target in frame_entries {
        // Keep the changed argument off the recursive placeholder in llguidance.
        out.push_str(&format!("{target}{prefix}_budget_frame::_: {target}::_ %if le(_, 0xffffffffffffffff)\n"));
    }

}

/// A mounted Read selects one root. Only intern the expression families
/// reachable from that root for the disclosed schema.
pub(super) fn reachable_rules(grammar: &str) -> String {
    use std::collections::{HashMap, HashSet};
    let mut definitions = HashMap::<&str, Vec<&str>>::new();
    let mut current = None;
    for line in grammar.lines() {
        let trimmed = line.trim_start();
        if let Some((name, _, rhs)) = header(line) {
            current = Some(name);
            definitions.entry(name).or_default().push(rhs);
        } else if trimmed.starts_with('|') {
            if let Some(name) = current {
                definitions.entry(name).or_default().push(trimmed);
            }
        } else if !trimmed.is_empty() && !trimmed.starts_with('#') && !trimmed.starts_with("//") {
            // The public specializer accepts custom Lark entries. Keep their
            // directives, attributes and imports intact if they use other forms.
            return grammar.to_owned();
        }
    }
    if !definitions.contains_key("start") {
        return grammar.to_owned();
    }
    let mut pending = vec!["start"];
    let mut live = HashSet::new();
    while let Some(name) = pending.pop() {
        if live.insert(name) {
            for &rhs in &definitions[name] {
                atoms(rhs, |word, atom| {
                    if atom && definitions.contains_key(word) && !live.contains(word) {
                        pending.push(word);
                    }
                });
            }
        }
    }
    let mut out = String::with_capacity(grammar.len());
    let mut keep = false;
    for line in grammar.lines() {
        if let Some((name, _, _)) = header(line) {
            keep = live.contains(name);
        }
        if keep {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Lower schema-dependent fragments surrounding the verified, prelowered SQL core.
pub(super) fn bounded_read(parser: &str, catalog: &str) -> String {
    const CORE: &str = include_str!(concat!(env!("OUT_DIR"), "/bounded_read.lark"));
    let mut out =
        String::with_capacity(parser.len() + catalog.len() + CORE.len() + parser.len() / 3);
    bounded_layout::append(parser, "parser_lit_", &mut out);
    out.push_str(CORE);
    bounded_layout::append(catalog, "catalog_lit_", &mut out);
    out
}

/// The Lark asset's build verifier ensures every declaration is one line plus
/// zero or more leading-| continuations. Keep quoted strings/regexes intact.
pub(super) fn share_relation_scopes(grammar: &str) -> String {
    let mut lexemes = Lexemes::default();
    let mut out = String::with_capacity(grammar.len() + grammar.len() / 3);
    let sql_layout = grammar.contains("\nCALL_LPAREN:") || grammar.starts_with("CALL_LPAREN:");
    let mut lines = grammar.lines().peekable();
    while let Some(line) = lines.next() {
        let Some((name, param, rhs)) = header(line) else {
            out.push_str(line);
            out.push('\n');
            continue;
        };
        if name.as_bytes()[0].is_ascii_uppercase() {
            out.push_str(line);
            out.push('\n');
            continue;
        }
        out.push_str(name);
        out.push_str(param);
        out.push_str(": ");
        intern_atoms(rhs, &mut lexemes, &mut out);
        while let Some(next) = lines.next_if(|line| line.trim_start().starts_with('|')) {
            out.push(' ');
            intern_atoms(next, &mut lexemes, &mut out);
        }
        out.push('\n');
    }
    for (id, (word, _)) in lexemes.definitions.into_iter().enumerate() {
        // Layout belongs to the upcoming lexeme. A function's punctuation owns
        // its single optional space, even when the name can also be a column.
        if sql_layout && !matches!(word, "CALL_LPAREN" | "CALL_EMPTY_PARENS" | "QUALIFIER_DOT" | "QUALIFIED_STAR") {
            let _ = writeln!(
                out,
                "scope_token_{id}: LAYOUT_TOKEN_{id}\nLAYOUT_TOKEN_{id}: /[ \\n]{{0,4}}/ {word}"
            );
        } else {
            let _ = writeln!(out, "scope_token_{id}: {word}");
        }
    }
    let lexical = subexpressions::share_lexical_choices(&out);
    let projected = projection::share(subexpressions::share_repeated_groups(lexical), 0);
    let shared = subexpressions::share_identical_physical_rules(projected);
    subexpressions::inline_physical_suspensions(shared)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};

    #[test]
    fn short_suspensions_preserve_their_caller_and_ebnf_boundaries() {
        let raw = r#"start: pn_1_0_0_suspend_1 "a" | pn_1_0_0_suspend_2 "b" | pn_1_0_0_suspend_2 "c" | literal
pn_1_0_0_suspend_1: x y
pn_1_0_0_suspend_2: x pn_1_0_0_suspend_1
x: "x"
y: "y"
literal: "pn_1_0_0_suspend_1" # pn_1_0_0_suspend_2
"#;
        let compact = subexpressions::inline_physical_suspensions(raw.to_owned());
        assert!(compact.starts_with(r#"start: x y "a" | x x y "b" | x x y "c" | literal"#));
        assert!(compact.ends_with(
            r##"literal: "pn_1_0_0_suspend_1" # pn_1_0_0_suspend_2
"##
        ));
        let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[b"xy".to_vec()], b"<eos>").unwrap();
        for source in [raw.to_string(), compact] {
            let matcher =
                GrammarVerifier::new(tokenizer.clone(), GrammarUnderTest::Lark(source)).unwrap();
            for (text, accepted) in [
                ("xya", true),
                ("xxyb", true),
                ("xxyc", true),
                ("xyb", false),
                ("xxya", false),
            ] {
                assert_eq!(
                    matcher.verify_string_greedy(text).unwrap().is_accepted(),
                    accepted,
                    "{text}"
                );
            }
        }
        for guarded in [
            "guard: pn_1_0_0_suspend_1 ?",
            "guard::_: pn_1_0_0_suspend_1 %if eq(_, 1)",
            "guard: pn_1_0_0_suspend_1::{1}",
            "GUARD: pn_1_0_0_suspend_1",
        ] {
            let source = format!("start: pn_1_0_0_suspend_1\npn_1_0_0_suspend_1: x y\n{guarded}\n");
            assert_eq!(
                subexpressions::inline_physical_suspensions(source.clone()),
                source
            );
        }
        let cycle = "start: pn_1_0_0_suspend_1\npn_1_0_0_suspend_1: x pn_1_0_0_suspend_1\n";
        assert_eq!(
            subexpressions::inline_physical_suspensions(cycle.into()),
            cycle
        );
    }

    #[test]
    fn equal_physical_rules_share_returns_without_crossing_from_scopes() {
        let raw = r#"start: pn_l_value "FROMa" | pn_r_value "FROMb" | QUOTED
pn_l_value: pn_l_int | A
pn_r_value: pn_r_int | B
pn_l_int: pn_l_number
pn_r_int: pn_r_number
pn_l_number: NUMBER
pn_r_number: NUMBER
A: "a"
B: "b"
NUMBER: "0"
QUOTED: "pn_r_int"
"#;
        let compact = subexpressions::share_identical_physical_rules(raw.to_owned());
        assert!(!compact.contains("\npn_r_number:"));
        assert!(!compact.contains("\npn_r_int:"));
        let verifier = GrammarVerifier::new(
            TokenizerHarness::synthetic_byte_bpe(&[b"FROM".to_vec()], b"<eos>").unwrap(),
            GrammarUnderTest::Lark(compact),
        )
        .unwrap();
        for (sql, accepted) in [
            ("0FROMa", true),
            ("0FROMb", true),
            ("aFROMa", true),
            ("aFROMb", false),
            ("bFROMa", false),
            ("bFROMb", true),
            ("pn_r_int", true),
        ] {
            assert_eq!(verifier.verify_string_greedy(sql).unwrap().is_accepted(), accepted, "{sql}");
        }
    }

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
