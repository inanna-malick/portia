//! Share the Earley grammar for typed expressions across relation scopes. A native
//! llguidance rule parameter selects the same concrete productions that the SQL
//! assembler emitted for that scope. Lexer definitions stay byte-exact.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;

#[derive(Clone, Copy)]
struct ScopeRule<'a> {
    scope: usize,
    suffix: &'a str,
}

fn scope_parts(name: &str) -> Option<(&str, bool, &str)> {
    let (base, suffix) = name.split_once('_')?;
    let numbered = ["uch", "uk", "s", "w"].iter().any(|prefix| {
        base.strip_prefix(prefix)
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    });
    // The analytic and derived heads are simultaneously active before FROM.
    // Retaining their concrete rules limits the items predicted on each token.
    if !numbered && base != "jn" {
        return None;
    }
    let scalar = suffix.strip_prefix("sc_");
    Some((base, scalar.is_some(), scalar.unwrap_or(suffix)))
}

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

fn condition(scopes: &[usize]) -> String {
    match scopes {
        [one] => format!("eq(_, {one})"),
        [first, .., last] if last - first + 1 == scopes.len() => {
            format!("and(ge(_, {first}), le(_, {last}))")
        }
        _ => {
            let (left, right) = scopes.split_at(scopes.len() / 2);
            format!("or({}, {})", condition(left), condition(right))
        }
    }
}

type Alternatives<'a> = BTreeMap<&'a str, BTreeMap<(String, bool), Vec<usize>>>;

struct ScopeGrammar<'a> {
    rules: HashMap<&'a str, ScopeRule<'a>>,
    lexemes: HashMap<&'a str, usize>,
    entries: BTreeMap<&'a str, ScopeRule<'a>>,
    switches: BTreeSet<(&'a str, bool)>,
    alternatives: Alternatives<'a>,
    output: String,
}

impl<'a> ScopeGrammar<'a> {
    fn rewrite(&mut self, body: &'a str, local: Option<ScopeRule<'a>>) -> (String, bool) {
        let mut out = String::with_capacity(body.len());
        let mut inherits = false;
        atoms(body.trim(), |word, is_atom| {
            if !is_atom {
                out.push_str(word);
            } else if let Some(other) = self.rules.get(word) {
                match local {
                    Some(here) if here.scope == other.scope => {
                        inherits = true;
                        let _ = write!(out, "scope_rule_{}::_", other.suffix);
                    }
                    Some(here) if here.scope / 2 == other.scope / 2 => {
                        inherits = true;
                        let scalar = other.scope % 2 == 1;
                        self.switches.insert((other.suffix, scalar));
                        let _ = write!(
                            out,
                            "scope_switch_{}_{}::_",
                            other.suffix,
                            usize::from(scalar)
                        );
                    }
                    _ => {
                        self.entries.insert(word, *other);
                        out.push_str(word);
                    }
                }
            } else if word.as_bytes()[0].is_ascii_uppercase() || word.starts_with(['"', '/']) {
                // Each direct use would allocate a fresh native terminal symbol.
                // All references to a named parser rule share its terminal.
                let next = self.lexemes.len();
                let id = self.lexemes.entry(word).or_insert(next);
                let _ = write!(out, "scope_token_{id}");
            } else {
                out.push_str(word);
            }
        });
        (out, inherits)
    }
}

/// Each arm consumes exactly one lexeme and has the same continuation.
fn lexical_choice<'a>(
    rhs: &str,
    terms: &HashMap<&'a str, &'a str>,
    choices: &mut BTreeMap<Vec<&'a str>, usize>,
) -> Option<usize> {
    if !rhs.contains('|') {
        return None;
    }
    let values: Vec<_> = rhs
        .split('|')
        .map(|arm| terms.get(arm.trim()).copied())
        .collect::<Option<_>>()?;
    let next = choices.len();
    Some(*choices.entry(values).or_insert(next))
}

fn share_lexical_choices(grammar: &str) -> String {
    let mut terms: HashMap<_, _> = grammar
        .lines()
        .filter_map(declaration)
        .filter(|(name, _)| name.starts_with("scope_token_"))
        .map(|(name, rhs)| (name, rhs.trim()))
        .collect();
    // The SQL assembler also gives individual lexemes meaningful rule names.
    for (name, rhs) in grammar.lines().filter_map(declaration) {
        if let Some(&value) = terms.get(rhs.trim()) {
            terms.insert(name, value);
        }
    }
    let mut choices = BTreeMap::new();
    let mut out = String::with_capacity(grammar.len());
    for line in grammar.lines() {
        // At this stage parser bodies contain rule names and operators. All
        // string and regex literals are in the immutable lexical declarations.
        if !line.as_bytes().first().is_some_and(u8::is_ascii_lowercase) || !line.contains('|') {
            let _ = writeln!(out, "{line}");
            continue;
        }
        if let Some((name, rhs)) = declaration(line) {
            if let Some(id) = lexical_choice(rhs, &terms, &mut choices) {
                let _ = writeln!(out, "{name}: scope_choice_{id}");
                continue;
            }
        }
        let mut open = None;
        let mut cursor = 0;
        for (i, byte) in line.bytes().enumerate() {
            if byte == b'(' {
                open = Some(i);
            } else if byte == b')' {
                if let Some(start) = open.take() {
                    if let Some(id) = lexical_choice(&line[start + 1..i], &terms, &mut choices) {
                        let _ = write!(out, "{}scope_choice_{id}", &line[cursor..start]);
                        cursor = i + 1;
                    }
                }
            }
        }
        let _ = writeln!(out, "{}", &line[cursor..]);
    }
    for (values, id) in choices {
        let _ = writeln!(
            out,
            "scope_choice_{id}: SCOPE_CHOICE_{id}\nSCOPE_CHOICE_{id}: {}",
            values.join(" | ")
        );
    }
    out
}

/// Generated grammar items occupy one line plus zero or more leading-|
/// continuations, as checked by the grammar asset's build-time verifier.
pub(super) fn share_relation_scopes(grammar: &str) -> String {
    let mut scope_ids = BTreeMap::new();
    let mut rules = HashMap::new();
    let mut counts = HashMap::new();
    for (name, _) in grammar.lines().filter_map(declaration) {
        if let Some((base, scalar, suffix)) = scope_parts(name) {
            let next = scope_ids.len();
            let scope = 2 * *scope_ids.entry(base).or_insert(next) + usize::from(scalar);
            rules.insert(name, ScopeRule { scope, suffix });
            *counts.entry(suffix).or_insert(0) += 1;
        }
    }
    rules.retain(|_, rule| counts[rule.suffix] > 1);
    let mut compiled = ScopeGrammar {
        rules,
        lexemes: HashMap::new(),
        entries: BTreeMap::new(),
        switches: BTreeSet::new(),
        alternatives: BTreeMap::new(),
        output: String::with_capacity(grammar.len() / 2),
    };
    let mut lines = grammar.lines().peekable();
    while let Some(line) = lines.next() {
        // Parameterized DML arity rules also call concrete scope rules.
        let plain = declaration(line);
        let parameterized = line.split_once("::_").and_then(|(name, rest)| {
            (name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'))
                .then(|| rest.trim_start().strip_prefix(':').map(|rhs| (name, rhs)))
                .flatten()
        });
        let Some((name, rhs)) = plain.or(parameterized) else {
            let _ = writeln!(compiled.output, "{line}");
            continue;
        };
        if name.as_bytes()[0].is_ascii_uppercase() {
            let _ = writeln!(compiled.output, "{line}");
            continue;
        }
        let local = compiled.rules.get(name).copied();
        let (mut body, mut inherits) = compiled.rewrite(rhs, local);
        while let Some(next) = lines.next_if(|line| line.trim_start().starts_with('|')) {
            let (rewritten, inherited) = compiled.rewrite(next, local);
            body.push(' ');
            body.push_str(&rewritten);
            inherits |= inherited;
        }
        if let Some(local) = local {
            compiled
                .alternatives
                .entry(local.suffix)
                .or_default()
                .entry((body, inherits))
                .or_default()
                .push(local.scope);
        } else {
            let declaration = if parameterized.is_some() { "::_" } else { "" };
            let _ = writeln!(compiled.output, "{name}{declaration}: {body}");
        }
    }
    for (suffix, bodies) in compiled.alternatives {
        let _ = write!(compiled.output, "scope_rule_{suffix}::_: ");
        let guarded = bodies.len() > 1;
        for (idx, ((body, inherits), mut scopes)) in bodies.into_iter().enumerate() {
            if idx > 0 {
                compiled.output.push_str(" | ");
            }
            // A constant body also needs a guard so llguidance retains the
            // parameter on rules that do not forward it to a nested call.
            if guarded || !inherits {
                scopes.sort_unstable();
                let _ = write!(compiled.output, "( {body} ) %if {}", condition(&scopes));
            } else {
                compiled.output.push_str(&body);
            }
        }
        compiled.output.push('\n');
    }
    // llguidance 1.9 folds recursive placeholder aliases when optimizing. Pass
    // a constant or changed parameter only to a uniquely called binder. Its
    // call to the potentially recursive rule always forwards the parameter.
    // Reentry through an ordinary entry uses no parameter, or forwards it.
    for (entry, rule) in compiled.entries {
        let _ = writeln!(compiled.output, "{entry}: scope_bind_{entry}::{}\nscope_bind_{entry}::_: scope_rule_{}::_ %if eq(_, {})", rule.scope, rule.suffix, rule.scope);
    }
    for (suffix, scalar) in compiled.switches {
        let bit = usize::from(scalar);
        let op = if scalar { "set_bit" } else { "clear_bit" };
        let _ = writeln!(compiled.output, "scope_switch_{suffix}_{bit}::_: scope_arg_{suffix}_{bit}::{op}(0) %if ge(_, 0)\nscope_arg_{suffix}_{bit}::_: scope_rule_{suffix}::_ %if ge(_, 0)");
    }
    let mut lexemes: Vec<_> = compiled.lexemes.into_iter().collect();
    lexemes.sort_unstable_by_key(|(_, id)| *id);
    let sql_layout = grammar.lines().any(|line| line.starts_with("CALL_LPAREN:"));
    for (word, id) in lexemes {
        // Layout belongs to the upcoming lexeme. A function's punctuation owns
        // its single optional space, even when the name can also be a column.
        if sql_layout && !matches!(word, "CALL_LPAREN" | "CALL_EMPTY_PARENS") {
            let _ = writeln!(compiled.output, "scope_token_{id}: LAYOUT_TOKEN_{id}\nLAYOUT_TOKEN_{id}: /[ \\n]{{0,4}}/ {word}");
        } else {
            let _ = writeln!(compiled.output, "scope_token_{id}: {word}");
        }
    }
    share_lexical_choices(&compiled.output)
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
}
