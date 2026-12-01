//! Factor repeated EBNF groups from the generated parser rules. Lexical
//! alternatives consume exactly one lexeme; parser groups preserve each
//! terminal boundary and forward the caller’s llguidance scope parameter.
use super::declaration;
use regex::Regex;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;
use std::sync::LazyLock;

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

pub(super) fn share_lexical_choices(grammar: &str) -> String {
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

// The lowerer has already interned all literals. Match only sequences and
// alternatives of whole generated rule references, or a quantified reference.
// Parenthesized masks/parameter predicates and user-defined literals stay opaque.
static GROUP: LazyLock<Regex> = LazyLock::new(|| {
    let rule = r"[a-z][A-Za-z0-9_]*(?:::_)?";
    let operand = format!("{rule}[?*+]?");
    Regex::new(&format!(
        r"\(\s*{operand}(?:\s+(?:\|\s*)?{operand})+\s*\)[?*+]?|\b{rule}[?*+]"
    ))
    .expect("static generated-rule EBNF expression")
});

fn parser_body(line: &str) -> Option<(&str, &str)> {
    if !line.as_bytes().first().is_some_and(u8::is_ascii_lowercase) || line.contains(['"', '/']) {
        return None;
    }
    line.split_once(": ")
}

pub(super) fn share_repeated_groups(mut grammar: String) -> String {
    let mut next_id = 0;
    // Factoring inside out exposes containing groups. The pass bound limits
    // assembler work; any unshared groups have their original exact meaning.
    for _ in 0..5 {
        let mut counts = HashMap::new();
        for (_, body) in grammar.lines().filter_map(parser_body) {
            for part in GROUP.find_iter(body) {
                *counts.entry(part.as_str()).or_insert(0usize) += 1;
            }
        }
        let mut names = HashMap::new();
        let mut definitions = String::new();
        let mut out = String::with_capacity(grammar.len());
        for line in grammar.lines() {
            if let Some((name, body)) = parser_body(line) {
                let _ = write!(out, "{name}: ");
                let mut cursor = 0;
                for part in GROUP.find_iter(body) {
                    let text = part.as_str();
                    if counts[text] < 2 {
                        continue;
                    }
                    let rule = names.entry(text).or_insert_with(|| {
                        let arg = if text.contains("::_") { "::_" } else { "" };
                        let rule = format!("expr_group_{next_id}{arg}");
                        next_id += 1;
                        let _ = writeln!(definitions, "{rule}: {text}");
                        rule
                    });
                    out.push_str(&body[cursor..part.start()]);
                    out.push_str(rule);
                    cursor = part.end();
                }
                out.push_str(&body[cursor..]);
            } else {
                out.push_str(line);
            }
            out.push('\n');
        }
        if definitions.is_empty() {
            break;
        }
        out.push_str(&definitions);
        grammar = out;
    }
    grammar
}
