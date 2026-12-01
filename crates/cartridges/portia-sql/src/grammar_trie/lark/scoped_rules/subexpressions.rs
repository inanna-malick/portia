//! Factor repeated EBNF groups from the generated parser rules. Lexical
//! alternatives consume exactly one lexeme; parser groups preserve each
//! terminal boundary and forward the caller’s llguidance scope parameter.
use super::declaration;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

/// Collect equal, parameter-free physical rules after the projection and EBNF
/// lowering. Replacing equal children can expose equal parents in the next
/// pass. A different column choice, guard or caller parameter stays distinct.
pub(super) fn share_identical_physical_rules(mut grammar: String) -> String {
    if !grammar.contains("\npn_") {
        return grammar;
    }
    loop {
        let mut first_body = HashMap::new();
        let mut aliases = HashMap::new();
        let mut lines = grammar.lines().peekable();
        while let Some(line) = lines.next() {
            if !line.starts_with("pn_")
                || lines.peek().is_some_and(|s| s.trim_start().starts_with('|'))
            {
                continue;
            }
            let Some((name, rhs)) = declaration(line) else {
                continue;
            };
            if rhs.contains("::") || rhs.contains(['%', '"', '/']) {
                continue;
            }
            let first = *first_body.entry(rhs.trim()).or_insert(name);
            if first != name {
                aliases.insert(name, first);
            }
        }
        if aliases.is_empty() {
            return grammar;
        }
        let mut out = String::with_capacity(grammar.len());
        for line in grammar.lines() {
            if !line.contains("pn_") || line.starts_with(|c: char| c.is_ascii_uppercase()) {
                let _ = writeln!(out, "{line}");
                continue;
            }
            let header = line.as_bytes().first().is_some_and(u8::is_ascii_lowercase);
            let body = if let Some((head, rhs)) = line.split_once(':').filter(|_| header) {
                if aliases.contains_key(head.trim_end()) {
                    continue;
                }
                out.push_str(head);
                out.push(':');
                rhs
            } else {
                line
            };
            let mut consumed = 0;
            super::atoms(body, |word, is_atom| {
                let renamed = if is_atom && word.starts_with("pn_") {
                    aliases.get(word).copied().unwrap_or(word)
                } else {
                    word
                };
                out.push_str(renamed);
                consumed += word.len();
            });
            out.push_str(&body[consumed..]); // Preserve a trailing comment verbatim.
            out.push('\n');
        }
        grammar = out;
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

// At this stage all literal and regex atoms have been interned. A candidate
// group contains only generated nonterminals and EBNF operators. Predicates
// and other parameter expressions are left untouched.
#[derive(Debug)]
struct Group {
    span: std::ops::Range<usize>,
    // Preorder index immediately after this subtree.
    next: usize,
    symbol: Option<usize>,
}

#[derive(Default)]
struct Symbol {
    count: usize,
    name: String,
}

#[derive(Default)]
struct Groups<'a> {
    nodes: Vec<Group>,
    keys: HashMap<&'a str, usize>,
    symbols: Vec<Symbol>,
}

impl<'a> Groups<'a> {
    fn start(&mut self, offset: usize) -> usize {
        let i = self.nodes.len();
        self.nodes.push(Group {
            span: offset..offset,
            next: i + 1,
            symbol: None,
        });
        i
    }

    fn finish(&mut self, i: usize, end: usize, source: &'a str) {
        let next = self.nodes.len();
        let node = &mut self.nodes[i];
        node.span.end = end;
        node.next = next;
        let text = &source[node.span.clone()];
        let symbol = *self.keys.entry(text).or_insert_with(|| {
            let id = self.symbols.len();
            self.symbols.push(Symbol::default());
            id
        });
        self.symbols[symbol].count += 1;
        node.symbol = Some(symbol);
    }

    fn scan(&mut self, source: &'a str) {
        let mut offset = 0;
        let mut stack = Vec::new();
        for line in source.split_inclusive('\n') {
            let start = offset;
            offset += line.len();
            if !line.as_bytes()[0].is_ascii_lowercase() || line.contains(['"', '/']) {
                continue;
            }
            let Some((_, body)) = line.split_once(": ") else {
                continue;
            };
            // Parameter calculations and guards are llguidance expressions, outside EBNF.
            let body = body.split_once(" %if ").map_or(body, |(rhs, _)| rhs);
            if body.contains("::")
                && body
                    .split("::")
                    .skip(1)
                    .any(|suffix| !suffix.starts_with('_'))
            {
                continue;
            }
            let base = start + (body.as_ptr() as usize - line.as_ptr() as usize);
            let bytes = body.as_bytes();
            let mut i = 0;
            stack.clear();
            while i < bytes.len() {
                match bytes[i] {
                    b'(' => {
                        stack.push(self.start(base + i));
                        i += 1;
                    }
                    b')' => {
                        i += 1;
                        if bytes
                            .get(i)
                            .is_some_and(|b| matches!(b, b'?' | b'*' | b'+'))
                        {
                            i += 1;
                        }
                        if let Some(node) = stack.pop() {
                            self.finish(node, base + i, source);
                        }
                    }
                    b'?' | b'*' | b'+' => {
                        let mut pos = i;
                        while pos > 0
                            && (bytes[pos - 1].is_ascii_alphanumeric()
                                || matches!(bytes[pos - 1], b'_' | b':'))
                        {
                            pos -= 1;
                        }
                        if pos < i && bytes[pos].is_ascii_lowercase() {
                            let node = self.start(base + pos);
                            self.finish(node, base + i + 1, source);
                        }
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
        }
        for (id, symbol) in self.symbols.iter_mut().enumerate() {
            if symbol.count > 1 {
                symbol.name = format!("expr_group_{id}");
            }
        }
    }

    fn emit(
        &self,
        source: &str,
        bytes: std::ops::Range<usize>,
        nodes: std::ops::Range<usize>,
        out: &mut String,
    ) {
        let mut i = nodes.start;
        let mut cursor = bytes.start;
        while i < nodes.end {
            let node = &self.nodes[i];
            if let Some(id) = node.symbol {
                let symbol = &self.symbols[id];
                if symbol.count > 1 {
                    out.push_str(&source[cursor..node.span.start]);
                    out.push_str(&symbol.name);
                    if source[node.span.clone()].contains("::_") {
                        out.push_str("::_");
                    }
                    cursor = node.span.end;
                    i = node.next;
                    continue;
                }
            }
            i += 1;
        }
        out.push_str(&source[cursor..bytes.end]);
    }
}

pub(super) fn share_repeated_groups(grammar: String) -> String {
    let mut groups = Groups::default();
    groups.scan(&grammar);
    let mut out = String::with_capacity(grammar.len());
    groups.emit(&grammar, 0..grammar.len(), 0..groups.nodes.len(), &mut out);
    let mut defined = vec![false; groups.symbols.len()];
    for (i, node) in groups.nodes.iter().enumerate() {
        let Some(id) = node.symbol else { continue };
        if !defined[id] && groups.symbols[id].count > 1 {
            defined[id] = true;
            out.push_str(&groups.symbols[id].name);
            if grammar[node.span.clone()].contains("::_") {
                out.push_str("::_");
            }
            out.push_str(": ");
            groups.emit(&grammar, node.span.clone(), i + 1..node.next, &mut out);
            out.push('\n');
        }
    }
    out
}
