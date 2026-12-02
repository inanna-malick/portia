//! Factor the first projected symbol across concrete FROM witnesses. In
//! particular a SELECT followed by SUM should predict the SUM continuation
//! once before opening its argument, even when dozens of table sets are live.
#[path = "residual.rs"]
mod residual;

use crate::grammar_trie::lark::scoped_rules::literal_end;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;

fn token_end(s: &str) -> usize {
    let b = s.as_bytes();
    match b[0] {
        b'"' | b'/' => literal_end(b, 0),
        b'(' => {
            let mut depth = 1usize;
            let mut i = 1;
            while i < b.len() {
                match b[i] {
                    b'"' | b'/' => {
                        i = literal_end(b, i);
                        continue;
                    }
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            return i + 1;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            s.len()
        }
        _ => b
            .iter()
            .position(|c| {
                c.is_ascii_whitespace()
                    || matches!(c, b'?' | b'*' | b'+' | b'{' | b'(' | b')' | b'|')
            })
            .unwrap_or(s.len())
            .max(1),
    }
}

fn choices(s: &str) -> Vec<&str> {
    let mut result = Vec::new();
    let mut start = 0;
    let mut i = 0;
    let b = s.as_bytes();
    while i < b.len() {
        match b[i] {
            b'"' | b'/' => i += literal_end(&b[i..], 0),
            b'(' => i += token_end(&s[i..]),
            b'|' => {
                result.push(s[start..i].trim());
                i += 1;
                start = i;
            }
            _ => i += 1,
        }
    }
    result.push(s[start..].trim());
    result
}

type Arms = BTreeMap<String, Vec<String>>;

struct Row<'a> {
    prefix: &'a str,
    rules: HashMap<&'a str, Cow<'a, str>>,
    rests: RefCell<Vec<String>>,
    starters: RefCell<HashMap<(Phase, String), bool>>,
}

impl<'a> Row<'a> {
    fn new(prefix: &'a str, source: &'a str) -> Self {
        let mut rules = HashMap::<&str, Cow<str>>::new();
        let mut current = "";
        for line in source.lines() {
            if let Some((name, body)) = line
                .split_once(':')
                .filter(|(name, _)| name.starts_with(prefix))
            {
                current = name.trim_end();
                rules.insert(current, Cow::Borrowed(body.trim()));
            } else if line.trim_start().starts_with('|') {
                if let Some(body) = rules.get_mut(current) {
                    let body = body.to_mut();
                    body.push(' ');
                    body.push_str(line.trim());
                }
            } else {
                current = "";
            }
        }
        Self {
            prefix,
            rules,
            rests: RefCell::default(),
            starters: RefCell::default(),
        }
    }

    fn local_body(&self, name: &str) -> Option<String> {
        if !name.starts_with(self.prefix) {
            return None;
        }
        if let Some(body) = self.rules.get(name) {
            return Some(body.to_string());
        }
        let i = name
            .strip_prefix(self.prefix)?
            .strip_prefix("suspend_")?
            .parse::<usize>()
            .ok()?;
        self.rests
            .borrow()
            .get(i)
            .cloned()
            .filter(|s| !s.is_empty())
    }

    fn reserve(&self) -> (usize, String) {
        let mut rests = self.rests.borrow_mut();
        let id = rests.len();
        rests.push(String::new());
        (id, format!("{}suspend_{id}", self.prefix))
    }

    fn definitions(self) -> String {
        let mut out = String::new();
        for (i, rhs) in self.rests.into_inner().into_iter().enumerate() {
            let _ = writeln!(out, "{}suspend_{i}: {rhs}", self.prefix);
        }
        out
    }

    fn head(&self, head: &str, phase: Phase, trie: &mut Prefixes) {
        let body = self.rules[head]
            .strip_prefix("K_SELECT SELECT_MODIFIER? ")
            .expect("SELECT Mealy head");
        self.prefixes(phase, vec![body.to_owned()], trie);
    }

    /// Only the overlapping aggregate openings need a shared derivative in
    /// the intermediate states. A production with disjoint first symbols can
    /// remain the original complete operand, including its existing recursion.
    fn leads_to(&self, phase: Phase, symbol: &str, seen: &mut HashSet<String>) -> bool {
        // SQLite's unary aggregate and binary scalar MIN/MAX share a spelling.
        // A binary call's ordinary scalar operand already has one typed native
        // entry. Derive only the competing paths where an aggregate appears
        // inside that binary function, preserving both function signatures.
        if matches!(phase, Phase::Operand)
            && symbol.strip_prefix(self.prefix) == Some("sc_arg1_value")
        {
            return false;
        }
        // The scalar and aggregate operands of ABS and SIGN already have typed
        // entries. Expose the mixed expression's overlapping scalar/aggregate
        // starters without duplicating either of those complete operands.
        if phase == Phase::UnaryOperand
            && matches!(
                symbol.strip_prefix(self.prefix),
                Some("sc_arg1_num" | "d1_agg_inner")
            )
        {
            return false;
        }
        if phase.exposes_first_symbols() || phase.after(symbol).is_some() {
            return true;
        }
        if !symbol.starts_with(self.prefix) {
            return false;
        }
        let key = (phase, symbol.to_owned());
        if let Some(&answer) = self.starters.borrow().get(&key) {
            return answer;
        }
        let Some(body) = self.local_body(symbol) else {
            return false;
        };
        if !seen.insert(symbol.to_owned()) {
            return true;
        }
        let answer = self.rhs_leads_to(phase, &body, seen);
        seen.remove(symbol);
        self.starters.borrow_mut().insert(key, answer);
        answer
    }

    fn rhs_leads_to(&self, phase: Phase, rhs: &str, seen: &mut HashSet<String>) -> bool {
        choices(rhs).into_iter().any(|arm| {
            if arm.is_empty() {
                return true;
            }
            let end = token_end(arm);
            let atom = &arm[..end];
            let suffix = &arm[end..];
            if let Some(rest) = suffix.strip_prefix('?') {
                if self.rhs_leads_to(phase, rest.trim(), seen) {
                    return true;
                }
            }
            if matches!(suffix.as_bytes().first(), Some(b'*' | b'+' | b'{')) {
                return true;
            }
            if atom.starts_with('(') {
                self.rhs_leads_to(phase, &atom[1..atom.len() - 1], seen)
            } else {
                atom == r#""""# || self.leads_to(phase, atom, seen)
            }
        })
    }

    fn prefixes(&self, phase: Phase, mut bodies: Vec<String>, trie: &mut Prefixes) {
        bodies.sort_unstable();
        bodies.dedup();
        let mut d = Derivative {
            row: self,
            phase,
            work: bodies.into_iter().map(|b| (b, String::new())).collect(),
            returns: HashMap::new(),
            words: Arms::new(),
        };
        while let Some((rhs, tail)) = d.work.pop() {
            d.expand(&rhs, &tail);
        }
        for (_, (id, mut tails)) in d.returns {
            tails.sort_unstable();
            tails.dedup();
            for tail in &mut tails {
                if tail.is_empty() {
                    *tail = r#""""#.into();
                }
            }
            self.rests.borrow_mut()[id] = tails.join(" | ");
        }
        let mut ordinary = Vec::new();
        for (word, mut tails) in d.words {
            tails.sort_unstable();
            tails.dedup();
            if let Some(next) = phase.after(&word) {
                self.prefixes(next, tails, trie.branches.entry(word).or_default());
            } else if phase.exposes_first_symbols() {
                trie.branches.entry(word).or_default().tails.extend(tails);
            } else {
                ordinary.extend(tails.into_iter().map(|tail| join(&word, &tail)));
            }
        }
        // These arms no longer need to distinguish another opening. Retain
        // them under one complete physical field in this caller's frame.
        if !ordinary.is_empty() {
            let (id, symbol) = self.reserve();
            self.rests.borrow_mut()[id] = ordinary.join(" | ");
            trie.tails.push(symbol);
        }
    }
}

// The left corner of a named production may have many callers. Record all
// of their continuations in one private rule for this frame and prefix, then
// expand the callee just once. This is the CFG left-corner transformation:
// retaining the source witness in the continuation prevents scope crossover.
struct Derivative<'row, 'source> {
    row: &'row Row<'source>,
    phase: Phase,
    work: Vec<(String, String)>,
    returns: HashMap<String, (usize, Vec<String>)>,
    words: Arms,
}

impl Derivative<'_, '_> {
    fn expand(&mut self, rhs: &str, tail: &str) {
        for arm in choices(rhs) {
            if arm.is_empty() {
                if tail.is_empty() {
                    self.words
                        .entry(r#""""#.into())
                        .or_default()
                        .push(String::new());
                } else {
                    self.expand(tail, "");
                }
                continue;
            }
            let end = token_end(arm);
            let token = &arm[..end];
            let suffix = &arm[end..];
            let repeat_len = match suffix.as_bytes().first() {
                Some(b'*' | b'+') => 1,
                Some(b'{') => suffix.find('}').expect("emitted EBNF bound") + 1,
                _ => 0,
            };
            if repeat_len != 0 {
                let rest = join(suffix[repeat_len..].trim_start(), tail);
                self.words
                    .entry(arm[..end + repeat_len].to_owned())
                    .or_default()
                    .push(rest);
                continue;
            }
            let rest = if let Some(suffix) = suffix.strip_prefix('?') {
                let rest = join(suffix.trim_start(), tail);
                self.expand(&rest, "");
                rest
            } else {
                join(suffix.trim_start(), tail)
            };
            if token == r#""""# {
                self.expand(&rest, "");
            } else if token.starts_with('(') && token.ends_with(')') {
                self.expand(&token[1..token.len() - 1], &rest);
            } else if !self.row.leads_to(self.phase, token, &mut HashSet::new()) {
                self.words.entry(token.to_owned()).or_default().push(rest);
            } else if let Some((_, tails)) = self.returns.get_mut(token) {
                tails.push(rest);
            } else if let Some(body) = self.row.local_body(token) {
                let (id, symbol) = self.row.reserve();
                self.returns.insert(token.to_owned(), (id, vec![rest]));
                self.work.push((body, symbol));
            } else {
                self.words.entry(token.to_owned()).or_default().push(rest);
            }
        }
    }
}
fn join(a: &str, b: &str) -> String {
    if a.is_empty() {
        b.to_owned()
    } else if b.is_empty() {
        a.to_owned()
    } else {
        format!("{a} {b}")
    }
}

// Parentheses and searched CASE can reach the same ambiguous function opening
// as the outermost field. Stop as soon as the first operand is visible. Each
// transition consumes a SQL grammar symbol, with no recursive unfolding of
// parenthesized expressions or CASE statements.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum Phase {
    // A compound arm, derived SELECT, or exposed CASE condition needs its
    // common first symbol but can keep the remainder on its original return.
    FirstSymbol,
    // Scalar, aggregate and mixed fields may all begin with ABS or SIGN. A
    // leading sign leaves each candidate alive until the following operand.
    UnaryOperand,
    CteProjection,
    CteOperand,
    CteCase,
    Projection,
    Parenthesized,
    Case,
    Condition,
    Operand,
}

impl Phase {
    fn exposes_first_symbols(self) -> bool {
        matches!(
            self,
            Self::Projection
                | Self::CteProjection
                | Self::FirstSymbol
                | Self::UnaryOperand
                | Self::Operand
                | Self::CteOperand
                | Self::CteCase
        )
    }

    fn after(self, word: &str) -> Option<Self> {
        if matches!(self, Self::CteProjection) {
            return match word {
                "agg_open" | "sqlite_binary_open" => Some(Self::CteOperand),
                _ => None,
            };
        }
        match (self, word) {
            (Self::Projection, "NUM_FUNC1_OPEN") => Some(Self::UnaryOperand),
            (Self::UnaryOperand, "ADD_OP" | "physical_unary_prefix") => Some(Self::FirstSymbol),
            (Self::CteOperand, "K_CASE") => Some(Self::CteCase),
            (Self::CteCase, "WHEN_HEAD") => Some(Self::FirstSymbol),
            (Self::Projection | Self::Parenthesized | Self::Condition, "sqlite_binary_open") => {
                Some(Self::Operand)
            }
            (Self::Projection, r#""(""#) => Some(Self::Parenthesized),
            (Self::Projection | Self::Parenthesized, "K_CASE") => Some(Self::Case),
            (Self::Case, "WHEN_HEAD") => Some(Self::Condition),
            _ => None,
        }
    }
}

#[derive(Default)]
struct Prefixes {
    branches: BTreeMap<String, Prefixes>,
    tails: Vec<String>,
}

impl Prefixes {
    fn count_reused<'a>(&'a self, counts: &mut HashMap<&'a str, usize>) {
        for child in self.branches.values() {
            child.count_reused(counts);
        }
        let unique: HashSet<_> = self.tails.iter().filter(|s| s.contains(' ')).collect();
        for tail in unique {
            *counts.entry(tail.as_str()).or_default() += 1;
        }
    }

    fn emit<'a>(
        &'a self,
        out: &mut String,
        head: &str,
        next_id: &mut usize,
        counts: &HashMap<&str, usize>,
        suffixes: &mut HashMap<&'a str, usize>,
    ) -> String {
        let mut options = Vec::new();
        for (word, branch) in &self.branches {
            let rhs = branch.emit(out, head, next_id, counts, suffixes);
            let name = format!("{head}_after_{}", *next_id);
            *next_id += 1;
            let _ = writeln!(out, "{name}: {rhs}");
            options.push(format!("{word} {name}"));
        }
        for tail in &self.tails {
            if counts.get(tail.as_str()).copied().unwrap_or_default() > 1 {
                let next = suffixes.len();
                let id = suffixes.entry(tail).or_insert(next);
                options.push(format!("pn_remainder_{id}"));
            } else {
                options.push(tail.clone());
            }
        }
        residual::factor(options)
    }
}

#[derive(Default)]
pub(in super::super) struct Starts {
    core: Prefixes,
    ordered: Prefixes,
    cte: Prefixes,
    comma_starts: BTreeMap<String, usize>,
}

impl Starts {
    /// After the first scalar, both the comma and the next field belong to this
    /// frame. Share the comma and the first symbol while keeping the remainder
    /// with its original scalar or GROUP-required return.
    pub(in super::super) fn after_scalar(&mut self, prefix: &str, source: &str) -> String {
        let row = Row::new(prefix, source);
        let mut pending = vec![
            format!("{prefix}sc_res_col {prefix}ord_ms_2"),
            format!("{prefix}agg_res_col {prefix}ord_mm_2"),
            format!("{prefix}group_calc_mark {prefix}ord_mm_2"),
        ];
        let mut branches = Arms::new();
        while let Some(rhs) = pending.pop() {
            for arm in choices(&rhs) {
                let (first, rest) = arm.split_at(token_end(arm));
                let rest = if let Some(suffix) = rest.strip_prefix('?') {
                    pending.push(suffix.trim().to_owned());
                    suffix
                } else {
                    rest
                };
                // Keep complete typed operands opaque. Expanding them here would
                // open their FROM witnesses before the closing first-field token.
                let expand = matches!(
                    first.strip_prefix(prefix),
                    Some(
                        "sc_res_col" | "sc_select_value" | "agg_res_col" | "agg_proj_expr"
                            | "agg_atom" | "group_calc_mark" | "group_calc_calc"
                            | "group_calc_value" | "sc_arg2_window" | "sc_arg2_win_call"
                    )
                );
                if expand {
                    if let Some(body) = row.rules.get(first) {
                        pending.extend(
                            choices(body).into_iter().map(|choice| join(choice, rest.trim())),
                        );
                        continue;
                    }
                }
                branches
                    .entry(first.to_owned())
                    .or_default()
                    .push(rest.trim().to_owned());
            }
        }
        let mut result = Vec::with_capacity(branches.len());
        for (symbol, mut tails) in branches {
            let next = self.comma_starts.len();
            let id = self.comma_starts.entry(symbol).or_insert(next);
            tails.sort_unstable();
            tails.dedup();
            let rhs = match tails.as_slice() {
                [only] => only.clone(),
                _ => format!("( {} )", tails.join(" | ")),
            };
            result.push(format!("pn_comma_{id} {rhs}"));
        }
        result.join(" | ")
    }

    pub(in super::super) fn include(
        &mut self,
        prefix: &str,
        source: &str,
        with_join: bool,
        with_cte: bool,
    ) -> String {
        let row = Row::new(prefix, source);
        if with_join {
            row.head(&format!("{prefix}core"), Phase::FirstSymbol, &mut self.core);
            row.head(
                &format!("{prefix}ord"),
                Phase::Projection,
                &mut self.ordered,
            );
        }
        if with_cte {
            row.head(&format!("{prefix}cte"), Phase::CteProjection, &mut self.cte);
        }
        row.definitions()
    }

    pub(in super::super) fn emit(self, out: &mut String) {
        for (word, id) in &self.comma_starts {
            let _ = writeln!(out, r#"pn_comma_{id}: "," {word}"#);
        }
        let heads = [
            ("pn_core", &self.core),
            ("pn_ordered", &self.ordered),
            ("pn_cte", &self.cte),
        ];
        let mut counts = HashMap::new();
        let mut suffixes = HashMap::new();
        for (_, head) in heads {
            head.count_reused(&mut counts);
        }
        for (head, prefixes) in heads {
            if prefixes.branches.is_empty() {
                continue;
            }
            let rhs = prefixes.emit(out, head, &mut 0, &counts, &mut suffixes);
            let _ = writeln!(out, "{head}: K_SELECT SELECT_MODIFIER? ( {rhs} )");
        }
        let mut suffixes: Vec<_> = suffixes.into_iter().collect();
        suffixes.sort_unstable_by_key(|(_, id)| *id);
        for (rhs, id) in suffixes {
            let _ = writeln!(out, "pn_remainder_{id}: {rhs}");
        }
    }
}
