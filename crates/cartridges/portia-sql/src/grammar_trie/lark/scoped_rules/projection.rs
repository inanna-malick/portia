//! Share the bounded SELECT-column Mealy machine. Bits 0..16 retain the existing
//! relation scope. Bits 16..24 count the column position independently, including
//! when a USING projection changes the active relation scope mid-list.
use super::{atoms, condition_on};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;

const POSITION: &str = "[16:24]";
const RELATION: &str = "[0:16]";
const POSITION_MASK: u32 = 0xff0000;

#[derive(Clone, Copy)]
struct Stage<'a> {
    family: &'a str,
    position: u8,
}

fn declaration(line: &str) -> Option<(&str, &str, &str)> {
    let end = line.find(':')?;
    let name = line[..end].trim_end();
    if !name.as_bytes().first()?.is_ascii_lowercase()
        || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return None;
    }
    let rest = &line[end..];
    let params = if rest.starts_with("::_:") { "::_" } else { "" };
    Some((name, params, rest[params.len()..].strip_prefix(':')?.trim()))
}

fn stage(name: &str) -> Option<Stage<'_>> {
    let (family, ordinal) = name.rsplit_once('_')?;
    let (_, state) = family.rsplit_once('_')?;
    matches!(state, "ms" | "ma" | "mm").then_some(())?;
    Some(Stage {
        family,
        position: ordinal.parse().ok()?,
    })
}

struct Ladders<'a> {
    stages: HashMap<&'a str, Stage<'a>>,
    /// Calling a parametrized rule with a new relation requires two operations:
    /// clear the old relation and install the new one without changing the column.
    binders: BTreeMap<(&'a str, u16), usize>,
    setters: BTreeMap<(String, String, bool), usize>,
}

impl<'a> Ladders<'a> {
    /// A changed parameter may not target a recursive Lark placeholder;
    /// the upstream shortcut optimizer only forwards identity parameters.
    /// A private second symbol is called only from its own entry rule.
    fn call(&mut self, target: String, argument: String, inherited: bool) -> String {
        let next = self.setters.len();
        let id = self
            .setters
            .entry((target, argument, inherited))
            .or_insert(next);
        if inherited {
            format!("projection_set_{id}::_")
        } else {
            format!("projection_set_{id}")
        }
    }
    fn body(&mut self, body: &str, source: Option<Stage<'_>>) -> Option<String> {
        let mut output = String::with_capacity(body.len());
        let mut consumed = 0;
        let mut position = 0;
        let mut supported = true;
        atoms(body, |word, is_atom| {
            let begin = position;
            position += word.len();
            if !is_atom || begin < consumed || !supported {
                return;
            }
            let after_word = &body[position..];
            let target = self.stages.get(word).copied();
            let parameter = after_word.strip_prefix("::").map(|suffix| {
                let end = suffix
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .unwrap_or(suffix.len());
                &suffix[..end]
            });
            let replacement = if let Some(target) = target {
                let family = target.family;
                match (source, parameter) {
                    (None, None) => self.call(
                        format!("projection_{family}"),
                        (u32::from(target.position) << 16).to_string(),
                        false,
                    ),
                    (Some(current), None | Some("_"))
                        if current.position.checked_add(1) == Some(target.position) =>
                    {
                        self.call(
                            format!("projection_{family}"),
                            format!("incr({POSITION})"),
                            true,
                        )
                    }
                    (Some(current), Some("_")) if target.position == current.position => {
                        format!("projection_{family}::_")
                    }
                    (Some(current), Some(value)) if target.position == current.position => {
                        let Ok(scope) = value.parse::<u16>() else {
                            supported = false;
                            return;
                        };
                        let next = self.binders.len();
                        let id = self.binders.entry((family, scope)).or_insert(next);
                        let target = format!("projection_bind_{id}");
                        self.call(target, format!("bit_and({POSITION_MASK})"), true)
                    }
                    _ => {
                        supported = false;
                        return;
                    }
                }
            } else if source.is_some() && parameter == Some("_") {
                self.call(word.to_owned(), format!("bit_and({})", u16::MAX), true)
            } else if source.is_some()
                && word == "_"
                && after_word.trim_start().starts_with(',')
                && body[..begin].trim_end().ends_with('(')
            {
                RELATION.to_owned()
            } else {
                // A new kind of computed argument in a projection production must
                // retain its original numeric semantics until it has a lowering.
                if source.is_some() && parameter.is_some() {
                    supported = false;
                }
                return;
            };
            output.push_str(&body[consumed..begin]);
            output.push_str(&replacement);
            consumed = position + parameter.map_or(0, |value| 2 + value.len());
        });
        output.push_str(&body[consumed..]);
        supported.then_some(output)
    }
}

/// Emit `comma (field tail | other other_tail)` as separate transitions under
/// the same position guard. Each eligible projection state saves a native choice
/// symbol and each SELECT form keeps its own return addresses.
fn record_physical_continuation(
    alternatives: &mut BTreeMap<String, Vec<usize>>,
    continuation: &str,
    position: usize,
) {
    if let Some((comma, choices)) = continuation.split_once(" ( ").and_then(|(lead, group)| {
        let choices = group.strip_suffix(" )")?;
        // At this point terminals are interned. Expand only a single plain
        // symbol followed by a choice of symbol sequences, without nested EBNF.
        let is_symbol = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let plain_arm = |arm: &str| {
            !arm.is_empty() && arm.bytes().all(|b| is_symbol(b) || matches!(b, b':' | b' '))
        };
        (!lead.is_empty()
            && lead.bytes().all(is_symbol)
            && choices.contains(" | ")
            && choices.split(" | ").all(plain_arm))
            .then_some((lead, choices))
    }) {
        for arm in choices.split(" | ") {
            alternatives.entry(format!("{comma} {arm}")).or_default().push(position);
        }
    } else {
        alternatives.entry(continuation.to_owned()).or_default().push(position);
    }
}

/// The scope pass normalizes parser productions onto one line. Unknown escapes
/// from the finite ladder fall back to the concrete native grammar verbatim.
pub(super) fn share(grammar: String, relation_scopes: usize) -> String {
    if relation_scopes > usize::from(u16::MAX) / 2 {
        return grammar;
    }
    let stages: HashMap<_, _> = grammar
        .lines()
        .filter_map(declaration)
        .filter_map(|(name, _, _)| stage(name).map(|s| (name, s)))
        .collect();
    if stages.is_empty() {
        return grammar;
    }
    let mut ladders = Ladders {
        stages,
        binders: BTreeMap::new(),
        setters: BTreeMap::new(),
    };
    let mut groups: BTreeMap<&str, BTreeMap<String, Vec<usize>>> = BTreeMap::new();
    let mut out = String::with_capacity(grammar.len());
    for line in grammar.lines() {
        if let Some((name, params, body)) = declaration(line) {
            let current = ladders.stages.get(name).copied();
            // Only projection-state productions and their direct callers use
            // the position field. Copy all other typed expression families at once.
            if current.is_none()
                && !["_ms_", "_ma_", "_mm_"]
                    .iter()
                    .any(|stage| body.contains(stage))
            {
                let _ = writeln!(out, "{name}{params}: {body}");
                continue;
            }
            let Some(rhs) = ladders.body(body, current) else {
                return grammar;
            };
            if let Some(s) = current {
                let alternatives = groups.entry(s.family).or_default();
                let position = usize::from(s.position);
                // The capped projection ends with the same FROM rule at every column.
                // At earlier columns it follows a comma continuation as the final
                // top-level arm. A single trailing symbol is outside every EBNF group.
                if let Some((continuation, exit)) = rhs.rsplit_once(" | ").filter(|(_, exit)| {
                    !exit.is_empty() && exit.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                }) {
                    // The ordered scalar root and inferred CTE aliases still
                    // speculate over every possible FROM frame. Sharing their
                    // first comma bounds work at the preceding output alias.
                    let scoped_tail = s.family.contains("_core_")
                        || s.family.ends_with("_ord_ma")
                        || s.family.ends_with("_ord_mm");
                    if s.family.starts_with("pn_") && scoped_tail {
                        record_physical_continuation(alternatives, continuation, position);
                    } else {
                        alternatives.entry(continuation.to_owned()).or_default().push(position);
                    }
                    alternatives.entry(exit.to_owned()).or_default().push(position);
                } else {
                    alternatives.entry(rhs).or_default().push(position);
                }
            } else {
                let _ = writeln!(out, "{name}{params}: {rhs}");
            }
        } else {
            let _ = writeln!(out, "{line}");
        }
    }
    let mut bounded_families = HashSet::new();
    for (family, productions) in groups {
        if productions.len() > 1 {
            bounded_families.insert(format!("projection_{family}"));
        }
        let _ = write!(out, "projection_{family}::_: ");
        for (index, (rhs, mut positions)) in productions.into_iter().enumerate() {
            positions.sort_unstable();
            positions.dedup();
            let guard = condition_on(POSITION, &positions);
            if index > 0 {
                out.push_str(" | ");
            }
            let _ = write!(out, "( {rhs} ) %if {guard}");
        }
        out.push('\n');
    }
    for ((family, scope), id) in std::mem::take(&mut ladders.binders) {
        let call = ladders.call(
            format!("projection_{family}"),
            format!("bit_or({scope})"),
            true,
        );
        let _ = writeln!(
            out,
            "projection_bind_{id}::_: {call} %if le(_, 0xffffffffffffffff)"
        );
    }
    for ((target, arg, inherited), id) in ladders.setters {
        // A constant position can directly enter a machine with real guarded
        // alternatives. Only a forwarding placeholder needs a private apply rule
        // to keep llguidance from inlining a non-identity parameter.
        if !inherited && bounded_families.contains(&target) {
            let _ = writeln!(out, "projection_set_{id}: {target}::{arg}");
            continue;
        }
        let (param, guard) = if inherited {
            ("::_", " %if le(_, 0xffffffffffffffff)")
        } else {
            ("", "")
        };
        let _ = writeln!(out, "projection_set_{id}{param}: projection_apply_{id}::{arg}{guard}\nprojection_apply_{id}::_: {target}::_ %if le(_, 0xffffffffffffffff)");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::share_relation_scopes;
    use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
    use std::fmt::Write;

    #[test]
    fn physical_projection_keeps_each_ordered_and_compound_core_exit() {
        let concrete = r#"start: stmt | core " UNION " core | "WITH (" cte ")"
stmt: "SELECT x" pn_3_0_0_ord_ms_1
core: "SELECT x" pn_3_0_0_core_ms_1
cte: "SELECT x AS n" pn_3_0_0_cte_ms_1
pn_3_0_0_cte_ms_1: ",x AS m" pn_3_0_0_cte_ms_2 | end_ord
pn_3_0_0_cte_ms_2: end_ord
pn_3_0_0_ord_ms_1: "," ( "x" pn_3_0_0_ord_ms_2 | "y" pn_3_0_0_ord_ms_2 ) | end_ord
pn_3_0_0_core_ms_1: "," ( "x" pn_3_0_0_core_ms_2 | "y" pn_3_0_0_core_ms_2 ) | end_core
pn_3_0_0_ord_ms_2: end_ord
pn_3_0_0_core_ms_2: end_core
end_ord: " FROM t" " ORDER BY x"?
end_core: " FROM t"
"#;
        let compact = share_relation_scopes(concrete);
        assert!(compact.contains("incr([16:24])"));
        let merges = [b",x".to_vec(), b" FROM".to_vec(), b" ORDER".to_vec()];
        for (form, grammar) in [("concrete", concrete.to_owned()), ("folded", compact)] {
            let verifier = GrammarVerifier::new(
                TokenizerHarness::synthetic_byte_bpe(&merges, b"<eos>").unwrap(),
                GrammarUnderTest::Lark(grammar),
            )
            .unwrap();
            for (sql, accepted) in [
                ("SELECT x,x FROM t ORDER BY x", true),
                ("SELECT x,y FROM t ORDER BY x", true),
                ("SELECT x FROM t UNION SELECT x,x FROM t", true),
                ("SELECT x FROM t UNION SELECT x,x FROM t ORDER BY x", false),
                ("SELECT x,x,x FROM t ORDER BY x", false),
                ("SELECT x,x FROM t ORDER BY x UNION SELECT x FROM t", false),
                ("WITH (SELECT x AS n,x AS m FROM t ORDER BY x)", true),
                ("WITH (SELECT x AS n,x FROM t ORDER BY x)", false),
                ("SELECT x FROM t UNION SELECT x,x AS m FROM t", false),
            ] {
                assert_eq!(
                    verifier.verify_string_greedy(sql).unwrap().is_accepted(),
                    accepted,
                    "{form}: {sql}"
                );
            }
        }
    }

    #[test]
    fn projection_position_survives_a_scope_switch_and_rejects_a_thirteenth_column() {
        let mut concrete = String::from("start: \"a\" s0_o_ms_1 | \"b\" s1_o_ms_1\n");
        for (scope, token) in ["x", "s0_o_ms_12"].into_iter().enumerate() {
            let other = 1 - scope;
            for pos in 1..=12 {
                let _ = write!(concrete, "s{scope}_o_ms_{pos}: \"{token}\"");
                if pos < 12 {
                    let next = pos + 1;
                    let _ = write!(
                        concrete,
                        " ( \",\" s{scope}_o_ms_{next} | \"->\" s{other}_o_ms_{next} )?"
                    );
                }
                concrete.push('\n');
            }
        }
        let compact = share_relation_scopes(&concrete);
        assert!(compact.contains("incr([16:24])"));
        let merges = [b",x".to_vec(), b"->s0".to_vec(), b"_ms_12".to_vec()];
        let verifier = |grammar| {
            GrammarVerifier::new(
                TokenizerHarness::synthetic_byte_bpe(&merges, b"<eos>").unwrap(),
                GrammarUnderTest::Lark(grammar),
            )
            .unwrap()
        };
        let original = verifier(concrete);
        let folded = verifier(compact);
        for (text, legal) in [
            ("ax".to_owned(), true),
            (format!("ax{}", ",x".repeat(11)), true),
            (format!("ax{}", ",x".repeat(12)), false),
            (format!("ax{}->s0_o_ms_12", ",x".repeat(10)), true),
            (format!("ax{}->s0_o_ms_12", ",x".repeat(11)), false),
            ("ax->x".to_owned(), false),
            ("bs0_o_ms_12->x->s0_o_ms_12".to_owned(), true),
            ("bs0_o_ms_12,x".to_owned(), false),
        ] {
            for verifier in [&original, &folded] {
                assert_eq!(
                    verifier.verify_string_greedy(&text).unwrap().is_accepted(),
                    legal,
                    "{text}"
                );
            }
        }
    }
}
