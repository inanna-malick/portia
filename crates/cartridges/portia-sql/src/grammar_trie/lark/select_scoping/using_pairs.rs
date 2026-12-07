//! Key-grouped pair- and chain-scoped `JOIN ... USING (...)` lazy-handoff `.lark` rule
//! emission across top-level `SELECT` and `subquery_stmt` / `exists_subquery_stmt`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::schema::TableSchema;

use crate::backend::SqlDialectKind;

use super::analytical::MAX_JOIN_HOPS;
use super::super::numeric_exprs::SelectExprColumnPartition;
use super::expr_family::{emit_full_scoped_select_exprs, extend_typing_with_using_terms};
use super::mealy_heads::{emit_from_tails_ord_and_core, emit_post_handoff_mealy_tails, OrderedEnd};
use super::{
    AllSharedUsingSpec, CompiledReadRelationSpec, DiscoveredUsingCol, DiscoveredUsingPair,
    ScopedColumnTyping, SubqueryBudget,
};

const MAX_USING_CHAINS: usize = 4;

pub(super) struct UsingMealyGroups {
    pub head_prefixes: Vec<String>,
    pub from_prefixes: Vec<String>,
}

fn non_colliding_lead_tables<'a>(
    rel_specs: &'a [CompiledReadRelationSpec],
    i: usize,
    j: usize,
    col_keys: &BTreeSet<String>,
    only_unread: bool,
) -> Vec<(usize, &'a str)> {
    rel_specs
        .iter()
        .enumerate()
        .filter(|(k, rk)| {
            *k != i
                && *k != j
                && (!only_unread || rk.allowed_single)
                && !rk.has_self_fk
                && !rk.has_any_col_key(col_keys)
        })
        .map(|(index, rk)| (index, rk.tbl_term_name.as_str()))
        .collect()
}

fn shared_pivot_endpoints(
    pa: &DiscoveredUsingPair,
    pb: &DiscoveredUsingPair,
) -> Option<(usize, usize, usize)> {
    if pa.i == pb.i {
        Some((pa.j, pa.i, pb.j))
    } else if pa.i == pb.j {
        Some((pa.j, pa.i, pb.i))
    } else if pa.j == pb.i {
        Some((pa.i, pa.j, pb.j))
    } else if pa.j == pb.j {
        Some((pa.i, pa.j, pb.i))
    } else {
        None
    }
}

/// An additional relation can extend the coalesced key only if it
/// supplies the entire singleton key. A noncolliding relation joins on ON.
fn pair_extras<'a>(
    pair: &'a DiscoveredUsingPair,
    relations: &'a [CompiledReadRelationSpec],
) -> impl Iterator<Item = (usize, &'a str, bool)> {
    relations.iter().enumerate().filter_map(move |(k, rel)| {
        if k == pair.i || k == pair.j || rel.has_self_fk {
            return None;
        }
        let using = rel.has_any_col_key(&pair.col_keys);
        (!using || (pair.col_keys.len() == 1 && rel.has_all_col_keys(&pair.col_keys))).then_some((
            k,
            rel.tbl_term_name.as_str(),
            using,
        ))
    })
}

/// The USING endpoints are distinct and each extra bare table differs from
/// both. Carry each consumed extra through the remaining optional hops.
fn emit_pair_sources(
    out: &mut String,
    name: &str,
    pair: &DiscoveredUsingPair,
    relations: &[CompiledReadRelationSpec],
    ends: [&str; 2],
    constraint: &str,
    need_unread: bool,
) -> Vec<String> {
    let [left, right] = ends;
    let extra: Vec<_> = pair_extras(pair, relations)
        .map(|(i, table, using)| {
            let cond = if using {
                &pair.using_clause
            } else {
                constraint
            };
            (i, format!("join_operator {table} {cond}"))
        })
        .collect();
    let tail = format!("{name}_tail");
    // A pair and three distinct extras fit the four-hop frame. Larger
    // catalogs without a native table mask retain their index-based tail.
    let masked = extra.len() > 2 && relations.len() <= u64::BITS as usize;
    if extra.len() > 1 {
        let arms = |next: Option<&str>| extra.iter().map(|(i, hop)| {
            if masked {
                let more = next.map(|n| format!(" {n}::set_bit({i})")).unwrap_or_default();
                format!("( {hop}{more} ) %if bit_clear({i})")
            } else { format!("( {hop} ) %if ne(_, {i})") }
        }).collect::<Vec<_>>().join(" | ");
        let last = format!("{tail}_last");
        if masked {
            let _ = writeln!(out, "{last}::_: {last}_hop::_? %if le(_, 0xffffffffffffffff)\n{last}_hop::_: {}", arms(None));
        }
        let _ = writeln!(out, "{tail}::_: {tail}_hop::_? %if le(_, 0xffffffffffffffff)\n{tail}_hop::_: {}", arms(masked.then_some(last.as_str())));
    }
    let continuation = |index: usize| {
        if masked {
            format!(" {tail}::{:#x}", 1u64 << index)
        } else if extra.len() > 1 {
            format!(" {tail}::{index}")
        } else {
            String::new()
        }
    };
    let pair_clause = format!(
        "( {left} join_operator {right} | {right} join_operator {left} ) {}",
        pair.using_clause
    );
    let mut sources = Vec::new();
    let hops: Vec<_> = extra
        .iter()
        .filter(|(i, _)| !need_unread || relations[*i].allowed_single)
        .map(|(i, hop)| format!("{hop}{}", continuation(*i)))
        .collect();
    if !hops.is_empty() {
        let tail = format!("{name}_extra");
        let _ = writeln!(out, "{tail}: {}", hops.join(" | "));
        let optional = if need_unread { "" } else { "?" };
        sources.push(format!("{pair_clause} {tail}{optional}"));
    } else if !need_unread {
        sources.push(pair_clause);
    }
    let leads = non_colliding_lead_tables(relations, pair.i, pair.j, &pair.col_keys, need_unread);
    if !leads.is_empty() {
        let after = format!("{name}_after_lead");
        let _ = writeln!(out, "{after}: join_operator ( {left} {constraint} join_operator {right} | {right} {constraint} join_operator {left} ) {}", pair.using_clause);
        sources.extend(
            leads
                .into_iter()
                .map(|(i, lead)| format!("{lead} {after}{}", continuation(i))),
        );
    }
    sources
}

pub(super) struct PairScope<'a> {
    pub aliases: bool,
    pub need_unread: bool,
    /// Constraint rule names include ON. Before USING the key is unmerged.
    pub before_on: &'a str,
    pub after_on: &'a str,
}

/// A pair is known statically, but its visible names depend on the aliases
/// and the optional lead and extra tables consumed at this particular cursor.
pub(super) fn emit_scoped_pair_sources(
    out: &mut String,
    name: &str,
    pair: &DiscoveredUsingPair,
    relations: &[CompiledReadRelationSpec],
    scope: PairScope<'_>,
    ending: &str,
) -> bool {
    let extra: Vec<_> = pair_extras(pair, relations).collect();
    if scope.need_unread && !extra.iter().any(|(i, _, _)| relations[*i].allowed_single) {
        return false;
    }
    let rule = |out: &mut String, name: &str, arms: Vec<String>| {
        let _ = writeln!(
            out,
            "{name}::_: ( {} ) %if le(_, 0xffffffffffffffff)",
            arms.join(" | ")
        );
    };
    let mut first = Vec::new();
    let leads =
        non_colliding_lead_tables(relations, pair.i, pair.j, &pair.col_keys, scope.need_unread);
    let endpoint = |index: usize, next: &str| {
        let table = &relations[index].tbl_term_name;
        let mut arms = vec![format!("{table} {next}::set_bit({index})")];
        if scope.aliases {
            arms.push(format!("{table} anal_alias {next}::_"));
        }
        arms.join(" | ")
    };
    let mut led = Vec::new();
    for (i, j) in [(pair.i, pair.j), (pair.j, pair.i)] {
        let second = format!("{name}_second_{i}");
        first.push(endpoint(i, &second));
        let right = endpoint(j, &format!("{name}_using"));
        rule(out, &second, vec![format!("join_operator ( {right} )")]);
        if !leads.is_empty() {
            let before = format!("{name}_on_{i}");
            led.push(endpoint(i, &before));
            let right = endpoint(j, &format!("{name}_led_using"));
            rule(
                out,
                &before,
                vec![format!("{}::_ join_operator ( {right} )", scope.before_on)],
            );
        }
    }
    if !leads.is_empty() {
        let lead = format!("{name}_lead");
        first.extend(
            leads
                .iter()
                .map(|(i, tbl)| format!("{tbl} {lead}::set_bit({i})")),
        );
        rule(
            out,
            &lead,
            vec![format!("join_operator ( {} )", led.join(" | "))],
        );
    }
    rule(out, name, first);
    let last = format!("{name}_last");
    // Consume each extra's name once. Its constraint and successor inherit
    // that same word. The recursive expression is always called with identity.
    let emit_hops = |out: &mut String, label: &str, next: &str, unread: bool| {
        let mut hops = Vec::new();
        for using in [false, true] {
            let after = format!("{name}_{label}_{}", if using { "key" } else { "on" });
            let before = hops.len();
            for &(i, table, with_key) in &extra {
                if with_key == using && (!unread || relations[i].allowed_single) {
                    hops.push(format!(
                        "( join_operator {table} {after}::set_bit({i}) ) %if bit_clear({i})"
                    ));
                }
            }
            if hops.len() != before {
                let constraint = if using {
                    pair.using_clause.clone()
                } else {
                    format!("{}::_", scope.after_on)
                };
                rule(out, &after, vec![format!("{constraint} {next}::_")]);
            }
        }
        hops
    };
    let mut last_arms = vec![format!("{ending}::_")];
    if extra.len() > 1 {
        let fourth = if extra.len() > 2 {
            let next = format!("{name}_fourth_done");
            let mut arms = vec![format!("{ending}::_")];
            arms.extend(emit_hops(out, "fifth", ending, false));
            rule(out, &next, arms);
            next
        } else { ending.to_owned() };
        last_arms.extend(emit_hops(out, "fourth", &fourth, false));
    }
    rule(out, &last, last_arms);
    let mut after = emit_hops(out, "third", &last, scope.need_unread);
    if !scope.need_unread {
        after.push(format!("{ending}::_"));
    }
    let more = format!("{name}_more");
    rule(out, &more, after);
    rule(
        out,
        &format!("{name}_using"),
        vec![format!("{} {more}::_", pair.using_clause)],
    );
    if !leads.is_empty() {
        rule(
            out,
            &format!("{name}_led_using"),
            vec![format!("{} {last}::_", pair.using_clause)],
        );
    }
    true
}

pub(super) fn emit_subquery_join_clause(
    out: &mut String,
    prefix: &str,
    rel_specs: &[CompiledReadRelationSpec],
    pairs: &[DiscoveredUsingPair],
    typed_shared: Option<&AllSharedUsingSpec>,
) {
    let sub = format!("{prefix}subq_");
    let constraint = format!("{prefix}join_constraint");
    let mut branches = if rel_specs.len() >= 2 {
        use super::analytical::joins::{Chain, RequiredAlias, Sources};
        let bare = Sources {
            bare: true,
            aliased: false,
            other: None,
        };
        let named = format!("{sub}bare_joined");
        Chain {
            first: bare,
            later: bare,
            alias: RequiredAlias::None,
            constraint: &constraint,
            cross: false,
            max: MAX_JOIN_HOPS,
        }
        .emit(out, &named, rel_specs);
        vec!["table_or_subquery".to_owned(), named]
    } else {
        vec!["table_or_subquery".to_owned()]
    };
    if let Some(shared) = typed_shared {
        use super::analytical::joins::{Chain, RequiredAlias, Sources};
        let bare = Sources {
            bare: true,
            aliased: false,
            other: None,
        };
        let count = if shared.cols.len() == 1 {
            (rel_specs.len() - 1).min(MAX_JOIN_HOPS)
        } else {
            1
        };
        for prefix_len in 1..=count {
            let name = format!("{sub}shared_{prefix_len}");
            Chain {
                first: bare,
                later: bare,
                alias: RequiredAlias::None,
                constraint: &constraint,
                cross: false,
                max: MAX_JOIN_HOPS,
            }
            .emit_with_prefix(out, &name, rel_specs, prefix_len, &shared.using_clause);
            branches.push(name);
        }
    }
    for (p_idx, pair) in pairs.iter().enumerate() {
        let (ti, tj) = (
            &rel_specs[pair.i].tbl_term_name,
            &rel_specs[pair.j].tbl_term_name,
        );
        branches.extend(emit_pair_sources(
            out,
            &format!("{sub}using_{p_idx}"),
            pair,
            rel_specs,
            [ti, tj],
            &constraint,
            false,
        ));
    }
    let mut subq_chain_branches: BTreeMap<(usize, usize, usize), Vec<String>> = BTreeMap::new();
    for idx_a in 0..pairs.len() {
        for idx_b in (idx_a + 1)..pairs.len() {
            let (pa, pb) = (&pairs[idx_a], &pairs[idx_b]);
            if pa.group_idx == pb.group_idx {
                continue;
            }
            let Some((a, piv, b)) = shared_pivot_endpoints(pa, pb) else {
                continue;
            };
            if rel_specs[b].has_any_col_key(&pa.col_keys)
                || rel_specs[a].has_any_col_key(&pb.col_keys)
            {
                continue;
            }
            let g_pair = (
                pa.group_idx.min(pb.group_idx),
                pa.group_idx.max(pb.group_idx),
                piv,
            );
            if !subq_chain_branches.contains_key(&g_pair)
                && subq_chain_branches.len() >= MAX_USING_CHAINS
            {
                continue;
            }
            let (ta, tpiv, tb) = (
                &rel_specs[a].tbl_term_name,
                &rel_specs[piv].tbl_term_name,
                &rel_specs[b].tbl_term_name,
            );
            let branch = format!(
                "( {ta} join_operator {tpiv} | {tpiv} join_operator {ta} ) {} join_operator {tb} {} | ( {tb} join_operator {tpiv} | {tpiv} join_operator {tb} ) {} join_operator {ta} {}",
                pa.using_clause, pb.using_clause, pb.using_clause, pa.using_clause
            );
            let list = subq_chain_branches.entry(g_pair).or_default();
            if !list.contains(&branch) {
                list.push(branch);
            }
        }
    }
    for (_, list) in subq_chain_branches {
        branches.extend(list);
    }
    let _ = writeln!(
        out,
        "{prefix}join_clause\t: {}",
        branches.join("\n           \t| ")
    );
}

fn emit_using_tails(out: &mut String, p: &str, source: Option<&str>) {
    emit_from_tails_ord_and_core(
        out,
        p,
        source,
        &format!("{p}sc_expr"),
        &format!("{p}sc_proj_expr"),
        &format!("{p}having_expr"),
        &format!("{p}agg_having_expr"),
        &format!("{p}sc_ordering_term"),
        &format!("{p}ordering_term"),
        false,
        OrderedEnd::OrderOrCompound,
    );
}

// The source word has a full 64-name form above this range. At smaller
// widths, the high nibble selects one of up to 16 coalesced key signatures.
// A seventeenth signature keeps its explicit family.
const GROUP_SHIFT: usize = 60;
const GROUPS: usize = 1 << (64 - GROUP_SHIFT);
const GROUP_FAMILY: &str = "uc_post_";
const HEAD_ENTRIES: [&str; 5] = [
    "sc_res_col",
    "res_col",
    "agg_res_col",
    "sc_arg1_num",
    "sc_arg1_text",
];

fn emit_post_exprs(out: &mut String, p: &str, post: &ScopedColumnTyping, compact: bool) {
    let mut template = String::new();
    emit_full_scoped_select_exprs(&mut template, p, &format!("{p}sc_"), post, r#""*""#, false);
    super::emit_bounded_predicates(&mut template, &format!("{p}sc_"), post);
    emit_using_tails(&mut template, p, None);
    // Nested query frames only inherit actual physical relation bits.
    if compact {
        let raw = std::mem::take(&mut template);
        for line in raw.lines() {
            super::super::scoped_rules::atoms(line, |word, atom| {
                if atom && word.starts_with("pne_nested_") {
                    template.push_str("uc_");
                }
                template.push_str(word);
            });
            template.push('\n');
        }
    }
    super::super::scoped_rules::inherit_parameter(
        out,
        &template,
        p,
        |name| {
            name.starts_with("pne_leaf_")
                || name.starts_with("pne_nested_")
                || name.starts_with("uc_pne_nested_")
                || name.starts_with("uc_leaf_")
        },
        |name| {
            name.starts_with(&format!("{p}f_"))
                || name == format!("{p}sc_expr")
                || name == format!("{p}sc_d0_expr")
                || name == format!("{p}sc_d1_expr")
        },
    );
    let _ = writeln!(
        out,
        "{p}on::_: K_ON {p}sc_expr::_ %if le(_, 0xffffffffffffffff)"
    );
    for budget in SubqueryBudget::ALL {
        let depth = budget.prefix();
        let name = format!("{p}{depth}nested_");
        super::nested::emit_wide_endings(out, &name, p, budget);
        let _ = writeln!(
            out,
            "wide_{name}on::_: K_ON {p}sc_{}::_ %if le(_, 0xffffffffffffffff)",
            budget.predicate()
        );
    }
}

fn apply_word(out: &mut String, rule: &str, target: &str, op: &str) {
    let _ = writeln!(out, "{rule}::_: {rule}_apply::{op} %if le(_, 0xffffffffffffffff)\n{rule}_apply::_: {target}::_ %if le(_, 0xffffffffffffffff)");
}

fn emit_group_entries(out: &mut String, p: &str, tag: usize) {
    let tag = format!("bit_or({:#x})", (tag as u64) << GROUP_SHIFT);
    let mut entry = |suffix: &str, wide: &str| {
        apply_word(
            out,
            &format!("{wide}{p}{suffix}"),
            &format!("{wide}{GROUP_FAMILY}{suffix}"),
            &tag,
        );
    };
    entry("on", "");
    for budget in SubqueryBudget::ALL {
        let depth = budget.prefix();
        entry(&format!("{depth}nested_on"), "wide_");
        for kind in ["sc", "agg", "grp"] {
            entry(&format!("{depth}nested_end_{kind}"), "");
        }
    }
    for kind in ["sc", "agg", "grp"] {
        for end in ["core", "ord"] {
            entry(&format!("f_{kind}_{end}"), "");
        }
    }
}

struct SharedPost {
    empty: ScopedColumnTyping,
    share_keys: bool,
    keys: Vec<[Option<String>; 4]>,
    heads: BTreeMap<u8, BTreeSet<usize>>,
    mask: u64,
}

impl SharedPost {
    fn new(
        dialect: SqlDialectKind,
        width: usize,
        scope: super::PhysicalScope,
        share_keys: bool,
    ) -> Self {
        Self {
            empty: ScopedColumnTyping {
                dialect,
                physical_scope: Some(scope),
                num_col_ref_rhs: None,
                non_num_col_ref_rhs: None,
                text_col_ref_rhs: None,
                bool_col_ref_rhs: None,
            },
            share_keys,
            keys: Vec::new(),
            heads: BTreeMap::new(),
            mask: (1_u64 << width) - 1,
        }
    }

    fn register(&mut self, terms: ScopedColumnTyping) -> Option<usize> {
        let columns = [
            terms.num_col_ref_rhs,
            terms.non_num_col_ref_rhs,
            terms.text_col_ref_rhs,
            terms.bool_col_ref_rhs,
        ];
        if let Some(tag) = self.keys.iter().position(|known| known == &columns) {
            return Some(tag);
        }
        let tag = self.keys.len();
        if tag == GROUPS {
            return None;
        }
        self.keys.push(columns);
        Some(tag)
    }

    /// Each projection list and its FROM continuation still belongs to its
    /// actual key group. Only the typed expression that returns to that caller
    /// is shared, with the same column-kind availability as the original.
    fn bind_head(&mut self, out: &mut String, up: &str, tag: usize, typing: &ScopedColumnTyping) {
        let shape = [
            &typing.num_col_ref_rhs,
            &typing.non_num_col_ref_rhs,
            &typing.text_col_ref_rhs,
            &typing.bool_col_ref_rhs,
        ]
        .into_iter()
        .enumerate()
        .fold(0_u8, |mask, (i, col)| mask | (u8::from(col.is_some()) << i));
        self.heads.entry(shape).or_default().insert(tag);
        let prefix = format!("ucp{shape}_");
        for stem in HEAD_ENTRIES {
            let local = format!("{up}{stem}");
            let _ = writeln!(out,"{local}: {local}_bound::{tag}\n{local}_bound::_: {prefix}{stem}::_ %if le(_, 0xffffffffffffffff)");
        }
    }

    fn emit_heads(&self, out: &mut String, base: &ScopedColumnTyping, wildcard: &str) {
        for (shape, tags) in &self.heads {
            let prefix = format!("ucp{shape}_");
            let leaves = format!("{prefix}key_");
            let mut typing = base.clone();
            typing.physical_scope = Some(super::PhysicalScope::UsingGroup);
            for (kind, (field, label)) in [
                (&mut typing.num_col_ref_rhs, "num"),
                (&mut typing.non_num_col_ref_rhs, "other"),
                (&mut typing.text_col_ref_rhs, "text"),
                (&mut typing.bool_col_ref_rhs, "bool"),
            ]
            .into_iter()
            .enumerate()
            {
                let mut choices = Vec::new();
                for &tag in tags {
                    if let Some(terms) = &self.keys[tag][kind] {
                        choices.push(format!("( {terms} ) %if eq(_, {tag})"));
                    }
                }
                if choices.is_empty() {
                    continue;
                }
                if let Some(body) = field.take() {
                    choices.push(format!("( {body} ) %if le(_, 0xffffffffffffffff)"));
                }
                let leaf = format!("{leaves}{label}");
                let _ = writeln!(out, "{leaf}::_: {}", choices.join(" | "));
                *field = Some(leaf);
            }
            let mut template = String::new();
            emit_full_scoped_select_exprs(
                &mut template,
                &prefix,
                &format!("{prefix}sc_"),
                &typing,
                wildcard,
                false,
            );
            super::super::scoped_rules::inherit_parameter(
                out,
                &template,
                &prefix,
                |name| name.starts_with(&leaves),
                |name| {
                    name.strip_prefix(&prefix)
                        .is_some_and(|stem| HEAD_ENTRIES.contains(&stem))
                },
            );
        }
    }

    fn emit(self, out: &mut String, base: &ScopedColumnTyping) {
        if self.keys.is_empty() {
            return;
        }
        let mask = format!("bit_and({:#x})", self.mask);
        let mut columns = base.clone();
        for (kind, (field, label)) in [
            (&mut columns.num_col_ref_rhs, "num"),
            (&mut columns.non_num_col_ref_rhs, "other"),
            (&mut columns.text_col_ref_rhs, "text"),
            (&mut columns.bool_col_ref_rhs, "bool"),
        ]
        .into_iter()
        .enumerate()
        {
            let name = format!("uc_leaf_{label}");
            let mut choices = Vec::new();
            if let Some(physical) = field.take() {
                let actual = format!("{name}_physical");
                apply_word(out, &actual, &physical, &mask);
                choices.push(format!("{actual}::_ %if le(_, 0xffffffffffffffff)"));
            }
            for (tag, keys) in self.keys.iter().enumerate() {
                if let Some(terms) = &keys[kind] {
                    choices.push(format!("( {terms} ) %if eq([{GROUP_SHIFT}:64], {tag})"));
                }
            }
            if !choices.is_empty() {
                let _ = writeln!(out, "{name}::_: {}", choices.join(" | "));
                *field = Some(name);
            }
        }
        for budget in SubqueryBudget::ALL {
            for kind in ["scalar", "exists"] {
                let actual = format!("pne_nested_{}{kind}", budget.prefix());
                apply_word(out, &format!("uc_{actual}"), &actual, &mask);
            }
        }
        emit_post_exprs(out, GROUP_FAMILY, &columns, true);
    }
}

#[derive(Clone, Copy)]
struct SourceShape<'a> {
    nested: bool,
    inherited: bool,
    before_on: &'a str,
    after_on: &'a str,
}

struct Grade {
    entry: String,
    ending: String,
    before_on: String,
    after_on: String,
}

fn source_grades(up: &str, post: &str, nested: bool) -> Vec<Grade> {
    let mut grades = Vec::new();
    if nested {
        for budget in SubqueryBudget::ALL {
            let depth = budget.prefix();
            let stem = format!("{post}{depth}nested_");
            for kind in ["sc", "agg", "grp"] {
                grades.push(Grade {
                    entry: format!("wq_{depth}using_{kind}"),
                    ending: format!("{stem}end_{kind}"),
                    before_on: format!("wide_{depth}nested_on"),
                    after_on: format!("wide_{stem}on"),
                });
            }
        }
    } else {
        for kind in ["sc", "agg", "grp"] {
            for end in ["core", "ord"] {
                grades.push(Grade {
                    entry: format!("{up}f_{kind}_{end}"),
                    ending: format!("{post}f_{kind}_{end}"),
                    before_on: "wide_on".into(),
                    after_on: format!("{post}on"),
                });
            }
        }
    }
    grades
}

/// The source word holds the projection/depth grade until a constraint or
/// ending needs the table names. Its caller still retains the original word.
fn grade_dispatch<'a>(
    out: &mut String,
    name: &str,
    mask: u64,
    rules: impl Iterator<Item = &'a str>,
) {
    let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (grade, rule) in rules.enumerate() {
        groups.entry(rule).or_default().push(grade);
    }
    let op = format!("bit_and({mask:#x})");
    if groups.len() == 1 {
        let target = *groups.first_key_value().expect("at least one SQL grade").0;
        apply_word(out, name, target, &op);
        return;
    }
    let mut arms = Vec::new();
    for (target, grades) in groups {
        let first = grades[0];
        let last = *grades.last().expect("group has a grade");
        let to = format!("{name}_{first}");
        let _ = writeln!(out, "{to}::_: {target}::_ %if le(_, 0xffffffffffffffff)");
        // Each ON depth has three adjacent grades. Endings have one.
        debug_assert_eq!(last - first + 1, grades.len());
        let cond = if first == last {
            format!("eq([{GROUP_SHIFT}:64], {first})")
        } else {
            format!("and(ge([{GROUP_SHIFT}:64], {first}), le([{GROUP_SHIFT}:64], {last}))")
        };
        arms.push(format!("{to}::{op} %if {cond}"));
    }
    let _ = writeln!(out, "{name}::_: {}", arms.join(" | "));
}

#[allow(clippy::too_many_arguments)]
fn emit_using_from(
    out: &mut String,
    up: &str,
    post: &str,
    top: bool,
    physical_mask: Option<u64>,
    nested: &mut BTreeMap<String, Vec<String>>,
    mut sources: impl FnMut(&mut String, &str, &str, SourceShape<'_>) -> Vec<String>,
) {
    for inner in [false, true] {
        if !inner && !top {
            continue;
        }
        let grades = source_grades(up, post, inner);
        let owner = format!("{up}{}", if inner { "inner" } else { "outer" });
        if let Some(mask) = physical_mask {
            let before = format!("wide_{owner}_b");
            let after = format!("wide_{owner}_a");
            let end = format!("{owner}_e");
            let shape = SourceShape {
                nested: inner,
                inherited: true,
                before_on: &before,
                after_on: &after,
            };
            let arms = sources(out, &owner, &end, shape);
            if arms.is_empty() {
                continue;
            }
            grade_dispatch(
                out,
                &before,
                mask,
                grades.iter().map(|g| g.before_on.as_str()),
            );
            grade_dispatch(
                out,
                &after,
                mask,
                grades.iter().map(|g| g.after_on.as_str()),
            );
            grade_dispatch(out, &end, mask, grades.iter().map(|g| g.ending.as_str()));
            let _ = writeln!(
                out,
                "{owner}::_: ( {} ) %if le(_, 0xffffffffffffffff)",
                arms.join(" | ")
            );
            for (i, grade) in grades.iter().enumerate() {
                let tag = (i as u64) << GROUP_SHIFT;
                let enter = format!("{owner}_grade_{i}");
                let _ = writeln!(out, "{enter}::_: {owner}::_ %if le(_, 0xffffffffffffffff)");
                if inner {
                    nested
                        .entry(grade.entry.clone())
                        .or_default()
                        .push(format!("{enter}::bit_or({tag:#x})"));
                } else {
                    let _ = writeln!(out, "{}: K_FROM {enter}::{tag:#x}", grade.entry);
                }
            }
        } else {
            for (i, grade) in grades.iter().enumerate() {
                let source = format!("{owner}_{i}");
                let shape = SourceShape {
                    nested: inner,
                    inherited: inner,
                    before_on: &grade.before_on,
                    after_on: &grade.after_on,
                };
                let arms = sources(out, &source, &grade.ending, shape);
                if arms.is_empty() {
                    continue;
                }
                if inner {
                    let _ = writeln!(
                        out,
                        "{source}::_: ( {} ) %if le(_, 0xffffffffffffffff)",
                        arms.join(" | ")
                    );
                    nested
                        .entry(grade.entry.clone())
                        .or_default()
                        .push(format!("{source}::_"));
                } else {
                    let _ = writeln!(out, "{}: K_FROM ( {} )", grade.entry, arms.join(" | "));
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_lazy_using_scope(
    out: &mut String,
    up: &str,
    clause_nt: &str,
    join_typing: &ScopedColumnTyping,
    partition: &SelectExprColumnPartition,
    involved_schemas: &[&TableSchema],
    using_cols: &[&DiscoveredUsingCol],
    dialect: SqlDialectKind,
    wildcard_qual: &str,
    emit_only_heads: bool,
    chain_handoffs: &[(String, String)],
    wide_typing: Option<&ScopedColumnTyping>,
    top: bool,
    compact: &mut Option<SharedPost>,
    nested: &mut BTreeMap<String, Vec<String>>,
    scoped_sources: impl FnMut(&mut String, &str, &str, SourceShape<'_>) -> Vec<String>,
) {
    let pairs_slice: Vec<(&str, &str)> = using_cols
        .iter()
        .map(|u| (u.col_key.as_str(), u.term_name.as_str()))
        .collect();
    let (u_typing, non_bool, text_terms) = extend_typing_with_using_terms(
        join_typing,
        partition,
        involved_schemas,
        &pairs_slice,
        dialect,
    );
    let mut head_tag = None;
    if let Some(wide) = wide_typing {
        let p = format!("{up}post_");
        let tag = compact
            .as_mut()
            .filter(|pool| pool.share_keys)
            .and_then(|pool| {
                let (extra, _, _) = extend_typing_with_using_terms(
                    &pool.empty,
                    partition,
                    involved_schemas,
                    &pairs_slice,
                    dialect,
                );
                pool.register(extra)
            });
        if let Some(tag) = tag {
            // These private boundaries are the only callers that apply a
            // group tag. Their recursive expression callees use identity.
            emit_group_entries(out, &p, tag);
            head_tag = Some(tag);
        } else {
            let (post, _, _) = extend_typing_with_using_terms(
                wide,
                partition,
                involved_schemas,
                &pairs_slice,
                dialect,
            );
            emit_post_exprs(out, &p, &post, false);
        }
        emit_using_from(
            out,
            up,
            &p,
            top,
            compact.as_ref().map(|p| p.mask),
            nested,
            scoped_sources,
        );
        if !top {
            return;
        }
    } else {
        emit_using_tails(out, up, Some(clause_nt));
    }
    let up_sc = format!("{up}sc_");
    if let (Some(pool), Some(tag)) = (compact.as_mut(), head_tag) {
        pool.bind_head(out, up, tag, &u_typing);
    } else {
        emit_full_scoped_select_exprs(out, up, &up_sc, &u_typing, wildcard_qual, false);
    }
    if emit_only_heads {
        let u_any = using_cols
            .iter()
            .map(|u| u.term_name.as_str())
            .collect::<Vec<_>>()
            .join(" | ");
        let u_agg = if non_bool.is_empty() {
            format!("count_open K_DISTINCT? ( {u_any} ) \")\"")
        } else {
            format!(
                "count_open K_DISTINCT? ( {u_any} ) \")\" | agg_open K_DISTINCT? ( {} ) \")\"",
                non_bool.join(" | ")
            )
        };
        let mut sc_core_parts = vec![
            format!("{up}u_atom"),
            format!("coalesce_open {up}u_atom ( \",\" {up}sc_arg )+ \")\""),
            format!("NULLIF_OPEN {up}u_atom \",\" {up}sc_arg \")\""),
            format!("CAST_OPEN {up}u_atom K_AS type_name \")\""),
        ];
        if !non_bool.is_empty() {
            let _ = writeln!(out, "{up}u_nb_atom\t: {}", non_bool.join(" | "));
            sc_core_parts.push(format!("NUM_FUNC1_OPEN {up}u_nb_atom \")\""));
            sc_core_parts.push(format!(
                "ROUND_OPEN {up}u_nb_atom ( \",\" {up_sc}arg1_num )? \")\""
            ));
        }
        if !text_terms.is_empty() {
            let _ = writeln!(out, "{up}u_tx_atom\t: {}", text_terms.join(" | "));
            sc_core_parts.push(format!("LENGTH_OPEN {up}u_tx_atom \")\""));
            sc_core_parts.push(format!("STR_FUNC1_OPEN {up}u_tx_atom \")\""));
            sc_core_parts.push(format!(
                "SUBSTR_OPEN {up}u_tx_atom \",\" {up_sc}arg1_num ( \",\" {up_sc}arg1_num )? \")\""
            ));
            sc_core_parts.push(format!(
                "REPLACE_OPEN {up}u_tx_atom \",\" ( STRING_LITERAL | {up_sc}arg1_text ) \",\" ( STRING_LITERAL | {up_sc}arg1_text ) \")\""
            ));
        }
        let _ = writeln!(
            out,
            concat!(
                "{up}u_atom\t: {u_any}\n",
                "{up}sc_arg\t: {up}u_atom | jn_sc_arg1_value\n",
                "{up}only_sc_core\t: {sc_core}\n",
                "{up}only_agg_core\t: {u_agg}\n",
                "{up}only_col\t: {up}only_sc_core col_alias_opt\n",
                "{up}only_agg\t: ( {up}only_agg_core | NUM_FUNC1_OPEN {up}only_agg_core \")\" | ROUND_OPEN {up}only_agg_core ( \",\" jn_d1_agg_arg )? \")\" | coalesce_open {up}only_agg_core ( \",\" jn_d1_agg_arg )+ \")\" | CAST_OPEN {up}only_agg_core K_AS type_name \")\" ) col_alias_opt"
            ),
            up = up,
            u_any = u_any,
            sc_core = sc_core_parts.join(" | "),
            u_agg = u_agg,
        );
    }
    emit_post_handoff_mealy_tails(out, up, &up_sc, chain_handoffs);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_shared_using_pair_rules(
    out: &mut String,
    dedup_schemas: &[&TableSchema],
    rel_specs: &[CompiledReadRelationSpec],
    partition: &SelectExprColumnPartition,
    dialect: SqlDialectKind,
    join_typing: &ScopedColumnTyping,
    wildcard_qual: &str,
    pairs: &[DiscoveredUsingPair],
    all_shared: Option<&AllSharedUsingSpec>,
    analytical_aliases: bool,
    wide_typing: Option<&ScopedColumnTyping>,
) -> UsingMealyGroups {
    // USING merges its named key even when either physical relation is aliased.
    let suffix = if analytical_aliases {
        " anal_alias?"
    } else {
        ""
    };

    let require_unread =
        rel_specs.iter().any(|r| !r.allowed_single) && rel_specs.iter().any(|r| r.allowed_single);
    let multiple_groups = pairs.first().is_some_and(|first| {
        all_shared.is_some() || pairs.iter().any(|pair| pair.group_idx != first.group_idx)
    });
    let mut compact = wide_typing
        .filter(|_| rel_specs.len() <= GROUP_SHIFT)
        .and_then(|wt| wt.physical_scope)
        .map(|scope| SharedPost::new(dialect, rel_specs.len(), scope, multiple_groups));
    let mut nested = BTreeMap::new();
    let mut group_clauses: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut group_meta: BTreeMap<usize, (Vec<&TableSchema>, Vec<DiscoveredUsingCol>)> =
        BTreeMap::new();

    for pair in pairs {
        let (ri, rj) = (&rel_specs[pair.i], &rel_specs[pair.j]);
        let ti = format!("{}{suffix}", ri.tbl_term_name);
        let tj = format!("{}{suffix}", rj.tbl_term_name);
        let on_rhs = format!("K_ON uk{}_sc_expr", pair.group_idx);
        let hp = format!("up{}_{}_", pair.i, pair.j);
        let need_unread = require_unread && !ri.allowed_single && !rj.allowed_single;
        let p_nt = format!("join_using_{}_{}_clause", pair.i, pair.j);
        let admitted = if wide_typing.is_some() {
            !need_unread
                || pair_extras(pair, rel_specs).any(|(k, _, _)| rel_specs[k].allowed_single)
        } else {
            let branches =
                emit_pair_sources(out, &hp, pair, rel_specs, [&ti, &tj], &on_rhs, need_unread);
            if !branches.is_empty() {
                let _ = writeln!(out, "{p_nt}: {}", branches.join(" | "));
            }
            !branches.is_empty()
        };
        if admitted {
            group_clauses.entry(pair.group_idx).or_default().push(p_nt);
        }
        if admitted || wide_typing.is_some() {
            let entry = group_meta
                .entry(pair.group_idx)
                .or_insert_with(|| (Vec::new(), pair.cols.clone()));
            entry.0.push(dedup_schemas[ri.schema_idx]);
            entry.0.push(dedup_schemas[rj.schema_idx]);
        }
    }

    let mut handoffs_by_group: BTreeMap<usize, Vec<(String, String)>> = BTreeMap::new();
    let mut chain_prefixes = Vec::new();
    struct ChainGroupEntry<'a> {
        ga: usize,
        gb: usize,
        schemas: Vec<&'a TableSchema>,
        cols: Vec<&'a DiscoveredUsingCol>,
        branches: Vec<(String, [usize; 3], bool, bool)>,
    }
    let mut outer_chains = BTreeSet::new();
    let mut inner_chains = BTreeSet::new();
    let mut chain_groups: BTreeMap<(usize, usize, usize), ChainGroupEntry<'_>> = BTreeMap::new();
    for idx_a in 0..pairs.len() {
        for idx_b in (idx_a + 1)..pairs.len() {
            let (pa, pb) = (&pairs[idx_a], &pairs[idx_b]);
            if pa.group_idx == pb.group_idx {
                continue;
            }
            let Some((a, piv, b)) = shared_pivot_endpoints(pa, pb) else {
                continue;
            };
            if rel_specs[b].has_any_col_key(&pa.col_keys)
                || rel_specs[a].has_any_col_key(&pb.col_keys)
            {
                continue;
            }
            let g_pair = (
                pa.group_idx.min(pb.group_idx),
                pa.group_idx.max(pb.group_idx),
                piv,
            );
            let top = group_clauses.contains_key(&pa.group_idx)
                && group_clauses.contains_key(&pb.group_idx)
                && (!require_unread
                    || [a, piv, b].into_iter().any(|i| rel_specs[i].allowed_single))
                && (outer_chains.contains(&g_pair) || outer_chains.len() < MAX_USING_CHAINS);
            let inner = wide_typing.is_some()
                && (inner_chains.contains(&g_pair) || inner_chains.len() < MAX_USING_CHAINS);
            if !top && !inner {
                continue;
            }
            if top {
                outer_chains.insert(g_pair);
            }
            if inner {
                inner_chains.insert(g_pair);
            }
            let (ta, tpiv, tb) = (
                &rel_specs[a].tbl_term_name,
                &rel_specs[piv].tbl_term_name,
                &rel_specs[b].tbl_term_name,
            );
            let branch = format!(
                "( {ta} join_operator {tpiv} | {tpiv} join_operator {ta} ) {} join_operator {tb} {} | ( {tb} join_operator {tpiv} | {tpiv} join_operator {tb} ) {} join_operator {ta} {}",
                pa.using_clause, pb.using_clause, pb.using_clause, pa.using_clause
            );
            let entry = chain_groups
                .entry(g_pair)
                .or_insert_with(|| ChainGroupEntry {
                    ga: pa.group_idx,
                    gb: pb.group_idx,
                    schemas: Vec::new(),
                    cols: pa.cols.iter().chain(pb.cols.iter()).collect(),
                    branches: Vec::new(),
                });
            for idx_rel in [a, piv, b] {
                let sc = dedup_schemas[rel_specs[idx_rel].schema_idx];
                if !entry
                    .schemas
                    .iter()
                    .any(|existing| std::ptr::eq(*existing, sc))
                {
                    entry.schemas.push(sc);
                }
            }
            entry.branches.push((branch, [a, piv, b], top, inner));
        }
    }
    for (c_idx, (_, entry)) in chain_groups.into_iter().enumerate() {
        let top = entry.branches.iter().any(|entry| entry.2);
        let (cp, clause_nt) = (
            format!("uch{c_idx}_"),
            format!("join_uchain_{c_idx}_clause"),
        );
        if wide_typing.is_none() {
            let branches: Vec<_> = entry
                .branches
                .iter()
                .map(|(branch, ..)| branch.as_str())
                .collect();
            let _ = writeln!(out, "{clause_nt}: {}", branches.join(" | "));
        }
        emit_lazy_using_scope(
            out,
            &cp,
            &clause_nt,
            join_typing,
            partition,
            &entry.schemas,
            &entry.cols,
            dialect,
            wildcard_qual,
            false,
            &[],
            wide_typing,
            top,
            &mut compact,
            &mut nested,
            |out, source, ending, shape| {
                let finish = format!("{source}_chain_end");
                let _ = writeln!(
                    out,
                    "{finish}::_: {ending}::_ %if le(_, 0xffffffffffffffff)"
                );
                entry
                    .branches
                    .iter()
                    .filter(|(_, _, top, inner)| if shape.nested { *inner } else { *top })
                    .map(|(branch, indices, _, _)| {
                        let mask = indices.iter().fold(0_u64, |mask, &i| mask | (1_u64 << i));
                        let arg = if shape.inherited {
                            format!("bit_or({mask:#x})")
                        } else {
                            format!("{mask:#x}")
                        };
                        format!("( {branch} ) {finish}::{arg}")
                    })
                    .collect()
            },
        );
        if !top {
            continue;
        }
        handoffs_by_group
            .entry(entry.ga)
            .or_default()
            .push((format!("uk{}_", entry.gb), cp.clone()));
        handoffs_by_group
            .entry(entry.gb)
            .or_default()
            .push((format!("uk{}_", entry.ga), cp.clone()));
        chain_prefixes.push(cp);
    }

    let mut head_prefixes =
        Vec::with_capacity(group_clauses.len() + usize::from(all_shared.is_some()));
    if let Some(shared) = all_shared.filter(|s| !s.cols.is_empty()) {
        let u_sh = &shared.using_clause;
        let shared_source = super::analytical::joins::CatalogHops::Shared {
            using: u_sh,
            composite: shared.cols.len() != 1,
        };
        let aliases = analytical_aliases && !require_unread;
        if wide_typing.is_none() {
            let names = shared_source.emit(out, "u_all_source", rel_specs, aliases, None);
            let _ = writeln!(out, "join_using_all_clause: {}", names.join(" | "));
        }
        let col_refs: Vec<&DiscoveredUsingCol> = shared.cols.iter().collect();
        emit_lazy_using_scope(
            out,
            "uk_all_",
            "join_using_all_clause",
            join_typing,
            partition,
            dedup_schemas,
            &col_refs,
            dialect,
            wildcard_qual,
            true,
            &[],
            wide_typing,
            true,
            &mut compact,
            &mut nested,
            |out, f, ending, shape| {
                if shape.nested {
                    use super::analytical::joins::{
                        Chain, Prefix, RequiredAlias, ScopedDeclarations, Sources,
                    };
                    let bare = Sources {
                        bare: true,
                        aliased: false,
                        other: None,
                    };

                    let chain = Chain {
                        first: bare,
                        later: bare,
                        alias: RequiredAlias::None,
                        constraint: shape.after_on,
                        cross: false,
                        max: MAX_JOIN_HOPS,
                    };
                    let count = if shared.cols.len() == 1 {
                        (rel_specs.len() - 1).min(MAX_JOIN_HOPS)
                    } else {
                        1
                    };
                    return (1..=count)
                        .map(|n| {
                            let rule = format!("{f}_{n}");
                            let prefix = Prefix {
                                first_unread: None,
                                required: n,
                                leading: n,
                                constraint: u_sh,
                            };
                            chain.emit_scoped(
                                out,
                                &rule,
                                rel_specs,
                                prefix,
                                Some(ending),
                                ScopedDeclarations {
                                    inherit_outer: true,
                                    ..Default::default()
                                },
                            );
                            format!("{rule}::_")
                        })
                        .collect();
                }
                let names = shared_source.emit_scoped(
                    out,
                    &format!("{f}_source"),
                    rel_specs,
                    aliases,
                    None,
                    Some(ending),
                    super::analytical::joins::ScopedDeclarations {
                        inherit_outer: shape.inherited,
                        ..Default::default()
                    },
                );
                if shape.inherited {
                    names.into_iter().map(|n| format!("{n}::_")).collect()
                } else {
                    names
                }
            },
        );
        head_prefixes.push("uk_all_".to_string());
    }
    for (g_idx, (schemas_g, cols_g)) in &group_meta {
        let p_nts = group_clauses.get(g_idx);
        let top = p_nts.is_some();
        let (up, g_nt) = (format!("uk{g_idx}_"), format!("join_using_k{g_idx}_clause"));
        if wide_typing.is_none() {
            let _ = writeln!(
                out,
                "{g_nt}: {}",
                p_nts
                    .expect("legacy groups have source clauses")
                    .join(" | ")
            );
        }
        let col_refs: Vec<&DiscoveredUsingCol> = cols_g.iter().collect();
        let handoffs = handoffs_by_group.remove(g_idx).unwrap_or_default();
        emit_lazy_using_scope(
            out,
            &up,
            &g_nt,
            join_typing,
            partition,
            schemas_g,
            &col_refs,
            dialect,
            wildcard_qual,
            true,
            &handoffs,
            wide_typing,
            top,
            &mut compact,
            &mut nested,
            |out, f, ending, shape| {
                let mut branches = Vec::new();
                let arg = if shape.inherited { "_" } else { "0" };
                for pair in pairs.iter().filter(|pair| pair.group_idx == *g_idx) {
                    let name = format!("{f}_{}_{}", pair.i, pair.j);
                    let scope = PairScope {
                        aliases: !shape.nested && analytical_aliases,
                        need_unread: !shape.nested
                            && require_unread
                            && !rel_specs[pair.i].allowed_single
                            && !rel_specs[pair.j].allowed_single,
                        before_on: shape.before_on,
                        after_on: shape.after_on,
                    };
                    if emit_scoped_pair_sources(out, &name, pair, rel_specs, scope, ending) {
                        branches.push(format!("{name}::{arg}"));
                    }
                }
                branches
            },
        );
        if top {
            head_prefixes.push(up);
        }
    }
    if let (Some(compact), Some(base)) = (compact, wide_typing) {
        compact.emit_heads(out, join_typing, wildcard_qual);
        compact.emit(out, base);
    }
    for (name, arms) in nested {
        let _ = writeln!(
            out,
            "{name}::_: ( {} ) %if le(_, 0xffffffffffffffff)",
            arms.join(" | ")
        );
    }
    let mut from_prefixes = head_prefixes.clone();
    from_prefixes.extend(chain_prefixes);
    UsingMealyGroups {
        head_prefixes,
        from_prefixes,
    }
}
