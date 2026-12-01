//! Key-grouped pair- and chain-scoped `JOIN ... USING (...)` lazy-handoff `.lark` rule
//! emission across top-level `SELECT` and `subquery_stmt` / `exists_subquery_stmt`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::schema::TableSchema;

use crate::backend::SqlDialectKind;

use super::super::numeric_exprs::SelectExprColumnPartition;
use super::expr_family::{emit_full_scoped_select_exprs, extend_typing_with_using_terms};
use super::mealy_heads::{emit_from_tails_ord_and_core, emit_post_handoff_mealy_tails};
use super::{
    AllSharedUsingSpec, CompiledReadRelationSpec, DiscoveredUsingCol, DiscoveredUsingPair,
    ScopedColumnTyping,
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
) -> Vec<&'a str> {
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
        .map(|(_, rk)| rk.tbl_term_name.as_str())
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

fn collect_pair_extra_hop_branches(
    pair: &DiscoveredUsingPair,
    rel_specs: &[CompiledReadRelationSpec],
    on_rhs: &str,
    only_unread: bool,
) -> Vec<String> {
    let mut hops = Vec::new();
    for (k, rk) in rel_specs.iter().enumerate() {
        if k == pair.i || k == pair.j || rk.has_self_fk || (only_unread && !rk.allowed_single) {
            continue;
        }
        if !rk.has_any_col_key(&pair.col_keys) {
            hops.push(format!("join_operator {} {on_rhs}", rk.tbl_term_name));
        } else if pair.col_keys.len() == 1 && rk.has_all_col_keys(&pair.col_keys) {
            hops.push(format!(
                "join_operator {} {}",
                rk.tbl_term_name, pair.using_clause
            ));
        }
    }
    hops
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
    let _ = writeln!(out, "{sub}jhop: join_operator table_or_subquery {constraint}\n{sub}jhop_opt1: ( {sub}jhop )?\n{sub}jhop_opt2: ( {sub}jhop {sub}jhop_opt1 )?");
    let mut branches = if (2..=u64::BITS as usize).contains(&rel_specs.len()) {
        use super::analytical::joins::{Chain, RequiredAlias, Sources};
        let bare = Sources { bare: true, other: None };
        let named = format!("{sub}bare_joined");
        Chain { first: bare, later: bare, alias: RequiredAlias::None, constraint: &constraint, cross: false, max: 3 }
            .emit(out, &named, rel_specs);
        vec!["table_or_subquery".to_owned(), named]
    } else if rel_specs.len() == 1 {
        vec!["table_or_subquery".to_owned()]
    } else {
        vec![format!("table_or_subquery ( {sub}jhop {sub}jhop_opt2 )?")]
    };
    if let Some(shared) = typed_shared.filter(|_| (2..=u64::BITS as usize).contains(&rel_specs.len())) {
        use super::analytical::joins::{Chain, RequiredAlias, Sources};
        let bare = Sources { bare: true, other: None };
        let count = if shared.cols.len() == 1 { (rel_specs.len() - 1).min(3) } else { 1 };
        for prefix_len in 1..=count {
            let name = format!("{sub}shared_{prefix_len}");
            Chain { first: bare, later: bare, alias: RequiredAlias::None, constraint: &constraint, cross: false, max: 3 }
                .emit_with_prefix(out, &name, rel_specs, prefix_len, &shared.using_clause);
            branches.push(name);
        }
    } else if let Some(shared) = typed_shared {
        let _ = writeln!(
            out,
            "{sub}all_uhop\t: join_operator table_or_subquery {}",
            shared.using_clause
        );
        if shared.cols.len() == 1 {
            branches.push(format!("table_or_subquery {sub}all_uhop ( {sub}jhop_opt2 | {sub}all_uhop ( {sub}jhop_opt1 | {sub}all_uhop ) )"));
        } else {
            branches.push(format!("table_or_subquery {sub}all_uhop {sub}jhop_opt2"));
        }
    }
    for (p_idx, pair) in pairs.iter().enumerate() {
        let (ti, tj) = (
            &rel_specs[pair.i].tbl_term_name,
            &rel_specs[pair.j].tbl_term_name,
        );
        let hops = collect_pair_extra_hop_branches(pair, rel_specs, &constraint, false);
        let opt1 = if !hops.is_empty() {
            let _ = writeln!(out, "{sub}uhop_{p_idx}\t: {}\n{sub}uhop_{p_idx}_opt1\t: ( {sub}uhop_{p_idx} )?\n{sub}uhop_{p_idx}_opt2\t: ( {sub}uhop_{p_idx} {sub}uhop_{p_idx}_opt1 )?", hops.join(" | "));
            branches.push(format!(
                "( {ti} join_operator {tj} | {tj} join_operator {ti} ) {} {sub}uhop_{p_idx}_opt2",
                pair.using_clause
            ));
            format!(" {sub}uhop_{p_idx}_opt1")
        } else {
            branches.push(format!(
                "( {ti} join_operator {tj} | {tj} join_operator {ti} ) {}",
                pair.using_clause
            ));
            String::new()
        };
        let leads = non_colliding_lead_tables(rel_specs, pair.i, pair.j, &pair.col_keys, false);
        if !leads.is_empty() {
            let _ = writeln!(out, "{sub}ulead_{p_idx}\t: {}", leads.join(" | "));
            branches.push(format!("{sub}ulead_{p_idx} join_operator ( {ti} {constraint} join_operator {tj} | {tj} {constraint} join_operator {ti} ) {}{opt1}", pair.using_clause));
        }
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
    let up_sc = format!("{up}sc_");
    emit_full_scoped_select_exprs(out, up, &up_sc, &u_typing, wildcard_qual, false);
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
    emit_from_tails_ord_and_core(
        out,
        up,
        Some(clause_nt),
        &format!("{up_sc}expr"),
        &format!("{up_sc}proj_expr"),
        &format!("{up}having_expr"),
        &format!("{up}agg_having_expr"),
        &format!("{up_sc}ordering_term"),
        &format!("{up}agg_ordering_term"),
        &format!("{up}ordering_term"),
        false,
    );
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
    unread_join_terms: Option<(&str, Option<&str>)>,
    analytical_aliases: bool,
) -> UsingMealyGroups {
    // USING merges its named key even when either physical relation is aliased.
    let suffix = if analytical_aliases { " anal_alias?" } else { "" };

    let require_unread =
        rel_specs.iter().any(|r| !r.allowed_single) && rel_specs.iter().any(|r| r.allowed_single);
    let mut group_clauses: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut group_meta: BTreeMap<usize, (Vec<&TableSchema>, Vec<DiscoveredUsingCol>)> =
        BTreeMap::new();

    for pair in pairs {
        let (ri, rj) = (&rel_specs[pair.i], &rel_specs[pair.j]);
        let ti = format!("{}{suffix}", ri.tbl_term_name);
        let tj = format!("{}{suffix}", rj.tbl_term_name);
        let on_rhs = format!("K_ON uk{}_sc_expr", pair.group_idx);
        let hp = format!("up{}_{}_", pair.i, pair.j);
        let all_hops = collect_pair_extra_hop_branches(pair, rel_specs, &on_rhs, false);
        if !all_hops.is_empty() {
            let _ = writeln!(out, "{hp}hop\t: {}\n{hp}hop_opt1\t: ( {hp}hop )?\n{hp}hop_opt2\t: ( {hp}hop {hp}hop_opt1 )?", all_hops.join(" | "));
        }
        let (opt1, opt2) = if all_hops.is_empty() {
            (String::new(), String::new())
        } else {
            (format!(" {hp}hop_opt1"), format!(" {hp}hop_opt2"))
        };
        let mut c_branches = Vec::new();
        if !require_unread || ri.allowed_single || rj.allowed_single {
            c_branches.push(format!(
                "( {ti} join_operator {tj} | {tj} join_operator {ti} ) {}{opt2}",
                pair.using_clause
            ));
            let leads = non_colliding_lead_tables(rel_specs, pair.i, pair.j, &pair.col_keys, false);
            if !leads.is_empty() {
                let _ = writeln!(out, "{hp}lead\t: {}", leads.join(" | "));
                c_branches.push(format!("{hp}lead join_operator ( {ti} {on_rhs} join_operator {tj} | {tj} {on_rhs} join_operator {ti} ) {}{opt1}", pair.using_clause));
            }
        } else {
            let uhops = collect_pair_extra_hop_branches(pair, rel_specs, &on_rhs, true);
            if !uhops.is_empty() {
                let _ = writeln!(out, "{hp}uhop\t: {}", uhops.join(" | "));
                c_branches.push(format!(
                    "( {ti} join_operator {tj} | {tj} join_operator {ti} ) {} {hp}uhop{opt1}",
                    pair.using_clause
                ));
            }
            let uleads = non_colliding_lead_tables(rel_specs, pair.i, pair.j, &pair.col_keys, true);
            if !uleads.is_empty() {
                let _ = writeln!(out, "{hp}ulead\t: {}", uleads.join(" | "));
                c_branches.push(format!("{hp}ulead join_operator ( {ti} {on_rhs} join_operator {tj} | {tj} {on_rhs} join_operator {ti} ) {}{opt1}", pair.using_clause));
            }
        }
        if !c_branches.is_empty() {
            let p_nt = format!("join_using_{}_{}_clause", pair.i, pair.j);
            let _ = writeln!(out, "{p_nt}\t: {}", c_branches.join(" | "));
            group_clauses.entry(pair.group_idx).or_default().push(p_nt);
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
        branches: Vec<String>,
    }
    let mut chain_groups: BTreeMap<(usize, usize, usize), ChainGroupEntry<'_>> = BTreeMap::new();
    for idx_a in 0..pairs.len() {
        for idx_b in (idx_a + 1)..pairs.len() {
            let (pa, pb) = (&pairs[idx_a], &pairs[idx_b]);
            if pa.group_idx == pb.group_idx
                || !group_clauses.contains_key(&pa.group_idx)
                || !group_clauses.contains_key(&pb.group_idx)
            {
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
            if require_unread
                && !rel_specs[a].allowed_single
                && !rel_specs[piv].allowed_single
                && !rel_specs[b].allowed_single
            {
                continue;
            }
            let g_pair = (
                pa.group_idx.min(pb.group_idx),
                pa.group_idx.max(pb.group_idx),
                piv,
            );
            if !chain_groups.contains_key(&g_pair) && chain_groups.len() >= MAX_USING_CHAINS {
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
            let entry = chain_groups.entry(g_pair).or_insert_with(|| ChainGroupEntry {
                ga: pa.group_idx,
                gb: pb.group_idx,
                schemas: Vec::new(),
                cols: pa.cols.iter().chain(pb.cols.iter()).collect(),
                branches: Vec::new(),
            });
            for idx_rel in [a, piv, b] {
                let sc = dedup_schemas[rel_specs[idx_rel].schema_idx];
                if !entry.schemas.iter().any(|existing| std::ptr::eq(*existing, sc)) {
                    entry.schemas.push(sc);
                }
            }
            if !entry.branches.contains(&branch) {
                entry.branches.push(branch);
            }
        }
    }
    for (_, entry) in chain_groups {
        let c_idx = chain_prefixes.len();
        let (cp, clause_nt) = (
            format!("uch{c_idx}_"),
            format!("join_uchain_{c_idx}_clause"),
        );
        let _ = writeln!(out, "{clause_nt}\t: {}", entry.branches.join(" | "));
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
        );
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

    let mut head_prefixes = Vec::with_capacity(group_clauses.len() + usize::from(all_shared.is_some()));
    if let Some(shared) = all_shared.filter(|s| !s.cols.is_empty()) {
        let u_sh = &shared.using_clause;
        if let Some((u_term, r_term_opt)) = unread_join_terms {
            if shared.cols.len() == 1 {
                let _ = writeln!(
                    out,
                    "u_all_hop\t: join_operator table_or_subquery {u_sh}\nu_all_hop_opt2\t: ( u_all_hop ( u_all_hop )? )?"
                );
                let mut all_b = vec![format!("{u_term} u_all_hop u_all_hop_opt2")];
                if let Some(r_term) = r_term_opt {
                    let _ = writeln!(
                        out,
                        "u_all_rhop_opt2\t: ( join_operator {r_term} {u_sh} ( join_operator {r_term} {u_sh} )? )?"
                    );
                    all_b.push(format!(
                        "{r_term} u_all_rhop_opt2 join_operator {u_term} {u_sh} u_all_hop_opt2"
                    ));
                }
                let _ = writeln!(out, "join_using_all_clause\t: {}", all_b.join(" | "));
            } else {
                let mut all_b = vec![format!("{u_term} join_operator table_or_subquery {u_sh}")];
                if let Some(r_term) = r_term_opt {
                    all_b.push(format!("{r_term} join_operator {u_term} {u_sh}"));
                }
                let _ = writeln!(out, "join_using_all_clause\t: {}", all_b.join(" | "));
            }
        } else if rel_specs.len() <= u64::BITS as usize {
            use super::analytical::joins::{Chain, RequiredAlias, Sources};
            let base = Sources { bare: true, other: analytical_aliases.then_some("anal_aliased_rel") };
            let max = if shared.cols.len() == 1 { 3 } else { 1 };
            Chain { first: base, later: base, alias: RequiredAlias::None, constraint: u_sh, cross: false, max }
                .emit(out, "join_using_all_clause", rel_specs);
        } else if shared.cols.len() == 1 {
            let _ = writeln!(
                out,
                "u_all_hop\t: join_operator table_or_subquery{suffix} {u_sh}\njoin_using_all_clause\t: table_or_subquery{suffix} u_all_hop ( u_all_hop ( u_all_hop )? )?"
            );
        } else {
            let _ = writeln!(
                out,
                "join_using_all_clause\t: table_or_subquery{suffix} join_operator table_or_subquery{suffix} {u_sh}"
            );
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
        );
        head_prefixes.push("uk_all_".to_string());
    }
    for (g_idx, p_nts) in group_clauses {
        let (schemas_g, cols_g) = &group_meta[&g_idx];
        let (up, g_nt) = (format!("uk{g_idx}_"), format!("join_using_k{g_idx}_clause"));
        let _ = writeln!(out, "{g_nt}\t: {}", p_nts.join(" | "));
        let col_refs: Vec<&DiscoveredUsingCol> = cols_g.iter().collect();
        let handoffs = handoffs_by_group.remove(&g_idx).unwrap_or_default();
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
        );
        head_prefixes.push(up);
    }
    let mut from_prefixes = head_prefixes.clone();
    from_prefixes.extend(chain_prefixes);
    UsingMealyGroups {
        head_prefixes,
        from_prefixes,
    }
}
