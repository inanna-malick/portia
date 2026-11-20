//! Key-grouped pair- and chain-scoped `JOIN ... USING (...)` lazy-handoff `.lark` rule
//! emission across top-level `SELECT` and `subquery_stmt` / `exists_subquery_stmt`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use portia_core::TableSchema;

use crate::backend::SqlDialectKind;

use super::super::numeric_exprs::SelectExprColumnPartition;
use super::expr_family::{emit_full_scoped_select_exprs, extend_typing_with_using_terms};
use super::mealy_heads::{emit_from_tails_ord_and_core, emit_post_handoff_mealy_tails};
use super::{
    CompiledReadRelationSpec, DiscoveredUsingCol, DiscoveredUsingPair, ScopedColumnTyping,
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
    pair_idx: usize,
    pairs: &[DiscoveredUsingPair],
    rel_specs: &[CompiledReadRelationSpec],
    on_rhs: &str,
    only_unread: bool,
) -> Vec<String> {
    let pair = &pairs[pair_idx];
    let mut hops = Vec::new();
    for (k, rk) in rel_specs.iter().enumerate() {
        if k == pair.i || k == pair.j || rk.has_self_fk || (only_unread && !rk.allowed_single) {
            continue;
        }
        if !rk.has_any_col_key(&pair.col_keys) {
            hops.push(format!("join_operator {} {on_rhs}", rk.tbl_term_name));
        } else if rk.has_all_col_keys(&pair.col_keys) {
            hops.push(format!(
                "join_operator {} {}",
                rk.tbl_term_name, pair.using_clause
            ));
        }
    }
    for (idx2, p2) in pairs.iter().enumerate() {
        if idx2 == pair_idx || p2.col_keys == pair.col_keys {
            continue;
        }
        let Some((other_in_pair, _, k)) = shared_pivot_endpoints(pair, p2) else {
            continue;
        };
        let rk = &rel_specs[k];
        if !rk.has_self_fk
            && (!only_unread || rk.allowed_single)
            && !rk.has_any_col_key(&pair.col_keys)
            && !rel_specs[other_in_pair].has_any_col_key(&p2.col_keys)
        {
            hops.push(format!(
                "join_operator {} {}",
                rk.tbl_term_name, p2.using_clause
            ));
        }
    }
    hops
}

pub(super) fn emit_subquery_join_clause(
    out: &mut String,
    rel_specs: &[CompiledReadRelationSpec],
    pairs: &[DiscoveredUsingPair],
) {
    out.push_str("subq_jhop\t: join_operator table_or_subquery join_constraint\nsubq_jhop_opt1\t: ( subq_jhop )?\nsubq_jhop_opt2\t: ( subq_jhop subq_jhop_opt1 )?\n");
    let mut branches = vec!["table_or_subquery ( subq_jhop subq_jhop_opt2 )?".to_string()];
    for (p_idx, pair) in pairs.iter().enumerate() {
        let (ti, tj) = (
            &rel_specs[pair.i].tbl_term_name,
            &rel_specs[pair.j].tbl_term_name,
        );
        let hops =
            collect_pair_extra_hop_branches(p_idx, pairs, rel_specs, "join_constraint", false);
        let opt1 = if !hops.is_empty() {
            let _ = writeln!(out, "subq_uhop_{p_idx}\t: {}\nsubq_uhop_{p_idx}_opt1\t: ( subq_uhop_{p_idx} )?\nsubq_uhop_{p_idx}_opt2\t: ( subq_uhop_{p_idx} subq_uhop_{p_idx}_opt1 )?", hops.join(" | "));
            branches.push(format!(
                "( {ti} join_operator {tj} | {tj} join_operator {ti} ) {} subq_uhop_{p_idx}_opt2",
                pair.using_clause
            ));
            format!(" subq_uhop_{p_idx}_opt1")
        } else {
            branches.push(format!(
                "( {ti} join_operator {tj} | {tj} join_operator {ti} ) {}",
                pair.using_clause
            ));
            String::new()
        };
        let leads = non_colliding_lead_tables(rel_specs, pair.i, pair.j, &pair.col_keys, false);
        if !leads.is_empty() {
            let _ = writeln!(out, "subq_ulead_{p_idx}\t: {}", leads.join(" | "));
            branches.push(format!("subq_ulead_{p_idx} join_operator ( {ti} join_constraint join_operator {tj} | {tj} join_constraint join_operator {ti} ) {}{opt1}", pair.using_clause));
        }
    }
    let _ = writeln!(out, "join_clause\t: {}", branches.join("\n           \t| "));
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
    let (u_typing, non_bool) = extend_typing_with_using_terms(
        join_typing,
        partition,
        involved_schemas,
        &pairs_slice,
        dialect,
    );
    let up_sc = format!("{up}sc_");
    emit_full_scoped_select_exprs(out, up, &up_sc, &u_typing, wildcard_qual);
    if emit_only_heads {
        let u_any = using_cols
            .iter()
            .map(|u| u.term_name.as_str())
            .collect::<Vec<_>>()
            .join(" | ");
        let u_agg = if non_bool.is_empty() {
            format!("COUNT_OPEN K_DISTINCT? ( {u_any} ) \")\"")
        } else {
            format!(
                "COUNT_OPEN K_DISTINCT? ( {u_any} ) \")\" | AGG_OPEN K_DISTINCT? ( {} ) \")\"",
                non_bool.join(" | ")
            )
        };
        let _ = writeln!(
            out,
            concat!(
                "{up}u_atom\t: {u_any}\n",
                "{up}sc_arg\t: {up}u_atom | jn_sc_expr\n",
                "{up}only_sc_core\t: {up}u_atom | FUNC1_OPEN {up}u_atom \")\" | ROUND_OPEN {up}u_atom ( \",\" {up}sc_arg )? \")\" | COALESCE_OPEN {up}u_atom ( \",\" {up}sc_arg )+ \")\" | NULLIF_OPEN {up}u_atom \",\" {up}sc_arg \")\" | SUBSTR_OPEN {up}u_atom \",\" {up}sc_arg ( \",\" {up}sc_arg )? \")\" | REPLACE_OPEN {up}u_atom \",\" {up}sc_arg \",\" {up}sc_arg \")\" | CAST_OPEN {up}u_atom K_AS type_name \")\"\n",
                "{up}only_agg_core\t: {u_agg}\n",
                "{up}only_col\t: {up}only_sc_core col_alias_opt\n",
                "{up}only_agg\t: ( {up}only_agg_core | FUNC1_OPEN {up}only_agg_core \")\" | ROUND_OPEN {up}only_agg_core ( \",\" jn_agg_arg )? \")\" | COALESCE_OPEN {up}only_agg_core ( \",\" jn_agg_arg )+ \")\" | CAST_OPEN {up}only_agg_core K_AS type_name \")\" ) col_alias_opt"
            ),
            up = up,
            u_any = u_any,
            u_agg = u_agg,
        );
    }
    emit_from_tails_ord_and_core(
        out,
        up,
        clause_nt,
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
) -> UsingMealyGroups {
    let require_unread =
        rel_specs.iter().any(|r| !r.allowed_single) && rel_specs.iter().any(|r| r.allowed_single);
    let mut group_clauses: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut group_meta: BTreeMap<usize, (Vec<&TableSchema>, Vec<DiscoveredUsingCol>)> =
        BTreeMap::new();

    for (p_idx, pair) in pairs.iter().enumerate() {
        let (ri, rj) = (&rel_specs[pair.i], &rel_specs[pair.j]);
        let (ti, tj) = (&ri.tbl_term_name, &rj.tbl_term_name);
        let on_rhs = format!("K_ON uk{}_sc_expr", pair.group_idx);
        let hp = format!("up{}_{}_", pair.i, pair.j);
        let all_hops = collect_pair_extra_hop_branches(p_idx, pairs, rel_specs, &on_rhs, false);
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
            let uhops = collect_pair_extra_hop_branches(p_idx, pairs, rel_specs, &on_rhs, true);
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
    let mut seen_chain_groups = BTreeSet::new();
    for idx_a in 0..pairs.len() {
        for idx_b in (idx_a + 1)..pairs.len() {
            if chain_prefixes.len() >= MAX_USING_CHAINS {
                break;
            }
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
            if !seen_chain_groups.insert(g_pair) {
                continue;
            }
            let c_idx = chain_prefixes.len();
            let (ta, tpiv, tb) = (
                &rel_specs[a].tbl_term_name,
                &rel_specs[piv].tbl_term_name,
                &rel_specs[b].tbl_term_name,
            );
            let (cp, clause_nt) = (
                format!("uch{c_idx}_"),
                format!("join_uchain_{c_idx}_clause"),
            );
            let _ = writeln!(out, "{clause_nt}\t: ( {ta} join_operator {tpiv} | {tpiv} join_operator {ta} ) {} join_operator {tb} {} | ( {tb} join_operator {tpiv} | {tpiv} join_operator {tb} ) {} join_operator {ta} {}", pa.using_clause, pb.using_clause, pb.using_clause, pa.using_clause);
            let combined: Vec<&DiscoveredUsingCol> = pa.cols.iter().chain(pb.cols.iter()).collect();
            emit_lazy_using_scope(
                out,
                &cp,
                &clause_nt,
                join_typing,
                partition,
                &[
                    dedup_schemas[rel_specs[a].schema_idx],
                    dedup_schemas[rel_specs[piv].schema_idx],
                    dedup_schemas[rel_specs[b].schema_idx],
                ],
                &combined,
                dialect,
                wildcard_qual,
                false,
                &[],
            );
            handoffs_by_group
                .entry(pa.group_idx)
                .or_default()
                .push((format!("uk{}_", pb.group_idx), cp.clone()));
            handoffs_by_group
                .entry(pb.group_idx)
                .or_default()
                .push((format!("uk{}_", pa.group_idx), cp.clone()));
            chain_prefixes.push(cp);
        }
    }

    let mut head_prefixes = Vec::with_capacity(group_clauses.len());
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
