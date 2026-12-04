//! Single-table `SELECT` scoping: `2..=4`-relation pre-`FROM` per-table `s{i}_` rules vs.
//! `>= 5`-relation `w5_` post-`FROM` table-scoped `WHERE`/`GROUP BY`/`HAVING` tails.

use std::fmt::Write as _;

use super::expr_family::{
    emit_agg_expr_rules, emit_full_scoped_select_exprs, emit_scoped_expr_family,
};
use super::mealy_heads::{
    emit_bounded_comma_tail, emit_from_tails_ord_and_core, emit_single_head_mealy_select,
    emit_wildcard_gated_mealy_select, OrderedEnd,
};
use super::{
    CompiledReadRelationSpec, MAX_EXACT_PROJECTION_RELATIONS, MAX_PRE_FROM_PER_TABLE_SELECT_RELATIONS,
};

pub(super) fn emit_single_rel_core_and_ordered(out: &mut String, wildcard_seen: bool) {
    emit_from_tails_ord_and_core(
        out,
        "sr_",
        Some("table_name"),
        "sc_expr",
        "sc_proj_expr",
        "having_expr",
        "agg_having_expr",
        "sc_ordering_term",
        "agg_ordering_term",
        "ordering_term",
        wildcard_seen,
        OrderedEnd::OrderOrCompound,
    );
    if wildcard_seen {
        out.push_str(concat!(
            "sc_non_wild_res_col\t: sc_select_value col_alias_opt\n",
            "sc_wild_atom\t: \"*\" | table_name \".\" \"*\"\n",
        ));
        emit_wildcard_gated_mealy_select(
            out,
            "select_single_ordered",
            "sro_",
            "sc_non_wild_res_col",
            "sc_wild_atom",
            "agg_res_col",
            "result_column",
            "sr_f_sc_ord",
            "sr_f_wsc_ord",
            "sr_f_agg_ord",
            "sr_f_grp_ord",
        );
        emit_wildcard_gated_mealy_select(
            out,
            "select_single_core",
            "src_",
            "sc_non_wild_res_col",
            "sc_wild_atom",
            "agg_res_col",
            "result_column",
            "sr_f_sc_core",
            "sr_f_wsc_core",
            "sr_f_agg_core",
            "sr_f_grp_core",
        );
    } else {
        emit_single_head_mealy_select(
            out,
            "select_single_ordered",
            "sro_",
            "sc_result_column",
            "agg_res_col",
            "result_column",
            "sr_f_sc_ord",
            "sr_f_agg_ord",
            "sr_f_grp_ord",
        );
        emit_single_head_mealy_select(
            out,
            "select_single_core",
            "src_",
            "sc_result_column",
            "agg_res_col",
            "result_column",
            "sr_f_sc_core",
            "sr_f_agg_core",
            "sr_f_grp_core",
        );
    }
}

pub(super) fn emit_single_table_select_rules(
    out: &mut String,
    rel_specs: &[CompiledReadRelationSpec],
    dialect: crate::SqlDialectKind,
    share_projection: bool,
    scoped_read: bool,
    wide_read: bool,
) {
    let n_rels = rel_specs.len();
    let mut allowed_indices: Vec<usize> = (0..n_rels)
        .filter(|&i| rel_specs[i].allowed_single)
        .collect();
    if allowed_indices.is_empty() {
        allowed_indices.extend(0..n_rels);
    }

    if n_rels == 1 && !scoped_read {
        emit_single_rel_core_and_ordered(out, rel_specs[0].unscoped_wildcard_seen);
        return;
    }

    if scoped_read || n_rels <= MAX_PRE_FROM_PER_TABLE_SELECT_RELATIONS {
        // At five or six relations an inferred CTE shares this exact single-table
        // WHERE and ORDER scope. Only a standalone SELECT may add a compound arm.
        let (ending, root_tail) = if scoped_read && n_rels > MAX_EXACT_PROJECTION_RELATIONS {
            (OrderedEnd::OrderOnly, " | select_single_core compound_tail")
        } else {
            (OrderedEnd::OrderOrCompound, "")
        };
        let branches: Vec<String> = allowed_indices
            .iter()
            .map(|i| format!("select_single_t{i}"))
            .collect();
        let ord_branches: Vec<String> = allowed_indices
            .iter()
            .map(|i| format!("select_single_ord_t{i}"))
            .collect();
        let _ = writeln!(out, "select_single_core\t: {}", branches.join(" | "));
        let _ = writeln!(out, "select_single_ordered\t: {}{root_tail}", ord_branches.join(" | "));
        for &i in &allowed_indices {
            let rspec = &rel_specs[i];
            let p = format!("s{i}_");
            let p_sc = format!("s{i}_sc_");
            let mut typing = rspec.scoped_typing(dialect);
            if scoped_read {
                typing.physical_scope = Some(super::PhysicalScope::Visible(1 << i));
            }
            let tbl = &rspec.tbl_term_name;
            emit_full_scoped_select_exprs(
                out,
                &p,
                &p_sc,
                &typing,
                &format!("{tbl} \".\" \"*\""),
                false,
            );
            if scoped_read {
                super::emit_bounded_predicates(out, &p_sc, &typing);
            }
            emit_from_tails_ord_and_core(
                out,
                &p,
                Some(tbl),
                &format!("{p_sc}expr"),
                &format!("{p_sc}proj_expr"),
                &format!("{p}having_expr"),
                &format!("{p}agg_having_expr"),
                &format!("{p_sc}ordering_term"),
                &format!("{p}agg_ordering_term"),
                &format!("{p}ordering_term"),
                rspec.unscoped_wildcard_seen,
                ending,
            );
            if rspec.unscoped_wildcard_seen {
                let _ = writeln!(
                    out,
                    concat!(
                        "{p_sc}non_wild_res_col\t: {p_sc}select_value col_alias_opt\n",
                        "{p_sc}wild_atom\t: \"*\" | {tbl} \".\" \"*\""
                    ),
                    p_sc = p_sc,
                    tbl = tbl,
                );
                emit_wildcard_gated_mealy_select(
                    out,
                    &format!("select_single_ord_t{i}"),
                    &format!("{p}o_"),
                    &format!("{p_sc}non_wild_res_col"),
                    &format!("{p_sc}wild_atom"),
                    &format!("{p}agg_res_col"),
                    &format!("{p}res_col"),
                    &format!("{p}f_sc_ord"),
                    &format!("{p}f_wsc_ord"),
                    &format!("{p}f_agg_ord"),
                    &format!("{p}f_grp_ord"),
                );
                emit_wildcard_gated_mealy_select(
                    out,
                    &format!("select_single_t{i}"),
                    &format!("{p}c_"),
                    &format!("{p_sc}non_wild_res_col"),
                    &format!("{p_sc}wild_atom"),
                    &format!("{p}agg_res_col"),
                    &format!("{p}res_col"),
                    &format!("{p}f_sc_core"),
                    &format!("{p}f_wsc_core"),
                    &format!("{p}f_agg_core"),
                    &format!("{p}f_grp_core"),
                );
            } else {
                emit_single_head_mealy_select(
                    out,
                    &format!("select_single_ord_t{i}"),
                    &format!("{p}o_"),
                    &format!("{p_sc}res_col"),
                    &format!("{p}agg_res_col"),
                    &format!("{p}res_col"),
                    &format!("{p}f_sc_ord"),
                    &format!("{p}f_agg_ord"),
                    &format!("{p}f_grp_ord"),
                );
                emit_single_head_mealy_select(
                    out,
                    &format!("select_single_t{i}"),
                    &format!("{p}c_"),
                    &format!("{p_sc}res_col"),
                    &format!("{p}agg_res_col"),
                    &format!("{p}res_col"),
                    &format!("{p}f_sc_core"),
                    &format!("{p}f_agg_core"),
                    &format!("{p}f_grp_core"),
                );
            }
        }
        return;
    }

    let any_wild_seen = allowed_indices
        .iter()
        .any(|&i| rel_specs[i].unscoped_wildcard_seen);
    if !wide_read {
        let sc_tails: Vec<String> = allowed_indices
            .iter()
            .map(|i| format!("single_sc_tail_t{i}"))
            .collect();
        let agg_tails: Vec<String> = allowed_indices
            .iter()
            .map(|i| format!("single_agg_tail_t{i}"))
            .collect();
        let grp_tails: Vec<String> = allowed_indices
            .iter()
            .map(|i| format!("single_grp_tail_t{i}"))
            .collect();

        emit_bounded_comma_tail(out, "w5_osc", "sc_ordering_term", 4);
        emit_bounded_comma_tail(out, "w5_oag", "agg_ordering_term", 4);
        emit_bounded_comma_tail(out, "w5_oan", "ordering_term", 4);

        let _ = writeln!(
        out,
        concat!(
            "w5_end_sc\t: ( K_ORDER K_BY sc_ordering_term w5_osc_1 )? limit_tail? | compound_tail\n",
            "w5_end_agg\t: ( K_ORDER K_BY agg_ordering_term w5_oag_1 )? limit_tail? | compound_tail\n",
            "w5_end_any\t: ( K_ORDER K_BY ordering_term w5_oan_1 )? limit_tail? | compound_tail\n",
            "w5_f_sc_ord\t: K_FROM ( ( {sc_t} ) w5_end_sc | ( {grp_t} ) w5_end_any )\n",
            "w5_f_agg_ord\t: K_FROM ( ( {agg_t} ) w5_end_agg | ( {grp_t} ) w5_end_any )\n",
            "w5_f_grp_ord\t: K_FROM ( {grp_t} ) w5_end_any\n",
            "w5_f_sc_core\t: K_FROM ( {sc_t} | {grp_t} )\n",
            "w5_f_agg_core\t: K_FROM ( {agg_t} | {grp_t} )\n",
            "w5_f_grp_core\t: K_FROM ( {grp_t} )"
        ),
        sc_t = sc_tails.join(" | "),
        agg_t = agg_tails.join(" | "),
        grp_t = grp_tails.join(" | "),
    );

        if any_wild_seen {
            let wild_tails: Vec<String> = allowed_indices
                .iter()
                .map(|&i| {
                    if rel_specs[i].unscoped_wildcard_seen {
                        format!("single_wild_sc_tail_t{i}")
                    } else {
                        format!("single_sc_tail_t{i}")
                    }
                })
                .collect();
            let _ = writeln!(
                out,
                concat!(
                    "sc_non_wild_res_col\t: sc_select_value col_alias_opt\n",
                    "sc_wild_atom\t: \"*\" | table_name \".\" \"*\"\n",
                    "w5_f_wsc_ord\t: K_FROM ( {wt} ) w5_end_sc | K_FROM ( {grp_t} ) w5_end_any\n",
                    "w5_f_wsc_core\t: K_FROM ( {wt} | {grp_t} )"
                ),
                wt = wild_tails.join(" | "),
                grp_t = grp_tails.join(" | "),
            );
        }
    } else if any_wild_seen {
        out.push_str(
            "sc_non_wild_res_col: sc_select_value col_alias_opt\nsc_wild_atom: catalog_wildcard\n",
        );
    }
    if any_wild_seen {
        emit_wildcard_gated_mealy_select(
            out,
            "select_single_ordered",
            "w5o_",
            "sc_non_wild_res_col",
            "sc_wild_atom",
            "agg_res_col",
            "result_column",
            "w5_f_sc_ord",
            "w5_f_wsc_ord",
            "w5_f_agg_ord",
            "w5_f_grp_ord",
        );
        emit_wildcard_gated_mealy_select(
            out,
            "select_single_core",
            "w5c_",
            "sc_non_wild_res_col",
            "sc_wild_atom",
            "agg_res_col",
            "result_column",
            "w5_f_sc_core",
            "w5_f_wsc_core",
            "w5_f_agg_core",
            "w5_f_grp_core",
        );
    } else {
        emit_single_head_mealy_select(
            out,
            "select_single_ordered",
            "w5o_",
            "sc_result_column",
            "agg_res_col",
            "result_column",
            if share_projection {
                "( w5_f_sc_ord | jn_f_sc_ord )"
            } else {
                "w5_f_sc_ord"
            },
            if share_projection {
                "( w5_f_agg_ord | jn_f_agg_ord )"
            } else {
                "w5_f_agg_ord"
            },
            if share_projection {
                "( w5_f_grp_ord | jn_f_grp_ord )"
            } else {
                "w5_f_grp_ord"
            },
        );
        emit_single_head_mealy_select(
            out,
            "select_single_core",
            "w5c_",
            "sc_result_column",
            "agg_res_col",
            "result_column",
            if share_projection {
                "( w5_f_sc_core | jn_f_sc_core )"
            } else {
                "w5_f_sc_core"
            },
            if share_projection {
                "( w5_f_agg_core | jn_f_agg_core )"
            } else {
                "w5_f_agg_core"
            },
            if share_projection {
                "( w5_f_grp_core | jn_f_grp_core )"
            } else {
                "w5_f_grp_core"
            },
        );
    }
    if wide_read {
        return;
    }
    for &i in &allowed_indices {
        let rspec = &rel_specs[i];
        let p = format!("s{i}_");
        let p_sc = format!("s{i}_sc_");
        let typing = rspec.scoped_typing(dialect);
        emit_scoped_expr_family(out, &p, &typing, false, true);
        emit_scoped_expr_family(out, &p_sc, &typing, true, false);
        emit_agg_expr_rules(out, &p, &p_sc, &typing);
        emit_bounded_comma_tail(out, &format!("{p}gt"), &format!("{p_sc}proj_expr"), 5);
        let tbl = &rspec.tbl_term_name;
        let _ = writeln!(
            out,
            concat!(
                "single_sc_tail_t{i}\t: {tbl} ( K_WHERE {p_sc}expr )?\n",
                "single_agg_tail_t{i}\t: {tbl} ( K_WHERE {p_sc}expr )? ( K_HAVING {p}agg_having_expr )?\n",
                "single_grp_tail_t{i}\t: {tbl} ( K_WHERE {p_sc}expr )? K_GROUP K_BY {p_sc}proj_expr {p}gt_1 ( K_HAVING {p}having_expr )?\n",
                "{p}having_expr\t: {p}expr"
            ),
            i = i,
            p = p,
            p_sc = p_sc,
            tbl = tbl,
        );
        if rspec.unscoped_wildcard_seen {
            let _ = writeln!(
                out,
                "single_wild_sc_tail_t{i}\t: {tbl} K_WHERE {p_sc}expr",
                i = i,
                p_sc = p_sc,
                tbl = tbl,
            );
        }
    }
}
