//! Single-head Mealy projection-list DFA (`Scalar ⊥ Ungrouped-Aggregate ⊥ Mandatory-GROUP-BY`)
//! and bounded post-`FROM` `WHERE` / `GROUP BY` / `HAVING` / `ORDER BY` tail emitters.

use std::fmt::Write as _;

use super::MAX_SELECT_PROJECTION_COLS;

pub(super) fn emit_bounded_comma_tail(
    out: &mut String,
    rule_prefix: &str,
    item_nt: &str,
    max_extra: usize,
) {
    for k in 1..max_extra {
        let next = k + 1;
        let _ = writeln!(
            out,
            "{rule_prefix}_{k}\t: ( \",\" {item_nt} {rule_prefix}_{next} )?"
        );
    }
    let _ = writeln!(out, "{rule_prefix}_{max_extra}\t: ( \",\" {item_nt} )?");
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_single_head_mealy_select(
    out: &mut String,
    stmt_rule: &str,
    p: &str,
    sc_col: &str,
    agg_col: &str,
    any_col: &str,
    from_sc_nt: &str,
    from_agg_nt: &str,
    from_grp_nt: &str,
) {
    emit_capped_projection(
        out,
        stmt_rule,
        p,
        MAX_SELECT_PROJECTION_COLS,
        [sc_col, agg_col, any_col],
        [from_sc_nt, from_agg_nt, from_grp_nt],
        None,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_capped_projection(
    out: &mut String,
    stmt_rule: &str,
    prefix: &str,
    cap: usize,
    [sc_col, agg_col, any_col]: [&str; 3],
    [from_sc_nt, from_agg_nt, from_grp_nt]: [&str; 3],
    grouped_field: Option<&str>,
    after_first_scalar: Option<(&str, &str, &str)>,
) {
    let marked = |k: usize| {
        grouped_field
            .map(|field| format!(" | {field} {prefix}mm_{k}"))
            .unwrap_or_default()
    };
    let first = marked(1);
    let scalar_start = if let Some((unnamed_field, value, after_comma)) = after_first_scalar {
        let fixed = format!("{prefix}after_first_scalar");
        let _ = writeln!(out, "{fixed}: {from_sc_nt} | {after_comma}");
        // OUTPUT_ALIAS owns a complete identifier. Its continuation must stay
        // inexpensive while a straddling BPE still proposes the alias itself.
        format!("{unnamed_field} {fixed} | {value} OUTPUT_ALIAS {prefix}ms_1")
    } else {
        format!("{sc_col} {prefix}ms_1")
    };
    let _ = writeln!(
        out,
        "{stmt_rule}\t: K_SELECT SELECT_MODIFIER? ( {scalar_start} | {agg_col} {prefix}ma_1{first} )"
    );
    for k in 1..cap {
        let next = k + 1;
        let extra = marked(next);
        let _ = writeln!(
            out,
            "{prefix}ms_{k}\t: \",\" ( {sc_col} {prefix}ms_{next} | {agg_col} {prefix}mm_{next}{extra} ) | {from_sc_nt}"
        );
        let _ = writeln!(
            out,
            "{prefix}ma_{k}\t: \",\" ( {agg_col} {prefix}ma_{next} | {sc_col} {prefix}mm_{next}{extra} ) | {from_agg_nt}"
        );
        if grouped_field.is_some() {
            let _ = writeln!(out, "{prefix}mm_{k}\t: \",\" ( {any_col} {prefix}mm_{next}{extra} ) | {from_grp_nt}");
        } else if k >= 2 {
            let _ = writeln!(out, "{prefix}mm_{k}\t: \",\" {any_col} {prefix}mm_{next} | {from_grp_nt}");
        }
    }
    let _ = writeln!(out, "{prefix}ms_{cap}\t: {from_sc_nt}");
    let _ = writeln!(out, "{prefix}ma_{cap}\t: {from_agg_nt}");
    let _ = writeln!(out, "{prefix}mm_{cap}\t: {from_grp_nt}");
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_subquery(
    out: &mut String,
    prefix: &str,
    single_expr: &str,
    projections: [&str; 3],
    [predicate, group, having, agg_having]: [&str; 4],
    ordering: [&str; 3],
    allow_correlation: bool,
    scoped_physical: bool,
) {
    emit_subquery_heads(out, prefix, single_expr, projections, allow_correlation, scoped_physical, false);
    let sub = format!("{prefix}subq_");
    let _ = writeln!(out, "{sub}source: K_FROM {prefix}join_clause ( K_WHERE {predicate} )?\n{sub}group: K_GROUP K_BY {group} ( \",\" {group} ){{0,4}} ( K_HAVING {having} )?");
    for (kind, term) in ["sc", "agg", "any"].into_iter().zip(ordering) {
        let _ = writeln!(
            out,
            "{sub}ord_{kind}: ( K_ORDER K_BY {term} ( \",\" {term} )? )? subq_limit_opt"
        );
    }
    let _ = writeln!(out, "{sub}from_sc: {sub}source ( {sub}group {sub}ord_any | {sub}ord_sc )\n{sub}from_agg: {sub}source ( {sub}group {sub}ord_any | ( K_HAVING {agg_having} )? {sub}ord_agg )\n{sub}from_grp: {sub}source {sub}group {sub}ord_any");
}

pub(super) fn emit_subquery_heads(
    out: &mut String,
    prefix: &str,
    single_expr: &str,
    projections: [&str; 3],
    allow_correlation: bool,
    scoped_physical: bool,
    full_word: bool,
) {
    let sub = format!("{prefix}subq_");
    let from = ["sc", "agg", "grp"].map(|kind| format!("{sub}from_{kind}"));
    // The compact projection ladder packs its count above a 16-bit relation
    // field. An inherited full-word scope needs separate count symbols.
    let stages = if full_word { format!("{sub}field") } else { sub.clone() };
    emit_capped_projection(
        out,
        &format!("{sub}exists_list"),
        &stages,
        6,
        projections,
        from.each_ref().map(String::as_str),
        None,
        None,
    );
    let (extra_scalar, extra_exists) = if allow_correlation {
        (" | anal_alias_inner_scalar", " | anal_alias_inner_exists")
    } else {
        ("", "")
    };
    let aggregate = projections[1];
    let (physical_scalar, physical_exists) = if scoped_physical {
        (
            format!(" | nested_{prefix}scalar_0"),
            format!(" | nested_{prefix}exists_0"),
        )
    } else {
        Default::default()
    };
    let _ = writeln!(out, "{prefix}exists_subquery_stmt: {sub}exists_list | K_SELECT SELECT_MODIFIER? \"1\" {sub}from_sc{extra_exists}{physical_exists}");
    let _ = writeln!(out, "{prefix}subquery_stmt: K_SELECT SELECT_MODIFIER? ( {single_expr} {sub}from_sc | {aggregate} {sub}from_agg ){extra_scalar}{physical_scalar}");
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_wildcard_gated_mealy_select(
    out: &mut String,
    stmt_rule: &str,
    p: &str,
    non_wild_sc_col: &str,
    wild_atom: &str,
    agg_col: &str,
    any_col: &str,
    from_sc_nt: &str,
    from_wild_sc_nt: &str,
    from_agg_nt: &str,
    from_grp_nt: &str,
) {
    let sc_any = format!("{p}mw_sc_any");
    let _ = writeln!(out, "{sc_any}\t: {wild_atom} | {non_wild_sc_col}");
    let _ = writeln!(
        out,
        "{stmt_rule}\t: K_SELECT SELECT_MODIFIER? ( {non_wild_sc_col} {p}ms_1 | {wild_atom} {p}mw_1 | {agg_col} {p}ma_1 )"
    );
    for k in 1..MAX_SELECT_PROJECTION_COLS {
        let next = k + 1;
        let _ = writeln!(
            out,
            "{p}ms_{k}\t: \",\" {non_wild_sc_col} {p}ms_{next} | \",\" {wild_atom} {p}mw_{next} | \",\" {agg_col} {p}mm_{next} | {from_sc_nt}"
        );
        let _ = writeln!(
            out,
            "{p}mw_{k}\t: \",\" {sc_any} {p}mw_{next} | \",\" {agg_col} {p}mm_{next} | {from_wild_sc_nt}"
        );
        let _ = writeln!(
            out,
            "{p}ma_{k}\t: \",\" {agg_col} {p}ma_{next} | \",\" {sc_any} {p}mm_{next} | {from_agg_nt}"
        );
        if k >= 2 {
            let _ = writeln!(
                out,
                "{p}mm_{k}\t: \",\" {any_col} {p}mm_{next} | {from_grp_nt}"
            );
        }
    }
    let cap = MAX_SELECT_PROJECTION_COLS;
    let _ = writeln!(out, "{p}ms_{cap}\t: {from_sc_nt}");
    let _ = writeln!(out, "{p}mw_{cap}\t: {from_wild_sc_nt}");
    let _ = writeln!(out, "{p}ma_{cap}\t: {from_agg_nt}");
    let _ = writeln!(out, "{p}mm_{cap}\t: {from_grp_nt}");
}

#[derive(Clone, Copy)]
pub(super) enum OrderedEnd {
    OrderOrCompound,
    OrderOnly,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_from_tails_ord_and_core(
    out: &mut String,
    p: &str,
    from_target_rhs: Option<&str>,
    where_expr_nt: &str,
    grp_term_nt: &str,
    having_nt: &str,
    agg_having_nt: &str,
    sc_ord_nt: &str,
    agg_ord_nt: &str,
    any_ord_nt: &str,
    emit_wild_req_where: bool,
    ending: OrderedEnd,
) {
    let source = from_target_rhs.map(|target| format!("K_FROM {target} ")).unwrap_or_default();
    let compound = match ending {
        OrderedEnd::OrderOrCompound => " | compound_tail",
        OrderedEnd::OrderOnly => "",
    };
    emit_bounded_comma_tail(out, &format!("{p}gt"), grp_term_nt, 5);
    emit_bounded_comma_tail(out, &format!("{p}osc"), sc_ord_nt, 4);
    emit_bounded_comma_tail(out, &format!("{p}oag"), agg_ord_nt, 4);
    emit_bounded_comma_tail(out, &format!("{p}oan"), any_ord_nt, 4);

    let _ = writeln!(
        out,
        concat!(
            "{p}grp_clause\t: K_GROUP K_BY {grp} {p}gt_1 ( K_HAVING {hav} )?\n",
            "{p}end_sc\t: ( K_ORDER K_BY {osc} {p}osc_1 )? limit_tail?{compound}\n",
            "{p}end_agg\t: ( K_ORDER K_BY {oag} {p}oag_1 )? limit_tail?{compound}\n",
            "{p}order_or_limit\t: ( K_ORDER K_BY {oan} {p}oan_1 )? limit_tail?\n",
            "{p}end_any\t: {p}order_or_limit{compound}\n",
            "{p}f_sc_ord\t: {source}( K_WHERE {whr} )? ( {p}grp_clause {p}end_any | {p}end_sc )\n",
            "{p}f_agg_ord\t: {source}( K_WHERE {whr} )? ( {p}grp_clause {p}end_any | ( K_HAVING {ahav} )? {p}end_agg )\n",
            "{p}f_grp_plain\t: {source}( K_WHERE {whr} )? {p}grp_clause {p}order_or_limit\n",
            "{p}f_grp_ord\t: {source}( K_WHERE {whr} )? {p}grp_clause {p}end_any\n",
            "{p}f_sc_core\t: {source}( K_WHERE {whr} )? {p}grp_clause?\n",
            "{p}f_agg_core\t: {source}( K_WHERE {whr} )? ( {p}grp_clause | ( K_HAVING {ahav} )? )\n",
            "{p}f_grp_core\t: {source}( K_WHERE {whr} )? {p}grp_clause"
        ),
        p = p,
        source = source,
        whr = where_expr_nt,
        grp = grp_term_nt,
        hav = having_nt,
        ahav = agg_having_nt,
        osc = sc_ord_nt,
        oag = agg_ord_nt,
        oan = any_ord_nt,
        compound = compound,
    );
    if emit_wild_req_where {
        let _ = writeln!(
            out,
            concat!(
                "{p}f_wsc_ord\t: {source}( K_WHERE {whr} ( {p}grp_clause {p}end_any | {p}end_sc ) | {p}grp_clause {p}end_any )\n",
                "{p}f_wsc_core\t: {source}( K_WHERE {whr} {p}grp_clause? | {p}grp_clause )"
            ),
            p = p,
            source = source,
            whr = where_expr_nt,
        );
    }
}

pub(super) fn emit_fallback_select_rules(out: &mut String) {
    out.push_str(concat!(
        "limit_tail\t: K_LIMIT NUMERIC_LITERAL ( K_OFFSET NUMERIC_LITERAL )?\n",
        "compound_tail\t: compound_operator select_core limit_tail?\n",
        "select_stmt\t: select_single_ordered\n",
        "select_core\t: select_single_core\n",
    ));
    emit_from_tails_ord_and_core(
        out,
        "fb_",
        Some("join_clause"),
        "sc_expr",
        "sc_proj_expr",
        "having_expr",
        "agg_having_expr",
        "sc_ordering_term",
        "agg_ordering_term",
        "ordering_term",
        false,
        OrderedEnd::OrderOrCompound,
    );
    emit_single_head_mealy_select(
        out,
        "select_single_ordered",
        "fbo_",
        "sc_result_column",
        "agg_res_col",
        "result_column",
        "fb_f_sc_ord",
        "fb_f_agg_ord",
        "fb_f_grp_ord",
    );
    emit_single_head_mealy_select(
        out,
        "select_single_core",
        "fbc_",
        "sc_result_column",
        "agg_res_col",
        "result_column",
        "fb_f_sc_core",
        "fb_f_agg_core",
        "fb_f_grp_core",
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_integrated_join_mealy_select(
    out: &mut String,
    stmt_rule: &str,
    p: &str,
    tag: &str,
    from_sc_nt: &str,
    from_agg_nt: &str,
    from_grp_nt: &str,
    head_using_prefixes: &[String],
    from_using_prefixes: &[String],
) {
    let mut head_branches = vec![
        format!("jn_sc_res_col {p}ms_1"),
        format!("jn_agg_res_col {p}ma_1"),
    ];
    for up in head_using_prefixes {
        head_branches.push(format!("{up}only_col {up}{tag}ms_1"));
        head_branches.push(format!("{up}only_agg {up}{tag}ma_1"));
    }
    let _ = writeln!(
        out,
        "{stmt_rule}\t: K_SELECT SELECT_MODIFIER? ( {} )",
        head_branches.join(" | ")
    );

    let f_suffix = if tag == "o_" { "_ord" } else { "_core" };
    let mut all_f_sc = vec![from_sc_nt.to_string()];
    let mut all_f_agg = vec![from_agg_nt.to_string()];
    let mut all_f_grp = vec![from_grp_nt.to_string()];
    for up in from_using_prefixes {
        all_f_sc.push(format!("{up}f_sc{f_suffix}"));
        all_f_agg.push(format!("{up}f_agg{f_suffix}"));
        all_f_grp.push(format!("{up}f_grp{f_suffix}"));
    }
    let (f_sc_u, f_agg_u, f_grp_u) = (
        all_f_sc.join(" | "),
        all_f_agg.join(" | "),
        all_f_grp.join(" | "),
    );

    for k in 1..MAX_SELECT_PROJECTION_COLS {
        let next = k + 1;
        let mut ms_b = vec![
            format!("jn_sc_res_col {p}ms_{next}"),
            format!("jn_agg_res_col {p}mm_{next}"),
        ];
        let mut ma_b = vec![
            format!("jn_agg_res_col {p}ma_{next}"),
            format!("jn_sc_res_col {p}mm_{next}"),
        ];
        for up in head_using_prefixes {
            ms_b.push(format!("{up}only_col {up}{tag}ms_{next}"));
            ms_b.push(format!("{up}only_agg {up}{tag}mm_{next}"));
            ma_b.push(format!("{up}only_agg {up}{tag}ma_{next}"));
            ma_b.push(format!("{up}only_col {up}{tag}mm_{next}"));
        }
        let _ = writeln!(
            out,
            "{p}ms_{k}\t: \",\" ( {} ) | {f_sc_u}",
            ms_b.join(" | ")
        );
        let _ = writeln!(
            out,
            "{p}ma_{k}\t: \",\" ( {} ) | {f_agg_u}",
            ma_b.join(" | ")
        );

        if k >= 2 {
            let mut mm_b = vec![format!("\",\" jn_res_col {p}mm_{next}")];
            for up in head_using_prefixes {
                mm_b.push(format!(
                    "\",\" ( {up}only_col | {up}only_agg ) {up}{tag}mm_{next}"
                ));
            }
            mm_b.push(f_grp_u.clone());
            let _ = writeln!(out, "{p}mm_{k}\t: {}", mm_b.join(" | "));
        }
    }
    let cap = MAX_SELECT_PROJECTION_COLS;
    let _ = writeln!(out, "{p}ms_{cap}\t: {f_sc_u}");
    let _ = writeln!(out, "{p}ma_{cap}\t: {f_agg_u}");
    let _ = writeln!(out, "{p}mm_{cap}\t: {f_grp_u}");
}

pub(super) fn emit_post_handoff_mealy_tails(
    out: &mut String,
    up: &str,
    up_sc: &str,
    chain_handoffs: &[(String, String)],
) {
    for (tag, suf) in [("o_", "_ord"), ("c_", "_core")] {
        let mut f_sc_list = vec![format!("{up}f_sc{suf}")];
        let mut f_agg_list = vec![format!("{up}f_agg{suf}")];
        let mut f_grp_list = vec![format!("{up}f_grp{suf}")];
        for (_, ch_up) in chain_handoffs {
            f_sc_list.push(format!("{ch_up}f_sc{suf}"));
            f_agg_list.push(format!("{ch_up}f_agg{suf}"));
            f_grp_list.push(format!("{ch_up}f_grp{suf}"));
        }
        let (f_sc, f_agg, f_grp) = (
            f_sc_list.join(" | "),
            f_agg_list.join(" | "),
            f_grp_list.join(" | "),
        );
        for k in 1..MAX_SELECT_PROJECTION_COLS {
            let next = k + 1;
            let mut ms_b = vec![
                format!("\",\" {up_sc}res_col {up}{tag}ms_{next}"),
                format!("\",\" {up}agg_res_col {up}{tag}mm_{next}"),
            ];
            let mut ma_b = vec![
                format!("\",\" {up}agg_res_col {up}{tag}ma_{next}"),
                format!("\",\" {up_sc}res_col {up}{tag}mm_{next}"),
            ];
            let mut mm_b = vec![format!("\",\" {up}res_col {up}{tag}mm_{next}")];
            for (oth_up, ch_up) in chain_handoffs {
                ms_b.push(format!("\",\" {oth_up}only_col {ch_up}{tag}ms_{next}"));
                ms_b.push(format!("\",\" {oth_up}only_agg {ch_up}{tag}mm_{next}"));
                ma_b.push(format!("\",\" {oth_up}only_agg {ch_up}{tag}ma_{next}"));
                ma_b.push(format!("\",\" {oth_up}only_col {ch_up}{tag}mm_{next}"));
                mm_b.push(format!(
                    "\",\" ( {oth_up}only_col | {oth_up}only_agg ) {ch_up}{tag}mm_{next}"
                ));
            }
            ms_b.push(f_sc.clone());
            ma_b.push(f_agg.clone());
            mm_b.push(f_grp.clone());
            let _ = writeln!(out, "{up}{tag}ms_{k}\t: {}", ms_b.join(" | "));
            let _ = writeln!(out, "{up}{tag}ma_{k}\t: {}", ma_b.join(" | "));
            if k >= 2 {
                let _ = writeln!(out, "{up}{tag}mm_{k}\t: {}", mm_b.join(" | "));
            }
        }
        let cap = MAX_SELECT_PROJECTION_COLS;
        let _ = writeln!(
            out,
            "{up}{tag}ms_{cap}\t: {f_sc}\n{up}{tag}ma_{cap}\t: {f_agg}\n{up}{tag}mm_{cap}\t: {f_grp}"
        );
    }
}
