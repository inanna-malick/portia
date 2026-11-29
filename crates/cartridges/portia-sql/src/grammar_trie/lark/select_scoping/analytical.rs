//! Schema-bound SELECTs with lexical table aliases and up to three CTE definitions.

use std::fmt::Write as _;

use super::expr_family::{emit_full_scoped_select_exprs, emit_scoped_expr_family};
use super::mealy_heads::emit_single_head_mealy_select;
use super::ScopedColumnTyping;

pub(super) fn emit_analytical_select(out: &mut String) {
    for (family, scalar, column) in [
        ("anal_", "anal_sc_", "anal_col"),
        ("physical_", "physical_sc_", "physical_col"),
    ] {
        let typing = ScopedColumnTyping {
            non_num_col_ref_rhs: Some(column.into()),
            text_col_ref_rhs: Some(column.into()),
            ..Default::default()
        };
        emit_full_scoped_select_exprs(out, family, scalar, &typing, "any_name \".\" \"*\"");
    }
    let order_typing = ScopedColumnTyping {
        non_num_col_ref_rhs: Some("output_name".into()),
        text_col_ref_rhs: Some("output_name".into()),
        ..Default::default()
    };
    emit_scoped_expr_family(out, "output_", &order_typing, true, true);
    emit_scoped_expr_family(out, "output_sc_", &order_typing, true, false);
    out.push_str(concat!(
        "analytical_select: anal_base_stmt | /(?-u:WITH|with)[ \\n]+/ IDENTIFIER CTE_AS_OPEN anal_first_stmt \")\" ( \",\" anal_cte ){0,2} anal_body_stmt\n",
        "anal_cte: IDENTIFIER CTE_AS_OPEN anal_def_stmt \")\"\n",
        "anal_col: any_name ( \".\" any_name )?\n",
        "physical_col: column_name | any_name \".\" column_name\n",
        "anal_alias: K_AS IDENTIFIER | IMPLICIT_ALIAS\n",
        "anal_base_rel: table_name anal_alias?\n",
        "anal_body_rel: (table_name | IDENTIFIER) anal_alias?\n",
        "anal_def_scalar: anal_col | ( anal_sc_select_value | literal_value ) K_AS any_name\n",
        "anal_def_aggregate: anal_agg_proj_expr K_AS any_name\n",
        "physical_group_key: physical_sc_proj_expr | any_name\n",
        "output_name: any_name ( \".\" column_name )?\n",
        "physical_order_key: output_ord_expr ( K_ASC | K_DESC )?\n",
    ));
    let keywords = sqlparser::keywords::RESERVED_FOR_TABLE_ALIAS
        .iter()
        .map(|keyword| format!("{keyword:?}"))
        .collect::<Vec<_>>()
        .join("|");
    let _ = writeln!(
        out,
        "IMPLICIT_ALIAS: /[ \\n]+/ (IDENTIFIER & ~/(?i-u:{keywords})/)"
    );
    for (scope, relation) in [
        ("base", "anal_base_rel"),
        ("body", "anal_body_rel"),
        ("first", "anal_base_rel"),
        ("def", "anal_body_rel"),
    ] {
        let prefix = format!("anal_{scope}_");
        let family = if scope == "base" { "physical" } else { "anal" };
        let predicate = format!("{family}_sc_expr");
        let join = format!("JOIN_OP {relation} K_ON {predicate}");
        let filter = format!("K_WHERE {predicate}");
        let (group_key, order_key) = if scope == "base" {
            ("physical_group_key", "physical_order_key")
        } else {
            ("anal_sc_proj_expr", "anal_ordering_term")
        };
        let group =
            format!("K_GROUP K_BY {group_key} ( \",\" {group_key} )* ( K_HAVING {family}_expr )?");
        let order = format!("K_ORDER K_BY {order_key} ( \",\" {order_key} )*");
        let _ = writeln!(out, "{prefix}end: ({order} limit_tail? | limit_tail)?");
        let post_join = format!("{filter} ({group})? {prefix}end | {group} {prefix}end | {order} limit_tail? | limit_tail");
        let _ = writeln!(out, "{prefix}joins: {relation} K_ON {predicate} | {prefix}joins {join}");
        let _ = writeln!(out, "{prefix}any: K_FROM {relation} {prefix}tail");
        let _ = writeln!(out, "{prefix}tail: (JOIN_OP {prefix}joins ({post_join})? | {post_join})?");
        let _ = writeln!(
            out,
            "{prefix}grouped: K_FROM {relation} (JOIN_OP {prefix}joins)? ({filter})? {group} {prefix}end"
        );
        let (scalar, aggregate, mixed) = if matches!(scope, "first" | "def") {
            (
                "anal_def_scalar",
                "anal_def_aggregate",
                "( anal_def_scalar | anal_def_aggregate )",
            )
        } else if scope == "base" {
            (
                "physical_sc_res_col",
                "physical_agg_res_col",
                "physical_res_col",
            )
        } else {
            ("anal_sc_res_col", "anal_agg_res_col", "anal_res_col")
        };
        emit_single_head_mealy_select(
            out,
            &format!("{prefix}stmt"),
            &prefix,
            scalar,
            aggregate,
            mixed,
            &format!("{prefix}any"),
            &format!("{prefix}any"),
            &format!("{prefix}grouped"),
        );
    }
}
