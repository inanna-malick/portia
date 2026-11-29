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
        "anal_groups: K_GROUP K_BY anal_sc_proj_expr ( \",\" anal_sc_proj_expr )* ( K_HAVING anal_expr )?\n",
        "anal_end: ( K_ORDER K_BY anal_ordering_term ( \",\" anal_ordering_term )* )? limit_tail?\n",
        "physical_group_key: physical_sc_proj_expr | any_name\n",
        "physical_groups: K_GROUP K_BY physical_group_key ( \",\" physical_group_key )* ( K_HAVING physical_expr )?\n",
        "output_name: any_name ( \".\" column_name )?\n",
        "physical_order_key: output_ord_expr ( K_ASC | K_DESC )?\n",
        "physical_end: ( K_ORDER K_BY physical_order_key ( \",\" physical_order_key )* )? limit_tail?\n",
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
        let _ = writeln!(out, "{prefix}from: K_FROM {relation} ( JOIN_OP {relation} K_ON {predicate} )* ( K_WHERE {predicate} )?");
        let _ = writeln!(out, "{prefix}any: {prefix}from {family}_groups? {family}_end\n{prefix}grouped: {prefix}from {family}_groups {family}_end");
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
