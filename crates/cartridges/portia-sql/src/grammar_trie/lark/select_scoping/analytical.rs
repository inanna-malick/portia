//! Schema-bound SELECTs with lexical table aliases and up to three CTE definitions.

use std::fmt::Write as _;

use super::expr_family::emit_full_scoped_select_exprs;
use super::mealy_heads::emit_single_head_mealy_select;
use super::ScopedColumnTyping;

pub(super) fn emit_analytical_select(out: &mut String) {
    let typing = ScopedColumnTyping {
        non_num_col_ref_rhs: Some("anal_col".into()),
        text_col_ref_rhs: Some("anal_col".into()),
        ..Default::default()
    };
    emit_full_scoped_select_exprs(out, "anal_", "anal_sc_", &typing, "any_name \".\" \"*\"");
    out.push_str(concat!(
        "analytical_select: anal_base_stmt | /(?-u:WITH|with)[ \\n]+/ IDENTIFIER K_AS \"(\" anal_first_stmt \")\" ( \",\" anal_cte ){0,2} anal_body_stmt\n",
        "anal_cte: IDENTIFIER K_AS \"(\" anal_def_stmt \")\"\n",
        "anal_col: any_name ( \".\" any_name )?\n",
        "anal_alias: K_AS IDENTIFIER | IMPLICIT_ALIAS\n",
        "anal_base_rel: table_name anal_alias?\n",
        "anal_body_rel: (table_name | IDENTIFIER) anal_alias?\n",
        "anal_def_scalar: anal_col | ( anal_sc_select_value | literal_value ) K_AS any_name\n",
        "anal_def_aggregate: anal_agg_proj_expr K_AS any_name\n",
        "anal_groups: K_GROUP K_BY anal_sc_proj_expr ( \",\" anal_sc_proj_expr )* ( K_HAVING anal_expr )?\n",
        "anal_end: ( K_ORDER K_BY anal_ordering_term ( \",\" anal_ordering_term )* )? limit_tail?\n",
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
        let _ = writeln!(out, "{prefix}from: K_FROM {relation} ( JOIN_OP {relation} K_ON anal_sc_expr )* ( K_WHERE anal_sc_expr )?");
        let _ = writeln!(out, "{prefix}any: {prefix}from anal_groups? anal_end\n{prefix}grouped: {prefix}from anal_groups anal_end");
        let (scalar, aggregate, mixed) = if matches!(scope, "first" | "def") {
            (
                "anal_def_scalar",
                "anal_def_aggregate",
                "( anal_def_scalar | anal_def_aggregate )",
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
