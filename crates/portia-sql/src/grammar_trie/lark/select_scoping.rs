//! Prompt-blind (`∀prompt`) context-free `SELECT` / `JOIN` column scoping, single-head
//! Mealy projection-list DFA (`Scalar ⊥ Aggregate`, max 12 columns, `1` active Earley state
//! before `FROM`), `jno_`-integrated pair-scoped `USING (...)` across `2..=4` tables (`0` extra
//! pre-`FROM` states before an unqualified `USING` column appears), lazy right-recursive
//! `AND`/`OR`/`GROUP BY`/`ORDER BY` bounds, and Postgres `Boolean` type safety.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use portia_core::{ColumnSchema, TableSchema};

use crate::backend::SqlDialectKind;
use crate::TableName;

use super::keywords_and_idents::compile_schema_ident_terminal;
use super::numeric_exprs::{
    column_homonym_key, is_postgres_strict_boolean, partition_cross_table_columns,
    SelectExprColumnPartition,
};

const MAX_PRE_FROM_PER_TABLE_SELECT_RELATIONS: usize = 4;
const MAX_SELECT_PROJECTION_COLS: usize = 12;

/// Column-reference typing for a scoped expression family across numeric, general non-numeric,
/// and (on PostgreSQL) strict `Boolean` columns.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct ScopedColumnTyping {
    pub num_col_ref_rhs: Option<String>,
    pub non_num_col_ref_rhs: Option<String>,
    pub bool_col_ref_rhs: Option<String>,
}

/// Emit aggregate-only projection, `HAVING`, and `ORDER BY` rules prefixed by `p`.
pub(super) fn emit_agg_expr_rules_dual(
    out: &mut String,
    p: &str,
    count_inner_nt: &str,
    agg_inner_nt: &str,
) {
    let _ = writeln!(
        out,
        concat!(
            "{p}agg_call\t: COUNT_OPEN ( \"*\" | K_DISTINCT? {cnt_nt} ) \")\"\n",
            "            \t| AGG_OPEN K_DISTINCT? {agg_nt} \")\"\n",
            "            \t| FUNC1_OPEN {p}agg_inner \")\"\n",
            "            \t| ROUND_OPEN {p}agg_inner ( \",\" {p}agg_arg )? \")\"\n",
            "            \t| NULLIF_OPEN ( {p}agg_inner \",\" {p}agg_arg | literal_value \",\" {p}agg_inner ) \")\"\n",
            "            \t| COALESCE_OPEN ( {p}agg_inner ( \",\" {p}agg_arg )+ | literal_value \",\" {p}agg_inner ( \",\" {p}agg_arg )* ) \")\"\n",
            "{p}agg_atom\t: {p}agg_call\n",
            "            \t| \"(\" {p}agg_inner \")\"\n",
            "            \t| CAST_OPEN {p}agg_inner K_AS type_name \")\"\n",
            "            \t| K_CASE WHEN_HEAD {p}agg_having_expr K_THEN {p}agg_arg ( K_WHEN {p}agg_having_expr K_THEN {p}agg_arg )* ( K_ELSE {p}agg_arg )? K_END\n",
            "{p}agg_proj_expr\t: ( \"-\" | \"+\" )? {p}agg_atom ( ( \"*\" | \"/\" | \"%\" | \"+\" | \"-\" ) {p}agg_arg )* ( cmp_op {p}agg_arg | IS_PRED )?\n",
            "{p}agg_inner\t: {p}agg_proj_expr\n",
            "            \t| ( \"-\" | \"+\" )? NUMERIC_LITERAL ( \"*\" | \"/\" | \"%\" | \"+\" | \"-\" ) {p}agg_atom ( ( \"*\" | \"/\" | \"%\" | \"+\" | \"-\" ) {p}agg_arg )*\n",
            "{p}agg_arg\t: ( \"-\" | \"+\" )? {p}agg_arg_atom ( ( \"*\" | \"/\" | \"%\" | \"+\" | \"-\" ) {p}agg_arg_atom )*\n",
            "{p}agg_arg_atom\t: literal_value | {p}agg_atom | \"(\" {p}agg_arg \")\" | CAST_OPEN {p}agg_arg K_AS type_name \")\"\n",
            "{p}agg_having_cmp\t: K_NOT? {p}agg_arg ( cmp_op {p}agg_arg | IS_PRED )?\n",
            "{p}agg_having_and\t: {p}agg_having_cmp ( K_AND {p}agg_having_cmp {p}agg_ha_t2 )?\n",
            "{p}agg_ha_t2\t: ( K_AND {p}agg_having_cmp ( K_AND {p}agg_having_cmp )? )?\n",
            "{p}agg_having_expr\t: {p}agg_having_and ( K_OR {p}agg_having_and ( K_OR {p}agg_having_and )? )?\n",
            "{p}agg_res_col\t: {p}agg_proj_expr col_alias_opt\n",
            "{p}agg_ordering_term\t: {p}agg_proj_expr ( K_ASC | K_DESC )?"
        ),
        p = p,
        cnt_nt = count_inner_nt,
        agg_nt = agg_inner_nt,
    );
}

#[inline]
pub(super) fn emit_agg_expr_rules(out: &mut String, p: &str, sc_expr_nt: &str) {
    emit_agg_expr_rules_dual(out, p, sc_expr_nt, sc_expr_nt);
}

fn emit_bounded_comma_tail(out: &mut String, rule_prefix: &str, item_nt: &str, max_extra: usize) {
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
fn emit_single_head_mealy_select(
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
    let _ = writeln!(
        out,
        "{stmt_rule}\t: K_SELECT ( K_DISTINCT | K_ALL )? ( {sc_col} {p}ms_1 | {agg_col} {p}ma_1 )"
    );
    for k in 1..MAX_SELECT_PROJECTION_COLS {
        let next = k + 1;
        let _ = writeln!(
            out,
            "{p}ms_{k}\t: \",\" {sc_col} {p}ms_{next} | \",\" {agg_col} {p}mm_{next} | {from_sc_nt}"
        );
        let _ = writeln!(
            out,
            "{p}ma_{k}\t: \",\" {agg_col} {p}ma_{next} | \",\" {sc_col} {p}mm_{next} | {from_agg_nt}"
        );
        if k >= 2 {
            let _ = writeln!(out, "{p}mm_{k}\t: \",\" {any_col} {p}mm_{next} | {from_grp_nt}");
        }
    }
    let cap = MAX_SELECT_PROJECTION_COLS;
    let _ = writeln!(out, "{p}ms_{cap}\t: {from_sc_nt}");
    let _ = writeln!(out, "{p}ma_{cap}\t: {from_agg_nt}");
    let _ = writeln!(out, "{p}mm_{cap}\t: {from_grp_nt}");
}

#[allow(clippy::too_many_arguments)]
fn emit_wildcard_gated_mealy_select(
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
        "{stmt_rule}\t: K_SELECT ( K_DISTINCT | K_ALL )? ( {non_wild_sc_col} {p}ms_1 | {wild_atom} {p}mw_1 | {agg_col} {p}ma_1 )"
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
            let _ = writeln!(out, "{p}mm_{k}\t: \",\" {any_col} {p}mm_{next} | {from_grp_nt}");
        }
    }
    let cap = MAX_SELECT_PROJECTION_COLS;
    let _ = writeln!(out, "{p}ms_{cap}\t: {from_sc_nt}");
    let _ = writeln!(out, "{p}mw_{cap}\t: {from_wild_sc_nt}");
    let _ = writeln!(out, "{p}ma_{cap}\t: {from_agg_nt}");
    let _ = writeln!(out, "{p}mm_{cap}\t: {from_grp_nt}");
}

#[allow(clippy::too_many_arguments)]
fn emit_from_tails_ord_and_core(
    out: &mut String,
    p: &str,
    from_target_rhs: &str,
    where_expr_nt: &str,
    grp_term_nt: &str,
    having_nt: &str,
    agg_having_nt: &str,
    sc_ord_nt: &str,
    agg_ord_nt: &str,
    any_ord_nt: &str,
    emit_wild_req_where: bool,
) {
    emit_bounded_comma_tail(out, &format!("{p}gt"), grp_term_nt, 5);
    emit_bounded_comma_tail(out, &format!("{p}osc"), sc_ord_nt, 4);
    emit_bounded_comma_tail(out, &format!("{p}oag"), agg_ord_nt, 4);
    emit_bounded_comma_tail(out, &format!("{p}oan"), any_ord_nt, 4);

    let _ = writeln!(
        out,
        concat!(
            "{p}grp_clause\t: K_GROUP K_BY {grp} {p}gt_1 ( K_HAVING {hav} )?\n",
            "{p}end_sc\t: ( K_ORDER K_BY {osc} {p}osc_1 )? limit_tail? | compound_tail\n",
            "{p}end_agg\t: ( K_ORDER K_BY {oag} {p}oag_1 )? limit_tail? | compound_tail\n",
            "{p}end_any\t: ( K_ORDER K_BY {oan} {p}oan_1 )? limit_tail? | compound_tail\n",
            "{p}f_sc_ord\t: K_FROM {tgt} ( K_WHERE {whr} )? ( {p}grp_clause {p}end_any | {p}end_sc )\n",
            "{p}f_agg_ord\t: K_FROM {tgt} ( K_WHERE {whr} )? ( {p}grp_clause {p}end_any | ( K_HAVING {ahav} )? {p}end_agg )\n",
            "{p}f_grp_ord\t: K_FROM {tgt} ( K_WHERE {whr} )? {p}grp_clause {p}end_any\n",
            "{p}f_sc_core\t: K_FROM {tgt} ( K_WHERE {whr} )? {p}grp_clause?\n",
            "{p}f_agg_core\t: K_FROM {tgt} ( K_WHERE {whr} )? ( {p}grp_clause | ( K_HAVING {ahav} )? )\n",
            "{p}f_grp_core\t: K_FROM {tgt} ( K_WHERE {whr} )? {p}grp_clause"
        ),
        p = p,
        tgt = from_target_rhs,
        whr = where_expr_nt,
        grp = grp_term_nt,
        hav = having_nt,
        ahav = agg_having_nt,
        osc = sc_ord_nt,
        oag = agg_ord_nt,
        oan = any_ord_nt,
    );
    if emit_wild_req_where {
        let _ = writeln!(
            out,
            concat!(
                "{p}f_wsc_ord\t: K_FROM {tgt} ( K_WHERE {whr} ( {p}grp_clause {p}end_any | {p}end_sc ) | {p}grp_clause {p}end_any )\n",
                "{p}f_wsc_core\t: K_FROM {tgt} ( K_WHERE {whr} {p}grp_clause? | {p}grp_clause )"
            ),
            p = p,
            tgt = from_target_rhs,
            whr = where_expr_nt,
        );
    }
}

pub(super) fn emit_scoped_expr_family(
    out: &mut String,
    p: &str,
    typing: &ScopedColumnTyping,
    include_proj: bool,
    allow_agg: bool,
) {
    let has_num = typing.num_col_ref_rhs.is_some();
    let has_non_num = typing.non_num_col_ref_rhs.is_some();
    let has_bool = typing.bool_col_ref_rhs.is_some();
    let has_arith_col = has_num || has_non_num;

    if allow_agg {
        let agg_arg_nt = if has_bool && has_arith_col {
            let _ = writeln!(
                out,
                "{p}agg_val_sc_expr : {p}sc_non_num_add | {p}sc_col_ref",
                p = p
            );
            format!("{p}agg_val_sc_expr")
        } else if has_bool && !has_arith_col {
            format!("{p}sc_non_num_add")
        } else {
            format!("{p}sc_expr")
        };
        let _ = writeln!(
            out,
            concat!(
                "{p}function_call\t: COUNT_OPEN ( \"*\" | K_DISTINCT? {p}sc_expr ) \")\"\n",
                "                | AGG_OPEN K_DISTINCT? {agg_nt} \")\"\n",
                "                | FUNC1_OPEN {p}expr \")\"\n",
                "                | ROUND_OPEN {p}expr ( \",\" {p}expr )? \")\"\n",
                "                | NULLIF_OPEN {p}expr \",\" {p}expr \")\"\n",
                "                | SUBSTR_OPEN {p}expr \",\" {p}expr ( \",\" {p}expr )? \")\"\n",
                "                | REPLACE_OPEN {p}expr \",\" {p}expr \",\" {p}expr \")\"\n",
                "                | COALESCE_OPEN {p}expr ( \",\" {p}expr )+ \")\""
            ),
            p = p,
            agg_nt = agg_arg_nt,
        );
    } else {
        let _ = writeln!(
            out,
            concat!(
                "{p}function_call\t: FUNC1_OPEN {p}expr \")\"\n",
                "                | ROUND_OPEN {p}expr ( \",\" {p}expr )? \")\"\n",
                "                | NULLIF_OPEN {p}expr \",\" {p}expr \")\"\n",
                "                | SUBSTR_OPEN {p}expr \",\" {p}expr ( \",\" {p}expr )? \")\"\n",
                "                | REPLACE_OPEN {p}expr \",\" {p}expr \",\" {p}expr \")\"\n",
                "                | COALESCE_OPEN {p}expr ( \",\" {p}expr )+ \")\""
            ),
            p = p
        );
    }

    let arith_col_piece = if has_arith_col {
        format!(" | {p}col_ref")
    } else {
        String::new()
    };

    let _ = writeln!(
        out,
        concat!(
            "{p}expr : {p}or_expr\n",
            "{p}or_expr : {p}and_expr {p}or_t1\n",
            "{p}or_t1 : ( K_OR {p}and_expr {p}or_t2 )?\n",
            "{p}or_t2 : ( K_OR {p}and_expr ( K_OR {p}and_expr )? )?\n",
            "{p}and_expr : {p}not_expr {p}and_t1\n",
            "{p}and_t1 : ( K_AND {p}not_expr {p}and_t2 )?\n",
            "{p}and_t2 : ( K_AND {p}not_expr {p}and_t3 )?\n",
            "{p}and_t3 : ( K_AND {p}not_expr {p}and_t4 )?\n",
            "{p}and_t4 : ( K_AND {p}not_expr ( K_AND {p}not_expr )? )?\n",
            "{p}not_expr : K_NOT? {p}cmp_expr\n",
            "{p}non_str_expr : {p}non_str_or\n",
            "{p}non_str_or : {p}non_str_and {p}or_t1\n",
            "{p}non_str_and : {p}non_str_not {p}and_t1\n",
            "{p}non_str_not : K_NOT {p}cmp_expr | {p}non_str_cmp\n",
            "{p}gen_cmp_tail : cmp_op {p}add_expr | IS_PRED | LIKE_OP {p}add_expr ( K_ESCAPE {p}add_expr )? | BETWEEN_OP {p}add_expr K_AND {p}add_expr | IN_OP \"(\" ( subquery_stmt | {p}expr ( \",\" {p}expr )* ) \")\"\n",
            "{p}num_cmp_tail : cmp_op {p}non_str_add | IS_PRED | BETWEEN_OP {p}non_str_add K_AND {p}non_str_add | IN_OP \"(\" ( subquery_stmt | {p}non_str_expr ( \",\" {p}non_str_expr )* ) \")\"\n",
            "{p}str_cmp_tail : cmp_op {p}non_num_add | IS_PRED | LIKE_OP {p}add_expr ( K_ESCAPE {p}add_expr )? | BETWEEN_OP {p}non_num_add K_AND {p}non_num_add | IN_OP \"(\" ( subquery_stmt | {p}expr ( \",\" {p}expr )* ) \")\"\n",
            "{p}arith_op_expr : ( \"-\" | \"+\" ) {p}arith_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )* ( ( \"+\" | \"-\" ) {p}arith_mul )*\n",
            "              | {p}arith_atom ( \"*\" | \"/\" | \"%\" ) {p}arith_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )* ( ( \"+\" | \"-\" ) {p}arith_mul )*\n",
            "              | {p}arith_atom ( \"+\" | \"-\" ) {p}arith_mul ( ( \"+\" | \"-\" ) {p}arith_mul )*\n",
            "{p}arith_mul : {p}arith_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )*\n",
            "{p}case_expr : K_CASE ( WHEN_HEAD {p}expr K_THEN {p}expr | {p}expr K_WHEN {p}expr K_THEN {p}expr ) ( K_WHEN {p}expr K_THEN {p}expr )* ( K_ELSE {p}expr )? K_END\n",
            "{p}arith_atom : non_str_literal | {p}function_call{col_piece} | \"(\" {p}expr \")\" | CAST_OPEN {p}expr K_AS type_name \")\" | EXISTS_OPEN exists_subquery_stmt \")\" | \"(\" subquery_stmt \")\" | {p}case_expr\n",
            "{p}non_col_other_atom : non_str_literal | {p}function_call | \"(\" {p}expr \")\" | CAST_OPEN {p}expr K_AS type_name \")\" | EXISTS_OPEN exists_subquery_stmt \")\" | \"(\" subquery_stmt \")\" | {p}case_expr\n",
            "{p}gen_non_str : {p}arith_op_expr | {p}other_atom\n",
            "{p}concat_lhs : {p}arith_op_expr | {p}atom_expr\n",
            "{p}concat_expr : {p}concat_lhs ( \"||\" {p}concat_lhs )+\n",
            "{p}str_val_expr : STRING_LITERAL | {p}concat_expr\n",
            "{p}non_num_add : {p}str_val_expr | {p}gen_non_str\n",
            "{p}atom_expr : literal_value | {p}function_call{col_piece} | \"(\" {p}expr \")\" | CAST_OPEN {p}expr K_AS type_name \")\" | EXISTS_OPEN exists_subquery_stmt \")\" | \"(\" subquery_stmt \")\" | {p}case_expr"
        ),
        p = p,
        col_piece = arith_col_piece,
    );

    if include_proj {
        let _ = writeln!(
            out,
            concat!(
                "{p}proj_expr\t: {p}proj_or_expr\n",
                "{p}proj_or_expr\t: {p}proj_and_expr {p}or_t1\n",
                "{p}proj_and_expr\t: {p}proj_not_expr {p}and_t1\n",
                "{p}proj_not_expr\t: K_NOT? {p}proj_cmp_expr\n",
                "{p}proj_op_add\t: ( \"-\" | \"+\" ) {p}proj_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )* ( ( \"+\" | \"-\" ) {p}arith_mul )* ( \"||\" {p}concat_lhs )*\n",
                "                | {p}proj_atom ( \"*\" | \"/\" | \"%\" ) {p}arith_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )* ( ( \"+\" | \"-\" ) {p}arith_mul )* ( \"||\" {p}concat_lhs )*\n",
                "                | {p}proj_atom ( \"+\" | \"-\" ) {p}arith_mul ( ( \"+\" | \"-\" ) {p}arith_mul )* ( \"||\" {p}concat_lhs )*\n",
                "                | {p}proj_atom ( \"||\" {p}concat_lhs )+\n",
                "{p}proj_gen_add\t: {p}proj_op_add | {p}proj_other_atom\n",
                "{p}proj_non_col_atom : {p}function_call | \"(\" {p}proj_expr \")\" | CAST_OPEN {p}expr K_AS type_name \")\" | EXISTS_OPEN exists_subquery_stmt \")\" | \"(\" subquery_stmt \")\" | {p}case_expr"
            ),
            p = p
        );
    }

    if let Some(ref num) = typing.num_col_ref_rhs {
        let _ = writeln!(out, "{p}num_col_ref : {num}");
    }
    if let Some(ref non_num) = typing.non_num_col_ref_rhs {
        let _ = writeln!(out, "{p}non_num_col_ref : {non_num}");
    }
    if let Some(ref b) = typing.bool_col_ref_rhs {
        let _ = writeln!(
            out,
            concat!(
                "{p}bool_col_ref : {b}\n",
                "{p}bool_rhs : K_TRUE | K_FALSE | K_NULL | {p}bool_col_ref | \"(\" {p}bool_rhs \")\" | CAST_OPEN {p}expr K_AS \"BOOLEAN\"i \")\"\n",
                "{p}bool_cmp_tail : ( \"=\" | \"!=\" | \"<>\" ) {p}bool_rhs | IS_PRED | IN_OP \"(\" ( subquery_stmt | {p}bool_rhs ( \",\" {p}bool_rhs )* ) \")\"\n",
                "{p}bool_cmp_expr : {p}bool_col_ref {p}bool_cmp_tail? | ( K_TRUE | K_FALSE ) ( \"=\" | \"!=\" | \"<>\" ) {p}bool_col_ref"
            ),
            p = p,
            b = b,
        );
    }

    match (has_num, has_non_num) {
        (true, true) => {
            let _ = writeln!(out, "{p}col_ref : {p}num_col_ref | {p}non_num_col_ref");
        }
        (true, false) => {
            let _ = writeln!(out, "{p}col_ref : {p}num_col_ref");
        }
        (false, true) => {
            let _ = writeln!(out, "{p}col_ref : {p}non_num_col_ref");
        }
        (false, false) => {}
    }

    let other_atom_rhs = if has_non_num {
        format!("{p}non_num_col_ref | {p}non_col_other_atom")
    } else {
        format!("{p}non_col_other_atom")
    };
    let non_str_add_rhs = if has_num {
        format!("{p}num_col_ref | {p}gen_non_str")
    } else {
        format!("{p}gen_non_str")
    };
    let add_expr_rhs = if has_num {
        format!("{p}num_col_ref | {p}non_num_add")
    } else {
        format!("{p}non_num_add")
    };

    let mut cmp_branches = Vec::with_capacity(4);
    let mut non_str_cmp_branches = Vec::with_capacity(2);
    if has_num {
        cmp_branches.push(format!("{p}num_col_ref {p}num_cmp_tail?"));
        non_str_cmp_branches.push(format!("{p}num_col_ref {p}num_cmp_tail?"));
    }
    if has_bool {
        cmp_branches.push(format!("{p}bool_cmp_expr"));
    }
    cmp_branches.push(format!("{p}str_val_expr {p}str_cmp_tail?"));
    cmp_branches.push(format!("{p}gen_non_str {p}gen_cmp_tail?"));
    non_str_cmp_branches.push(format!("{p}gen_non_str {p}gen_cmp_tail?"));

    let _ = writeln!(
        out,
        concat!(
            "{p}other_atom : {other}\n",
            "{p}non_str_add : {ns_add}\n",
            "{p}add_expr : {add}\n",
            "{p}cmp_expr : {cmp}\n",
            "{p}non_str_cmp : {ns_cmp}"
        ),
        p = p,
        other = other_atom_rhs,
        ns_add = non_str_add_rhs,
        add = add_expr_rhs,
        cmp = cmp_branches.join(" | "),
        ns_cmp = non_str_cmp_branches.join(" | "),
    );

    if include_proj {
        let mut proj_cmp_branches = Vec::with_capacity(3);
        if has_num {
            proj_cmp_branches.push(format!("{p}num_col_ref {p}num_cmp_tail?"));
        }
        if has_bool {
            proj_cmp_branches.push(format!("{p}bool_cmp_expr"));
        }
        proj_cmp_branches.push(format!("{p}proj_gen_add {p}gen_cmp_tail?"));

        let proj_other_rhs = if has_non_num {
            format!("{p}non_num_col_ref | {p}proj_non_col_atom")
        } else {
            format!("{p}proj_non_col_atom")
        };
        let proj_atom_rhs = if has_num {
            format!("{p}num_col_ref | {p}proj_other_atom")
        } else {
            format!("{p}proj_other_atom")
        };
        let _ = writeln!(
            out,
            concat!(
                "{p}proj_cmp_expr\t: {proj_cmp}\n",
                "{p}proj_other_atom\t: {proj_other}\n",
                "{p}proj_atom\t: {proj_atom}"
            ),
            p = p,
            proj_cmp = proj_cmp_branches.join(" | "),
            proj_other = proj_other_rhs,
            proj_atom = proj_atom_rhs,
        );
    }
}

struct CompiledReadRelationSpec {
    schema_idx: usize,
    tbl_term_name: String,
    num_term_name: Option<String>,
    non_num_term_name: Option<String>,
    bool_term_name: Option<String>,
    untyped_any: bool,
    has_self_fk: bool,
    unscoped_wildcard_seen: bool,
    allowed_single: bool,
}

struct UsingPairSpec {
    up: String,
}

fn extract_unscoped_wildcard_read_table(sql: &str, dialect: SqlDialectKind) -> Option<TableName> {
    use sqlparser::ast::{GroupByExpr, SelectItem, SetExpr, Statement, TableFactor};
    use sqlparser::parser::Parser as SqlParser;

    let mut stmts = SqlParser::parse_sql(dialect.sqlparser_dialect(), sql).ok()?;
    if stmts.len() != 1 {
        return None;
    }
    let Statement::Query(query) = stmts.pop()? else {
        return None;
    };
    if query.with.is_some()
        || query.order_by.is_some()
        || query.limit.is_some()
        || query.offset.is_some()
        || query.fetch.is_some()
    {
        return None;
    }
    let SetExpr::Select(sel) = query.body.as_ref() else {
        return None;
    };
    if sel.distinct.is_some() || sel.selection.is_some() || sel.having.is_some() {
        return None;
    }
    match &sel.group_by {
        GroupByExpr::Expressions(exprs, _) if exprs.is_empty() => {}
        _ => return None,
    }
    if sel.from.len() != 1 || !sel.from[0].joins.is_empty() {
        return None;
    }
    let TableFactor::Table {
        name, alias: None, ..
    } = &sel.from[0].relation
    else {
        return None;
    };
    let tbl_name = TableName::from_object_name_leaf(name, dialect);
    if sel.projection.is_empty()
        || !sel.projection.iter().all(|item| match item {
            SelectItem::Wildcard(_) => true,
            SelectItem::QualifiedWildcard(qname, _) => {
                TableName::from_object_name_leaf(qname, dialect) == tbl_name
            }
            SelectItem::UnnamedExpr(_) | SelectItem::ExprWithAlias { .. } => false,
        })
    {
        return None;
    }
    Some(tbl_name)
}

fn collect_unscoped_wildcard_read_tables(
    executed_epoch_reads: &[String],
    dialect: SqlDialectKind,
) -> BTreeSet<TableName> {
    executed_epoch_reads
        .iter()
        .filter_map(|sql| extract_unscoped_wildcard_read_table(sql, dialect))
        .collect()
}

impl CompiledReadRelationSpec {
    fn scoped_typing(&self) -> ScopedColumnTyping {
        let qual_prefix = format!("( {} \".\" )?", self.tbl_term_name);
        if self.untyped_any
            || (self.num_term_name.is_none()
                && self.non_num_term_name.is_none()
                && self.bool_term_name.is_none())
        {
            return ScopedColumnTyping {
                num_col_ref_rhs: None,
                non_num_col_ref_rhs: Some(format!("{qual_prefix} any_name")),
                bool_col_ref_rhs: None,
            };
        }
        ScopedColumnTyping {
            num_col_ref_rhs: self
                .num_term_name
                .as_ref()
                .map(|n| format!("{qual_prefix} {n}")),
            non_num_col_ref_rhs: self
                .non_num_term_name
                .as_ref()
                .map(|nn| format!("{qual_prefix} {nn}")),
            bool_col_ref_rhs: self
                .bool_term_name
                .as_ref()
                .map(|b| format!("{qual_prefix} {b}")),
        }
    }
}

pub(super) struct QualifiedColumnRules {
    pub has_qual_num: bool,
    pub has_qual_non_num: bool,
    pub has_qual_bool: bool,
    pub has_qual_any: bool,
}

#[derive(Clone, Copy)]
pub(super) struct EpochReadScope<'a> {
    pub executed_reads: &'a [String],
    pub required_unread_tables: Option<&'a BTreeSet<TableName>>,
}

fn discover_all_schemas_using_clause(
    terminal_defs: &mut Vec<String>,
    dedup_schemas: &[&TableSchema],
    any_self_fk: bool,
    dialect: SqlDialectKind,
) -> Option<String> {
    if dedup_schemas.iter().any(|s| s.columns.is_empty()) && !any_self_fk && dedup_schemas.len() >= 2
    {
        return Some("K_USING \"(\" column_name \")\"".to_string());
    }
    if any_self_fk || dedup_schemas.len() < 2 {
        return None;
    }
    let mut first_map: BTreeMap<String, String> = BTreeMap::new();
    for col in &dedup_schemas[0].columns {
        let t = col.name.trim();
        if !t.is_empty() {
            first_map
                .entry(column_homonym_key(t, dialect))
                .or_insert_with(|| t.to_string());
        }
    }
    let mut common_keys: BTreeSet<String> = first_map.keys().cloned().collect();
    for sc in &dedup_schemas[1..] {
        let keys: BTreeSet<String> = sc
            .columns
            .iter()
            .map(|c| c.name.trim())
            .filter(|t| !t.is_empty())
            .map(|t| column_homonym_key(t, dialect))
            .collect();
        common_keys.retain(|k| keys.contains(k));
    }
    if !(1..=2).contains(&common_keys.len()) {
        return None;
    }
    let mut terms = Vec::with_capacity(common_keys.len());
    for (k, key) in common_keys.into_iter().enumerate() {
        let spelling = first_map.get(&key)?;
        let tname = format!("ALL_USING_C_{k}_IDENT");
        let tdef = compile_schema_ident_terminal(std::iter::once(spelling.as_str()), &tname, dialect)?;
        terminal_defs.push(tdef);
        terms.push(tname);
    }
    if terms.len() == 1 {
        Some(format!("K_USING \"(\" {} \")\"", terms[0]))
    } else {
        Some(format!(
            "K_USING \"(\" ( {t0} | {t1} | {t0} \",\" {t1} | {t1} \",\" {t0} ) \")\"",
            t0 = terms[0],
            t1 = terms[1],
        ))
    }
}

fn emit_single_rel_core_and_ordered(out: &mut String, wildcard_seen: bool) {
    emit_from_tails_ord_and_core(
        out,
        "sr_",
        "table_name",
        "sc_expr",
        "sc_proj_expr",
        "having_expr",
        "agg_having_expr",
        "sc_ordering_term",
        "agg_ordering_term",
        "ordering_term",
        wildcard_seen,
    );
    if wildcard_seen {
        out.push_str(concat!(
            "sc_non_wild_res_col\t: sc_proj_expr col_alias_opt\n",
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

pub(super) fn emit_select_scoping_rules(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    dedup_schemas: &[&TableSchema],
    partition: &SelectExprColumnPartition,
    dialect: SqlDialectKind,
    emit_full_select_scoping: bool,
    epoch_scope: EpochReadScope<'_>,
) -> QualifiedColumnRules {
    let executed_epoch_reads = epoch_scope.executed_reads;
    let required_unread_tables = epoch_scope.required_unread_tables;
    let unscoped_wildcard_tables = if emit_full_select_scoping && !executed_epoch_reads.is_empty() {
        collect_unscoped_wildcard_read_tables(executed_epoch_reads, dialect)
    } else {
        BTreeSet::new()
    };
    let mut rel_specs = Vec::with_capacity(dedup_schemas.len());
    let mut qual_num_branches = Vec::new();
    let mut qual_non_num_branches = Vec::new();
    let mut qual_bool_branches = Vec::new();
    let mut qual_any_branches = Vec::new();

    for (idx, sc) in dedup_schemas.iter().enumerate() {
        let tbl_term_name = format!("READ_TBL_{idx}_IDENT");
        let Some(tbl_term_def) = compile_schema_ident_terminal(
            std::iter::once(sc.table_name.as_str()),
            &tbl_term_name,
            dialect,
        ) else {
            continue;
        };
        terminal_defs.push(tbl_term_def);

        let self_tbl_key = TableName::for_dialect(&sc.table_name, dialect);
        let unscoped_wildcard_seen = unscoped_wildcard_tables.contains(&self_tbl_key);
        let allowed_single = required_unread_tables.is_none_or(|u| u.contains(&self_tbl_key));
        let has_self_fk = sc
            .foreign_keys
            .iter()
            .any(|fk| TableName::for_dialect(&fk.parent_table, dialect) == self_tbl_key);

        let valid_cols: Vec<&ColumnSchema> = sc
            .columns
            .iter()
            .filter(|c| !c.name.trim().is_empty())
            .collect();
        if valid_cols.is_empty() {
            qual_any_branches.push(format!("{tbl_term_name} \".\" any_name"));
            qual_non_num_branches.push(format!("{tbl_term_name} \".\" any_name"));
            rel_specs.push(CompiledReadRelationSpec {
                schema_idx: idx,
                tbl_term_name,
                num_term_name: None,
                non_num_term_name: None,
                bool_term_name: None,
                untyped_any: true,
                has_self_fk,
                unscoped_wildcard_seen,
                allowed_single,
            });
            continue;
        }

        let mut seen_num = BTreeSet::new();
        let mut seen_bool = BTreeSet::new();
        let mut seen_other = BTreeSet::new();
        for col in &valid_cols {
            let key = column_homonym_key(col.name.trim(), dialect);
            if col.col_type.is_numeric() {
                seen_num.insert(key);
            } else if is_postgres_strict_boolean(col.col_type, dialect) {
                seen_bool.insert(key);
            } else {
                seen_other.insert(key);
            }
        }
        let (mut num_names, mut non_num_names, mut bool_names) = (Vec::new(), Vec::new(), Vec::new());
        for col in &valid_cols {
            let trimmed = col.name.trim();
            let key = column_homonym_key(trimmed, dialect);
            match (
                seen_num.contains(&key),
                seen_bool.contains(&key),
                seen_other.contains(&key),
            ) {
                (true, false, false) => num_names.push(trimmed),
                (false, true, false) => bool_names.push(trimmed),
                _ => non_num_names.push(trimmed),
            }
        }

        let num_cand = format!("READ_T{idx}_NUM_COL_IDENT");
        let num_term_name = compile_schema_ident_terminal(num_names, &num_cand, dialect).map(|d| {
            terminal_defs.push(d);
            num_cand
        });
        let non_num_cand = format!("READ_T{idx}_NON_NUM_COL_IDENT");
        let non_num_term_name =
            compile_schema_ident_terminal(non_num_names, &non_num_cand, dialect).map(|d| {
                terminal_defs.push(d);
                non_num_cand
            });
        let bool_cand = format!("READ_T{idx}_BOOL_COL_IDENT");
        let bool_term_name =
            compile_schema_ident_terminal(bool_names, &bool_cand, dialect).map(|d| {
                terminal_defs.push(d);
                bool_cand
            });

        if let Some(ref nt) = num_term_name {
            qual_num_branches.push(format!("{tbl_term_name} \".\" {nt}"));
        }
        if let Some(ref nnt) = non_num_term_name {
            qual_non_num_branches.push(format!("{tbl_term_name} \".\" {nnt}"));
        }
        if let Some(ref bt) = bool_term_name {
            qual_bool_branches.push(format!("{tbl_term_name} \".\" {bt}"));
        }
        let mut any_terms = Vec::with_capacity(3);
        if let Some(ref nt) = num_term_name {
            any_terms.push(nt.as_str());
        }
        if let Some(ref nnt) = non_num_term_name {
            any_terms.push(nnt.as_str());
        }
        if let Some(ref bt) = bool_term_name {
            any_terms.push(bt.as_str());
        }
        match any_terms.as_slice() {
            [] => qual_any_branches.push(format!("{tbl_term_name} \".\" any_name")),
            [single] => qual_any_branches.push(format!("{tbl_term_name} \".\" {single}")),
            many => qual_any_branches.push(format!("{tbl_term_name} \".\" ( {} )", many.join(" | "))),
        }

        rel_specs.push(CompiledReadRelationSpec {
            schema_idx: idx,
            tbl_term_name,
            num_term_name,
            non_num_term_name,
            bool_term_name,
            untyped_any: false,
            has_self_fk,
            unscoped_wildcard_seen,
            allowed_single,
        });
    }

    let has_qual_num = !qual_num_branches.is_empty();
    let has_qual_non_num = !qual_non_num_branches.is_empty();
    let has_qual_bool = !qual_bool_branches.is_empty();
    let has_qual_any = !qual_any_branches.is_empty();

    if has_qual_num {
        let _ = writeln!(out, "qual_num_col : {}", qual_num_branches.join(" | "));
    }
    if has_qual_non_num {
        let _ = writeln!(
            out,
            "qual_non_num_col : {}",
            qual_non_num_branches.join(" | ")
        );
    }
    if has_qual_bool {
        let _ = writeln!(out, "qual_bool_col : {}", qual_bool_branches.join(" | "));
    }
    if has_qual_any {
        let _ = writeln!(out, "qual_any_col : {}", qual_any_branches.join(" | "));
    }

    let any_self_fk = rel_specs.iter().any(|r| r.has_self_fk);
    let all_shared_using_clause =
        discover_all_schemas_using_clause(terminal_defs, dedup_schemas, any_self_fk, dialect);
    match &all_shared_using_clause {
        Some(u_clause) => {
            let _ = writeln!(out, "join_constraint\t: K_ON sc_expr | {u_clause}");
        }
        None => {
            out.push_str("join_constraint\t: K_ON sc_expr\n");
        }
    }

    if !emit_full_select_scoping || rel_specs.is_empty() {
        if emit_full_select_scoping {
            out.push_str(concat!(
                "limit_tail\t: K_LIMIT NUMERIC_LITERAL ( K_OFFSET NUMERIC_LITERAL )?\n",
                "compound_tail\t: compound_operator select_core limit_tail?\n",
                "select_stmt\t: select_single_ordered\n",
                "select_core\t: select_single_core\n",
            ));
            emit_from_tails_ord_and_core(
                out,
                "fb_",
                "join_clause",
                "sc_expr",
                "sc_proj_expr",
                "having_expr",
                "agg_having_expr",
                "sc_ordering_term",
                "agg_ordering_term",
                "ordering_term",
                false,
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
        return QualifiedColumnRules {
            has_qual_num,
            has_qual_non_num,
            has_qual_bool,
            has_qual_any,
        };
    }

    let n_rels = rel_specs.len();
    if n_rels == 1 && !any_self_fk {
        out.push_str(concat!(
            "limit_tail\t: K_LIMIT NUMERIC_LITERAL ( K_OFFSET NUMERIC_LITERAL )?\n",
            "compound_tail\t: compound_operator select_core limit_tail?\n",
            "select_stmt\t: select_single_ordered\n",
            "select_core\t: select_single_core\n",
        ));
        emit_single_rel_core_and_ordered(out, rel_specs[0].unscoped_wildcard_seen);
        return QualifiedColumnRules {
            has_qual_num,
            has_qual_non_num,
            has_qual_bool,
            has_qual_any,
        };
    }

    let use_per_table_single_order = (2..=MAX_PRE_FROM_PER_TABLE_SELECT_RELATIONS).contains(&n_rels);
    let mut using_rules_buf = String::new();
    let using_pairs = if use_per_table_single_order {
        emit_shared_using_pair_rules(
            &mut using_rules_buf,
            terminal_defs,
            dedup_schemas,
            &rel_specs,
            dialect,
        )
    } else {
        Vec::new()
    };

    out.push_str(concat!(
        "limit_tail\t: K_LIMIT NUMERIC_LITERAL ( K_OFFSET NUMERIC_LITERAL )?\n",
        "compound_tail\t: compound_operator select_core limit_tail?\n",
        "select_stmt\t: select_join_multi_ordered\n",
        "            | select_single_ordered\n",
        "select_core\t: select_single_core | select_join_multi\n",
    ));
    if !using_pairs.is_empty() {
        out.push_str(&using_rules_buf);
    }

    let mut allowed_indices: Vec<usize> = (0..n_rels)
        .filter(|&i| rel_specs[i].allowed_single)
        .collect();
    if allowed_indices.is_empty() {
        allowed_indices.extend(0..n_rels);
    }

    if n_rels == 1 {
        emit_single_rel_core_and_ordered(out, rel_specs[0].unscoped_wildcard_seen);
    } else if n_rels <= MAX_PRE_FROM_PER_TABLE_SELECT_RELATIONS {
        let branches: Vec<String> = allowed_indices
            .iter()
            .map(|i| format!("select_single_t{i}"))
            .collect();
        let ord_branches: Vec<String> = allowed_indices
            .iter()
            .map(|i| format!("select_single_ord_t{i}"))
            .collect();
        let _ = writeln!(out, "select_single_core\t: {}", branches.join(" | "));
        let _ = writeln!(out, "select_single_ordered\t: {}", ord_branches.join(" | "));
        for &i in &allowed_indices {
            let rspec = &rel_specs[i];
            let p = format!("s{i}_");
            let p_sc = format!("s{i}_sc_");
            let typing = rspec.scoped_typing();
            emit_scoped_expr_family(out, &p, &typing, true, true);
            emit_scoped_expr_family(out, &p_sc, &typing, true, false);
            let agg_val_nt = if typing.bool_col_ref_rhs.is_some() {
                if typing.num_col_ref_rhs.is_some() || typing.non_num_col_ref_rhs.is_some() {
                    format!("{p}agg_val_sc_expr")
                } else {
                    format!("{p_sc}non_num_add")
                }
            } else {
                format!("{p_sc}expr")
            };
            emit_agg_expr_rules_dual(out, &p, &format!("{p_sc}expr"), &agg_val_nt);
            let tbl = &rspec.tbl_term_name;
            let _ = writeln!(
                out,
                concat!(
                    "{p}res_col\t: \"*\" | {tbl} \".\" \"*\" | {p}proj_expr col_alias_opt\n",
                    "{p_sc}res_col\t: \"*\" | {tbl} \".\" \"*\" | {p_sc}proj_expr col_alias_opt\n",
                    "{p}having_expr\t: {p}expr\n",
                    "{p}ordering_term\t: {p}expr ( K_ASC | K_DESC )?\n",
                    "{p_sc}ordering_term\t: {p_sc}expr ( K_ASC | K_DESC )?"
                ),
                p = p,
                p_sc = p_sc,
                tbl = tbl,
            );
            emit_from_tails_ord_and_core(
                out,
                &p,
                tbl,
                &format!("{p_sc}expr"),
                &format!("{p_sc}proj_expr"),
                &format!("{p}having_expr"),
                &format!("{p}agg_having_expr"),
                &format!("{p_sc}ordering_term"),
                &format!("{p}agg_ordering_term"),
                &format!("{p}ordering_term"),
                rspec.unscoped_wildcard_seen,
            );
            if rspec.unscoped_wildcard_seen {
                let _ = writeln!(
                    out,
                    concat!(
                        "{p_sc}non_wild_res_col\t: {p_sc}proj_expr col_alias_opt\n",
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
    } else {
        let any_wild_seen = allowed_indices
            .iter()
            .any(|&i| rel_specs[i].unscoped_wildcard_seen);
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
                "w5_f_sc_ord\t: K_FROM ( {sc_t} ) w5_end_sc | K_FROM ( {grp_t} ) w5_end_any\n",
                "w5_f_agg_ord\t: K_FROM ( {agg_t} ) w5_end_agg | K_FROM ( {grp_t} ) w5_end_any\n",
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
                    "sc_non_wild_res_col\t: sc_proj_expr col_alias_opt\n",
                    "sc_wild_atom\t: \"*\" | table_name \".\" \"*\"\n",
                    "w5_f_wsc_ord\t: K_FROM ( {wt} ) w5_end_sc | K_FROM ( {grp_t} ) w5_end_any\n",
                    "w5_f_wsc_core\t: K_FROM ( {wt} | {grp_t} )"
                ),
                wt = wild_tails.join(" | "),
                grp_t = grp_tails.join(" | "),
            );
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
                "w5_f_sc_ord",
                "w5_f_agg_ord",
                "w5_f_grp_ord",
            );
            emit_single_head_mealy_select(
                out,
                "select_single_core",
                "w5c_",
                "sc_result_column",
                "agg_res_col",
                "result_column",
                "w5_f_sc_core",
                "w5_f_agg_core",
                "w5_f_grp_core",
            );
        }
        for &i in &allowed_indices {
            let rspec = &rel_specs[i];
            let p = format!("s{i}_");
            let p_sc = format!("s{i}_sc_");
            let typing = rspec.scoped_typing();
            emit_scoped_expr_family(out, &p, &typing, false, true);
            emit_scoped_expr_family(out, &p_sc, &typing, true, false);
            let agg_val_nt = if typing.bool_col_ref_rhs.is_some() {
                if typing.num_col_ref_rhs.is_some() || typing.non_num_col_ref_rhs.is_some() {
                    format!("{p}agg_val_sc_expr")
                } else {
                    format!("{p_sc}non_num_add")
                }
            } else {
                format!("{p_sc}expr")
            };
            emit_agg_expr_rules_dual(out, &p, &format!("{p_sc}expr"), &agg_val_nt);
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

    let multi_using_clause = if use_per_table_single_order && n_rels == 2 && !using_pairs.is_empty()
    {
        None
    } else {
        all_shared_using_clause.as_deref()
    };

    emit_homonym_qualified_join_rules(
        out,
        terminal_defs,
        dedup_schemas,
        &rel_specs,
        partition,
        dialect,
        &QualifiedColumnRules {
            has_qual_num,
            has_qual_non_num,
            has_qual_bool,
            has_qual_any,
        },
        multi_using_clause,
        &using_pairs,
    );

    QualifiedColumnRules {
        has_qual_num,
        has_qual_non_num,
        has_qual_bool,
        has_qual_any,
    }
}

fn discover_pair_using_columns(
    sc_a: &TableSchema,
    sc_b: &TableSchema,
    dialect: SqlDialectKind,
    allow_undeclared_shared: bool,
) -> Vec<String> {
    let mut cols_a: BTreeMap<String, String> = BTreeMap::new();
    for c in &sc_a.columns {
        let t = c.name.trim();
        if !t.is_empty() {
            cols_a
                .entry(column_homonym_key(t, dialect))
                .or_insert_with(|| t.to_string());
        }
    }
    let cols_b: BTreeSet<String> = sc_b
        .columns
        .iter()
        .map(|c| c.name.trim())
        .filter(|t| !t.is_empty())
        .map(|t| column_homonym_key(t, dialect))
        .collect();

    let key_a = TableName::for_dialect(&sc_a.table_name, dialect);
    let key_b = TableName::for_dialect(&sc_b.table_name, dialect);
    let mut fk_shared_keys: BTreeSet<String> = BTreeSet::new();
    for fk in &sc_a.foreign_keys {
        if TableName::for_dialect(&fk.parent_table, dialect) == key_b {
            let ck = column_homonym_key(fk.child_fk_column.trim(), dialect);
            let pk = column_homonym_key(fk.parent_pk_column.trim(), dialect);
            if !ck.is_empty() && ck == pk && cols_a.contains_key(&ck) && cols_b.contains(&ck) {
                fk_shared_keys.insert(ck);
            }
        }
    }
    for fk in &sc_b.foreign_keys {
        if TableName::for_dialect(&fk.parent_table, dialect) == key_a {
            let ck = column_homonym_key(fk.child_fk_column.trim(), dialect);
            let pk = column_homonym_key(fk.parent_pk_column.trim(), dialect);
            if !ck.is_empty() && ck == pk && cols_a.contains_key(&ck) && cols_b.contains(&ck) {
                fk_shared_keys.insert(ck);
            }
        }
    }

    let chosen_keys: Vec<String> = if !fk_shared_keys.is_empty() && fk_shared_keys.len() <= 2 {
        fk_shared_keys.into_iter().collect()
    } else if allow_undeclared_shared {
        let shared_all: Vec<String> = cols_a
            .keys()
            .filter(|k| cols_b.contains(*k))
            .cloned()
            .collect();
        if (1..=2).contains(&shared_all.len()) {
            shared_all
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    chosen_keys
        .into_iter()
        .filter_map(|k| cols_a.get(&k).cloned())
        .collect()
}

/// Emit per-pair `USING` leaf & post-`FROM` tail rules without creating a second pre-`FROM`
/// `SELECT` head: `jno_` / `jnc_` hands off to `u{i}_{j}_` strictly when an unqualified `USING`
/// column (`{up}only_col` / `{up}only_agg`) is actually emitted, or at `K_FROM` when zero
/// unqualified `USING` columns were emitted in `SELECT`.
fn emit_shared_using_pair_rules(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    dedup_schemas: &[&TableSchema],
    rel_specs: &[CompiledReadRelationSpec],
    dialect: SqlDialectKind,
) -> Vec<UsingPairSpec> {
    if !(2..=MAX_PRE_FROM_PER_TABLE_SELECT_RELATIONS).contains(&rel_specs.len()) {
        return Vec::new();
    }
    let require_unread_in_join =
        rel_specs.iter().any(|r| !r.allowed_single) && rel_specs.iter().any(|r| r.allowed_single);

    let mut pairs = Vec::new();

    for i in 0..rel_specs.len() {
        for j in (i + 1)..rel_specs.len() {
            let ri = &rel_specs[i];
            let rj = &rel_specs[j];
            if require_unread_in_join && !ri.allowed_single && !rj.allowed_single {
                continue;
            }
            if ri.has_self_fk || rj.has_self_fk || ri.untyped_any || rj.untyped_any {
                continue;
            }
            let sc_i = dedup_schemas[ri.schema_idx];
            let sc_j = dedup_schemas[rj.schema_idx];
            let using_cols = discover_pair_using_columns(sc_i, sc_j, dialect, true);
            if using_cols.is_empty() {
                continue;
            }
            let mut using_terms = Vec::with_capacity(using_cols.len());
            let mut non_bool_using_terms = Vec::with_capacity(using_cols.len());
            let mut ok = true;
            for (k, u_col) in using_cols.iter().enumerate() {
                let tname = format!("USING_C_{i}_{j}_{k}_IDENT");
                let Some(tdef) =
                    compile_schema_ident_terminal(std::iter::once(u_col.as_str()), &tname, dialect)
                else {
                    ok = false;
                    break;
                };
                terminal_defs.push(tdef);
                let u_key = column_homonym_key(u_col, dialect);
                let is_pg_bool = [sc_i, sc_j].iter().any(|sc| {
                    sc.columns.iter().any(|c| {
                        column_homonym_key(c.name.trim(), dialect) == u_key
                            && is_postgres_strict_boolean(c.col_type, dialect)
                    })
                });
                if !is_pg_bool {
                    non_bool_using_terms.push(tname.clone());
                }
                using_terms.push(tname);
            }
            if !ok || using_terms.is_empty() {
                continue;
            }
            let using_clause = if using_terms.len() == 1 {
                format!("K_USING \"(\" {} \")\"", using_terms[0])
            } else {
                format!(
                    "K_USING \"(\" ( {t0} | {t1} | {t0} \",\" {t1} | {t1} \",\" {t0} ) \")\"",
                    t0 = using_terms[0],
                    t1 = using_terms[1]
                )
            };
            let u_any = using_terms.join(" | ");
            let up = format!("u{i}_{j}_");
            let clause_nt = format!("join_using_{i}_{j}_clause");
            let u_agg_direct = if non_bool_using_terms.is_empty() {
                format!("COUNT_OPEN K_DISTINCT? ( {u_any} ) \")\"")
            } else {
                format!(
                    "COUNT_OPEN K_DISTINCT? ( {u_any} ) \")\" | AGG_OPEN K_DISTINCT? ( {} ) \")\"",
                    non_bool_using_terms.join(" | ")
                )
            };

            let _ = writeln!(
                out,
                concat!(
                    "{clause_nt}\t: ( {ti} join_operator {tj} | {tj} join_operator {ti} ) {using_clause}\n",
                    "{up}only_col\t: ( {u_any} ) col_alias_opt\n",
                    "{up}only_agg\t: ( {u_agg_direct} ) col_alias_opt\n",
                    "{up}sc_res_col\t: {up}only_col | jn_sc_res_col\n",
                    "{up}agg_res_col\t: {up}only_agg | jn_agg_res_col\n",
                    "{up}res_col\t: {up}only_col | {up}only_agg | jn_res_col\n",
                    "{up}grp_term\t: {u_any} | jn_sc_proj_expr\n",
                    "{up}sc_ordering_term\t: ( {u_any} ) ( K_ASC | K_DESC )? | jn_sc_ordering_term\n",
                    "{up}ordering_term\t: ( {u_any} ) ( K_ASC | K_DESC )? | jn_ordering_term"
                ),
                clause_nt = clause_nt,
                up = up,
                ti = ri.tbl_term_name,
                tj = rj.tbl_term_name,
                using_clause = using_clause,
                u_any = u_any,
                u_agg_direct = u_agg_direct,
            );
            emit_from_tails_ord_and_core(
                out,
                &up,
                &clause_nt,
                "jn_sc_expr",
                &format!("{up}grp_term"),
                "jn_having_expr",
                "jn_agg_having_expr",
                &format!("{up}sc_ordering_term"),
                "jn_agg_ordering_term",
                &format!("{up}ordering_term"),
                false,
            );

            // Emit post-handoff states `{up}{o|c}_ms_{k}` / `ma_{k}` / `mm_{k}` (`k = 1..=12`),
            // entered ONLY after an unqualified `{up}only_col` or `{up}only_agg` has been matched!
            for (tag, f_sc, f_agg, f_grp) in [
                (
                    "o_",
                    format!("{up}f_sc_ord"),
                    format!("{up}f_agg_ord"),
                    format!("{up}f_grp_ord"),
                ),
                (
                    "c_",
                    format!("{up}f_sc_core"),
                    format!("{up}f_agg_core"),
                    format!("{up}f_grp_core"),
                ),
            ] {
                for k in 1..MAX_SELECT_PROJECTION_COLS {
                    let next = k + 1;
                    let _ = writeln!(
                        out,
                        "{up}{tag}ms_{k}\t: \",\" {up}sc_res_col {up}{tag}ms_{next} | \",\" {up}agg_res_col {up}{tag}mm_{next} | {f_sc}"
                    );
                    let _ = writeln!(
                        out,
                        "{up}{tag}ma_{k}\t: \",\" {up}agg_res_col {up}{tag}ma_{next} | \",\" {up}sc_res_col {up}{tag}mm_{next} | {f_agg}"
                    );
                    if k >= 2 {
                        let _ = writeln!(
                            out,
                            "{up}{tag}mm_{k}\t: \",\" {up}res_col {up}{tag}mm_{next} | {f_grp}"
                        );
                    }
                }
                let cap = MAX_SELECT_PROJECTION_COLS;
                let _ = writeln!(out, "{up}{tag}ms_{cap}\t: {f_sc}");
                let _ = writeln!(out, "{up}{tag}ma_{cap}\t: {f_agg}");
                let _ = writeln!(out, "{up}{tag}mm_{cap}\t: {f_grp}");
            }

            pairs.push(UsingPairSpec { up });
        }
    }

    pairs
}

#[allow(clippy::too_many_arguments)]
fn emit_integrated_join_mealy_select(
    out: &mut String,
    stmt_rule: &str,
    p: &str,
    tag: &str,
    from_sc_nt: &str,
    from_agg_nt: &str,
    from_grp_nt: &str,
    using_pairs: &[UsingPairSpec],
) {
    let mut head_branches = vec![
        format!("jn_sc_res_col {p}ms_1"),
        format!("jn_agg_res_col {p}ma_1"),
    ];
    for u in using_pairs {
        let up = &u.up;
        head_branches.push(format!("{up}only_col {up}{tag}ms_1"));
        head_branches.push(format!("{up}only_agg {up}{tag}ma_1"));
    }
    let _ = writeln!(
        out,
        "{stmt_rule}\t: K_SELECT ( K_DISTINCT | K_ALL )? ( {} )",
        head_branches.join(" | ")
    );

    let f_suffix = if tag == "o_" { "_ord" } else { "_core" };
    let mut all_f_sc = vec![from_sc_nt.to_string()];
    let mut all_f_agg = vec![from_agg_nt.to_string()];
    let mut all_f_grp = vec![from_grp_nt.to_string()];
    for u in using_pairs {
        let up = &u.up;
        all_f_sc.push(format!("{up}f_sc{f_suffix}"));
        all_f_agg.push(format!("{up}f_agg{f_suffix}"));
        all_f_grp.push(format!("{up}f_grp{f_suffix}"));
    }
    let f_sc_union = all_f_sc.join(" | ");
    let f_agg_union = all_f_agg.join(" | ");
    let f_grp_union = all_f_grp.join(" | ");

    for k in 1..MAX_SELECT_PROJECTION_COLS {
        let next = k + 1;
        let mut ms_b = vec![
            format!("\",\" jn_sc_res_col {p}ms_{next}"),
            format!("\",\" jn_agg_res_col {p}mm_{next}"),
        ];
        let mut ma_b = vec![
            format!("\",\" jn_agg_res_col {p}ma_{next}"),
            format!("\",\" jn_sc_res_col {p}mm_{next}"),
        ];
        for u in using_pairs {
            let up = &u.up;
            ms_b.push(format!("\",\" {up}only_col {up}{tag}ms_{next}"));
            ms_b.push(format!("\",\" {up}only_agg {up}{tag}mm_{next}"));
            ma_b.push(format!("\",\" {up}only_agg {up}{tag}ma_{next}"));
            ma_b.push(format!("\",\" {up}only_col {up}{tag}mm_{next}"));
        }
        ms_b.push(f_sc_union.clone());
        ma_b.push(f_agg_union.clone());
        let _ = writeln!(out, "{p}ms_{k}\t: {}", ms_b.join(" | "));
        let _ = writeln!(out, "{p}ma_{k}\t: {}", ma_b.join(" | "));

        if k >= 2 {
            let mut mm_b = vec![format!("\",\" jn_res_col {p}mm_{next}")];
            for u in using_pairs {
                let up = &u.up;
                mm_b.push(format!(
                    "\",\" ( {up}only_col | {up}only_agg ) {up}{tag}mm_{next}"
                ));
            }
            mm_b.push(f_grp_union.clone());
            let _ = writeln!(out, "{p}mm_{k}\t: {}", mm_b.join(" | "));
        }
    }
    let cap = MAX_SELECT_PROJECTION_COLS;
    let _ = writeln!(out, "{p}ms_{cap}\t: {f_sc_union}");
    let _ = writeln!(out, "{p}ma_{cap}\t: {f_agg_union}");
    let _ = writeln!(out, "{p}mm_{cap}\t: {f_grp_union}");
}

#[allow(clippy::too_many_arguments)]
fn emit_homonym_qualified_join_rules(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    dedup_schemas: &[&TableSchema],
    rel_specs: &[CompiledReadRelationSpec],
    partition: &SelectExprColumnPartition,
    dialect: SqlDialectKind,
    qual_rules: &QualifiedColumnRules,
    multi_using_clause: Option<&str>,
    using_pairs: &[UsingPairSpec],
) {
    let multi_table_available = rel_specs.len() >= 2;
    let any_self_fk = rel_specs.iter().any(|r| r.has_self_fk);

    let allow_unqualified_unique =
        multi_table_available && dedup_schemas.iter().all(|sc| !sc.columns.is_empty());

    let mut key_table_count: BTreeMap<String, usize> = BTreeMap::new();
    if allow_unqualified_unique {
        for sc in dedup_schemas {
            let self_tbl_key = TableName::for_dialect(&sc.table_name, dialect);
            let weight = if sc
                .foreign_keys
                .iter()
                .any(|fk| TableName::for_dialect(&fk.parent_table, dialect) == self_tbl_key)
            {
                2
            } else {
                1
            };
            let mut seen_in_table = BTreeSet::new();
            for col in &sc.columns {
                let trimmed = col.name.trim();
                if !trimmed.is_empty() {
                    let key = column_homonym_key(trimmed, dialect);
                    if seen_in_table.insert(key.clone()) {
                        *key_table_count.entry(key).or_insert(0) += weight;
                    }
                }
            }
        }
    }

    let owned_schemas: Vec<TableSchema> = dedup_schemas.iter().map(|s| (*s).clone()).collect();
    let cross_sets = partition_cross_table_columns(&owned_schemas, dialect);

    let uniq_num_term = if allow_unqualified_unique {
        let uniq_nums = cross_sets
            .strictly_numeric
            .iter()
            .copied()
            .filter(|c| key_table_count.get(&column_homonym_key(c, dialect)).copied() == Some(1));
        compile_schema_ident_terminal(uniq_nums, "JOIN_UNIQ_NUM_COL_IDENT", dialect).map(|def| {
            terminal_defs.push(def);
            "JOIN_UNIQ_NUM_COL_IDENT"
        })
    } else {
        None
    };

    let uniq_non_num_term = if allow_unqualified_unique {
        let uniq_non_nums = cross_sets
            .strictly_non_numeric
            .iter()
            .copied()
            .chain(cross_sets.homonym_mixed.iter().copied())
            .filter(|c| key_table_count.get(&column_homonym_key(c, dialect)).copied() == Some(1));
        compile_schema_ident_terminal(uniq_non_nums, "JOIN_UNIQ_NON_NUM_COL_IDENT", dialect).map(
            |def| {
                terminal_defs.push(def);
                "JOIN_UNIQ_NON_NUM_COL_IDENT"
            },
        )
    } else {
        None
    };

    let uniq_bool_term = if allow_unqualified_unique {
        let uniq_bools = cross_sets
            .strictly_boolean
            .iter()
            .copied()
            .filter(|c| key_table_count.get(&column_homonym_key(c, dialect)).copied() == Some(1));
        compile_schema_ident_terminal(uniq_bools, "JOIN_UNIQ_BOOL_COL_IDENT", dialect).map(|def| {
            terminal_defs.push(def);
            "JOIN_UNIQ_BOOL_COL_IDENT"
        })
    } else {
        None
    };

    let (self_a_lit, self_b_lit) = match dialect {
        SqlDialectKind::Sqlite | SqlDialectKind::Postgres => ("\"self_a\"i", "\"self_b\"i"),
        SqlDialectKind::MySql => ("\"self_a\"", "\"self_b\""),
    };
    let self_prefix = format!("( {self_a_lit} \".\" | {self_b_lit} \".\" )");

    let mut self_num_parts = Vec::new();
    let mut self_non_num_parts = Vec::new();
    let mut self_bool_parts = Vec::new();
    let mut self_any_parts = Vec::new();
    for rspec in rel_specs.iter().filter(|r| r.has_self_fk) {
        if let Some(ref nt) = rspec.num_term_name {
            self_num_parts.push(format!("{self_prefix} {nt}"));
        }
        if let Some(ref bt) = rspec.bool_term_name {
            self_bool_parts.push(format!("{self_prefix} {bt}"));
        }
        if rspec.untyped_any {
            self_non_num_parts.push(format!("{self_prefix} any_name"));
            self_any_parts.push(format!("{self_prefix} any_name"));
        } else {
            if let Some(ref nnt) = rspec.non_num_term_name {
                self_non_num_parts.push(format!("{self_prefix} {nnt}"));
            }
            let mut any_t = Vec::with_capacity(3);
            if let Some(ref nt) = rspec.num_term_name {
                any_t.push(nt.as_str());
            }
            if let Some(ref nnt) = rspec.non_num_term_name {
                any_t.push(nnt.as_str());
            }
            if let Some(ref bt) = rspec.bool_term_name {
                any_t.push(bt.as_str());
            }
            match any_t.as_slice() {
                [] => self_any_parts.push(format!("{self_prefix} any_name")),
                [single] => self_any_parts.push(format!("{self_prefix} {single}")),
                many => self_any_parts.push(format!("{self_prefix} ( {} )", many.join(" | "))),
            }
        }
    }

    let join_typing = match partition {
        SelectExprColumnPartition::AllUntyped => {
            let mut parts = Vec::new();
            if multi_table_available && qual_rules.has_qual_any {
                parts.push("qual_any_col".to_string());
            }
            parts.extend(self_any_parts);
            if let Some(u_nn) = uniq_non_num_term {
                parts.push(u_nn.to_string());
            } else if multi_table_available && dedup_schemas.iter().any(|sc| sc.columns.is_empty())
            {
                parts.push("non_num_column_name".to_string());
            }
            ScopedColumnTyping {
                num_col_ref_rhs: None,
                non_num_col_ref_rhs: Some(parts.join(" | ")),
                bool_col_ref_rhs: None,
            }
        }
        SelectExprColumnPartition::Typed { .. } => {
            let mut num_parts = Vec::new();
            if multi_table_available && qual_rules.has_qual_num {
                num_parts.push("qual_num_col".to_string());
            }
            num_parts.extend(self_num_parts);
            if let Some(u_n) = uniq_num_term {
                num_parts.push(u_n.to_string());
            }

            let mut non_num_parts = Vec::new();
            if multi_table_available && qual_rules.has_qual_non_num {
                non_num_parts.push("qual_non_num_col".to_string());
            }
            non_num_parts.extend(self_non_num_parts);
            if let Some(u_nn) = uniq_non_num_term {
                non_num_parts.push(u_nn.to_string());
            }

            let mut bool_parts = Vec::new();
            if multi_table_available && qual_rules.has_qual_bool {
                bool_parts.push("qual_bool_col".to_string());
            }
            bool_parts.extend(self_bool_parts);
            if let Some(u_b) = uniq_bool_term {
                bool_parts.push(u_b.to_string());
            }

            if num_parts.is_empty() && non_num_parts.is_empty() && bool_parts.is_empty() {
                ScopedColumnTyping {
                    num_col_ref_rhs: None,
                    non_num_col_ref_rhs: Some(format!("{self_prefix} any_name")),
                    bool_col_ref_rhs: None,
                }
            } else {
                ScopedColumnTyping {
                    num_col_ref_rhs: (!num_parts.is_empty()).then(|| num_parts.join(" | ")),
                    non_num_col_ref_rhs: (!non_num_parts.is_empty())
                        .then(|| non_num_parts.join(" | ")),
                    bool_col_ref_rhs: (!bool_parts.is_empty()).then(|| bool_parts.join(" | ")),
                }
            }
        }
    };

    emit_scoped_expr_family(out, "jn_", &join_typing, true, true);
    emit_scoped_expr_family(out, "jn_sc_", &join_typing, true, false);
    let jn_agg_val_nt = if join_typing.bool_col_ref_rhs.is_some() {
        if join_typing.num_col_ref_rhs.is_some() || join_typing.non_num_col_ref_rhs.is_some() {
            "jn_agg_val_sc_expr"
        } else {
            "jn_sc_non_num_add"
        }
    } else {
        "jn_sc_expr"
    };
    let _ = writeln!(out, "jn_agg_val_in\t: {jn_agg_val_nt}");
    emit_agg_expr_rules_dual(out, "jn_", "jn_sc_expr", "jn_agg_val_in");

    let _ = writeln!(
        out,
        concat!(
            "jn_hop\t: join_operator table_or_subquery jn_join_constraint\n",
            "jn_hop_opt2\t: ( jn_hop ( jn_hop )? )?\n",
            "jn_hop_1to3\t: jn_hop jn_hop_opt2"
        )
    );

    let mut join_clause_branches = Vec::new();
    let require_unread_in_join =
        rel_specs.iter().any(|r| !r.allowed_single) && rel_specs.iter().any(|r| r.allowed_single);
    let unread_join_terms = if require_unread_in_join && multi_table_available {
        let unread_names: Vec<&str> = rel_specs
            .iter()
            .filter(|r| r.allowed_single)
            .map(|r| dedup_schemas[r.schema_idx].table_name.as_str())
            .collect();
        let read_names: Vec<&str> = rel_specs
            .iter()
            .filter(|r| !r.allowed_single)
            .map(|r| dedup_schemas[r.schema_idx].table_name.as_str())
            .collect();
        compile_schema_ident_terminal(unread_names, "UNREAD_JOIN_TBL_IDENT", dialect).map(|u_def| {
            terminal_defs.push(u_def);
            let r_term = compile_schema_ident_terminal(read_names, "READ_JOIN_TBL_IDENT", dialect)
                .map(|r_def| {
                    terminal_defs.push(r_def);
                    "READ_JOIN_TBL_IDENT"
                });
            ("UNREAD_JOIN_TBL_IDENT", r_term)
        })
    } else {
        None
    };

    if multi_table_available {
        if let Some((u_term, r_term_opt)) = unread_join_terms {
            join_clause_branches.push(format!("{u_term} jn_hop_1to3"));
            if let Some(r_term) = r_term_opt {
                let _ = writeln!(
                    out,
                    "jn_rhop_opt2\t: ( join_operator {r_term} jn_join_constraint ( join_operator {r_term} jn_join_constraint )? )?"
                );
                join_clause_branches.push(format!(
                    "{r_term} jn_rhop_opt2 join_operator {u_term} jn_join_constraint jn_hop_opt2"
                ));
            }
        } else {
            join_clause_branches.push("table_or_subquery jn_hop_1to3".to_string());
        }
    }
    for rspec in rel_specs.iter().filter(|r| r.has_self_fk) {
        let tbl = &rspec.tbl_term_name;
        if let Some((u_term, r_term_opt)) = unread_join_terms {
            if rspec.allowed_single {
                join_clause_branches.push(format!(
                    "{tbl} K_AS {self_a_lit} join_operator {tbl} K_AS {self_b_lit} jn_join_constraint jn_hop_opt2"
                ));
            } else if r_term_opt.is_some() {
                join_clause_branches.push(format!(
                    "{tbl} K_AS {self_a_lit} join_operator {tbl} K_AS {self_b_lit} jn_join_constraint jn_rhop_opt2 join_operator {u_term} jn_join_constraint jn_hop_opt2"
                ));
            } else {
                join_clause_branches.push(format!(
                    "{tbl} K_AS {self_a_lit} join_operator {tbl} K_AS {self_b_lit} jn_join_constraint join_operator {u_term} jn_join_constraint jn_hop_opt2"
                ));
            }
        } else if multi_table_available {
            join_clause_branches.push(format!(
                "{tbl} K_AS {self_a_lit} join_operator {tbl} K_AS {self_b_lit} jn_join_constraint jn_hop_opt2"
            ));
        } else {
            join_clause_branches.push(format!(
                "{tbl} K_AS {self_a_lit} join_operator {tbl} K_AS {self_b_lit} jn_join_constraint"
            ));
        }
    }

    let wildcard_qual = match (multi_table_available, any_self_fk) {
        (true, true) => format!("( table_name | {self_a_lit} | {self_b_lit} ) \".\" \"*\""),
        (true, false) => "table_name \".\" \"*\"".to_string(),
        (false, true) => format!("( {self_a_lit} | {self_b_lit} ) \".\" \"*\""),
        (false, false) => "table_name \".\" \"*\"".to_string(),
    };

    let jn_constraint_rhs = match multi_using_clause {
        Some(u_clause) => format!("K_ON jn_sc_expr | {u_clause}"),
        None => "K_ON jn_sc_expr".to_string(),
    };

    let _ = writeln!(
        out,
        concat!(
            "join_multi_clause\t: {join_branches}\n",
            "jn_join_constraint\t: {jn_constraint}\n",
            "jn_sc_res_col\t: \"*\" | {wildcard_qual} | jn_sc_proj_expr col_alias_opt\n",
            "jn_res_col\t: \"*\" | {wildcard_qual} | jn_proj_expr col_alias_opt\n",
            "jn_having_expr\t: jn_expr\n",
            "jn_sc_ordering_term\t: jn_sc_expr ( K_ASC | K_DESC )?\n",
            "jn_ordering_term\t: jn_expr ( K_ASC | K_DESC )?"
        ),
        join_branches = join_clause_branches.join("\n                  | "),
        jn_constraint = jn_constraint_rhs,
        wildcard_qual = wildcard_qual,
    );
    emit_from_tails_ord_and_core(
        out,
        "jn_",
        "join_multi_clause",
        "jn_sc_expr",
        "jn_sc_proj_expr",
        "jn_having_expr",
        "jn_agg_having_expr",
        "jn_sc_ordering_term",
        "jn_agg_ordering_term",
        "jn_ordering_term",
        false,
    );
    emit_integrated_join_mealy_select(
        out,
        "select_join_multi_ordered",
        "jno_",
        "o_",
        "jn_f_sc_ord",
        "jn_f_agg_ord",
        "jn_f_grp_ord",
        using_pairs,
    );
    emit_integrated_join_mealy_select(
        out,
        "select_join_multi",
        "jnc_",
        "c_",
        "jn_f_sc_core",
        "jn_f_agg_core",
        "jn_f_grp_core",
        using_pairs,
    );
}
