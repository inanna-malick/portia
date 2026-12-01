//! Scoped SQL expression families (`{p}expr`, `{p}proj_expr`, `{p}bool_cmp_expr`) and
//! aggregate-only `SELECT` / `HAVING` / `ORDER BY` rule emitters (`{p}agg_*`).

use std::fmt::Write as _;

use crate::schema::{ColumnSchema, TableSchema};

use crate::backend::SqlDialectKind;

use super::super::numeric_exprs::{
    column_homonym_key, partition_columns_by_homonym, SelectExprColumnPartition,
};
use super::ScopedColumnTyping;

/// Extend `base` cross-table typing with coalesced `USING (...)` column terminals `(col_key, term_name)`,
/// returning `(extended_typing, non_postgres_bool_term_names, text_term_names)`.
pub(super) fn extend_typing_with_using_terms<'a>(
    base: &ScopedColumnTyping,
    partition: &SelectExprColumnPartition,
    involved_schemas: &[&TableSchema],
    using_cols: &[(&str, &'a str)],
    dialect: SqlDialectKind,
) -> (ScopedColumnTyping, Vec<&'a str>, Vec<&'a str>) {
    let (mut ex_num, mut ex_non, mut ex_text, mut ex_bool, mut non_bool, mut text_terms) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    for &(col_key, term_name) in using_cols {
        if matches!(partition, SelectExprColumnPartition::AllUntyped) {
            ex_non.push(term_name);
            ex_text.push(term_name);
            non_bool.push(term_name);
            text_terms.push(term_name);
            continue;
        }
        let matching: Vec<&ColumnSchema> = involved_schemas
            .iter()
            .flat_map(|sc| sc.columns.iter())
            .filter(|c| column_homonym_key(c.name.trim(), dialect) == col_key)
            .collect();
        let sets = partition_columns_by_homonym(matching, dialect);
        if !sets.strictly_numeric.is_empty() {
            ex_num.push(term_name);
            non_bool.push(term_name);
        } else if !sets.strictly_boolean.is_empty() {
            ex_bool.push(term_name);
        } else {
            ex_non.push(term_name);
            non_bool.push(term_name);
            if !sets.strictly_text.is_empty() {
                ex_text.push(term_name);
                text_terms.push(term_name);
            }
        }
    }
    (
        base.with_extra_terms(&ex_num, &ex_non, &ex_text, &ex_bool),
        non_bool,
        text_terms,
    )
}

pub(in crate::grammar_trie::lark) fn emit_agg_expr_rules(
    out: &mut String,
    p: &str,
    scalar: &str,
    typing: &ScopedColumnTyping,
) {
    super::super::scalar_args::emit_aggregate_args(out, p, scalar, typing.strict_pg_operands);
    let count_inner_nt = format!("{scalar}expr");
    let sqlite_aggregates = if typing.sqlite_functions {
        format!(" | sqlite_binary_open ( {p}d1_agg_inner \",\" {p}agg_arg | {p}agg_arg \",\" {p}d1_agg_inner ) \")\" | sqlite_total_open K_DISTINCT? {scalar}expr \")\" | sqlite_group_concat_open ( K_DISTINCT {scalar}expr | {scalar}expr ( \",\" {scalar}expr )? ) \")\"")
    } else {
        String::new()
    };
    let (agg_inner_nt, wrapper, precision) = if typing.strict_pg_operands {
        let _ = writeln!(out, "{p}agg_measure: count_open ( \"*\" | K_DISTINCT? {scalar}expr ) \")\" | agg_open K_DISTINCT? {scalar}non_bool_val \")\" | \"(\" {p}agg_measure \")\" | CAST_OPEN {p}d1_agg_inner K_AS PG_NON_BOOL_CAST \")\" | NUM_FUNC1_OPEN {p}d1_agg_measure \")\" | ROUND_OPEN {p}d1_agg_measure ( \",\" {scalar}arg1_num )? \")\" | K_CASE WHEN_HEAD {p}agg_having_expr K_THEN {p}agg_case_val ( K_WHEN {p}agg_having_expr K_THEN {p}agg_case_val )* ( K_ELSE {p}agg_case_val )? K_END");
        let _ = writeln!(out, "{p}agg_case_val: ( \"-\" | \"+\" )? {p}agg_case_atom ( ( \"+\" | \"-\" | \"*\" | \"/\" | \"%\" ) ( \"-\" | \"+\" )? {p}agg_case_atom )*\n{p}agg_case_atom: pg_non_bool_literal | {p}agg_measure | \"(\" {p}agg_case_val \")\"");
        (
            format!("{scalar}non_bool_val"),
            format!("{p}d1_agg_measure"),
            format!("{scalar}arg1_num"),
        )
    } else {
        (
            count_inner_nt.clone(),
            format!("{p}d1_agg_inner"),
            format!("{p}d1_agg_arg"),
        )
    };
    let _ = writeln!(
        out,
        concat!(
            "{p}agg_call\t: count_open ( \"*\" | K_DISTINCT? {cnt_nt} ) \")\"\n",
            "            \t| agg_open K_DISTINCT? {agg_nt} \")\"{sqlite_aggregates}\n",
            "            \t| NUM_FUNC1_OPEN {wrapper} \")\"\n",
            "            \t| ROUND_OPEN {wrapper} ( \",\" {precision} )? \")\"\n",
            "            \t| NULLIF_OPEN ( {p}d1_agg_inner \",\" {p}d1_agg_arg | literal_value \",\" {p}d1_agg_inner ) \")\"\n",
            "            \t| coalesce_open ( {p}d1_agg_inner ( \",\" {p}d1_agg_arg )+ | literal_value \",\" {p}d1_agg_inner ( \",\" {p}d1_agg_arg )* ) \")\"\n",
            "{p}agg_atom\t: {p}agg_call\n",
            "            \t| \"(\" {p}agg_inner \")\"\n",
            "            \t| CAST_OPEN {p}d1_agg_inner K_AS type_name \")\"\n",
            "            \t| K_CASE WHEN_HEAD {p}agg_having_expr K_THEN {p}agg_case_result ( K_WHEN {p}agg_having_expr K_THEN {p}agg_case_result )* ( K_ELSE {p}agg_case_result )? K_END\n",
            "{p}agg_ord_expr\t: ( \"-\" | \"+\" )? {p}agg_atom ( ( \"*\" | \"/\" | \"%\" | \"+\" | \"-\" ) {p}agg_arg )* IS_PRED?\n",
            "{p}agg_proj_expr\t: ( \"-\" | \"+\" )? {p}agg_atom ( ( \"*\" | \"/\" | \"%\" | \"+\" | \"-\" ) {p}agg_arg )* ( cmp_op {p}agg_arg | IS_PRED )?\n",
            "{p}agg_inner\t: {p}agg_proj_expr\n",
            "            \t| ( \"-\" | \"+\" )? NUMERIC_LITERAL ( \"*\" | \"/\" | \"%\" | \"+\" | \"-\" ) {p}agg_atom ( ( \"*\" | \"/\" | \"%\" | \"+\" | \"-\" ) {p}agg_arg )*\n",
            "{p}agg_case_result: {p}agg_arg ( cmp_op {p}agg_arg | IS_PRED )?\n",
            "{p}agg_arg\t: ( \"-\" | \"+\" )? {p}agg_arg_atom ( ( \"*\" | \"/\" | \"%\" | \"+\" | \"-\" ) {p}agg_arg_atom )*\n",
            "{p}agg_arg_atom\t: literal_value | {p}agg_atom | {scalar}query_scalar | \"(\" {p}agg_arg \")\" | CAST_OPEN {p}d1_agg_arg K_AS type_name \")\"\n",
            "{p}agg_having_cmp\t: K_NOT? {p}agg_arg ( cmp_op {p}agg_arg | IS_PRED | BETWEEN_OP {p}agg_arg K_AND {p}agg_arg | IN_OP ( subquery_stmt | {p}agg_arg ( \",\" {p}agg_arg )* ) \")\" )?\n",
            "{p}agg_having_and\t: {p}agg_having_cmp ( K_AND {p}agg_having_cmp {p}agg_ha_t2 )?\n",
            "{p}agg_ha_t2\t: ( K_AND {p}agg_having_cmp ( K_AND {p}agg_having_cmp )? )?\n",
            "{p}agg_having_expr\t: {p}agg_having_and ( K_OR {p}agg_having_and ( K_OR {p}agg_having_and )? )?\n",
            "{p}agg_res_col\t: {p}agg_proj_expr col_alias_opt\n",
            "{p}agg_ordering_term\t: {p}agg_ord_expr ( K_ASC | K_DESC )?"
        ),
        p = p,
        scalar = scalar,
        cnt_nt = count_inner_nt,
        sqlite_aggregates = sqlite_aggregates, agg_nt = agg_inner_nt, wrapper = wrapper, precision = precision,
    );
}

/// Emit paired `{p}` (aggregate-capable) and `{p_sc}` (scalar-only) expression families plus
/// `{p}agg_*`, `{p}res_col`, `{p_sc}res_col`, `{p}having_expr`, and `{p}ordering_term` rules.
pub(super) fn emit_full_scoped_select_exprs(
    out: &mut String,
    p: &str,
    p_sc: &str,
    typing: &ScopedColumnTyping,
    wildcard_qual: &str,
    correlated: bool,
) {
    emit_expr_family(out, p, typing, true, true, correlated);
    emit_expr_family(out, p_sc, typing, true, false, correlated);
    emit_agg_expr_rules(out, p, p_sc, typing);
    let _ = writeln!(
        out,
        concat!(
            "{p}res_col\t: \"*\" | {wq} | ( {p}proj_expr | {p_sc}window ) col_alias_opt\n",
            "{p_sc}res_col\t: \"*\" | {wq} | {p_sc}select_value col_alias_opt\n",
            "{p}having_expr\t: {p}expr\n",
            "{p}ordering_term\t: {p}ord_expr ( K_ASC | K_DESC )?\n",
            "{p_sc}ordering_term\t: {p_sc}ord_expr ( K_ASC | K_DESC )?"
        ),
        p = p,
        p_sc = p_sc,
        wq = wildcard_qual,
    );
}

pub(in crate::grammar_trie::lark) fn emit_window(
    out: &mut String,
    prefix: &str,
    expr: &str,
    measure: &str,
    order: &str,
) {
    let _ = writeln!(out, "{prefix}window: ranking_call K_OVER {prefix}win_rank_order \")\" | {prefix}win_call K_OVER ( {prefix}win_rank_order | {prefix}win_part )? \")\"\n{prefix}win_rank_order: ORDER_HEAD K_BY {prefix}win_order | {prefix}win_part K_ORDER K_BY {prefix}win_order\n{prefix}win_part: PARTITION_HEAD K_BY {expr} ( \",\" {expr} )*\n{prefix}win_order: {prefix}win_key ( \",\" {prefix}win_key )*\n{prefix}win_key: {order} ( K_ASC | K_DESC )?\n{prefix}win_call: count_open ( \"*\" | {expr} ) \")\" | agg_open {measure} \")\" | LAG_LEAD_OPEN {expr} ( \",\" WINDOW_OFFSET ( \",\" {expr} )? )? \")\"");
}

pub(in crate::grammar_trie::lark) fn emit_scoped_expr_family(
    out: &mut String,
    p: &str,
    typing: &ScopedColumnTyping,
    include_proj: bool,
    allow_agg: bool,
) {
    emit_expr_family(out, p, typing, include_proj, allow_agg, false);
}

pub(in crate::grammar_trie::lark) fn emit_expr_family(
    out: &mut String,
    p: &str,
    typing: &ScopedColumnTyping,
    include_proj: bool,
    allow_agg: bool,
    correlated: bool,
) {
    super::super::scalar_args::emit_scalar_args(out, p, typing, allow_agg, include_proj);
    let has_num = typing.num_col_ref_rhs.is_some();
    let has_non_num = typing.non_num_col_ref_rhs.is_some();
    let has_bool = typing.bool_col_ref_rhs.is_some();
    let has_arith_col = has_num || has_non_num;
    let strict = typing.strict_pg_operands;
    let measure = if strict {
        format!("{p}non_bool_val")
    } else {
        format!("{p}expr")
    };
    let numeric = format!("{p}arg1_num");
    let temporal = if strict {
        format!("{p}temporal_val")
    } else {
        format!("{p}expr")
    };
    let date_arg = if strict { "date" } else { "value" };
    let json_arg = if strict { "num" } else { "value" };
    let mut date_funcs = if include_proj {
        format!(" | temporal_prefix {p}arg1_{date_arg} temporal_end | json_open {p}arg1_{json_arg} \",\" json_key \")\"")
    } else {
        String::new()
    };
    if typing.sqlite_functions {
        let _ = write!(date_funcs, " | sqlite_binary_open {p}arg1_value \",\" {p}arg1_value \")\" | sqlite_iif_open {p}arg1_value \",\" {p}arg1_value \",\" {p}arg1_value \")\"");
        if allow_agg {
            let _ = write!(date_funcs, " | sqlite_total_open K_DISTINCT? {p}sc_expr \")\" | sqlite_group_concat_open ( K_DISTINCT {p}sc_expr | {p}sc_expr ( \",\" {p}sc_expr )? ) \")\"");
        }
    }
    if strict {
        let columns = if has_arith_col {
            format!(" | {p}col_ref")
        } else {
            String::new()
        };
        let dates = if has_non_num {
            format!(" | {p}non_num_col_ref")
        } else {
            String::new()
        };
        let strings = format!(" | {p}str_func_call | LENGTH_OPEN {p}arg1_text \")\"");
        let aggregate = if allow_agg {
            format!(" | count_open ( \"*\" | K_DISTINCT? {p}sc_expr ) \")\" | agg_open K_DISTINCT? {p}sc_non_bool_val \")\"")
        } else {
            String::new()
        };
        let _ = writeln!(out, "{p}non_bool_val: ( \"+\" | \"-\" )? {p}non_bool_atom ( ( \"+\" | \"-\" | \"*\" | \"/\" | \"%\" | \"||\" ) {p}non_bool_atom )*");
        let _ = writeln!(out, "{p}non_bool_atom: pg_non_bool_literal{columns}{strings}{aggregate} | \"(\" {measure} \")\" | CAST_OPEN {p}arg1_value K_AS PG_NON_BOOL_CAST \")\" | {p}non_bool_case | NUM_FUNC1_OPEN {p}arg1_num \")\" | ROUND_OPEN {p}arg1_num ( \",\" {p}arg1_num )? \")\" | NULLIF_OPEN {p}arg1_num \",\" {p}arg1_num \")\" | coalesce_open {p}arg1_num ( \",\" {p}arg1_num )+ \")\"{date_funcs}");
        let _ = writeln!(out, "{p}temporal_val: pg_temporal_literal{dates} | \"(\" {temporal} \")\" | {p}temporal_case | CAST_OPEN {p}arg1_value K_AS PG_TEMPORAL_CAST \")\" | temporal_prefix {p}arg1_{date_arg} temporal_end");
        for (case, value) in [("non_bool_case", &measure), ("temporal_case", &temporal)] {
            let _ = writeln!(out, "{p}{case}: K_CASE ( WHEN_HEAD {p}expr | {p}expr K_WHEN {p}expr ) K_THEN {value} ( K_WHEN {p}expr K_THEN {value} )* ( K_ELSE {value} )? K_END");
        }
    }
    if include_proj && !allow_agg {
        let _ = writeln!(out, "{p}select_value: {p}proj_expr | {p}window");
        emit_window(
            out,
            p,
            &format!("{p}expr"),
            &measure,
            &format!("{p}ord_expr"),
        );
    }
    let len_branch = format!("\n                | LENGTH_OPEN {p}arg1_text \")\"");

    if allow_agg {
        let agg_arg_nt = if strict {
            format!("{p}sc_non_bool_val")
        } else {
            format!("{p}sc_expr")
        };
        let _ = writeln!(
            out,
            concat!(
                "{p}function_call\t: count_open ( \"*\" | K_DISTINCT? {p}sc_expr ) \")\"\n",
                "                | agg_open K_DISTINCT? {agg_nt} \")\"\n",
                "                | NUM_FUNC1_OPEN {numeric} \")\"{len_b}\n",
                "                | ROUND_OPEN {numeric} ( \",\" {numeric} )? \")\"\n",
                "                | NULLIF_OPEN {p}arg1_value \",\" {p}arg1_value \")\"\n",
                "                | coalesce_open {p}arg1_value ( \",\" {p}arg1_value )+ \")\"{date_funcs}"
            ),
            p = p,
            agg_nt = agg_arg_nt,
            date_funcs = date_funcs,
            len_b = len_branch,
            numeric = numeric,
        );
    } else {
        let _ = writeln!(
            out,
            concat!(
                "{p}function_call\t: NUM_FUNC1_OPEN {numeric} \")\"{len_b}\n",
                "                | ROUND_OPEN {numeric} ( \",\" {numeric} )? \")\"\n",
                "                | NULLIF_OPEN {p}arg1_value \",\" {p}arg1_value \")\"\n",
                "                | coalesce_open {p}arg1_value ( \",\" {p}arg1_value )+ \")\"{date_funcs}"
            ),
            p = p,
            date_funcs = date_funcs,
            len_b = len_branch,
            numeric = numeric,
        );
    }

    let arith_col_piece = if has_arith_col {
        format!(" | {p}col_ref")
    } else {
        String::new()
    };
    let str_func_piece = format!(" | {p}str_func_call");

    // Strict subqueries use the discovered physical names. The analytical scope also
    // permits one level of correlation through aliases, always with a single scalar column.
    let (scalar_query, exists_query) = if correlated && p.starts_with("anal_") {
        (
            "subquery_stmt | anal_inner_scalar | anal_cte_scalar",
            "exists_subquery_stmt | anal_inner_exists",
        )
    } else if correlated {
        ("subquery_stmt | anal_inner_scalar", "exists_subquery_stmt | anal_inner_exists")
    } else {
        ("subquery_stmt", "exists_subquery_stmt")
    };
    let _ = writeln!(out, "{p}query_scalar : \"(\" ( {scalar_query} ) \")\"\n{p}query_atom : {p}query_scalar | EXISTS_OPEN ( {exists_query} ) \")\"");
    let max_and = if correlated { 15 } else { 6 };
    for index in 1..max_and {
        let next = index + 1;
        let _ = writeln!(out, "{p}and_t{index} : ( K_AND {p}not_expr {p}and_t{next} )?");
    }
    let _ = writeln!(out, "{p}and_t{max_and} : ( K_AND {p}not_expr )?");
    let _ = writeln!(
        out,
        concat!(
            "{p}expr : {p}or_expr\n",
            "{p}or_expr : {p}and_expr {p}or_t1\n",
            "{p}or_t1 : ( K_OR {p}and_expr {p}or_t2 )?\n",
            "{p}or_t2 : ( K_OR {p}and_expr ( K_OR {p}and_expr )? )?\n",
            "{p}and_expr : {p}not_expr {p}and_t1\n",
            "{p}not_expr : K_NOT? {p}cmp_expr\n",
            "{p}non_str_expr : {p}non_str_or\n",
            "{p}non_str_or : {p}non_str_and {p}or_t1\n",
            "{p}non_str_and : {p}non_str_not {p}and_t1\n",
            "{p}non_str_not : K_NOT {p}cmp_expr | {p}non_str_cmp\n",
            "{p}gen_cmp_tail : cmp_op {p}add_expr | IS_PRED | LIKE_OP {p}add_expr ( K_ESCAPE {p}add_expr )? | BETWEEN_OP {p}add_expr K_AND {p}add_expr | IN_OP ( {subquery} | {p}expr ( \",\" {p}expr )* ) \")\"\n",
            "{p}num_cmp_tail : cmp_op {p}non_str_add | IS_PRED | BETWEEN_OP {p}non_str_add K_AND {p}non_str_add | IN_OP ( {subquery} | {p}non_str_expr ( \",\" {p}non_str_expr )* ) \")\"\n",
            "{p}str_cmp_tail : cmp_op {p}non_num_add | IS_PRED | LIKE_OP {p}add_expr ( K_ESCAPE {p}add_expr )? | BETWEEN_OP {p}non_num_add K_AND {p}non_num_add | IN_OP ( {subquery} | {p}expr ( \",\" {p}expr )* ) \")\"\n",
            "{p}arith_op_expr : ( \"-\" | \"+\" ) {p}arith_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )* ( ( \"+\" | \"-\" ) {p}arith_mul )*\n",
            "              | {p}arith_atom ( \"*\" | \"/\" | \"%\" ) {p}arith_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )* ( ( \"+\" | \"-\" ) {p}arith_mul )*\n",
            "              | {p}arith_atom ( \"+\" | \"-\" ) {p}arith_mul ( ( \"+\" | \"-\" ) {p}arith_mul )*\n",
            "{p}arith_mul : {p}arith_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )*\n",
            "{p}case_expr : K_CASE ( WHEN_HEAD {p}expr K_THEN {p}expr | {p}expr K_WHEN {p}expr K_THEN {p}expr ) ( K_WHEN {p}expr K_THEN {p}expr )* ( K_ELSE {p}expr )? K_END\n",
            "{p}arith_atom : non_str_literal | {p}function_call{col_piece} | \"(\" {p}expr \")\" | CAST_OPEN {p}arg1_value K_AS type_name \")\" | {p}query_atom | {p}case_expr\n",
            "{p}non_col_other_atom : non_str_literal | {p}function_call | \"(\" {p}expr \")\" | CAST_OPEN {p}arg1_value K_AS type_name \")\" | {p}query_atom | {p}case_expr\n",
            "{p}gen_non_str : {p}arith_op_expr | {p}other_atom\n",
            "{p}concat_lhs : {p}arith_op_expr | {p}atom_expr\n",
            "{p}concat_t4 : ( \"||\" {p}concat_lhs )?\n",
            "{p}concat_t3 : ( \"||\" {p}concat_lhs {p}concat_t4 )?\n",
            "{p}concat_t2 : ( \"||\" {p}concat_lhs {p}concat_t3 )?\n",
            "{p}concat_t1 : ( \"||\" {p}concat_lhs {p}concat_t2 )?\n",
            "{p}concat_expr : {p}concat_lhs \"||\" {p}concat_lhs {p}concat_t1\n",
            "{p}str_val_expr : STRING_LITERAL{str_piece} | {p}concat_expr\n",
            "{p}non_num_add : {p}str_val_expr | {p}gen_non_str\n",
            "{p}atom_expr : literal_value | {p}function_call{str_piece}{col_piece} | \"(\" {p}expr \")\" | CAST_OPEN {p}arg1_value K_AS type_name \")\" | {p}query_atom | {p}case_expr"
        ),
        p = p,
        col_piece = arith_col_piece,
        subquery = scalar_query,
        str_piece = str_func_piece,
    );

    if include_proj {
        let _ = writeln!(
            out,
            concat!(
                "{p}proj_expr\t: {p}proj_or_expr\n",
                "{p}proj_or_expr\t: {p}proj_and_expr {p}or_t1\n",
                "{p}proj_and_expr\t: {p}proj_not_expr {p}and_t1\n",
                "{p}proj_not_expr\t: K_NOT? {p}proj_cmp_expr\n",
                "{p}proj_op_add\t: ( \"-\" | \"+\" ) {p}proj_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )* ( ( \"+\" | \"-\" ) {p}arith_mul )* {p}concat_t1\n",
                "                | {p}proj_atom ( \"*\" | \"/\" | \"%\" ) {p}arith_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )* ( ( \"+\" | \"-\" ) {p}arith_mul )* {p}concat_t1\n",
                "                | {p}proj_atom ( \"+\" | \"-\" ) {p}arith_mul ( ( \"+\" | \"-\" ) {p}arith_mul )* {p}concat_t1\n",
                "                | {p}proj_atom \"||\" {p}concat_lhs {p}concat_t1\n",
                "{p}proj_gen_add\t: {p}proj_op_add | {p}proj_other_atom\n",
                "{p}proj_non_col_atom : {p}function_call{str_piece} | \"(\" {p}proj_expr \")\" | CAST_OPEN {p}arg1_value K_AS type_name \")\" | {p}query_atom | {p}case_expr"
            ),
            p = p,
            str_piece = str_func_piece,
        );
    }

    if let Some(ref num) = typing.num_col_ref_rhs {
        let _ = writeln!(out, "{p}num_col_ref : {num}");
    }
    if let Some(ref non_num) = typing.non_num_col_ref_rhs {
        let _ = writeln!(out, "{p}non_num_col_ref : {non_num}");
    }
    if let Some(text) = &typing.text_col_ref_rhs {
        let _ = writeln!(out, "{p}text_col_ref : {text}");
    }
    let _ = writeln!(out, "{p}str_func_call: STR_FUNC1_OPEN {p}arg1_text \")\" | SUBSTR_OPEN {p}arg1_text \",\" {p}arg1_num ( \",\" {p}arg1_num )? \")\" | REPLACE_OPEN {p}arg1_text \",\" {p}arg1_text \",\" {p}arg1_text \")\"");
    if let Some(ref b) = typing.bool_col_ref_rhs {
        let _ = writeln!(
            out,
            concat!(
                "{p}bool_col_ref : {b}\n",
                "{p}bool_rhs : K_TRUE | K_FALSE | K_NULL | {p}bool_col_ref | \"(\" {p}bool_rhs \")\" | CAST_OPEN {p}arg1_value K_AS \"BOOLEAN\"i \")\"\n",
                "{p}bool_cmp_tail : ( \"=\" | \"!=\" | \"<>\" ) {p}bool_rhs | IS_PRED | IN_OP ( subquery_stmt | {p}bool_rhs ( \",\" {p}bool_rhs )* ) \")\"\n",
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

    let ord_rhs = if has_bool {
        format!("( {p}bool_col_ref | {p}add_expr ) IS_PRED?")
    } else {
        format!("{p}add_expr IS_PRED?")
    };
    let _ = writeln!(
        out,
        concat!(
            "{p}other_atom : {other}\n",
            "{p}non_str_add : {ns_add}\n",
            "{p}add_expr : {add}\n",
            "{p}ord_expr : {ord}\n",
            "{p}cmp_expr : {cmp}\n",
            "{p}non_str_cmp : {ns_cmp}"
        ),
        p = p,
        other = other_atom_rhs,
        ns_add = non_str_add_rhs,
        add = add_expr_rhs,
        ord = ord_rhs,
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
