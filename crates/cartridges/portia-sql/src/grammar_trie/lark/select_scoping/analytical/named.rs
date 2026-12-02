//! A catalog spelling used as a correlation name denotes the declared source.
//! Keep its column type, declaration and wildcard fence in the same production.
use super::super::mealy_heads::{emit_single_head_mealy_select, emit_wildcard_gated_mealy_select};
use super::CompiledReadRelationSpec;
use std::fmt::Write;

pub(super) fn emit(
    out: &mut String,
    relations: &[CompiledReadRelationSpec],
    with_bodies: &mut Vec<String>,
) {
    let mut aliases = Vec::new();
    let any_allowed = relations.iter().any(|source| source.allowed_single);
    for (i, alias) in relations.iter().enumerate() {
        let table = &alias.tbl_term_name;
        let p = format!("named_{i}");
        let _ = writeln!(out, "NAMED_CTE_{i}: CTE_NAME & {table}\nNAMED_IMPLICIT_{i}: /[ \\n]/ {table}\n{p}_decl: K_AS {table} | NAMED_IMPLICIT_{i}");
        let _ = writeln!(out, "{p}_cte_field: {table} \".\" any_name\n{p}_cte_item: {p}_cte_field col_alias_opt | {table} \".\" \"*\"");
        let _ = writeln!(out, "{p}_cte_head: K_SELECT SELECT_MODIFIER? {p}_cte_item ( \",\" {p}_cte_item ){{0,11}} K_FROM");
        let _ = writeln!(out, "{p}_cte_where: K_WHERE {p}_cte_field ( cmp_op literal_value | IS_PRED )\n{p}_cte_end: ( K_ORDER K_BY {p}_cte_field SORT_DIR? )? limit_tail?");
        let _ = writeln!(out, "{p}_declares: NAMED_CTE_{i} anal_first_cte_body ( \",\" anal_cte ){{0,2}} | anal_first_cte \",\" ( NAMED_CTE_{i} anal_cte_body ( \",\" anal_cte )? | anal_cte \",\" NAMED_CTE_{i} anal_cte_body )");
        with_bodies.push(format!(
            "{p}_declares {p}_cte_head NAMED_CTE_{i} {p}_cte_where? {p}_cte_end"
        ));
        for (j, source) in relations
            .iter()
            .enumerate()
            .filter(|(_, rel)| !any_allowed || rel.allowed_single)
        {
            let scope = format!("{p}_src_{j}");
            let actual = &source.tbl_term_name;
            let mut columns: Vec<_> = [
                &source.num_term_name,
                &source.non_num_term_name,
                &source.bool_term_name,
            ]
            .into_iter()
            .filter_map(Option::as_ref)
            .cloned()
            .collect();
            if columns.is_empty() {
                columns.push("any_name".into());
            }
            // The field and all source continuations share the same declaration.
            // Use the ordinary projection states to decide when GROUP BY is required.
            let _ = writeln!(out, "{scope}_field: {table} \".\" ( {} )", columns.join(" | "));
            let mut scalars = vec![format!("{scope}_field")];
            let mut aggregates = vec![format!("count_open K_DISTINCT? {scope}_field \")\"")];
            if let Some(col) = &source.num_term_name {
                let _ = writeln!(out, "{scope}_numeric: {table} \".\" {col} | NUM_FUNC1_OPEN {table} \".\" {col} \")\"");
                scalars.push(format!("{scope}_numeric ( arg_arith_op ( {scope}_numeric | ADD_OP? NUMERIC_LITERAL ) )*"));
                aggregates.push(format!("agg_open K_DISTINCT? {table} \".\" {col} \")\""));
            }
            if let Some(col) = &source.text_term_name {
                scalars.push(format!("STR_FUNC1_OPEN {table} \".\" {col} \")\""));
            }
            let _ = writeln!(out, "{scope}_value: {}\n{scope}_agg_value: {}", scalars.join(" | "), aggregates.join(" | "));
            let _ = writeln!(out, "{scope}_scalar: {scope}_value col_alias_opt\n{scope}_agg: {scope}_agg_value col_alias_opt");
            let wildcard = format!("{table} \".\" \"*\"");
            let scalar = format!("{scope}_item");
            let aggregate = format!("{scope}_agg");
            let any = format!("{scope}_any");
            let _ = writeln!(out, "{scalar}: {scope}_scalar | {wildcard}\n{any}: {scalar} | {aggregate}");
            let _ = writeln!(out, "{scope}_from: K_FROM {actual} {p}_decl\n{scope}_where: K_WHERE {scope}_value ( cmp_op literal_value | IS_PRED )\n{scope}_group: K_GROUP K_BY {scope}_field ( \",\" {scope}_field ){{0,4}}\n{scope}_end: ( K_ORDER K_BY {scope}_field SORT_DIR? )? limit_tail?");
            let ordinary = format!("{scope}_ordinary_from");
            let grouped = format!("{scope}_grouped_from");
            let _ = writeln!(out, "{ordinary}: {scope}_from {scope}_where? {scope}_group? {scope}_end\n{grouped}: {scope}_from {scope}_where? {scope}_group {scope}_end");
            let prefix = format!("{scope}_");
            if source.unscoped_wildcard_seen {
                let filtered = format!("{scope}_wild_from");
                let _ = writeln!(out, "{filtered}: {scope}_from {scope}_where {scope}_group? {scope}_end");
                emit_wildcard_gated_mealy_select(out, &scope, &prefix, &format!("{scope}_scalar"), &wildcard,
                    &aggregate, &any, &ordinary, &filtered, &ordinary, &grouped);
            } else {
                emit_single_head_mealy_select(out, &scope, &prefix, &scalar, &aggregate,
                    &any, &ordinary, &ordinary, &grouped);
            }
            aliases.push(scope);
        }
    }
    let _ = writeln!(out, "catalog_named_alias_stmt: {}", aliases.join(" | "));
}
