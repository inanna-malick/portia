//! A catalog spelling used as a correlation name denotes the declared source.
//! Keep its column type, declaration and wildcard fence in the same production.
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
            let _ = writeln!(
                out,
                "{scope}_field: {table} \".\" ( {} )",
                columns.join(" | ")
            );
            let _ = write!(
                out,
                "{scope}_value: {scope}_field | count_open K_DISTINCT? {scope}_field \")\""
            );
            if let Some(col) = &source.num_term_name {
                let _ = write!(out, " | NUM_FUNC1_OPEN {table} \".\" {col} \")\" | agg_open K_DISTINCT? {table} \".\" {col} \")\"");
            }
            if let Some(col) = &source.text_term_name {
                let _ = write!(out, " | STR_FUNC1_OPEN {table} \".\" {col} \")\"");
            }
            let _ = writeln!(
                out,
                "\n{scope}_item: {scope}_value col_alias_opt | {table} \".\" \"*\""
            );
            let _ = writeln!(out, "{scope}_where: K_WHERE {scope}_value ( cmp_op literal_value | IS_PRED )\n{scope}_end: ( K_ORDER K_BY {scope}_field SORT_DIR? )? limit_tail?");
            let head = format!("K_SELECT SELECT_MODIFIER? {scope}_item ( \",\" {scope}_item ){{0,11}} K_FROM {actual} {p}_decl");
            if source.unscoped_wildcard_seen {
                let _ = writeln!(out, "{scope}_ordinary: {scope}_value col_alias_opt\n{scope}: {head} {scope}_where {scope}_end | K_SELECT SELECT_MODIFIER? {scope}_ordinary ( \",\" {scope}_ordinary ){{0,11}} K_FROM {actual} {p}_decl {scope}_where? {scope}_end");
            } else {
                let _ = writeln!(out, "{scope}: {head} {scope}_where? {scope}_end");
            }
            aliases.push(scope);
        }
    }
    let _ = writeln!(out, "catalog_named_alias_stmt: {}", aliases.join(" | "));
}
