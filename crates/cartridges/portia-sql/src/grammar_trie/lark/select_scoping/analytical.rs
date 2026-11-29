//! Schema-bound SELECTs with lexical table aliases and up to three CTE definitions.

use std::fmt::Write as _;

use super::super::numeric_exprs::emit_subquery_comparison;
use super::expr_family::{emit_full_scoped_select_exprs, emit_scoped_expr_family};
use super::mealy_heads::{emit_single_head_mealy_select, emit_wildcard_gated_mealy_select};
use super::{CompiledReadRelationSpec, ScopedColumnTyping, TableSchema};

pub(super) fn emit_analytical_select(
    out: &mut String,
    relations: &[CompiledReadRelationSpec],
    schemas: &[&TableSchema],
    has_catalog_columns: bool,
) {
    for (family, scalar, column) in [
        ("anal_", "anal_sc_", "anal_col"),
        ("physical_", "physical_sc_", "physical_col"),
    ] {
        let typing = ScopedColumnTyping {
            non_num_col_ref_rhs: Some(column.into()),
            text_col_ref_rhs: Some(column.into()),
            ..Default::default()
        };
        emit_full_scoped_select_exprs(
            out, family, scalar, &typing, "any_name \".\" \"*\"",
            has_catalog_columns.then_some("anal_inner_test"),
        );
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
        "anal_alias: K_AS IDENTIFIER | IMPLICIT_ALIAS\n",
        "anal_base_rel: table_name anal_alias?\n",
        "anal_body_rel: (table_name | IDENTIFIER) anal_alias?\n",
        "anal_def_scalar: anal_col | ( anal_sc_select_value | literal_value ) K_AS any_name\n",
        "anal_def_aggregate: anal_agg_proj_expr K_AS any_name\n",
        "physical_group_key: physical_sc_proj_expr | any_name\n",
        "output_name: any_name ( \".\" column_name )?\n",
        "physical_order_key: output_ord_expr ( K_ASC | K_DESC )?\n",
    ));
    if has_catalog_columns {
        out.push_str(concat!(
            "anal_inner_test: EXISTS_OPEN anal_inner_exists \")\" | physical_col IN_OP \"(\" anal_inner_scalar \")\"\n",
            "anal_inner_head: K_SELECT ( K_DISTINCT | K_ALL )?\n",
            "anal_inner_scalar: anal_inner_head anal_inner_value anal_inner_from\n",
            "anal_inner_exists: anal_inner_head anal_inner_item ( \",\" anal_inner_item ){0,5} anal_inner_from\n",
            "anal_inner_item: anal_inner_value | \"*\" | any_name \".\" \"*\"\n",
            "anal_inner_from: K_FROM anal_inner_source ( K_WHERE anal_inner_pred )?\n",
            "anal_inner_source: anal_base_rel | anal_inner_source JOIN_OP anal_base_rel ( K_ON anal_inner_pred | anal_using )\n",
            "anal_inner_pred: K_NOT? anal_inner_cmp ( ( K_AND | K_OR ) K_NOT? anal_inner_cmp )*\n",
        ));
        emit_subquery_comparison(out, "anal_inner_cmp", "", "anal_inner_value", "anal_inner_value");
    }
    let keywords = sqlparser::keywords::RESERVED_FOR_TABLE_ALIAS
        .iter()
        .map(|keyword| format!("{keyword:?}"))
        .collect::<Vec<_>>()
        .join("|");
    let _ = writeln!(
        out,
        "IMPLICIT_ALIAS: /[ \\n]+/ (IDENTIFIER & ~/(?i-u:{keywords})/)"
    );
    let wildcard_seen = relations.iter().any(|rel| rel.unscoped_wildcard_seen);
    if wildcard_seen {
        let seen_names = relations
            .iter()
            .filter(|rel| rel.unscoped_wildcard_seen)
            .map(|rel| schemas[rel.schema_idx].table_name.as_str())
            .filter(|name| !name.is_empty() && name.bytes().all(|ch| ch.is_ascii_alphanumeric() || ch == b'_'))
            .collect::<Vec<_>>();
        out.push_str("ANAL_UNSEEN_NAME: IDENTIFIER");
        if !seen_names.is_empty() {
            let _ = write!(out, " & ~/(?i-u:{})/", seen_names.join("|"));
        }
        out.push('\n');
    }
    for (scope, relation) in [
        ("base", "anal_base_rel"),
        ("body", "anal_body_rel"),
        ("first", "anal_base_rel"),
        ("def", "anal_body_rel"),
    ] {
        let prefix = format!("anal_{scope}_");
        let family = if scope == "base" { "physical" } else { "anal" };
        let predicate = format!("{family}_sc_expr");
        let using = if has_catalog_columns { " | anal_using" } else { "" };
        let joined = format!("{relation} ( K_ON {predicate}{using} )");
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
        let _ = writeln!(
            out,
            "{prefix}joins: {joined} | {prefix}joins JOIN_OP {joined}"
        );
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
        if matches!(scope, "base" | "body") && wildcard_seen {
            let mut unseen = relations
                .iter()
                .filter(|rel| !rel.unscoped_wildcard_seen)
                .map(|rel| rel.tbl_term_name.as_str())
                .collect::<Vec<_>>();
            if scope == "body" {
                unseen.push("ANAL_UNSEEN_NAME");
            }
            let _ = write!(out, "{prefix}wild_from: K_FROM {relation} ( JOIN_OP {prefix}joins ({post_join})? | {filter} ({group})? {prefix}end | {group} {prefix}end )");
            if !unseen.is_empty() {
                let _ = write!(
                    out,
                    " | K_FROM ({}) anal_alias? {prefix}tail",
                    unseen.join(" | ")
                );
            }
            out.push('\n');
            emit_wildcard_gated_mealy_select(
                out,
                &format!("{prefix}stmt"),
                &prefix,
                &format!("{family}_sc_select_value col_alias_opt"),
                "( \"*\" | any_name \".\" \"*\" )",
                aggregate,
                mixed,
                &format!("{prefix}any"),
                &format!("{prefix}wild_from"),
                &format!("{prefix}any"),
                &format!("{prefix}grouped"),
            );
            continue;
        }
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
