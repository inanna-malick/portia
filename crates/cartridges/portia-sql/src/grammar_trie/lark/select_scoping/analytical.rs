//! Schema-bound SELECTs with lexical table aliases and up to three CTE definitions.

use std::fmt::Write as _;

use super::expr_family::{emit_full_scoped_select_exprs, emit_scoped_expr_family};
use super::mealy_heads::{emit_bounded_comma_tail, emit_single_head_mealy_select, emit_wildcard_gated_mealy_select};
use super::{CompiledReadRelationSpec, ScopedColumnTyping, SqlDialectKind, TableSchema, MAX_SELECT_PROJECTION_COLS};

/// A bounded projection list containing at least one item with the indicated
/// property. The tail starts at the position of that item, preserving the cap.
fn emit_marked_projection(out: &mut String, prefix: &str, ordinary: &str, marker: &str, any: &str) {
    let tail = format!("{prefix}_tail");
    emit_bounded_comma_tail(out, &tail, any, MAX_SELECT_PROJECTION_COLS - 1);
    for i in 1..MAX_SELECT_PROJECTION_COLS {
        let _ = writeln!(out, "{prefix}_{i}: {marker} {tail}_{i} | {ordinary} \",\" {prefix}_{}", i + 1);
    }
    let _ = writeln!(out, "{prefix}_{MAX_SELECT_PROJECTION_COLS}: {marker}");
}

fn emit_grouped_calculation(out: &mut String, prefix: &str, family: &str, from: &str) {
    let _ = writeln!(out, "{prefix}_value: {family}sc_proj_expr arg_arith_op {family}agg_proj_expr | {family}agg_proj_expr arg_arith_op {family}sc_proj_expr");
    let _ = writeln!(out, "{prefix}_calc: {prefix}_value | NUM_FUNC1_OPEN {prefix}_value \")\" | ROUND_OPEN {prefix}_value ( \",\" {family}sc_arg0_num )? \")\" | CAST_OPEN {prefix}_value K_AS type_name \")\"");
    let _ = writeln!(out, "{prefix}_mark: {prefix}_calc col_alias_opt\n{prefix}_any: {prefix}_mark | {family}res_col\n{prefix}_stmt: K_SELECT ( K_DISTINCT | K_ALL )? {prefix}_proj_1 {from}");
    emit_marked_projection(out, &format!("{prefix}_proj"), &format!("{family}res_col"), &format!("{prefix}_mark"), &format!("{prefix}_any"));
}

pub(super) fn emit_analytical_select(
    out: &mut String,
    relations: &[CompiledReadRelationSpec],
    schemas: &[&TableSchema],
    dialect: SqlDialectKind,
    has_catalog_columns: bool,
    has_join_scope: bool,
) {
    for (family, scalar, column) in [
        ("anal_", "anal_sc_", "anal_col"),
        ("physical_", "physical_sc_", "physical_col"),
    ] {
        let typing = ScopedColumnTyping {
            sqlite_functions: dialect == SqlDialectKind::Sqlite,
            non_num_col_ref_rhs: Some(column.into()),
            text_col_ref_rhs: Some(column.into()),
            ..Default::default()
        };
        emit_full_scoped_select_exprs(
            out,
            family,
            scalar,
            &typing,
            "qualifier_dot \"*\"",
            has_catalog_columns,
        );
    }
    let order_typing = ScopedColumnTyping {
        sqlite_functions: dialect == SqlDialectKind::Sqlite,
        non_num_col_ref_rhs: Some("output_name".into()),
        text_col_ref_rhs: Some("output_name".into()),
        ..Default::default()
    };
    emit_scoped_expr_family(out, "output_", &order_typing, true, true);
    emit_scoped_expr_family(out, "output_sc_", &order_typing, true, false);
    if has_catalog_columns {
        out.push_str(concat!(
            "group_clause: K_GROUP K_BY physical_group_key ( \",\" physical_group_key )* ( K_HAVING physical_expr )?\n",
            "alias_sort: K_ORDER K_BY physical_order_key ( \",\" physical_order_key )* limit_tail?\n",
            "alias_sorted_scalar: K_SELECT ( K_DISTINCT | K_ALL )? alias_scalar_proj_1 K_FROM table_name ( K_WHERE physical_sc_expr )? group_clause? alias_sort\n",
            "alias_sorted_agg: K_SELECT ( K_DISTINCT | K_ALL )? alias_agg_proj_1 K_FROM table_name ( K_WHERE physical_sc_expr )? ( group_clause | K_HAVING physical_agg_having_expr )? alias_sort\n",
            "alias_scalar_mark: physical_sc_select_value OUTPUT_ALIAS\nalias_agg_mark: physical_agg_proj_expr OUTPUT_ALIAS\n",
        ));
        emit_grouped_calculation(out, "group_calc", "physical_", "K_FROM ( anal_base_rel | anal_aliased_rel anal_base_joins ) ( K_WHERE physical_sc_expr )? group_clause anal_base_end");
        let joined = if has_join_scope {
            // The unaliased JOIN family requires qualification for column homonyms,
            // throughout the calculation, ON predicate, grouping and sort keys.
            emit_grouped_calculation(out, "join_group_calc", "jn_", "jn_f_grp_ord");
            " | join_group_calc_stmt"
        } else {
            ""
        };
        let _ = writeln!(out, "catalog_projection_stmt: group_calc_stmt | alias_sorted_scalar | alias_sorted_agg{joined}");
        emit_marked_projection(out, "alias_scalar_proj", "physical_sc_res_col", "alias_scalar_mark", "physical_sc_res_col");
        emit_marked_projection(out, "alias_agg_proj", "physical_agg_res_col", "alias_agg_mark", "physical_agg_res_col");
    }
    let projection = if has_catalog_columns { " | catalog_projection_stmt" } else { "" };
    let _ = writeln!(out, "analytical_select: anal_scalar_row | anal_base_stmt | anal_base_independent | anal_derived_stmt | anal_derived_independent | WITH_HEAD anal_with_body | anal_compound{projection}");
    let _ = writeln!(out, "anal_plain_stmt: anal_base_stmt | anal_base_independent | anal_derived_stmt | anal_derived_independent | select_core{projection}");
    out.push_str(concat!(
        "anal_compound: anal_plain_stmt ( COMPOUND_OP anal_plain_stmt ){1,3}\n",
        "anal_derived_rel: \"(\" (anal_plain_stmt | anal_compound) \")\" anal_alias?\n",
        "anal_scalar_row: K_SELECT anal_scalar_item ( \",\" anal_scalar_item )*\n",
        "anal_scalar_item: scalar_subquery ( arg_arith_op ( scalar_subquery | literal_value ) )* col_alias_opt\n",
        "anal_cte_scalar: K_SELECT ( K_DISTINCT | K_ALL )? ( anal_col | count_open ( \"*\" | K_DISTINCT? anal_col ) \")\" | agg_open K_DISTINCT? anal_col \")\" ) col_alias_opt K_FROM anal_body_rel ( K_WHERE anal_sc_expr )?\n",
        "CROSS_JOIN: /[ \\n]{1,4}(?:CROSS[ \\n]{1,4}JOIN|cross[ \\n]{1,4}join)[ \\n]{1,4}/\n",
        "anal_aliased_rel: table_name anal_alias\n",
        "CTE_NAME: IDENTIFIER & /[a-z_][a-z_0-9]*|[A-Z_][A-Z_0-9]*/\n",
        "anal_cte_cols: \"(\" any_name ( \",\" any_name )* \")\"\n",
        "anal_first_cte: CTE_NAME anal_first_cte_body\n",
        "anal_first_cte_body: ( CTE_AS_OPEN anal_first_stmt | anal_cte_cols CTE_AS_OPEN anal_named_stmt ) \")\"\n",
        "anal_cte: CTE_NAME anal_cte_body\n",
        "anal_cte_body: ( CTE_AS_OPEN anal_def_stmt | anal_cte_cols CTE_AS_OPEN anal_body_stmt ) \")\"\n",
        "anal_col: any_name | qualifier_dot any_name\n",
        "anal_alias: K_AS IDENTIFIER | IMPLICIT_ALIAS\n",
        "anal_base_rel: table_name anal_alias?\n",
        "anal_body_rel: (table_name | CTE_NAME) anal_alias?\n",
        "anal_first_scalar: physical_col | ( physical_sc_select_value | literal_value ) K_AS any_name\n",
        "anal_first_aggregate: physical_agg_proj_expr K_AS any_name\n",
        "anal_def_scalar: anal_col | ( anal_sc_select_value | literal_value ) K_AS any_name\n",
        "anal_def_aggregate: anal_agg_proj_expr K_AS any_name\n",
        "physical_group_key: physical_sc_proj_expr | any_name\n",
        "output_name: any_name | qualifier_dot column_name\n",
        "physical_order_key: output_ord_expr ( K_ASC | K_DESC )?\n",
    ));
    if has_catalog_columns {
        out.push_str(concat!(
            "anal_inner_head: K_SELECT ( K_DISTINCT | K_ALL )?\n",
            "anal_inner_item: anal_inner_value | \"*\" | qualifier_dot \"*\"\n",
            "anal_inner_source: anal_aliased_rel | anal_derived_rel | anal_inner_source JOIN_OP (anal_base_rel | anal_derived_rel) ( K_ON anal_inner_pred | anal_using ) | table_name JOIN_OP anal_aliased_rel ( K_ON anal_inner_pred | anal_using )\n",
            "anal_inner_pred: anal_inner_term ( ( K_AND | K_OR ) anal_inner_term )*\n",
            "anal_inner_term: K_NOT? ( anal_inner_cmp | EXISTS_OPEN anal_inner_exists \")\" | \"(\" anal_inner_pred \")\" )\n",
            "anal_inner_agg: count_open ( \"*\" | K_DISTINCT? anal_inner_value ) \")\" | agg_open K_DISTINCT? anal_inner_value \")\" | coalesce_open anal_inner_agg ( \",\" anal_inner_value )+ \")\"\n",
            "anal_inner_group: K_GROUP K_BY anal_inner_value ( \",\" anal_inner_value )*\n",
            "anal_inner_value_key: anal_inner_value ( K_ASC | K_DESC )?\n",
            "anal_inner_agg_key: anal_inner_agg ( K_ASC | K_DESC )?\n",
            "anal_inner_value_order: K_ORDER K_BY anal_inner_value_key ( \",\" anal_inner_value_key )*\n",
            "anal_inner_agg_order: K_ORDER K_BY anal_inner_agg_key ( \",\" anal_inner_agg_key )*\n",
            "anal_inner_order: K_ORDER K_BY anal_inner_key ( \",\" anal_inner_key )*\n",
            "anal_inner_key: anal_inner_value_key | anal_inner_agg_key\n",
        ));
        // In a catalog-only outer query, an unaliased inner source must use the
        // typed catalog branch. An aliased outer relation may also be referenced
        // by an inner query that leaves its own relation unaliased.
        for (scope, source) in [("anal_inner", "( table_name | anal_inner_source )"), ("anal_alias_inner", "anal_inner_source")] {
            let _ = writeln!(out, "{scope}_from: K_FROM {source} ( K_WHERE anal_inner_pred )?");
            let _ = writeln!(out, "{scope}_scalar: anal_inner_head ( anal_inner_value col_alias_opt {scope}_from ( anal_inner_group anal_inner_order? | anal_inner_value_order )? | anal_inner_agg col_alias_opt {scope}_from ( anal_inner_group anal_inner_order? | anal_inner_agg_order )? ) limit_tail?");
            let _ = writeln!(out, "{scope}_exists: anal_inner_head anal_inner_item ( \",\" anal_inner_item ){{0,5}} {scope}_from");
        }
        out.push_str("anal_inner_cmp: anal_inner_value ( cmp_op anal_inner_value | IS_PRED | LIKE_OP anal_inner_value | BETWEEN_OP anal_inner_value K_AND anal_inner_value | IN_OP ( anal_inner_scalar | anal_inner_value ( \",\" anal_inner_value )* ) \")\" )?\n");
    }
    let keywords = sqlparser::keywords::RESERVED_FOR_TABLE_ALIAS
        .iter()
        .map(|keyword| format!("{keyword:?}"))
        .collect::<Vec<_>>()
        .join("|");
    let _ = writeln!(
        out,
        "IMPLICIT_ALIAS: /[ \\n]/ (IDENTIFIER & ~/(?i-u:{keywords})/)"
    );
    let wildcard_seen = relations.iter().any(|rel| rel.unscoped_wildcard_seen);
    let mut with_bodies = vec!["anal_first_cte ( \",\" anal_cte ){0,2} anal_body_stmt".to_owned()];
    if wildcard_seen {
        let mut seen_names = Vec::new();
        let case = if dialect == SqlDialectKind::MySql { "-u" } else { "i-u" };
        let _ = writeln!(out, "anal_shadow_projection: K_SELECT ( K_DISTINCT | K_ALL )? anal_sc_res_col ( \",\" anal_sc_res_col ){{0,{}}} K_FROM", MAX_SELECT_PROJECTION_COLS - 1);
        for rel in relations.iter().filter(|rel| rel.unscoped_wildcard_seen) {
            let index = rel.schema_idx;
            let name = schemas[index].table_name.as_str();
            if name.is_empty() || !name.bytes().all(|ch| ch.is_ascii_alphanumeric() || ch == b'_')
                || crate::TableName::from_value_and_quote_style(name, None, dialect) != crate::TableName::for_dialect(name, dialect)
            {
                continue;
            }
            seen_names.push(name);
            let ident = format!("SHADOW_CTE_{index}");
            let _ = writeln!(out, "{ident}: CTE_NAME & /(?{case}:{name})/");
            let first = format!("{ident} anal_first_cte_body");
            let later = format!("{ident} anal_cte_body");
            let _ = writeln!(out, "anal_declares_{index}: {first} ( \",\" anal_cte ){{0,2}} | anal_first_cte \",\" ( {later} ( \",\" anal_cte )? | anal_cte \",\" {later} )");
            with_bodies.push(format!("anal_declares_{index} anal_shadow_projection ({ident} | {}) anal_alias? anal_body_end", rel.tbl_term_name));
        }
        out.push_str("ANAL_UNSEEN_NAME: CTE_NAME");
        if !seen_names.is_empty() {
            let _ = write!(out, " & ~/(?{case}:{})/", seen_names.join("|"));
        }
        out.push('\n');
    }
    let _ = writeln!(out, "anal_with_body: {}", with_bodies.join(" | "));
    for (scope, relation) in [
        ("base", "anal_aliased_rel"),
        ("derived", "anal_derived_rel"),
        ("body", "anal_body_rel"),
        ("first", "anal_base_rel"),
        ("named", "anal_base_rel"),
        ("def", "anal_body_rel"),
    ] {
        let prefix = format!("anal_{scope}_");
        let family = if matches!(scope, "base" | "named") {
            "physical"
        } else {
            "anal"
        };
        let predicate = format!("{family}_sc_expr");
        let using = if has_catalog_columns { " | anal_using" } else { "" };
        let join_relation = match scope {
            "base" => "anal_base_rel",
            "derived" => "( anal_derived_rel | anal_base_rel )",
            _ => relation,
        };
        let joined = format!(
            "JOIN_OP {join_relation} ( K_ON {predicate}{using} ) | CROSS_JOIN {join_relation}"
        );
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
        let _ = writeln!(out, "{prefix}joins: ({joined}) | {prefix}joins ({joined})");
        let source = if scope == "base" {
            let _ = writeln!(out, "{prefix}bare_joins: ( JOIN_OP table_name ( K_ON {predicate}{using} ) )* JOIN_OP anal_aliased_rel ( K_ON {predicate}{using} )");
            format!("( {relation} | table_name {prefix}bare_joins )")
        } else {
            relation.to_owned()
        };
        let _ = writeln!(out, "{prefix}any: K_FROM {source} {prefix}tail");
        let _ = writeln!(out, "{prefix}aggregate_from: K_FROM {source} ({prefix}joins)? ({filter})? ( {group} | K_HAVING {family}_agg_having_expr )? {prefix}end");
        let _ = writeln!(
            out,
            "{prefix}tail: ({prefix}joins ({post_join})? | {post_join})?"
        );
        let _ = writeln!(
            out,
            "{prefix}grouped: K_FROM {source} ({prefix}joins)? ({filter})? {group} {prefix}end"
        );
        let (scalar, aggregate, mixed) = if scope == "first" {
            (
                "anal_first_scalar",
                "anal_first_aggregate",
                "( anal_first_scalar | anal_first_aggregate )",
            )
        } else if scope == "def" {
            (
                "anal_def_scalar",
                "anal_def_aggregate",
                "( anal_def_scalar | anal_def_aggregate )",
            )
        } else if matches!(scope, "base" | "named") {
            (
                "physical_sc_res_col",
                "physical_agg_res_col",
                "physical_res_col",
            )
        } else {
            ("anal_sc_res_col", "anal_agg_res_col", "anal_res_col")
        };
        if matches!(scope, "base" | "body" | "derived") {
            // A literal or scalar subquery is independent of the outer row. The
            // first row-dependent item determines whether an ungrouped aggregate is legal.
            let source = if scope == "base" {
                "anal_base_rel"
            } else {
                relation
            };
            let _ = writeln!(
                out,
                "{prefix}neutral: ( literal_value | {family}_sc_query_scalar ) col_alias_opt"
            );
            let _ = writeln!(out, "{prefix}independent: K_SELECT ( K_DISTINCT | K_ALL )? ( {prefix}sc_independent K_FROM {source} {prefix}tail | {prefix}agg_independent K_FROM {source} ({prefix}joins)? ({filter})? ( {group} | K_HAVING {family}_agg_having_expr )? {prefix}end )");
            for (class, item) in [("sc", scalar), ("agg", aggregate)] {
                let _ = writeln!(out, "{prefix}{class}_independent: ( {prefix}neutral ( \",\" {prefix}neutral )* \",\" {item} | {item} ( \",\" {item} )* \",\" {prefix}neutral ) ( \",\" ( {item} | {prefix}neutral ) )*");
            }
        }
        if matches!(scope, "base" | "body") && wildcard_seen {
            let mut unseen = relations
                .iter()
                .filter(|rel| !rel.unscoped_wildcard_seen)
                .map(|rel| rel.tbl_term_name.as_str())
                .collect::<Vec<_>>();
            if scope == "body" {
                unseen.push("ANAL_UNSEEN_NAME");
            }
            let _ = write!(out, "{prefix}wild_from: K_FROM {relation} ( {prefix}joins ({post_join})? | {filter} ({group})? {prefix}end | {group} {prefix}end )");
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
                "( \"*\" | qualifier_dot \"*\" )",
                aggregate,
                mixed,
                &format!("{prefix}any"),
                &format!("{prefix}wild_from"),
                &format!("{prefix}aggregate_from"),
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
            &format!("{prefix}aggregate_from"),
            &format!("{prefix}grouped"),
        );
    }
}
