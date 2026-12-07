//! Schema-bound SELECTs with lexical table aliases and up to three CTE definitions.

pub(super) mod joins;
mod named;

use std::fmt::Write as _;

use super::expr_family::{emit_full_scoped_select_exprs, emit_scoped_expr_family};
use super::mealy_heads::{emit_bounded_comma_tail, emit_single_head_mealy_select, emit_wildcard_gated_mealy_select};
use super::{CompiledReadRelationSpec, ScopedColumnTyping, SqlDialectKind, TableSchema, MAX_SELECT_PROJECTION_COLS};

pub(super) const MAX_JOIN_HOPS: usize = 4;
pub(super) const MAX_DISTINCT_UNTYPED_RELATIONS: usize = named::MAX_DISTINCT_UNTYPED_RELATIONS;
fn qualified_wildcard(wide_read: bool, fused: bool) -> &'static str {
    if fused {
        "( qualified_star | AW_CATALOG_STAR )"
    } else if wide_read {
        "( qualified_star | table_name QUALIFIED_STAR )"
    } else {
        "qualified_star"
    }
}

/// A bounded projection list containing at least one item with the indicated
/// property. The tail starts at the position of that item, preserving the cap.
pub(super) fn emit_marked_projection(out: &mut String, prefix: &str, ordinary: &str, marker: &str, any: &str) {
    let tail = format!("{prefix}_tail");
    emit_bounded_comma_tail(out, &tail, any, MAX_SELECT_PROJECTION_COLS - 1);
    for i in 1..MAX_SELECT_PROJECTION_COLS {
        let _ = writeln!(out, "{prefix}_{i}: {marker} {tail}_{i} | {ordinary} \",\" {prefix}_{}", i + 1);
    }
    let _ = writeln!(out, "{prefix}_{MAX_SELECT_PROJECTION_COLS}: {marker}");
}

/// After the first item of the opposite class, the remaining positions accept either class.
fn emit_independent_projection(out: &mut String, rule: &str, item: &str, neutral: &str) {
    let any = format!("( {item} | {neutral} )");
    let tail = format!("{rule}_both");
    emit_bounded_comma_tail(out, &tail, &any, MAX_SELECT_PROJECTION_COLS - 2);
    let _ = writeln!(out, "{rule}: {item} {rule}_i1 | {neutral} {rule}_n1");
    for (state, same, opposite) in [("i", item, neutral), ("n", neutral, item)] {
        for count in 1..MAX_SELECT_PROJECTION_COLS - 1 {
            let next = count + 1;
            let _ = writeln!(out, "{rule}_{state}{count}: \",\" ( {opposite} {tail}_{count} | {same} {rule}_{state}{next} )");
        }
        let last = MAX_SELECT_PROJECTION_COLS - 1;
        let _ = writeln!(out, "{rule}_{state}{last}: \",\" {opposite}");
    }
}

pub(super) fn emit_grouped_field(out: &mut String, prefix: &str, family: &str) {
    let _ = writeln!(out, "{prefix}_value: {family}sc_proj_expr arg_arith_op {family}agg_proj_expr | {family}agg_proj_expr arg_arith_op {family}sc_proj_expr");
    let _ = writeln!(out, "{prefix}_calc: {prefix}_value | NUM_FUNC1_OPEN {prefix}_value \")\" | ROUND_OPEN {prefix}_value ( \",\" {family}sc_arg0_num )? \")\" | CAST_OPEN {prefix}_value K_AS type_name \")\"");
    let _ = writeln!(out, "{prefix}_mark: {prefix}_calc col_alias_opt");
}

pub(super) fn emit_grouped_calculation(out: &mut String, prefix: &str, family: &str, from: &str) {
    emit_grouped_field(out, prefix, family);
    let _ = writeln!(out, "{prefix}_any: {prefix}_mark | {family}res_col\n{prefix}_stmt: K_SELECT SELECT_MODIFIER? {prefix}_proj_1 {from}");
    emit_marked_projection(out, &format!("{prefix}_proj"), &format!("{family}res_col"), &format!("{prefix}_mark"), &format!("{prefix}_any"));
}

/// A bare column is unique only if its physical table occurs once in this
/// FROM frame. The source is read left to right, so the native Lark parameter
/// can carry the set of previously declared tables, even across a long JOIN.
fn emit_distinct_aliased_source(out: &mut String, relations: &[CompiledReadRelationSpec]) {
    let typed: Vec<(usize, &CompiledReadRelationSpec)> = relations
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.untyped_any)
        .collect();
    if let [(_, left), (_, right)] = typed.as_slice() {
        // After the second distinct physical table, this FROM frame is complete.
        let left = &left.tbl_term_name;
        let right = &right.tbl_term_name;
        for (suffix, table) in [("left", left), ("right", right)] {
            let _ = writeln!(out, "aj_second_{suffix}: JOIN_OP {table} anal_alias? aj_constraint | CROSS_JOIN {table} anal_alias?");
            let _ = writeln!(out, "aj_alias_second_{suffix}: JOIN_OP {table} anal_alias aj_constraint | CROSS_JOIN {table} anal_alias");
        }
        let _ = writeln!(out, "aj_source: K_FROM ( {left} ( anal_alias aj_second_right | aj_alias_second_right ) | {right} ( anal_alias aj_second_left | aj_alias_second_left ) )");
        return;
    }
    let mut first = Vec::new();
    for &(rel_idx, relation) in &typed {
        let table = &relation.tbl_term_name;
        let mask = 1u64 << rel_idx;
        first.push(format!(
            "{table} aj_needs_alias_hop::{mask} | {table} anal_alias aj_hop::{mask}"
        ));
    }
    let _ = writeln!(out, "aj_source: K_FROM ( {} )", first.join(" | "));
    for (suffix, constraint) in [("on", " aj_constraint"), ("cross", "")] {
        let mut with_alias = Vec::new();
        let mut needs_alias = Vec::new();
        for &(rel_idx, relation) in &typed {
            let table = &relation.tbl_term_name;
            let mask = 1u64 << rel_idx;
            let guard = format!(" %if bit_clear({rel_idx})");
            let more = format!("aj_more::bit_or({mask})");
            with_alias.push(format!("( {table} anal_alias?{constraint} {more} ){guard}"));
            needs_alias.push(format!("( {table}{constraint} aj_needs_alias_hop::bit_or({mask}) ){guard} | ( {table} anal_alias{constraint} {more} ){guard}"));
        }
        let _ = writeln!(
            out,
            "aj_{suffix}::_: {}\naj_needs_alias_{suffix}::_: {}",
            with_alias.join(" | "),
            needs_alias.join(" | ")
        );
    }
    // Enter the optional hop after applying the mask. llguidance cannot
    // inline an EBNF optional called with a nonidentity parameter.
    out.push_str("aj_more::_: aj_hop::_? %if le(_, 0xffffffffffffffff)\n");
    // Each previous distinct table sets one bit; the first source is not a hop.
    for (entry, branch) in [("aj_hop", "aj"), ("aj_needs_alias_hop", "aj_needs_alias")] {
        let _ = writeln!(out, "{entry}::_: ( JOIN_OP {branch}_on::_ | CROSS_JOIN {branch}_cross::_ ) %if bit_count_le(_, {MAX_JOIN_HOPS})");
    }
}

/// With a repeated physical source only qualified references are safe. When a
/// column is bare, the catalog JOIN scope and the distinct-source proof agree.
fn emit_aliased_physical_join(
    out: &mut String,
    partition: &super::SelectExprColumnPartition,
    dialect: SqlDialectKind,
    relations: &[CompiledReadRelationSpec],
    has_unique_bare_column: bool,
    integrated_join_head: bool,
    wide_wildcard: Option<&str>,
) -> String {
    let wide_read = wide_wildcard.is_some();
    let any_untyped = relations.iter().any(|r| r.untyped_any);
    let allow_untyped_alias_join = any_untyped
        && (!wide_read || relations.len() <= named::MAX_WIDE_UNTYPED_ALIAS_RELATIONS);
    let mut branches = Vec::new();
    // Separate native symbols preserve each scope when derivations are live
    // before FROM. `aq` stays closed over disclosed catalog columns, while `au`
    // opens `alias.any_name` only when FROM/JOIN witnesses an `untyped_any` stub.
    for scope in ["aj", "aq", "au"] {
        let distinct = scope == "aj";
        let untyped_join = scope == "au";
        if distinct && (!has_unique_bare_column || relations.len() > u64::BITS as usize) {
            continue;
        }
        if untyped_join && !allow_untyped_alias_join {
            continue;
        }
        let expr = if distinct { "jn" } else { scope };
        if !distinct {
            let source = |raw: &str, catalog: &str, available: bool| if wide_read && available {
                format!("qualifier_dot {raw} | {catalog}")
            } else {
                format!("qualifier_dot {raw}")
            };
            let typing = if untyped_join {
                let any = source("any_name", "qual_any_col", !relations.is_empty());
                ScopedColumnTyping {
                    dialect,
                    physical_scope: None,
                    num_col_ref_rhs: None,
                    non_num_col_ref_rhs: Some(any.clone()),
                    text_col_ref_rhs: Some(any),
                    bool_col_ref_rhs: None,
                }
            } else {
                match partition {
                    super::SelectExprColumnPartition::AllUntyped => {
                        let any = source("column_name", "qual_any_col", !relations.is_empty());
                        ScopedColumnTyping {
                            dialect,
                            physical_scope: None,
                            num_col_ref_rhs: None,
                            non_num_col_ref_rhs: Some(any.clone()),
                            text_col_ref_rhs: Some(any),
                            bool_col_ref_rhs: None,
                        }
                    }
                    super::SelectExprColumnPartition::Typed {
                        num_term_def,
                        non_num_term_def,
                        text_term_def,
                        bool_term_def,
                    } => ScopedColumnTyping {
                        dialect,
                        physical_scope: None,
                        num_col_ref_rhs: num_term_def.as_ref().map(|_| source("num_column_name", "qual_num_col", relations.iter().any(|r| r.num_term_name.is_some()))),
                        non_num_col_ref_rhs: non_num_term_def
                            .as_ref()
                            .map(|_| source("non_num_column_name", "qual_non_num_col", relations.iter().any(|r| r.non_num_term_name.is_some()))),
                        text_col_ref_rhs: text_term_def.as_ref().map(|_| source("text_column_name", "qual_text_col", relations.iter().any(|r| r.text_term_name.is_some()))),
                        bool_col_ref_rhs: bool_term_def.as_ref().map(|_| source("bool_column_name", "qual_bool_col", relations.iter().any(|r| r.bool_term_name.is_some()))),
                    },
                }
            };
            emit_full_scoped_select_exprs(
                out,
                &format!("{scope}_"),
                &format!("{scope}_sc_"),
                &typing,
                wide_wildcard.unwrap_or_else(|| qualified_wildcard(false, false)),
                true,
            );
        }
        if wide_read {
            let source = if distinct {
                "distinct"
            } else if untyped_join {
                "untyped"
            } else {
                "joined"
            };
            let _ = writeln!(out, "{scope}_from_sc: K_FROM aw_{source}_s\n{scope}_from_agg: K_FROM aw_{source}_a\n{scope}_from_ao: K_FROM aw_{source}_ao\n{scope}_from_grp: K_FROM aw_{source}_g");
        } else if distinct {
            emit_distinct_aliased_source(out, relations);
        } else {
            let base = joins::Sources {
                bare: true,
                aliased: true,
                other: None,
            };
            let constraint = format!("{scope}_constraint");
            let chain = joins::Chain {
                first: base,
                later: base,
                alias: joins::RequiredAlias::Anywhere,
                constraint: &constraint,
                cross: true,
                max: MAX_JOIN_HOPS,
            };
            let joined_rule = format!("{scope}_joined");
            if untyped_join {
                chain.emit_untyped_witnessed(out, &joined_rule, relations);
            } else {
                chain.emit(out, &joined_rule, relations);
            }
            let _ = writeln!(out, "{scope}_source: K_FROM {joined_rule}");
        }
        if !wide_read { let _ = writeln!(
            out,
            r#"{scope}_constraint: K_ON {expr}_sc_expr | anal_using
{scope}_where: K_WHERE {expr}_sc_expr
{scope}_group_key: {expr}_sc_proj_expr | AJ_OUTPUT_NAME
{scope}_group: K_GROUP K_BY {scope}_group_key ( "," {scope}_group_key )* ( K_HAVING {expr}_expr )?
{scope}_order_key: ( {expr}_ord_expr | AJ_OUTPUT_NAME ) SORT_DIR?
{scope}_end: ( K_ORDER K_BY {scope}_order_key ( "," {scope}_order_key )* )? limit_tail?
{scope}_from_sc: {scope}_source {scope}_where? {scope}_group? {scope}_end
{scope}_from_agg: {scope}_source {scope}_where? ( {scope}_group {scope}_end | ( K_HAVING {expr}_agg_having_expr )? limit_tail? )
{scope}_from_ao: {scope}_source {scope}_where? ( K_HAVING {expr}_agg_having_expr )? K_ORDER K_BY AJ_OUTPUT_NAME SORT_DIR? limit_tail?
{scope}_from_grp: {scope}_source {scope}_where? {scope}_group {scope}_end"#
        ); }
        let _ = writeln!(out, r#"{scope}_neutral: ( literal_value | {expr}_sc_query_scalar ) col_alias_opt
{scope}_alias_agg_mark: {expr}_agg_proj_expr OUTPUT_ALIAS
{scope}_alias_sorted_agg: K_SELECT SELECT_MODIFIER? {scope}_alias_agg_proj_1 {scope}_from_ao
{scope}_independent: K_SELECT SELECT_MODIFIER? ( {scope}_sc_independent {scope}_from_sc | {scope}_agg_independent {scope}_from_agg )"#
        );
        emit_marked_projection(
            out,
            &format!("{scope}_alias_agg_proj"),
            &format!("{expr}_agg_proj_expr"),
            &format!("{scope}_alias_agg_mark"),
            &format!("{expr}_agg_res_col"),
        );
        for (class, item) in [("sc", "sc_res_col"), ("agg", "agg_res_col")] {
            emit_independent_projection(out, &format!("{scope}_{class}_independent"), &format!("{expr}_{item}"), &format!("{scope}_neutral"));
        }
        emit_single_head_mealy_select(
            out,
            &format!("{scope}_stmt"),
            &format!("{scope}_"),
            &format!("{expr}_sc_res_col"),
            &format!("{expr}_agg_res_col"),
            &format!("{expr}_res_col"),
            &format!("{scope}_from_sc"),
            &format!("{scope}_from_agg"),
            &format!("{scope}_from_grp"),
        );
        branches.push(format!("{scope}_independent"));
        branches.push(format!("{scope}_alias_sorted_agg"));
        if !distinct || !integrated_join_head {
            branches.push(format!("{scope}_stmt"));
        }
        if !distinct {
            emit_grouped_calculation(out, &format!("{scope}_group_calc"), &format!("{scope}_"), &format!("{scope}_from_grp"));
            branches.push(format!("{scope}_group_calc_stmt"));
        }
    }
    branches.join(" | ")
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_analytical_select(
    out: &mut String,
    relations: &[CompiledReadRelationSpec],
    schemas: &[&TableSchema],
    dialect: SqlDialectKind,
    partition: &super::SelectExprColumnPartition,
    has_catalog_columns: bool,
    join_columns: Option<&std::collections::BTreeSet<&str>>,
    integrated_join_head: bool,
    scoped_catalog: bool,
    wide_read: bool,
    allow_open_relations: bool,
) {
    let start = out.len();
    let fused = wide_read && super::epoch_anti_replay::lexical_qualifiers(schemas, dialect);
    if wide_read {
        named::emit_wide(
            out,
            relations,
            schemas,
            dialect,
            partition,
            join_columns,
            has_catalog_columns,
            allow_open_relations,
        );
    }
    let open_typing = |column: &str| ScopedColumnTyping {
        dialect,
        physical_scope: None,
        num_col_ref_rhs: None,
        non_num_col_ref_rhs: Some(column.into()),
        text_col_ref_rhs: Some(column.into()),
        bool_col_ref_rhs: None,
    };
    // On wide schemas a catalog-qualified projection can lex as one token.
    // Carry that same token through the prospective alias branch until FROM
    // establishes whether the spelling is a physical name or a declared alias.
    for (family, scalar, typing) in [
        ("anal_", "anal_sc_", open_typing("anal_col")),
        ("physical_", "physical_sc_", match partition {
            _ if dialect != SqlDialectKind::Postgres => open_typing("physical_col"),
            super::SelectExprColumnPartition::AllUntyped => open_typing("physical_col"),
            super::SelectExprColumnPartition::Typed { num_term_def, non_num_term_def, text_term_def, bool_term_def } => {
                let col = |term: &str, fused: &str, available: bool| if wide_read && available {
                    format!("qualifier_dot? {term} | {fused}")
                } else {
                    format!("qualifier_dot? {term}")
                };
                ScopedColumnTyping {
                    dialect,
                    physical_scope: None,
                    num_col_ref_rhs: num_term_def.as_ref().map(|_| col("num_column_name", "qual_num_col", relations.iter().any(|r| r.num_term_name.is_some()))),
                    non_num_col_ref_rhs: non_num_term_def.as_ref().map(|_| col("non_num_column_name", "qual_non_num_col", relations.iter().any(|r| r.non_num_term_name.is_some()))),
                    text_col_ref_rhs: text_term_def.as_ref().map(|_| col("text_column_name", "qual_text_col", relations.iter().any(|r| r.text_term_name.is_some()))),
                    bool_col_ref_rhs: bool_term_def.as_ref().map(|_| col("bool_column_name", "qual_bool_col", relations.iter().any(|r| r.bool_term_name.is_some()))),
                }
            }
        }),
    ] {
        emit_full_scoped_select_exprs(
            out,
            family,
            scalar,
            &typing,
            qualified_wildcard(wide_read, fused),
            has_catalog_columns,
        );
    }
    let order_typing = open_typing("output_name");
    emit_scoped_expr_family(out, "output_", &order_typing, true, true);
    emit_scoped_expr_family(out, "output_sc_", &order_typing, true, false);
    let any_untyped = relations.iter().any(|r| r.untyped_any);
    let distinct_joins = join_columns.is_some_and(|columns| !columns.is_empty())
        && relations.len()
            <= if any_untyped {
                MAX_DISTINCT_UNTYPED_RELATIONS
            } else {
                u64::BITS as usize
            };
    // A catalog-scoped JOIN and an aliased JOIN can share the token SELECT.
    // Their projections must keep their own FROM continuation until it is resolved.
    let integrated_join_head = integrated_join_head && !scoped_catalog;
    if has_catalog_columns {
        out.push_str(concat!(
            "group_clause: K_GROUP K_BY physical_group_key ( \",\" physical_group_key )* ( K_HAVING physical_expr )?\n",
            "alias_sort: K_ORDER K_BY physical_order_key ( \",\" physical_order_key )* limit_tail?\n",
            "alias_scalar_mark: physical_sc_select_value OUTPUT_ALIAS\nalias_agg_mark: physical_agg_proj_expr OUTPUT_ALIAS\n",
        ));
        if wide_read {
            out.push_str("alias_sorted_scalar: K_SELECT SELECT_MODIFIER? alias_scalar_proj_1 K_FROM aw_bare_so\nalias_sorted_agg: K_SELECT SELECT_MODIFIER? alias_agg_proj_1 K_FROM aw_bare_ao\n");
        } else { out.push_str(concat!(
            "alias_sorted_scalar: K_SELECT SELECT_MODIFIER? alias_scalar_proj_1 K_FROM table_name ( K_WHERE physical_sc_expr )? group_clause? alias_sort\n",
            "alias_sorted_agg: K_SELECT SELECT_MODIFIER? alias_agg_proj_1 K_FROM table_name ( K_WHERE physical_sc_expr )? ( group_clause alias_sort | ( K_HAVING physical_agg_having_expr )? K_ORDER K_BY AJ_OUTPUT_NAME SORT_DIR? limit_tail? )\n",
        )); }
        let alias_joins = emit_aliased_physical_join(out, partition, dialect, relations, distinct_joins, integrated_join_head, wide_read.then_some(qualified_wildcard(wide_read, fused)));
        let group_source = if wide_read { "K_FROM aw_one_g" } else { "K_FROM anal_base_rel ( K_WHERE physical_sc_expr )? group_clause anal_base_end" };
        emit_grouped_calculation(out, "group_calc", "physical_", group_source);
        let joined = if scoped_catalog && distinct_joins {
            emit_grouped_calculation(out, "join_group_calc", "jn_", "aj_from_grp");
            " | join_group_calc_stmt"
        } else if !scoped_catalog && join_columns.is_some() {
            // The unaliased JOIN family requires qualification for column homonyms,
            // throughout the calculation, ON predicate, grouping and sort keys.
            let grouped_source = if wide_read && distinct_joins {
                "( jn_f_grp_plain | aj_from_grp )"
            } else if wide_read {
                "jn_f_grp_plain"
            } else if distinct_joins {
                "( jn_f_grp_core jn_order_or_limit | aj_from_grp )"
            } else {
                "jn_f_grp_core jn_order_or_limit"
            };
            emit_grouped_calculation(out, "join_group_calc", "jn_", grouped_source);
            " | join_group_calc_stmt"
        } else {
            ""
        };
        let _ = writeln!(out, "catalog_projection_stmt: {alias_joins} | group_calc_stmt | alias_sorted_scalar | alias_sorted_agg{joined}");
        let scalar_item = format!(r#"( "*" | {} | physical_sc_select_value )"#, qualified_wildcard(wide_read, fused));
        emit_marked_projection(out, "alias_scalar_proj", &scalar_item, "alias_scalar_mark", "physical_sc_res_col");
        emit_marked_projection(out, "alias_agg_proj", "physical_agg_proj_expr", "alias_agg_mark", "physical_agg_res_col");
    }
    let projection = if has_catalog_columns { " | catalog_projection_stmt" } else { "" };
    let alias = if scoped_catalog { " | catalog_named_alias_stmt" } else { "" };
    let _ = writeln!(out, "anal_flat_non_core: anal_base_stmt | anal_base_independent{projection}{alias}\nanal_non_core: anal_flat_non_core | anal_derived_stmt | anal_derived_independent");
    // INSERT…SELECT mounts the analytical entry directly, without the root JOIN head.
    let dml_join = if has_catalog_columns && distinct_joins && integrated_join_head { " | aj_stmt" } else { "" };
    let _ = writeln!(out, "analytical_without_with: anal_scalar_row | anal_non_core | anal_nested_compound | anal_compound{dml_join}\nanalytical_select: analytical_without_with | WITH_HEAD anal_with_body");
    out.push_str(concat!(
        "anal_standalone: anal_scalar_row | WITH_HEAD anal_with_body\n",
        // The ordered root already parses the strict first arm. Its final
        // FROM state decides between ORDER/LIMIT and this compound suffix.
        "analytical_root_select: anal_standalone | anal_nested_compound | anal_non_core anal_compound_suffix?\n",
        "anal_nested_compound: anal_derived_compound_stmt | anal_derived_compound_independent\n",
        "anal_plain_stmt: anal_non_core | select_core\n",
        "anal_compound: anal_plain_stmt anal_compound_suffix\n",
        "anal_flat_source_stmt: anal_flat_non_core | select_core\n",
        "anal_flat_compound: anal_flat_source_stmt anal_compound_suffix\n",
        "anal_compound_suffix: COMPOUND_OP ( anal_flat_non_core | select_core limit_tail? )\n",
        "anal_derived_rel: \"(\" anal_flat_source_stmt \")\" anal_alias?\nanal_derived_compound_rel: \"(\" anal_flat_compound \")\" anal_alias?\n",
        "anal_scalar_row: K_SELECT anal_scalar_item ( \",\" anal_scalar_item ){0,9}\n",
        "anal_scalar_item: scalar_subquery ( arg_arith_op ( scalar_subquery | literal_value ) ){0,4} col_alias_opt\n",
        "CROSS_JOIN: /[ \\n]{1,4}(?:CROSS[ \\n]{1,4}JOIN|cross[ \\n]{1,4}join)[ \\n]{1,4}/\n",
        "anal_aliased_rel: table_name anal_alias\n",
        "CTE_NAME: ( IDENTIFIER & /[a-z_][a-z_0-9]*|[A-Z_][A-Z_0-9]*/ ) & ~SCHEMA_TABLE_IDENT\n",
        "anal_cte_cols: \"(\" any_name ( \",\" any_name ){0,9} \")\"\n",
        "anal_first_cte: CTE_NAME anal_first_cte_body\n",
        "anal_cte: CTE_NAME anal_cte_body\n",
        "anal_cte_body: ( CTE_AS_OPEN anal_def_stmt | anal_cte_cols CTE_AS_OPEN anal_body_stmt ) \")\"\n",
        "CORR_ALIAS_IDENT: IDENTIFIER & /(?-u:[a-zA-Z_][a-zA-Z0-9_]{0,29})/\nanal_alias: K_AS CORR_ALIAS_IDENT | IMPLICIT_ALIAS\n",
        "anal_base_rel: table_name anal_alias?\n",
        "anal_body_rel: (table_name | CTE_NAME) anal_alias?\n",
        "anal_first_scalar: physical_col | ( physical_sc_select_value | literal_value ) OUTPUT_ALIAS\n",
        "anal_first_aggregate: physical_agg_proj_expr OUTPUT_ALIAS\n",
        "anal_def_scalar: anal_col | ( anal_sc_select_value | literal_value ) OUTPUT_ALIAS\n",
        "anal_def_aggregate: anal_agg_proj_expr OUTPUT_ALIAS\n",
        "physical_group_key: physical_sc_proj_expr | any_name\n",
        "output_name: any_name | qualifier_dot column_name\n",
        "physical_order_key: output_ord_expr SORT_DIR?\n",
    ));
    let catalog_col = if fused {
        " | AW_PROJECTED_FIELD"
    } else if wide_read {
        " | table_name QUALIFIER_DOT any_name"
    } else {
        ""
    };
    let _ = writeln!(out, "anal_col: any_name | qualifier_dot any_name{catalog_col}");
    let cte_source = if wide_read { "aw_ctesingle_where_only" } else { "anal_body_rel ( K_WHERE anal_sc_expr )?" };
    let _ = writeln!(out, r#"anal_cte_scalar: K_SELECT SELECT_MODIFIER? ( anal_col | count_open ( "*" | K_DISTINCT? anal_col ) ")" | agg_open K_DISTINCT? anal_col ")" ) col_alias_opt K_FROM {cte_source}"#);
    let (physical_first, named_first) = if scoped_catalog && relations.len() >= 2 {
        // Both physical CTE heads may sort and limit their results. Only
        // the outer WITH query has a compound continuation.
        (" | nested_cte | pn_cte", "( anal_named_stmt | pn_ordered )")
    } else if scoped_catalog {
        (" | nested_cte", "anal_named_stmt")
    } else {
        ("", "anal_named_stmt")
    };
    let _ = writeln!(out, "anal_first_cte_body: ( CTE_AS_OPEN ( anal_first_stmt{physical_first} ) | anal_cte_cols CTE_AS_OPEN {named_first} ) \")\"");
    if has_catalog_columns {
        out.push_str(concat!(
            "anal_inner_head: K_SELECT SELECT_MODIFIER?\n",
            "anal_inner_group: K_GROUP K_BY anal_inner_value ( \",\" anal_inner_value )*\n",
            "anal_inner_value_key: anal_inner_value SORT_DIR?\n",
            "anal_inner_agg_key: anal_inner_agg SORT_DIR?\n",
            "anal_inner_value_order: K_ORDER K_BY anal_inner_value_key ( \",\" anal_inner_value_key )*\n",
            "anal_inner_order: K_ORDER K_BY anal_inner_key ( \",\" anal_inner_key )*\n",
            "anal_inner_key: anal_inner_value_key | anal_inner_agg_key\n",
        ));
        super::emit_bounded_predicate(out, "anal_inner_pred", r#"anal_inner_cmp | EXISTS_OPEN anal_inner_exists ")""#, r#"anal_inner_value anal_inner_cmp_tail | EXISTS_OPEN anal_inner_exists ")" | K_TRUE | K_FALSE"#);
        let _ = writeln!(out, r#"anal_inner_item: anal_inner_value | "*" | {}"#, qualified_wildcard(wide_read, fused));
        if !wide_read {
        let inner = joins::Sources { bare: true, aliased: true, other: None };
        joins::Chain { first: inner, later: inner, alias: joins::RequiredAlias::Second, constraint: "( K_ON anal_inner_pred | anal_using )", cross: false, max: MAX_JOIN_HOPS }
            .emit(out, "anal_inner_joined", relations);
        out.push_str("anal_inner_source: anal_aliased_rel | anal_inner_joined\n");
        }
        let aggregates = super::super::scalar_args::dialect_aggregates(dialect, "anal_inner_value", "anal_inner_value");
        let _ = writeln!(out, r#"anal_inner_agg: count_open ( "*" | K_DISTINCT? anal_inner_value ) ")" | agg_open K_DISTINCT? anal_inner_value ")"{aggregates} | coalesce_open anal_inner_agg ( "," ( literal_value | anal_inner_agg ) )+ ")""#);
        out.push_str("anal_inner_group_agg: coalesce_open anal_inner_agg ( \",\" anal_inner_value )+ \")\"\n");
        // In a catalog-only outer query, an unaliased inner source must use the
        // typed catalog branch. An aliased outer relation may also be referenced
        // by an inner query that leaves its own relation unaliased.
        for (scope, source) in [("anal_inner", "( table_name | anal_inner_source )"), ("anal_alias_inner", "anal_inner_source")] {
            if wide_read {
                let _ = writeln!(out, "{scope}_scalar: wide_anal_alias_inner_scalar::0 | pne_nested_scalar::0\n{scope}_exists: wide_anal_alias_inner_exists::0 | pne_nested_exists::0");
                continue;
            }
            let _ = writeln!(out, "{scope}_from: K_FROM {source} ( K_WHERE anal_inner_pred )?");
            let _ = writeln!(out, "{scope}_scalar: anal_inner_head ( anal_inner_value col_alias_opt {scope}_from ( anal_inner_group anal_inner_order? | anal_inner_value_order )? | anal_inner_agg col_alias_opt {scope}_from ( anal_inner_group anal_inner_order? )? | anal_inner_group_agg col_alias_opt {scope}_from anal_inner_group anal_inner_order? ) limit_tail?");
            let _ = writeln!(out, "{scope}_exists: anal_inner_head anal_inner_item ( \",\" anal_inner_item ){{0,5}} {scope}_from");
        }
        out.push_str("anal_inner_cmp: anal_inner_value anal_inner_cmp_tail?\nanal_inner_cmp_tail: cmp_op anal_inner_value | IS_PRED | LIKE_OP anal_inner_value | BETWEEN_OP anal_inner_value K_AND anal_inner_value | IN_OP ( anal_inner_scalar | anal_inner_value ( \",\" anal_inner_value )* ) \")\"\n");
    }
    super::emit_implicit_alias_terminal(out);
    let wildcard_seen = relations.iter().any(|rel| rel.unscoped_wildcard_seen);
    if scoped_catalog {
        named::emit(out, relations);
    }
    out.push_str("anal_with_body: anal_first_cte ( \",\" anal_cte ){0,2} anal_with_query\nanal_with_query: anal_with_arm ( COMPOUND_OP anal_with_arm )?\nanal_with_arm: anal_body_stmt | anal_body_independent\n");
    if !wide_read {
        out.push_str("anal_derived_hops: anal_first_joined_1::0\n");
    }
    for (scope, relation) in [
        ("base", "anal_aliased_rel"),
        ("derived", "anal_derived_rel"),
        ("derived_compound", "anal_derived_compound_rel"),
        ("body", "anal_body_rel"),
        ("first", "anal_base_rel"),
        ("named", "anal_base_rel"),
        ("def", "anal_body_rel"),
    ] {
        let prefix = format!("anal_{scope}_");
        let family = if matches!(scope, "base" | "named" | "derived" | "derived_compound") {
            "physical"
        } else {
            "anal"
        };
        let predicate = format!("{family}_sc_expr");
        let using = if has_catalog_columns { " | anal_using" } else { "" };
        let filter = format!("K_WHERE {predicate}");
        let (group_key, order_key) =
            if matches!(scope, "base" | "derived" | "derived_compound") {
                ("physical_group_key", "physical_order_key")
            } else {
                ("anal_sc_proj_expr", "anal_ordering_term")
            };
        let group =
            format!("K_GROUP K_BY {group_key} ( \",\" {group_key} )* ( K_HAVING {family}_expr )?");
        let order = format!("K_ORDER K_BY {order_key} ( \",\" {order_key} )*");
        if !wide_read { let _ = writeln!(out, "{prefix}end: ({order} limit_tail? | limit_tail)?"); }
        let post_join = format!("{filter} ({group})? {prefix}end | {group} {prefix}end | {order} limit_tail? | limit_tail");
        // CTE sources consume no physical occurrence in this SELECT frame.
        let joined_source = match scope {
            "body" | "def" => "anal_body_joined",
            "named" => "anal_named_joined",
            _ => "anal_first_joined",
        };
        if matches!(scope, "body" | "named" | "first") && !wide_read {
            let physical = joins::Sources {
                bare: true,
                aliased: true,
                other: (scope == "body").then_some("CTE_NAME anal_alias?"),
            };
            joins::Chain {
                first: physical,
                later: physical,
                alias: joins::RequiredAlias::None,
                constraint: &format!("( K_ON {predicate}{using} )"),
                cross: true,
                max: MAX_JOIN_HOPS,
            }
            .emit(out, joined_source, relations);
        }
        let multiple = scope != "base";
        let source = match scope {
            "base" => relation.to_owned(),
            // The derived source occupies no physical-table bits. Resume at the
            // same first physical hop, keeping the compound entitlement in its caller.
            "derived" | "derived_compound" => format!("{relation} anal_derived_hops?"),
            _ => format!("( {relation} | {joined_source} )"),
        };
        let wide_source = match scope {
            "base" => "alias",
            "first" | "named" => "phys",
            "derived" | "derived_compound" => scope,
            _ => "body",
        };
        if wide_read {
            let _ = writeln!(out, "{prefix}any: K_FROM aw_{wide_source}_s\n{prefix}aggregate_from: K_FROM aw_{wide_source}_a\n{prefix}grouped: K_FROM aw_{wide_source}_g");
        } else {
            let _ = writeln!(out, "{prefix}agg_tail: ({filter})? ( {group} {prefix}end | ( K_HAVING {family}_agg_having_expr )? limit_tail? )");
            let _ = writeln!(out, "{prefix}any: K_FROM {source} {prefix}tail");
            let _ = writeln!(out, "{prefix}aggregate_from: K_FROM {source} {prefix}agg_tail");
            let _ = writeln!(out, "{prefix}tail: ({post_join})?");
            let _ = writeln!(
                out,
                "{prefix}grouped: K_FROM {source} ({filter})? {group} {prefix}end"
            );
        }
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
        } else if matches!(scope, "base" | "named" | "derived" | "derived_compound") {
            (
                "physical_sc_res_col",
                "physical_agg_res_col",
                "physical_res_col",
            )
        } else {
            ("anal_sc_res_col", "anal_agg_res_col", "anal_res_col")
        };
        if matches!(scope, "base" | "body" | "derived" | "derived_compound") {
            // A literal or scalar subquery is independent of the outer row. The
            // first row-dependent item determines whether an ungrouped aggregate is legal.
            let source = if scope == "base" {
                "anal_base_rel"
            } else {
                &source
            };
            // These lists end before FROM. Outer base and derived scopes stay
            // bound to physical catalog columns; only CTE bodies open `anal_`.
            let fields = if matches!(scope, "base" | "derived" | "derived_compound") {
                "anal_base_"
            } else {
                "anal_body_"
            };
            if matches!(scope, "body" | "base") {
                let _ = writeln!(out, "{fields}neutral: ( literal_value | {family}_sc_query_scalar ) col_alias_opt");
                for (class, item) in [("sc", scalar), ("agg", aggregate)] {
                    emit_independent_projection(out, &format!("{fields}{class}_independent"), item, &format!("{fields}neutral"));
                }
            }
            if wide_read {
                let source = if scope == "base" { "one" } else { wide_source };
                let _ = writeln!(out, "{prefix}independent: K_SELECT SELECT_MODIFIER? ( {fields}sc_independent K_FROM aw_{source}_s | {fields}agg_independent K_FROM aw_{source}_a )");
            } else {
                let _ = writeln!(out, "{prefix}independent: K_SELECT SELECT_MODIFIER? ( {fields}sc_independent K_FROM {source} {prefix}tail | {fields}agg_independent K_FROM {source} {prefix}agg_tail )");
            }
        }
        if matches!(scope, "base" | "body") && wildcard_seen {
            let mut unseen = relations
                .iter()
                .filter(|rel| !rel.unscoped_wildcard_seen)
                .map(|rel| rel.tbl_term_name.as_str())
                .collect::<Vec<_>>();
            if scope == "body" {
                unseen.push("CTE_NAME");
            }
            if wide_read {
                let _ = write!(out, "{prefix}wild_from: K_FROM aw_{wide_source}_wild");
            } else {
            let _ = write!(out, "{prefix}wild_from: K_FROM {relation} ( {filter} ({group})? {prefix}end | {group} {prefix}end )");
            if multiple {
                let _ = write!(out, " | K_FROM {joined_source} {prefix}tail");
            }
            if !unseen.is_empty() {
                let _ = write!(
                    out,
                    " | K_FROM ({}) anal_alias? {prefix}tail",
                    unseen.join(" | ")
                );
            }
            }
            out.push('\n');
            emit_wildcard_gated_mealy_select(
                out,
                &format!("{prefix}stmt"),
                &prefix,
                &format!("{family}_sc_select_value col_alias_opt"),
                &format!(r#"( "*" | {} )"#, qualified_wildcard(wide_read, fused)),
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
    if wide_read {
        let grammar = out.split_off(start);
        named::protect_frame_updates(out, &grammar);
    }
}
