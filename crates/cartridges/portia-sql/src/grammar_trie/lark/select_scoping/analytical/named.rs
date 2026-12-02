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

/// A wide analytical frame carries the *visible spelling*, including a catalog
/// name introduced by AS. The source's original name disappears when aliased.
pub(super) fn emit_wide(out: &mut String, relations: &[CompiledReadRelationSpec], dialect: super::SqlDialectKind) {
    use super::super::PhysicalScope;
    use super::{ScopedColumnTyping, emit_full_scoped_select_exprs};
    let mut qualified = vec![r#"( OPEN_QUALIFIER_IDENT "." ) %if le(_, 0xffffffffffffffff)"#.to_owned()];
    for (i, rel) in relations.iter().enumerate() {
        let table = &rel.tbl_term_name;
        let _ = writeln!(out, "WIDE_IMPLICIT_ALIAS_{i}: IMPLICIT_ALIAS & ( /[ \\n]/ {table} )\nwide_alias_decl_{i}: K_AS {table} | WIDE_IMPLICIT_ALIAS_{i}");
        qualified.push(format!(r#"( {table} "." ) %if bit_set({i})"#));
    }
    let _ = writeln!(out, "aw_leaf_dot::_: {}", qualified.join(" | "));
    out.push_str("AW_OPEN_IMPLICIT: IMPLICIT_ALIAS & ( /[ \\n]/ OPEN_QUALIFIER_IDENT )\naw_alias: K_AS OPEN_QUALIFIER_IDENT | AW_OPEN_IMPLICIT\naw_aliased: table_name aw_alias\naw_derived_query: \"(\" ( anal_plain_stmt | anal_compound ) \")\"\naw_derived: aw_derived_query aw_alias?\naw_cte: ANAL_OPEN_CTE aw_alias?\n");
    let mut template = String::new();
    let col = "aw_leaf_dot? any_name".to_owned();
    let typing = ScopedColumnTyping {
        dialect, physical_scope: Some(PhysicalScope::WideFrame),
        num_col_ref_rhs: None, non_num_col_ref_rhs: Some(col.clone()),
        text_col_ref_rhs: Some(col), bool_col_ref_rhs: None,
    };
    emit_full_scoped_select_exprs(&mut template, "aw_", "aw_sc_", &typing, r#"aw_leaf_dot "*""#, true);
    template.push_str(concat!(
        "aw_on: K_ON aw_sc_expr | anal_using\n",
        "aw_where: K_WHERE aw_sc_expr\n",
        "aw_group: K_GROUP K_BY aw_sc_proj_expr ( \",\" aw_sc_proj_expr )* ( K_HAVING aw_expr )?\n",
        "aw_order: K_ORDER K_BY aw_ordering_term ( \",\" aw_ordering_term )*\n",
        "aw_s: aw_where? aw_group? aw_order? limit_tail?\n",
        "aw_a: aw_where? ( aw_group | K_HAVING aw_agg_having_expr )? aw_order? limit_tail?\n",
        "aw_g: aw_where? aw_group aw_order? limit_tail?\n",
        "aw_w: ( aw_where aw_group? | aw_group ) aw_order? limit_tail?\n",
        "aw_so: aw_where? aw_group? aw_order limit_tail?\n",
        "aw_ao: aw_where? ( aw_group | K_HAVING aw_agg_having_expr )? aw_order limit_tail?\n",
        "aw_where_only: aw_where?\n",
        "aw_end: aw_order? limit_tail?\n",
    ));
    super::super::super::scoped_rules::inherit_parameter(
        out, &template, "aw_", |name| name == "aw_leaf_dot" || name.starts_with("pne_nested_"),
        |name| matches!(name, "aw_on" | "aw_s" | "aw_a" | "aw_g" | "aw_w" | "aw_so" | "aw_ao" | "aw_where_only" | "aw_end"),
    );
    // Each projection class returns to the clause tail inside its actual FROM
    // frame. Inner alias/derived scopes inherit the outer names for correlation.
    use super::joins::{Chain, Prefix, RequiredAlias, ScopedDeclarations, Sources};
    let packed = relations.len() <= HOPS_BIT as usize;
    if packed {
        emit_compact_hops(out, relations);
    }
    for (key, first_bare, first_other, first_decl, later_other, later_decl, max, required, alias, inherit, ends) in [
        ("bare", true, None, None, None, None, 0, 0, RequiredAlias::None, false, &["so", "ao"][..]),
        ("one", true, Some("aw_aliased"), Some("table_name"), None, None, 0, 0, RequiredAlias::None, false, &["s", "a", "g"][..]),
        ("alias", false, Some("aw_aliased"), Some("table_name"), None, None, 0, 0, RequiredAlias::None, false, &["s", "a", "g", "w"][..]),
        ("phys", true, Some("aw_aliased"), Some("table_name"), Some("aw_aliased"), Some("table_name"), super::MAX_JOIN_HOPS, 0, RequiredAlias::None, false, &["s", "a", "g"][..]),
        ("body", true, Some("aw_aliased | aw_cte"), Some("table_name | ANAL_OPEN_CTE"), Some("aw_aliased | aw_cte"), Some("table_name | ANAL_OPEN_CTE"), super::MAX_JOIN_HOPS, 0, RequiredAlias::None, false, &["s", "a", "g"][..]),
        ("derived", false, Some("aw_derived"), Some("aw_derived_query"), Some("aw_aliased | aw_derived"), Some("table_name | aw_derived_query"), super::MAX_JOIN_HOPS, 0, RequiredAlias::None, false, &["s", "a", "g"][..]),
        ("joined", true, Some("aw_aliased"), Some("table_name"), Some("aw_aliased"), Some("table_name"), super::MAX_JOIN_HOPS, 1, RequiredAlias::Anywhere, false, &["s", "a", "g"][..]),
        ("ctesingle", true, Some("aw_aliased | aw_cte"), Some("table_name | ANAL_OPEN_CTE"), None, None, 0, 0, RequiredAlias::None, false, &["where_only", "w"][..]),
        ("inner", true, Some("aw_aliased | aw_derived"), Some("table_name | aw_derived_query"), Some("aw_aliased | aw_derived"), Some("table_name | aw_derived_query"), super::MAX_JOIN_HOPS, 0, RequiredAlias::Second, true, &["s", "a", "g", "where_only"][..]),
    ] {
        let chain = Chain {
            first: Sources { bare: first_bare, other: first_other },
            later: Sources { bare: true, other: later_other },
            alias, constraint: "wide_anal_on", cross: key != "inner", max,
        };
        let prefix = Prefix { first_unread: None, required, leading: 0, constraint: "wide_anal_on" };
        let decl = ScopedDeclarations { first: first_decl, later: later_decl, inherit_outer: inherit };
        for &end in ends {
            let entry = format!("aw_{key}_{end}");
            if packed {
                emit_compact_entry(out, &entry, key, end, max);
            } else {
                chain.emit_scoped(out, &entry, relations, prefix, Some(&format!("aw_{end}")), decl);
            }
        }
    }
    out.push_str("wide_anal_on::_: aw_on::_ %if le(_, 0xffffffffffffffff)\n");
    if relations.iter().any(|rel| rel.unscoped_wildcard_seen) {
        let mut fresh = Vec::new();
        let mut joined = vec!["( aw_aliased | aw_cte ) aw_body_s_1::0".to_owned()];
        let mut declared = Vec::new();
        for (i, rel) in relations.iter().enumerate() {
            let bit = 1_u64 << i;
            joined.push(format!("{} aw_body_s_1::{bit:#x}", rel.tbl_term_name));
            declared.push(format!("wide_alias_decl_{i} aw_body_s_1::{bit:#x}"));
            if !rel.unscoped_wildcard_seen {
                fresh.push(format!("{} aw_s::{bit:#x}", rel.tbl_term_name));
            }
        }
        joined.push(format!("( table_name | ANAL_OPEN_CTE ) ( {} )", declared.join(" | ")));
        let unseen: Vec<_> = relations.iter().filter(|r| !r.unscoped_wildcard_seen)
            .map(|r| r.tbl_term_name.as_str()).collect();
        let mut base = vec!["aw_alias_w".to_owned()];
        base.extend(fresh.clone());
        let mut body = vec!["aw_ctesingle_w".to_owned(), "ANAL_UNSEEN_NAME aw_s::0".into()];
        body.extend(fresh);
        body.extend(joined);
        let aliases = (0..relations.len()).map(|i| format!("wide_alias_decl_{i} aw_s::{:#x}", 1_u64 << i)).collect::<Vec<_>>().join(" | ");
        let ending_aliases = (0..relations.len()).map(|i| format!("wide_alias_decl_{i} aw_end::{:#x}", 1_u64 << i)).collect::<Vec<_>>().join(" | ");
        let _ = writeln!(out, "aw_shadow_alias_end: aw_alias aw_end::0 | {ending_aliases}");
        let after_alias = format!("( aw_alias aw_s::0 | {aliases} )");
        if !unseen.is_empty() {
            let source = format!("( {} ) {after_alias}", unseen.join(" | "));
            base.push(source.clone());
            body.push(source);
        }
        body.push(format!("ANAL_UNSEEN_NAME {after_alias}"));
        let _ = writeln!(out, "aw_alias_wild: {}\naw_body_wild: {}", base.join(" | "), body.join(" | "));
    }
    out.push_str("wide_anal_alias_inner_scalar::_: anal_inner_head ( anal_inner_value col_alias_opt K_FROM aw_inner_s::_ | anal_inner_agg col_alias_opt K_FROM aw_inner_a::_ | anal_inner_group_agg col_alias_opt K_FROM aw_inner_g::_ ) %if le(_, 0xffffffffffffffff)\nwide_anal_alias_inner_exists::_: anal_inner_head anal_inner_item ( \",\" anal_inner_item ){0,5} K_FROM aw_inner_where_only::_ %if le(_, 0xffffffffffffffff)\n");
}

// Up to 53 visible names fit beside a three-bit remaining-hop count, a
// clause ending, a relation namespace and three flags. A larger catalog
// uses Chain's explicit control states and all 64 native bits for names.
const HOPS_BIT: u32 = 53;
const END_BIT: u32 = 56;
const SOURCE_BIT: u32 = 59;
const NEED_ALIAS: u32 = 61;
const NEED_JOIN: u32 = 62;
const WITH_ON: u32 = 63;
const ENDINGS: [&str; 8] = ["s", "a", "g", "w", "so", "ao", "where_only", "end"];

fn emit_compact_entry(out: &mut String, name: &str, key: &str, end: &str, max: usize) {
    let end = ENDINGS.iter().position(|&e| e == end).expect("analytical ending");
    let (source, first, needs_alias, needs_join) = match key {
        "bare" => (0, "bare", false, false),
        "alias" => (0, "alias", false, false),
        "one" | "phys" => (0, "physical", false, false),
        "body" | "ctesingle" => (1, "body", false, false),
        "derived" => (2, "derived", false, false),
        "joined" => (0, "physical", true, true),
        "inner" => (3, "inner", true, false),
        _ => unreachable!("analytical source shape"),
    };
    let control = ((max as u64) << HOPS_BIT) | ((end as u64) << END_BIT)
        | (source << SOURCE_BIT) | ((needs_alias as u64) << NEED_ALIAS)
        | ((needs_join as u64) << NEED_JOIN);
    if key == "inner" {
        let _ = writeln!(out, "{name}::_: aw_first_{first}::bit_or({control:#x}) %if le(_, 0xffffffffffffffff)");
    } else {
        let _ = writeln!(out, "{name}: aw_first_{first}::{control:#x}");
    }
}

fn emit_compact_hops(out: &mut String, relations: &[CompiledReadRelationSpec]) {
    let fields = (1u64 << relations.len()) - 1;
    let all = "le(_, 0xffffffffffffffff)";
    let mut first = Vec::new();
    let mut next = Vec::new();
    let mut declared = Vec::new();
    for (i, rel) in relations.iter().enumerate() {
        let consumed = format!("{} aw_after::set_bit({i})", rel.tbl_term_name);
        first.push(format!("( {consumed} ) %if {all}"));
        next.push(format!("( {consumed} ) %if bit_clear({i})"));
        declared.push(format!("( wide_alias_decl_{i} aw_after_alias::set_bit({i}) ) %if {all}"));
    }
    let _ = writeln!(out, "aw_first_bare::_: {}\naw_next_bare::_: {}\naw_declare::_: {}",
        first.join(" | "), next.join(" | "), declared.join(" | "));
    for (name, body) in [
        ("alias", "aw_aliased aw_after_alias::_ | table_name aw_declare::_"),
        ("cte", "aw_cte aw_after_alias::_ | ANAL_OPEN_CTE aw_declare::_"),
        ("derived", "aw_derived aw_after_alias::_ | aw_derived_query aw_declare::_"),
        ("physical", "aw_first_bare::_ | aw_first_alias::_"),
        ("body", "aw_first_physical::_ | aw_first_cte::_"),
        ("inner", "aw_first_physical::_ | aw_first_derived::_"),
    ] {
        let _ = writeln!(out, "aw_first_{name}::_: ( {body} ) %if {all}");
    }
    // If the first correlated source is bare, its second source must have
    // an alias. Other physical joins may defer the first alias to a later hop.
    let _ = writeln!(out, "aw_next_source::_: aw_first_alias::_ %if {all} | aw_next_bare::_ %if or(ne([{SOURCE_BIT}:{NEED_ALIAS}], 3), bit_clear({NEED_ALIAS})) | aw_first_cte::_ %if eq([{SOURCE_BIT}:{NEED_ALIAS}], 1) | aw_first_derived::_ %if ge([{SOURCE_BIT}:{NEED_ALIAS}], 2)");
    let _ = writeln!(out, "aw_join_op::_: ( JOIN_OP aw_next_source::set_bit({WITH_ON}) ) %if {all} | ( CROSS_JOIN aw_next_source::clear_bit({WITH_ON}) ) %if ne([{SOURCE_BIT}:{NEED_ALIAS}], 3)");
    let _ = writeln!(out, "aw_after_alias::_: aw_after::clear_bit({NEED_ALIAS}) %if {all}\naw_after::_: ( wide_anal_on::bit_and({fields:#x}) aw_resume::_ ) %if bit_set({WITH_ON}) | aw_resume::_ %if bit_clear({WITH_ON})");
    let mut resume = vec![format!("aw_join_op::decr([{HOPS_BIT}:{END_BIT}]) %if gt([{HOPS_BIT}:{END_BIT}], 0)")];
    for (i, ending) in ENDINGS.iter().enumerate() {
        resume.push(format!("aw_{ending}::bit_and({fields:#x}) %if and(eq([{END_BIT}:{SOURCE_BIT}], {i}), and(bit_clear({NEED_ALIAS}), or(bit_clear({NEED_JOIN}), lt([{HOPS_BIT}:{END_BIT}], {}))))", super::MAX_JOIN_HOPS));
    }
    let _ = writeln!(out, "aw_resume::_: {}", resume.join(" | "));
    let wildcard_join = ((super::MAX_JOIN_HOPS as u64) << HOPS_BIT)
        | (1u64 << SOURCE_BIT) | (1u64 << NEED_JOIN);
    let _ = writeln!(out, "aw_body_s_1::_: aw_resume::bit_or({wildcard_join:#x}) %if {all}");
}
