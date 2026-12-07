//! A catalog spelling used as a correlation name denotes the declared source.
//! Keep its column type, declaration and wildcard fence in the same production.
use super::super::mealy_heads::{emit_single_head_mealy_select, emit_wildcard_gated_mealy_select};
use super::CompiledReadRelationSpec;
use std::fmt::Write;

pub(super) fn emit(
    out: &mut String,
    relations: &[CompiledReadRelationSpec],
) {
    let mut aliases = Vec::new();
    let any_allowed = relations.iter().any(|source| source.allowed_single);
    for (i, alias) in relations.iter().enumerate() {
        let table = &alias.tbl_term_name;
        let p = format!("named_{i}");
        let _ = writeln!(out, "NAMED_IMPLICIT_{i}: \" \" {table}\n{p}_decl: K_AS {table} | NAMED_IMPLICIT_{i}");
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
            let _ = writeln!(out, "{scope}_field: {table} QUALIFIER_DOT ( {} )", columns.join(" | "));
            let mut scalars = vec![format!("{scope}_field")];
            let mut aggregates = vec![format!("count_open K_DISTINCT? {scope}_field \")\"")];
            if let Some(col) = &source.num_term_name {
                let _ = writeln!(out, "{scope}_numeric: {table} QUALIFIER_DOT {col} | NUM_FUNC1_OPEN {table} QUALIFIER_DOT {col} \")\"");
                scalars.push(format!("{scope}_numeric ( arg_arith_op ( {scope}_numeric | ADD_OP? NUMERIC_LITERAL ) ){{0,4}}"));
                aggregates.push(format!("agg_open K_DISTINCT? {table} QUALIFIER_DOT {col} \")\""));
            }
            if let Some(col) = &source.text_term_name {
                scalars.push(format!("STR_FUNC1_OPEN {table} QUALIFIER_DOT {col} \")\""));
            }
            let _ = writeln!(out, "{scope}_value: {}\n{scope}_agg_value: {}", scalars.join(" | "), aggregates.join(" | "));
            let _ = writeln!(out, "{scope}_scalar: {scope}_value col_alias_opt\n{scope}_agg: {scope}_agg_value col_alias_opt");
            let wildcard = format!("{table} QUALIFIED_STAR");
            let scalar = format!("{scope}_item");
            let aggregate = format!("{scope}_agg");
            let any = format!("{scope}_any");
            let _ = writeln!(out, "{scalar}: {scope}_scalar | {wildcard}\n{any}: {scalar} | {aggregate}");
            let _ = writeln!(out, "{scope}_from: K_FROM {actual} {p}_decl\n{scope}_where: K_WHERE {scope}_value ( cmp_op literal_value | IS_PRED )\n{scope}_group: K_GROUP K_BY {scope}_field ( \",\" {scope}_field ){{0,4}}\n{scope}_end: ( K_ORDER K_BY {scope}_field SORT_DIR? )? limit_tail?");
            let ordinary = format!("{scope}_ordinary_from");
            let agg_from = format!("{scope}_agg_from");
            let grouped = format!("{scope}_grouped_from");
            let _ = writeln!(out, "{ordinary}: {scope}_from {scope}_where? {scope}_group? {scope}_end\n{agg_from}: {scope}_from {scope}_where? ( {scope}_group ( K_ORDER K_BY {scope}_field SORT_DIR? )? )? limit_tail?\n{grouped}: {scope}_from {scope}_where? {scope}_group {scope}_end");
            let prefix = format!("{scope}_");
            if source.unscoped_wildcard_seen {
                let filtered = format!("{scope}_wild_from");
                let _ = writeln!(out, "{filtered}: {scope}_from {scope}_where {scope}_group? {scope}_end");
                emit_wildcard_gated_mealy_select(out, &scope, &prefix, &format!("{scope}_scalar"), &wildcard,
                    &aggregate, &any, &ordinary, &filtered, &agg_from, &grouped);
            } else {
                emit_single_head_mealy_select(out, &scope, &prefix, &scalar, &aggregate,
                    &any, &ordinary, &agg_from, &grouped);
            }
            aliases.push(scope);
        }
    }
    let _ = writeln!(out, "catalog_named_alias_stmt: {}", aliases.join(" | "));
}

/// A wide analytical frame carries the *visible spelling*, including a catalog
/// name introduced by AS. The source's original name disappears when aliased.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_wide(out: &mut String, relations: &[CompiledReadRelationSpec], schemas: &[&super::TableSchema],
    dialect: super::SqlDialectKind, partition: &super::super::SelectExprColumnPartition,
    unique: Option<&std::collections::BTreeSet<&str>>, has_catalog_columns: bool, allow_open: bool) {
    let mut qualified = vec!["( OPEN_QUALIFIER_IDENT QUALIFIER_DOT ) %if le(_, 0xffffffffffffffff)".to_owned()];
    let mut stars = vec!["( OPEN_QUALIFIER_IDENT QUALIFIED_STAR ) %if le(_, 0xffffffffffffffff)".to_owned()];
    for (i, rel) in relations.iter().enumerate() {
        let table = &rel.tbl_term_name;
        let _ = writeln!(out, "WIDE_IMPLICIT_ALIAS_{i}: IMPLICIT_ALIAS & ( \" \" {table} )\nwide_alias_decl_{i}: K_AS {table} | WIDE_IMPLICIT_ALIAS_{i}");
        qualified.push(format!("( {table} QUALIFIER_DOT ) %if bit_set({i})"));
        stars.push(format!("( {table} QUALIFIED_STAR ) %if bit_set({i})"));
    }
    let _ = writeln!(out, "aw_leaf_dot::_: {}\naw_leaf_star::_: {}", qualified.join(" | "), stars.join(" | "));
    // A qualified known field is a single lexer token on a wide catalog.
    // Keep that boundary for both wildcard and ordinary projections.
    out.push_str(r#"AW_CATALOG_STAR: SCHEMA_TABLE_IDENT /\.\*/
AW_PROJECTED_FIELD: SCHEMA_TABLE_IDENT /\.[ \n]?/ ( IDENTIFIER | QUOTED_IDENT )
"#);
    out.push_str("AW_OPEN_IMPLICIT: IMPLICIT_ALIAS & ( \" \" OPEN_QUALIFIER_IDENT )\naw_alias: K_AS OPEN_QUALIFIER_IDENT | AW_OPEN_IMPLICIT\naw_aliased: table_name aw_alias\naw_derived_query: \"(\" anal_flat_source_stmt \")\"\naw_derived: aw_derived_query aw_alias?\naw_derived_compound_query: \"(\" anal_flat_compound \")\"\naw_derived_compound: aw_derived_compound_query aw_alias?\naw_cte: CTE_NAME aw_alias?\n");
    emit_post_expressions(out, relations, schemas, dialect, partition, unique, has_catalog_columns, allow_open);
    emit_inner_predicate(out, has_catalog_columns, relations.len());
    // Each projection class returns to the clause tail inside its actual FROM
    // frame. Inner sources inherit the outer names for correlation.
    use super::joins::{Chain, Prefix, RequiredAlias, ScopedDeclarations, Sources};
    let any_untyped = relations.iter().any(|r| r.untyped_any);
    let packed = relations.len()
        <= if any_untyped {
            NEED_UNTYPED as usize
        } else {
            HOPS_BIT as usize
        };
    if packed {
        emit_compact_hops(out, relations, unique.is_some_and(|u| !u.is_empty()));
    }
    let bare = Sources { bare: true, aliased: false, other: None };
    let physical = Sources { aliased: true, ..bare };
    let alias_only = Sources { bare: false, ..physical };
    let body = Sources { other: Some("aw_cte"), ..physical };
    let derived = Sources { bare: false, aliased: false, other: Some("aw_derived") };
    let derived_compound = Sources { other: Some("aw_derived_compound"), ..derived };
    for (key, first, first_decl, later, later_decl, max, required, alias, inherit, ends) in [
        ("bare", bare, None, bare, None, 0, 0, RequiredAlias::None, false, &["so", "ao"][..]),
        ("one", physical, Some("table_name"), bare, None, 0, 0, RequiredAlias::None, false, &["s", "a", "g"][..]),
        ("alias", alias_only, Some("table_name"), bare, None, 0, 0, RequiredAlias::None, false, &["s", "a", "g", "w"][..]),
        ("phys", physical, Some("table_name"), physical, Some("table_name"), super::MAX_JOIN_HOPS, 0, RequiredAlias::None, false, &["s", "a", "g"][..]),
        ("body", body, Some("table_name | CTE_NAME"), body, Some("table_name | CTE_NAME"), super::MAX_JOIN_HOPS, 0, RequiredAlias::None, false, &["s", "a", "g"][..]),
        ("derived", derived, Some("aw_derived_query"), physical, Some("table_name"), super::MAX_JOIN_HOPS, 0, RequiredAlias::None, false, &["s", "a", "g"][..]),
        ("derived_compound", derived_compound, Some("aw_derived_compound_query"), physical, Some("table_name"), super::MAX_JOIN_HOPS, 0, RequiredAlias::None, false, &["s", "a", "g"][..]),
        ("joined", physical, Some("table_name"), physical, Some("table_name"), super::MAX_JOIN_HOPS, 1, RequiredAlias::Anywhere, false, &["s", "a", "g", "ao"][..]),
        ("distinct", physical, Some("table_name"), physical, Some("table_name"), super::MAX_JOIN_HOPS, 1, RequiredAlias::Anywhere, false, &["s", "a", "g", "ao"][..]),
        ("ctesingle", body, Some("table_name | CTE_NAME"), bare, None, 0, 0, RequiredAlias::None, false, &["where_only", "w"][..]),
        ("inner", physical, Some("table_name"), physical, Some("table_name"), super::MAX_JOIN_HOPS, 0, RequiredAlias::Second, true, &["s", "a", "g", "where_only"][..]),
    ] {
        if key == "inner" && !has_catalog_columns {
            continue;
        }
        let (ending, constraint) = match key {
            "joined" => ("ar", "wide_anal_repeat_on"),
            "distinct" => ("at", "wide_anal_join_on"),
            "alias" | "bare" | "phys" | "one" | "derived" | "derived_compound" => {
                ("ap", "wide_anal_phys_on")
            }
            "inner" => ("wi", "wide_anal_inner_on"),
            _ => ("aw", "wide_anal_on"),
        };
        let chain = Chain {
            first, later,
            alias, constraint, cross: key != "inner", max,
        };
        let prefix = Prefix { first_unread: None, required, leading: 0, constraint };
        let decl = ScopedDeclarations { first: first_decl, later: later_decl, inherit_outer: inherit, ..Default::default() };
        for &end in ends {
            let entry = format!("aw_{key}_{end}");
            if packed && key == "alias" {
                emit_single_alias_source(out, &entry, end, relations);
            } else if packed {
                emit_compact_entry(out, &entry, key, end, max);
            } else {
                let source = if inherit { format!("{entry}_source") } else { entry.clone() };
                chain.emit_scoped(out, &source, relations, prefix, Some(&format!("{ending}_{end}")), decl);
                if inherit {
                    let shadow = super::super::nested::outer_shadow_entries(out, &entry, &source, relations.len(), max);
                    let _ = writeln!(out, "{entry}::_: {shadow}::_ %if le(_, 0xffffffffffffffff)");
                }
            }
        }
    }
    if packed && any_untyped {
        for end in ["s", "a", "g", "ao"] {
            let entry = format!("aw_untyped_{end}");
            emit_compact_entry(out, &entry, "untyped", end, super::MAX_JOIN_HOPS);
        }
    }
    out.push_str("wide_anal_on::_: aw_on::_ %if le(_, 0xffffffffffffffff)\nwide_anal_join_on::_: at_on::_ %if le(_, 0xffffffffffffffff)\nwide_anal_repeat_on::_: ar_on::_ %if le(_, 0xffffffffffffffff)\nwide_anal_phys_on::_: ap_on::_ %if le(_, 0xffffffffffffffff)\nwide_anal_inner_on::_: wi_on::_ %if le(_, 0xffffffffffffffff)\n");
    if relations.iter().any(|rel| rel.unscoped_wildcard_seen) {
        let unseen: Vec<_> = relations.iter().filter(|r| !r.unscoped_wildcard_seen)
            .map(|r| r.tbl_term_name.as_str()).collect();
        let bare = |end: &str| relations.iter().enumerate().filter(|(_, r)| !r.unscoped_wildcard_seen)
            .map(|(i, r)| format!("{} {end}::{:#x}", r.tbl_term_name, 1u64 << i)).collect::<Vec<_>>();
        let aliases = |end: &str| (0..relations.len()).map(|i| format!("wide_alias_decl_{i} {end}::{:#x}", 1_u64 << i)).collect::<Vec<_>>().join(" | ");
        let after_alias = |end: &str| format!("( aw_alias {end}::0 | {} )", aliases(end));
        let mut base = vec!["aw_alias_w".to_owned()];
        base.extend(bare("ap_s"));
        if !unseen.is_empty() {
            base.push(format!("( {} ) {}", unseen.join(" | "), after_alias("ap_s")));
        }
        let _ = writeln!(out, "aw_alias_wild: {}", base.join(" | "));
        if packed {
            emit_compact_wildcard_body(out, relations);
        } else {
            let mut body = vec!["aw_ctesingle_w".to_owned(), "CTE_NAME aw_s::0".into(), "( aw_aliased | aw_cte ) aw_body_s_1::0".into()];
            body.extend(bare("aw_s"));
            for (i, rel) in relations.iter().enumerate() {
                body.push(format!("{} aw_body_s_1::{:#x}", rel.tbl_term_name, 1u64 << i));
            }
            body.push(format!("( table_name | CTE_NAME ) ( {} )", aliases("aw_body_s_1")));
            if !unseen.is_empty() {
                body.push(format!("( {} ) {}", unseen.join(" | "), after_alias("aw_s")));
            }
            body.push(format!("CTE_NAME {}", after_alias("aw_s")));
            let _ = writeln!(out, "aw_body_wild: {}", body.join(" | "));
        }
    }
    if has_catalog_columns {
        out.push_str("wide_anal_alias_inner_scalar::_: anal_inner_head ( anal_inner_value col_alias_opt K_FROM aw_inner_s::_ | anal_inner_agg col_alias_opt K_FROM aw_inner_a::_ | anal_inner_group_agg col_alias_opt K_FROM aw_inner_g::_ ) %if le(_, 0xffffffffffffffff)\nwide_anal_alias_inner_exists::_: anal_inner_head anal_inner_item ( \",\" anal_inner_item ){0,5} K_FROM aw_inner_where_only::_ %if le(_, 0xffffffffffffffff)\n");
    }
}

// Up to 53 visible names fit beside a three-bit remaining-hop count, a
// clause ending, a relation namespace and three flags (52 when reserving a
// stub-witness flag bit). A larger catalog uses Chain's explicit control
// states and all 64 native bits for names.
const NEED_UNTYPED: u32 = 52;
const HOPS_BIT: u32 = 53;
pub(super) const MAX_DISTINCT_UNTYPED_RELATIONS: usize = (HOPS_BIT as usize) / 2;
pub(super) const MAX_WIDE_UNTYPED_ALIAS_RELATIONS: usize = NEED_UNTYPED as usize;
const END_BIT: u32 = 56;
const SOURCE_BIT: u32 = 59;
const NEED_ALIAS: u32 = 61;
const NEED_JOIN: u32 = 62;
const WITH_ON: u32 = 63;
const ENDINGS: [&str; 8] = ["s", "a", "g", "w", "so", "ao", "where_only", "end"];

/// A mandatory alias on a singleton goes directly to its fixed clause tail.
/// Predicting the generic JOIN continuation once for every prospective alias
/// exhausts the native item budget on wide catalogs with shared column names.
fn emit_single_alias_source(out: &mut String, entry: &str, end: &str, relations: &[CompiledReadRelationSpec]) {
    let tail = format!("anal_alias_to_{end}");
    let mut explicit = Vec::new();
    let mut implicit = Vec::new();
    for (index, relation) in relations.iter().enumerate() {
        let bit = 1u64 << index;
        explicit.push(format!("{} {tail}::{bit:#x}", relation.tbl_term_name));
        implicit.push(format!("WIDE_IMPLICIT_ALIAS_{index} {tail}::{bit:#x}"));
    }
    let _ = writeln!(out, "{entry}: table_name ( aw_alias {tail}::0 | K_AS {entry}_explicit | {entry}_implicit )");
    let _ = writeln!(out, "{entry}_explicit: {}\n{entry}_implicit: {}", explicit.join(" | "), implicit.join(" | "));
    let _ = writeln!(out, "{tail}::_: ap_{end}::_ %if le(_, 0xffffffffffffffff)");
}

/// A repeated wildcard on a physical source requires a filter, grouping or a
/// JOIN. Set the obligation on that first source, then use the ordinary JOIN
/// continuation. Multiple competing tails per table make the mask for a
/// shared table-name prefix needlessly expensive.
fn emit_compact_wildcard_body(out: &mut String, relations: &[CompiledReadRelationSpec]) {
    let fresh = ((super::MAX_JOIN_HOPS as u64) << HOPS_BIT) | (1u64 << SOURCE_BIT);
    let repeated = fresh | (1u64 << NEED_JOIN);
    let mut arms = Vec::new();
    for (i, rel) in relations.iter().enumerate() {
        let mut control = if rel.unscoped_wildcard_seen { repeated } else { fresh };
        if 3 * relations.len() <= HOPS_BIT as usize {
            control |= 1u64 << (relations.len() + i);
        }
        arms.push(format!("{} ( aw_resume::{:#x} | aw_wild_decl::{control:#x} )", rel.tbl_term_name, control | (1u64 << i)));
    }
    arms.push(format!("CTE_NAME ( aw_resume::{fresh:#x} | aw_wild_decl::{fresh:#x} )"));
    let _ = writeln!(out, "aw_body_wild: {}\naw_wild_decl::_: ( aw_alias aw_resume::_ | aw_declare::_ ) %if le(_, 0xffffffffffffffff)", arms.join(" | "));
}

/// A nested SELECT can reenter a pending analytical production while Lark
/// is compiling its body. The compiler represents such a recursion with an
/// unconditional placeholder; its optimizer only forwards an identity
/// argument. Apply each update on a private caller edge, then forward the
/// resulting word into the shared production, as for physical bind_constant.
pub(super) fn protect_frame_updates(out: &mut String, grammar: &str) {
    use super::super::super::scoped_rules::atoms;
    let mut edges = std::collections::BTreeMap::new();
    let mut owner = "";
    for line in grammar.lines() {
        if let Some((name, _)) = line.split_once(':') {
            let name = name.trim_end();
            if !name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') {
                owner = name;
            }
        }
        let mut cursor = 0;
        atoms(line, |word, token| {
            cursor += word.len();
            let updates = line[cursor..].strip_prefix("::").is_some_and(|rhs| !rhs.starts_with('_'));
            let frame = ["aw_", "ap_", "at_", "ar_", "wi_", "wide_anal_", "pne_nested_"].iter().any(|prefix| word.starts_with(prefix));
            if token && updates && frame {
                let id = edges.len();
                let edge = edges.entry((owner, word)).or_insert(id);
                let _ = write!(out, "aw_bind_{edge}");
            } else {
                out.push_str(word);
            }
        });
        out.push_str(&line[cursor..]);
        out.push('\n');
    }
    for ((_, target), id) in edges {
        let _ = writeln!(out, "aw_bind_{id}::_: {target}::_ %if le(_, 0xffffffffffffffff)");
    }
}

fn emit_inner_predicate(out: &mut String, has_catalog_columns: bool, width: usize) {
    // Correlated operands carry the visible physical qualifiers into each field.
    let mut template = String::from("wi_field: aw_leaf_dot? column_name\n");
    let core = super::super::super::PORTABLE_SQL_EXPR_CORE_LARK_GRAMMAR;
    for line in core.lines().filter(|line| ["anal_inner_atom ", "anal_inner_value ", "anal_inner_leaf ", "anal_inner_inside "].iter().any(|prefix| line.starts_with(*prefix))) {
        template.push_str(&line.replace("anal_inner_", "wi_").replace("physical_col", "wi_field"));
        template.push('\n');
    }
    template.push_str(concat!(
        "wi_cmp: wi_value wi_cmp_tail?\nwi_cmp_tail: cmp_op wi_value | IS_PRED | LIKE_OP wi_value | BETWEEN_OP wi_value K_AND wi_value | IN_OP ( pne_nested_scalar | wi_value ( \",\" wi_value )* ) \")\"\n",
        "wi_atom_pred: wi_cmp | EXISTS_OPEN pne_nested_exists \")\"\nwi_where: K_WHERE wi_pred\n",
        "wi_where_only: wi_where?\n",
        "wi_s: wi_where? aw_group? aw_order? limit_tail?\n",
        "wi_grp_ord: aw_group aw_order?\n",
        "wi_a_body: wi_grp_ord | K_HAVING aw_agg_having_expr\n",
        "wi_a: wi_where? wi_a_body? limit_tail?\n",
        "wi_g: wi_where? aw_group aw_order? limit_tail?\n",
    ));
    super::super::expr_family::emit_inherited_predicate(&mut template, "wi_pred", "wi_atom_pred", r#"wi_value wi_cmp_tail | EXISTS_OPEN pne_nested_exists ")" | K_TRUE | K_FALSE"#, width);
    let using = if has_catalog_columns { " | anal_using" } else { "" };
    let _ = writeln!(template, "wi_on: K_ON wi_pred{using}");
    super::super::super::scoped_rules::inherit_parameter(out, &template, "wi_",
        |rule| rule.starts_with("aw_") || rule.starts_with("pne_nested_"),
        |rule| matches!(rule, "wi_s" | "wi_a" | "wi_g" | "wi_where_only" | "wi_on"));
}

/// An open CTE can define new columns. A physical alias retains the catalog
/// type partition; a physical JOIN also requires bare columns to be unique.
/// Keep that distinction at the column leaves of a shared expression family.
#[allow(clippy::too_many_arguments)]
fn emit_post_expressions(out: &mut String, relations: &[CompiledReadRelationSpec], schemas: &[&super::TableSchema],
    dialect: super::SqlDialectKind, partition: &super::super::SelectExprColumnPartition,
    unique: Option<&std::collections::BTreeSet<&str>>, has_catalog_columns: bool, allow_open: bool) {
    use super::super::{PhysicalScope, SelectExprColumnPartition, SubqueryBudget};
    use super::super::super::numeric_exprs::{column_homonym_key, partition_columns_by_homonym};
    let types = match partition {
        SelectExprColumnPartition::AllUntyped => [None, Some("column_name"), Some("column_name"), None],
        SelectExprColumnPartition::Typed { num_term_def, non_num_term_def, text_term_def, bool_term_def } => [
            num_term_def.as_ref().map(|_| "num_column_name"),
            non_num_term_def.as_ref().map(|_| "non_num_column_name"),
            text_term_def.as_ref().map(|_| "text_column_name"),
            bool_term_def.as_ref().map(|_| "bool_column_name"),
        ],
    };
    let mut sets = partition_columns_by_homonym(schemas.iter().flat_map(|s| &s.columns), dialect);
    sets.strictly_non_numeric.extend(sets.homonym_mixed);
    let unique_sets = [sets.strictly_numeric, sets.strictly_non_numeric, sets.strictly_text, sets.strictly_boolean];
    let unique_terms = ["JOIN_UNIQ_NUM_COL_IDENT", "JOIN_UNIQ_NON_NUM_COL_IDENT", "JOIN_UNIQ_STR_COL_IDENT", "JOIN_UNIQ_BOOL_COL_IDENT"];
    let any_untyped = relations.iter().any(|r| r.untyped_any);
    let packed = relations.len()
        <= if any_untyped {
            NEED_UNTYPED as usize
        } else {
            HOPS_BIT as usize
        };
    let can_track_distinct_untyped = packed && 2 * relations.len() <= NEED_UNTYPED as usize;
    let shared_untyped_bit =
        (packed && !can_track_distinct_untyped && relations.len() < NEED_UNTYPED as usize)
            .then_some(NEED_UNTYPED - 1);
    let untyped_indices: Vec<usize> = relations
        .iter()
        .enumerate()
        .filter_map(|(u, r)| (r.untyped_any && u < u64::BITS as usize).then_some(u))
        .collect();
    let emit_untyped_dot = has_catalog_columns && !untyped_indices.is_empty();
    if emit_untyped_dot {
        let untyped_guard = if can_track_distinct_untyped {
            let mut bits = untyped_indices.iter().map(|&u| u + relations.len());
            let first = bits.next().expect("non-empty untyped_indices");
            bits.fold(format!("bit_set({first})"), |g, bit| {
                format!("or(bit_set({bit}), {g})")
            })
        } else if let Some(b) = shared_untyped_bit {
            format!("bit_set({b})")
        } else {
            let mut bits = untyped_indices.iter().copied();
            let first = bits.next().expect("non-empty untyped_indices");
            bits.fold(format!("bit_set({first})"), |g, bit| {
                format!("or(bit_set({bit}), {g})")
            })
        };
        let _ = writeln!(
            out,
            "aw_leaf_untyped::_: ( aw_leaf_dot::_ any_name ) %if {untyped_guard}"
        );
    }
    let mut families: [Vec<Option<String>>; 4] = Default::default();
    for (i, kind) in ["num", "other", "text", "bool"].into_iter().enumerate() {
        let open = matches!(i, 1 | 2).then_some("aw_leaf_dot? any_name".to_owned());
        let single = if dialect == super::SqlDialectKind::Postgres {
            types[i].map(|c| format!("aw_leaf_dot? {c}"))
        } else {
            matches!(i, 1 | 2).then_some("aw_leaf_dot? column_name".to_owned())
        };
        let mut joined: Vec<_> = types[i].into_iter().map(|c| format!("aw_leaf_dot {c}")).collect();
        // Homonyms can have different types in different physical relations.
        // Qualifying the name recovers its exact per-table column partition.
        let mut qualified = Vec::new();
        for (ordinal, rel) in relations.iter().enumerate() {
            let term = match i {
                0 => rel.num_term_name.as_deref(),
                1 | 2 if rel.untyped_any => Some("any_name"),
                1 => rel.non_num_term_name.as_deref(),
                2 => rel.text_term_name.as_deref(),
                _ => rel.bool_term_name.as_deref(),
            };
            if let Some(term) = term {
                qualified.push(format!("( {} QUALIFIER_DOT {term} ) %if bit_set({ordinal})", rel.tbl_term_name));
            }
        }
        if !qualified.is_empty() {
            let leaf = format!("aw_leaf_qualified_{kind}");
            let _ = writeln!(out, "{leaf}::_: {}", qualified.join(" | "));
            joined.push(leaf);
        }
        let mut rep = joined.clone();
        if emit_untyped_dot && matches!(i, 1 | 2) {
            rep.push("aw_leaf_untyped".to_owned());
        }
        let repeated = (!rep.is_empty()).then(|| rep.join(" | "));
        if unique.is_some_and(|names| unique_sets[i].iter().any(|c| names.contains(column_homonym_key(c, dialect).as_str())))
            && (untyped_indices.is_empty() || can_track_distinct_untyped)
        {
            if untyped_indices.is_empty() {
                joined.push(unique_terms[i].to_owned());
            } else {
                let mut guard_bits = untyped_indices
                    .iter()
                    .flat_map(|&u| [u, u + relations.len()]);
                let first_bit = guard_bits.next().expect("non-empty untyped_indices");
                let guard = guard_bits.fold(format!("bit_clear({first_bit})"), |g, bit| {
                    format!("and(bit_clear({bit}), {g})")
                });
                let leaf = format!("aw_leaf_unique_{kind}");
                let _ = writeln!(out, "{leaf}::_: {} %if {guard}", unique_terms[i]);
                joined.push(leaf);
            }
        }
        let choices = [open, single, (!joined.is_empty()).then(|| joined.join(" | ")), repeated];
        if packed {
            let leaf = format!("aw_leaf_{kind}");
            let mut arms = Vec::new();
            for (style, body) in choices.into_iter().enumerate() {
                if let Some(body) = body {
                    let rhs = body.replace("aw_leaf_dot", "aw_leaf_dot::_");
                    let rhs = rhs.replace("aw_leaf_untyped", "aw_leaf_untyped::_");
                    let rhs = rhs.replace(&format!("aw_leaf_qualified_{kind}"), &format!("aw_leaf_qualified_{kind}::_"));
                    let rhs = rhs.replace(&format!("aw_leaf_unique_{kind}"), &format!("aw_leaf_unique_{kind}::_"));
                    arms.push(format!("( {rhs} ) %if eq([62:64], {style})"));
                }
            }
            if arms.is_empty() {
                families[0].push(None);
            } else {
                let _ = writeln!(out, "{leaf}::_: {}", arms.join(" | "));
                families[0].push(Some(leaf));
            }
        } else {
            for (family, choice) in families.iter_mut().zip(choices) {
                family.push(choice);
            }
        }
    }
    for (style, (prefix, columns)) in ["aw", "ap", "at", "ar"].into_iter().zip(families).enumerate() {
        if columns.is_empty() {
            for ending in ENDINGS.into_iter().chain(["on"]) {
                let _ = writeln!(out, "{prefix}_{ending}::_: aw_{ending}::bit_or({:#x}) %if le(_, 0xffffffffffffffff)", (style as u64) << 62);
            }
            continue;
        }
        let [num_col_ref_rhs, non_num_col_ref_rhs, text_col_ref_rhs, bool_col_ref_rhs]: [Option<String>; 4] = columns.try_into().unwrap_or_else(|_| unreachable!("four column types"));
        let typing = super::ScopedColumnTyping {
            dialect,
            physical_scope: Some(PhysicalScope::WideFrame { width: relations.len(), allow_open }),
            num_col_ref_rhs, non_num_col_ref_rhs, text_col_ref_rhs, bool_col_ref_rhs,
        };
        let mut template = String::new();
        super::emit_full_scoped_select_exprs(&mut template, &format!("{prefix}_"), &format!("{prefix}_sc_"), &typing, "aw_leaf_star", true);
        let group_key = format!("{prefix}_group_key");
        let order_key = format!("{prefix}_order_key");
        let output_name = if has_catalog_columns { "AJ_OUTPUT_NAME" } else { "any_name" };
        let using = if has_catalog_columns { " | anal_using" } else { "" };
        let _ = writeln!(template, "{group_key}: {prefix}_sc_proj_expr | {output_name}\n{order_key}: {prefix}_ordering_term | {output_name} SORT_DIR?");
        let _ = writeln!(template, "{prefix}_on: K_ON {prefix}_sc_expr{using}\n{prefix}_where: K_WHERE {prefix}_sc_expr\n{prefix}_group: K_GROUP K_BY {group_key} ( \",\" {group_key} )* ( K_HAVING {prefix}_expr )?\n{prefix}_order: K_ORDER K_BY {order_key} ( \",\" {order_key} )*");
        for (name, tail) in [("s", "where? group? order?"), ("g", "where? group order?"), ("w", "( where group? | group ) order?"), ("so", "where? group? order"), ("end", "order?")] {
            let body = tail.split(' ').map(|w| if w.as_bytes()[0].is_ascii_lowercase() { format!("{prefix}_{w}") } else { w.to_owned() }).collect::<Vec<_>>().join(" ");
            let _ = writeln!(template, "{prefix}_{name}: {body} limit_tail?");
        }
        let ao_body = if has_catalog_columns {
            format!(
                "{prefix}_group {prefix}_order | K_HAVING {prefix}_agg_having_expr K_ORDER K_BY {output_name} SORT_DIR? | K_ORDER K_BY {output_name} SORT_DIR?"
            )
        } else {
            format!("{prefix}_group {prefix}_order")
        };
        let _ = writeln!(
            template,
            concat!(
                "{prefix}_grp_ord: {prefix}_group {prefix}_order?\n",
                "{prefix}_ao_body: {ao_body}\n",
                "{prefix}_a_body: {prefix}_grp_ord | K_HAVING {prefix}_agg_having_expr\n",
                "{prefix}_a: {prefix}_where? {prefix}_a_body? limit_tail?\n",
                "{prefix}_ao: {prefix}_where? {prefix}_ao_body limit_tail?"
            ),
            prefix = prefix,
            ao_body = ao_body,
        );
        let _ = writeln!(template, "{prefix}_where_only: {prefix}_where?");
        if packed {
            let fields = (1u64 << relations.len()) - 1;
            template = template.replace("pne_nested_", "aw_nested_");
            for budget in SubqueryBudget::ALL {
                let depth = budget.prefix();
                for k in ["scalar", "exists"] {
                    let _ = writeln!(out, "aw_nested_{depth}{k}::_: pne_nested_{depth}{k}::bit_and({fields:#x}) %if le(_, 0xffffffffffffffff)");
                }
            }
        }
        let tag = format!("{prefix}_");
        super::super::super::scoped_rules::inherit_parameter(out, &template, &tag,
            |name| name.starts_with("aw_leaf_") || name.starts_with("pne_nested_") || name.starts_with("aw_nested_"),
            |name| name.strip_prefix(&tag).is_some_and(|suffix| suffix == "on" || ENDINGS.contains(&suffix)));
    }
}

fn emit_compact_entry(out: &mut String, name: &str, key: &str, end: &str, max: usize) {
    let end = ENDINGS.iter().position(|&e| e == end).expect("analytical ending");
    let (source, first, needs_alias, needs_join, needs_untyped) = match key {
        "bare" => (0, "bare", false, false, false),
        "alias" => (0, "alias", false, false, false),
        "one" | "phys" => (0, "physical", false, false, false),
        "body" | "ctesingle" => (1, "body", false, false, false),
        "derived" | "derived_compound" => (2, key, false, false, false),
        "joined" => (0, "physical", true, true, false),
        "untyped" => (0, "physical", true, true, true),
        "distinct" => (0, "distinct", true, true, false),
        "inner" => (3, "inner", true, false, false),
        _ => unreachable!("analytical source shape"),
    };
    let end = match (key, end) {
        ("distinct", 5) => 6,
        ("joined" | "untyped", 5) => 7,
        ("joined" | "untyped", e) => e + 3,
        (_, e) => e,
    };
    let control = ((needs_untyped as u64) << NEED_UNTYPED)
        | ((max as u64) << HOPS_BIT)
        | ((end as u64) << END_BIT)
        | (source << SOURCE_BIT)
        | ((needs_alias as u64) << NEED_ALIAS)
        | ((needs_join as u64) << NEED_JOIN);
    if key == "inner" {
        let _ = writeln!(out, "{name}::_: aw_first_{first}::bit_or({control:#x}) %if le(_, 0xffffffffffffffff)");
    } else {
        let _ = writeln!(out, "{name}: aw_first_{first}::{control:#x}");
    }
}

fn emit_compact_hops(out: &mut String, relations: &[CompiledReadRelationSpec], has_unique_columns: bool) {
    let n = relations.len();
    let any_untyped = relations.iter().any(|r| r.untyped_any);
    let fields = (1u64 << n) - 1;
    let distinct_fields = if 2 * n <= HOPS_BIT as usize {
        (1u64 << (2 * n)) - 1
    } else {
        fields
    };
    let track_untyped_occ = 2 * n <= NEED_UNTYPED as usize;
    let shared_untyped_bit = (!track_untyped_occ && n < NEED_UNTYPED as usize).then_some(NEED_UNTYPED - 1);
    let ar_fields = if track_untyped_occ {
        distinct_fields
    } else if let Some(b) = shared_untyped_bit {
        fields | (1u64 << b)
    } else {
        fields
    };
    let all = "le(_, 0xffffffffffffffff)";
    let mut first = Vec::new();
    let mut next = Vec::new();
    let mut explicit = Vec::new();
    let mut implicit = Vec::new();
    let mut actual = Vec::new();
    let mut aliases = Vec::new();
    let tracked = 3 * n <= HOPS_BIT as usize;
    for (i, rel) in relations.iter().enumerate() {
        let table = &rel.tbl_term_name;
        let after_bare = if rel.untyped_any {
            "aw_untyped_after"
        } else {
            "aw_after"
        };
        let alias_tail = if rel.untyped_any {
            "aw_untyped_alias_tail"
        } else {
            "aw_alias_tail"
        };
        if tracked {
            // Outer correlation contributes only visible-name bits at entry.
            let mask = (1u64 << i) | (1u64 << (n + i));
            first.push(format!("( {table} {after_bare}::bit_or({mask:#x}) ) %if {all}"));
            for (guard, update) in super::joins::occurrence_updates(n, i, true) {
                next.push(format!("( {table} {after_bare}::{update} ) %if {guard}"));
            }
            for (guard, update) in super::joins::occurrence_updates(n, i, false) {
                aliases.push(format!("( {table} {alias_tail}::{update} ) %if {guard}"));
            }
        } else {
            let extra = if !rel.untyped_any {
                0
            } else if track_untyped_occ {
                1u64 << (n + i)
            } else if let Some(b) = shared_untyped_bit {
                1u64 << b
            } else {
                0
            };
            let consumed = if extra != 0 {
                let mask = (1u64 << i) | extra;
                format!("{table} {after_bare}::bit_or({mask:#x})")
            } else {
                format!("{table} {after_bare}::set_bit({i})")
            };
            first.push(format!("( {consumed} ) %if {all}"));
            next.push(format!("( {consumed} ) %if bit_clear({i})"));
            if any_untyped {
                let alias_arg = if !rel.untyped_any {
                    "_".to_owned()
                } else if track_untyped_occ {
                    format!("set_bit({})", n + i)
                } else if let Some(b) = shared_untyped_bit {
                    format!("set_bit({b})")
                } else {
                    "_".to_owned()
                };
                aliases.push(format!("( {table} {alias_tail}::{alias_arg} ) %if {all}"));
            }
        }
        explicit.push(format!("( {} aw_after_alias::set_bit({i}) ) %if {all}", rel.tbl_term_name));
        implicit.push(format!("( WIDE_IMPLICIT_ALIAS_{i} aw_after_alias::set_bit({i}) ) %if {all}"));
        if 2 * n <= HOPS_BIT as usize && !(has_unique_columns && rel.untyped_any) {
            // Physical occurrence and visible spelling differ after AS. The
            // distinct-source branch uses both masks when they fit, so a
            // globally unique bare column cannot refer to two occurrences.
            // Undescribed stubs (`untyped_any`) stay on the qualified `aq`/`au` path.
            let visited = i + n;
            let both = (1u64 << i) | (1u64 << visited);
            actual.push(format!("( {} aw_after::bit_or({both:#x}) ) %if and(bit_clear({i}), bit_clear({visited})) | ( {} aw_distinct_alias::set_bit({visited}) ) %if bit_clear({visited})", rel.tbl_term_name, rel.tbl_term_name));
        }
    }
    let _ = writeln!(out, "aw_first_bare::_: {}\naw_next_bare::_: {}", first.join(" | "), next.join(" | "));
    // AS has the same spelling for every declaration. Consume it before
    // predicting a catalog name to keep that whole set out of the source row.
    let _ = writeln!(out, "aw_declare::_: ( K_AS aw_explicit::_ | aw_implicit::_ ) %if {all}\naw_explicit::_: {}\naw_implicit::_: {}", explicit.join(" | "), implicit.join(" | "));
    let _ = writeln!(out, "aw_alias_tail::_: ( aw_alias aw_after_alias::_ | aw_declare::_ ) %if {all}");
    if any_untyped {
        let _ = writeln!(
            out,
            "aw_untyped_after::_: aw_after::clear_bit({NEED_UNTYPED}) %if {all}\naw_untyped_alias_tail::_: aw_alias_tail::clear_bit({NEED_UNTYPED}) %if {all}"
        );
    }
    if tracked || any_untyped {
        let _ = writeln!(out, "aw_first_alias::_: {}", aliases.join(" | "));
    } else {
        let _ = writeln!(out, "aw_first_alias::_: table_name aw_alias_tail::_ %if {all}");
    }
    for (name, body) in [
        ("cte", "aw_cte aw_after_alias::_ | CTE_NAME aw_declare::_"),
        ("derived", "aw_derived aw_after_alias::_ | aw_derived_query aw_declare::_"),
        ("derived_compound", "aw_derived_compound aw_after_alias::_ | aw_derived_compound_query aw_declare::_"),
        ("physical", "aw_first_bare::_ | aw_first_alias::_"),
        ("body", "aw_first_physical::_ | aw_first_cte::_"),
        ("inner_source", "aw_first_physical::_"),
    ] {
        let _ = writeln!(out, "aw_first_{name}::_: ( {body} ) %if {all}");
    }
    let shadow = super::super::nested::outer_shadow_entries(out, "aw_inner", "aw_first_inner_source", n, super::MAX_JOIN_HOPS);
    let _ = writeln!(out, "aw_first_inner::_: {shadow}::_ %if {all}");
    let distinct = format!("and(eq([{SOURCE_BIT}:{NEED_ALIAS}], 0), and(bit_set({NEED_JOIN}), or(lt([{END_BIT}:{SOURCE_BIT}], 3), eq([{END_BIT}:{SOURCE_BIT}], 6))))");
    let ordinary = if actual.is_empty() {
        let _ = writeln!(out, "aw_first_distinct::_: aw_first_physical::_ %if {all}");
        all.to_owned()
    } else {
        let _ = writeln!(out, "aw_first_distinct::_: {}\naw_distinct_alias::_: ( aw_alias aw_after_alias::_ | aw_declare::_ ) %if {all}", actual.join(" | "));
        format!("not({distinct})")
    };
    // If the first correlated source is bare, its second source must have
    // an alias. Other physical joins may defer the first alias to a later hop.
    let extra = if actual.is_empty() { String::new() } else { format!(" | aw_first_distinct::_ %if {distinct}") };
    let _ = writeln!(out, "aw_next_source::_: aw_first_alias::_ %if {ordinary} | aw_next_bare::_ %if and({ordinary}, or(ne([{SOURCE_BIT}:{NEED_ALIAS}], 3), bit_clear({NEED_ALIAS}))) | aw_first_cte::_ %if eq([{SOURCE_BIT}:{NEED_ALIAS}], 1){extra}");
    let _ = writeln!(out, "aw_join_op::_: ( JOIN_OP aw_next_source::set_bit({WITH_ON}) ) %if {all} | ( CROSS_JOIN aw_next_source::clear_bit({WITH_ON}) ) %if ne([{SOURCE_BIT}:{NEED_ALIAS}], 3)");
    let _ = writeln!(out, "aw_after_alias::_: aw_after::clear_bit({NEED_ALIAS}) %if {all}\naw_after::_: ( aw_join_check::_ aw_resume::_ ) %if bit_set({WITH_ON}) | aw_resume::_ %if bit_clear({WITH_ON})");
    let styles = [
        ("aw", format!("eq([{SOURCE_BIT}:{NEED_ALIAS}], 1)")),
        ("wi", format!("eq([{SOURCE_BIT}:{NEED_ALIAS}], 3)")),
        ("ap", format!("or(eq([{SOURCE_BIT}:{NEED_ALIAS}], 2), and(eq([{SOURCE_BIT}:{NEED_ALIAS}], 0), bit_clear({NEED_JOIN})))")),
        ("at", distinct),
        ("ar", format!("and(eq([{SOURCE_BIT}:{NEED_ALIAS}], 0), and(bit_set({NEED_JOIN}), or(and(ge([{END_BIT}:{SOURCE_BIT}], 3), lt([{END_BIT}:{SOURCE_BIT}], 6)), eq([{END_BIT}:{SOURCE_BIT}], 7))))")),
    ];
    let checks: Vec<_> = styles.iter().map(|(p, guard)| {
        let mask = match *p {
            "at" => distinct_fields,
            "ar" if any_untyped => ar_fields,
            _ => fields,
        };
        format!("{p}_on::bit_and({mask:#x}) %if {guard}")
    }).collect();
    let _ = writeln!(out, "aw_join_check::_: {}", checks.join(" | "));
    let mut resume = vec![format!("aw_join_op::decr([{HOPS_BIT}:{END_BIT}]) %if gt([{HOPS_BIT}:{END_BIT}], 0)")];
    let ready = if any_untyped {
        format!("and(bit_clear({NEED_UNTYPED}), bit_clear({NEED_ALIAS}))")
    } else {
        format!("bit_clear({NEED_ALIAS})")
    };
    for (i, ending) in ENDINGS.iter().enumerate() {
        resume.push(format!("aw_finish_{ending}::_ %if and(eq([{END_BIT}:{SOURCE_BIT}], {i}), and({ready}, or(bit_clear({NEED_JOIN}), lt([{HOPS_BIT}:{END_BIT}], {}))))", super::MAX_JOIN_HOPS));
        let clauses: Vec<_> = styles.iter().filter(|(p, _)| *p != "wi" || matches!(*ending, "s" | "a" | "g" | "where_only")).map(|(p, guard)| {
            let ending = if *p == "ar" && (3..6).contains(&i) {
                ENDINGS[i - 3]
            } else if (*p == "at" && i == 6) || (*p == "ar" && i == 7) {
                "ao"
            } else {
                ending
            };
            let mask = match *p {
                "at" => distinct_fields,
                "ar" if any_untyped => ar_fields,
                _ => fields,
            };
            format!("{p}_{ending}::bit_and({mask:#x}) %if {guard}")
        }).collect();
        let _ = writeln!(out, "aw_finish_{ending}::_: {}", clauses.join(" | "));
    }
    if relations.iter().any(|r| r.unscoped_wildcard_seen) {
        resume.push(format!("aw_finish_w::_ %if and(eq([{SOURCE_BIT}:{NEED_ALIAS}], 1), and(bit_set({NEED_JOIN}), eq([{HOPS_BIT}:{END_BIT}], {})))", super::MAX_JOIN_HOPS));
    }
    let _ = writeln!(out, "aw_resume::_: {}", resume.join(" | "));
}
