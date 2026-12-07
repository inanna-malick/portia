//! Cross-table homonym-qualified `JOIN` column scoping (`JOIN_UNIQ_*`, closed `self_a`/`self_b`
//! self-FK joins, `UNREAD_JOIN_TBL_IDENT` repeat-read exhaustion joins, and multi-join dispatch).

mod physical;
mod wide;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::schema::TableSchema;

use crate::backend::SqlDialectKind;

use super::super::keywords_and_idents::compile_schema_ident_terminal;
use super::super::numeric_exprs::{
    column_homonym_key, partition_columns_by_homonym, SelectExprColumnPartition,
};
use super::expr_family::{emit_agg_expr_rules, emit_expr_family};
use super::mealy_heads::{
    emit_from_tails_ord_and_core, emit_integrated_join_mealy_select, emit_single_head_mealy_select,
    OrderedEnd,
};
use super::using_pairs::emit_shared_using_pair_rules;
use super::{
    AllSchemasUsing, CompiledReadRelationSpec, DiscoveredUsingPair, QualifiedColumnRules,
    ScopedColumnTyping,
};

/// A self-referencing physical relation can occupy both ends of the closed
/// self-FK production. Its bare columns consequently have two possible owners.
/// Unprobed 0-column stubs (`untyped_any`) are guarded per-frame at the bitmask
/// leaf rather than erasing unambiguous ownership across probed tables.
pub(super) fn unique_join_columns(relations: &[CompiledReadRelationSpec]) -> BTreeSet<&str> {
    if relations.iter().filter(|relation| !relation.untyped_any).count() < 2 {
        return BTreeSet::new();
    }
    let mut owners = BTreeMap::<&str, usize>::new();
    for relation in relations.iter().filter(|relation| !relation.untyped_any) {
        for key in &relation.col_keys {
            *owners.entry(key).or_default() += 1 + usize::from(relation.has_self_fk);
        }
    }
    owners
        .into_iter()
        .filter_map(|(key, count)| (count == 1).then_some(key))
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_homonym_qualified_join_rules(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    dedup_schemas: &[&TableSchema],
    rel_specs: &[CompiledReadRelationSpec],
    partition: &SelectExprColumnPartition,
    dialect: SqlDialectKind,
    qual_rules: &QualifiedColumnRules,
    all_schemas_using: Option<&AllSchemasUsing>,
    discovered_pairs: &[DiscoveredUsingPair],
    unique_columns: &BTreeSet<&str>,
    separate_join: bool,
    analytical_aliases: bool,
    scoped_read: bool,
    wide_read: bool,
    allow_open_relations: bool,
) {
    let multi_table_available = rel_specs.len() >= 2;
    let any_self_fk = rel_specs.iter().any(|r| r.has_self_fk);

    let bounded = separate_join
        && scoped_read
        && (2..=super::MAX_SCOPED_QUALIFIER_RELATIONS).contains(&rel_specs.len());
    let any_untyped = rel_specs.iter().any(|r| r.untyped_any);
    let allow_unqualified_unique = !unique_columns.is_empty()
        && (!any_untyped || (separate_join && rel_specs.len() <= u64::BITS as usize));

    let cross_sets = partition_columns_by_homonym(
        dedup_schemas.iter().flat_map(|sc| sc.columns.iter()),
        dialect,
    );

    let uniq_num_term = if allow_unqualified_unique {
        let uniq_nums = cross_sets.strictly_numeric.iter().copied().filter(|c| {
            unique_columns.contains(column_homonym_key(c, dialect).as_str())
        });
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
            .filter(|c| {
                unique_columns.contains(column_homonym_key(c, dialect).as_str())
            });
        compile_schema_ident_terminal(uniq_non_nums, "JOIN_UNIQ_NON_NUM_COL_IDENT", dialect).map(
            |def| {
                terminal_defs.push(def);
                "JOIN_UNIQ_NON_NUM_COL_IDENT"
            },
        )
    } else {
        None
    };

    let uniq_text_term = if allow_unqualified_unique {
        let uniq_texts = cross_sets.strictly_text.iter().copied().filter(|c| {
            unique_columns.contains(column_homonym_key(c, dialect).as_str())
        });
        compile_schema_ident_terminal(uniq_texts, "JOIN_UNIQ_STR_COL_IDENT", dialect).map(|def| {
            terminal_defs.push(def);
            "JOIN_UNIQ_STR_COL_IDENT"
        })
    } else {
        None
    };

    let uniq_bool_term = if allow_unqualified_unique {
        let uniq_bools = cross_sets.strictly_boolean.iter().copied().filter(|c| {
            unique_columns.contains(column_homonym_key(c, dialect).as_str())
        });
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
    let self_prefix = format!("( {self_a_lit} QUALIFIER_DOT | {self_b_lit} QUALIFIER_DOT )");

    let mut self_num_parts = Vec::new();
    let mut self_non_num_parts = Vec::new();
    let mut self_text_parts = Vec::new();
    let mut self_bool_parts = Vec::new();
    let mut self_any_parts = Vec::new();
    for rspec in rel_specs.iter().filter(|r| !bounded && r.has_self_fk) {
        if let Some(ref nt) = rspec.num_term_name {
            self_num_parts.push(format!("{self_prefix} {nt}"));
        }
        if let Some(ref bt) = rspec.bool_term_name {
            self_bool_parts.push(format!("{self_prefix} {bt}"));
        }
        if rspec.untyped_any {
            self_non_num_parts.push(format!("{self_prefix} any_name"));
            self_text_parts.push(format!("{self_prefix} any_name"));
            self_any_parts.push(format!("{self_prefix} any_name"));
        } else {
            if let Some(ref nnt) = rspec.non_num_term_name {
                self_non_num_parts.push(format!("{self_prefix} {nnt}"));
            }
            if let Some(ref txt) = rspec.text_term_name {
                self_text_parts.push(format!("{self_prefix} {txt}"));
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

    let build_join_typing = |include_unique: bool| match partition {
        SelectExprColumnPartition::AllUntyped => {
            let mut non_num_parts = Vec::new();
            let mut text_parts = Vec::new();
            if multi_table_available && !bounded && qual_rules.has_qual_any {
                non_num_parts.push("qual_any_col".to_string());
                text_parts.push("qual_any_col".to_string());
            }
            non_num_parts.extend(self_any_parts.iter().cloned());
            text_parts.extend(self_any_parts.iter().cloned());
            if include_unique {
                for u_term in [uniq_num_term, uniq_non_num_term, uniq_bool_term]
                    .into_iter()
                    .flatten()
                {
                    non_num_parts.push(u_term.to_string());
                }
                if let Some(u_tx) = uniq_text_term {
                    text_parts.push(u_tx.to_string());
                }
            }
            if multi_table_available && dedup_schemas.iter().all(|sc| sc.columns.is_empty()) {
                non_num_parts.push("non_num_column_name".to_string());
                text_parts.push("non_num_column_name".to_string());
            }
            ScopedColumnTyping {
                dialect,
                physical_scope: None,
                num_col_ref_rhs: None,
                non_num_col_ref_rhs: (!non_num_parts.is_empty()).then(|| non_num_parts.join(" | ")),
                text_col_ref_rhs: (!text_parts.is_empty()).then(|| text_parts.join(" | ")),
                bool_col_ref_rhs: None,
            }
        }
        SelectExprColumnPartition::Typed { .. } => {
            let mut num_parts = Vec::new();
            if multi_table_available && !bounded && qual_rules.has_qual_num {
                num_parts.push("qual_num_col".to_string());
            }
            num_parts.extend(self_num_parts.iter().cloned());
            if include_unique {
                if let Some(u_n) = uniq_num_term {
                    num_parts.push(u_n.to_string());
                }
            }

            let mut non_num_parts = Vec::new();
            if multi_table_available && !bounded && qual_rules.has_qual_non_num {
                non_num_parts.push("qual_non_num_col".to_string());
            }
            non_num_parts.extend(self_non_num_parts.iter().cloned());
            if include_unique {
                if let Some(u_nn) = uniq_non_num_term {
                    non_num_parts.push(u_nn.to_string());
                }
            }

            let mut text_parts = Vec::new();
            if multi_table_available && !bounded && qual_rules.has_qual_text {
                text_parts.push("qual_text_col".to_string());
            }
            text_parts.extend(self_text_parts.iter().cloned());
            if include_unique {
                if let Some(u_tx) = uniq_text_term {
                    text_parts.push(u_tx.to_string());
                }
            }

            let mut bool_parts = Vec::new();
            if multi_table_available && !bounded && qual_rules.has_qual_bool {
                bool_parts.push("qual_bool_col".to_string());
            }
            bool_parts.extend(self_bool_parts.iter().cloned());
            if include_unique {
                if let Some(u_b) = uniq_bool_term {
                    bool_parts.push(u_b.to_string());
                }
            }

            if !bounded && num_parts.is_empty() && non_num_parts.is_empty() && bool_parts.is_empty() {
                let any_rhs = format!("{self_prefix} any_name");
                ScopedColumnTyping {
                    dialect,
                    physical_scope: None,
                    num_col_ref_rhs: None,
                    non_num_col_ref_rhs: Some(any_rhs.clone()),
                    text_col_ref_rhs: Some(any_rhs),
                    bool_col_ref_rhs: None,
                }
            } else {
                ScopedColumnTyping {
                    dialect,
                    physical_scope: None,
                    num_col_ref_rhs: (!num_parts.is_empty()).then(|| num_parts.join(" | ")),
                    non_num_col_ref_rhs: (!non_num_parts.is_empty())
                        .then(|| non_num_parts.join(" | ")),
                    text_col_ref_rhs: (!text_parts.is_empty()).then(|| text_parts.join(" | ")),
                    bool_col_ref_rhs: (!bool_parts.is_empty()).then(|| bool_parts.join(" | ")),
                }
            }
        }
    };
    let mut join_typing = build_join_typing(true);
    let untyped_qualified_head =
        !bounded && any_untyped && allow_unqualified_unique && separate_join;
    let qualified_join_typing = untyped_qualified_head.then(|| build_join_typing(false));

    let open_aliases = analytical_aliases && allow_unqualified_unique;
    if open_aliases {
        let prefix = if bounded || wide_read {
            "qualifier_dot"
        } else {
            out.push_str("JN_ALIAS_IDENT: (IDENTIFIER | QUOTED_IDENT) & ~SCHEMA_TABLE_IDENT\njn_alias_prefix: JN_ALIAS_IDENT QUALIFIER_DOT\n");
            "jn_alias_prefix"
        };
        // Alias-qualified names use the catalog-wide type partition. A
        // specific table can have a text column whose bare spelling also
        // occurs as a number, leaving no global text terminal for that name.
        let columns = match partition {
            SelectExprColumnPartition::AllUntyped => [None, Some("column_name"), Some("column_name"), None],
            SelectExprColumnPartition::Typed { num_term_def, non_num_term_def, text_term_def, bool_term_def } => [
                num_term_def.as_ref().map(|_| "num_column_name"),
                non_num_term_def.as_ref().map(|_| "non_num_column_name"),
                text_term_def.as_ref().map(|_| "text_column_name"),
                bool_term_def.as_ref().map(|_| "bool_column_name"),
            ],
        };
        let rules = [
            &mut join_typing.num_col_ref_rhs,
            &mut join_typing.non_num_col_ref_rhs,
            &mut join_typing.text_col_ref_rhs,
            &mut join_typing.bool_col_ref_rhs,
        ];
        for (rule, column) in rules.into_iter().zip(columns) {
            if let Some(column) = column {
                if let Some(body) = rule {
                    let _ = write!(body, " | {prefix} {column}");
                } else if bounded {
                    *rule = Some(format!("{prefix} {column}"));
                }
            }
        }
    }
    emit_expr_family(out, "jn_", &join_typing, true, true, open_aliases);
    emit_expr_family(out, "jn_sc_", &join_typing, true, false, open_aliases);
    emit_agg_expr_rules(out, "jn_", "jn_sc_", &join_typing);

    let mut join_clause_branches = Vec::new();
    let require_unread_in_join =
        rel_specs.iter().any(|r| !r.allowed_single) && rel_specs.iter().any(|r| r.allowed_single);
    if require_unread_in_join && rel_specs.len() > u64::BITS as usize {
        for (unread, term) in [
            (true, "UNREAD_JOIN_TBL_IDENT"),
            (false, "READ_JOIN_TBL_IDENT"),
        ] {
            let names = rel_specs
                .iter()
                .filter(|r| r.allowed_single == unread)
                .map(|r| dedup_schemas[r.schema_idx].table_name.as_str());
            if let Some(decl) = compile_schema_ident_terminal(names, term, dialect) {
                terminal_defs.push(decl);
            }
        }
    }

    let typed_shared = match all_schemas_using {
        Some(AllSchemasUsing::TypedShared(s)) => Some(s),
        Some(AllSchemasUsing::EmptySchemaFallback(_)) | None => None,
    };
    use super::analytical::joins::{CatalogHops, ClosedSelfPair};
    let ordinary = "jn_join_constraint";
    let filtered_typed_specs: Option<Vec<CompiledReadRelationSpec>> =
        (!wide_read && any_untyped && allow_unqualified_unique)
            .then(|| rel_specs.iter().filter(|r| !r.untyped_any).cloned().collect());
    let jn_hop_specs: &[CompiledReadRelationSpec] =
        filtered_typed_specs.as_deref().unwrap_or(rel_specs);
    let jn_multi_available = jn_hop_specs.len() >= 2;
    let jn_require_unread =
        jn_hop_specs.iter().any(|r| !r.allowed_single) && jn_hop_specs.iter().any(|r| r.allowed_single);
    if jn_multi_available && !wide_read {
        join_clause_branches.extend(CatalogHops::Ordinary(ordinary).emit(
            out,
            "jn_bare_source",
            jn_hop_specs,
            false,
            None,
        ));
        if let Some(shared) = typed_shared {
            let mixed = CatalogHops::Mixed {
                using: &shared.using_clause,
                ordinary,
                composite: shared.cols.len() != 1,
            };
            join_clause_branches.extend(mixed.emit(out, "jn_mixed_source", jn_hop_specs, false, None));
        }
    }
    for (index, rel) in jn_hop_specs.iter().enumerate().filter(|(_, r)| !wide_read && r.has_self_fk) {
        let table = &rel.tbl_term_name;
        let pair =
            format!("{table} K_AS {self_a_lit} join_operator {table} K_AS {self_b_lit} {ordinary}");
        if !jn_require_unread || rel.allowed_single {
            join_clause_branches.push(pair.clone());
        }
        if jn_multi_available {
            let closed = ClosedSelfPair {
                source: pair,
                relation_index: index,
            };
            let name = format!("jn_self_source_{index}");
            join_clause_branches.extend(CatalogHops::Ordinary(ordinary).emit(
                out, &name, jn_hop_specs, false, Some(&closed),
            ));
        }
    }

    let mut wildcard_qual = match (multi_table_available, any_self_fk) {
        (true, true) if !bounded => format!("( table_name | {self_a_lit} | {self_b_lit} ) QUALIFIED_STAR"),
        (true, false) if !bounded => "table_name QUALIFIED_STAR".to_string(),
        (_, true) if !bounded => format!("( {self_a_lit} | {self_b_lit} ) QUALIFIED_STAR"),
        (true, _) => "\"*\"".to_owned(),
        (false, _) => "table_name QUALIFIED_STAR".to_string(),
    };

    if (bounded || wide_read) && open_aliases {
        wildcard_qual.push_str(" | qualified_star");
    } else if open_aliases {
        wildcard_qual.push_str(" | JN_ALIAS_IDENT QUALIFIED_STAR");
    }
    let jn_constraint_rhs = match all_schemas_using {
        Some(AllSchemasUsing::EmptySchemaFallback(u_clause)) if discovered_pairs.is_empty() => {
            format!("K_ON jn_sc_expr | {u_clause}")
        }
        Some(AllSchemasUsing::EmptySchemaFallback(_) | AllSchemasUsing::TypedShared(_)) | None => {
            "K_ON jn_sc_expr".to_string()
        }
    };

    if !wide_read {
        let _ = writeln!(out, "join_multi_clause\t: {}\njn_join_constraint\t: {jn_constraint_rhs}", join_clause_branches.join("\n                  | "));
    }
    let _ = writeln!(
        out,
        concat!(
            "jn_sc_res_col\t: \"*\" | {wildcard_qual} | jn_sc_select_value col_alias_opt\n",
            "jn_res_col\t: \"*\" | {wildcard_qual} | ( jn_proj_expr | jn_sc_window ) col_alias_opt\n",
            "jn_having_expr\t: jn_expr\n",
            "jn_sc_ordering_term\t: jn_sc_ord_expr SORT_DIR?\n",
            "jn_ordering_term\t: jn_ord_expr SORT_DIR?"
        ),
        wildcard_qual = wildcard_qual,
    );
    let wide_typing = if wide_read {
        Some(wide::emit(
            out, rel_specs, dialect,
            [uniq_num_term, uniq_non_num_term, uniq_text_term, uniq_bool_term],
            analytical_aliases && dedup_schemas.iter().any(|sc| !sc.columns.is_empty()),
            all_schemas_using,
            !discovered_pairs.is_empty(),
            allow_open_relations,
        ))
    } else {
        emit_from_tails_ord_and_core(
            out,
            "jn_",
            Some("join_multi_clause"),
            "jn_sc_expr",
            "jn_sc_proj_expr",
            "jn_having_expr",
            "jn_agg_having_expr",
            "jn_sc_ordering_term",
            "jn_ordering_term",
            false,
            OrderedEnd::OrderOrCompound,
        );
        if untyped_qualified_head {
            let q_ordinary = "jnq_join_constraint";
            let mut q_branches = Vec::new();
            if multi_table_available {
                q_branches.extend(CatalogHops::Ordinary(q_ordinary).emit(
                    out,
                    "jnq_bare_source",
                    rel_specs,
                    false,
                    None,
                ));
            }
            for (index, rel) in rel_specs.iter().enumerate().filter(|(_, r)| r.has_self_fk) {
                let table = &rel.tbl_term_name;
                let pair = format!(
                    "{table} K_AS {self_a_lit} join_operator {table} K_AS {self_b_lit} {q_ordinary}"
                );
                if !require_unread_in_join || rel.allowed_single {
                    q_branches.push(pair.clone());
                }
                if multi_table_available {
                    let closed = ClosedSelfPair {
                        source: pair,
                        relation_index: index,
                    };
                    let name = format!("jnq_self_source_{index}");
                    q_branches.extend(CatalogHops::Ordinary(q_ordinary).emit(
                        out,
                        &name,
                        rel_specs,
                        false,
                        Some(&closed),
                    ));
                }
            }
            let jnq_constraint_rhs = match all_schemas_using {
                Some(AllSchemasUsing::EmptySchemaFallback(u_clause))
                    if discovered_pairs.is_empty() =>
                {
                    format!("K_ON jnq_sc_expr | {u_clause}")
                }
                Some(AllSchemasUsing::EmptySchemaFallback(_) | AllSchemasUsing::TypedShared(_))
                | None => "K_ON jnq_sc_expr".to_string(),
            };
            let _ = writeln!(
                out,
                "join_multi_qualified_clause\t: {}\njnq_join_constraint\t: {jnq_constraint_rhs}\n\
                 jnq_having_expr\t: jnq_expr\n\
                 jnq_sc_ordering_term\t: jnq_sc_ord_expr SORT_DIR?\n\
                 jnq_ordering_term\t: jnq_ord_expr SORT_DIR?",
                q_branches.join("\n                  | ")
            );
            emit_from_tails_ord_and_core(
                out,
                "jnq_",
                Some("join_multi_qualified_clause"),
                "jnq_sc_expr",
                "jnq_sc_proj_expr",
                "jnq_having_expr",
                "jnq_agg_having_expr",
                "jnq_sc_ordering_term",
                "jnq_ordering_term",
                false,
                OrderedEnd::OrderOrCompound,
            );
        }
        None
    };
    if !separate_join {
        return;
    }
    if bounded {
        let sources = physical::Sources::build(rel_specs, discovered_pairs, all_schemas_using, dialect);
        sources.emit_reads(out, terminal_defs, dedup_schemas, rel_specs, dialect, analytical_aliases);
    }
    let using_groups = emit_shared_using_pair_rules(
        out,
        dedup_schemas,
        rel_specs,
        partition,
        dialect,
        &join_typing,
        &wildcard_qual,
        discovered_pairs,
        typed_shared,
        analytical_aliases,
        wide_typing.as_ref(),
    );
    if let Some(ref q_typing) = qualified_join_typing {
        let q_wildcard = match (multi_table_available, any_self_fk) {
            (true, true) => format!("( table_name | {self_a_lit} | {self_b_lit} ) QUALIFIED_STAR"),
            (true, false) => "table_name QUALIFIED_STAR".to_string(),
            (false, true) => format!("( {self_a_lit} | {self_b_lit} ) QUALIFIED_STAR"),
            (false, false) => "table_name QUALIFIED_STAR".to_string(),
        };
        emit_expr_family(out, "jnq_", q_typing, true, true, false);
        emit_expr_family(out, "jnq_sc_", q_typing, true, false, false);
        emit_agg_expr_rules(out, "jnq_", "jnq_sc_", q_typing);
        let _ = writeln!(
            out,
            concat!(
                "jnq_sc_res_col\t: \"*\" | {q_wildcard} | jnq_sc_select_value col_alias_opt\n",
                "jnq_res_col\t: \"*\" | {q_wildcard} | ( jnq_proj_expr | jnq_sc_window ) col_alias_opt"
            ),
            q_wildcard = q_wildcard,
        );
        for (head, p, end) in [("jnq_ordered", "jnqo_", "ord"), ("jnq_core", "jnqc_", "core")] {
            emit_single_head_mealy_select(
                out,
                head,
                p,
                "jnq_sc_res_col",
                "jnq_agg_res_col",
                "jnq_res_col",
                &format!("jnq_f_sc_{end}"),
                &format!("jnq_f_agg_{end}"),
                &format!("jnq_f_grp_{end}"),
            );
        }
    }
    // Distinct aliased sources and catalog JOINs use the same typed projections.
    // Choose their FROM continuations after parsing each projection once.
    let distinct_joins = open_aliases
        && rel_specs.len()
            <= if any_untyped {
                super::analytical::MAX_DISTINCT_UNTYPED_RELATIONS
            } else {
                u64::BITS as usize
            };
    for (name, prefix, tag, ending) in [
        ("select_join_multi_ordered", "jno_", "o_", "ord"),
        ("select_join_multi", "jnc_", "c_", "core"),
    ] {
        let source = |kind: &str| {
            let physical = format!("jn_f_{kind}_{ending}");
            if !distinct_joins {
                return physical;
            }
            let suffix = if ending == "ord" { " anal_compound_suffix?" } else { "" };
            format!("( {physical} | aj_from_{kind}{suffix} )")
        };
        let existing = if bounded {
            // CTEs share the ordered physical projection. Only a root SELECT
            // can spend the statement's compound tail on this physical arm.
            let plain = if ending == "core" {
                "pn_core"
            } else if analytical_aliases {
                "pn_ordered | pn_core compound_tail"
            } else {
                "pn_ordered"
            };
            let other = format!("{name}_unqualified");
            let _ = writeln!(out, "{name}: {plain} | {other}");
            other
        } else if untyped_qualified_head {
            let q_head = if ending == "core" {
                "jnq_core"
            } else {
                "jnq_ordered"
            };
            let other = format!("{name}_unique");
            let _ = writeln!(out, "{name}: {q_head} | {other}");
            other
        } else {
            name.to_owned()
        };
        emit_integrated_join_mealy_select(
            out, &existing, prefix, tag,
            &source("sc"), &source("agg"), &source("grp"),
            &using_groups.head_prefixes, &using_groups.from_prefixes,
        );
    }

}
