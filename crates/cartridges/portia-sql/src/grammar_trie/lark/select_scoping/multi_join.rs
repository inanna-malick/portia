//! Cross-table homonym-qualified `JOIN` column scoping (`JOIN_UNIQ_*`, closed `self_a`/`self_b`
//! self-FK joins, `UNREAD_JOIN_TBL_IDENT` repeat-read exhaustion joins, and multi-join dispatch).

mod physical;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::schema::TableSchema;

use crate::backend::SqlDialectKind;

use super::super::keywords_and_idents::compile_schema_ident_terminal;
use super::super::numeric_exprs::{
    column_homonym_key, partition_columns_by_homonym, SelectExprColumnPartition,
};
use super::expr_family::{emit_agg_expr_rules, emit_expr_family};
use super::mealy_heads::{emit_from_tails_ord_and_core, emit_integrated_join_mealy_select};
use super::using_pairs::emit_shared_using_pair_rules;
use super::{
    AllSchemasUsing, CompiledReadRelationSpec, DiscoveredUsingPair, QualifiedColumnRules,
    ScopedColumnTyping,
};

/// A self-referencing physical relation can occupy both ends of the closed
/// self-FK production. Its bare columns consequently have two possible owners.
pub(super) fn unique_join_columns(relations: &[CompiledReadRelationSpec]) -> BTreeSet<&str> {
    if relations.len() < 2 || relations.iter().any(|relation| relation.untyped_any) {
        return BTreeSet::new();
    }
    let mut owners = BTreeMap::<&str, usize>::new();
    for relation in relations {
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
) {
    let multi_table_available = rel_specs.len() >= 2;
    let any_self_fk = rel_specs.iter().any(|r| r.has_self_fk);

    let bounded = scoped_read && (2..=super::MAX_SCOPED_QUALIFIER_RELATIONS).contains(&rel_specs.len());
    let allow_unqualified_unique = !unique_columns.is_empty();
    let sources = bounded.then(|| physical::Sources::build(rel_specs, discovered_pairs, all_schemas_using, dialect));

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
    let self_prefix = format!("( {self_a_lit} \".\" | {self_b_lit} \".\" )");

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

    let mut join_typing = match partition {
        SelectExprColumnPartition::AllUntyped => {
            let mut parts = Vec::new();
            if multi_table_available && !bounded && qual_rules.has_qual_any {
                parts.push("qual_any_col".to_string());
            }
            parts.extend(self_any_parts);
            if let Some(u_nn) = uniq_non_num_term {
                parts.push(u_nn.to_string());
            } else if multi_table_available && dedup_schemas.iter().any(|sc| sc.columns.is_empty())
            {
                parts.push("non_num_column_name".to_string());
            }
            let joined = (!parts.is_empty()).then(|| parts.join(" | "));
            ScopedColumnTyping {
                dialect,
                physical_scope: None,
                num_col_ref_rhs: None,
                non_num_col_ref_rhs: joined.clone(),
                text_col_ref_rhs: joined,
                bool_col_ref_rhs: None,
            }
        }
        SelectExprColumnPartition::Typed { .. } => {
            let mut num_parts = Vec::new();
            if multi_table_available && !bounded && qual_rules.has_qual_num {
                num_parts.push("qual_num_col".to_string());
            }
            num_parts.extend(self_num_parts);
            if let Some(u_n) = uniq_num_term {
                num_parts.push(u_n.to_string());
            }

            let mut non_num_parts = Vec::new();
            if multi_table_available && !bounded && qual_rules.has_qual_non_num {
                non_num_parts.push("qual_non_num_col".to_string());
            }
            non_num_parts.extend(self_non_num_parts);
            if let Some(u_nn) = uniq_non_num_term {
                non_num_parts.push(u_nn.to_string());
            }

            let mut text_parts = Vec::new();
            if multi_table_available && !bounded && qual_rules.has_qual_text {
                text_parts.push("qual_text_col".to_string());
            }
            text_parts.extend(self_text_parts);
            if let Some(u_tx) = uniq_text_term {
                text_parts.push(u_tx.to_string());
            }

            let mut bool_parts = Vec::new();
            if multi_table_available && !bounded && qual_rules.has_qual_bool {
                bool_parts.push("qual_bool_col".to_string());
            }
            bool_parts.extend(self_bool_parts);
            if let Some(u_b) = uniq_bool_term {
                bool_parts.push(u_b.to_string());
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

    let open_aliases = analytical_aliases && !unique_columns.is_empty();
    if bounded && open_aliases {
        // Arbitrary alias spellings go to the existing binder. The physical
        // table names have a separate native path tied to the FROM frame.
        let typed = !matches!(partition, SelectExprColumnPartition::AllUntyped);
        for (rule, exists, column) in [
            (&mut join_typing.num_col_ref_rhs, qual_rules.has_qual_num, "num_column_name"),
            (&mut join_typing.non_num_col_ref_rhs, qual_rules.has_qual_non_num || !typed, "non_num_column_name"),
            (&mut join_typing.text_col_ref_rhs, qual_rules.has_qual_text || !typed, "text_column_name"),
            (&mut join_typing.bool_col_ref_rhs, qual_rules.has_qual_bool, "bool_column_name"),
        ] {
            if exists {
                let column = if typed { column } else { "column_name" };
                let alternative = format!("qualifier_dot {column}");
                *rule = Some(match rule.take() {
                    Some(previous) => format!("{previous} | {alternative}"),
                    None => alternative,
                });
            }
        }
    } else if open_aliases {
        // Physical table names already have table-specific column rules. An
        // arbitrary correlation name is resolved by the final scope binder.
        out.push_str("JN_ALIAS_IDENT: (IDENTIFIER | QUOTED_IDENT) & ~SCHEMA_TABLE_IDENT\njn_alias_prefix: JN_ALIAS_IDENT \".\"\n");
        for (rule, column) in [
            (&mut join_typing.num_col_ref_rhs, "num_column_name"),
            (&mut join_typing.non_num_col_ref_rhs, "non_num_column_name"),
            (&mut join_typing.text_col_ref_rhs, "text_column_name"),
            (&mut join_typing.bool_col_ref_rhs, "bool_column_name"),
        ] {
            if let Some(rule) = rule {
                let column = if matches!(partition, SelectExprColumnPartition::AllUntyped) {
                    "column_name"
                } else {
                    column
                };
                let _ = write!(rule, " | jn_alias_prefix {column}");
            }
        }
    }
    emit_expr_family(out, "jn_", &join_typing, true, true, open_aliases);
    emit_expr_family(out, "jn_sc_", &join_typing, true, false, open_aliases);
    emit_agg_expr_rules(out, "jn_", "jn_sc_", &join_typing);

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

    let typed_shared = match all_schemas_using {
        Some(AllSchemasUsing::TypedShared(s)) => Some(s),
        _ => None,
    };
    if multi_table_available {
        if let Some(shared) = typed_shared {
            let _ = writeln!(
                out,
                "jn_all_uhop\t: join_operator table_or_subquery {}",
                shared.using_clause
            );
        }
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
            if let Some(shared) = typed_shared {
                let u_sh = &shared.using_clause;
                if shared.cols.len() == 1 {
                    join_clause_branches.push(format!(
                        "{u_term} jn_all_uhop ( jn_hop ( jn_hop )? | jn_all_uhop jn_hop )"
                    ));
                    if let Some(r_term) = r_term_opt {
                        join_clause_branches.push(format!(
                            "{r_term} join_operator {u_term} {u_sh} ( jn_hop ( jn_hop )? | jn_all_uhop jn_hop )"
                        ));
                        join_clause_branches.push(format!(
                            "{r_term} join_operator {r_term} {u_sh} ( join_operator {u_term} jn_join_constraint ( jn_hop )? | join_operator {u_term} {u_sh} jn_hop | join_operator {r_term} {u_sh} join_operator {u_term} jn_join_constraint )"
                        ));
                    }
                } else {
                    join_clause_branches
                        .push(format!("{u_term} jn_all_uhop jn_hop ( jn_hop )?"));
                    if let Some(r_term) = r_term_opt {
                        join_clause_branches.push(format!(
                            "{r_term} join_operator {u_term} {u_sh} jn_hop ( jn_hop )?"
                        ));
                        join_clause_branches.push(format!(
                            "{r_term} join_operator {r_term} {u_sh} join_operator {u_term} jn_join_constraint ( jn_hop )?"
                        ));
                    }
                }
            }
        } else {
            if sources.is_none() && rel_specs.len() <= u64::BITS as usize {
                use super::analytical::joins::{Chain, RequiredAlias, Sources};
                let bare = Sources { bare: true, other: None };
                Chain { first: bare, later: bare, alias: RequiredAlias::None, constraint: "jn_join_constraint", cross: false, max: 3 }
                    .emit(out, "jn_bare_source", rel_specs);
                join_clause_branches.push("jn_bare_source".to_owned());
            } else {
                join_clause_branches.push("table_or_subquery jn_hop_1to3".to_owned());
            }
            if let Some(shared) = typed_shared {
                if shared.cols.len() == 1 {
                    join_clause_branches.push(
                        "table_or_subquery jn_all_uhop ( jn_hop ( jn_hop )? | jn_all_uhop jn_hop )"
                            .to_string(),
                    );
                } else {
                    join_clause_branches
                        .push("table_or_subquery jn_all_uhop jn_hop ( jn_hop )?".to_string());
                }
            }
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

    let mut wildcard_qual = match (multi_table_available, any_self_fk) {
        (true, true) if !bounded => format!("( table_name | {self_a_lit} | {self_b_lit} ) \".\" \"*\""),
        (true, false) if !bounded => "table_name \".\" \"*\"".to_string(),
        (_, true) if !bounded => format!("( {self_a_lit} | {self_b_lit} ) \".\" \"*\""),
        (true, _) => "\"*\"".to_owned(),
        (false, _) => "table_name \".\" \"*\"".to_string(),
    };

    if bounded && open_aliases {
        wildcard_qual.push_str(r#" | qualifier_dot "*""#);
    } else if open_aliases {
        wildcard_qual.push_str(r#" | jn_alias_prefix "*""#);
    }
    let jn_constraint_rhs = match all_schemas_using {
        Some(AllSchemasUsing::EmptySchemaFallback(u_clause)) if discovered_pairs.is_empty() => {
            format!("K_ON jn_sc_expr | {u_clause}")
        }
        _ => "K_ON jn_sc_expr".to_string(),
    };

    // The small-catalog source witness already records each legal unaliased
    // ON/USING hop, including the closed self-FK aliases. Share its source
    // with unqualified projections so their broader head cannot evade it.
    if let Some(physical) = sources.as_ref().filter(|_| !require_unread_in_join) {
        join_clause_branches = physical.joined_sources(rel_specs);
    }
    let _ = writeln!(
        out,
        concat!(
            "join_multi_clause\t: {join_branches}\n",
            "jn_join_constraint\t: {jn_constraint}\n",
            "jn_sc_res_col\t: \"*\" | {wildcard_qual} | jn_sc_select_value col_alias_opt\n",
            "jn_res_col\t: \"*\" | {wildcard_qual} | ( jn_proj_expr | jn_sc_window ) col_alias_opt\n",
            "jn_having_expr\t: jn_expr\n",
            "jn_sc_ordering_term\t: jn_sc_ord_expr SORT_DIR?\n",
            "jn_ordering_term\t: jn_ord_expr SORT_DIR?"
        ),
        join_branches = join_clause_branches.join("\n                  | "),
        jn_constraint = jn_constraint_rhs,
        wildcard_qual = wildcard_qual,
    );
    emit_from_tails_ord_and_core(
        out,
        "jn_",
        Some("join_multi_clause"),
        "jn_sc_expr",
        "jn_sc_proj_expr",
        "jn_having_expr",
        "jn_agg_having_expr",
        "jn_sc_ordering_term",
        "jn_agg_ordering_term",
        "jn_ordering_term",
        false,
    );
    if !separate_join {
        return;
    }
    if let Some(sources) = sources {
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
        unread_join_terms,
        analytical_aliases,
    );
    // Distinct aliased sources and catalog JOINs use the same typed projections.
    // Choose their FROM continuations after parsing each projection once.
    let distinct_joins = open_aliases && rel_specs.len() <= u64::BITS as usize;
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
            let plain = if ending == "ord" { "pn_ordered" } else { "pn_core" };
            let other = format!("{name}_unqualified");
            let _ = writeln!(out, "{name}: {plain} | {other}");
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
