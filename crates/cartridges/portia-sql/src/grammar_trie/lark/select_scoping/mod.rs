//! Prompt-blind (`∀prompt`) context-free `SELECT` / `JOIN` column scoping, single-head
//! Mealy projection-list DFA (`Scalar ⊥ Aggregate`, max 10 columns), pair- and chain-scoped
//! `JOIN ... USING (...)` across arbitrary probed relation counts and subqueries, lazy
//! right-recursive `AND`/`OR`/`GROUP BY`/`ORDER BY` bounds, and Postgres `Boolean` type safety.

mod analytical;
mod epoch_anti_replay;
mod expr_family;
mod mealy_heads;
mod multi_join;
mod nested;
mod single_table;
mod using_pairs;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::schema::TableSchema;

use crate::backend::SqlDialectKind;
use crate::TableName;

use super::keywords_and_idents::compile_schema_ident_terminal;
use super::numeric_exprs::{column_homonym_key, SelectExprColumnPartition};

use epoch_anti_replay::CompiledReadRelationSpec;
pub(crate) use epoch_anti_replay::EpochReadScope;
pub(super) use epoch_anti_replay::QualifiedColumnRules;
pub(super) use expr_family::{
    emit_agg_expr_rules, emit_bounded_predicate, emit_bounded_predicates, emit_scoped_predicate, emit_expr_family, emit_scoped_expr_family, emit_window,
};

/// Speculate physical FROM membership only while the catalog fits six bits.
pub(super) const MAX_SCOPED_QUALIFIER_RELATIONS: usize = 6;
/// Above this size the physical SELECT list shares computed fields across JOIN frames.
pub(super) const MAX_EXACT_PROJECTION_RELATIONS: usize = 4;
pub(super) const MAX_PRE_FROM_PER_TABLE_SELECT_RELATIONS: usize = 4;
pub(super) const MAX_SELECT_PROJECTION_COLS: usize = 10;
const MAX_USING_PAIRS: usize = 36;
const MAX_USING_GROUPS: usize = 8;
const MAX_USING_UNDECLARED_RELATIONS: usize = 16;

/// Column-reference typing for a scoped expression family across numeric, general non-numeric,
/// strict `TEXT`-affinity, and (on PostgreSQL) strict `Boolean` columns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ScopedColumnTyping {
    pub dialect: SqlDialectKind,
    /// Physical relation names available for correlation in a nested SELECT.
    pub physical_scope: Option<PhysicalScope>,
    pub num_col_ref_rhs: Option<String>,
    pub non_num_col_ref_rhs: Option<String>,
    pub text_col_ref_rhs: Option<String>,
    pub bool_col_ref_rhs: Option<String>,
}

/// A concrete pre-FROM scope must keep its own native symbol identity.
/// After physical FROM resolution, the parser may inherit the selected frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PhysicalScope {
    /// A shared USING projection inherits the coalesced-key group before FROM.
    UsingGroup,
    Visible(u8),
    JoinedFrame { occupied: u64 },
    /// Wide catalog: the native argument holds only visible physical names.
    WideFrame(usize),
    /// A five- or six-table computed projection has not consumed its outer
    /// FROM. Its correlated names are candidates for the completed SQL binder.
    DisclosedCatalog,
}

/// A subquery inherits the number of scalar function or CAST calls available
/// in the expression that entered it. Its projection, ON, and WHERE must agree.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SubqueryBudget {
    Full,
    NoCalls,
    OneCall,
}

impl SubqueryBudget {
    const ALL: [Self; 3] = [Self::Full, Self::NoCalls, Self::OneCall];

    pub(super) fn for_remaining_calls(calls: usize) -> Self {
        match calls {
            0 => Self::NoCalls,
            1 => Self::OneCall,
            _ => Self::Full,
        }
    }

    pub(super) fn prefix(self) -> &'static str {
        match self {
            Self::Full => "",
            Self::NoCalls => "d0_",
            Self::OneCall => "d1_",
        }
    }

    fn predicate(self) -> &'static str {
        match self {
            Self::Full => "expr",
            Self::NoCalls => "d0_expr",
            Self::OneCall => "d1_expr",
        }
    }
}

impl ScopedColumnTyping {
    pub(super) fn nested_query(&self, ordinary: &str, kind: &str) -> String {
        self.nested_query_at_depth(ordinary, kind, SubqueryBudget::Full)
    }

    pub(super) fn nested_query_at_depth(&self, ordinary: &str, kind: &str, budget: SubqueryBudget) -> String {
        let depth = budget.prefix();
        match self.physical_scope {
            Some(PhysicalScope::Visible(mask)) => {
                format!("( {ordinary} | nested_{depth}{kind}_{mask} )")
            }
            Some(PhysicalScope::JoinedFrame { .. }) => {
                format!("( {ordinary} | pne_nested_{depth}{kind} )")
            }
            Some(PhysicalScope::WideFrame(_)) => format!("pne_nested_{depth}{kind}"),
            Some(PhysicalScope::DisclosedCatalog) => {
                format!("( {ordinary} | nested_{depth}{kind}_catalog )")
            }
            None | Some(PhysicalScope::UsingGroup) => ordinary.to_owned(),
        }
    }

    pub(super) fn with_extra_terms(
        &self,
        extra_num: &[&str],
        extra_non_num: &[&str],
        extra_text: &[&str],
        extra_bool: &[&str],
    ) -> Self {
        fn append_rhs(base: Option<&str>, extras: &[&str]) -> Option<String> {
            match (base, extras.is_empty()) {
                (None, true) => None,
                (Some(b), true) => Some(b.to_string()),
                (None, false) => Some(extras.join(" | ")),
                (Some(b), false) => Some(format!("{b} | {}", extras.join(" | "))),
            }
        }
        Self {
            dialect: self.dialect,
            physical_scope: self.physical_scope,
            num_col_ref_rhs: append_rhs(self.num_col_ref_rhs.as_deref(), extra_num),
            non_num_col_ref_rhs: append_rhs(self.non_num_col_ref_rhs.as_deref(), extra_non_num),
            text_col_ref_rhs: append_rhs(self.text_col_ref_rhs.as_deref(), extra_text),
            bool_col_ref_rhs: append_rhs(self.bool_col_ref_rhs.as_deref(), extra_bool),
        }
    }
}

#[derive(Clone)]
pub(super) struct DiscoveredUsingCol {
    pub col_key: String,
    pub term_name: String,
}

pub(super) struct DiscoveredUsingPair {
    pub i: usize,
    pub j: usize,
    pub group_idx: usize,
    pub cols: Vec<DiscoveredUsingCol>,
    pub col_keys: BTreeSet<String>,
    pub using_clause: String,
}

pub(super) struct AllSharedUsingSpec {
    pub col_keys: BTreeSet<String>,
    pub cols: Vec<DiscoveredUsingCol>,
    pub using_clause: String,
}

pub(super) enum AllSchemasUsing {
    EmptySchemaFallback(String),
    TypedShared(AllSharedUsingSpec),
}

pub(super) fn format_using_clause(terms: &[String]) -> String {
    match terms {
        [only] => format!("K_USING {only} \")\""),
        [t0, t1, ..] => {
            format!("K_USING ( {t0} \",\" {t1} | {t1} \",\" {t0} ) \")\"")
        }
        [] => unreachable!("non-empty USING terms"),
    }
}

fn discover_all_schemas_using_clause(
    terminal_defs: &mut Vec<String>,
    dedup_schemas: &[&TableSchema],
    rel_specs: &[CompiledReadRelationSpec],
    any_self_fk: bool,
    dialect: SqlDialectKind,
) -> Option<AllSchemasUsing> {
    if dedup_schemas.iter().any(|s| s.columns.is_empty())
        && !any_self_fk
        && dedup_schemas.len() >= 2
    {
        return Some(AllSchemasUsing::EmptySchemaFallback(
            "K_USING column_name \")\"".to_string(),
        ));
    }
    if any_self_fk || rel_specs.len() < 2 || rel_specs.iter().any(|r| r.untyped_any) {
        return None;
    }
    let common: Vec<&String> = rel_specs[0]
        .col_keys
        .iter()
        .filter(|k| rel_specs[1..].iter().all(|r| r.col_keys.contains(*k)))
        .collect();
    if common.is_empty() {
        return None;
    }
    let mut key_cols = BTreeSet::new();
    for sc in dedup_schemas {
        for c in &sc.columns {
            if c.is_primary_key() && !c.name.trim().is_empty() {
                key_cols.insert(column_homonym_key(c.name.trim(), dialect));
            }
        }
        for fk in &sc.foreign_keys {
            if !fk.child_fk_column.trim().is_empty() {
                key_cols.insert(column_homonym_key(fk.child_fk_column.trim(), dialect));
            }
            if !fk.parent_pk_column.trim().is_empty() {
                key_cols.insert(column_homonym_key(fk.parent_pk_column.trim(), dialect));
            }
        }
    }
    let key_common: Vec<&String> = common
        .iter()
        .copied()
        .filter(|k| key_cols.contains(*k))
        .collect();
    let chosen = if (1..=2).contains(&key_common.len()) {
        key_common
    } else if (1..=2).contains(&common.len()) {
        common
    } else {
        return None;
    };
    let first_sc = dedup_schemas[rel_specs[0].schema_idx];
    let mut terms = Vec::with_capacity(chosen.len());
    let mut cols = Vec::with_capacity(chosen.len());
    let mut col_keys = BTreeSet::new();
    for (k, key) in chosen.into_iter().enumerate() {
        let spelling = first_sc
            .columns
            .iter()
            .map(|c| c.name.trim())
            .find(|t| !t.is_empty() && column_homonym_key(t, dialect) == *key)?;
        let tname = format!("ALL_USING_C_{k}_IDENT");
        terminal_defs.push(compile_schema_ident_terminal(
            std::iter::once(spelling),
            &tname,
            dialect,
        )?);
        col_keys.insert((*key).clone());
        cols.push(DiscoveredUsingCol {
            col_key: (*key).clone(),
            term_name: tname.clone(),
        });
        terms.push(tname);
    }
    let using_clause = format_using_clause(&terms);
    Some(AllSchemasUsing::TypedShared(AllSharedUsingSpec {
        col_keys,
        cols,
        using_clause,
    }))
}

fn discover_pair_using_columns(
    sc_a: &TableSchema,
    sc_b: &TableSchema,
    keys_b: &BTreeSet<String>,
    dialect: SqlDialectKind,
    allow_undeclared: bool,
) -> (Vec<String>, bool) {
    let mut cols_a = BTreeMap::new();
    for c in &sc_a.columns {
        let t = c.name.trim();
        if !t.is_empty() {
            cols_a.entry(column_homonym_key(t, dialect)).or_insert(t);
        }
    }
    let (key_a, key_b) = (
        TableName::for_dialect(&sc_a.table_name, dialect),
        TableName::for_dialect(&sc_b.table_name, dialect),
    );
    let mut fk_shared = BTreeSet::new();
    for (fks, tgt) in [(&sc_a.foreign_keys, &key_b), (&sc_b.foreign_keys, &key_a)] {
        for fk in fks {
            if TableName::for_dialect(&fk.parent_table, dialect) == *tgt {
                let ck = column_homonym_key(fk.child_fk_column.trim(), dialect);
                let pk = column_homonym_key(fk.parent_pk_column.trim(), dialect);
                if !ck.is_empty() && ck == pk && cols_a.contains_key(&ck) && keys_b.contains(&ck) {
                    fk_shared.insert(ck);
                }
            }
        }
    }
    if (1..=2).contains(&fk_shared.len()) {
        return (
            fk_shared
                .into_iter()
                .filter_map(|k| cols_a.get(&k).map(|s| (*s).to_string()))
                .collect(),
            true,
        );
    }
    if !allow_undeclared {
        return (Vec::new(), false);
    }
    let pks: BTreeSet<String> = sc_a
        .columns
        .iter()
        .chain(&sc_b.columns)
        .filter(|c| c.is_primary_key() && !c.name.trim().is_empty())
        .map(|c| column_homonym_key(c.name.trim(), dialect))
        .collect();
    let pk_shared: Vec<String> = cols_a
        .keys()
        .filter(|k| keys_b.contains(*k) && pks.contains(*k))
        .cloned()
        .collect();
    let chosen = if (1..=2).contains(&pk_shared.len()) {
        pk_shared
    } else {
        let all: Vec<String> = cols_a
            .keys()
            .filter(|k| keys_b.contains(*k))
            .cloned()
            .collect();
        if (1..=2).contains(&all.len()) {
            all
        } else {
            Vec::new()
        }
    };
    (
        chosen
            .into_iter()
            .filter_map(|k| cols_a.get(&k).map(|s| (*s).to_string()))
            .collect(),
        false,
    )
}

fn discover_using_pairs(
    terminal_defs: &mut Vec<String>,
    dedup_schemas: &[&TableSchema],
    rel_specs: &[CompiledReadRelationSpec],
    dialect: SqlDialectKind,
    bypass_col_keys: Option<&BTreeSet<String>>,
) -> Vec<DiscoveredUsingPair> {
    if rel_specs.len() < 2 {
        return Vec::new();
    }
    let allow_undeclared = rel_specs.len() <= MAX_USING_UNDECLARED_RELATIONS;
    let mut cands = Vec::new();
    for i in 0..rel_specs.len() {
        for j in (i + 1)..rel_specs.len() {
            let (ri, rj) = (&rel_specs[i], &rel_specs[j]);
            if ri.has_self_fk || rj.has_self_fk || ri.untyped_any || rj.untyped_any {
                continue;
            }
            let (cols, is_fk) = discover_pair_using_columns(
                dedup_schemas[ri.schema_idx],
                dedup_schemas[rj.schema_idx],
                &rj.col_keys,
                dialect,
                allow_undeclared,
            );
            if cols.is_empty() {
                continue;
            }
            let col_keys: BTreeSet<String> = cols
                .iter()
                .map(|u| column_homonym_key(u, dialect))
                .collect();
            if bypass_col_keys == Some(&col_keys) {
                continue;
            }
            cands.push((is_fk, i, j, cols, col_keys));
        }
    }
    cands.sort_by_key(|(is_fk, i, j, _, _)| (!*is_fk, *i, *j));
    cands.truncate(MAX_USING_PAIRS);
    cands.sort_by_key(|(_, i, j, _, _)| (*i, *j));

    let mut group_by_keys: BTreeMap<BTreeSet<String>, (usize, Vec<DiscoveredUsingCol>, String)> =
        BTreeMap::new();
    let mut pairs = Vec::with_capacity(cands.len());
    for (_, i, j, using_cols, col_keys) in cands {
        let (group_idx, cols, using_clause) = if let Some(existing) = group_by_keys.get(&col_keys) {
            existing.clone()
        } else {
            if group_by_keys.len() >= MAX_USING_GROUPS {
                continue;
            }
            let (g_idx, mut cols, mut term_names, mut ok) =
                (group_by_keys.len(), Vec::new(), Vec::new(), true);
            for (k, u_col) in using_cols.iter().enumerate() {
                let tname = format!("USING_K_{g_idx}_{k}_IDENT");
                let Some(tdef) =
                    compile_schema_ident_terminal(std::iter::once(u_col.as_str()), &tname, dialect)
                else {
                    ok = false;
                    break;
                };
                terminal_defs.push(tdef);
                term_names.push(tname.clone());
                cols.push(DiscoveredUsingCol {
                    col_key: column_homonym_key(u_col, dialect),
                    term_name: tname,
                });
            }
            if !ok || cols.is_empty() {
                continue;
            }
            let u_clause = format_using_clause(&term_names);
            group_by_keys.insert(col_keys.clone(), (g_idx, cols.clone(), u_clause.clone()));
            (g_idx, cols, u_clause)
        };
        pairs.push(DiscoveredUsingPair {
            i,
            j,
            group_idx,
            cols,
            col_keys,
            using_clause,
        });
    }
    pairs
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_select_scoping_rules(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    dedup_schemas: &[&TableSchema],
    partition: &SelectExprColumnPartition,
    dialect: SqlDialectKind,
    emit_full_select_scoping: bool,
    epoch_scope: &EpochReadScope,
    analytical: bool,
    has_catalog_columns: bool,
    scoped_read: bool,
    wide_read: bool,
) -> QualifiedColumnRules {
    let (rel_specs, qual_rules) = epoch_anti_replay::compile_read_relation_specs(
        out,
        terminal_defs,
        dedup_schemas,
        dialect,
        emit_full_select_scoping,
        epoch_scope,
    );

    let any_self_fk = rel_specs.iter().any(|r| r.has_self_fk);
    if scoped_read {
        nested::emit(out, &rel_specs, dialect, dedup_schemas);
    }
    let all_schemas_using = discover_all_schemas_using_clause(
        terminal_defs,
        dedup_schemas,
        &rel_specs,
        any_self_fk,
        dialect,
    );
    let (typed_shared, fallback) = match &all_schemas_using {
        Some(AllSchemasUsing::EmptySchemaFallback(clause)) => (None, format!(" | {clause}")),
        Some(AllSchemasUsing::TypedShared(shared)) => (Some(shared), String::new()),
        None => (None, String::new()),
    };

    let discovered_pairs = discover_using_pairs(
        terminal_defs,
        dedup_schemas,
        &rel_specs,
        dialect,
        typed_shared.map(|s| &s.col_keys),
    );
    for budget in SubqueryBudget::ALL {
        let prefix = budget.prefix();
        let predicate = budget.predicate();
        let _ = writeln!(out, "{prefix}join_constraint\t: K_ON sc_{predicate}{fallback}");
        using_pairs::emit_subquery_join_clause(
            out,
            prefix,
            &rel_specs,
            &discovered_pairs,
            typed_shared,
        );
    }
    let allow_correlation =
        analytical && has_catalog_columns && epoch_scope.required_unread_tables.is_none();
    mealy_heads::emit_subquery(
        out,
        "",
        "sc_select_value col_alias_opt",
        ["sc_result_column", "agg_res_col", "result_column"],
        [
            "subq_sc_expr",
            "subq_sc_grp",
            "subq_expr",
            "agg_having_expr",
        ],
        ["sc_ordering_term", "agg_ordering_term", "ordering_term"],
        allow_correlation,
        scoped_read,
    );
    for depth in 0..=1 {
        let prefix = format!("d{depth}_");
        let scalar = format!("sc_arg{depth}_");
        let aggregate = format!("{prefix}agg_");
        let _ = writeln!(out, "{prefix}sc_col: catalog_wildcard | ( {scalar}projection | {scalar}window ) col_alias_opt\n{prefix}agg_col: {aggregate}inner col_alias_opt\n{prefix}any_col: {prefix}sc_col | {prefix}agg_col");
        let _ = writeln!(out, "{prefix}sc_order: {scalar}arith SORT_DIR?\n{prefix}agg_order: {aggregate}measure SORT_DIR?\n{prefix}any_order: arg{depth}_arith SORT_DIR?");
        mealy_heads::emit_subquery(
            out,
            &prefix,
            &format!("( {scalar}projection | {scalar}window ) col_alias_opt"),
            [
                &format!("{prefix}sc_col"),
                &format!("{prefix}agg_col"),
                &format!("{prefix}any_col"),
            ],
            [
                &format!("sc_{prefix}expr"),
                &format!("{scalar}projection"),
                &format!("arg{depth}_value"),
                &format!("{aggregate}predicate"),
            ],
            [
                &format!("{prefix}sc_order"),
                &format!("{prefix}agg_order"),
                &format!("{prefix}any_order"),
            ],
            false,
            scoped_read,
        );
    }

    if !emit_full_select_scoping || rel_specs.is_empty() {
        if emit_full_select_scoping {
            mealy_heads::emit_fallback_select_rules(out);
        } else if analytical {
            mealy_heads::emit_fallback_select_rules(out);
            analytical::emit_analytical_select(
                out,
                &rel_specs,
                dedup_schemas,
                dialect,
                partition,
                has_catalog_columns,
                None,
                false,
                scoped_read,
                wide_read,
            );
        }
        return qual_rules;
    }

    let mut seen_columns = BTreeSet::new();
    let share_projection = !scoped_read && rel_specs.len() > MAX_PRE_FROM_PER_TABLE_SELECT_RELATIONS
        && rel_specs.iter().all(|rel| {
            !rel.untyped_any
                && !rel.has_self_fk
                && !rel.unscoped_wildcard_seen
                && rel.col_keys.iter().all(|key| seen_columns.insert(key))
        });
    let separate_join = !share_projection && (rel_specs.len() > 1 || any_self_fk);
    let unique_columns = multi_join::unique_join_columns(&rel_specs);
    let analytical_root = analytical && epoch_scope.required_unread_tables.is_none();
    let extra = if analytical_root {
        analytical::emit_analytical_select(out, &rel_specs, dedup_schemas, dialect, partition, has_catalog_columns, (rel_specs.len() >= 2).then_some(&unique_columns), separate_join, scoped_read, wide_read);
        " | analytical_root_select"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "select_stmt\t: select_single_ordered{}{extra}",
        if separate_join {
            " | select_join_multi_ordered"
        } else {
            ""
        }
    );
    out.push_str("limit_tail\t: K_LIMIT NUMERIC_LITERAL ( K_OFFSET NUMERIC_LITERAL )?\n");
    let suffix = if analytical_root { "anal_compound_suffix" } else { "compound_operator select_core limit_tail?" };
    let _ = writeln!(out, "compound_tail\t: {suffix}");
    if rel_specs.len() == 1 && !any_self_fk {
        out.push_str("select_core\t: select_single_core\n");
        single_table::emit_single_table_select_rules(out, &rel_specs, dialect, false, scoped_read, wide_read);
        return qual_rules;
    }

    let _ = writeln!(
        out,
        "select_core: select_single_core{}",
        if separate_join {
            " | select_join_multi"
        } else {
            ""
        }
    );
    single_table::emit_single_table_select_rules(out, &rel_specs, dialect, share_projection, scoped_read, wide_read);
    multi_join::emit_homonym_qualified_join_rules(
        out,
        terminal_defs,
        dedup_schemas,
        &rel_specs,
        partition,
        dialect,
        &qual_rules,
        all_schemas_using.as_ref(),
        &discovered_pairs,
        &unique_columns,
        separate_join,
        analytical && epoch_scope.required_unread_tables.is_none(),
        scoped_read,
        wide_read,
    );
    qual_rules
}
