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

/// Speculate physical FROM membership only while the catalog fits four bits.
pub(super) const MAX_SCOPED_QUALIFIER_RELATIONS: usize = 4;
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
    WideFrame { width: usize, allow_open: bool },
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
        if self.non_num_col_ref_rhs.as_deref() == Some("op_col") {
            return format!("op_{depth}any_{kind}");
        }
        match self.physical_scope {
            Some(PhysicalScope::Visible(mask)) => {
                format!("( {ordinary} | nested_{depth}{kind}_{mask} )")
            }
            Some(PhysicalScope::JoinedFrame { .. }) => {
                format!("( {ordinary} | pne_nested_{depth}{kind} )")
            }
            Some(PhysicalScope::WideFrame { allow_open, .. }) => {
                if allow_open {
                    format!("( pne_nested_{depth}{kind} | op_{depth}u_{kind} )")
                } else {
                    format!("pne_nested_{depth}{kind}")
                }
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

pub(super) fn emit_implicit_alias_terminal(out: &mut String) {
    let keywords = sqlparser::keywords::RESERVED_FOR_TABLE_ALIAS
        .iter()
        .map(|keyword| format!("{keyword:?}"))
        .collect::<Vec<_>>()
        .join("|");
    let _ = writeln!(
        out,
        "IMPLICIT_ALIAS: \" \" (CORR_ALIAS_IDENT & ~/(?i-u:{keywords})/ & ~/(?-u:(?:ORDER|GROUP)[a-zA-Z0-9_]*)/)"
    );
}

fn emit_open_alias_terminals(out: &mut String, alias_rule: &str) {
    out.push_str(concat!(
        "CROSS_JOIN: /[ \\n]{1,4}(?:CROSS[ \\n]{1,4}JOIN|cross[ \\n]{1,4}join)[ \\n]{1,4}/\n",
        "CORR_ALIAS_IDENT: IDENTIFIER & /(?-u:[a-zA-Z_][a-zA-Z0-9_]{0,29})/\n",
    ));
    emit_implicit_alias_terminal(out);
    let _ = writeln!(out, "{alias_rule}: K_AS CORR_ALIAS_IDENT | IMPLICIT_ALIAS");
}

fn emit_open_independent_projection(out: &mut String, rule: &str, item: &str, neutral: &str) {
    let any = format!("( {item} | {neutral} )");
    let tail = format!("{rule}_both");
    mealy_heads::emit_bounded_comma_tail(out, &tail, &any, MAX_SELECT_PROJECTION_COLS - 2);
    let _ = writeln!(out, "{rule}: {item} {rule}_i1 | {neutral} {rule}_n1");
    for (state, same, opposite) in [("i", item, neutral), ("n", neutral, item)] {
        for count in 1..MAX_SELECT_PROJECTION_COLS - 1 {
            let next = count + 1;
            let _ = writeln!(
                out,
                "{rule}_{state}{count}: \",\" ( {opposite} {tail}_{count} | {same} {rule}_{state}{next} )"
            );
        }
        let last = MAX_SELECT_PROJECTION_COLS - 1;
        let _ = writeln!(out, "{rule}_{state}{last}: \",\" {opposite}");
    }
}

fn emit_any_4hop_tail(
    out: &mut String,
    tail_prefix: &str,
    any_rel: &str,
    cond: &str,
    analytical: bool,
) {
    let hop = format!("{tail_prefix}_hop");
    if analytical {
        let _ = writeln!(
            out,
            "{hop}: JOIN_OP {any_rel} {cond} | CROSS_JOIN {any_rel}"
        );
    } else {
        let _ = writeln!(out, "{hop}: join_operator {any_rel} {cond}");
    }
    let _ = writeln!(out, "{tail_prefix}_4: {hop}?");
    for k in (1..=3).rev() {
        let next = k + 1;
        let _ = writeln!(out, "{tail_prefix}_{k}: ( {hop} {tail_prefix}_{next} )?");
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_witnessed_4hop_from(
    out: &mut String,
    from_rule: &str,
    need_prefix: &str,
    pre_rel: &str,
    witness_rel: &str,
    post_tail_prefix: &str,
    cond: &str,
    analytical: bool,
) {
    let _ = writeln!(
        out,
        "{from_rule}: {witness_rel} {post_tail_prefix}_1 | {pre_rel} {need_prefix}_1"
    );
    for h in 1..=3 {
        let next = h + 1;
        if analytical {
            let _ = writeln!(
                out,
                "{need_prefix}_{h}: JOIN_OP ( {witness_rel} {cond} {post_tail_prefix}_{next} | {pre_rel} {cond} {need_prefix}_{next} ) | CROSS_JOIN ( {witness_rel} {post_tail_prefix}_{next} | {pre_rel} {need_prefix}_{next} )"
            );
        } else {
            let _ = writeln!(
                out,
                "{need_prefix}_{h}: join_operator ( {witness_rel} {cond} {post_tail_prefix}_{next} | {pre_rel} {cond} {need_prefix}_{next} )"
            );
        }
    }
    if analytical {
        let _ = writeln!(
            out,
            "{need_prefix}_4: JOIN_OP {witness_rel} {cond} | CROSS_JOIN {witness_rel}"
        );
    } else {
        let _ = writeln!(out, "{need_prefix}_4: join_operator {witness_rel} {cond}");
    }
}

fn emit_empty_schema_open_select_rules(
    out: &mut String,
    emit_full_select_scoping: bool,
    analytical: bool,
) -> QualifiedColumnRules {
    let qual_rules = QualifiedColumnRules {
        has_qual_num: false,
        has_qual_non_num: false,
        has_qual_text: false,
        has_qual_bool: false,
        has_qual_any: false,
    };
    if analytical {
        emit_open_alias_terminals(out, "anal_alias");
        out.push_str("op_base_rel: table_name anal_alias?\n");
    } else {
        out.push_str("op_base_rel: table_name ( K_AS any_name )?\n");
    }

    for budget in SubqueryBudget::ALL {
        let prefix = budget.prefix();
        let predicate = budget.predicate();
        let constraint = format!("{prefix}join_constraint");
        let _ = writeln!(out, "{constraint}: K_ON sc_{predicate} | anal_using");
        let tail = format!("{prefix}oj");
        emit_any_4hop_tail(out, &tail, "op_base_rel", &constraint, analytical);
        let _ = writeln!(out, "{prefix}join_clause: op_base_rel {tail}_1");
    }

    mealy_heads::emit_subquery(
        out,
        "",
        "sc_select_value col_alias_opt",
        ["sc_result_column", "agg_res_col", "result_column"],
        ["sc_d1_expr", "sc_arg1_projection", "arg1_value", "d1_agg_predicate"],
        ["sc_ordering_term", "ordering_term"],
        false,
        false,
    );
    for depth in 0..=1 {
        let prefix = format!("d{depth}_");
        let scalar = format!("sc_arg{depth}_");
        let aggregate = format!("{prefix}agg_");
        let _ = writeln!(
            out,
            "{prefix}sc_col: catalog_wildcard | ( {scalar}projection | {scalar}window ) col_alias_opt\n{prefix}agg_col: {aggregate}inner col_alias_opt\n{prefix}any_col: {prefix}sc_col | {prefix}agg_col"
        );
        let _ = writeln!(
            out,
            "{prefix}sc_order: {scalar}arith SORT_DIR?\n{prefix}any_order: arg{depth}_arith SORT_DIR?"
        );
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
                &format!("{prefix}any_order"),
            ],
            false,
            false,
        );
    }

    if !analytical {
        if emit_full_select_scoping {
            mealy_heads::emit_fallback_select_rules(out);
        }
        return qual_rules;
    }

    out.push_str(concat!(
        "limit_tail: K_LIMIT NUMERIC_LITERAL ( K_OFFSET NUMERIC_LITERAL )?\n",
        "op_grp_val: non_num_col_ref arg_arith_op agg_proj_expr | agg_proj_expr arg_arith_op non_num_col_ref\n",
        "op_grp_calc: op_grp_val | NUM_FUNC1_OPEN op_grp_val \")\" | ROUND_OPEN op_grp_val ( \",\" sc_arg0_num )? \")\" | CAST_OPEN op_grp_val K_AS type_name \")\"\n",
        "op_grp_mark: op_grp_calc col_alias_opt\n",
        "op_lit_col: literal_value col_alias_opt\n",
    ));
    mealy_heads::emit_from_tails_ord_and_core(
        out,
        "fb_",
        Some("join_clause"),
        "sc_expr",
        "sc_proj_expr",
        "having_expr",
        "agg_having_expr",
        "sc_ordering_term",
        "ordering_term",
        false,
        mealy_heads::OrderedEnd::OrderOnly,
    );
    mealy_heads::emit_capped_projection(
        out,
        "select_single_ordered",
        "fbo_",
        MAX_SELECT_PROJECTION_COLS,
        ["sc_result_column", "agg_res_col", "result_column"],
        ["fb_f_sc_ord", "fb_f_agg_ord", "fb_f_grp_ord"],
        Some("op_grp_mark"),
        None,
    );
    mealy_heads::emit_capped_projection(
        out,
        "select_single_core",
        "fbc_",
        MAX_SELECT_PROJECTION_COLS,
        ["sc_result_column", "agg_res_col", "result_column"],
        ["fb_f_sc_core", "fb_f_agg_core", "fb_f_grp_core"],
        Some("op_grp_mark"),
        None,
    );
    emit_open_independent_projection(out, "op_sc_indep", "sc_result_column", "op_lit_col");
    emit_open_independent_projection(out, "op_agg_indep", "agg_res_col", "op_lit_col");
    out.push_str(concat!(
        "op_indep_ord: K_SELECT SELECT_MODIFIER? ( op_sc_indep fb_f_sc_ord | op_agg_indep fb_f_agg_ord )\n",
        "op_indep_core: K_SELECT SELECT_MODIFIER? ( op_sc_indep fb_f_sc_core | op_agg_indep fb_f_agg_core )\n",
        "op_flat_ord: select_single_ordered | op_indep_ord\n",
        "op_flat_core: select_single_core | op_indep_core\n",
        "op_flat_compound: op_flat_core COMPOUND_OP op_flat_ord\n",
        "op_derived_src: \"(\" ( op_flat_ord | op_flat_compound ) \")\" anal_alias? oj_1\n",
    ));
    mealy_heads::emit_from_tails_ord_and_core(
        out,
        "opd_",
        Some("op_derived_src"),
        "sc_expr",
        "sc_proj_expr",
        "having_expr",
        "agg_having_expr",
        "sc_ordering_term",
        "ordering_term",
        false,
        mealy_heads::OrderedEnd::OrderOnly,
    );
    mealy_heads::emit_capped_projection(
        out,
        "op_derived_mealy_ord",
        "opdo_",
        MAX_SELECT_PROJECTION_COLS,
        ["sc_result_column", "agg_res_col", "result_column"],
        ["opd_f_sc_ord", "opd_f_agg_ord", "opd_f_grp_ord"],
        Some("op_grp_mark"),
        None,
    );
    mealy_heads::emit_capped_projection(
        out,
        "op_derived_mealy_core",
        "opdc_",
        MAX_SELECT_PROJECTION_COLS,
        ["sc_result_column", "agg_res_col", "result_column"],
        ["opd_f_sc_core", "opd_f_agg_core", "opd_f_grp_core"],
        Some("op_grp_mark"),
        None,
    );
    out.push_str(concat!(
        "op_derived_indep_ord: K_SELECT SELECT_MODIFIER? ( op_sc_indep opd_f_sc_ord | op_agg_indep opd_f_agg_ord )\n",
        "op_derived_indep_core: K_SELECT SELECT_MODIFIER? ( op_sc_indep opd_f_sc_core | op_agg_indep opd_f_agg_core )\n",
        "op_derived_ord: op_derived_mealy_ord | op_derived_indep_ord\n",
        "op_derived_core: op_derived_mealy_core | op_derived_indep_core\n",
        "op_arm_ord: op_flat_ord | op_derived_ord\n",
        "op_arm_core: op_flat_core | op_derived_core\n",
        "op_compound: op_arm_core COMPOUND_OP op_arm_ord\n",
        "anal_scalar_row: K_SELECT anal_scalar_item ( \",\" anal_scalar_item ){0,9}\n",
        "anal_scalar_item: scalar_subquery ( arg_arith_op ( scalar_subquery | literal_value ) ){0,4} col_alias_opt\n",
        "analytical_without_with: op_indep_ord | op_derived_ord | op_compound | anal_scalar_row\n",
        "OPEN_CTE_NAME: IDENTIFIER & /[a-z_][a-z_0-9]*|[A-Z_][A-Z_0-9]*/\n",
        "anal_cte_cols: \"(\" any_name ( \",\" any_name ){0,9} \")\"\n",
        "anal_first_cte: OPEN_CTE_NAME anal_cte_cols? CTE_AS_OPEN op_arm_ord \")\"\n",
        "anal_with_query: op_arm_ord | op_compound\n",
        "anal_body_stmt: op_arm_ord\n",
    ));
    if emit_full_select_scoping {
        out.push_str(concat!(
            "select_stmt: select_single_ordered | analytical_without_with | WITH_HEAD anal_first_cte ( \",\" anal_first_cte ){0,2} anal_with_query\n",
            "select_core: op_arm_core\n",
        ));
    }
    qual_rules
}

fn emit_subquery_with_open_branch(
    out: &mut String,
    prefix: &str,
    single_expr: &str,
    projections: [&str; 3],
    clauses: [&str; 4],
    ordering: [&str; 2],
    allow_correlation: bool,
    scoped_physical: bool,
) {
    let mut buf = String::new();
    mealy_heads::emit_subquery(
        &mut buf,
        prefix,
        single_expr,
        projections,
        clauses,
        ordering,
        allow_correlation,
        scoped_physical,
    );
    let exists_head = format!("{prefix}exists_subquery_stmt:");
    let scalar_head = format!("{prefix}subquery_stmt:");
    for line in buf.lines() {
        out.push_str(line);
        if line.starts_with(&exists_head) {
            let _ = write!(out, " | op_{prefix}u_exists");
        } else if line.starts_with(&scalar_head) {
            let _ = write!(out, " | op_{prefix}u_scalar");
        }
        out.push('\n');
    }
}

fn emit_open_select_arm_pair(
    out: &mut String,
    tag: &str,
    fam: &str,
    fam_sc: &str,
    from_rhs: &str,
    analytical: bool,
) {
    let tails = format!("op_{tag}_");
    mealy_heads::emit_from_tails_ord_and_core(
        out,
        &tails,
        Some(from_rhs),
        &format!("{fam_sc}expr"),
        &format!("{fam_sc}proj_expr"),
        &format!("{fam}having_expr"),
        &format!("{fam}agg_having_expr"),
        &format!("{fam_sc}ordering_term"),
        &format!("{fam}ordering_term"),
        false,
        mealy_heads::OrderedEnd::OrderOnly,
    );
    let mealy_ord = if analytical {
        format!("op_{tag}_mealy_ord")
    } else {
        format!("op_{tag}_ord")
    };
    let mealy_core = if analytical {
        format!("op_{tag}_mealy_core")
    } else {
        format!("op_{tag}_core")
    };
    let sc_res = format!("{fam_sc}res_col");
    let agg_res = format!("{fam}agg_res_col");
    let any_res = format!("{fam}res_col");
    mealy_heads::emit_capped_projection(
        out,
        &mealy_ord,
        &format!("op_{tag}o_"),
        MAX_SELECT_PROJECTION_COLS,
        [&sc_res, &agg_res, &any_res],
        [
            &format!("{tails}f_sc_ord"),
            &format!("{tails}f_agg_ord"),
            &format!("{tails}f_grp_ord"),
        ],
        analytical.then_some("op_grp_mark"),
        None,
    );
    mealy_heads::emit_capped_projection(
        out,
        &mealy_core,
        &format!("op_{tag}c_"),
        MAX_SELECT_PROJECTION_COLS,
        [&sc_res, &agg_res, &any_res],
        [
            &format!("{tails}f_sc_core"),
            &format!("{tails}f_agg_core"),
            &format!("{tails}f_grp_core"),
        ],
        analytical.then_some("op_grp_mark"),
        None,
    );
    if analytical {
        let (sc_indep, agg_indep) = if fam == "anal_" {
            ("anal_body_sc_independent", "anal_body_agg_independent")
        } else {
            ("op_sc_indep", "op_agg_indep")
        };
        let _ = writeln!(
            out,
            concat!(
                "op_{tag}_indep_ord: K_SELECT SELECT_MODIFIER? ( {sc_indep} {tails}f_sc_ord | {agg_indep} {tails}f_agg_ord )\n",
                "op_{tag}_indep_core: K_SELECT SELECT_MODIFIER? ( {sc_indep} {tails}f_sc_core | {agg_indep} {tails}f_agg_core )\n",
                "op_{tag}_ord: {mealy_ord} | op_{tag}_indep_ord\n",
                "op_{tag}_core: {mealy_core} | op_{tag}_indep_core"
            ),
            tag = tag,
            tails = tails,
            sc_indep = sc_indep,
            agg_indep = agg_indep,
            mealy_ord = mealy_ord,
            mealy_core = mealy_core,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_wide_witnessed_4hop_from(
    out: &mut String,
    from_rule: &str,
    need_prefix: &str,
    rel_specs: &[CompiledReadRelationSpec],
    allow_cte_pre: bool,
    witness_rel: &str,
    post_tail_prefix: &str,
    pre_on_rule: &str,
    post_cond_rule: &str,
    analytical: bool,
) {
    let mut pos0 = vec![format!("{witness_rel} {post_tail_prefix}_1")];
    let z0 = format!("{need_prefix}_1_z");
    let _ = writeln!(out, "{z0}: {need_prefix}_1::0");
    if analytical {
        if allow_cte_pre {
            pos0.push(format!("( table_name anal_alias | CTE_NAME anal_alias? ) {z0}"));
        } else {
            pos0.push(format!("table_name anal_alias {z0}"));
        }
    } else {
        pos0.push(format!("table_name K_AS OPEN_QUALIFIER_IDENT {z0}"));
    }
    for (i, rel) in rel_specs.iter().enumerate() {
        let b0 = format!("{need_prefix}_1_b{i}");
        let mask = 1u64 << i;
        let _ = writeln!(out, "{b0}: {need_prefix}_1::{mask:#x}");
        pos0.push(format!("{} {b0}", rel.tbl_term_name));
    }
    let _ = writeln!(out, "{from_rule}: {}", pos0.join(" | "));

    for h in 1..=3 {
        let next = h + 1;
        let af = format!("{need_prefix}_af_{h}");
        let _ = writeln!(
            out,
            "{af}::_: ( {pre_on_rule}::_ {need_prefix}_{next}::_ ) %if le(_, 0xffffffffffffffff)"
        );
        let mut arms = vec![format!(
            "( JOIN_OP {witness_rel} {post_cond_rule} {post_tail_prefix}_{next} ) %if le(_, 0xffffffffffffffff)"
        )];
        if analytical {
            arms.push(format!(
                "( CROSS_JOIN {witness_rel} {post_tail_prefix}_{next} ) %if le(_, 0xffffffffffffffff)"
            ));
            let pre_alias = if allow_cte_pre {
                "( table_name anal_alias | CTE_NAME anal_alias? )"
            } else {
                "table_name anal_alias"
            };
            arms.push(format!(
                "( JOIN_OP {pre_alias} {af}::_ ) %if le(_, 0xffffffffffffffff)"
            ));
            arms.push(format!(
                "( CROSS_JOIN {pre_alias} {need_prefix}_{next}::_ ) %if le(_, 0xffffffffffffffff)"
            ));
        } else {
            arms.push(format!(
                "( JOIN_OP table_name K_AS OPEN_QUALIFIER_IDENT {af}::_ ) %if le(_, 0xffffffffffffffff)"
            ));
        }
        let cx_fwd = format!("{need_prefix}_cx_{h}");
        if analytical {
            let _ = writeln!(
                out,
                "{cx_fwd}::_: {need_prefix}_{next}::_ %if le(_, 0xffffffffffffffff)"
            );
        }
        for (i, rel) in rel_specs.iter().enumerate() {
            let tbl = &rel.tbl_term_name;
            let s_on = format!("{af}_s{i}");
            let _ = writeln!(
                out,
                "{s_on}::_: {af}::set_bit({i}) %if le(_, 0xffffffffffffffff)"
            );
            arms.push(format!("( JOIN_OP {tbl} {s_on}::_ ) %if bit_clear({i})"));
            if analytical {
                let s_cx = format!("{cx_fwd}_s{i}");
                let _ = writeln!(
                    out,
                    "{s_cx}::_: {cx_fwd}::set_bit({i}) %if le(_, 0xffffffffffffffff)"
                );
                arms.push(format!("( CROSS_JOIN {tbl} {s_cx}::_ ) %if bit_clear({i})"));
            }
        }
        let _ = writeln!(out, "{need_prefix}_{h}::_: {}", arms.join(" | "));
    }

    if analytical {
        let _ = writeln!(
            out,
            "{need_prefix}_4::_: ( JOIN_OP {witness_rel} {post_cond_rule} | CROSS_JOIN {witness_rel} ) %if le(_, 0xffffffffffffffff)"
        );
    } else {
        let _ = writeln!(
            out,
            "{need_prefix}_4::_: ( JOIN_OP {witness_rel} {post_cond_rule} ) %if le(_, 0xffffffffffffffff)"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_open_unprobed_supplement(
    out: &mut String,
    dedup_schemas: &[&TableSchema],
    rel_specs: &[CompiledReadRelationSpec],
    dialect: SqlDialectKind,
    emit_full_select_scoping: bool,
    analytical: bool,
    analytical_emitted: bool,
    scoped_read: bool,
    wide_read: bool,
) -> &'static str {
    let reuse_anal = analytical_emitted && !scoped_read;
    let (fam, fam_sc, star_rhs) = if reuse_anal {
        let anal_typing = ScopedColumnTyping {
            dialect,
            physical_scope: None,
            num_col_ref_rhs: None,
            non_num_col_ref_rhs: Some("anal_col".to_string()),
            text_col_ref_rhs: Some("anal_col".to_string()),
            bool_col_ref_rhs: None,
        };
        expr_family::emit_bounded_predicates(out, "anal_sc_", &anal_typing);
        let fused = wide_read && epoch_anti_replay::lexical_qualifiers(dedup_schemas, dialect);
        let star = if fused {
            "( qualified_star | AW_CATALOG_STAR )"
        } else if wide_read {
            "( qualified_star | table_name QUALIFIED_STAR )"
        } else {
            "qualified_star"
        };
        ("anal_", "anal_sc_", star)
    } else {
        let fused = wide_read && epoch_anti_replay::lexical_qualifiers(dedup_schemas, dialect);
        if fused {
            out.push_str(concat!(
                "OP_CATALOG_STAR: SCHEMA_TABLE_IDENT /\\.\\*/\n",
                "OP_CATALOG_FIELD: SCHEMA_TABLE_IDENT /\\.[ \\n]?/ ( IDENTIFIER | QUOTED_IDENT )\n",
                "op_col: any_name | qualifier_dot any_name | OP_CATALOG_FIELD\n",
                "op_qual_star: qualified_star | OP_CATALOG_STAR\n",
            ));
        } else if scoped_read || wide_read {
            out.push_str(concat!(
                "op_col: any_name | qualifier_dot any_name | table_name QUALIFIER_DOT any_name\n",
                "op_qual_star: qualified_star | table_name QUALIFIED_STAR\n",
            ));
        } else {
            out.push_str(concat!(
                "op_col: any_name | qualifier_dot any_name\n",
                "op_qual_star: qualified_star\n",
            ));
        }
        let op_typing = ScopedColumnTyping {
            dialect,
            physical_scope: None,
            num_col_ref_rhs: None,
            non_num_col_ref_rhs: Some("op_col".to_string()),
            text_col_ref_rhs: Some("op_col".to_string()),
            bool_col_ref_rhs: None,
        };
        expr_family::emit_full_scoped_select_exprs(out, "op_", "op_sc_", &op_typing, "op_qual_star", false);
        expr_family::emit_bounded_predicates(out, "op_sc_", &op_typing);
        ("op_", "op_sc_", "op_qual_star")
    };

    if analytical {
        if !analytical_emitted {
            emit_open_alias_terminals(out, "anal_alias");
        }
        out.push_str(concat!(
            "op_known_rel: table_name anal_alias?\n",
            "op_unprobed_rel: OPEN_QUALIFIER_IDENT anal_alias?\n",
            "op_any_rel: ( table_name | OPEN_QUALIFIER_IDENT ) anal_alias?\n",
        ));
    } else {
        out.push_str(concat!(
            "op_known_rel: table_name ( K_AS OPEN_QUALIFIER_IDENT )?\n",
            "op_unprobed_rel: OPEN_QUALIFIER_IDENT ( K_AS OPEN_QUALIFIER_IDENT )?\n",
            "op_any_rel: ( table_name | OPEN_QUALIFIER_IDENT ) ( K_AS OPEN_QUALIFIER_IDENT )?\n",
        ));
    }
    out.push_str("op_using: K_USING any_name ( \",\" any_name )* \")\"\n");

    for budget in SubqueryBudget::ALL {
        let depth = budget.prefix();
        let join_pred = format!("{fam_sc}{}", budget.predicate());
        let subq_where_pred = match budget {
            SubqueryBudget::Full => format!("{fam_sc}d1_expr"),
            SubqueryBudget::OneCall | SubqueryBudget::NoCalls => join_pred.clone(),
        };
        let cond = format!("op_{depth}join_cond");
        let _ = writeln!(out, "{cond}: K_ON {join_pred} | op_using");
        let tail = format!("op_{depth}tail");
        emit_any_4hop_tail(out, &tail, "op_any_rel", &cond, analytical);
        let any_from = format!("op_{depth}any_from");
        let _ = writeln!(out, "{any_from}: op_any_rel {tail}_1");
        let u_from = format!("op_{depth}u_from");
        let need = format!("op_{depth}need");
        if wide_read {
            let pre_on = if budget == SubqueryBudget::Full && analytical_emitted {
                "wide_anal_phys_on".to_string()
            } else {
                format!("wide_{depth}nested_on")
            };
            emit_wide_witnessed_4hop_from(
                out,
                &u_from,
                &need,
                rel_specs,
                false,
                "op_unprobed_rel",
                &tail,
                &pre_on,
                &cond,
                analytical,
            );
        } else {
            emit_witnessed_4hop_from(
                out,
                &u_from,
                &need,
                "op_known_rel",
                "op_unprobed_rel",
                &tail,
                &cond,
                analytical,
            );
        }

        let (single_sc, sc_item, agg_item, any_item, grp_expr, hav_expr, agg_hav, sc_ord, any_ord) =
            match budget {
                SubqueryBudget::Full => (
                    format!("{fam_sc}select_value col_alias_opt"),
                    format!("{fam_sc}res_col"),
                    format!("{fam}agg_res_col"),
                    format!("{fam}res_col"),
                    format!("{fam_sc}arg1_value"),
                    format!("{fam}arg1_value"),
                    format!("{fam}d1_agg_predicate"),
                    format!("{fam_sc}ordering_term"),
                    format!("{fam}ordering_term"),
                ),
                SubqueryBudget::NoCalls | SubqueryBudget::OneCall => {
                    let d = if budget == SubqueryBudget::NoCalls { 0 } else { 1 };
                    let sc_arg = format!("{fam_sc}arg{d}_");
                    let agg_arg = format!("{fam}d{d}_agg_");
                    let measure = if dialect == SqlDialectKind::Postgres { "num" } else { "value" };
                    expr_family::emit_window(
                        out,
                        &sc_arg,
                        &format!("{sc_arg}value"),
                        &format!("{sc_arg}{measure}"),
                        &format!("{sc_arg}arith"),
                    );
                    let p = format!("op_d{d}_");
                    let _ = writeln!(
                        out,
                        concat!(
                            "{p}sc_col: \"*\" | {star_rhs} | ( {sc_arg}value | {sc_arg}window ) col_alias_opt\n",
                            "{p}agg_col: {agg_arg}inner col_alias_opt\n",
                            "{p}any_col: {p}sc_col | {p}agg_col\n",
                            "{p}sc_order: {sc_arg}arith SORT_DIR?\n",
                            "{p}any_order: {fam}arg{d}_arith SORT_DIR?"
                        ),
                        p = p,
                        star_rhs = star_rhs,
                        sc_arg = sc_arg,
                        agg_arg = agg_arg,
                        fam = fam,
                        d = d,
                    );
                    (
                        format!("( {sc_arg}value | {sc_arg}window ) col_alias_opt"),
                        format!("{p}sc_col"),
                        format!("{p}agg_col"),
                        format!("{p}any_col"),
                        format!("{sc_arg}value"),
                        format!("{fam}arg{d}_value"),
                        format!("{agg_arg}predicate"),
                        format!("{p}sc_order"),
                        format!("{p}any_order"),
                    )
                }
            };

        for (kind_tag, src_rule) in [("u", &u_from), ("any", &any_from)] {
            if reuse_anal && kind_tag == "any" {
                continue;
            }
            let sub = format!("op_{depth}{kind_tag}_subq_");
            let _ = writeln!(
                out,
                concat!(
                    "{sub}source: K_FROM {src} ( K_WHERE {pred} )?\n",
                    "{sub}group: K_GROUP K_BY {grp} ( \",\" {grp} ){{0,4}} ( K_HAVING {hav} )?\n",
                    "{sub}ord_sc: ( K_ORDER K_BY {sc_ord} ( \",\" {sc_ord} )? )? subq_limit_opt\n",
                    "{sub}ord_any: ( K_ORDER K_BY {any_ord} ( \",\" {any_ord} )? )? subq_limit_opt\n",
                    "{sub}from_sc: {sub}source ( {sub}group {sub}ord_any | {sub}ord_sc )\n",
                    "{sub}from_agg: {sub}source ( {sub}group ( K_ORDER K_BY {any_ord} ( \",\" {any_ord} )? )? | K_HAVING {agg_hav} )? subq_limit_opt\n",
                    "{sub}from_grp: {sub}source {sub}group {sub}ord_any"
                ),
                sub = sub,
                src = src_rule,
                pred = subq_where_pred,
                grp = grp_expr,
                hav = hav_expr,
                agg_hav = agg_hav,
                sc_ord = sc_ord,
                any_ord = any_ord,
            );
            let exists_list = format!("{sub}exists_list");
            mealy_heads::emit_capped_projection(
                out,
                &exists_list,
                &sub,
                6,
                [&sc_item, &agg_item, &any_item],
                [
                    &format!("{sub}from_sc"),
                    &format!("{sub}from_agg"),
                    &format!("{sub}from_grp"),
                ],
                None,
                None,
            );
            let _ = writeln!(
                out,
                "op_{depth}{kind_tag}_exists: {exists_list} | K_SELECT SELECT_MODIFIER? \"1\" {sub}from_sc"
            );
            let _ = writeln!(
                out,
                "op_{depth}{kind_tag}_scalar: K_SELECT SELECT_MODIFIER? ( {single_sc} {sub}from_sc | {agg_item} {sub}from_agg )"
            );
        }
    }

    if analytical {
        let _ = writeln!(
            out,
            concat!(
                "op_grp_val: {fam}non_num_col_ref arg_arith_op {fam}agg_proj_expr | {fam}agg_proj_expr arg_arith_op {fam}non_num_col_ref\n",
                "op_grp_calc: op_grp_val | NUM_FUNC1_OPEN op_grp_val \")\" | ROUND_OPEN op_grp_val ( \",\" {fam_sc}arg0_num )? \")\" | CAST_OPEN op_grp_val K_AS type_name \")\"\n",
                "op_grp_mark: op_grp_calc col_alias_opt"
            ),
            fam = fam,
            fam_sc = fam_sc,
        );
        if !reuse_anal {
            out.push_str("op_lit_col: literal_value col_alias_opt\n");
            emit_open_independent_projection(out, "op_sc_indep", &format!("{fam_sc}res_col"), "op_lit_col");
            emit_open_independent_projection(out, "op_agg_indep", &format!("{fam}agg_res_col"), "op_lit_col");
        }
    }

    if !analytical_emitted {
        emit_open_select_arm_pair(out, "u", fam, fam_sc, "op_u_from", analytical);
        emit_open_select_arm_pair(out, "any", fam, fam_sc, "op_any_from", analytical);
        if emit_full_select_scoping {
            out.push_str(
                "op_strict_root: op_u_ord | op_u_core compound_operator op_any_ord | select_core compound_operator op_u_ord\n",
            );
        }
        return " | op_strict_root";
    }

    emit_open_select_arm_pair(out, "u_flat", fam, fam_sc, "op_u_from", true);
    emit_open_select_arm_pair(out, "any_flat", fam, fam_sc, "op_any_from", true);
    if !emit_full_select_scoping {
        out.push_str(concat!(
            "OP_NON_CTE_IDENT: OPEN_QUALIFIER_IDENT & ~CTE_NAME\n",
            "op_non_cte_rel: OP_NON_CTE_IDENT anal_alias?\n",
        ));
        emit_witnessed_4hop_from(
            out,
            "op_non_cte_from",
            "op_nc_need",
            "anal_body_rel",
            "op_non_cte_rel",
            "op_tail",
            "op_join_cond",
            true,
        );
        emit_open_select_arm_pair(out, "non_cte_u", fam, fam_sc, "op_non_cte_from", true);
        out.push_str(concat!(
            "op_dml_select: op_u_flat_ord | op_u_flat_core COMPOUND_OP op_any_flat_ord\n",
            "op_cte_cols: \"(\" any_name ( \",\" any_name ){0,9} \")\"\n",
            "op_first_cte: CTE_NAME op_cte_cols? CTE_AS_OPEN op_u_flat_ord \")\"\n",
            "op_any_with_query: op_any_flat_ord | op_any_flat_core COMPOUND_OP op_any_flat_ord\n",
            "op_non_cte_with_query: op_non_cte_u_ord | op_non_cte_u_core COMPOUND_OP op_any_flat_ord | anal_with_arm COMPOUND_OP op_non_cte_u_ord\n",
        ));
        return "";
    }
    if wide_read {
        emit_wide_witnessed_4hop_from(
            out,
            "op_drv_known_u_from",
            "op_drv_need",
            rel_specs,
            false,
            "op_unprobed_rel",
            "op_tail",
            "wide_anal_phys_on",
            "op_join_cond",
            true,
        );
        out.push_str(concat!(
            "op_derived_u_inner: op_u_flat_ord | op_u_flat_core COMPOUND_OP op_any_flat_ord | anal_flat_source_stmt COMPOUND_OP op_u_flat_ord\n",
            "op_drv_p_head: \"(\" ( anal_flat_source_stmt | anal_flat_compound ) \")\" anal_alias? op_drv_need_1_z\n",
            "op_derived_u_src: \"(\" op_derived_u_inner \")\" anal_alias? op_tail_1 | op_drv_p_head\n",
        ));
    } else {
        out.push_str(concat!(
            "op_derived_u_inner: op_u_flat_ord | op_u_flat_core COMPOUND_OP op_any_flat_ord | anal_flat_source_stmt COMPOUND_OP op_u_flat_ord\n",
            "op_derived_u_src: \"(\" op_derived_u_inner \")\" anal_alias? op_tail_1 | \"(\" ( anal_flat_source_stmt | anal_flat_compound ) \")\" anal_alias? op_need_1\n",
        ));
    }
    out.push_str(concat!(
        "op_derived_any_src: \"(\" ( op_any_flat_ord | op_any_flat_core COMPOUND_OP op_any_flat_ord ) \")\" anal_alias? op_tail_1\n",
    ));
    emit_open_select_arm_pair(out, "drv_u", fam, fam_sc, "op_derived_u_src", true);
    emit_open_select_arm_pair(out, "drv_any", fam, fam_sc, "op_derived_any_src", true);
    out.push_str(concat!(
        "op_u_arm_ord: op_u_flat_ord | op_drv_u_ord\n",
        "op_u_arm_core: op_u_flat_core | op_drv_u_core\n",
        "op_any_arm_ord: op_any_flat_ord | op_drv_any_ord\n",
        "op_any_arm_core: op_any_flat_core | op_drv_any_core\n",
        "op_u_compound: op_u_arm_core COMPOUND_OP op_any_arm_ord\n",
        "op_dml_select: op_u_arm_ord | op_u_compound\n",
        "OP_NON_CTE_IDENT: OPEN_QUALIFIER_IDENT & ~CTE_NAME\n",
        "op_non_cte_rel: OP_NON_CTE_IDENT anal_alias?\n",
    ));
    if wide_read {
        emit_wide_witnessed_4hop_from(
            out,
            "op_non_cte_from",
            "op_nc_need",
            rel_specs,
            true,
            "op_non_cte_rel",
            "op_tail",
            "wide_anal_on",
            "op_join_cond",
            true,
        );
    } else {
        emit_witnessed_4hop_from(
            out,
            "op_non_cte_from",
            "op_nc_need",
            "anal_body_rel",
            "op_non_cte_rel",
            "op_tail",
            "op_join_cond",
            true,
        );
    }
    emit_open_select_arm_pair(out, "non_cte_u", fam, fam_sc, "op_non_cte_from", true);
    out.push_str(concat!(
        "op_non_cte_with_query: op_non_cte_u_ord | op_non_cte_u_core COMPOUND_OP op_any_arm_ord | anal_with_arm COMPOUND_OP op_non_cte_u_ord\n",
        "op_cte_cols: \"(\" any_name ( \",\" any_name ){0,9} \")\"\n",
        "op_first_cte: CTE_NAME op_cte_cols? CTE_AS_OPEN op_u_flat_ord \")\"\n",
        "op_any_cte: CTE_NAME op_cte_cols? CTE_AS_OPEN op_any_flat_ord \")\"\n",
        "op_non_cte_cte: CTE_NAME op_cte_cols? CTE_AS_OPEN op_non_cte_u_ord \")\"\n",
        "op_any_with_query: op_any_arm_ord | op_any_arm_core COMPOUND_OP op_any_arm_ord\n",
        "op_with_after_known_1: \",\" ( op_non_cte_cte ( \",\" op_any_cte )? op_any_with_query | anal_cte ( \",\" op_non_cte_cte op_any_with_query | ( \",\" anal_cte )? op_non_cte_with_query ) ) | op_non_cte_with_query\n",
        "op_with_u_stmt: WITH_HEAD ( op_first_cte ( \",\" op_any_cte ){0,2} op_any_with_query | anal_first_cte op_with_after_known_1 )\n",
    ));
    if emit_full_select_scoping {
        out.push_str(
            "op_root_select: op_u_arm_ord | op_u_compound | anal_plain_stmt COMPOUND_OP op_u_arm_ord | op_with_u_stmt\n",
        );
    }
    " | op_root_select"
}

fn emit_empty_schema_closed_select_rules(
    out: &mut String,
    emit_full_select_scoping: bool,
) -> QualifiedColumnRules {
    out.push_str(concat!(
        "limit_tail: K_LIMIT NUMERIC_LITERAL ( K_OFFSET NUMERIC_LITERAL )?\n",
        "empty_catalog_scalar: K_SELECT SELECT_MODIFIER? literal_value col_alias_opt ( \",\" literal_value col_alias_opt ){0,9}\n",
        "subquery_stmt: empty_catalog_scalar\n",
        "exists_subquery_stmt: empty_catalog_scalar\n",
        "d0_subquery_stmt: empty_catalog_scalar\n",
        "d0_exists_subquery_stmt: empty_catalog_scalar\n",
        "d1_subquery_stmt: empty_catalog_scalar\n",
        "d1_exists_subquery_stmt: empty_catalog_scalar\n",
    ));
    if emit_full_select_scoping {
        out.push_str("select_core: empty_catalog_scalar\nselect_stmt: select_core limit_tail?\n");
    }
    QualifiedColumnRules {
        has_qual_num: false,
        has_qual_non_num: false,
        has_qual_text: false,
        has_qual_bool: false,
        has_qual_any: false,
    }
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
    allow_open_relations: bool,
) -> QualifiedColumnRules {
    if dedup_schemas.is_empty() {
        if !allow_open_relations {
            return emit_empty_schema_closed_select_rules(out, emit_full_select_scoping);
        }
        return emit_empty_schema_open_select_rules(out, emit_full_select_scoping, analytical);
    }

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
    let emit_subq = if allow_open_relations {
        emit_subquery_with_open_branch
    } else {
        mealy_heads::emit_subquery
    };
    emit_subq(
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
        ["sc_ordering_term", "ordering_term"],
        allow_correlation,
        scoped_read,
    );
    for depth in 0..=1 {
        let prefix = format!("d{depth}_");
        let scalar = format!("sc_arg{depth}_");
        let aggregate = format!("{prefix}agg_");
        let _ = writeln!(out, "{prefix}sc_col: catalog_wildcard | ( {scalar}projection | {scalar}window ) col_alias_opt\n{prefix}agg_col: {aggregate}inner col_alias_opt\n{prefix}any_col: {prefix}sc_col | {prefix}agg_col");
        let _ = writeln!(out, "{prefix}sc_order: {scalar}arith SORT_DIR?\n{prefix}any_order: arg{depth}_arith SORT_DIR?");
        emit_subq(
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
                allow_open_relations,
            );
        }
        if allow_open_relations {
            let _ = emit_open_unprobed_supplement(
                out,
                dedup_schemas,
                &rel_specs,
                dialect,
                emit_full_select_scoping,
                analytical,
                !emit_full_select_scoping && analytical,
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
        analytical::emit_analytical_select(out, &rel_specs, dedup_schemas, dialect, partition, has_catalog_columns, (rel_specs.len() >= 2).then_some(&unique_columns), separate_join, scoped_read, wide_read, allow_open_relations);
        " | analytical_root_select"
    } else {
        ""
    };
    let open_extra = if allow_open_relations {
        emit_open_unprobed_supplement(
            out,
            dedup_schemas,
            &rel_specs,
            dialect,
            true,
            analytical,
            analytical_root,
            scoped_read,
            wide_read,
        )
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "select_stmt\t: select_single_ordered{}{extra}{open_extra}",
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
        allow_open_relations,
    );
    qual_rules
}
