//! Prompt-blind (`∀prompt`) context-free `SELECT` / `JOIN` column scoping and shared parametric
//! typed-expression emitter (`select_scoping.rs`).
//!
//! Enforces four structural `H = 0` invariants across `Mode::Read` and `Mode::Write`:
//! 1. **Exact `table_name.col` Binding (`O(1)` active Earley states, `0` open-class table aliases):**
//!    Open-class table aliases (`ALIAS_DOT_PREFIX`, `table_alias_opt`), `WITH` CTEs, derived-table
//!    `FROM (SELECT ...)` subqueries, and Postgres-invalid `HAVING column_alias` terms are omitted
//!    so every qualified column reference binds context-freely to its physical `TableSchema`.
//! 2. **Single-Table `O(1)` Collapse (`n_rels == 1 && !any_self_fk`):**
//!    When only one relation is probed and it carries no self-referencing FK, `select_core` lowers
//!    directly to `select_single_core` (`0` `select_join_multi` rules emitted).
//! 3. **2-Branch `select_single_core | select_join_multi` Homonym-Qualified `JOIN` (`K = 2`):**
//!    Inside `select_join_multi` (`>= 1` `JOIN`), columns shared by `>= 2` probed relations
//!    (or belonging to a self-FK table) must be qualified, except inside `USING (...)`, preventing
//!    `ambiguous column name` errors while preserving bare unique columns.
//! 4. **Closed Self-FK Escape Hatch (`"self_a"` / `"self_b"`):**
//!    Strictly when a probed `TableSchema` has a self-referencing FK (`fk.parent_table == table_name`
//!    under [`crate::TableName::for_dialect`]), `join_multi_clause` admits
//!    `{tbl_term} K_AS "self_a" join_operator {tbl_term} K_AS "self_b" jn_join_constraint` and binds
//!    `self_a.` / `self_b.` exclusively to that table's typed columns inside `jn_`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use portia_core::{ColumnSchema, TableSchema};

use crate::backend::SqlDialectKind;
use crate::TableName;

use super::keywords_and_idents::compile_schema_ident_terminal;
use super::numeric_exprs::{
    column_homonym_key, partition_cross_table_columns, SelectExprColumnPartition,
};

const MAX_PRE_FROM_PER_TABLE_SELECT_RELATIONS: usize = 4;

/// Closed 3-state column-reference typing for a scoped expression family (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ScopedColumnTyping {
    Mixed {
        num_col_ref_rhs: String,
        non_num_col_ref_rhs: String,
    },
    NumericOnly {
        num_col_ref_rhs: String,
    },
    NonNumericOnly {
        non_num_col_ref_rhs: String,
    },
}

/// Emit a complete unambiguous typed SQL expression hierarchy prefixed by `p` (e.g. `"s0_"`, `"jn_"`, `"w0_"`).
///
/// - `include_proj`: emits `{p}proj_expr` non-literal projection rules when `true`.
/// - `allow_agg`: includes `COUNT`/`SUM`/`AVG`/`MIN`/`MAX` when `true`; omits aggregates for
///   top-level `UPDATE` / `DELETE` scalar expressions when `false`.
pub(super) fn emit_scoped_expr_family(
    out: &mut String,
    p: &str,
    typing: &ScopedColumnTyping,
    include_proj: bool,
    allow_agg: bool,
) {
    if allow_agg {
        let _ = writeln!(
            out,
            concat!(
                "{p}function_call\t: COUNT_OPEN ( \"*\" | K_DISTINCT? {p}sc_expr ) \")\"\n",
                "                | AGG_OPEN K_DISTINCT? {p}sc_expr \")\"\n",
                "                | FUNC1_OPEN {p}expr \")\"\n",
                "                | ROUND_OPEN {p}expr ( \",\" {p}expr )? \")\"\n",
                "                | NULLIF_OPEN {p}expr \",\" {p}expr \")\"\n",
                "                | SUBSTR_OPEN {p}expr \",\" {p}expr ( \",\" {p}expr )? \")\"\n",
                "                | REPLACE_OPEN {p}expr \",\" {p}expr \",\" {p}expr \")\"\n",
                "                | COALESCE_OPEN {p}expr ( \",\" {p}expr )+ \")\""
            ),
            p = p
        );
    } else {
        let _ = writeln!(
            out,
            concat!(
                "{p}function_call\t: FUNC1_OPEN {p}expr \")\"\n",
                "                | ROUND_OPEN {p}expr ( \",\" {p}expr )? \")\"\n",
                "                | NULLIF_OPEN {p}expr \",\" {p}expr \")\"\n",
                "                | SUBSTR_OPEN {p}expr \",\" {p}expr ( \",\" {p}expr )? \")\"\n",
                "                | REPLACE_OPEN {p}expr \",\" {p}expr \",\" {p}expr \")\"\n",
                "                | COALESCE_OPEN {p}expr ( \",\" {p}expr )+ \")\""
            ),
            p = p
        );
    }

    let _ = writeln!(
        out,
        concat!(
            "{p}expr : {p}or_expr\n",
            "{p}or_expr : {p}and_expr ( K_OR {p}and_expr )*\n",
            "{p}and_expr : {p}not_expr ( K_AND {p}not_expr )*\n",
            "{p}not_expr : K_NOT? {p}cmp_expr\n",
            "{p}non_str_expr : {p}non_str_or\n",
            "{p}non_str_or : {p}non_str_and ( K_OR {p}and_expr )*\n",
            "{p}non_str_and : {p}non_str_not ( K_AND {p}not_expr )*\n",
            "{p}non_str_not : K_NOT {p}cmp_expr | {p}non_str_cmp\n",
            "{p}gen_cmp_tail : cmp_op {p}add_expr | IS_PRED | LIKE_OP {p}add_expr ( K_ESCAPE {p}add_expr )? | BETWEEN_OP {p}add_expr K_AND {p}add_expr | IN_OP \"(\" ( subquery_stmt | {p}expr ( \",\" {p}expr )* ) \")\"\n",
            "{p}num_cmp_tail : cmp_op {p}non_str_add | IS_PRED | BETWEEN_OP {p}non_str_add K_AND {p}non_str_add | IN_OP \"(\" ( subquery_stmt | {p}non_str_expr ( \",\" {p}non_str_expr )* ) \")\"\n",
            "{p}str_cmp_tail : cmp_op {p}non_num_add | IS_PRED | LIKE_OP {p}add_expr ( K_ESCAPE {p}add_expr )? | BETWEEN_OP {p}non_num_add K_AND {p}non_num_add | IN_OP \"(\" ( subquery_stmt | {p}expr ( \",\" {p}expr )* ) \")\"\n",
            "{p}arith_op_expr : ( \"-\" | \"+\" ) {p}arith_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )* ( ( \"+\" | \"-\" ) {p}arith_mul )*\n",
            "              | {p}arith_atom ( \"*\" | \"/\" | \"%\" ) {p}arith_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )* ( ( \"+\" | \"-\" ) {p}arith_mul )*\n",
            "              | {p}arith_atom ( \"+\" | \"-\" ) {p}arith_mul ( ( \"+\" | \"-\" ) {p}arith_mul )*\n",
            "{p}arith_mul : {p}arith_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )*\n",
            "{p}case_expr : K_CASE ( WHEN_HEAD {p}expr K_THEN {p}expr | {p}expr K_WHEN {p}expr K_THEN {p}expr ) ( K_WHEN {p}expr K_THEN {p}expr )* ( K_ELSE {p}expr )? K_END\n",
            "{p}arith_atom : non_str_literal | {p}function_call | {p}col_ref | \"(\" {p}expr \")\" | CAST_OPEN {p}expr K_AS type_name \")\" | EXISTS_OPEN exists_subquery_stmt \")\" | \"(\" subquery_stmt \")\" | {p}case_expr\n",
            "{p}non_col_other_atom : non_str_literal | {p}function_call | \"(\" {p}expr \")\" | CAST_OPEN {p}expr K_AS type_name \")\" | EXISTS_OPEN exists_subquery_stmt \")\" | \"(\" subquery_stmt \")\" | {p}case_expr\n",
            "{p}gen_non_str : {p}arith_op_expr | {p}other_atom\n",
            "{p}concat_lhs : {p}arith_op_expr | {p}atom_expr\n",
            "{p}concat_expr : {p}concat_lhs ( \"||\" {p}concat_lhs )+\n",
            "{p}str_val_expr : STRING_LITERAL | {p}concat_expr\n",
            "{p}non_num_add : {p}str_val_expr | {p}gen_non_str\n",
            "{p}atom_expr : literal_value | {p}function_call | {p}col_ref | \"(\" {p}expr \")\" | CAST_OPEN {p}expr K_AS type_name \")\" | EXISTS_OPEN exists_subquery_stmt \")\" | \"(\" subquery_stmt \")\" | {p}case_expr"
        ),
        p = p
    );

    if include_proj {
        let _ = writeln!(
            out,
            concat!(
                "{p}proj_expr\t: {p}proj_or_expr\n",
                "{p}proj_or_expr\t: {p}proj_and_expr ( K_OR {p}and_expr )*\n",
                "{p}proj_and_expr\t: {p}proj_not_expr ( K_AND {p}not_expr )*\n",
                "{p}proj_not_expr\t: K_NOT? {p}proj_cmp_expr\n",
                "{p}proj_op_add\t: ( \"-\" | \"+\" ) {p}proj_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )* ( ( \"+\" | \"-\" ) {p}arith_mul )* ( \"||\" {p}concat_lhs )*\n",
                "                | {p}proj_atom ( \"*\" | \"/\" | \"%\" ) {p}arith_atom ( ( \"*\" | \"/\" | \"%\" ) {p}arith_atom )* ( ( \"+\" | \"-\" ) {p}arith_mul )* ( \"||\" {p}concat_lhs )*\n",
                "                | {p}proj_atom ( \"+\" | \"-\" ) {p}arith_mul ( ( \"+\" | \"-\" ) {p}arith_mul )* ( \"||\" {p}concat_lhs )*\n",
                "                | {p}proj_atom ( \"||\" {p}concat_lhs )+\n",
                "{p}proj_gen_add\t: {p}proj_op_add | {p}proj_other_atom\n",
                "{p}proj_non_col_atom : {p}function_call | \"(\" {p}proj_expr \")\" | CAST_OPEN {p}expr K_AS type_name \")\" | EXISTS_OPEN exists_subquery_stmt \")\" | \"(\" subquery_stmt \")\" | {p}case_expr"
            ),
            p = p
        );
    }

    match typing {
        ScopedColumnTyping::Mixed {
            num_col_ref_rhs,
            non_num_col_ref_rhs,
        } => {
            let _ = writeln!(
                out,
                concat!(
                    "{p}num_col_ref : {num}\n",
                    "{p}non_num_col_ref : {non_num}\n",
                    "{p}col_ref : {p}num_col_ref | {p}non_num_col_ref\n",
                    "{p}other_atom : {p}non_num_col_ref | {p}non_col_other_atom\n",
                    "{p}non_str_add : {p}num_col_ref | {p}gen_non_str\n",
                    "{p}add_expr : {p}num_col_ref | {p}non_num_add\n",
                    "{p}cmp_expr : {p}num_col_ref {p}num_cmp_tail? | {p}str_val_expr {p}str_cmp_tail? | {p}gen_non_str {p}gen_cmp_tail?\n",
                    "{p}non_str_cmp : {p}num_col_ref {p}num_cmp_tail? | {p}gen_non_str {p}gen_cmp_tail?"
                ),
                p = p,
                num = num_col_ref_rhs,
                non_num = non_num_col_ref_rhs,
            );
            if include_proj {
                let _ = writeln!(
                    out,
                    concat!(
                        "{p}proj_cmp_expr\t: {p}num_col_ref {p}num_cmp_tail? | {p}proj_gen_add {p}gen_cmp_tail?\n",
                        "{p}proj_other_atom\t: {p}non_num_col_ref | {p}proj_non_col_atom\n",
                        "{p}proj_atom\t: {p}num_col_ref | {p}proj_other_atom"
                    ),
                    p = p
                );
            }
        }
        ScopedColumnTyping::NumericOnly { num_col_ref_rhs } => {
            let _ = writeln!(
                out,
                concat!(
                    "{p}num_col_ref : {num}\n",
                    "{p}col_ref : {p}num_col_ref\n",
                    "{p}other_atom : {p}non_col_other_atom\n",
                    "{p}non_str_add : {p}num_col_ref | {p}gen_non_str\n",
                    "{p}add_expr : {p}num_col_ref | {p}non_num_add\n",
                    "{p}cmp_expr : {p}num_col_ref {p}num_cmp_tail? | {p}str_val_expr {p}str_cmp_tail? | {p}gen_non_str {p}gen_cmp_tail?\n",
                    "{p}non_str_cmp : {p}num_col_ref {p}num_cmp_tail? | {p}gen_non_str {p}gen_cmp_tail?"
                ),
                p = p,
                num = num_col_ref_rhs,
            );
            if include_proj {
                let _ = writeln!(
                    out,
                    concat!(
                        "{p}proj_cmp_expr\t: {p}num_col_ref {p}num_cmp_tail? | {p}proj_gen_add {p}gen_cmp_tail?\n",
                        "{p}proj_other_atom\t: {p}proj_non_col_atom\n",
                        "{p}proj_atom\t: {p}num_col_ref | {p}proj_other_atom"
                    ),
                    p = p
                );
            }
        }
        ScopedColumnTyping::NonNumericOnly {
            non_num_col_ref_rhs,
        } => {
            let _ = writeln!(
                out,
                concat!(
                    "{p}non_num_col_ref : {non_num}\n",
                    "{p}col_ref : {p}non_num_col_ref\n",
                    "{p}other_atom : {p}non_num_col_ref | {p}non_col_other_atom\n",
                    "{p}non_str_add : {p}gen_non_str\n",
                    "{p}add_expr : {p}non_num_add\n",
                    "{p}cmp_expr : {p}str_val_expr {p}str_cmp_tail? | {p}gen_non_str {p}gen_cmp_tail?\n",
                    "{p}non_str_cmp : {p}gen_non_str {p}gen_cmp_tail?"
                ),
                p = p,
                non_num = non_num_col_ref_rhs,
            );
            if include_proj {
                let _ = writeln!(
                    out,
                    concat!(
                        "{p}proj_cmp_expr\t: {p}proj_gen_add {p}gen_cmp_tail?\n",
                        "{p}proj_other_atom\t: {p}non_num_col_ref | {p}proj_non_col_atom\n",
                        "{p}proj_atom\t: {p}proj_other_atom"
                    ),
                    p = p
                );
            }
        }
    }
}

struct CompiledReadRelationSpec {
    schema_idx: usize,
    tbl_term_name: String,
    num_term_name: Option<String>,
    non_num_term_name: Option<String>,
    untyped_any: bool,
    has_self_fk: bool,
    unscoped_wildcard_seen: bool,
    allowed_single: bool,
}

fn extract_unscoped_wildcard_read_table(sql: &str, dialect: SqlDialectKind) -> Option<TableName> {
    use sqlparser::ast::{GroupByExpr, SelectItem, SetExpr, Statement, TableFactor};
    use sqlparser::parser::Parser as SqlParser;

    let mut stmts = SqlParser::parse_sql(dialect.sqlparser_dialect(), sql).ok()?;
    if stmts.len() != 1 {
        return None;
    }
    let Statement::Query(query) = stmts.pop()? else {
        return None;
    };
    if query.with.is_some()
        || query.order_by.is_some()
        || query.limit.is_some()
        || query.offset.is_some()
        || query.fetch.is_some()
    {
        return None;
    }
    let SetExpr::Select(sel) = query.body.as_ref() else {
        return None;
    };
    if sel.distinct.is_some() || sel.selection.is_some() || sel.having.is_some() {
        return None;
    }
    match &sel.group_by {
        GroupByExpr::Expressions(exprs, _) if exprs.is_empty() => {}
        _ => return None,
    }
    if sel.from.len() != 1 || !sel.from[0].joins.is_empty() {
        return None;
    }
    let TableFactor::Table {
        name, alias: None, ..
    } = &sel.from[0].relation
    else {
        return None;
    };
    let tbl_name = TableName::from_object_name_leaf(name, dialect);
    if sel.projection.is_empty()
        || !sel.projection.iter().all(|item| match item {
            SelectItem::Wildcard(_) => true,
            SelectItem::QualifiedWildcard(qname, _) => {
                TableName::from_object_name_leaf(qname, dialect) == tbl_name
            }
            SelectItem::UnnamedExpr(_) | SelectItem::ExprWithAlias { .. } => false,
        })
    {
        return None;
    }
    Some(tbl_name)
}

fn collect_unscoped_wildcard_read_tables(
    executed_epoch_reads: &[String],
    dialect: SqlDialectKind,
) -> BTreeSet<TableName> {
    executed_epoch_reads
        .iter()
        .filter_map(|sql| extract_unscoped_wildcard_read_table(sql, dialect))
        .collect()
}

impl CompiledReadRelationSpec {
    fn scoped_typing(&self) -> ScopedColumnTyping {
        let qual_prefix = format!("( {} \".\" )?", self.tbl_term_name);
        if self.untyped_any {
            return ScopedColumnTyping::NonNumericOnly {
                non_num_col_ref_rhs: format!("{qual_prefix} any_name"),
            };
        }
        match (&self.num_term_name, &self.non_num_term_name) {
            (Some(n), Some(nn)) => ScopedColumnTyping::Mixed {
                num_col_ref_rhs: format!("{qual_prefix} {n}"),
                non_num_col_ref_rhs: format!("{qual_prefix} {nn}"),
            },
            (Some(n), None) => ScopedColumnTyping::NumericOnly {
                num_col_ref_rhs: format!("{qual_prefix} {n}"),
            },
            (None, Some(nn)) => ScopedColumnTyping::NonNumericOnly {
                non_num_col_ref_rhs: format!("{qual_prefix} {nn}"),
            },
            (None, None) => ScopedColumnTyping::NonNumericOnly {
                non_num_col_ref_rhs: format!("{qual_prefix} any_name"),
            },
        }
    }
}

pub(super) struct QualifiedColumnRules {
    pub has_qual_num: bool,
    pub has_qual_non_num: bool,
    pub has_qual_any: bool,
}

#[derive(Clone, Copy)]
pub(super) struct EpochReadScope<'a> {
    pub executed_reads: &'a [String],
    pub required_unread_tables: Option<&'a BTreeSet<TableName>>,
}

/// Emit exact `TBL_i "." col` rules (`qual_num_col`, `qual_non_num_col`, `qual_any_col`) and, when
/// `emit_full_select_scoping` is `true`, emit `select_core` over single-table vs. multi-join branches.
pub(super) fn emit_select_scoping_rules(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    dedup_schemas: &[&TableSchema],
    partition: &SelectExprColumnPartition,
    dialect: SqlDialectKind,
    emit_full_select_scoping: bool,
    epoch_scope: EpochReadScope<'_>,
) -> QualifiedColumnRules {
    let executed_epoch_reads = epoch_scope.executed_reads;
    let required_unread_tables = epoch_scope.required_unread_tables;
    let unscoped_wildcard_tables = if emit_full_select_scoping && !executed_epoch_reads.is_empty() {
        collect_unscoped_wildcard_read_tables(executed_epoch_reads, dialect)
    } else {
        BTreeSet::new()
    };
    let mut rel_specs = Vec::with_capacity(dedup_schemas.len());
    let mut qual_num_branches = Vec::new();
    let mut qual_non_num_branches = Vec::new();
    let mut qual_any_branches = Vec::new();

    for (idx, sc) in dedup_schemas.iter().enumerate() {
        let tbl_term_name = format!("READ_TBL_{idx}_IDENT");
        let Some(tbl_term_def) = compile_schema_ident_terminal(
            std::iter::once(sc.table_name.as_str()),
            &tbl_term_name,
            dialect,
        ) else {
            continue;
        };
        terminal_defs.push(tbl_term_def);

        let self_tbl_key = TableName::for_dialect(&sc.table_name, dialect);
        let unscoped_wildcard_seen = unscoped_wildcard_tables.contains(&self_tbl_key);
        let allowed_single = required_unread_tables.is_none_or(|u| u.contains(&self_tbl_key));
        let has_self_fk = sc
            .foreign_keys
            .iter()
            .any(|fk| TableName::for_dialect(&fk.parent_table, dialect) == self_tbl_key);

        let valid_cols: Vec<&ColumnSchema> = sc
            .columns
            .iter()
            .filter(|c| !c.name.trim().is_empty())
            .collect();
        if valid_cols.is_empty() {
            qual_any_branches.push(format!("{tbl_term_name} \".\" any_name"));
            qual_non_num_branches.push(format!("{tbl_term_name} \".\" any_name"));
            rel_specs.push(CompiledReadRelationSpec {
                schema_idx: idx,
                tbl_term_name,
                num_term_name: None,
                non_num_term_name: None,
                untyped_any: true,
                has_self_fk,
                unscoped_wildcard_seen,
                allowed_single,
            });
            continue;
        }

        let non_num_keys: BTreeSet<String> = valid_cols
            .iter()
            .filter(|col| !col.col_type.is_numeric())
            .map(|col| column_homonym_key(col.name.trim(), dialect))
            .collect();
        let (mut num_names, mut non_num_names) = (Vec::new(), Vec::new());
        for col in &valid_cols {
            let trimmed = col.name.trim();
            if non_num_keys.contains(&column_homonym_key(trimmed, dialect)) {
                non_num_names.push(trimmed);
            } else {
                num_names.push(trimmed);
            }
        }

        let num_cand = format!("READ_T{idx}_NUM_COL_IDENT");
        let num_term_name = compile_schema_ident_terminal(num_names, &num_cand, dialect).map(|d| {
            terminal_defs.push(d);
            num_cand
        });
        let non_num_cand = format!("READ_T{idx}_NON_NUM_COL_IDENT");
        let non_num_term_name =
            compile_schema_ident_terminal(non_num_names, &non_num_cand, dialect).map(|d| {
                terminal_defs.push(d);
                non_num_cand
            });

        if let Some(ref nt) = num_term_name {
            qual_num_branches.push(format!("{tbl_term_name} \".\" {nt}"));
        }
        if let Some(ref nnt) = non_num_term_name {
            qual_non_num_branches.push(format!("{tbl_term_name} \".\" {nnt}"));
        }
        match (&num_term_name, &non_num_term_name) {
            (Some(nt), Some(nnt)) => {
                qual_any_branches.push(format!("{tbl_term_name} \".\" ( {nt} | {nnt} )"));
            }
            (Some(nt), None) => {
                qual_any_branches.push(format!("{tbl_term_name} \".\" {nt}"));
            }
            (None, Some(nnt)) => {
                qual_any_branches.push(format!("{tbl_term_name} \".\" {nnt}"));
            }
            (None, None) => {
                qual_any_branches.push(format!("{tbl_term_name} \".\" any_name"));
            }
        }

        rel_specs.push(CompiledReadRelationSpec {
            schema_idx: idx,
            tbl_term_name,
            num_term_name,
            non_num_term_name,
            untyped_any: false,
            has_self_fk,
            unscoped_wildcard_seen,
            allowed_single,
        });
    }

    let has_qual_num = !qual_num_branches.is_empty();
    let has_qual_non_num = !qual_non_num_branches.is_empty();
    let has_qual_any = !qual_any_branches.is_empty();

    if has_qual_num {
        let _ = writeln!(out, "qual_num_col : {}", qual_num_branches.join(" | "));
    }
    if has_qual_non_num {
        let _ = writeln!(
            out,
            "qual_non_num_col : {}",
            qual_non_num_branches.join(" | ")
        );
    }
    if has_qual_any {
        let _ = writeln!(out, "qual_any_col : {}", qual_any_branches.join(" | "));
    }

    if !emit_full_select_scoping || rel_specs.is_empty() {
        out.push_str(concat!(
            "limit_tail\t: K_LIMIT NUMERIC_LITERAL ( K_OFFSET NUMERIC_LITERAL )?\n",
            "compound_tail\t: compound_operator select_core limit_tail?\n",
            "select_stmt\t: select_core ( ( K_ORDER K_BY ordering_term ( \",\" ordering_term )* )? limit_tail? | compound_tail )\n",
            "select_core\t: K_SELECT ( K_DISTINCT | K_ALL )? result_column ( \",\" result_column )* K_FROM join_clause ( K_WHERE sc_expr )? ( K_GROUP K_BY sc_proj_expr ( \",\" sc_proj_expr )* ( K_HAVING having_expr )? )?\n",
        ));
        return QualifiedColumnRules {
            has_qual_num,
            has_qual_non_num,
            has_qual_any,
        };
    }

    let n_rels = rel_specs.len();
    let any_self_fk = rel_specs.iter().any(|r| r.has_self_fk);

    let emit_single_rel_core = |out: &mut String, wildcard_seen: bool| {
        if wildcard_seen {
            out.push_str(concat!(
                "select_single_core\t: K_SELECT ( K_DISTINCT | K_ALL )? non_wild_res_col ( \",\" non_wild_res_col )* K_FROM table_name ( K_WHERE sc_expr )? ( K_GROUP K_BY sc_proj_expr ( \",\" sc_proj_expr )* ( K_HAVING having_expr )? )?\n",
                "                  \t| K_SELECT ( K_DISTINCT | K_ALL )? wild_res_head K_FROM table_name single_req_filter_tail\n",
                "non_wild_res_col\t: proj_expr ( K_AS ( IDENTIFIER | QUOTED_IDENT ) )?\n",
                "wild_res_head\t: ( \"*\" | table_name \".\" \"*\" ) ( \",\" result_column )*\n",
                "             \t| non_wild_res_col ( \",\" non_wild_res_col )* \",\" ( \"*\" | table_name \".\" \"*\" ) ( \",\" result_column )*\n",
                "single_req_filter_tail\t: K_WHERE sc_expr ( K_GROUP K_BY sc_proj_expr ( \",\" sc_proj_expr )* ( K_HAVING having_expr )? )?\n",
                "                      \t| K_GROUP K_BY sc_proj_expr ( \",\" sc_proj_expr )* ( K_HAVING having_expr )?\n",
            ));
        } else {
            out.push_str(
                "select_single_core\t: K_SELECT ( K_DISTINCT | K_ALL )? result_column ( \",\" result_column )* K_FROM table_name ( K_WHERE sc_expr )? ( K_GROUP K_BY sc_proj_expr ( \",\" sc_proj_expr )* ( K_HAVING having_expr )? )?\n",
            );
        }
    };

    if n_rels == 1 && !any_self_fk {
        out.push_str(concat!(
            "limit_tail\t: K_LIMIT NUMERIC_LITERAL ( K_OFFSET NUMERIC_LITERAL )?\n",
            "compound_tail\t: compound_operator select_core limit_tail?\n",
            "select_stmt\t: select_core ( ( K_ORDER K_BY ordering_term ( \",\" ordering_term )* )? limit_tail? | compound_tail )\n",
            "select_core\t: select_single_core\n",
        ));
        emit_single_rel_core(out, rel_specs[0].unscoped_wildcard_seen);
        return QualifiedColumnRules {
            has_qual_num,
            has_qual_non_num,
            has_qual_any,
        };
    }

    let use_per_table_single_order = (2..=MAX_PRE_FROM_PER_TABLE_SELECT_RELATIONS).contains(&n_rels);
    let mut using_rules_buf = String::new();
    let has_join_using = if use_per_table_single_order {
        emit_shared_using_join_rules(
            &mut using_rules_buf,
            terminal_defs,
            dedup_schemas,
            &rel_specs,
            dialect,
        )
    } else {
        false
    };
    if use_per_table_single_order && has_join_using {
        out.push_str(concat!(
            "limit_tail\t: K_LIMIT NUMERIC_LITERAL ( K_OFFSET NUMERIC_LITERAL )?\n",
            "compound_tail\t: compound_operator select_core limit_tail?\n",
            "select_stmt\t: select_join_multi ( ( K_ORDER K_BY jn_ordering_term ( \",\" jn_ordering_term )* )? limit_tail? | compound_tail )\n",
            "            | select_join_using_ordered\n",
            "            | select_single_ordered\n",
            "select_core\t: select_single_core | select_join_multi | select_join_using\n",
        ));
    } else if use_per_table_single_order {
        out.push_str(concat!(
            "limit_tail\t: K_LIMIT NUMERIC_LITERAL ( K_OFFSET NUMERIC_LITERAL )?\n",
            "compound_tail\t: compound_operator select_core limit_tail?\n",
            "select_stmt\t: select_join_multi ( ( K_ORDER K_BY jn_ordering_term ( \",\" jn_ordering_term )* )? limit_tail? | compound_tail )\n",
            "            | select_single_ordered\n",
            "select_core\t: select_single_core | select_join_multi\n",
        ));
    } else {
        out.push_str(concat!(
            "limit_tail\t: K_LIMIT NUMERIC_LITERAL ( K_OFFSET NUMERIC_LITERAL )?\n",
            "compound_tail\t: compound_operator select_core limit_tail?\n",
            "select_stmt\t: select_join_multi ( ( K_ORDER K_BY jn_ordering_term ( \",\" jn_ordering_term )* )? limit_tail? | compound_tail )\n",
            "            | select_single_core ( ( K_ORDER K_BY ordering_term ( \",\" ordering_term )* )? limit_tail? | compound_tail )\n",
            "select_core\t: select_single_core | select_join_multi\n",
        ));
    }
    if has_join_using {
        out.push_str(&using_rules_buf);
    }

    let mut allowed_indices: Vec<usize> = (0..n_rels)
        .filter(|&i| rel_specs[i].allowed_single)
        .collect();
    if allowed_indices.is_empty() {
        allowed_indices.extend(0..n_rels);
    }

    if n_rels == 1 {
        emit_single_rel_core(out, rel_specs[0].unscoped_wildcard_seen);
    } else if n_rels <= MAX_PRE_FROM_PER_TABLE_SELECT_RELATIONS {
        let branches: Vec<String> = allowed_indices
            .iter()
            .map(|i| format!("select_single_t{i}"))
            .collect();
        let ord_branches: Vec<String> = allowed_indices
            .iter()
            .map(|i| format!("select_single_ord_t{i}"))
            .collect();
        let _ = writeln!(out, "select_single_core\t: {}", branches.join(" | "));
        let _ = writeln!(out, "select_single_ordered\t: {}", ord_branches.join(" | "));
        for &i in &allowed_indices {
            let rspec = &rel_specs[i];
            let p = format!("s{i}_");
            let p_sc = format!("s{i}_sc_");
            let typing = rspec.scoped_typing();
            emit_scoped_expr_family(out, &p, &typing, true, true);
            emit_scoped_expr_family(out, &p_sc, &typing, true, false);
            let tbl = &rspec.tbl_term_name;
            if rspec.unscoped_wildcard_seen {
                let _ = writeln!(
                    out,
                    concat!(
                        "select_single_t{i}\t: K_SELECT ( K_DISTINCT | K_ALL )? {p}non_wild_res_col ( \",\" {p}non_wild_res_col )* K_FROM {tbl} ( K_WHERE {p_sc}expr )? ( K_GROUP K_BY {p_sc}proj_expr ( \",\" {p_sc}proj_expr )* ( K_HAVING {p}having_expr )? )?\n",
                        "                  \t| K_SELECT ( K_DISTINCT | K_ALL )? {p}wild_res_head K_FROM {tbl} {p}req_filter_tail\n",
                        "select_single_ord_t{i}\t: select_single_t{i} ( ( K_ORDER K_BY {p}ordering_term ( \",\" {p}ordering_term )* )? limit_tail? | compound_tail )\n",
                        "{p}res_col\t: \"*\" | {tbl} \".\" \"*\" | {p}non_wild_res_col\n",
                        "{p}non_wild_res_col\t: {p}proj_expr ( K_AS ( IDENTIFIER | QUOTED_IDENT ) )?\n",
                        "{p}wild_res_head\t: ( \"*\" | {tbl} \".\" \"*\" ) ( \",\" {p}res_col )*\n",
                        "               \t| {p}non_wild_res_col ( \",\" {p}non_wild_res_col )* \",\" ( \"*\" | {tbl} \".\" \"*\" ) ( \",\" {p}res_col )*\n",
                        "{p}req_filter_tail\t: K_WHERE {p_sc}expr ( K_GROUP K_BY {p_sc}proj_expr ( \",\" {p_sc}proj_expr )* ( K_HAVING {p}having_expr )? )?\n",
                        "                 \t| K_GROUP K_BY {p_sc}proj_expr ( \",\" {p_sc}proj_expr )* ( K_HAVING {p}having_expr )?\n",
                        "{p}having_expr\t: {p}expr\n",
                        "{p}ordering_term\t: {p}expr ( K_ASC | K_DESC )?"
                    ),
                    i = i,
                    p = p,
                    p_sc = p_sc,
                    tbl = tbl
                );
            } else {
                let _ = writeln!(
                    out,
                    concat!(
                        "select_single_t{i}\t: K_SELECT ( K_DISTINCT | K_ALL )? {p}res_col ( \",\" {p}res_col )* K_FROM {tbl} ( K_WHERE {p_sc}expr )? ( K_GROUP K_BY {p_sc}proj_expr ( \",\" {p_sc}proj_expr )* ( K_HAVING {p}having_expr )? )?\n",
                        "select_single_ord_t{i}\t: select_single_t{i} ( ( K_ORDER K_BY {p}ordering_term ( \",\" {p}ordering_term )* )? limit_tail? | compound_tail )\n",
                        "{p}res_col\t: \"*\" | {tbl} \".\" \"*\" | {p}proj_expr ( K_AS ( IDENTIFIER | QUOTED_IDENT ) )?\n",
                        "{p}having_expr\t: {p}expr\n",
                        "{p}ordering_term\t: {p}expr ( K_ASC | K_DESC )?"
                    ),
                    i = i,
                    p = p,
                    p_sc = p_sc,
                    tbl = tbl
                );
            }
        }
    } else if allowed_indices.iter().any(|&i| rel_specs[i].unscoped_wildcard_seen) {
        let tails: Vec<String> = allowed_indices
            .iter()
            .map(|i| format!("single_tail_t{i}"))
            .collect();
        let wild_tails: Vec<String> = allowed_indices
            .iter()
            .map(|&i| {
                if rel_specs[i].unscoped_wildcard_seen {
                    format!("single_wild_tail_t{i}")
                } else {
                    format!("single_tail_t{i}")
                }
            })
            .collect();
        let _ = writeln!(
            out,
            concat!(
                "select_single_core\t: K_SELECT ( K_DISTINCT | K_ALL )? non_wild_res_col ( \",\" non_wild_res_col )* K_FROM ( {tails} )\n",
                "                  \t| K_SELECT ( K_DISTINCT | K_ALL )? wild_res_head K_FROM ( {wild_tails} )\n",
                "non_wild_res_col\t: proj_expr ( K_AS ( IDENTIFIER | QUOTED_IDENT ) )?\n",
                "wild_res_head\t: ( \"*\" | table_name \".\" \"*\" ) ( \",\" result_column )*\n",
                "             \t| non_wild_res_col ( \",\" non_wild_res_col )* \",\" ( \"*\" | table_name \".\" \"*\" ) ( \",\" result_column )*"
            ),
            tails = tails.join(" | "),
            wild_tails = wild_tails.join(" | "),
        );
        for &i in &allowed_indices {
            let rspec = &rel_specs[i];
            let p = format!("s{i}_");
            let p_sc = format!("s{i}_sc_");
            let typing = rspec.scoped_typing();
            emit_scoped_expr_family(out, &p, &typing, false, true);
            emit_scoped_expr_family(out, &p_sc, &typing, true, false);
            let tbl = &rspec.tbl_term_name;
            let _ = writeln!(
                out,
                concat!(
                    "single_tail_t{i}\t: {tbl} ( K_WHERE {p_sc}expr )? ( K_GROUP K_BY {p_sc}proj_expr ( \",\" {p_sc}proj_expr )* ( K_HAVING {p}having_expr )? )?\n",
                    "{p}having_expr\t: {p}expr"
                ),
                i = i,
                p = p,
                p_sc = p_sc,
                tbl = tbl
            );
            if rspec.unscoped_wildcard_seen {
                let _ = writeln!(
                    out,
                    "single_wild_tail_t{i}\t: {tbl} ( K_WHERE {p_sc}expr ( K_GROUP K_BY {p_sc}proj_expr ( \",\" {p_sc}proj_expr )* ( K_HAVING {p}having_expr )? )? | K_GROUP K_BY {p_sc}proj_expr ( \",\" {p_sc}proj_expr )* ( K_HAVING {p}having_expr )? )",
                    i = i,
                    p = p,
                    p_sc = p_sc,
                    tbl = tbl
                );
            }
        }
    } else {
        let tails: Vec<String> = allowed_indices
            .iter()
            .map(|i| format!("single_tail_t{i}"))
            .collect();
        let _ = writeln!(
            out,
            "select_single_core\t: K_SELECT ( K_DISTINCT | K_ALL )? result_column ( \",\" result_column )* K_FROM ( {} )",
            tails.join(" | ")
        );
        for &i in &allowed_indices {
            let rspec = &rel_specs[i];
            let p = format!("s{i}_");
            let p_sc = format!("s{i}_sc_");
            let typing = rspec.scoped_typing();
            emit_scoped_expr_family(out, &p, &typing, false, true);
            emit_scoped_expr_family(out, &p_sc, &typing, true, false);
            let tbl = &rspec.tbl_term_name;
            let _ = writeln!(
                out,
                concat!(
                    "single_tail_t{i}\t: {tbl} ( K_WHERE {p_sc}expr )? ( K_GROUP K_BY {p_sc}proj_expr ( \",\" {p_sc}proj_expr )* ( K_HAVING {p}having_expr )? )?\n",
                    "{p}having_expr\t: {p}expr"
                ),
                i = i,
                p = p,
                p_sc = p_sc,
                tbl = tbl
            );
        }
    }

    emit_homonym_qualified_join_rules(
        out,
        terminal_defs,
        dedup_schemas,
        &rel_specs,
        partition,
        dialect,
        &QualifiedColumnRules {
            has_qual_num,
            has_qual_non_num,
            has_qual_any,
        },
    );

    QualifiedColumnRules {
        has_qual_num,
        has_qual_non_num,
        has_qual_any,
    }
}

fn discover_pair_using_columns(
    sc_a: &TableSchema,
    sc_b: &TableSchema,
    dialect: SqlDialectKind,
    allow_undeclared_shared: bool,
) -> Vec<String> {
    let mut cols_a: BTreeMap<String, String> = BTreeMap::new();
    for c in &sc_a.columns {
        let t = c.name.trim();
        if !t.is_empty() {
            cols_a
                .entry(column_homonym_key(t, dialect))
                .or_insert_with(|| t.to_string());
        }
    }
    let cols_b: BTreeSet<String> = sc_b
        .columns
        .iter()
        .map(|c| c.name.trim())
        .filter(|t| !t.is_empty())
        .map(|t| column_homonym_key(t, dialect))
        .collect();

    let key_a = TableName::for_dialect(&sc_a.table_name, dialect);
    let key_b = TableName::for_dialect(&sc_b.table_name, dialect);
    let mut fk_shared_keys: BTreeSet<String> = BTreeSet::new();
    for fk in &sc_a.foreign_keys {
        if TableName::for_dialect(&fk.parent_table, dialect) == key_b {
            let ck = column_homonym_key(fk.child_fk_column.trim(), dialect);
            let pk = column_homonym_key(fk.parent_pk_column.trim(), dialect);
            if !ck.is_empty() && ck == pk && cols_a.contains_key(&ck) && cols_b.contains(&ck) {
                fk_shared_keys.insert(ck);
            }
        }
    }
    for fk in &sc_b.foreign_keys {
        if TableName::for_dialect(&fk.parent_table, dialect) == key_a {
            let ck = column_homonym_key(fk.child_fk_column.trim(), dialect);
            let pk = column_homonym_key(fk.parent_pk_column.trim(), dialect);
            if !ck.is_empty() && ck == pk && cols_a.contains_key(&ck) && cols_b.contains(&ck) {
                fk_shared_keys.insert(ck);
            }
        }
    }

    let chosen_keys: Vec<String> = if !fk_shared_keys.is_empty() && fk_shared_keys.len() <= 2 {
        fk_shared_keys.into_iter().collect()
    } else if allow_undeclared_shared {
        let shared_all: Vec<String> = cols_a
            .keys()
            .filter(|k| cols_b.contains(*k))
            .cloned()
            .collect();
        if (1..=2).contains(&shared_all.len()) {
            shared_all
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    chosen_keys
        .into_iter()
        .filter_map(|k| cols_a.get(&k).cloned())
        .collect()
}

fn emit_shared_using_join_rules(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    dedup_schemas: &[&TableSchema],
    rel_specs: &[CompiledReadRelationSpec],
    dialect: SqlDialectKind,
) -> bool {
    if rel_specs.len() != 2 {
        return false;
    }
    let ri = &rel_specs[0];
    let rj = &rel_specs[1];
    if ri.has_self_fk || rj.has_self_fk || ri.untyped_any || rj.untyped_any {
        return false;
    }
    let sc_i = dedup_schemas[ri.schema_idx];
    let sc_j = dedup_schemas[rj.schema_idx];
    let using_cols = discover_pair_using_columns(sc_i, sc_j, dialect, true);
    if using_cols.is_empty() {
        return false;
    }
    let mut using_terms = Vec::with_capacity(using_cols.len());
    for (k, u_col) in using_cols.iter().enumerate() {
        let tname = format!("USING_C_0_1_{k}_IDENT");
        let Some(tdef) =
            compile_schema_ident_terminal(std::iter::once(u_col.as_str()), &tname, dialect)
        else {
            return false;
        };
        terminal_defs.push(tdef);
        using_terms.push(tname);
    }
    let using_clause = if using_terms.len() == 1 {
        format!("K_USING \"(\" {} \")\"", using_terms[0])
    } else {
        format!(
            "K_USING \"(\" ( {t0} \",\" {t1} | {t1} \",\" {t0} ) \")\"",
            t0 = using_terms[0],
            t1 = using_terms[1]
        )
    };
    let u_any = using_terms.join(" | ");
    let _ = writeln!(
        out,
        concat!(
            "select_join_using\t: K_SELECT ( K_DISTINCT | K_ALL )? u01_res_list K_FROM join_using_0_1_clause ( K_WHERE jn_sc_expr )? ( K_GROUP K_BY u01_grp_term ( \",\" u01_grp_term )* ( K_HAVING jn_having_expr )? )?\n",
            "select_join_using_ordered\t: select_join_using ( ( K_ORDER K_BY u01_ordering_term ( \",\" u01_ordering_term )* )? limit_tail? | compound_tail )\n",
            "join_using_0_1_clause\t: ( {ti} join_operator {tj} | {tj} join_operator {ti} ) {using_clause}\n",
            "u01_only_col\t: ( {u_any} ) ( K_AS ( IDENTIFIER | QUOTED_IDENT ) )?\n",
            "u01_res_col\t: u01_only_col | jn_res_col\n",
            "u01_res_list\t: u01_only_col ( \",\" u01_res_col )*\n",
            "            \t| jn_res_col ( \",\" jn_res_col )* \",\" u01_only_col ( \",\" u01_res_col )*\n",
            "u01_grp_term\t: {u_any} | jn_sc_proj_expr\n",
            "u01_ordering_term\t: ( {u_any} ) ( K_ASC | K_DESC )? | jn_ordering_term"
        ),
        ti = ri.tbl_term_name,
        tj = rj.tbl_term_name,
        using_clause = using_clause,
        u_any = u_any,
    );
    true
}

fn emit_homonym_qualified_join_rules(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    dedup_schemas: &[&TableSchema],
    rel_specs: &[CompiledReadRelationSpec],
    partition: &SelectExprColumnPartition,
    dialect: SqlDialectKind,
    qual_rules: &QualifiedColumnRules,
) {
    let multi_table_available = rel_specs.len() >= 2;
    let any_self_fk = rel_specs.iter().any(|r| r.has_self_fk);

    // Count how many distinct relations (counting self-FK tables as 2 because self-joins duplicate
    // their own columns) contain each homonym key.
    let allow_unqualified_unique =
        multi_table_available && dedup_schemas.iter().all(|sc| !sc.columns.is_empty());

    let mut key_table_count: BTreeMap<String, usize> = BTreeMap::new();
    if allow_unqualified_unique {
        for sc in dedup_schemas {
            let self_tbl_key = TableName::for_dialect(&sc.table_name, dialect);
            let weight = if sc
                .foreign_keys
                .iter()
                .any(|fk| TableName::for_dialect(&fk.parent_table, dialect) == self_tbl_key)
            {
                2
            } else {
                1
            };
            let mut seen_in_table = BTreeSet::new();
            for col in &sc.columns {
                let trimmed = col.name.trim();
                if !trimmed.is_empty() {
                    let key = column_homonym_key(trimmed, dialect);
                    if seen_in_table.insert(key.clone()) {
                        *key_table_count.entry(key).or_insert(0) += weight;
                    }
                }
            }
        }
    }

    let owned_schemas: Vec<TableSchema> = dedup_schemas.iter().map(|s| (*s).clone()).collect();
    let cross_sets = partition_cross_table_columns(&owned_schemas, dialect);

    let uniq_num_term = if allow_unqualified_unique {
        let uniq_nums = cross_sets
            .strictly_numeric
            .iter()
            .copied()
            .filter(|c| key_table_count.get(&column_homonym_key(c, dialect)).copied() == Some(1));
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
            .filter(|c| key_table_count.get(&column_homonym_key(c, dialect)).copied() == Some(1));
        compile_schema_ident_terminal(uniq_non_nums, "JOIN_UNIQ_NON_NUM_COL_IDENT", dialect).map(
            |def| {
                terminal_defs.push(def);
                "JOIN_UNIQ_NON_NUM_COL_IDENT"
            },
        )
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
    let mut self_any_parts = Vec::new();
    for rspec in rel_specs.iter().filter(|r| r.has_self_fk) {
        if let Some(ref nt) = rspec.num_term_name {
            self_num_parts.push(format!("{self_prefix} {nt}"));
        }
        if rspec.untyped_any {
            self_non_num_parts.push(format!("{self_prefix} any_name"));
            self_any_parts.push(format!("{self_prefix} any_name"));
        } else {
            if let Some(ref nnt) = rspec.non_num_term_name {
                self_non_num_parts.push(format!("{self_prefix} {nnt}"));
            }
            match (&rspec.num_term_name, &rspec.non_num_term_name) {
                (Some(nt), Some(nnt)) => {
                    self_any_parts.push(format!("{self_prefix} ( {nt} | {nnt} )"));
                }
                (Some(nt), None) => self_any_parts.push(format!("{self_prefix} {nt}")),
                (None, Some(nnt)) => self_any_parts.push(format!("{self_prefix} {nnt}")),
                (None, None) => self_any_parts.push(format!("{self_prefix} any_name")),
            }
        }
    }

    // When `rel_specs.len() == 1`, any `JOIN` is a self-FK join (`AS self_a ... AS self_b`), so
    // raw `table_name.col` is shadowed by the self-aliases in SQL; only include `qual_*_col` when
    // `multi_table_available` (`>= 2` probed relations).
    let join_typing = match partition {
        SelectExprColumnPartition::AllUntyped => {
            let mut parts = Vec::new();
            if multi_table_available && qual_rules.has_qual_any {
                parts.push("qual_any_col".to_string());
            }
            parts.extend(self_any_parts);
            if let Some(u_nn) = uniq_non_num_term {
                parts.push(u_nn.to_string());
            } else if multi_table_available && dedup_schemas.iter().any(|sc| sc.columns.is_empty())
            {
                parts.push("non_num_column_name".to_string());
            }
            ScopedColumnTyping::NonNumericOnly {
                non_num_col_ref_rhs: parts.join(" | "),
            }
        }
        SelectExprColumnPartition::AllStrictlyNumeric { .. } => {
            let mut num_parts = Vec::new();
            if multi_table_available && qual_rules.has_qual_num {
                num_parts.push("qual_num_col".to_string());
            }
            num_parts.extend(self_num_parts);
            if let Some(u_n) = uniq_num_term {
                num_parts.push(u_n.to_string());
            }
            ScopedColumnTyping::NumericOnly {
                num_col_ref_rhs: num_parts.join(" | "),
            }
        }
        SelectExprColumnPartition::Partitioned { .. } => {
            let mut num_parts = Vec::new();
            if multi_table_available && qual_rules.has_qual_num {
                num_parts.push("qual_num_col".to_string());
            }
            num_parts.extend(self_num_parts);
            if let Some(u_n) = uniq_num_term {
                num_parts.push(u_n.to_string());
            }

            let mut non_num_parts = Vec::new();
            if multi_table_available && qual_rules.has_qual_non_num {
                non_num_parts.push("qual_non_num_col".to_string());
            }
            non_num_parts.extend(self_non_num_parts);
            if let Some(u_nn) = uniq_non_num_term {
                non_num_parts.push(u_nn.to_string());
            }

            match (num_parts.is_empty(), non_num_parts.is_empty()) {
                (false, false) => ScopedColumnTyping::Mixed {
                    num_col_ref_rhs: num_parts.join(" | "),
                    non_num_col_ref_rhs: non_num_parts.join(" | "),
                },
                (false, true) => ScopedColumnTyping::NumericOnly {
                    num_col_ref_rhs: num_parts.join(" | "),
                },
                (true, false) => ScopedColumnTyping::NonNumericOnly {
                    non_num_col_ref_rhs: non_num_parts.join(" | "),
                },
                (true, true) => ScopedColumnTyping::NonNumericOnly {
                    non_num_col_ref_rhs: format!("{self_prefix} any_name"),
                },
            }
        }
    };

    emit_scoped_expr_family(out, "jn_", &join_typing, true, true);
    emit_scoped_expr_family(out, "jn_sc_", &join_typing, true, false);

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

    if multi_table_available {
        if let Some((u_term, r_term_opt)) = unread_join_terms {
            join_clause_branches.push(format!(
                "{u_term} ( join_operator table_or_subquery jn_join_constraint )+"
            ));
            if let Some(r_term) = r_term_opt {
                join_clause_branches.push(format!(
                    "{r_term} ( join_operator {r_term} jn_join_constraint )* join_operator {u_term} jn_join_constraint ( join_operator table_or_subquery jn_join_constraint )*"
                ));
            }
        } else {
            join_clause_branches.push(
                "table_or_subquery ( join_operator table_or_subquery jn_join_constraint )+"
                    .to_string(),
            );
        }
    }
    for rspec in rel_specs.iter().filter(|r| r.has_self_fk) {
        let tbl = &rspec.tbl_term_name;
        if let Some((u_term, r_term_opt)) = unread_join_terms {
            if rspec.allowed_single {
                join_clause_branches.push(format!(
                    "{tbl} K_AS {self_a_lit} join_operator {tbl} K_AS {self_b_lit} jn_join_constraint ( join_operator table_or_subquery jn_join_constraint )*"
                ));
            } else if let Some(r_term) = r_term_opt {
                join_clause_branches.push(format!(
                    "{tbl} K_AS {self_a_lit} join_operator {tbl} K_AS {self_b_lit} jn_join_constraint ( join_operator {r_term} jn_join_constraint )* join_operator {u_term} jn_join_constraint ( join_operator table_or_subquery jn_join_constraint )*"
                ));
            } else {
                join_clause_branches.push(format!(
                    "{tbl} K_AS {self_a_lit} join_operator {tbl} K_AS {self_b_lit} jn_join_constraint join_operator {u_term} jn_join_constraint ( join_operator table_or_subquery jn_join_constraint )*"
                ));
            }
        } else if multi_table_available {
            join_clause_branches.push(format!(
                "{tbl} K_AS {self_a_lit} join_operator {tbl} K_AS {self_b_lit} jn_join_constraint ( join_operator table_or_subquery jn_join_constraint )*"
            ));
        } else {
            join_clause_branches.push(format!(
                "{tbl} K_AS {self_a_lit} join_operator {tbl} K_AS {self_b_lit} jn_join_constraint"
            ));
        }
    }

    let wildcard_qual = match (multi_table_available, any_self_fk) {
        (true, true) => format!("( table_name | {self_a_lit} | {self_b_lit} ) \".\" \"*\""),
        (true, false) => "table_name \".\" \"*\"".to_string(),
        (false, true) => format!("( {self_a_lit} | {self_b_lit} ) \".\" \"*\""),
        (false, false) => "table_name \".\" \"*\"".to_string(),
    };

    let _ = writeln!(
        out,
        concat!(
            "select_join_multi\t: K_SELECT ( K_DISTINCT | K_ALL )? jn_res_col ( \",\" jn_res_col )* K_FROM join_multi_clause ( K_WHERE jn_sc_expr )? ( K_GROUP K_BY jn_sc_proj_expr ( \",\" jn_sc_proj_expr )* ( K_HAVING jn_having_expr )? )?\n",
            "join_multi_clause\t: {join_branches}\n",
            "jn_join_constraint\t: K_ON jn_sc_expr | K_USING \"(\" column_name ( \",\" column_name )* \")\"\n",
            "jn_res_col\t: \"*\" | {wildcard_qual} | jn_proj_expr ( K_AS ( IDENTIFIER | QUOTED_IDENT ) )?\n",
            "jn_having_expr\t: jn_expr\n",
            "jn_ordering_term\t: jn_expr ( K_ASC | K_DESC )?"
        ),
        join_branches = join_clause_branches.join("\n                  | "),
        wildcard_qual = wildcard_qual,
    );
}
