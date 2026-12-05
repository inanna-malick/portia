//! Prompt-blind (`∀prompt`) cross-table homonym-safe column-type partitioning (`Numeric`,
//! Postgres `Boolean`, and general non-numeric) and programmatic expression-rule emission.
//!
//! Partitions column names across discovered `TableSchema`s into disjoint sets:
//! - `strictly_numeric`: `Integer | Real` in **every** table where that column name appears;
//! - `strictly_boolean`: `Boolean` in **every** table where that column name appears (active on
//!   [`SqlDialectKind::Postgres`], where `boolean = integer` is a runtime type error);
//! - `strictly_non_numeric`: general non-numeric (and non-Postgres-boolean) in **every** table;
//! - `homonym_mixed`: mixed across tables (routed into the general bucket for unqualified
//!   cross-table references while preserving per-table typing on `table.col`).

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::schema::{CanonicalSqlType, ColumnSchema, TableSchema};

use crate::backend::SqlDialectKind;

use super::keywords_and_idents::compile_schema_ident_terminal;
use super::select_scoping::{
    emit_agg_expr_rules, emit_scoped_expr_family, QualifiedColumnRules, ScopedColumnTyping,
};

/// Disjoint cross-table column-name classification across `schemas` (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct CrossTableColumnSets<'a> {
    pub strictly_numeric: Vec<&'a str>,
    pub strictly_boolean: Vec<&'a str>,
    pub strictly_text: Vec<&'a str>,
    pub strictly_non_numeric: Vec<&'a str>,
    pub homonym_mixed: Vec<&'a str>,
}

/// Closed expression-typing witness for top-level `SELECT` / subquery clauses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SelectExprColumnPartition {
    /// Fallback when `schemas` is empty or any table lacks column schemas.
    AllUntyped,
    /// Schema-typed partition across numeric, strict `TEXT`, Postgres boolean, and general non-numeric columns.
    Typed {
        num_term_def: Option<String>,
        non_num_term_def: Option<String>,
        text_term_def: Option<String>,
        bool_term_def: Option<String>,
    },
}

/// Normalize a schema column identifier to its dialect homonym key.
#[inline]
pub(super) fn column_homonym_key(trimmed: &str, _dialect: SqlDialectKind) -> String {
    trimmed.to_ascii_lowercase()
}

#[inline]
pub(super) fn is_postgres_strict_boolean(
    col_type: CanonicalSqlType,
    dialect: SqlDialectKind,
) -> bool {
    dialect == SqlDialectKind::Postgres && col_type == CanonicalSqlType::Boolean
}

/// Partition an iterator of [`ColumnSchema`] references into disjoint homonym-safe column buckets
/// with exhaustive `(seen_num, seen_bool, seen_other)` matching (`0` `_ =>` wildcards).
pub(super) fn partition_columns_by_homonym<'a, I>(
    cols: I,
    dialect: SqlDialectKind,
) -> CrossTableColumnSets<'a>
where
    I: IntoIterator<Item = &'a ColumnSchema> + Clone,
{
    let mut seen_num_keys = BTreeSet::new();
    let mut seen_bool_keys = BTreeSet::new();
    let mut seen_text_keys = BTreeSet::new();
    let mut seen_non_text_other_keys = BTreeSet::new();

    for col in cols.clone() {
        let trimmed = col.name.trim();
        if trimmed.is_empty() {
            continue;
        }
        let key = column_homonym_key(trimmed, dialect);
        if col.col_type.is_numeric() {
            seen_num_keys.insert(key);
        } else if is_postgres_strict_boolean(col.col_type, dialect) {
            seen_bool_keys.insert(key);
        } else if col.col_type.is_text() {
            seen_text_keys.insert(key);
        } else {
            seen_non_text_other_keys.insert(key);
        }
    }

    let mut sets = CrossTableColumnSets::default();
    for col in cols {
        let trimmed = col.name.trim();
        if trimmed.is_empty() {
            continue;
        }
        let key = column_homonym_key(trimmed, dialect);
        let in_text = seen_text_keys.contains(&key);
        let in_non_text_other = seen_non_text_other_keys.contains(&key);
        let in_other = in_text || in_non_text_other;
        match (
            seen_num_keys.contains(&key),
            seen_bool_keys.contains(&key),
            in_other,
        ) {
            (true, false, false) => sets.strictly_numeric.push(trimmed),
            (false, true, false) => sets.strictly_boolean.push(trimmed),
            (false, false, true) => {
                sets.strictly_non_numeric.push(trimmed);
                if in_text && !in_non_text_other {
                    sets.strictly_text.push(trimmed);
                }
            }
            (true, true, false)
            | (true, false, true)
            | (false, true, true)
            | (true, true, true) => sets.homonym_mixed.push(trimmed),
            (false, false, false) => {
                unreachable!("every non-empty column inserted into at least one set")
            }
        }
    }
    sets
}

pub(super) fn partition_cross_table_columns<'a>(
    schemas: &'a [TableSchema],
    dialect: SqlDialectKind,
) -> CrossTableColumnSets<'a> {
    partition_columns_by_homonym(schemas.iter().flat_map(|sc| sc.columns.iter()), dialect)
}

pub(super) fn classify_typed_column_partition(
    schemas: &[TableSchema],
    dialect: SqlDialectKind,
) -> SelectExprColumnPartition {
    if schemas.is_empty() || schemas.iter().any(|sc| sc.columns.is_empty()) {
        return SelectExprColumnPartition::AllUntyped;
    }

    let sets = partition_cross_table_columns(schemas, dialect);
    let num_term_def = compile_schema_ident_terminal(
        sets.strictly_numeric.iter().copied(),
        "SCHEMA_NUM_COLUMN_IDENT",
        dialect,
    );
    let general_cols = sets
        .strictly_non_numeric
        .iter()
        .copied()
        .chain(sets.homonym_mixed.iter().copied());
    let non_num_term_def =
        compile_schema_ident_terminal(general_cols, "SCHEMA_NON_NUM_COLUMN_IDENT", dialect);
    let text_term_def = compile_schema_ident_terminal(
        sets.strictly_text.iter().copied(),
        "SCHEMA_STR_COLUMN_IDENT",
        dialect,
    );
    let bool_term_def = compile_schema_ident_terminal(
        sets.strictly_boolean.iter().copied(),
        "SCHEMA_BOOL_COLUMN_IDENT",
        dialect,
    );

    if num_term_def.is_none() && non_num_term_def.is_none() && bool_term_def.is_none() {
        SelectExprColumnPartition::AllUntyped
    } else {
        SelectExprColumnPartition::Typed {
            num_term_def,
            non_num_term_def,
            text_term_def,
            bool_term_def,
        }
    }
}

fn compose_top_col_ref_rhs(
    has_unquoted_term: bool,
    has_qual: bool,
    qual_nt: &str,
    bare_nt: &str,
    scoped_read: bool,
) -> Option<String> {
    if scoped_read {
        return has_unquoted_term.then(|| bare_nt.to_owned());
    }
    match (has_unquoted_term, has_qual) {
        (true, true) => Some(format!("{qual_nt} | {bare_nt}")),
        (true, false) => Some(format!("( table_name QUALIFIER_DOT )? {bare_nt}")),
        (false, true) => Some(qual_nt.to_string()),
        (false, false) => None,
    }
}

pub(super) fn emit_typed_expr_rules(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    partition: &SelectExprColumnPartition,
    qual_rules: &QualifiedColumnRules,
    dialect: SqlDialectKind,
    scoped_read: bool,
) {
    let top_typing = match partition {
        SelectExprColumnPartition::AllUntyped => {
            let non_num_ref = if scoped_read {
                "non_num_column_name"
            } else if qual_rules.has_qual_any {
                "qual_any_col | non_num_column_name"
            } else {
                "( table_name QUALIFIER_DOT )? non_num_column_name"
            };
            out.push_str("non_num_column_name\t: column_name\n");
            ScopedColumnTyping {
                dialect,
                physical_scope: None,
                num_col_ref_rhs: None,
                non_num_col_ref_rhs: Some(non_num_ref.to_string()),
                text_col_ref_rhs: Some(non_num_ref.to_string()),
                bool_col_ref_rhs: None,
            }
        }
        SelectExprColumnPartition::Typed {
            num_term_def,
            non_num_term_def,
            text_term_def,
            bool_term_def,
        } => {
            if let Some(def) = num_term_def {
                out.push_str("num_column_name\t: SCHEMA_NUM_COLUMN_IDENT\n");
                terminal_defs.push(def.clone());
            }
            if let Some(def) = non_num_term_def {
                out.push_str("non_num_column_name\t: SCHEMA_NON_NUM_COLUMN_IDENT\n");
                terminal_defs.push(def.clone());
            }
            if let Some(def) = text_term_def {
                out.push_str("text_column_name\t: SCHEMA_STR_COLUMN_IDENT\n");
                terminal_defs.push(def.clone());
            }
            if let Some(def) = bool_term_def {
                out.push_str("bool_column_name\t: SCHEMA_BOOL_COLUMN_IDENT\n");
                terminal_defs.push(def.clone());
            }
            ScopedColumnTyping {
                dialect,
                physical_scope: None,
                num_col_ref_rhs: compose_top_col_ref_rhs(
                    num_term_def.is_some(),
                    qual_rules.has_qual_num,
                    "qual_num_col",
                    "num_column_name",
                    scoped_read,
                ),
                non_num_col_ref_rhs: compose_top_col_ref_rhs(
                    non_num_term_def.is_some(),
                    qual_rules.has_qual_non_num,
                    "qual_non_num_col",
                    "non_num_column_name",
                    scoped_read,
                ),
                text_col_ref_rhs: compose_top_col_ref_rhs(
                    text_term_def.is_some(),
                    qual_rules.has_qual_text,
                    "qual_text_col",
                    "text_column_name",
                    scoped_read,
                ),
                bool_col_ref_rhs: compose_top_col_ref_rhs(
                    bool_term_def.is_some(),
                    qual_rules.has_qual_bool,
                    "qual_bool_col",
                    "bool_column_name",
                    scoped_read,
                ),
            }
        }
    };

    emit_scoped_expr_family(out, "", &top_typing, true, true);
    emit_scoped_expr_family(out, "sc_", &top_typing, true, false);
    super::select_scoping::emit_bounded_predicates(out, "sc_", &top_typing);
    emit_agg_expr_rules(out, "", "sc_", &top_typing);

    let has_arith_col =
        top_typing.num_col_ref_rhs.is_some() || top_typing.non_num_col_ref_rhs.is_some();
    let has_text = top_typing.text_col_ref_rhs.is_some();
    let has_bool = top_typing.bool_col_ref_rhs.is_some();

    let subq_col_piece = if has_arith_col { " | col_ref" } else { "" };
    let subq_str_func_piece = if has_text { " | str_func_call" } else { "" };
    let subq_sc_func_rhs = if has_text {
        "sc_function_call | sc_str_func_call"
    } else {
        "sc_function_call"
    };
    let subq_bool_head = if has_bool { "bool_cmp_expr | " } else { "" };
    let subq_sc_bool_head = if has_bool { "sc_bool_cmp_expr | " } else { "" };
    let mut subq_grp_parts = Vec::with_capacity(4);
    if has_arith_col {
        subq_grp_parts.push("col_ref");
    }
    if has_bool {
        subq_grp_parts.push("bool_col_ref");
    }
    subq_grp_parts.push("subq_sc_func");
    subq_grp_parts.push("CAST_OPEN sc_arg1_value K_AS type_name \")\"");

    emit_subquery_comparison(out, "subq_cmp", subq_bool_head, "subq_add", "subq_expr");
    emit_subquery_comparison(
        out,
        "subq_sc_cmp",
        subq_sc_bool_head,
        "subq_sc_add",
        "subq_sc_expr",
    );
    let _ = writeln!(
        out,
        concat!(
            "subq_sc_func\t: {subq_sc_func}\n",
            "subq_flat_atom\t: literal_value | function_call{str_piece}{col_piece} | CAST_OPEN arg1_value K_AS type_name \")\"\n",
            "subq_atom\t: literal_value | function_call{str_piece}{col_piece} | \"(\" subq_flat_expr \")\" | CAST_OPEN arg1_value K_AS type_name \")\"\n",
            "subq_sc_flat_atom : literal_value | subq_sc_func{col_piece} | CAST_OPEN sc_arg1_value K_AS type_name \")\"\n",
            "subq_sc_atom\t: literal_value | subq_sc_func{col_piece} | \"(\" subq_sc_flat_expr \")\" | CAST_OPEN sc_arg1_value K_AS type_name \")\"\n",
            "subq_sc_grp\t: subq_sc_grp_leaf | \"(\" subq_sc_grp_leaf \")\" | \"(\" \"(\" subq_sc_grp_leaf \")\" \")\"\nsubq_sc_grp_leaf: {grp_rhs}"
        ),
        subq_sc_func = subq_sc_func_rhs,
        str_piece = subq_str_func_piece,
        col_piece = subq_col_piece,
        grp_rhs = subq_grp_parts.join(" | "),
    );
    for scope in ["subq_", "subq_sc_"] {
        super::select_scoping::emit_bounded_predicate(out, &format!("{scope}expr"), &format!("{scope}cmp"), &format!("{scope}cmp_test"));
    }
}

pub(super) fn emit_subquery_comparison(
    out: &mut String,
    rule: &str,
    bool_head: &str,
    value: &str,
    list_item: &str,
) {
    let _ = writeln!(out, "{rule}: {bool_head}{value} {rule}_tail?\n{rule}_test: {bool_head}{value} {rule}_tail | K_TRUE | K_FALSE\n{rule}_tail: cmp_op {value} | IS_PRED | LIKE_OP {value} | BETWEEN_OP {value} K_AND {value} | IN_OP {list_item} ( \",\" {list_item} )* \")\"");
}
