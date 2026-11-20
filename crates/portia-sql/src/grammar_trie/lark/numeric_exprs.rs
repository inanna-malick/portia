//! Prompt-blind (`∀prompt`) cross-table homonym-safe numeric vs. non-numeric column partitioning
//! and programmatic expression-rule emission (; zero substring-patching calls).
//!
//! Partitions column names across discovered `TableSchema`s into three disjoint sets:
//! - `strictly_numeric`: `Integer | Real` in **every** table where that column name appears;
//! - `strictly_non_numeric`: non-numeric in **every** table where that column name appears;
//! - `homonym_mixed`: numeric in at least one table and non-numeric in at least one table
//!   (routed into the general expression bucket for `SELECT`/`WHERE` without sacrificing strict
//!   numeric typing on `strictly_numeric` columns).

use std::collections::BTreeSet;
use std::fmt::Write as _;

use portia_core::TableSchema;

use crate::backend::SqlDialectKind;

use super::keywords_and_idents::compile_schema_ident_terminal;
use super::select_scoping::{emit_scoped_expr_family, QualifiedColumnRules, ScopedColumnTyping};

/// Disjoint 3-way column-name classification across `schemas` (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct CrossTableColumnSets<'a> {
    pub strictly_numeric: Vec<&'a str>,
    pub strictly_non_numeric: Vec<&'a str>,
    pub homonym_mixed: Vec<&'a str>,
}

/// Closed 3-state expression-typing witness for `SELECT` / `WHERE` clauses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SelectExprColumnPartition {
    /// Fallback when any table lacks column schemas or `strictly_numeric` is empty.
    AllUntyped,
    /// Non-empty `strictly_numeric` alongside non-empty `strictly_non_numeric ∪ homonym_mixed`.
    Partitioned {
        num_term_def: String,
        non_num_term_def: String,
    },
    /// Every column across every table is `strictly_numeric`.
    AllStrictlyNumeric {
        num_term_def: String,
    },
}

/// Normalize a schema column identifier to its dialect homonym key:
/// - `Postgres`: unquoted tokens fold lowercase while uppercase catalog names require `"..."`, so
///   exact trimmed spellings map 1-to-1 with disjoint regex branches unless lowercase-equal;
///   folding ASCII case on `Sqlite | Postgres` and `MySql` (where SQL column names are
///   case-insensitive) guarantees zero token overlap between `SCHEMA_NUM_COLUMN_IDENT` and
///   `SCHEMA_NON_NUM_COLUMN_IDENT`.
#[inline]
pub(super) fn column_homonym_key(trimmed: &str, _dialect: SqlDialectKind) -> String {
    trimmed.to_ascii_lowercase()
}

pub(super) fn partition_cross_table_columns<'a>(
    schemas: &'a [TableSchema],
    dialect: SqlDialectKind,
) -> CrossTableColumnSets<'a> {
    let mut seen_num_keys = BTreeSet::new();
    let mut seen_non_num_keys = BTreeSet::new();

    for sc in schemas {
        for col in &sc.columns {
            let trimmed = col.name.trim();
            if trimmed.is_empty() {
                continue;
            }
            let key = column_homonym_key(trimmed, dialect);
            if col.col_type.is_numeric() {
                seen_num_keys.insert(key);
            } else {
                seen_non_num_keys.insert(key);
            }
        }
    }

    let mut sets = CrossTableColumnSets::default();
    for sc in schemas {
        for col in &sc.columns {
            let trimmed = col.name.trim();
            if trimmed.is_empty() {
                continue;
            }
            let key = column_homonym_key(trimmed, dialect);
            match (
                seen_num_keys.contains(&key),
                seen_non_num_keys.contains(&key),
            ) {
                (true, false) => sets.strictly_numeric.push(trimmed),
                (false, true) => sets.strictly_non_numeric.push(trimmed),
                (true, true) => sets.homonym_mixed.push(trimmed),
                (false, false) => unreachable!("every non-empty column inserted into at least one set"),
            }
        }
    }
    sets
}

pub(super) fn classify_typed_column_partition(
    schemas: &[TableSchema],
    dialect: SqlDialectKind,
) -> SelectExprColumnPartition {
    if schemas.is_empty() || schemas.iter().any(|sc| sc.columns.is_empty()) {
        return SelectExprColumnPartition::AllUntyped;
    }

    let sets = partition_cross_table_columns(schemas, dialect);
    let Some(num_term_def) = compile_schema_ident_terminal(
        sets.strictly_numeric.iter().copied(),
        "SCHEMA_NUM_COLUMN_IDENT",
        dialect,
    ) else {
        return SelectExprColumnPartition::AllUntyped;
    };

    let general_cols = sets
        .strictly_non_numeric
        .iter()
        .copied()
        .chain(sets.homonym_mixed.iter().copied());
    match compile_schema_ident_terminal(general_cols, "SCHEMA_NON_NUM_COLUMN_IDENT", dialect) {
        None => SelectExprColumnPartition::AllStrictlyNumeric { num_term_def },
        Some(non_num_term_def) => SelectExprColumnPartition::Partitioned {
            num_term_def,
            non_num_term_def,
        },
    }
}

pub(super) fn emit_typed_expr_rules(
    out: &mut String,
    terminal_defs: &mut Vec<String>,
    partition: &SelectExprColumnPartition,
    qual_rules: &QualifiedColumnRules,
) {
    match partition {
        SelectExprColumnPartition::AllUntyped => {
            let non_num_ref = if qual_rules.has_qual_any {
                "qual_any_col | non_num_column_name"
            } else {
                "( table_name \".\" )? non_num_column_name"
            };
            let _ = writeln!(
                out,
                concat!(
                    "proj_cmp_expr\t: proj_gen_add gen_cmp_tail?\n",
                    "proj_other_atom\t: non_num_col_ref | proj_non_col_atom\n",
                    "proj_atom\t: proj_other_atom\n",
                    "cmp_expr : str_val_expr str_cmp_tail? | gen_non_str gen_cmp_tail?\n",
                    "non_str_cmp : gen_non_str gen_cmp_tail?\n",
                    "other_atom : non_num_col_ref | non_col_other_atom\n",
                    "non_str_add : gen_non_str\n",
                    "add_expr : non_num_add\n",
                    "col_ref : non_num_col_ref\n",
                    "non_num_col_ref : {}\n",
                    "non_num_column_name : column_name"
                ),
                non_num_ref
            );
            emit_scoped_expr_family(
                out,
                "sc_",
                &ScopedColumnTyping::NonNumericOnly {
                    non_num_col_ref_rhs: non_num_ref.to_string(),
                },
                true,
                false,
            );
        }
        SelectExprColumnPartition::Partitioned {
            num_term_def,
            non_num_term_def,
        } => {
            let num_ref = if qual_rules.has_qual_num {
                "qual_num_col | num_column_name"
            } else {
                "num_column_name"
            };
            let non_num_ref = if qual_rules.has_qual_non_num {
                "qual_non_num_col | non_num_column_name"
            } else {
                "non_num_column_name"
            };
            let _ = writeln!(
                out,
                concat!(
                    "proj_cmp_expr\t: num_col_ref num_cmp_tail? | proj_gen_add gen_cmp_tail?\n",
                    "proj_other_atom\t: non_num_col_ref | proj_non_col_atom\n",
                    "proj_atom\t: num_col_ref | proj_other_atom\n",
                    "cmp_expr : num_col_ref num_cmp_tail? | str_val_expr str_cmp_tail? | gen_non_str gen_cmp_tail?\n",
                    "non_str_cmp : num_col_ref num_cmp_tail? | gen_non_str gen_cmp_tail?\n",
                    "other_atom : non_num_col_ref | non_col_other_atom\n",
                    "non_str_add : num_col_ref | gen_non_str\n",
                    "add_expr : num_col_ref | non_num_add\n",
                    "col_ref : num_col_ref | non_num_col_ref\n",
                    "num_col_ref : {}\n",
                    "non_num_col_ref : {}\n",
                    "num_column_name\t: SCHEMA_NUM_COLUMN_IDENT\n",
                    "non_num_column_name\t: SCHEMA_NON_NUM_COLUMN_IDENT"
                ),
                num_ref, non_num_ref
            );
            emit_scoped_expr_family(
                out,
                "sc_",
                &ScopedColumnTyping::Mixed {
                    num_col_ref_rhs: num_ref.to_string(),
                    non_num_col_ref_rhs: non_num_ref.to_string(),
                },
                true,
                false,
            );
            terminal_defs.push(num_term_def.clone());
            terminal_defs.push(non_num_term_def.clone());
        }
        SelectExprColumnPartition::AllStrictlyNumeric { num_term_def } => {
            let num_ref = if qual_rules.has_qual_num {
                "qual_num_col | num_column_name"
            } else {
                "( table_name \".\" )? num_column_name"
            };
            let _ = writeln!(
                out,
                concat!(
                    "proj_cmp_expr\t: num_col_ref num_cmp_tail? | proj_gen_add gen_cmp_tail?\n",
                    "proj_other_atom\t: proj_non_col_atom\n",
                    "proj_atom\t: num_col_ref | proj_other_atom\n",
                    "cmp_expr : num_col_ref num_cmp_tail? | str_val_expr str_cmp_tail? | gen_non_str gen_cmp_tail?\n",
                    "non_str_cmp : num_col_ref num_cmp_tail? | gen_non_str gen_cmp_tail?\n",
                    "other_atom : non_col_other_atom\n",
                    "non_str_add : num_col_ref | gen_non_str\n",
                    "add_expr : num_col_ref | non_num_add\n",
                    "col_ref : num_col_ref\n",
                    "num_col_ref : {}\n",
                    "num_column_name\t: SCHEMA_NUM_COLUMN_IDENT"
                ),
                num_ref
            );
            emit_scoped_expr_family(
                out,
                "sc_",
                &ScopedColumnTyping::NumericOnly {
                    num_col_ref_rhs: num_ref.to_string(),
                },
                true,
                false,
            );
            terminal_defs.push(num_term_def.clone());
        }
    }
}
