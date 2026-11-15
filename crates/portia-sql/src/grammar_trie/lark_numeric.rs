//! Prompt-blind (`∀prompt`) schema-typed numeric vs. non-numeric column specialization
//! for [`super::lark_specialize::PORTABLE_SQL_DML_LARK_GRAMMAR`] (`<= 350` LOC).
//!
//! Partitions pure-numeric columns (`CanonicalSqlType::Integer | CanonicalSqlType::Real`) against
//! non-numeric columns strictly from `TableSchema` (`DESCRIBE <table>;`), falling back to untyped
//! `column_name` whenever any table lacks column schemas or any column name appears as both
//! numeric and non-numeric across tables.

use std::collections::BTreeSet;

use portia_core::TableSchema;

use crate::backend::SqlDialectKind;

use super::lark_specialize::compile_schema_ident_lark_rule_and_terminal;

/// Closed 3-way column-type specialization witness (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TypedColumnPartition {
    /// Untyped fallback: empty column schema on at least one table, zero numeric columns, or
    /// cross-table numeric vs non-numeric column name collision.
    UntypedFallback,
    /// Mixed schema: disjoint non-empty `SCHEMA_NUM_COLUMN_IDENT` and `SCHEMA_NON_NUM_COLUMN_IDENT`.
    Mixed {
        num_term_def: String,
        non_num_term_def: String,
    },
    /// Pure-numeric schema: every column across all tables is `Integer | Real`.
    AllNumeric {
        num_term_def: String,
    },
}

pub(super) fn classify_typed_column_partition(
    schemas: &[TableSchema],
    dialect: SqlDialectKind,
) -> TypedColumnPartition {
    if schemas.is_empty() || schemas.iter().any(|sc| sc.columns.is_empty()) {
        return TypedColumnPartition::UntypedFallback;
    }

    let mut num_raw: Vec<&str> = Vec::new();
    let mut non_num_raw: Vec<&str> = Vec::new();
    let mut num_folded: BTreeSet<String> = BTreeSet::new();
    let mut non_num_folded: BTreeSet<String> = BTreeSet::new();

    for sc in schemas {
        for col in &sc.columns {
            let trimmed = col.name.trim();
            if trimmed.is_empty() {
                continue;
            }
            let key = match dialect {
                SqlDialectKind::Sqlite | SqlDialectKind::Postgres | SqlDialectKind::MySql => {
                    trimmed.to_ascii_lowercase()
                }
            };
            if col.col_type.is_numeric() {
                num_raw.push(trimmed);
                num_folded.insert(key);
            } else {
                non_num_raw.push(trimmed);
                non_num_folded.insert(key);
            }
        }
    }

    if num_folded.is_empty() || !num_folded.is_disjoint(&non_num_folded) {
        return TypedColumnPartition::UntypedFallback;
    }

    let Some((_, Some(num_term_def))) = compile_schema_ident_lark_rule_and_terminal(
        num_raw,
        "SCHEMA_NUM_COLUMN_IDENT",
        dialect,
    ) else {
        return TypedColumnPartition::UntypedFallback;
    };

    if non_num_folded.is_empty() {
        return TypedColumnPartition::AllNumeric { num_term_def };
    }

    let Some((_, Some(non_num_term_def))) = compile_schema_ident_lark_rule_and_terminal(
        non_num_raw,
        "SCHEMA_NON_NUM_COLUMN_IDENT",
        dialect,
    ) else {
        return TypedColumnPartition::UntypedFallback;
    };

    TypedColumnPartition::Mixed {
        num_term_def,
        non_num_term_def,
    }
}

pub(super) fn apply_typed_column_partition(lark: String, partition: &TypedColumnPartition) -> String {
    match partition {
        TypedColumnPartition::UntypedFallback => lark,
        TypedColumnPartition::Mixed {
            num_term_def,
            non_num_term_def,
        } => {
            let mut out = lark
                .replacen(
                    "update_assign\t: non_num_column_name \"=\" expr",
                    "update_assign\t: num_column_name \"=\" non_str_expr | non_num_column_name \"=\" expr",
                    1,
                )
                .replacen(
                    "proj_cmp_expr\t: proj_gen_add gen_cmp_tail?",
                    "proj_cmp_expr\t: num_col_ref num_cmp_tail? | proj_gen_add gen_cmp_tail?",
                    1,
                )
                .replacen(
                    "proj_atom\t: proj_other_atom",
                    "proj_atom\t: num_col_ref | proj_other_atom",
                    1,
                )
                .replacen(
                    "cmp_expr : str_val_expr str_cmp_tail? | gen_non_str gen_cmp_tail?",
                    "cmp_expr : num_col_ref num_cmp_tail? | str_val_expr str_cmp_tail? | gen_non_str gen_cmp_tail?",
                    1,
                )
                .replacen(
                    "non_str_cmp : gen_non_str gen_cmp_tail?",
                    "non_str_cmp : num_col_ref num_cmp_tail? | gen_non_str gen_cmp_tail?",
                    1,
                )
                .replacen(
                    "non_str_add : gen_non_str",
                    "non_str_add : num_col_ref | gen_non_str",
                    1,
                )
                .replacen(
                    "add_expr : non_num_add",
                    "add_expr : num_col_ref | non_num_add",
                    1,
                )
                .replacen(
                    "col_ref : non_num_col_ref",
                    "col_ref : num_col_ref | non_num_col_ref\nnum_col_ref : ( qual_name \".\" )? num_column_name",
                    1,
                )
                .replacen(
                    "non_num_column_name : column_name",
                    "num_column_name\t: SCHEMA_NUM_COLUMN_IDENT\nnon_num_column_name\t: SCHEMA_NON_NUM_COLUMN_IDENT",
                    1,
                );
            out.push('\n');
            out.push_str(num_term_def);
            out.push('\n');
            out.push_str(non_num_term_def);
            out
        }
        TypedColumnPartition::AllNumeric { num_term_def } => {
            let mut out = lark
                .replacen(
                    "update_assign\t: non_num_column_name \"=\" expr",
                    "update_assign\t: num_column_name \"=\" non_str_expr",
                    1,
                )
                .replacen(
                    "proj_cmp_expr\t: proj_gen_add gen_cmp_tail?",
                    "proj_cmp_expr\t: num_col_ref num_cmp_tail? | proj_gen_add gen_cmp_tail?",
                    1,
                )
                .replacen(
                    "proj_other_atom\t: function_call | non_num_col_ref | ",
                    "proj_other_atom\t: function_call | ",
                    1,
                )
                .replacen(
                    "proj_atom\t: proj_other_atom",
                    "proj_atom\t: num_col_ref | proj_other_atom",
                    1,
                )
                .replacen(
                    "cmp_expr : str_val_expr str_cmp_tail? | gen_non_str gen_cmp_tail?",
                    "cmp_expr : num_col_ref num_cmp_tail? | str_val_expr str_cmp_tail? | gen_non_str gen_cmp_tail?",
                    1,
                )
                .replacen(
                    "non_str_cmp : gen_non_str gen_cmp_tail?",
                    "non_str_cmp : num_col_ref num_cmp_tail? | gen_non_str gen_cmp_tail?",
                    1,
                )
                .replacen(
                    "other_atom : non_str_literal | function_call | non_num_col_ref | ",
                    "other_atom : non_str_literal | function_call | ",
                    1,
                )
                .replacen(
                    "non_str_add : gen_non_str",
                    "non_str_add : num_col_ref | gen_non_str",
                    1,
                )
                .replacen(
                    "add_expr : non_num_add",
                    "add_expr : num_col_ref | non_num_add",
                    1,
                )
                .replacen(
                    "col_ref : non_num_col_ref\nnon_num_col_ref : ( qual_name \".\" )? non_num_column_name",
                    "col_ref : num_col_ref\nnum_col_ref : ( qual_name \".\" )? num_column_name",
                    1,
                )
                .replacen(
                    "non_num_column_name : column_name",
                    "num_column_name\t: SCHEMA_NUM_COLUMN_IDENT",
                    1,
                );
            out.push('\n');
            out.push_str(num_term_def);
            out
        }
    }
}
