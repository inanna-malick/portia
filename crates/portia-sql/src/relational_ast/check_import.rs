//! Validation of imported SQLite `CHECK (...)` predicates against [`TableSchema`] affinity and
//! collation invariants (`<= 350` LOC).

use std::collections::BTreeSet;

use portia_core::hylo::CollapsibleExt;
use portia_core::{ColumnSchema, TableSchema};

use super::ident::SqlColumnRef;
use super::predicate::{SqlPredicateAst, SqlPredicateFrame};
use super::scalar_ops::SqlScalarValue;

pub fn validate_check_predicate_against_table_schema(
    ast: &SqlPredicateAst,
    table_schema: &TableSchema,
    non_binary_collated_cols: &BTreeSet<String>,
) -> Result<(), String> {
    let resolve_table_col = |col_ref: &SqlColumnRef| -> Result<&ColumnSchema, String> {
        if let Some(tbl) = &col_ref.table_qualifier {
            if !table_schema.table_name.is_empty()
                && !tbl.matches_ascii_case_insensitive(&table_schema.table_name)
            {
                return Err(format!(
                    "CHECK references unknown table qualifier `{}` in `{col_ref}` on table `{}`",
                    tbl.name, table_schema.table_name
                ));
            }
        }
        table_schema
            .columns
            .iter()
            .find(|c| col_ref.column.matches_ascii_case_insensitive(&c.name))
            .ok_or_else(|| {
                format!(
                    "CHECK references unknown column `{col_ref}` in table `{}`",
                    table_schema.table_name
                )
            })
    };

    ast.try_collapse_frames(|frame: SqlPredicateFrame<()>| match frame {
        SqlPredicateFrame::Comparison {
            column,
            op,
            literal,
        } => {
            let col_sc = resolve_table_col(&column)?;
            if non_binary_collated_cols
                .iter()
                .any(|c| c.eq_ignore_ascii_case(&col_sc.name))
            {
                return Err(format!(
                    "column `{}` in table `{}` uses a non-BINARY collation (`{}`), which is unsupported for typed CHECK import",
                    col_sc.name, table_schema.table_name, col_sc.col_type
                ));
            }
            let is_numeric_col = col_sc.col_type.is_numeric();
            match &literal {
                SqlScalarValue::Int(_) | SqlScalarValue::Float(_) | SqlScalarValue::Bool(_) => {
                    if !is_numeric_col {
                        return Err(format!(
                            "numeric/boolean literal `{}` compared against non-numeric column `{}` (`{}`) in table `{}` changes SQLite affinity semantics",
                            literal.render_sql(),
                            col_sc.name,
                            col_sc.col_type,
                            table_schema.table_name
                        ));
                    }
                }
                SqlScalarValue::Text(_) => {
                    if is_numeric_col || op.is_range_op() {
                        return Err(format!(
                            "text literal `{}` with `{}` on column `{}` (`{}`) in table `{}` is unsupported for typed CHECK import",
                            literal.render_sql(),
                            op.as_sql_str(),
                            col_sc.name,
                            col_sc.col_type,
                            table_schema.table_name
                        ));
                    }
                }
                SqlScalarValue::Null => {}
            }
            Ok(())
        }
        SqlPredicateFrame::IsNull { column, .. } => {
            let _ = resolve_table_col(&column)?;
            Ok(())
        }
        SqlPredicateFrame::InList { column, literals } => {
            let col_sc = resolve_table_col(&column)?;
            if non_binary_collated_cols
                .iter()
                .any(|c| c.eq_ignore_ascii_case(&col_sc.name))
            {
                return Err(format!(
                    "column `{}` in table `{}` uses a non-BINARY collation (`{}`), which is unsupported for typed CHECK import",
                    col_sc.name, table_schema.table_name, col_sc.col_type
                ));
            }
            let is_numeric_col = col_sc.col_type.is_numeric();
            for lit in &literals {
                match lit {
                    SqlScalarValue::Int(_) | SqlScalarValue::Float(_) | SqlScalarValue::Bool(_) => {
                        if !is_numeric_col {
                            return Err(format!(
                                "numeric/boolean literal `{}` in IN list on non-numeric column `{}` (`{}`) in table `{}` changes SQLite affinity semantics",
                                lit.render_sql(),
                                col_sc.name,
                                col_sc.col_type,
                                table_schema.table_name
                            ));
                        }
                    }
                    SqlScalarValue::Text(_) => {
                        if is_numeric_col {
                            return Err(format!(
                                "text literal `{}` in IN list on numeric column `{}` (`{}`) in table `{}` changes SQLite affinity semantics",
                                lit.render_sql(),
                                col_sc.name,
                                col_sc.col_type,
                                table_schema.table_name
                            ));
                        }
                    }
                    SqlScalarValue::Null => {}
                }
            }
            Ok(())
        }
        SqlPredicateFrame::And((), ())
        | SqlPredicateFrame::Or((), ())
        | SqlPredicateFrame::Not(()) => Ok(()),
    })
}
