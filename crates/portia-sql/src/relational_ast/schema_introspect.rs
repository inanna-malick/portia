//! Live SQLite `PRAGMA table_info`, `PRAGMA foreign_key_list`, and `sqlite_master` `CHECK (...)`
//! introspection for [`RelationalSchemaGraph`].

use std::collections::{BTreeMap, BTreeSet};

use portia_core::hylo::CollapsibleExt;
use portia_core::{ColumnSchema, TableSchema};
use sqlx::Row;

use crate::backend::{LiveSqlxPool, SqlxMultiDbBackend};
use crate::engine::EngineError;
use crate::grammar_trie::inspect_table_schema;

use super::ident::SqlColumnRef;
use super::predicate::{SqlPredicateAst, SqlPredicateFrame};
use super::scalar_ops::SqlScalarValue;
use super::schema_graph::{
    ForeignKeyEdge, RelationalSchemaGraph, SkippedCheckConstraintDiagnostic,
};
use super::type_check::is_numeric_sql_type_str;

/// Parse `PRAGMA foreign_key_list` column 6 into the canonical referential action.
///
/// SQLite's own spelling set is exactly
/// `NO ACTION | RESTRICT | SET NULL | SET DEFAULT | CASCADE`; anything else is a corrupt row and
/// must not be silently mapped onto a neighbouring rule.
fn parse_fk_delete_rule(
    raw: &str,
) -> Option<portia_core::domain::ForeignKeyDeleteRule> {
    portia_core::domain::ForeignKeyDeleteRule::parse_sqlite_spelling(raw)
}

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
                || col_sc.col_type.to_ascii_uppercase().contains("COLLATE")
            {
                return Err(format!(
                    "column `{}` in table `{}` uses a non-BINARY collation (`{}`), which is unsupported for typed CHECK import",
                    col_sc.name, table_schema.table_name, col_sc.col_type
                ));
            }
            let is_numeric_col = is_numeric_sql_type_str(&col_sc.col_type);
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
                || col_sc.col_type.to_ascii_uppercase().contains("COLLATE")
            {
                return Err(format!(
                    "column `{}` in table `{}` uses a non-BINARY collation (`{}`), which is unsupported for typed CHECK import",
                    col_sc.name, table_schema.table_name, col_sc.col_type
                ));
            }
            let is_numeric_col = is_numeric_sql_type_str(&col_sc.col_type);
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

fn resolve_implicit_parent_primary_key_column(
    db: &SqlxMultiDbBackend,
    pool: &sqlx::SqlitePool,
    parent_table: &str,
) -> Result<String, EngineError> {
    let escaped = parent_table.replace('"', "\"\"");
    let pragma_ti = format!("PRAGMA table_info(\"{escaped}\");");
    let ti_rows = db.runtime.block_on(sqlx::query(&pragma_ti).fetch_all(pool))?;
    let mut pk_cols: Vec<(i64, String)> = Vec::new();
    for row in ti_rows {
        let col_name: String = row.try_get(1)?;
        let pk_flag: i64 = row.try_get(5)?;
        if pk_flag > 0 {
            pk_cols.push((pk_flag, col_name));
        }
    }
    pk_cols.sort_by_key(|(pk_idx, _)| *pk_idx);
    Ok(pk_cols
        .into_iter()
        .next()
        .map(|(_, col)| col)
        .unwrap_or_else(|| "rowid".to_string()))
}

impl RelationalSchemaGraph {
    /// Introspect all user tables, column types, nullability (`notnull == 0`), primary keys,
    /// foreign-key edges (`PRAGMA foreign_key_list` or multi-DB metadata), and `CHECK (...)`
    /// constraints (parsed from `sqlite_master` `CREATE TABLE` DDL into [`SqlPredicateAst`],
    /// recording any unimported `CHECK` clauses in `skipped_check_diagnostics`) from `db`.
    pub fn inspect_from_connection(db: &SqlxMultiDbBackend) -> Result<Self, EngineError> {
        let LiveSqlxPool::Sqlite(pool) = db.pool() else {
            let discovered = db.discover_schemas_metadata()?;
            let mut nullable_columns = BTreeMap::new();
            let mut foreign_keys = Vec::new();
            for sc in &discovered {
                let null_set: BTreeSet<String> = sc
                    .columns
                    .iter()
                    .filter(|c| c.nullable() && !c.is_primary_key)
                    .map(|c| c.name.clone())
                    .collect();
                nullable_columns.insert(sc.table_name.clone(), null_set);
                for fk in &sc.foreign_keys {
                    foreign_keys.push(ForeignKeyEdge::from(fk.clone()));
                }
            }
            foreign_keys.sort();
            foreign_keys.dedup();
            return Ok(Self::new(discovered, foreign_keys, nullable_columns));
        };

        let table_entries: Vec<(String, Option<String>)> = db.runtime.block_on(
            sqlx::query_as(
                "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;",
            )
            .fetch_all(pool),
        )?;

        let mut tables = Vec::with_capacity(table_entries.len());
        let mut nullable_columns: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut foreign_keys: Vec<ForeignKeyEdge> = Vec::new();
        let mut check_constraints: BTreeMap<String, Vec<SqlPredicateAst>> = BTreeMap::new();
        let mut skipped_check_diagnostics: Vec<SkippedCheckConstraintDiagnostic> = Vec::new();
        let dialect = sqlparser::dialect::SQLiteDialect {};

        for (tname, create_sql_opt) in &table_entries {
            let escaped = tname.replace('"', "\"\"");
            let current_table_schema = inspect_table_schema(db, tname)?;
            let null_set: BTreeSet<String> = current_table_schema
                .columns
                .iter()
                .filter(|c| c.nullable() && !c.is_primary_key)
                .map(|c| c.name.clone())
                .collect();
            nullable_columns.insert(tname.clone(), null_set);
            tables.push(current_table_schema.clone());

            let pragma_fk = format!("PRAGMA foreign_key_list(\"{escaped}\");");
            let fk_rows = db.runtime.block_on(sqlx::query(&pragma_fk).fetch_all(pool))?;
            for row in fk_rows {
                let parent_table: String = row.try_get(2)?;
                let child_col: String = row.try_get(3)?;
                let parent_col_opt: Option<String> = row.try_get(4)?;
                let parent_col = match parent_col_opt.filter(|s| !s.is_empty()) {
                    Some(col) => col,
                    None => resolve_implicit_parent_primary_key_column(db, pool, &parent_table)?,
                };
                // Column 6 is `on_delete`; supplying it here is what keeps
                // `portia_core::domain::ForeignKeyEdge::on_delete` an *observation* instead of a
                // fabricated `CASCADE`.
                let on_delete_raw: String = row.try_get(6)?;
                let on_delete = parse_fk_delete_rule(&on_delete_raw).ok_or_else(|| {
                    EngineError::SchemaIntrospection {
                        detail: format!(
                            "PRAGMA foreign_key_list({tname}) reported unparseable ON DELETE action {on_delete_raw:?}"
                        ),
                    }
                })?;
                foreign_keys.push(ForeignKeyEdge::new(
                    tname.clone(),
                    child_col,
                    parent_table,
                    parent_col,
                    on_delete,
                ));
            }

            let mut table_checks = Vec::new();
            if let Some(ddl) = create_sql_opt {
                match sqlparser::parser::Parser::parse_sql(&dialect, ddl) {
                    Ok(stmts) => {
                        for parsed_stmt in stmts {
                            if let sqlparser::ast::Statement::CreateTable(create_tbl) = parsed_stmt
                            {
                                let non_binary_collated_cols =
                                    collect_non_binary_collated_columns(&create_tbl);

                                for col_def in &create_tbl.columns {
                                    for opt_def in &col_def.options {
                                        if let sqlparser::ast::ColumnOption::Check(expr) =
                                            &opt_def.option
                                        {
                                            match SqlPredicateAst::from_sqlparser_expr(expr)
                                                .and_then(|ast| {
                                                    validate_check_predicate_against_table_schema(
                                                        &ast,
                                                        &current_table_schema,
                                                        &non_binary_collated_cols,
                                                    )?;
                                                    Ok(ast)
                                                }) {
                                                Ok(ast) => table_checks.push(ast),
                                                Err(reason) => skipped_check_diagnostics.push(
                                                    SkippedCheckConstraintDiagnostic {
                                                        table_name: tname.clone(),
                                                        constraint_name: opt_def
                                                            .name
                                                            .as_ref()
                                                            .map(ToString::to_string)
                                                            .or_else(|| {
                                                                Some(col_def.name.to_string())
                                                            }),
                                                        raw_expr_sql: expr.to_string(),
                                                        reason,
                                                    },
                                                ),
                                            }
                                        }
                                    }
                                }
                                for tc in &create_tbl.constraints {
                                    if let sqlparser::ast::TableConstraint::Check {
                                        name,
                                        expr,
                                        ..
                                    } = tc
                                    {
                                        match SqlPredicateAst::from_sqlparser_expr(expr).and_then(
                                            |ast| {
                                                validate_check_predicate_against_table_schema(
                                                    &ast,
                                                    &current_table_schema,
                                                    &non_binary_collated_cols,
                                                )?;
                                                Ok(ast)
                                            },
                                        ) {
                                            Ok(ast) => table_checks.push(ast),
                                            Err(reason) => skipped_check_diagnostics.push(
                                                SkippedCheckConstraintDiagnostic {
                                                    table_name: tname.clone(),
                                                    constraint_name: name
                                                        .as_ref()
                                                        .map(ToString::to_string),
                                                    raw_expr_sql: expr.to_string(),
                                                    reason,
                                                },
                                            ),
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(err) => {
                        if ddl.to_ascii_uppercase().contains("CHECK") {
                            skipped_check_diagnostics.push(SkippedCheckConstraintDiagnostic {
                                table_name: tname.clone(),
                                constraint_name: None,
                                raw_expr_sql: ddl.clone(),
                                reason: format!("DDL parse error: {err}"),
                            });
                        }
                    }
                }
            }
            if !table_checks.is_empty() {
                check_constraints.insert(tname.clone(), table_checks);
            }
        }

        foreign_keys.sort();
        foreign_keys.dedup();
        let mut graph = Self::new(tables, foreign_keys, nullable_columns);
        graph.check_constraints = check_constraints;
        graph.skipped_check_diagnostics = skipped_check_diagnostics;
        Ok(graph)
    }
}

fn collect_non_binary_collated_columns(
    create_tbl: &sqlparser::ast::CreateTable,
) -> BTreeSet<String> {
    let mut non_binary_collated_cols = BTreeSet::new();
    for col_def in &create_tbl.columns {
        let col_type_upper = col_def.data_type.to_string().to_ascii_uppercase();
        if col_type_upper.contains("COLLATE ") && !col_type_upper.contains("COLLATE BINARY") {
            non_binary_collated_cols.insert(col_def.name.value.clone());
        }
        for opt_def in &col_def.options {
            let opt_upper = opt_def.option.to_string().to_ascii_uppercase();
            if opt_upper.starts_with("COLLATE ")
                && opt_upper != "COLLATE BINARY"
                && opt_upper != "COLLATE \"BINARY\""
            {
                non_binary_collated_cols.insert(col_def.name.value.clone());
            }
        }
        if let Some(coll_obj) = &col_def.collation {
            if !coll_obj
                .to_string()
                .trim_matches('"')
                .eq_ignore_ascii_case("BINARY")
            {
                non_binary_collated_cols.insert(col_def.name.value.clone());
            }
        }
    }
    non_binary_collated_cols
}
