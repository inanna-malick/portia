//! Top-level statement (`SHOW TABLES`, `DESCRIBE`, `SELECT`, `UPDATE`, `INSERT`, `DELETE`)
//! `sqlparser` AST validation against discovered [`TableSchema`]s across SQLite, PostgreSQL, and MySQL.

use std::collections::BTreeSet;

use portia_core::TableSchema;

use crate::backend::SqlDialectKind;
use crate::TableName;

use super::validate_expr::{
    ast_object_name_leaf, ensure_ident_not_unquoted_reserved,
    ensure_object_name_not_unquoted_reserved, find_table_schema, validate_expr_refs_only,
    validate_expr_subqueries,
};
use super::validate_query::{collect_and_validate_table_factor, validate_query_ast};

/// Validate a completed SQL statement against `schemas` under `dialect` (`Sqlite`, `Postgres`, or `MySql`),
/// verifying that referenced tables exist in `schemas`, every referenced `WHERE` / `SET` / `INSERT` /
/// `SELECT` column belongs to the target table's discovered schema, and no column is assigned twice
/// in `UPDATE ... SET`. Raw `PRAGMA`, `UPSERT`/`REPLACE`/`ON CONFLICT`, and DDL statements are rejected.
pub fn validate_completed_sql_against_schemas_for_dialect(
    dialect: SqlDialectKind,
    sql: &str,
    schemas: &[TableSchema],
) -> Result<(), String> {
    let trimmed = sql.trim();
    if trimmed.is_empty() {
        return Err("Empty SQL statement".to_string());
    }
    if let Some(probe_cmd) =
        crate::engine::parse_normalized_probe_command_for_dialect(trimmed, dialect)?
    {
        return match probe_cmd {
            crate::engine::NormalizedProbeCommand::ShowTables => Ok(()),
            crate::engine::NormalizedProbeCommand::DescribeTable(tbl) => {
                let target = TableName::for_dialect(&tbl, dialect);
                if !schemas.is_empty() && find_table_schema(schemas, &target, dialect).is_none() {
                    Err(format!("Unknown table `{tbl}` in DESCRIBE"))
                } else {
                    Ok(())
                }
            }
        };
    }

    let parser_dialect = dialect.sqlparser_dialect();
    let mut probe = sqlparser::parser::Parser::new(parser_dialect)
        .try_with_sql(trimmed)
        .map_err(|e| format!("SQL syntax error: {e}"))?;
    while probe.consume_token(&sqlparser::tokenizer::Token::SemiColon) {}
    if probe.parse_keyword(sqlparser::keywords::Keyword::PRAGMA) {
        return Err("PRAGMA is not permitted; use SHOW TABLES or DESCRIBE".to_string());
    }

    let stmts = sqlparser::parser::Parser::parse_sql(parser_dialect, trimmed)
        .map_err(|e| format!("SQL syntax error: {e}"))?;
    if stmts.len() != 1 {
        return Err(format!(
            "Expected exactly 1 SQL statement, got {}",
            stmts.len()
        ));
    }

    if let sqlparser::ast::Statement::Insert(ins) = &stmts[0] {
        if crate::engine::insert_has_destructive_conflict_clause(ins) {
            return Err(
                "UPSERT / REPLACE / ON CONFLICT DO UPDATE is not permitted in portable DML"
                    .to_string(),
            );
        }
    }

    if schemas.is_empty() {
        return match &stmts[0] {
            sqlparser::ast::Statement::Query(_)
            | sqlparser::ast::Statement::Update { .. }
            | sqlparser::ast::Statement::Insert(_)
            | sqlparser::ast::Statement::Delete(_) => Ok(()),
            other => Err(format!(
                "Unsupported non-DML SQL statement: {other:?}"
            )),
        };
    }

    let empty_ctes = BTreeSet::new();
    match &stmts[0] {
        sqlparser::ast::Statement::Query(query) => {
            validate_query_ast(query, dialect, schemas, &empty_ctes)
        }
        sqlparser::ast::Statement::Update {
            table,
            assignments,
            selection,
            ..
        } => {
            let mut in_scope = Vec::new();
            let mut has_untracked = false;
            collect_and_validate_table_factor(
                &table.relation,
                dialect,
                schemas,
                &empty_ctes,
                &mut in_scope,
                &mut has_untracked,
            )?;
            let Some((_, target_sc)) = in_scope.first().map(|(_, sc)| ((), *sc)) else {
                return Ok(());
            };
            if assignments.is_empty() {
                return Err(format!(
                    "Empty SET assignment list in UPDATE for table `{}`",
                    target_sc.table_name
                ));
            }
            let valid_cols: BTreeSet<String> = target_sc
                .columns
                .iter()
                .map(|c| c.name.to_ascii_lowercase())
                .collect();
            let mut seen_set_cols = BTreeSet::new();
            for assign in assignments {
                let col_raw = match &assign.target {
                    sqlparser::ast::AssignmentTarget::ColumnName(obj_name) => {
                        ensure_object_name_not_unquoted_reserved(obj_name, dialect, "SET")?;
                        ast_object_name_leaf(obj_name).to_ascii_lowercase()
                    }
                    sqlparser::ast::AssignmentTarget::Tuple(objs) => {
                        for o in objs {
                            ensure_object_name_not_unquoted_reserved(o, dialect, "SET")?;
                        }
                        objs.first()
                            .map(|o| ast_object_name_leaf(o).to_ascii_lowercase())
                            .unwrap_or_default()
                    }
                };
                if !valid_cols.contains(&col_raw) {
                    return Err(format!(
                        "Hallucinated column `{col_raw}` in SET clause for table `{}` (valid: {:?})",
                        target_sc.table_name, valid_cols
                    ));
                }
                if !seen_set_cols.insert(col_raw.clone()) {
                    return Err(format!(
                        "Duplicate SET assignment to column `{col_raw}` in table `{}`",
                        target_sc.table_name
                    ));
                }
                validate_expr_subqueries(&assign.value, dialect, schemas, &empty_ctes, &in_scope)?;
                validate_expr_refs_only(&assign.value, dialect, &in_scope, None, "SET")?;
            }
            if let Some(sel) = selection {
                validate_expr_subqueries(sel, dialect, schemas, &empty_ctes, &in_scope)?;
                validate_expr_refs_only(sel, dialect, &in_scope, None, "WHERE")?;
            }
            Ok(())
        }
        sqlparser::ast::Statement::Insert(ins) => {
            ensure_object_name_not_unquoted_reserved(&ins.table_name, dialect, "INSERT INTO")?;
            let target_tbl = TableName::from_object_name_leaf(&ins.table_name, dialect);
            let Some(target_sc) = find_table_schema(schemas, &target_tbl, dialect) else {
                return Err(format!("Unknown table `{target_tbl}` in INSERT INTO"));
            };
            let valid_cols: BTreeSet<String> = target_sc
                .columns
                .iter()
                .map(|c| c.name.to_ascii_lowercase())
                .collect();
            let mut seen_insert_cols = BTreeSet::new();
            for col_ident in &ins.columns {
                ensure_ident_not_unquoted_reserved(col_ident, dialect, "INSERT INTO")?;
                let col_raw = col_ident.value.to_ascii_lowercase();
                if !valid_cols.contains(&col_raw) {
                    return Err(format!(
                        "Hallucinated column `{col_raw}` in INSERT INTO column list for table `{}` (valid: {:?})",
                        target_sc.table_name, valid_cols
                    ));
                }
                if !seen_insert_cols.insert(col_raw.clone()) {
                    return Err(format!(
                        "Duplicate column `{col_raw}` in INSERT INTO column list for table `{}`",
                        target_sc.table_name
                    ));
                }
            }
            if let Some(source) = &ins.source {
                validate_query_ast(source, dialect, schemas, &empty_ctes)?;
            }
            Ok(())
        }
        sqlparser::ast::Statement::Delete(del) => {
            let mut in_scope = Vec::new();
            let mut has_untracked = false;
            match &del.from {
                sqlparser::ast::FromTable::WithFromKeyword(list)
                | sqlparser::ast::FromTable::WithoutKeyword(list) => {
                    for twj in list {
                        collect_and_validate_table_factor(
                            &twj.relation,
                            dialect,
                            schemas,
                            &empty_ctes,
                            &mut in_scope,
                            &mut has_untracked,
                        )?;
                    }
                }
            }
            if let Some(sel) = &del.selection {
                validate_expr_subqueries(sel, dialect, schemas, &empty_ctes, &in_scope)?;
                validate_expr_refs_only(sel, dialect, &in_scope, None, "WHERE")?;
            }
            Ok(())
        }
        other => Err(format!(
            "Unsupported non-DML SQL statement: {other:?}"
        )),
    }
}

/// Validate a completed SQL statement against `schemas` (delegating to [`SqlDialectKind::Sqlite`]
/// for backwards-compatible single-argument callers while rejecting `PRAGMA` and DDL).
#[inline]
pub fn validate_completed_sql_against_schemas(
    sql: &str,
    schemas: &[TableSchema],
) -> Result<(), String> {
    validate_completed_sql_against_schemas_for_dialect(SqlDialectKind::Sqlite, sql, schemas)
}
