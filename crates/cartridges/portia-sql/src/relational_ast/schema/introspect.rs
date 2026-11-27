//! Multi-dialect [`RelationalSchemaGraph`] construction built directly atop
//! [`SqlxMultiDbBackend::discover_base_table_schemas`] (`0` duplicate `PRAGMA` queries),
//! paired with typed [`SqlPredicateAst`] `CHECK (...)` constraint import.

use std::collections::{BTreeMap, BTreeSet};

use crate::schema::TableSchema;

use crate::backend::{SqlDialectKind, SqlxMultiDbBackend};
use crate::engine::EngineError;
use crate::relational_ast::SqlPredicateAst;

use super::check_import::validate_check_predicate_against_table_schema;
use super::graph::{ForeignKeyEdge, RelationalSchemaGraph, SkippedCheckConstraintDiagnostic};

impl RelationalSchemaGraph {
    /// Construct a [`RelationalSchemaGraph`] from `db`'s canonical base-table discovery
    /// (`columns`, `foreign_keys`, nullability, and `CHECK` constraints), importing supported
    /// `CHECK (...)` expressions into [`SqlPredicateAst`] and recording any unimported clauses
    /// in `skipped_check_diagnostics`.
    pub fn inspect_from_connection(db: &SqlxMultiDbBackend) -> Result<Self, EngineError> {
        let discovered = db.discover_base_table_schemas()?;

        let mut nullable_columns: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut foreign_keys: Vec<ForeignKeyEdge> = Vec::new();
        for sc in &discovered {
            let null_set: BTreeSet<String> = sc
                .columns
                .iter()
                .filter(|c| c.nullable())
                .map(|c| c.name.clone())
                .collect();
            nullable_columns.insert(sc.table_name.clone(), null_set);
            for fk in &sc.foreign_keys {
                foreign_keys.push(ForeignKeyEdge::from(fk.clone()));
            }
        }
        foreign_keys.sort();
        foreign_keys.dedup();

        let mut check_constraints: BTreeMap<String, Vec<SqlPredicateAst>> = BTreeMap::new();
        let mut skipped_check_diagnostics: Vec<SkippedCheckConstraintDiagnostic> = Vec::new();

        if db.dialect() == SqlDialectKind::Sqlite {
            let ddl_by_table: BTreeMap<String, String> =
                db.sqlite_table_ddl_entries()?.into_iter().collect();
            for sc in &discovered {
                if let Some(ddl) = ddl_by_table.get(&sc.table_name) {
                    let imported = import_sqlite_table_checks(
                        sc,
                        ddl,
                        &mut skipped_check_diagnostics,
                    );
                    if !imported.is_empty() {
                        check_constraints.insert(sc.table_name.clone(), imported);
                    }
                }
            }
        } else {
            let parser_dialect = db.dialect().sqlparser_dialect();
            let empty_collations = BTreeSet::new();
            for sc in &discovered {
                let mut imported = Vec::new();
                for raw_expr_sql in &sc.check_constraints {
                    let parsed = sqlparser::parser::Parser::new(parser_dialect)
                        .try_with_sql(raw_expr_sql)
                        .map_err(|e| format!("CHECK expression lex error: {e}"))
                        .and_then(|mut p| {
                            p.parse_expr()
                                .map_err(|e| format!("CHECK expression parse error: {e}"))
                        })
                        .and_then(|expr| SqlPredicateAst::from_sqlparser_expr(&expr))
                        .and_then(|ast| {
                            validate_check_predicate_against_table_schema(
                                &ast,
                                sc,
                                &empty_collations,
                            )?;
                            Ok(ast)
                        });
                    match parsed {
                        Ok(ast) => imported.push(ast),
                        Err(reason) => skipped_check_diagnostics.push(
                            SkippedCheckConstraintDiagnostic {
                                table_name: sc.table_name.clone(),
                                constraint_name: None,
                                raw_expr_sql: raw_expr_sql.clone(),
                                reason,
                            },
                        ),
                    }
                }
                if !imported.is_empty() {
                    check_constraints.insert(sc.table_name.clone(), imported);
                }
            }
        }

        let mut graph = Self::new(discovered, foreign_keys, nullable_columns);
        graph.check_constraints = check_constraints;
        graph.skipped_check_diagnostics = skipped_check_diagnostics;
        Ok(graph)
    }
}

fn import_sqlite_table_checks(
    table_schema: &TableSchema,
    ddl: &str,
    skipped_out: &mut Vec<SkippedCheckConstraintDiagnostic>,
) -> Vec<SqlPredicateAst> {
    let dialect = sqlparser::dialect::SQLiteDialect {};
    let mut table_checks = Vec::new();
    match sqlparser::parser::Parser::parse_sql(&dialect, ddl) {
        Ok(stmts) => {
            for parsed_stmt in stmts {
                if let sqlparser::ast::Statement::CreateTable(create_tbl) = parsed_stmt {
                    let non_binary_collated_cols = collect_non_binary_collated_columns(&create_tbl);

                    for col_def in &create_tbl.columns {
                        for opt_def in &col_def.options {
                            if let sqlparser::ast::ColumnOption::Check(expr) = &opt_def.option {
                                match SqlPredicateAst::from_sqlparser_expr(expr).and_then(|ast| {
                                    validate_check_predicate_against_table_schema(
                                        &ast,
                                        table_schema,
                                        &non_binary_collated_cols,
                                    )?;
                                    Ok(ast)
                                }) {
                                    Ok(ast) => table_checks.push(ast),
                                    Err(reason) => {
                                        skipped_out.push(SkippedCheckConstraintDiagnostic {
                                            table_name: table_schema.table_name.clone(),
                                            constraint_name: opt_def
                                                .name
                                                .as_ref()
                                                .map(ToString::to_string)
                                                .or_else(|| Some(col_def.name.to_string())),
                                            raw_expr_sql: expr.to_string(),
                                            reason,
                                        })
                                    }
                                }
                            }
                        }
                    }

                    for tc in &create_tbl.constraints {
                        if let sqlparser::ast::TableConstraint::Check { name, expr, .. } = tc {
                            match SqlPredicateAst::from_sqlparser_expr(expr).and_then(|ast| {
                                validate_check_predicate_against_table_schema(
                                    &ast,
                                    table_schema,
                                    &non_binary_collated_cols,
                                )?;
                                Ok(ast)
                            }) {
                                Ok(ast) => table_checks.push(ast),
                                Err(reason) => {
                                    skipped_out.push(SkippedCheckConstraintDiagnostic {
                                        table_name: table_schema.table_name.clone(),
                                        constraint_name: name.as_ref().map(ToString::to_string),
                                        raw_expr_sql: expr.to_string(),
                                        reason,
                                    })
                                }
                            }
                        }
                    }
                }
            }
        }
        Err(err) => {
            if ddl.to_ascii_uppercase().contains("CHECK") {
                skipped_out.push(SkippedCheckConstraintDiagnostic {
                    table_name: table_schema.table_name.clone(),
                    constraint_name: None,
                    raw_expr_sql: ddl.to_string(),
                    reason: format!("DDL parse error: {err}"),
                });
            }
        }
    }
    table_checks
}

fn collect_non_binary_collated_columns(
    create_tbl: &sqlparser::ast::CreateTable,
) -> BTreeSet<String> {
    let mut non_binary_collated_cols = BTreeSet::new();
    for col_def in &create_tbl.columns {
        if let Some(coll) = col_def
            .collation
            .as_ref()
            .and_then(|o| o.0.last())
            .map(|i| i.value.as_str())
        {
            if !coll.eq_ignore_ascii_case("BINARY") {
                non_binary_collated_cols.insert(col_def.name.value.clone());
            }
        }
    }
    non_binary_collated_cols
}
