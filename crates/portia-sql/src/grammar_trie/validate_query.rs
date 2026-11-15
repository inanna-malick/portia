//! `SELECT` / `JOIN` / CTE / subquery `sqlparser::ast::Query` scope validation across
//! SQLite, PostgreSQL, and MySQL (`ANSI_QUOTES`).

use std::collections::BTreeSet;

use portia_core::TableSchema;

use crate::backend::SqlDialectKind;
use crate::TableName;

use super::validate_expr::{
    ensure_ident_not_unquoted_reserved, ensure_object_name_not_unquoted_reserved,
    find_table_schema, validate_column_ref_in_scope, validate_expr_refs_only,
    validate_expr_subqueries,
};

pub(super) fn collect_and_validate_table_factor<'a>(
    tf: &sqlparser::ast::TableFactor,
    dialect: SqlDialectKind,
    schemas: &'a [TableSchema],
    cte_names: &BTreeSet<TableName>,
    in_scope: &mut Vec<(TableName, &'a TableSchema)>,
    has_untracked_source: &mut bool,
) -> Result<(), String> {
    use sqlparser::ast::TableFactor;
    match tf {
        TableFactor::Table { name, alias, .. } => {
            ensure_object_name_not_unquoted_reserved(name, dialect, "table reference")?;
            let resolved_tbl = TableName::from_object_name_leaf(name, dialect);
            let is_sqlite_sys = dialect == SqlDialectKind::Sqlite
                && resolved_tbl.as_str().to_ascii_lowercase().starts_with("sqlite_");
            if (name.0.len() == 1 && cte_names.contains(&resolved_tbl)) || is_sqlite_sys {
                *has_untracked_source = true;
                return Ok(());
            }
            let Some(sc) = find_table_schema(schemas, &resolved_tbl, dialect) else {
                return Err(format!("Unknown table `{resolved_tbl}`"));
            };
            let scope_key = match alias {
                Some(a) => {
                    ensure_ident_not_unquoted_reserved(&a.name, dialect, "table alias")?;
                    TableName::from_ast_ident(&a.name, dialect)
                }
                None => resolved_tbl,
            };
            in_scope.push((scope_key, sc));
            Ok(())
        }
        TableFactor::Derived { subquery, .. } => {
            *has_untracked_source = true;
            validate_query_ast(subquery, dialect, schemas, cte_names)
        }
        TableFactor::NestedJoin {
            table_with_joins, ..
        } => {
            collect_and_validate_table_factor(
                &table_with_joins.relation,
                dialect,
                schemas,
                cte_names,
                in_scope,
                has_untracked_source,
            )?;
            for join in &table_with_joins.joins {
                collect_and_validate_table_factor(
                    &join.relation,
                    dialect,
                    schemas,
                    cte_names,
                    in_scope,
                    has_untracked_source,
                )?;
            }
            Ok(())
        }
        TableFactor::Pivot { table, .. }
        | TableFactor::Unpivot { table, .. }
        | TableFactor::MatchRecognize { table, .. } => {
            *has_untracked_source = true;
            collect_and_validate_table_factor(
                table,
                dialect,
                schemas,
                cte_names,
                in_scope,
                has_untracked_source,
            )
        }
        TableFactor::TableFunction { .. }
        | TableFactor::Function { .. }
        | TableFactor::UNNEST { .. }
        | TableFactor::JsonTable { .. } => {
            *has_untracked_source = true;
            Ok(())
        }
    }
}

fn validate_set_expr<'a>(
    set_expr: &sqlparser::ast::SetExpr,
    dialect: SqlDialectKind,
    schemas: &'a [TableSchema],
    cte_names: &BTreeSet<TableName>,
    outer_scope: &[(TableName, &'a TableSchema)],
) -> Result<(), String> {
    match set_expr {
        sqlparser::ast::SetExpr::Select(select) => {
            let mut in_scope: Vec<(TableName, &TableSchema)> = Vec::new();
            let mut has_untracked_source = false;
            for twj in &select.from {
                collect_and_validate_table_factor(
                    &twj.relation,
                    dialect,
                    schemas,
                    cte_names,
                    &mut in_scope,
                    &mut has_untracked_source,
                )?;
                for join in &twj.joins {
                    collect_and_validate_table_factor(
                        &join.relation,
                        dialect,
                        schemas,
                        cte_names,
                        &mut in_scope,
                        &mut has_untracked_source,
                    )?;
                    let mut combined_scope = in_scope.clone();
                    combined_scope.extend_from_slice(outer_scope);
                    if !has_untracked_source {
                        let constraint = match &join.join_operator {
                            sqlparser::ast::JoinOperator::Inner(c)
                            | sqlparser::ast::JoinOperator::LeftOuter(c)
                            | sqlparser::ast::JoinOperator::RightOuter(c)
                            | sqlparser::ast::JoinOperator::FullOuter(c)
                            | sqlparser::ast::JoinOperator::LeftSemi(c)
                            | sqlparser::ast::JoinOperator::RightSemi(c)
                            | sqlparser::ast::JoinOperator::LeftAnti(c)
                            | sqlparser::ast::JoinOperator::RightAnti(c) => Some(c),
                            sqlparser::ast::JoinOperator::AsOf { constraint, .. } => {
                                Some(constraint)
                            }
                            sqlparser::ast::JoinOperator::CrossJoin
                            | sqlparser::ast::JoinOperator::CrossApply
                            | sqlparser::ast::JoinOperator::OuterApply => None,
                        };
                        if let Some(sqlparser::ast::JoinConstraint::On(on_expr)) = constraint {
                            validate_expr_subqueries(
                                on_expr,
                                dialect,
                                schemas,
                                cte_names,
                                &combined_scope,
                            )?;
                            validate_expr_refs_only(
                                on_expr,
                                dialect,
                                &combined_scope,
                                None,
                                "JOIN ON",
                            )?;
                        } else if let Some(sqlparser::ast::JoinConstraint::Using(using_idents)) =
                            constraint
                        {
                            for ident in using_idents {
                                ensure_ident_not_unquoted_reserved(ident, dialect, "JOIN USING")?;
                                validate_column_ref_in_scope(
                                    None,
                                    &ident.value,
                                    &combined_scope,
                                    "JOIN USING",
                                )?;
                            }
                        }
                    }
                }
            }

            let mut combined_scope = in_scope.clone();
            combined_scope.extend_from_slice(outer_scope);

            for item in &select.projection {
                if let sqlparser::ast::SelectItem::UnnamedExpr(expr)
                | sqlparser::ast::SelectItem::ExprWithAlias { expr, .. } = item
                {
                    validate_expr_subqueries(expr, dialect, schemas, cte_names, &combined_scope)?;
                }
            }
            if let Some(sel) = &select.selection {
                validate_expr_subqueries(sel, dialect, schemas, cte_names, &combined_scope)?;
            }

            if !has_untracked_source {
                let mut select_aliases = BTreeSet::new();
                for item in &select.projection {
                    match item {
                        sqlparser::ast::SelectItem::UnnamedExpr(expr) => {
                            validate_expr_refs_only(
                                expr,
                                dialect,
                                &combined_scope,
                                None,
                                "SELECT",
                            )?;
                        }
                        sqlparser::ast::SelectItem::ExprWithAlias { expr, alias } => {
                            select_aliases.insert(alias.value.to_ascii_lowercase());
                            validate_expr_refs_only(
                                expr,
                                dialect,
                                &combined_scope,
                                None,
                                "SELECT",
                            )?;
                        }
                        sqlparser::ast::SelectItem::QualifiedWildcard(obj_name, _) => {
                            ensure_object_name_not_unquoted_reserved(obj_name, dialect, "SELECT")?;
                            let qual = TableName::from_object_name_leaf(obj_name, dialect);
                            if !combined_scope.iter().any(|(scope_key, _)| scope_key == &qual) {
                                return Err(format!(
                                    "Unknown table or alias `{qual}` in SELECT `{qual}.*`"
                                ));
                            }
                        }
                        sqlparser::ast::SelectItem::Wildcard(_) => {
                            if combined_scope.is_empty() {
                                return Err(
                                    "Wildcard `SELECT *` requires at least one FROM table"
                                        .to_string(),
                                );
                            }
                        }
                    }
                }
                if let Some(sel) = &select.selection {
                    validate_expr_refs_only(sel, dialect, &combined_scope, None, "WHERE")?;
                }
                if let sqlparser::ast::GroupByExpr::Expressions(group_exprs, _) = &select.group_by {
                    for g_expr in group_exprs {
                        validate_expr_subqueries(
                            g_expr,
                            dialect,
                            schemas,
                            cte_names,
                            &combined_scope,
                        )?;
                        validate_expr_refs_only(
                            g_expr,
                            dialect,
                            &combined_scope,
                            Some(&select_aliases),
                            "GROUP BY",
                        )?;
                    }
                }
                if let Some(having_expr) = &select.having {
                    validate_expr_subqueries(
                        having_expr,
                        dialect,
                        schemas,
                        cte_names,
                        &combined_scope,
                    )?;
                    validate_expr_refs_only(having_expr, dialect, &combined_scope, None, "HAVING")?;
                }
            }
            Ok(())
        }
        sqlparser::ast::SetExpr::SetOperation { left, right, .. } => {
            validate_set_expr(left, dialect, schemas, cte_names, outer_scope)?;
            validate_set_expr(right, dialect, schemas, cte_names, outer_scope)
        }
        sqlparser::ast::SetExpr::Query(subquery) => {
            validate_query_ast_with_outer_scope(subquery, dialect, schemas, cte_names, outer_scope)
        }
        sqlparser::ast::SetExpr::Values(values) => {
            for row in &values.rows {
                for expr in row {
                    validate_expr_subqueries(expr, dialect, schemas, cte_names, outer_scope)?;
                    validate_expr_refs_only(expr, dialect, outer_scope, None, "VALUES")?;
                }
            }
            Ok(())
        }
        sqlparser::ast::SetExpr::Table(tbl) => {
            if let Some(sch) = &tbl.schema_name {
                if crate::grammar_trie::is_portable_sql_reserved_keyword(sch) {
                    return Err(format!(
                        "Unquoted reserved SQL keyword `{sch}` in TABLE schema qualifier must be double-quoted"
                    ));
                }
            }
            let Some(tbl_name) = &tbl.table_name else {
                return Err("Missing table name in TABLE query".to_string());
            };
            if crate::grammar_trie::is_portable_sql_reserved_keyword(tbl_name) {
                return Err(format!(
                    "Unquoted reserved SQL keyword `{tbl_name}` in TABLE query must be double-quoted"
                ));
            }
            let ident = sqlparser::ast::Ident::new(tbl_name.clone());
            let resolved = TableName::from_ast_ident(&ident, dialect);
            let is_sqlite_sys = dialect == SqlDialectKind::Sqlite
                && resolved.as_str().to_ascii_lowercase().starts_with("sqlite_");
            if (tbl.schema_name.is_none() && cte_names.contains(&resolved)) || is_sqlite_sys {
                return Ok(());
            }
            if find_table_schema(schemas, &resolved, dialect).is_none() {
                return Err(format!("Unknown table `{tbl_name}` in TABLE query"));
            }
            Ok(())
        }
        sqlparser::ast::SetExpr::Insert(_) | sqlparser::ast::SetExpr::Update(_) => {
            Err("Nested DML inside query expression is not permitted".to_string())
        }
    }
}

pub(super) fn validate_query_ast_with_outer_scope<'a>(
    query: &sqlparser::ast::Query,
    dialect: SqlDialectKind,
    schemas: &'a [TableSchema],
    outer_ctes: &BTreeSet<TableName>,
    outer_scope: &[(TableName, &'a TableSchema)],
) -> Result<(), String> {
    let mut cte_names = outer_ctes.clone();
    if let Some(with) = &query.with {
        let resolved_keys: Vec<TableName> = with
            .cte_tables
            .iter()
            .map(|cte| {
                ensure_ident_not_unquoted_reserved(&cte.alias.name, dialect, "WITH CTE")?;
                Ok(TableName::from_ast_ident(&cte.alias.name, dialect))
            })
            .collect::<Result<_, String>>()?;
        for (idx, cte) in with.cte_tables.iter().enumerate() {
            let mut inner_ctes = outer_ctes.clone();
            match dialect {
                SqlDialectKind::Sqlite => {
                    for (j, k) in resolved_keys.iter().enumerate() {
                        if with.recursive || j != idx {
                            inner_ctes.insert(k.clone());
                        }
                    }
                }
                SqlDialectKind::Postgres | SqlDialectKind::MySql => {
                    let end = if with.recursive { idx + 1 } else { idx };
                    for k in &resolved_keys[..end] {
                        inner_ctes.insert(k.clone());
                    }
                }
            }
            validate_query_ast_with_outer_scope(
                &cte.query,
                dialect,
                schemas,
                &inner_ctes,
                outer_scope,
            )?;
        }
        for k in resolved_keys {
            cte_names.insert(k);
        }
    }
    validate_set_expr(query.body.as_ref(), dialect, schemas, &cte_names, outer_scope)?;
    if let Some(order_by) = &query.order_by {
        if let sqlparser::ast::SetExpr::Select(select) = query.body.as_ref() {
            let mut in_scope = Vec::new();
            let mut has_untracked_source = false;
            for twj in &select.from {
                collect_and_validate_table_factor(
                    &twj.relation,
                    dialect,
                    schemas,
                    &cte_names,
                    &mut in_scope,
                    &mut has_untracked_source,
                )?;
                for join in &twj.joins {
                    collect_and_validate_table_factor(
                        &join.relation,
                        dialect,
                        schemas,
                        &cte_names,
                        &mut in_scope,
                        &mut has_untracked_source,
                    )?;
                }
            }
            if !has_untracked_source {
                let mut combined_scope = in_scope;
                combined_scope.extend_from_slice(outer_scope);
                let mut select_aliases = BTreeSet::new();
                for item in &select.projection {
                    if let sqlparser::ast::SelectItem::ExprWithAlias { alias, .. } = item {
                        select_aliases.insert(alias.value.to_ascii_lowercase());
                    }
                }
                for ob_expr in &order_by.exprs {
                    validate_expr_subqueries(
                        &ob_expr.expr,
                        dialect,
                        schemas,
                        &cte_names,
                        &combined_scope,
                    )?;
                    validate_expr_refs_only(
                        &ob_expr.expr,
                        dialect,
                        &combined_scope,
                        Some(&select_aliases),
                        "ORDER BY",
                    )?;
                }
            }
        }
    }
    Ok(())
}

pub(super) fn validate_query_ast(
    query: &sqlparser::ast::Query,
    dialect: SqlDialectKind,
    schemas: &[TableSchema],
    outer_ctes: &BTreeSet<TableName>,
) -> Result<(), String> {
    validate_query_ast_with_outer_scope(query, dialect, schemas, outer_ctes, &[])
}
