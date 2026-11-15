//! Expression-level `sqlparser::ast` walkers, reserved-keyword checks, and column-scope validators.

use std::collections::BTreeSet;
use std::ops::ControlFlow;

use portia_core::TableSchema;
use sqlparser::ast::{Visit, Visitor};

use crate::backend::SqlDialectKind;
use crate::TableName;

use super::lark_specialize::{is_portable_sql_reserved_keyword, is_sqlite_reserved_keyword};
use super::validate_query::validate_query_ast_with_outer_scope;

pub(super) fn ensure_ident_not_unquoted_reserved(
    ident: &sqlparser::ast::Ident,
    dialect: SqlDialectKind,
    ctx: &str,
) -> Result<(), String> {
    if ident.quote_style.is_none() {
        let is_reserved = match dialect {
            SqlDialectKind::Sqlite => is_sqlite_reserved_keyword(&ident.value),
            SqlDialectKind::Postgres | SqlDialectKind::MySql => {
                is_portable_sql_reserved_keyword(&ident.value)
            }
        };
        if is_reserved {
            return Err(format!(
                "Reserved SQL keyword `{}` must be quoted in {ctx}",
                ident.value
            ));
        }
    }
    Ok(())
}

pub(super) fn ensure_object_name_not_unquoted_reserved(
    name: &sqlparser::ast::ObjectName,
    dialect: SqlDialectKind,
    ctx: &str,
) -> Result<(), String> {
    for ident in &name.0 {
        ensure_ident_not_unquoted_reserved(ident, dialect, ctx)?;
    }
    Ok(())
}

pub(super) fn ast_object_name_leaf(name: &sqlparser::ast::ObjectName) -> String {
    name.0
        .last()
        .map(|ident| ident.value.clone())
        .unwrap_or_default()
}

pub(super) fn find_table_schema<'a>(
    schemas: &'a [TableSchema],
    target: &TableName,
    dialect: SqlDialectKind,
) -> Option<&'a TableSchema> {
    schemas
        .iter()
        .find(|sc| &TableName::for_dialect(sc.table_name.trim(), dialect) == target)
}

struct ShallowColumnRefVisitor<'a> {
    dialect: SqlDialectKind,
    clause_label: &'a str,
    nested_query_depth: usize,
    out: &'a mut Vec<(Option<TableName>, String)>,
}

impl Visitor for ShallowColumnRefVisitor<'_> {
    type Break = String;

    fn pre_visit_query(&mut self, _query: &sqlparser::ast::Query) -> ControlFlow<Self::Break> {
        self.nested_query_depth += 1;
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &sqlparser::ast::Query) -> ControlFlow<Self::Break> {
        self.nested_query_depth = self.nested_query_depth.saturating_sub(1);
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &sqlparser::ast::Expr) -> ControlFlow<Self::Break> {
        if self.nested_query_depth > 0 {
            return ControlFlow::Continue(());
        }
        match expr {
            sqlparser::ast::Expr::Identifier(ident) => {
                if let Err(e) =
                    ensure_ident_not_unquoted_reserved(ident, self.dialect, self.clause_label)
                {
                    return ControlFlow::Break(e);
                }
                self.out.push((None, ident.value.clone()));
            }
            sqlparser::ast::Expr::CompoundIdentifier(idents) => {
                for ident in idents {
                    if let Err(e) =
                        ensure_ident_not_unquoted_reserved(ident, self.dialect, self.clause_label)
                    {
                        return ControlFlow::Break(e);
                    }
                }
                if let Some(col_ident) = idents.last() {
                    let qual = (idents.len() >= 2)
                        .then(|| TableName::from_ast_ident(&idents[idents.len() - 2], self.dialect));
                    self.out.push((qual, col_ident.value.clone()));
                }
            }
            _ => {}
        }
        ControlFlow::Continue(())
    }
}

struct ImmediateSubqueryValidatorVisitor<'a, 'b> {
    dialect: SqlDialectKind,
    schemas: &'a [TableSchema],
    cte_names: &'b BTreeSet<TableName>,
    outer_scope: &'b [(TableName, &'a TableSchema)],
    nested_query_depth: usize,
}

impl Visitor for ImmediateSubqueryValidatorVisitor<'_, '_> {
    type Break = String;

    fn pre_visit_query(&mut self, query: &sqlparser::ast::Query) -> ControlFlow<Self::Break> {
        if self.nested_query_depth == 0 {
            if let Err(e) = validate_query_ast_with_outer_scope(
                query,
                self.dialect,
                self.schemas,
                self.cte_names,
                self.outer_scope,
            ) {
                return ControlFlow::Break(e);
            }
        }
        self.nested_query_depth += 1;
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &sqlparser::ast::Query) -> ControlFlow<Self::Break> {
        self.nested_query_depth = self.nested_query_depth.saturating_sub(1);
        ControlFlow::Continue(())
    }
}

fn collect_expr_column_refs(
    expr: &sqlparser::ast::Expr,
    dialect: SqlDialectKind,
    clause_label: &str,
    out: &mut Vec<(Option<TableName>, String)>,
) -> Result<(), String> {
    let mut visitor = ShallowColumnRefVisitor {
        dialect,
        clause_label,
        nested_query_depth: 0,
        out,
    };
    match expr.visit(&mut visitor) {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(err) => Err(err),
    }
}

pub(super) fn validate_expr_subqueries<'a>(
    expr: &sqlparser::ast::Expr,
    dialect: SqlDialectKind,
    schemas: &'a [TableSchema],
    cte_names: &BTreeSet<TableName>,
    outer_scope: &[(TableName, &'a TableSchema)],
) -> Result<(), String> {
    let mut visitor = ImmediateSubqueryValidatorVisitor {
        dialect,
        schemas,
        cte_names,
        outer_scope,
        nested_query_depth: 0,
    };
    match expr.visit(&mut visitor) {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(err) => Err(err),
    }
}

pub(super) fn validate_column_ref_in_scope(
    qual: Option<&TableName>,
    col_name: &str,
    in_scope: &[(TableName, &TableSchema)],
    clause_label: &str,
) -> Result<(), String> {
    if in_scope.is_empty() {
        return Err(format!(
            "Hallucinated or out-of-scope column `{col_name}` in {clause_label} clause without an in-scope FROM table"
        ));
    }
    let col_low = col_name.to_ascii_lowercase();
    if let Some(q) = qual {
        let Some((_, sc)) = in_scope.iter().find(|(scope_key, _)| scope_key == q) else {
            return Err(format!(
                "Unknown table or alias qualifier `{q}` for column `{col_name}` in {clause_label} clause"
            ));
        };
        let valid_cols: BTreeSet<String> = sc
            .columns
            .iter()
            .map(|c| c.name.to_ascii_lowercase())
            .collect();
        if !valid_cols.contains(&col_low) {
            return Err(format!(
                "Hallucinated column `{col_name}` in {clause_label} clause for table `{}` (valid: {:?})",
                sc.table_name, valid_cols
            ));
        }
        return Ok(());
    }

    let any_matches = in_scope.iter().any(|(_, sc)| {
        sc.columns
            .iter()
            .any(|c| c.name.eq_ignore_ascii_case(&col_low))
    });
    if !any_matches {
        let primary_sc = in_scope[0].1;
        let valid_cols: BTreeSet<String> = primary_sc
            .columns
            .iter()
            .map(|c| c.name.to_ascii_lowercase())
            .collect();
        return Err(format!(
            "Hallucinated column `{col_name}` in {clause_label} clause for table `{}` (valid: {:?})",
            primary_sc.table_name, valid_cols
        ));
    }
    Ok(())
}

pub(super) fn validate_expr_refs_only(
    expr: &sqlparser::ast::Expr,
    dialect: SqlDialectKind,
    scope: &[(TableName, &TableSchema)],
    select_aliases: Option<&BTreeSet<String>>,
    clause_label: &str,
) -> Result<(), String> {
    let mut refs = Vec::new();
    collect_expr_column_refs(expr, dialect, clause_label, &mut refs)?;
    for (qual, col) in refs {
        if qual.is_none() && select_aliases.is_some_and(|al| al.contains(&col.to_ascii_lowercase()))
        {
            continue;
        }
        validate_column_ref_in_scope(qual.as_ref(), &col, scope, clause_label)?;
    }
    Ok(())
}
