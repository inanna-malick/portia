//! Expression-level single-pass column-scope validator and immediate subquery provenance binder.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

use portia_core::TableSchema;
use sqlparser::ast::{Expr, Ident, ObjectName, Query, Visit, Visitor};

use crate::backend::SqlDialectKind;
use crate::grammar_trie::{is_portable_sql_reserved_keyword, is_sqlite_reserved_keyword};
use crate::TableName;

use super::query_binder::{QueryBinder, QueryScopeAcc};
use super::{QualifiedTableRef, SqlBindError};

#[derive(Clone, Copy)]
pub(super) struct ScopeEnv<'a, 'b> {
    pub(super) ctes: &'b BTreeMap<TableName, usize>,
    pub(super) outer_scope: &'b [(TableName, &'a TableSchema)],
}

pub(super) type ColScopeCheck<'a, 'b> = (
    &'b [(TableName, &'a TableSchema)],
    Option<&'b BTreeSet<String>>,
);

pub(super) fn is_reserved_unquoted_for_dialect(value: &str, dialect: SqlDialectKind) -> bool {
    match dialect {
        SqlDialectKind::Sqlite => is_sqlite_reserved_keyword(value),
        SqlDialectKind::Postgres | SqlDialectKind::MySql => is_portable_sql_reserved_keyword(value),
    }
}

pub(super) fn ensure_ident_not_unquoted_reserved(
    ident: &Ident,
    dialect: SqlDialectKind,
    ctx: &str,
) -> Result<(), SqlBindError> {
    if ident.quote_style.is_none() && is_reserved_unquoted_for_dialect(&ident.value, dialect) {
        return Err(SqlBindError::Schema(format!(
            "Reserved SQL keyword `{}` must be quoted in {ctx}",
            ident.value
        )));
    }
    Ok(())
}

pub(super) fn ensure_object_name_not_unquoted_reserved(
    name: &ObjectName,
    dialect: SqlDialectKind,
    ctx: &str,
) -> Result<(), SqlBindError> {
    for ident in &name.0 {
        ensure_ident_not_unquoted_reserved(ident, dialect, ctx)?;
    }
    Ok(())
}

pub(super) fn ast_object_name_leaf(name: &ObjectName) -> String {
    name.0.last().map(|i| i.value.clone()).unwrap_or_default()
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

pub(super) fn is_ignored_sqlite_system_table(name: &str, dialect: SqlDialectKind) -> bool {
    dialect == SqlDialectKind::Sqlite && name.to_ascii_lowercase().starts_with("sqlite_")
}

pub(super) fn validate_column_ref_in_scope(
    qual: Option<&TableName>,
    col_name: &str,
    in_scope: &[(TableName, &TableSchema)],
    clause_label: &str,
) -> Result<(), SqlBindError> {
    if in_scope.is_empty() {
        return Err(SqlBindError::Schema(format!(
            "Hallucinated or out-of-scope column `{col_name}` in {clause_label} clause without an in-scope FROM table"
        )));
    }
    let col_low = col_name.to_ascii_lowercase();
    if let Some(q) = qual {
        let Some((_, sc)) = in_scope.iter().find(|(scope_key, _)| scope_key == q) else {
            return Err(SqlBindError::Schema(format!(
                "Unknown table or alias qualifier `{q}` for column `{col_name}` in {clause_label} clause"
            )));
        };
        let valid_cols: BTreeSet<String> = sc.columns.iter().map(|c| c.name.to_ascii_lowercase()).collect();
        if !valid_cols.contains(&col_low) {
            return Err(SqlBindError::Schema(format!(
                "Hallucinated column `{col_name}` in {clause_label} clause for table `{}` (valid: {:?})",
                sc.table_name, valid_cols
            )));
        }
        return Ok(());
    }

    let any_matches = in_scope
        .iter()
        .any(|(_, sc)| sc.columns.iter().any(|c| c.name.eq_ignore_ascii_case(&col_low)));
    if !any_matches {
        let primary_sc = in_scope[0].1;
        let valid_cols: BTreeSet<String> = primary_sc
            .columns
            .iter()
            .map(|c| c.name.to_ascii_lowercase())
            .collect();
        return Err(SqlBindError::Schema(format!(
            "Hallucinated column `{col_name}` in {clause_label} clause for table `{}` (valid: {:?})",
            primary_sc.table_name, valid_cols
        )));
    }
    Ok(())
}

struct SinglePassExprBinder<'a, 'b, 'c> {
    binder: &'c mut QueryBinder<'a>,
    clause_label: &'b str,
    col_check: Option<ColScopeCheck<'a, 'b>>,
    env: ScopeEnv<'a, 'b>,
    acc: &'c mut QueryScopeAcc,
    nested_query_depth: usize,
}

impl Visitor for SinglePassExprBinder<'_, '_, '_> {
    type Break = SqlBindError;

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<Self::Break> {
        if self.nested_query_depth == 0 {
            match self.binder.bind_query_scoped(query, self.env) {
                Ok(sub_acc) => self.acc.merge(sub_acc),
                Err(err) => return ControlFlow::Break(err),
            }
        }
        self.nested_query_depth += 1;
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &Query) -> ControlFlow<Self::Break> {
        self.nested_query_depth = self.nested_query_depth.saturating_sub(1);
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &Expr) -> ControlFlow<Self::Break> {
        if self.nested_query_depth > 0 {
            return ControlFlow::Continue(());
        }
        let Some((scope, select_aliases)) = self.col_check else {
            return ControlFlow::Continue(());
        };
        match expr {
            Expr::Identifier(ident) => {
                if let Err(e) =
                    ensure_ident_not_unquoted_reserved(ident, self.binder.dialect, self.clause_label)
                {
                    return ControlFlow::Break(e);
                }
                if select_aliases.is_some_and(|al| al.contains(&ident.value.to_ascii_lowercase())) {
                    return ControlFlow::Continue(());
                }
                if let Err(e) = validate_column_ref_in_scope(None, &ident.value, scope, self.clause_label) {
                    return ControlFlow::Break(e);
                }
            }
            Expr::CompoundIdentifier(idents) => {
                for ident in idents {
                    if let Err(e) = ensure_ident_not_unquoted_reserved(
                        ident,
                        self.binder.dialect,
                        self.clause_label,
                    ) {
                        return ControlFlow::Break(e);
                    }
                }
                if let Some(col_ident) = idents.last() {
                    let qual = (idents.len() >= 2)
                        .then(|| TableName::from_ast_ident(&idents[idents.len() - 2], self.binder.dialect));
                    if let Err(e) =
                        validate_column_ref_in_scope(qual.as_ref(), &col_ident.value, scope, self.clause_label)
                    {
                        return ControlFlow::Break(e);
                    }
                }
            }
            _ => {}
        }
        ControlFlow::Continue(())
    }
}

struct AuxiliaryNodeBinder<'a, 'b, 'c> {
    binder: &'c mut QueryBinder<'a>,
    env: ScopeEnv<'a, 'b>,
    acc: &'c mut QueryScopeAcc,
    nested_query_depth: usize,
}

impl Visitor for AuxiliaryNodeBinder<'_, '_, '_> {
    type Break = SqlBindError;

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<Self::Break> {
        if self.nested_query_depth == 0 {
            match self.binder.bind_query_scoped(query, self.env) {
                Ok(sub_acc) => self.acc.merge(sub_acc),
                Err(err) => return ControlFlow::Break(err),
            }
        }
        self.nested_query_depth += 1;
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &Query) -> ControlFlow<Self::Break> {
        self.nested_query_depth = self.nested_query_depth.saturating_sub(1);
        ControlFlow::Continue(())
    }

    fn pre_visit_relation(&mut self, relation: &ObjectName) -> ControlFlow<Self::Break> {
        if self.nested_query_depth == 0 {
            let qref = match QualifiedTableRef::from_object_name_for_read(relation, self.binder.dialect) {
                Ok(q) => q,
                Err(e) => return ControlFlow::Break(SqlBindError::ObjectName(e)),
            };
            let leaf = TableName::from_object_name_leaf(relation, self.binder.dialect);
            if !leaf.as_str().is_empty() && !is_ignored_sqlite_system_table(leaf.as_str(), self.binder.dialect) {
                if relation.0.len() == 1 {
                    if let Some(&cte_id) = self.env.ctes.get(&leaf) {
                        self.acc.referenced_cte_ids.insert(cte_id);
                        return ControlFlow::Continue(());
                    }
                }
                self.acc.direct_tables.insert(leaf);
                self.acc.direct_qualified.insert(qref);
            }
        }
        ControlFlow::Continue(())
    }
}

impl<'a> QueryBinder<'a> {
    pub(super) fn bind_expr(
        &mut self,
        expr: &Expr,
        clause_label: &str,
        col_check: Option<ColScopeCheck<'a, '_>>,
        env: ScopeEnv<'a, '_>,
        acc: &mut QueryScopeAcc,
    ) -> Result<(), SqlBindError> {
        let mut v = SinglePassExprBinder {
            binder: self,
            clause_label,
            col_check,
            env,
            acc,
            nested_query_depth: 0,
        };
        match expr.visit(&mut v) {
            ControlFlow::Continue(()) => Ok(()),
            ControlFlow::Break(err) => Err(err),
        }
    }

    pub(super) fn bind_aux<V: Visit>(
        &mut self,
        node: &V,
        env: ScopeEnv<'a, '_>,
        acc: &mut QueryScopeAcc,
    ) -> Result<(), SqlBindError> {
        let mut v = AuxiliaryNodeBinder {
            binder: self,
            env,
            acc,
            nested_query_depth: 0,
        };
        match node.visit(&mut v) {
            ControlFlow::Continue(()) => Ok(()),
            ControlFlow::Break(err) => Err(err),
        }
    }
}
