//! Expression-level single-pass column-scope validator and immediate subquery provenance binder.

use std::ops::ControlFlow;

use sqlparser::ast::{Expr, Function, FunctionArguments, ObjectName, Query, Visit, Visitor};

use crate::TableName;

use super::query_binder::{QueryBinder, QueryScopeAcc};
pub(super) use super::scope_cols::{
    ast_object_name_leaf_ident, ensure_ident_not_unquoted_reserved,
    ensure_object_name_not_unquoted_reserved, find_table_schema, is_ignored_sqlite_system_table,
    is_reserved_unquoted_for_dialect, normalize_column_ident, normalize_schema_column_name,
    schema_has_column_ident, validate_column_ref_in_scope, BoundRelationCols, ColScopeCheck,
    ScopeEnv,
};
use super::{QualifiedTableRef, SqlBindError};

struct SinglePassExprBinder<'a, 'b, 'c> {
    binder: &'c mut QueryBinder<'a>,
    clause_label: &'b str,
    col_check: Option<ColScopeCheck<'a, 'b>>,
    env: ScopeEnv<'a, 'b>,
    acc: &'c mut QueryScopeAcc,
    nested_query_depth: usize,
}

fn is_scalar_only_clause(clause_label: &str) -> bool {
    matches!(
        clause_label,
        "WHERE" | "GROUP BY" | "JOIN ON" | "SET" | "VALUES" | "RETURNING"
    )
}

fn is_disallowed_aggregate_or_window_in_scalar_clause(func: &Function) -> bool {
    if func.over.is_some() || func.filter.is_some() || !func.within_group.is_empty() {
        return true;
    }
    let (has_dup_treatment, arg_count) = match &func.args {
        FunctionArguments::None => (false, 0usize),
        FunctionArguments::Subquery(_) => (false, 1usize),
        FunctionArguments::List(list) => (list.duplicate_treatment.is_some(), list.args.len()),
    };
    if has_dup_treatment {
        return true;
    }
    let Some(leaf) = func.name.0.last() else {
        return false;
    };
    let upper = leaf.value.to_ascii_uppercase();
    match upper.as_str() {
        "COUNT" | "SUM" | "AVG" | "TOTAL" | "GROUP_CONCAT" | "STRING_AGG" | "ARRAY_AGG"
        | "JSON_GROUP_ARRAY" | "JSON_ARRAYAGG" | "BOOL_AND" | "BOOL_OR" | "EVERY" | "STDDEV"
        | "STDDEV_POP" | "STDDEV_SAMP" | "VARIANCE" | "VAR_POP" | "VAR_SAMP" => true,
        // SQLite 2+ argument MIN(a, b) / MAX(a, b) are row-wise scalar functions; <= 1 arg is aggregate.
        "MIN" | "MAX" => arg_count <= 1,
        _ => false,
    }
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
        if is_scalar_only_clause(self.clause_label) {
            if let Expr::Function(func) = expr {
                if is_disallowed_aggregate_or_window_in_scalar_clause(func) {
                    return ControlFlow::Break(SqlBindError::Schema(format!(
                        "Aggregate or window function `{}` is not permitted in {}",
                        func.name, self.clause_label
                    )));
                }
            }
        }
        let Some((scope, select_aliases)) = self.col_check else {
            return ControlFlow::Continue(());
        };
        let dialect = self.binder.dialect;
        match expr {
            Expr::Identifier(ident) => {
                if let Err(e) =
                    ensure_ident_not_unquoted_reserved(ident, dialect, self.clause_label)
                {
                    return ControlFlow::Break(e);
                }
                let norm = normalize_column_ident(ident, dialect);
                if select_aliases.is_some_and(|al| al.contains(&norm)) {
                    return ControlFlow::Continue(());
                }
                if let Err(e) =
                    validate_column_ref_in_scope(None, ident, dialect, scope, self.clause_label)
                {
                    return ControlFlow::Break(e);
                }
                self.acc.column_refs.extend(super::scope_cols::resolved_column(None, ident, dialect, scope));
            }
            Expr::CompoundIdentifier(idents) => {
                for ident in idents {
                    if let Err(e) =
                        ensure_ident_not_unquoted_reserved(ident, dialect, self.clause_label)
                    {
                        return ControlFlow::Break(e);
                    }
                }
                if let Some(col_ident) = idents.last() {
                    let qual = (idents.len() >= 2)
                        .then(|| TableName::from_ast_ident(&idents[idents.len() - 2], dialect));
                    if let Err(e) = validate_column_ref_in_scope(
                        qual.as_ref(),
                        col_ident,
                        dialect,
                        scope,
                        self.clause_label,
                    ) {
                        return ControlFlow::Break(e);
                    }
                    self.acc.column_refs.extend(super::scope_cols::resolved_column(qual.as_ref(), col_ident, dialect, scope));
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
            let qref =
                match QualifiedTableRef::from_object_name_for_read(relation, self.binder.dialect) {
                    Ok(q) => q,
                    Err(e) => return ControlFlow::Break(SqlBindError::ObjectName(e)),
                };
            let leaf = TableName::from_object_name_leaf(relation, self.binder.dialect);
            if !leaf.as_str().is_empty()
                && !is_ignored_sqlite_system_table(leaf.as_str(), self.binder.dialect)
            {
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
