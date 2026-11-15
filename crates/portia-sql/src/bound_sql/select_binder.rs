//! `SELECT`, `FROM`, and `JOIN` clause scope/alias/column binder (`bound_sql::select_binder`).

use std::collections::BTreeSet;

use portia_core::TableSchema;
use sqlparser::ast::{
    GroupByExpr, JoinConstraint, JoinOperator, Select, SelectItem, TableFactor, TableWithJoins,
};

use crate::TableName;

use super::expr_binder::{
    ensure_ident_not_unquoted_reserved, ensure_object_name_not_unquoted_reserved,
    find_table_schema, is_ignored_sqlite_system_table, validate_column_ref_in_scope, ScopeEnv,
};
use super::query_binder::{QueryBinder, QueryScopeAcc};
use super::{QualifiedTableRef, SqlBindError};

pub(super) struct SelectBoundScope<'a> {
    pub(super) combined_scope: Vec<(TableName, &'a TableSchema)>,
    pub(super) select_aliases: BTreeSet<String>,
    pub(super) has_untracked_source: bool,
}

impl<'a> QueryBinder<'a> {
    pub(super) fn bind_table_with_joins(
        &mut self,
        twj: &TableWithJoins,
        env: ScopeEnv<'a, '_>,
        in_scope: &mut Vec<(TableName, &'a TableSchema)>,
        has_untracked: &mut bool,
        acc: &mut QueryScopeAcc,
    ) -> Result<(), SqlBindError> {
        self.bind_table_factor(&twj.relation, env, in_scope, has_untracked, acc)?;
        for join in &twj.joins {
            self.bind_table_factor(&join.relation, env, in_scope, has_untracked, acc)?;
            let mut combined = in_scope.clone();
            combined.extend_from_slice(env.outer_scope);
            let sub_env = ScopeEnv {
                ctes: env.ctes,
                outer_scope: &combined,
            };
            let check_cols = self.schemas.is_some() && !*has_untracked;
            let constraint = match &join.join_operator {
                JoinOperator::Inner(c)
                | JoinOperator::LeftOuter(c)
                | JoinOperator::RightOuter(c)
                | JoinOperator::FullOuter(c)
                | JoinOperator::LeftSemi(c)
                | JoinOperator::RightSemi(c)
                | JoinOperator::LeftAnti(c)
                | JoinOperator::RightAnti(c) => Some(c),
                JoinOperator::AsOf {
                    match_condition,
                    constraint,
                } => {
                    self.bind_expr(
                        match_condition,
                        "JOIN ON",
                        check_cols.then_some((&combined, None)),
                        sub_env,
                        acc,
                    )?;
                    Some(constraint)
                }
                JoinOperator::CrossJoin | JoinOperator::CrossApply | JoinOperator::OuterApply => {
                    None
                }
            };
            match constraint {
                Some(JoinConstraint::On(on_expr)) => {
                    self.bind_expr(
                        on_expr,
                        "JOIN ON",
                        check_cols.then_some((&combined, None)),
                        sub_env,
                        acc,
                    )?;
                }
                Some(JoinConstraint::Using(idents)) if check_cols => {
                    for ident in idents {
                        ensure_ident_not_unquoted_reserved(ident, self.dialect, "JOIN USING")?;
                        validate_column_ref_in_scope(None, &ident.value, &combined, "JOIN USING")?;
                    }
                }
                Some(JoinConstraint::Using(_) | JoinConstraint::Natural | JoinConstraint::None)
                | None => {}
            }
        }
        Ok(())
    }

    pub(super) fn bind_table_factor(
        &mut self,
        tf: &TableFactor,
        env: ScopeEnv<'a, '_>,
        in_scope: &mut Vec<(TableName, &'a TableSchema)>,
        has_untracked: &mut bool,
        acc: &mut QueryScopeAcc,
    ) -> Result<(), SqlBindError> {
        match tf {
            TableFactor::Table {
                name,
                alias,
                args,
                with_hints,
                ..
            } => {
                let qref = QualifiedTableRef::from_object_name_for_read(name, self.dialect)?;
                let resolved_tbl = TableName::from_object_name_leaf(name, self.dialect);
                if let Some(a) = args {
                    self.bind_aux(a, env, acc)?;
                }
                self.bind_aux(with_hints, env, acc)?;

                if name.0.len() == 1 {
                    if let Some(&cte_id) = env.ctes.get(&resolved_tbl) {
                        acc.referenced_cte_ids.insert(cte_id);
                        *has_untracked = true;
                        return Ok(());
                    }
                }
                if is_ignored_sqlite_system_table(resolved_tbl.as_str(), self.dialect) {
                    *has_untracked = true;
                    return Ok(());
                }
                if !resolved_tbl.as_str().is_empty() {
                    acc.direct_tables.insert(resolved_tbl.clone());
                    acc.direct_qualified.insert(qref);
                }
                if let Some(sc_list) = self.schemas {
                    let Some(sc) = find_table_schema(sc_list, &resolved_tbl, self.dialect) else {
                        return Err(SqlBindError::Schema(format!(
                            "Unknown table `{resolved_tbl}`"
                        )));
                    };
                    let scope_key = match alias {
                        Some(a) => {
                            ensure_ident_not_unquoted_reserved(
                                &a.name,
                                self.dialect,
                                "table alias",
                            )?;
                            TableName::from_ast_ident(&a.name, self.dialect)
                        }
                        None => resolved_tbl,
                    };
                    in_scope.push((scope_key, sc));
                }
                Ok(())
            }
            TableFactor::Derived { subquery, .. } => {
                *has_untracked = true;
                let sub_acc = self.bind_query_scoped(subquery, env)?;
                acc.merge(sub_acc);
                Ok(())
            }
            TableFactor::NestedJoin {
                table_with_joins, ..
            } => self.bind_table_with_joins(table_with_joins, env, in_scope, has_untracked, acc),
            TableFactor::Pivot { table, .. }
            | TableFactor::Unpivot { table, .. }
            | TableFactor::MatchRecognize { table, .. } => {
                *has_untracked = true;
                self.bind_table_factor(table, env, in_scope, has_untracked, acc)
            }
            other_tf => {
                *has_untracked = true;
                self.bind_aux(other_tf, env, acc)
            }
        }
    }

    pub(super) fn bind_select(
        &mut self,
        select: &Select,
        env: ScopeEnv<'a, '_>,
        acc: &mut QueryScopeAcc,
    ) -> Result<SelectBoundScope<'a>, SqlBindError> {
        let mut in_scope = Vec::new();
        let mut has_untracked_source = false;
        for twj in &select.from {
            self.bind_table_with_joins(twj, env, &mut in_scope, &mut has_untracked_source, acc)?;
        }
        let mut combined_scope = in_scope;
        combined_scope.extend_from_slice(env.outer_scope);
        let sel_env = ScopeEnv {
            ctes: env.ctes,
            outer_scope: &combined_scope,
        };
        let check_cols = self.schemas.is_some() && !has_untracked_source;

        let mut select_aliases = BTreeSet::new();
        for item in &select.projection {
            match item {
                SelectItem::UnnamedExpr(expr) => {
                    self.bind_expr(
                        expr,
                        "SELECT",
                        check_cols.then_some((&combined_scope, None)),
                        sel_env,
                        acc,
                    )?;
                }
                SelectItem::ExprWithAlias { expr, alias } => {
                    select_aliases.insert(alias.value.to_ascii_lowercase());
                    self.bind_expr(
                        expr,
                        "SELECT",
                        check_cols.then_some((&combined_scope, None)),
                        sel_env,
                        acc,
                    )?;
                }
                SelectItem::QualifiedWildcard(obj_name, _) if check_cols => {
                    ensure_object_name_not_unquoted_reserved(obj_name, self.dialect, "SELECT")?;
                    let qual = TableName::from_object_name_leaf(obj_name, self.dialect);
                    if !combined_scope.iter().any(|(k, _)| k == &qual) {
                        return Err(SqlBindError::Schema(format!(
                            "Unknown table or alias `{qual}` in SELECT `{qual}.*`"
                        )));
                    }
                }
                SelectItem::Wildcard(_) if check_cols && combined_scope.is_empty() => {
                    return Err(SqlBindError::Schema(
                        "Wildcard `SELECT *` requires at least one FROM table".to_string(),
                    ));
                }
                SelectItem::QualifiedWildcard(_, _) | SelectItem::Wildcard(_) => {}
            }
        }
        if let Some(sel) = &select.selection {
            self.bind_expr(
                sel,
                "WHERE",
                check_cols.then_some((&combined_scope, None)),
                sel_env,
                acc,
            )?;
        }
        if let GroupByExpr::Expressions(group_exprs, _) = &select.group_by {
            for g_expr in group_exprs {
                self.bind_expr(
                    g_expr,
                    "GROUP BY",
                    check_cols.then_some((&combined_scope, Some(&select_aliases))),
                    sel_env,
                    acc,
                )?;
            }
        }
        if let Some(having) = &select.having {
            self.bind_expr(
                having,
                "HAVING",
                check_cols.then_some((&combined_scope, None)),
                sel_env,
                acc,
            )?;
        }
        self.bind_aux(&select.into, sel_env, acc)?;
        self.bind_aux(&select.lateral_views, sel_env, acc)?;
        self.bind_aux(&select.prewhere, sel_env, acc)?;
        self.bind_aux(&select.cluster_by, sel_env, acc)?;
        self.bind_aux(&select.distribute_by, sel_env, acc)?;
        self.bind_aux(&select.sort_by, sel_env, acc)?;
        self.bind_aux(&select.named_window, sel_env, acc)?;
        self.bind_aux(&select.qualify, sel_env, acc)?;

        Ok(SelectBoundScope {
            combined_scope,
            select_aliases,
            has_untracked_source,
        })
    }
}
