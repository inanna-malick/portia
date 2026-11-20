//! `SELECT`, `FROM`, and `JOIN` clause scope/alias/column binder (`bound_sql::select_binder`).

use std::collections::BTreeSet;

use sqlparser::ast::{
    Expr, GroupByExpr, JoinConstraint, JoinOperator, Select, SelectItem, TableAlias, TableFactor,
    TableWithJoins,
};

use crate::TableName;

use super::expr_binder::{
    ensure_ident_not_unquoted_reserved, ensure_object_name_not_unquoted_reserved,
    find_table_schema, is_ignored_sqlite_system_table, normalize_column_ident,
    validate_column_ref_in_scope, BoundRelationCols, ScopeEnv,
};
use super::query_binder::{QueryBinder, QueryScopeAcc};
use super::{QualifiedTableRef, SqlBindError};

pub(super) struct SelectBoundScope<'a> {
    pub(super) combined_scope: Vec<(TableName, BoundRelationCols<'a>)>,
    pub(super) select_aliases: BTreeSet<String>,
    pub(super) output_columns: Option<BTreeSet<String>>,
    pub(super) output_arity: Option<usize>,
}

fn derived_columns(
    columns: Option<BTreeSet<String>>,
    mut origins: super::scope_cols::OutputOrigins,
    alias: &Option<TableAlias>,
    dialect: crate::SqlDialectKind,
) -> BoundRelationCols<'static> {
    if let Some(alias) = alias {
        for ((name, _), id) in origins.iter_mut().zip(&alias.columns) {
            *name = normalize_column_ident(id, dialect);
        }
    }
    columns.map_or(BoundRelationCols::OpaqueDerived, |cols| {
        BoundRelationCols::DerivedCols(cols, origins)
    })
}

impl<'a> QueryBinder<'a> {
    fn resolve_alias_and_explicit_cols(
        &self,
        alias: &Option<TableAlias>,
        fallback_name: Option<TableName>,
    ) -> Result<(Option<TableName>, Option<BTreeSet<String>>), SqlBindError> {
        let Some(a) = alias else {
            return Ok((fallback_name, None));
        };
        if self.schemas.is_some() {
            ensure_ident_not_unquoted_reserved(&a.name, self.dialect, "table alias")?;
            for col in &a.columns {
                ensure_ident_not_unquoted_reserved(col, self.dialect, "derived column alias")?;
            }
        }
        let explicit_cols = (!a.columns.is_empty()).then(|| {
            a.columns
                .iter()
                .map(|c| normalize_column_ident(c, self.dialect))
                .collect()
        });
        Ok((
            Some(TableName::from_ast_ident(&a.name, self.dialect)),
            explicit_cols,
        ))
    }

    pub(super) fn bind_table_with_joins(
        &mut self,
        twj: &TableWithJoins,
        env: ScopeEnv<'a, '_>,
        in_scope: &mut Vec<(TableName, BoundRelationCols<'a>)>,
        acc: &mut QueryScopeAcc,
    ) -> Result<(), SqlBindError> {
        self.bind_table_factor(&twj.relation, env, in_scope, acc)?;
        for join in &twj.joins {
            self.bind_table_factor(&join.relation, env, in_scope, acc)?;
            let mut combined = in_scope.clone();
            combined.extend_from_slice(env.outer_scope);
            let sub_env = ScopeEnv {
                ctes: env.ctes,
                outer_scope: &combined,
            };
            let check_cols = self.schemas.is_some();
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
                        for source in in_scope.iter() {
                            acc.column_refs.extend(super::scope_cols::resolved_column(
                                None,
                                ident,
                                self.dialect,
                                std::slice::from_ref(source),
                            ));
                        }
                        ensure_ident_not_unquoted_reserved(ident, self.dialect, "JOIN USING")?;
                        validate_column_ref_in_scope(
                            None,
                            ident,
                            self.dialect,
                            &combined,
                            "JOIN USING",
                        )?;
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
        in_scope: &mut Vec<(TableName, BoundRelationCols<'a>)>,
        acc: &mut QueryScopeAcc,
    ) -> Result<(), SqlBindError> {
        let dialect = self.dialect;
        let anon = move || TableName::for_dialect("", dialect);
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
                let (scope_key_opt, explicit_cols) =
                    self.resolve_alias_and_explicit_cols(alias, Some(resolved_tbl.clone()))?;
                let scope_key = scope_key_opt.unwrap_or_else(|| resolved_tbl.clone());

                if name.0.len() == 1 {
                    if let Some(&cte_id) = env.ctes.get(&resolved_tbl) {
                        acc.referenced_cte_ids.insert(cte_id);
                        let rel_cols = derived_columns(
                            explicit_cols
                                .or_else(|| self.cte_output_cols.get(cte_id).cloned().flatten()),
                            self.cte_defs[cte_id].output_origins.clone(),
                            alias,
                            dialect,
                        );
                        in_scope.push((scope_key, rel_cols));
                        return Ok(());
                    }
                }
                if is_ignored_sqlite_system_table(resolved_tbl.as_str(), self.dialect) {
                    in_scope.push((scope_key, BoundRelationCols::OpaqueDerived));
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
                    let physical = BoundRelationCols::Physical(sc);
                    let rel_cols = if explicit_cols.is_some() {
                        derived_columns(
                            explicit_cols,
                            physical.output_origins(dialect),
                            alias,
                            dialect,
                        )
                    } else {
                        physical
                    };
                    in_scope.push((scope_key, rel_cols));
                }
                Ok(())
            }
            TableFactor::Derived {
                subquery, alias, ..
            } => {
                let (scope_key_opt, explicit_cols) =
                    self.resolve_alias_and_explicit_cols(alias, None)?;
                let (sub_acc, inferred_cols) = self.bind_query_scoped_with_cols(subquery, env)?;
                let rel_cols = derived_columns(
                    explicit_cols.or(inferred_cols),
                    sub_acc.output_origins.clone(),
                    alias,
                    dialect,
                );
                acc.merge(sub_acc);
                in_scope.push((scope_key_opt.unwrap_or_else(anon), rel_cols));
                Ok(())
            }
            TableFactor::NestedJoin {
                table_with_joins, ..
            } => self.bind_table_with_joins(table_with_joins, env, in_scope, acc),
            TableFactor::Pivot { table, alias, .. }
            | TableFactor::Unpivot { table, alias, .. }
            | TableFactor::MatchRecognize { table, alias, .. } => {
                let (scope_key_opt, _) = self.resolve_alias_and_explicit_cols(alias, None)?;
                self.bind_table_factor(table, env, in_scope, acc)?;
                in_scope.push((
                    scope_key_opt.unwrap_or_else(anon),
                    BoundRelationCols::OpaqueDerived,
                ));
                Ok(())
            }
            other_tf => {
                self.bind_aux(other_tf, env, acc)?;
                in_scope.push((anon(), BoundRelationCols::OpaqueDerived));
                Ok(())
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
        let mut using_cols = BTreeSet::new();
        for twj in &select.from {
            self.bind_table_with_joins(twj, env, &mut in_scope, acc)?;
            for join in &twj.joins {
                let constraint = match &join.join_operator {
                    JoinOperator::Inner(c)
                    | JoinOperator::LeftOuter(c)
                    | JoinOperator::RightOuter(c)
                    | JoinOperator::FullOuter(c)
                    | JoinOperator::LeftSemi(c)
                    | JoinOperator::RightSemi(c)
                    | JoinOperator::LeftAnti(c)
                    | JoinOperator::RightAnti(c) => Some(c),
                    JoinOperator::AsOf { constraint, .. } => Some(constraint),
                    JoinOperator::CrossJoin
                    | JoinOperator::CrossApply
                    | JoinOperator::OuterApply => None,
                };
                if let Some(JoinConstraint::Using(idents)) = constraint {
                    for ident in idents {
                        using_cols.insert(normalize_column_ident(ident, self.dialect));
                    }
                }
            }
        }
        let local_from_len = in_scope.len();
        let mut combined_scope = in_scope;
        combined_scope.extend_from_slice(env.outer_scope);
        let sel_env = ScopeEnv {
            ctes: env.ctes,
            outer_scope: &combined_scope,
        };
        let check_cols = self.schemas.is_some();
        let col_chk = check_cols.then_some((&combined_scope[..], None));

        let mut select_aliases = BTreeSet::new();
        let mut derived_out_cols = Some(BTreeSet::new());
        let mut out_arity = Some(0usize);
        let mut output_origins = Vec::new();
        for item in &select.projection {
            match item {
                SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => {
                    let (qualifier, column) = match expr {
                        Expr::Identifier(id) => (None, Some(id)),
                        Expr::CompoundIdentifier(ids) if ids.len() >= 2 => (
                            Some(TableName::from_ast_ident(&ids[ids.len() - 2], self.dialect)),
                            ids.last(),
                        ),
                        _ => (None, None),
                    };
                    let name = match item {
                        SelectItem::ExprWithAlias { alias, .. } => {
                            normalize_column_ident(alias, self.dialect)
                        }
                        _ => column.map_or_else(
                            || expr.to_string(),
                            |c| normalize_column_ident(c, self.dialect),
                        ),
                    };
                    let origins = column.map_or_else(BTreeSet::new, |c| {
                        if qualifier.is_none()
                            && using_cols.contains(&normalize_column_ident(c, self.dialect))
                        {
                            combined_scope[..local_from_len]
                                .iter()
                                .flat_map(|src| {
                                    super::scope_cols::resolved_column(
                                        None,
                                        c,
                                        self.dialect,
                                        std::slice::from_ref(src),
                                    )
                                })
                                .collect()
                        } else {
                            super::scope_cols::resolved_column(
                                qualifier.as_ref(),
                                c,
                                self.dialect,
                                &combined_scope,
                            )
                        }
                    });
                    output_origins.push((name, origins));
                }
                SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(_, _) => {
                    let qualifier = match item {
                        SelectItem::QualifiedWildcard(name, _) => {
                            Some(TableName::from_object_name_leaf(name, self.dialect))
                        }
                        _ => None,
                    };
                    for (name, rel) in &combined_scope[..local_from_len] {
                        if qualifier.as_ref().is_none_or(|q| q == name) {
                            output_origins.extend(rel.output_origins(self.dialect));
                        }
                    }
                }
            }
            match item {
                SelectItem::UnnamedExpr(expr) => {
                    out_arity = out_arity.and_then(|n| n.checked_add(1));
                    match expr {
                        Expr::Identifier(ident) => {
                            if let Some(cols) = &mut derived_out_cols {
                                cols.insert(normalize_column_ident(ident, self.dialect));
                            }
                        }
                        Expr::CompoundIdentifier(idents) => {
                            if let (Some(cols), Some(last)) = (&mut derived_out_cols, idents.last())
                            {
                                cols.insert(normalize_column_ident(last, self.dialect));
                            }
                        }
                        _ => derived_out_cols = None,
                    }
                    self.bind_expr(expr, "SELECT", col_chk, sel_env, acc)?;
                }
                SelectItem::ExprWithAlias { expr, alias } => {
                    out_arity = out_arity.and_then(|n| n.checked_add(1));
                    if check_cols {
                        ensure_ident_not_unquoted_reserved(alias, self.dialect, "SELECT alias")?;
                    }
                    let norm_alias = normalize_column_ident(alias, self.dialect);
                    select_aliases.insert(norm_alias.clone());
                    if let Some(cols) = &mut derived_out_cols {
                        cols.insert(norm_alias);
                    }
                    self.bind_expr(expr, "SELECT", col_chk, sel_env, acc)?;
                }
                SelectItem::QualifiedWildcard(obj_name, _) => {
                    if check_cols {
                        ensure_object_name_not_unquoted_reserved(obj_name, self.dialect, "SELECT")?;
                        let qual = TableName::from_object_name_leaf(obj_name, self.dialect);
                        let Some((_, rel_cols)) = combined_scope[..local_from_len]
                            .iter()
                            .find(|(k, _)| k == &qual)
                        else {
                            return Err(SqlBindError::Schema(format!(
                                "Unknown table or alias `{qual}` in SELECT `{qual}.*`"
                            )));
                        };
                        if let Some(schema) = rel_cols.physical_schema() {
                            acc.column_refs.insert((
                                TableName::for_dialect(&schema.table_name, self.dialect),
                                None,
                            ));
                        }
                        rel_cols.append_known_cols_and_arity(
                            self.dialect,
                            &mut derived_out_cols,
                            &mut out_arity,
                        );
                    } else {
                        derived_out_cols = None;
                        out_arity = None;
                    }
                }
                SelectItem::Wildcard(_) => {
                    if check_cols {
                        if local_from_len == 0 {
                            return Err(SqlBindError::Schema(
                                "Wildcard `SELECT *` requires at least one FROM table".to_string(),
                            ));
                        }
                        for (_, rel_cols) in &combined_scope[..local_from_len] {
                            if let Some(schema) = rel_cols.physical_schema() {
                                acc.column_refs.insert((
                                    TableName::for_dialect(&schema.table_name, self.dialect),
                                    None,
                                ));
                            }
                            rel_cols.append_known_cols_and_arity(
                                self.dialect,
                                &mut derived_out_cols,
                                &mut out_arity,
                            );
                        }
                    } else {
                        derived_out_cols = None;
                        out_arity = None;
                    }
                }
            }
        }
        if let Some(sel) = &select.selection {
            self.bind_expr(sel, "WHERE", col_chk, sel_env, acc)?;
        }
        let alias_chk = check_cols.then_some((&combined_scope[..], Some(&select_aliases)));
        if let GroupByExpr::Expressions(group_exprs, _) = &select.group_by {
            for g_expr in group_exprs {
                self.bind_expr(g_expr, "GROUP BY", alias_chk, sel_env, acc)?;
            }
        }
        if let Some(having) = &select.having {
            self.bind_expr(having, "HAVING", col_chk, sel_env, acc)?;
        }
        for aux_ok in [
            self.bind_aux(&select.into, sel_env, acc),
            self.bind_aux(&select.lateral_views, sel_env, acc),
            self.bind_aux(&select.prewhere, sel_env, acc),
            self.bind_aux(&select.cluster_by, sel_env, acc),
            self.bind_aux(&select.distribute_by, sel_env, acc),
            self.bind_aux(&select.sort_by, sel_env, acc),
            self.bind_aux(&select.named_window, sel_env, acc),
            self.bind_aux(&select.qualify, sel_env, acc),
        ] {
            aux_ok?;
        }

        acc.output_origins = output_origins;
        Ok(SelectBoundScope {
            combined_scope,
            select_aliases,
            output_columns: derived_out_cols.filter(|c| !c.is_empty()),
            output_arity: out_arity.filter(|&n| n > 0),
        })
    }
}
