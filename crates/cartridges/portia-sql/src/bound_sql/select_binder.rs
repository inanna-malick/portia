//! `SELECT`, `FROM`, and `JOIN` clause scope/alias/column binder (`bound_sql::select_binder`).

use std::collections::{BTreeMap, BTreeSet};

use sqlparser::ast::{
    Expr, GroupByExpr, JoinConstraint, JoinOperator, Select, SelectItem, TableAlias, TableFactor,
    TableWithJoins,
};

use crate::TableName;

use super::expr_binder::{
    ensure_ident_not_unquoted_reserved, ensure_object_name_not_unquoted_reserved,
    find_table_schema, is_ignored_sqlite_system_table, normalize_column_ident,
    BoundRelationCols, ScopeEnv,
};
use super::query_binder::{QueryBinder, QueryScopeAcc};
use super::{QualifiedTableRef, SqlBindError};

use super::scope_cols::{check_identifier_widths, ColumnFrame};

const MAX_SELECT_JOINS: usize = 4;

fn count_table_with_joins_hops(twj: &TableWithJoins) -> usize {
    let nested_rel = match &twj.relation {
        TableFactor::NestedJoin {
            table_with_joins, ..
        } => count_table_with_joins_hops(table_with_joins),
        _ => 0,
    };
    nested_rel
        + twj.joins.len()
        + twj
            .joins
            .iter()
            .map(|join| match &join.relation {
                TableFactor::NestedJoin {
                    table_with_joins, ..
                } => count_table_with_joins_hops(table_with_joins),
                _ => 0,
            })
            .sum::<usize>()
}

pub(super) struct SelectBoundScope<'a> {
    pub(super) combined_scope: Vec<ColumnFrame<'a>>,
    pub(super) select_aliases: BTreeSet<String>,
    pub(super) output_columns: Option<BTreeSet<String>>,
    pub(super) output_arity: Option<usize>,
    /// Bare string literals whose PostgreSQL type can still be set by an INSERT target.
    pub(super) pg_assignment_literals: BTreeSet<usize>,
}

pub(super) fn check_alias_arity(names: &[sqlparser::ast::Ident], arity: Option<usize>) -> Result<(), SqlBindError> {
    if let Some(arity) = arity {
        if !names.is_empty() && names.len() != arity {
            return Err(SqlBindError::Schema(format!("Relation declares {} column aliases for {arity} output columns", names.len())));
        }
    }
    Ok(())
}

fn derived_columns(
    columns: Option<BTreeSet<String>>,
    arity: Option<usize>,
    mut origins: super::scope_cols::OutputOrigins,
    alias: &Option<TableAlias>,
    dialect: crate::SqlDialectKind,
) -> Result<BoundRelationCols<'static>, SqlBindError> {
    if let Some(alias) = alias {
        check_alias_arity(&alias.columns, arity)?;
        for ((name, _), id) in origins.iter_mut().zip(&alias.columns) {
            *name = normalize_column_ident(id, dialect);
        }
    }
    Ok(columns.map_or(BoundRelationCols::OpaqueDerived, |cols| {
        BoundRelationCols::DerivedCols(cols, origins, arity)
    }))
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
        } else {
            check_identifier_widths(std::slice::from_ref(&a.name), self.dialect, "table alias")?;
            check_identifier_widths(&a.columns, self.dialect, "derived column alias")?;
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
        in_scope: &mut ColumnFrame<'a>,
        acc: &mut QueryScopeAcc,
    ) -> Result<(), SqlBindError> {
        self.bind_from_item(twj, env, in_scope, acc, None)
    }

    fn bind_from_item(
        &mut self,
        twj: &TableWithJoins,
        env: ScopeEnv<'a, '_>,
        in_scope: &mut ColumnFrame<'a>,
        acc: &mut QueryScopeAcc,
        mut physical_occurrences: Option<&mut BTreeMap<TableName, usize>>,
    ) -> Result<(), SqlBindError> {
        let start = in_scope.relations.len();
        self.bind_table_factor(
            &twj.relation,
            env,
            in_scope,
            acc,
            physical_occurrences.as_deref_mut(),
        )?;
        for join in &twj.joins {
            let right_start = in_scope.relations.len();
            self.bind_table_factor(
                &join.relation,
                env,
                in_scope,
                acc,
                physical_occurrences.as_deref_mut(),
            )?;
            let mut combined = vec![in_scope.clone()];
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
                    acc.column_refs.extend(in_scope.merge_using(
                        idents,
                        start,
                        right_start,
                        self,
                    )?);
                }
                Some(JoinConstraint::Using(idents)) => {
                    check_identifier_widths(idents, self.dialect, "JOIN USING")?
                }
                Some(JoinConstraint::Natural | JoinConstraint::None) | None => {}
            }
        }
        Ok(())
    }

    fn bind_table_factor(
        &mut self,
        tf: &TableFactor,
        env: ScopeEnv<'a, '_>,
        in_scope: &mut ColumnFrame<'a>,
        acc: &mut QueryScopeAcc,
        physical_occurrences: Option<&mut BTreeMap<TableName, usize>>,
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
                check_identifier_widths(&name.0, dialect, "FROM")?;
                let resolved_tbl = TableName::from_object_name_leaf(name, self.dialect);
                if let Some(a) = args {
                    self.bind_aux(a, env, acc)?;
                }
                self.bind_aux(with_hints, env, acc)?;
                let (scope_key_opt, explicit_cols) =
                    self.resolve_alias_and_explicit_cols(alias, Some(resolved_tbl.clone()))?;
                let scope_key = scope_key_opt.unwrap_or_else(|| resolved_tbl.clone());

                in_scope.check_new_name(&scope_key)?;
                if name.0.len() == 1 {
                    if let Some(&cte_id) = env.ctes.get(&resolved_tbl) {
                        acc.referenced_cte_ids.insert(cte_id);
                        let rel_cols = derived_columns(
                            explicit_cols
                                .or_else(|| self.cte_output_cols.get(cte_id).cloned().flatten()),
                            self.cte_defs[cte_id].output_arity,
                            self.cte_defs[cte_id].output_origins.clone(),
                            alias,
                            dialect,
                        )?;
                        in_scope.relations.push((scope_key, rel_cols));
                        return Ok(());
                    }
                    if self.schemas.is_some() && self.is_pending_cte(&resolved_tbl) {
                        return Err(SqlBindError::Schema(format!(
                            "Forward or non-recursive CTE reference `{resolved_tbl}` is not in scope"
                        )));
                    }
                }
                if is_ignored_sqlite_system_table(resolved_tbl.as_str(), self.dialect) {
                    if self.schemas.is_some() {
                        return Err(SqlBindError::Schema(format!(
                            "SQLite system table `{resolved_tbl}` is not permitted; use SHOW TABLES or DESCRIBE"
                        )));
                    }
                    in_scope
                        .relations
                        .push((scope_key, BoundRelationCols::OpaqueDerived));
                    return Ok(());
                }
                if !resolved_tbl.as_str().is_empty() {
                    acc.direct_tables.insert(resolved_tbl.clone());
                    acc.direct_qualified.insert(qref);
                }
                if let Some(sc_list) = self.schemas {
                    // Only SELECT source frames bound against disclosed schemas carry this count.
                    // Both probed and unprobed physical tables count toward the self-join cap,
                    // while CTEs were handled above.
                    if let Some(occurrences) = physical_occurrences.filter(|_| args.is_none()) {
                        let count = occurrences.entry(resolved_tbl.clone()).or_default();
                        *count += 1;
                        if *count > 2 {
                            return Err(SqlBindError::Schema(format!(
                                "Table `{resolved_tbl}` is joined more than twice in a single SELECT scope (at most one self-join is permitted)"
                            )));
                        }
                    }
                    if let Some(sc) = find_table_schema(sc_list, &resolved_tbl, self.dialect) {
                        let physical = BoundRelationCols::Physical(sc);
                        let rel_cols = if explicit_cols.is_some() {
                            derived_columns(
                                explicit_cols,
                                Some(sc.columns.len()),
                                physical.outputs(dialect),
                                alias,
                                dialect,
                            )?
                        } else {
                            physical
                        };
                        in_scope.relations.push((scope_key, rel_cols));
                    } else {
                        let rel_cols = if explicit_cols.is_some() {
                            derived_columns(explicit_cols, None, Vec::new(), alias, dialect)?
                        } else {
                            BoundRelationCols::UnprobedPhysical(resolved_tbl)
                        };
                        in_scope.relations.push((scope_key, rel_cols));
                    }
                } else {
                    in_scope
                        .relations
                        .push((scope_key, BoundRelationCols::OpaqueDerived));
                }
                Ok(())
            }
            TableFactor::Derived {
                subquery, alias, ..
            } => {
                let (scope_key_opt, explicit_cols) =
                    self.resolve_alias_and_explicit_cols(alias, None)?;
                let key = scope_key_opt.unwrap_or_else(anon);
                in_scope.check_new_name(&key)?;
                let (sub_acc, (inferred_cols, arity)) = self.bind_query_scoped_with_proj(subquery, env)?;
                let rel_cols = derived_columns(
                    explicit_cols.or(inferred_cols),
                    arity,
                    sub_acc.output_origins.clone(),
                    alias,
                    dialect,
                )?;
                acc.merge(sub_acc);
                in_scope.relations.push((key, rel_cols));
                Ok(())
            }
            TableFactor::NestedJoin {
                table_with_joins, ..
            } => self.bind_from_item(table_with_joins, env, in_scope, acc, physical_occurrences),
            TableFactor::Pivot { table, alias, .. }
            | TableFactor::Unpivot { table, alias, .. }
            | TableFactor::MatchRecognize { table, alias, .. } => {
                let (scope_key_opt, _) = self.resolve_alias_and_explicit_cols(alias, None)?;
                self.bind_table_factor(table, env, in_scope, acc, physical_occurrences)?;
                in_scope.relations.push((
                    scope_key_opt.unwrap_or_else(anon),
                    BoundRelationCols::OpaqueDerived,
                ));
                Ok(())
            }
            other_tf => {
                self.bind_aux(other_tf, env, acc)?;
                in_scope
                    .relations
                    .push((anon(), BoundRelationCols::OpaqueDerived));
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
        let total_joins = select.from.len().saturating_sub(1)
            + select
                .from
                .iter()
                .map(count_table_with_joins_hops)
                .sum::<usize>();
        if total_joins > MAX_SELECT_JOINS {
            return Err(SqlBindError::Schema(format!(
                "A single SELECT scope permits at most {MAX_SELECT_JOINS} JOINs"
            )));
        }
        let mut in_scope = ColumnFrame::default();
        let mut physical_occurrences = BTreeMap::new();
        for twj in &select.from {
            self.bind_from_item(twj, env, &mut in_scope, acc, Some(&mut physical_occurrences))?;
        }
        let mut combined_scope = vec![in_scope];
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
        let mut pg_assignment_literals = BTreeSet::new();
        for item in &select.projection {
            match item {
                SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => {
                    let (qualifier, column) = if let Expr::Identifier(ident) = expr {
                        (None, Some(ident))
                    } else if let Expr::CompoundIdentifier(idents) = expr {
                        let qualifier = idents
                            .iter()
                            .rev()
                            .nth(1)
                            .map(|ident| TableName::from_ast_ident(ident, self.dialect));
                        (qualifier, idents.last())
                    } else {
                        (None, None)
                    };
                    let name = if let SelectItem::ExprWithAlias { alias, .. } = item {
                        normalize_column_ident(alias, self.dialect)
                    } else {
                        column.map_or_else(
                            || expr.to_string(),
                            |ident| normalize_column_ident(ident, self.dialect),
                        )
                    };
                    let origins = if let (Some(column), true) = (column, check_cols) {
                        self.resolve_column(
                            qualifier.as_ref(),
                            column,
                            &combined_scope,
                            "SELECT",
                        )?
                        .origins
                    } else {
                        BTreeSet::new()
                    };
                    let result_type = self.bind_expr(expr, "SELECT", col_chk, sel_env, acc)?;
                    let mut output_expr = expr;
                    while let Expr::Nested(inner) = output_expr {
                        output_expr = inner;
                    }
                    use sqlparser::ast::Value;
                    let result_type = if self.dialect == crate::SqlDialectKind::Postgres
                        && matches!(
                            output_expr,
                            Expr::Value(
                                Value::SingleQuotedString(_)
                                    | Value::EscapedStringLiteral(_)
                                    | Value::DollarQuotedString(_)
                            )
                        ) {
                        pg_assignment_literals.insert(output_origins.len());
                        super::ExprResultType::Known(crate::schema::CanonicalSqlType::Text)
                    } else {
                        result_type
                    };
                    output_origins.push((
                        name,
                        super::scope_cols::ColumnOutput {
                            origins,
                            result_type,
                        },
                    ));
                }
                SelectItem::Wildcard(_) => {
                    output_origins.extend(combined_scope[0].wildcard_outputs(self.dialect))
                }
                SelectItem::QualifiedWildcard(name, _) => {
                    let qualifier = TableName::from_object_name_leaf(name, self.dialect);
                    if let Some((_, rel)) = combined_scope[0]
                        .relations
                        .iter()
                        .find(|(alias, _)| *alias == qualifier)
                    {
                        output_origins.extend(rel.outputs(self.dialect));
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
                        _ => {}
                    }
                }
                SelectItem::ExprWithAlias { alias, .. } => {
                    out_arity = out_arity.and_then(|n| n.checked_add(1));
                    if check_cols {
                        ensure_ident_not_unquoted_reserved(alias, self.dialect, "SELECT alias")?;
                    } else {
                        check_identifier_widths(
                            std::slice::from_ref(alias),
                            self.dialect,
                            "SELECT alias",
                        )?;
                    }
                    let norm_alias = normalize_column_ident(alias, self.dialect);
                    select_aliases.insert(norm_alias.clone());
                    if let Some(cols) = &mut derived_out_cols {
                        cols.insert(norm_alias);
                    }
                }
                SelectItem::QualifiedWildcard(obj_name, _) => {
                    if check_cols {
                        ensure_object_name_not_unquoted_reserved(obj_name, self.dialect, "SELECT")?;
                        let qual = TableName::from_object_name_leaf(obj_name, self.dialect);
                        let Some((_, rel_cols)) =
                            combined_scope[0].relations.iter().find(|(k, _)| k == &qual)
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
                        check_identifier_widths(&obj_name.0, self.dialect, "SELECT")?;
                        derived_out_cols = None;
                        out_arity = None;
                    }
                }
                SelectItem::Wildcard(_) => {
                    if check_cols {
                        if combined_scope[0].relations.is_empty() {
                            return Err(SqlBindError::Schema(
                                "Wildcard `SELECT *` requires at least one FROM table".to_string(),
                            ));
                        }
                        for (index, (_, rel_cols)) in combined_scope[0].relations.iter().enumerate()
                        {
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
                            let hidden = rel_cols
                                .outputs(self.dialect)
                                .iter()
                                .filter(|(col, _)| !combined_scope[0].visible(col, index))
                                .count();
                            out_arity = out_arity.and_then(|arity| arity.checked_sub(hidden));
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
            output_columns: derived_out_cols,
            pg_assignment_literals,
            output_arity: out_arity.filter(|&n| n > 0),
        })
    }
}
