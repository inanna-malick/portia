//! Recursive `sqlparser` (`SQLiteDialect`) column-type inference and relation-dependency
//! extraction for SQLite `CREATE VIEW` projections whose `PRAGMA table_info` `ctype` is empty.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

use crate::bound_sql::{infer_result_type, widen_non_null_types, ExprResultType, UsingProjection};
use crate::schema::CanonicalSqlType;
use crate::schema::TableSchema;

#[derive(Debug, Clone)]
struct ScopedViewRelation {
    qualifier: Option<String>,
    columns: Vec<(String, ExprResultType)>,
}

#[derive(Default)]
struct ViewScope {
    relations: Vec<ScopedViewRelation>,
    using: UsingProjection,
}

impl ViewScope {
    fn wildcard(&self) -> Vec<(String, ExprResultType)> {
        self.using.expand(
            crate::SqlDialectKind::Sqlite,
            self.relations
                .iter()
                .map(|relation| relation.columns.clone()),
            |_, _| {},
        )
    }
}

fn lookup_sqlite_schema<'a>(
    known_schemas: &'a BTreeMap<String, TableSchema>,
    name: &str,
) -> Option<&'a TableSchema> {
    known_schemas.get(name).or_else(|| {
        known_schemas
            .values()
            .find(|s| s.table_name.eq_ignore_ascii_case(name))
    })
}

fn collect_expr_relations(
    expr: &sqlparser::ast::Expr,
    local_ctes: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    use sqlparser::ast::{visit_expressions, Expr};
    let _ = visit_expressions(expr, |sub| {
        if let Expr::Subquery(q)
        | Expr::InSubquery { subquery: q, .. }
        | Expr::Exists { subquery: q, .. } = sub
        {
            collect_query_relations(q, local_ctes, out);
        }
        ControlFlow::<()>::Continue(())
    });
}

fn collect_table_factor_relations(
    tf: &sqlparser::ast::TableFactor,
    local_ctes: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    use sqlparser::ast::TableFactor;
    match tf {
        TableFactor::Table { name, .. } => {
            if let Some(leaf) = name.0.last() {
                let lower = leaf.value.to_ascii_lowercase();
                if !(name.0.len() == 1 && local_ctes.contains(&lower)) {
                    out.insert(lower);
                }
            }
        }
        TableFactor::Derived { subquery, .. } => collect_query_relations(subquery, local_ctes, out),
        TableFactor::NestedJoin {
            table_with_joins, ..
        } => collect_twj_relations(table_with_joins, local_ctes, out),
        _ => {}
    }
}

fn constraint(operator: &sqlparser::ast::JoinOperator) -> Option<&sqlparser::ast::JoinConstraint> {
    use sqlparser::ast::JoinOperator;
    match operator {
        JoinOperator::Inner(constraint)
        | JoinOperator::LeftOuter(constraint)
        | JoinOperator::RightOuter(constraint)
        | JoinOperator::FullOuter(constraint)
        | JoinOperator::LeftSemi(constraint)
        | JoinOperator::RightSemi(constraint)
        | JoinOperator::LeftAnti(constraint)
        | JoinOperator::RightAnti(constraint)
        | JoinOperator::AsOf { constraint, .. } => Some(constraint),
        JoinOperator::CrossJoin | JoinOperator::CrossApply | JoinOperator::OuterApply => None,
    }
}

fn collect_twj_relations(
    twj: &sqlparser::ast::TableWithJoins,
    local_ctes: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    use sqlparser::ast::{JoinConstraint, JoinOperator};
    collect_table_factor_relations(&twj.relation, local_ctes, out);
    for join in &twj.joins {
        collect_table_factor_relations(&join.relation, local_ctes, out);
        if let JoinOperator::AsOf {
            match_condition, ..
        } = &join.join_operator
        {
            collect_expr_relations(match_condition, local_ctes, out);
        }
        if let Some(JoinConstraint::On(expr)) = constraint(&join.join_operator) {
            collect_expr_relations(expr, local_ctes, out);
        }
    }
}

fn collect_set_expr_relations(
    set_expr: &sqlparser::ast::SetExpr,
    local_ctes: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    use sqlparser::ast::{GroupByExpr, SelectItem, SetExpr};
    match set_expr {
        SetExpr::Select(sel) => {
            for twj in &sel.from {
                collect_twj_relations(twj, local_ctes, out);
            }
            for item in &sel.projection {
                if let SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } = item
                {
                    collect_expr_relations(e, local_ctes, out);
                }
            }
            if let Some(w) = &sel.selection {
                collect_expr_relations(w, local_ctes, out);
            }
            if let GroupByExpr::Expressions(exprs, _) = &sel.group_by {
                for e in exprs {
                    collect_expr_relations(e, local_ctes, out);
                }
            }
            if let Some(h) = &sel.having {
                collect_expr_relations(h, local_ctes, out);
            }
        }
        SetExpr::SetOperation { left, right, .. } => {
            collect_set_expr_relations(left, local_ctes, out);
            collect_set_expr_relations(right, local_ctes, out);
        }
        SetExpr::Query(sub) => collect_query_relations(sub, local_ctes, out),
        SetExpr::Values(vals) => {
            for row in &vals.rows {
                for e in row {
                    collect_expr_relations(e, local_ctes, out);
                }
            }
        }
        SetExpr::Table(tbl) => {
            if let Some(tname) = &tbl.table_name {
                let lower = tname.to_ascii_lowercase();
                if !(tbl.schema_name.is_none() && local_ctes.contains(&lower)) {
                    out.insert(lower);
                }
            }
        }
        _ => {}
    }
}

fn collect_query_relations(
    query: &sqlparser::ast::Query,
    outer_ctes: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    let mut local_ctes = outer_ctes.clone();
    if let Some(with) = &query.with {
        if with.recursive {
            for cte in &with.cte_tables {
                local_ctes.insert(cte.alias.name.value.to_ascii_lowercase());
            }
        }
        for cte in &with.cte_tables {
            collect_query_relations(&cte.query, &local_ctes, out);
            local_ctes.insert(cte.alias.name.value.to_ascii_lowercase());
        }
    }
    collect_set_expr_relations(&query.body, &local_ctes, out);
}

/// Extract lowercased non-CTE relation names referenced by a SQLite `CREATE VIEW` DDL statement.
#[must_use]
pub(super) fn extract_sqlite_view_referenced_relations(ddl: &str) -> BTreeSet<String> {
    let dialect = sqlparser::dialect::SQLiteDialect {};
    let Ok(stmts) = sqlparser::parser::Parser::parse_sql(&dialect, ddl) else {
        return BTreeSet::new();
    };
    let mut out = BTreeSet::new();
    for stmt in stmts {
        if let sqlparser::ast::Statement::CreateView { query, .. } = stmt {
            collect_query_relations(&query, &BTreeSet::new(), &mut out);
        }
    }
    out
}

fn apply_table_alias_renames(
    mut cols: Vec<(String, ExprResultType)>,
    alias: &Option<sqlparser::ast::TableAlias>,
) -> Vec<(String, ExprResultType)> {
    if let Some(a) = alias {
        for ((col_name, _), alias_ident) in cols.iter_mut().zip(&a.columns) {
            *col_name = alias_ident.value.clone();
        }
    }
    cols
}

fn bind_table_factor_scope(
    tf: &sqlparser::ast::TableFactor,
    local_ctes: &BTreeMap<String, Vec<(String, ExprResultType)>>,
    outer_scope: &[ScopedViewRelation],
    known_schemas: &BTreeMap<String, TableSchema>,
    out: &mut ViewScope,
) {
    use sqlparser::ast::TableFactor;
    match tf {
        TableFactor::Table { name, alias, .. } => {
            let Some(leaf) = name.0.last() else {
                return;
            };
            let leaf_lower = leaf.value.to_ascii_lowercase();
            let qualifier = Some(
                alias
                    .as_ref()
                    .map_or_else(|| leaf_lower.clone(), |a| a.name.value.to_ascii_lowercase()),
            );
            let base_cols = if name.0.len() == 1 {
                if let Some(cte_cols) = local_ctes.get(&leaf_lower) {
                    cte_cols.clone()
                } else if let Some(sc) = lookup_sqlite_schema(known_schemas, &leaf.value) {
                    sc.columns
                        .iter()
                        .map(|c| (c.name.clone(), ExprResultType::Known(c.col_type)))
                        .collect()
                } else {
                    Vec::new()
                }
            } else if let Some(sc) = lookup_sqlite_schema(known_schemas, &leaf.value) {
                sc.columns
                    .iter()
                    .map(|c| (c.name.clone(), ExprResultType::Known(c.col_type)))
                    .collect()
            } else {
                Vec::new()
            };
            out.relations.push(ScopedViewRelation {
                qualifier,
                columns: apply_table_alias_renames(base_cols, alias),
            });
        }
        TableFactor::Derived {
            subquery, alias, ..
        } => {
            let sub_cols = infer_query_projection(subquery, local_ctes, outer_scope, known_schemas)
                .unwrap_or_default();
            let qualifier = alias.as_ref().map(|a| a.name.value.to_ascii_lowercase());
            out.relations.push(ScopedViewRelation {
                qualifier,
                columns: apply_table_alias_renames(sub_cols, alias),
            });
        }
        TableFactor::NestedJoin {
            table_with_joins,
            alias,
        } => {
            if let Some(table_alias) = alias {
                let mut nested = ViewScope::default();
                bind_twj_scope(
                    table_with_joins,
                    local_ctes,
                    outer_scope,
                    known_schemas,
                    &mut nested,
                );
                out.relations.push(ScopedViewRelation {
                    qualifier: Some(table_alias.name.value.to_ascii_lowercase()),
                    columns: apply_table_alias_renames(nested.wildcard(), alias),
                });
            } else {
                bind_twj_scope(
                    table_with_joins,
                    local_ctes,
                    outer_scope,
                    known_schemas,
                    out,
                );
            }
        }
        TableFactor::TableFunction { .. }
        | TableFactor::Function { .. }
        | TableFactor::UNNEST { .. }
        | TableFactor::JsonTable { .. }
        | TableFactor::Pivot { .. }
        | TableFactor::Unpivot { .. }
        | TableFactor::MatchRecognize { .. } => out.relations.push(ScopedViewRelation {
            qualifier: None,
            columns: Vec::new(),
        }),
    }
}

fn bind_twj_scope(
    twj: &sqlparser::ast::TableWithJoins,
    local_ctes: &BTreeMap<String, Vec<(String, ExprResultType)>>,
    outer_scope: &[ScopedViewRelation],
    known_schemas: &BTreeMap<String, TableSchema>,
    out: &mut ViewScope,
) {
    let start = out.relations.len();
    bind_table_factor_scope(&twj.relation, local_ctes, outer_scope, known_schemas, out);
    for join in &twj.joins {
        let right_start = out.relations.len();
        bind_table_factor_scope(&join.relation, local_ctes, outer_scope, known_schemas, out);
        if let Some(sqlparser::ast::JoinConstraint::Using(keys)) = constraint(&join.join_operator) {
            for key in keys {
                let find = |mut range: std::ops::Range<usize>| {
                    range.find(|index| {
                        out.relations[*index]
                            .columns
                            .iter()
                            .any(|(name, _)| name.eq_ignore_ascii_case(&key.value))
                    })
                };
                if let (Some(left), Some(right)) = (
                    find(start..right_start),
                    find(right_start..out.relations.len()),
                ) {
                    out.using
                        .connect(key.value.to_ascii_lowercase(), left, right);
                }
            }
        }
    }
}

fn infer_expr_type(
    expr: &sqlparser::ast::Expr,
    local_ctes: &BTreeMap<String, Vec<(String, ExprResultType)>>,
    scope: &[ScopedViewRelation],
    known_schemas: &BTreeMap<String, TableSchema>,
) -> ExprResultType {
    infer_result_type(
        expr,
        crate::SqlDialectKind::Sqlite,
        &|idents| {
            let Some((column, prefix)) = idents.split_last() else {
                return ExprResultType::Unknown;
            };
            for relation in scope {
                if prefix.last().is_some_and(|qualifier| {
                    !relation
                        .qualifier
                        .as_ref()
                        .is_some_and(|name| name.eq_ignore_ascii_case(&qualifier.value))
                }) {
                    continue;
                }
                if let Some((_, ty)) = relation
                    .columns
                    .iter()
                    .find(|(name, _)| name.eq_ignore_ascii_case(&column.value))
                {
                    return *ty;
                }
            }
            if prefix.is_empty()
                && column.quote_style.is_none()
                && matches!(
                    column.value.to_ascii_lowercase().as_str(),
                    "rowid" | "oid" | "_rowid_"
                )
            {
                ExprResultType::Known(CanonicalSqlType::Integer)
            } else {
                ExprResultType::Unknown
            }
        },
        &|query| {
            infer_query_projection(query, local_ctes, scope, known_schemas)
                .and_then(|cols| cols.first().map(|(_, ty)| *ty))
                .unwrap_or(ExprResultType::Unknown)
        },
    )
}

fn infer_set_expr_projection(
    set_expr: &sqlparser::ast::SetExpr,
    local_ctes: &BTreeMap<String, Vec<(String, ExprResultType)>>,
    outer_scope: &[ScopedViewRelation],
    known_schemas: &BTreeMap<String, TableSchema>,
) -> Option<Vec<(String, ExprResultType)>> {
    use sqlparser::ast::{Expr, SelectItem, SetExpr};
    match set_expr {
        SetExpr::Select(sel) => {
            let mut from_scope = ViewScope::default();
            for twj in &sel.from {
                bind_twj_scope(twj, local_ctes, outer_scope, known_schemas, &mut from_scope);
            }
            let mut combined_scope = from_scope.relations.clone();
            combined_scope.extend_from_slice(outer_scope);

            let mut projected = Vec::with_capacity(sel.projection.len());
            for item in &sel.projection {
                match item {
                    SelectItem::Wildcard(_) => {
                        if from_scope.relations.is_empty()
                            || from_scope.relations.iter().any(|r| r.columns.is_empty())
                        {
                            return None;
                        }
                        projected.extend(from_scope.wildcard());
                    }
                    SelectItem::QualifiedWildcard(obj_name, _) => {
                        let qual = obj_name.0.last()?.value.to_ascii_lowercase();
                        let rel = from_scope
                            .relations
                            .iter()
                            .find(|r| r.qualifier.as_deref() == Some(qual.as_str()))?;
                        if rel.columns.is_empty() {
                            return None;
                        }
                        projected.extend(rel.columns.iter().cloned());
                    }
                    SelectItem::UnnamedExpr(expr) => {
                        let name = match expr {
                            Expr::Identifier(id) => id.value.clone(),
                            Expr::CompoundIdentifier(ids) => ids
                                .last()
                                .map_or_else(|| expr.to_string(), |i| i.value.clone()),
                            _ => expr.to_string(),
                        };
                        let ty = infer_expr_type(expr, local_ctes, &combined_scope, known_schemas);
                        projected.push((name, ty));
                    }
                    SelectItem::ExprWithAlias { expr, alias } => {
                        let ty = infer_expr_type(expr, local_ctes, &combined_scope, known_schemas);
                        projected.push((alias.value.clone(), ty));
                    }
                }
            }
            Some(projected)
        }
        SetExpr::SetOperation { left, right, .. } => {
            let left_cols = infer_set_expr_projection(left, local_ctes, outer_scope, known_schemas);
            let right_cols =
                infer_set_expr_projection(right, local_ctes, outer_scope, known_schemas);
            match (left_cols, right_cols) {
                (Some(l), Some(r)) if l.len() == r.len() => Some(
                    l.into_iter()
                        .zip(r)
                        .map(|((name_l, ty_l), (_, ty_r))| {
                            (name_l, widen_non_null_types([ty_l, ty_r]))
                        })
                        .collect(),
                ),
                (Some(l), _) => Some(l),
                (None, Some(r)) => Some(r),
                (None, None) => None,
            }
        }
        SetExpr::Query(sub) => infer_query_projection(sub, local_ctes, outer_scope, known_schemas),
        SetExpr::Values(values) => {
            let first = values.rows.first()?;
            let arity = first.len();
            let mut cols: Vec<Vec<ExprResultType>> = vec![Vec::new(); arity];
            for row in &values.rows {
                if row.len() != arity {
                    return None;
                }
                for (slot, expr) in cols.iter_mut().zip(row) {
                    slot.push(infer_expr_type(
                        expr,
                        local_ctes,
                        outer_scope,
                        known_schemas,
                    ));
                }
            }
            Some(
                cols.into_iter()
                    .enumerate()
                    .map(|(idx, tys)| (format!("column{}", idx + 1), widen_non_null_types(tys)))
                    .collect(),
            )
        }
        SetExpr::Table(tbl) => {
            let tname = tbl.table_name.as_deref()?;
            let lower = tname.to_ascii_lowercase();
            if tbl.schema_name.is_none() {
                if let Some(cte_cols) = local_ctes.get(&lower) {
                    return Some(cte_cols.clone());
                }
            }
            let sc = lookup_sqlite_schema(known_schemas, tname)?;
            Some(
                sc.columns
                    .iter()
                    .map(|c| (c.name.clone(), ExprResultType::Known(c.col_type)))
                    .collect(),
            )
        }
        _ => None,
    }
}

fn infer_query_projection(
    query: &sqlparser::ast::Query,
    outer_ctes: &BTreeMap<String, Vec<(String, ExprResultType)>>,
    outer_scope: &[ScopedViewRelation],
    known_schemas: &BTreeMap<String, TableSchema>,
) -> Option<Vec<(String, ExprResultType)>> {
    let mut local_ctes = outer_ctes.clone();
    if let Some(with) = &query.with {
        for _pass in 0..2 {
            for cte in &with.cte_tables {
                if let Some(cols) =
                    infer_query_projection(&cte.query, &local_ctes, outer_scope, known_schemas)
                {
                    let renamed = apply_table_alias_renames(cols, &Some(cte.alias.clone()));
                    local_ctes.insert(cte.alias.name.value.to_ascii_lowercase(), renamed);
                }
            }
        }
    }
    infer_set_expr_projection(&query.body, &local_ctes, outer_scope, known_schemas)
}

/// Infer [`CanonicalSqlType`] per output column position of a SQLite `CREATE VIEW` DDL statement
/// against `known_schemas` (used whenever `PRAGMA table_info(<view>)` reports an empty `ctype`).
#[must_use]
pub(super) fn infer_sqlite_view_column_types_from_ddl(
    ddl: &str,
    known_schemas: &BTreeMap<String, TableSchema>,
) -> Option<Vec<Option<CanonicalSqlType>>> {
    let dialect = sqlparser::dialect::SQLiteDialect {};
    let stmts = sqlparser::parser::Parser::parse_sql(&dialect, ddl).ok()?;
    for stmt in stmts {
        if let sqlparser::ast::Statement::CreateView { query, .. } = stmt {
            let projected = infer_query_projection(&query, &BTreeMap::new(), &[], known_schemas)?;
            return Some(
                projected
                    .into_iter()
                    .map(|(_, ty)| match ty {
                        ExprResultType::Known(c) => Some(c),
                        ExprResultType::NullLiteral | ExprResultType::Unknown => None,
                    })
                    .collect(),
            );
        }
    }
    None
}
