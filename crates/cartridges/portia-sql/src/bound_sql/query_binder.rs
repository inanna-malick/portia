//! Single-pass `sqlparser::ast::Query` CTE lexical binder, `SetExpr` dispatcher, and
//! transitive base-table provenance closure (`bound_sql::query_binder`).

use std::collections::{BTreeMap, BTreeSet};

use crate::schema::{ColumnSchema, TableSchema};
use sqlparser::ast::{Ident, ObjectName, Query, SetExpr};

use crate::backend::SqlDialectKind;
use crate::TableName;

use super::expr_binder::{
    ensure_ident_not_unquoted_reserved, find_table_schema, is_ignored_sqlite_system_table,
    is_reserved_unquoted_for_dialect, normalize_column_ident, normalize_schema_column_name,
    ScopeEnv,
};
use super::select_binder::SelectBoundScope;
use super::{BoundReadQuery, QualifiedTableRef, SqlBindError, SqlObjectNameError};

#[derive(Debug, Default, Clone)]
pub(super) struct QueryScopeAcc {
    pub(super) output_arity: Option<usize>,
    pub(super) output_origins: super::scope_cols::OutputOrigins,
    pub(super) column_refs: BTreeSet<(TableName, Option<String>)>,
    pub(super) direct_tables: BTreeSet<TableName>,
    pub(super) direct_qualified: BTreeSet<QualifiedTableRef>,
    pub(super) referenced_cte_ids: BTreeSet<usize>,
}

impl QueryScopeAcc {
    pub(super) fn merge(&mut self, other: Self) {
        self.column_refs.extend(other.column_refs);
        self.direct_tables.extend(other.direct_tables);
        self.direct_qualified.extend(other.direct_qualified);
        self.referenced_cte_ids.extend(other.referenced_cte_ids);
    }
}

pub(super) struct QueryBinder<'a> {
    pub(super) dialect: SqlDialectKind,
    pub(super) schemas: Option<&'a [TableSchema]>,
    pub(super) cte_defs: Vec<QueryScopeAcc>,
    pub(super) cte_output_cols: Vec<Option<BTreeSet<String>>>,
    pub(super) pending_cte_frames: Vec<BTreeSet<TableName>>,
}

type InferredProj = (Option<BTreeSet<String>>, Option<usize>);
type ScopedQueryProj = (QueryScopeAcc, InferredProj);

impl<'a> QueryBinder<'a> {
    pub(super) fn new(dialect: SqlDialectKind, schemas: Option<&'a [TableSchema]>) -> Self {
        Self {
            dialect,
            schemas,
            cte_defs: Vec::new(),
            cte_output_cols: Vec::new(),
            pending_cte_frames: Vec::new(),
        }
    }

    pub(super) fn is_pending_cte(&self, name: &TableName) -> bool {
        self.pending_cte_frames
            .iter()
            .any(|frame| frame.contains(name))
    }

    pub(super) fn finish_transitive(self, root_acc: QueryScopeAcc) -> BoundReadQuery {
        let mut column_refs = root_acc.column_refs;
        let mut referenced_tables = root_acc.direct_tables;
        let mut referenced_qualified_tables = root_acc.direct_qualified;
        let mut visited = BTreeSet::new();
        let mut stack: Vec<usize> = root_acc.referenced_cte_ids.into_iter().collect();
        while let Some(cte_id) = stack.pop() {
            if visited.insert(cte_id) {
                let def = &self.cte_defs[cte_id];
                column_refs.extend(def.column_refs.iter().cloned());
                referenced_tables.extend(def.direct_tables.iter().cloned());
                referenced_qualified_tables.extend(def.direct_qualified.iter().cloned());
                stack.extend(def.referenced_cte_ids.iter().copied());
            }
        }
        BoundReadQuery {
            projected_origins: root_acc.output_origins.into_iter().map(|(_, output)| output.origins).collect(),
            column_refs,
            referenced_tables,
            referenced_qualified_tables,
        }
    }

    fn bind_set_expr(
        &mut self,
        set_expr: &SetExpr,
        env: ScopeEnv<'a, '_>,
        acc: &mut QueryScopeAcc,
    ) -> Result<(Option<SelectBoundScope<'a>>, InferredProj), SqlBindError> {
        match set_expr {
            SetExpr::Select(select) => {
                let sel = self.bind_select(select, env, acc)?;
                let proj = (sel.output_columns.clone(), sel.output_arity);
                Ok((Some(sel), proj))
            }
            SetExpr::SetOperation { left, right, .. } => {
                let (_, (left_cols, left_arity)) = self.bind_set_expr(left, env, acc)?;
                let mut output_origins = std::mem::take(&mut acc.output_origins);
                let (_, (_, right_arity)) = self.bind_set_expr(right, env, acc)?;
                for ((_, origins), (_, other)) in output_origins.iter_mut().zip(&acc.output_origins)
                {
                    origins.origins.extend(other.origins.iter().cloned());
                    origins.result_type =
                        super::widen_non_null_types([origins.result_type, other.result_type]);
                }
                acc.output_origins = output_origins;
                if let (true, Some(l_n), Some(r_n)) =
                    (self.schemas.is_some(), left_arity, right_arity)
                {
                    if l_n != r_n {
                        return Err(SqlBindError::Schema(format!(
                            "Compound query arity mismatch: left projects {l_n} columns, right projects {r_n}"
                        )));
                    }
                }
                Ok((None, (left_cols, left_arity.or(right_arity))))
            }
            SetExpr::Query(sub) => {
                let (sub_acc, proj) = self.bind_query_scoped_with_proj(sub, env)?;
                acc.output_origins = sub_acc.output_origins.clone();
                acc.merge(sub_acc);
                Ok((None, proj))
            }
            SetExpr::Values(values) => Ok((None, (None, self.bind_values(values, env, acc, None)?))),
            SetExpr::Table(tbl) => {
                if let Some(sch) = &tbl.schema_name {
                    if is_reserved_unquoted_for_dialect(sch, self.dialect) {
                        return Err(SqlObjectNameError::UnquotedReservedKeyword(sch.clone()).into());
                    }
                }
                let Some(tbl_name) = &tbl.table_name else {
                    return Err(SqlBindError::Schema(
                        "Missing table name in TABLE query".to_string(),
                    ));
                };
                if is_reserved_unquoted_for_dialect(tbl_name, self.dialect) {
                    return Err(
                        SqlObjectNameError::UnquotedReservedKeyword(tbl_name.clone()).into(),
                    );
                }
                let obj = match &tbl.schema_name {
                    Some(sch) => {
                        ObjectName(vec![Ident::new(sch.clone()), Ident::new(tbl_name.clone())])
                    }
                    None => ObjectName(vec![Ident::new(tbl_name.clone())]),
                };
                let qref = QualifiedTableRef::from_object_name_for_read(&obj, self.dialect)?;
                super::scope_cols::check_identifier_widths(&obj.0, self.dialect, "TABLE")?;
                let resolved = TableName::from_object_name_leaf(&obj, self.dialect);
                if tbl.schema_name.is_none() {
                    if let Some(&cte_id) = env.ctes.get(&resolved) {
                        acc.referenced_cte_ids.insert(cte_id);
                        acc.output_origins = self.cte_defs[cte_id].output_origins.clone();
                        return Ok((
                            None,
                            (self.cte_output_cols.get(cte_id).cloned().flatten(), self.cte_defs[cte_id].output_arity),
                        ));
                    }
                    if self.schemas.is_some() && self.is_pending_cte(&resolved) {
                        return Err(SqlBindError::Schema(format!(
                            "Forward or non-recursive CTE reference `{resolved}` is not in scope"
                        )));
                    }
                }
                if self.schemas.is_none() && is_ignored_sqlite_system_table(resolved.as_str(), self.dialect) {
                    return Ok((None, (None, None)));
                }
                let mut out_cols = None;
                if let Some(sc_list) = self.schemas {
                    let Some(sc) = find_table_schema(sc_list, &resolved, self.dialect) else {
                        return Err(SqlBindError::Schema(format!(
                            "Unknown table `{tbl_name}` in TABLE query"
                        )));
                    };
                    acc.output_origins =
                        super::scope_cols::BoundRelationCols::Physical(sc).outputs(self.dialect);
                    out_cols = Some(
                        sc.columns
                            .iter()
                            .map(|c| normalize_schema_column_name(&c.name, self.dialect))
                            .collect(),
                    );
                }
                acc.direct_tables.insert(resolved);
                acc.direct_qualified.insert(qref);
                Ok((None, (out_cols, self.schemas.map(|_| acc.output_origins.len()))))
            }
            SetExpr::Insert(_) | SetExpr::Update(_) => Err(SqlBindError::Schema(
                "Nested DML inside query expression is not permitted".to_string(),
            )),
        }
    }

    fn bind_values(
        &mut self,
        values: &sqlparser::ast::Values,
        env: ScopeEnv<'a, '_>,
        acc: &mut QueryScopeAcc,
        targets: Option<&[&ColumnSchema]>,
    ) -> Result<Option<usize>, SqlBindError> {
        let first_len = values.rows.first().map(Vec::len);
        let check_cols = self.schemas.is_some().then_some((env.outer_scope, None));
        for (row_index, row) in values.rows.iter().enumerate() {
            if first_len.is_some_and(|width| row.len() != width) {
                return Err(SqlBindError::Schema(format!("VALUES row {row_index} has inconsistent column count")));
            }
            for (position, expr) in row.iter().enumerate() {
                if targets.is_some() && self.dialect != SqlDialectKind::Sqlite && super::dml_binder::is_default_value(expr) {
                    continue;
                }
                let source = self.bind_expr(expr, "VALUES", check_cols, env, acc)?;
                if let Some(target) = targets.and_then(|cols| cols.get(position)) {
                    super::dml_binder::check_insert_type(self.dialect, target, source)?;
                }
            }
        }
        Ok(first_len)
    }

    pub(super) fn bind_query_scoped(
        &mut self,
        query: &Query,
        outer_env: ScopeEnv<'a, '_>,
    ) -> Result<QueryScopeAcc, SqlBindError> {
        self.bind_query_scoped_with_proj(query, outer_env)
            .map(|(acc, _)| acc)
    }

    pub(super) fn bind_ctes(
        &mut self,
        with: Option<&sqlparser::ast::With>,
        outer_env: ScopeEnv<'a, '_>,
    ) -> Result<BTreeMap<TableName, usize>, SqlBindError> {
        let mut scope = outer_env.ctes.clone();
        let Some(with) = with else { return Ok(scope) };
        let base = self.cte_defs.len();
        let end = base + with.cte_tables.len();
        let mut names = Vec::with_capacity(with.cte_tables.len());
        let mut siblings = BTreeMap::new();
        for (offset, cte) in with.cte_tables.iter().enumerate() {
            let name = TableName::from_ast_ident(&cte.alias.name, self.dialect);
            if siblings.insert(name.clone(), base + offset).is_some() {
                return Err(SqlBindError::Schema(format!(
                    "Duplicate CTE name `{name}` in WITH list"
                )));
            }
            if let Some(schemas) = self.schemas {
                ensure_ident_not_unquoted_reserved(&cte.alias.name, self.dialect, "WITH CTE")?;
                if find_table_schema(schemas, &name, self.dialect).is_some() {
                    return Err(SqlBindError::Schema(format!(
                        "CTE `{name}` shadows physical table; rename the CTE to a distinct identifier"
                    )));
                }
                for column in &cte.alias.columns {
                    ensure_ident_not_unquoted_reserved(
                        column,
                        self.dialect,
                        "WITH CTE column alias",
                    )?;
                }
            } else {
                super::scope_cols::check_identifier_widths(
                    std::slice::from_ref(&cte.alias.name),
                    self.dialect,
                    "WITH CTE",
                )?;
                super::scope_cols::check_identifier_widths(
                    &cte.alias.columns,
                    self.dialect,
                    "WITH CTE column alias",
                )?;
            }
            names.push(name);
            self.cte_defs.push(QueryScopeAcc::default());
            self.cte_output_cols
                .push((!cte.alias.columns.is_empty()).then(|| {
                    cte.alias
                        .columns
                        .iter()
                        .map(|column| normalize_column_ident(column, self.dialect))
                        .collect()
                }));
        }
        if self.dialect != SqlDialectKind::Sqlite {
            if self.schemas.is_some() {
                self.pending_cte_frames
                    .push(names.iter().cloned().collect());
            }
            let bind_result = (|| {
                for (offset, cte) in with.cte_tables.iter().enumerate() {
                    let id = base + offset;
                    if with.recursive {
                        scope.insert(names[offset].clone(), id);
                        if let Some(frame) = self.pending_cte_frames.last_mut() {
                            frame.remove(&names[offset]);
                        }
                    }
                    self.bind_cte_body(
                        id,
                        &cte.query,
                        ScopeEnv {
                            ctes: &scope,
                            ..outer_env
                        },
                        &cte.alias.columns,
                    )?;
                    scope.insert(names[offset].clone(), id);
                    if let Some(frame) = self.pending_cte_frames.last_mut() {
                        frame.remove(&names[offset]);
                    }
                }
                Ok(scope)
            })();
            if self.schemas.is_some() {
                self.pending_cte_frames.pop();
            }
            return bind_result;
        }

        scope.extend(siblings);
        let env = ScopeEnv {
            ctes: &scope,
            ..outer_env
        };
        let schemas = self.schemas.take();
        let discovery = with
            .cte_tables
            .iter()
            .enumerate()
            .try_for_each(|(offset, cte)| {
                self.bind_cte_body(base + offset, &cte.query, env, &cte.alias.columns)
            });
        self.schemas = schemas;
        discovery?;
        let mut pending = BTreeMap::new();
        for (offset, name) in names.iter().enumerate() {
            let id = base + offset;
            let mut dependencies = BTreeSet::new();
            let mut visited = BTreeSet::new();
            let mut stack: Vec<_> = self.cte_defs[id]
                .referenced_cte_ids
                .iter()
                .copied()
                .collect();
            while let Some(dep) = stack.pop() {
                if !visited.insert(dep) {
                    continue;
                }
                if dep >= end {
                    stack.extend(&self.cte_defs[dep].referenced_cte_ids);
                } else if dep == id {
                    if !with.recursive {
                        return Err(SqlBindError::Schema(format!("Circular non-recursive CTE reference: {name} -> {name}; rename the CTE to avoid shadowing the table.")));
                    }
                } else if dep >= base {
                    dependencies.insert(dep - base);
                }
            }
            pending.insert(offset, dependencies);
        }
        if schemas.is_some() {
            self.cte_defs.truncate(end);
            self.cte_output_cols.truncate(end);
            for (offset, cte) in with.cte_tables.iter().enumerate() {
                self.cte_defs[base + offset] = QueryScopeAcc::default();
                if cte.alias.columns.is_empty() {
                    self.cte_output_cols[base + offset] = None;
                }
            }
        }
        while let Some((&first, _)) = pending.first_key_value() {
            let ready = pending.iter().find_map(|(&id, deps)| {
                deps.iter()
                    .all(|dep| !pending.contains_key(dep))
                    .then_some(id)
            });
            let Some(offset) = ready else {
                let mut path = Vec::new();
                let mut id = first;
                loop {
                    if let Some(start) = path.iter().position(|node| *node == id) {
                        path.push(id);
                        let cycle = path[start..]
                            .iter()
                            .map(|&node| names[node].as_str())
                            .collect::<Vec<_>>()
                            .join(" -> ");
                        return Err(SqlBindError::Schema(format!("Circular sibling CTE references: {cycle}; remove a dependency so each CTE can be resolved.")));
                    }
                    path.push(id);
                    id = *pending[&id]
                        .iter()
                        .find(|dep| pending.contains_key(dep))
                        .expect("each unresolved CTE depends on an unresolved sibling");
                }
            };
            pending.remove(&offset);
            if schemas.is_some() {
                let cte = &with.cte_tables[offset];
                self.bind_cte_body(base + offset, &cte.query, env, &cte.alias.columns)?;
            }
        }
        Ok(scope)
    }

    fn bind_cte_body(
        &mut self,
        id: usize,
        query: &Query,
        env: ScopeEnv<'a, '_>,
        names: &[Ident],
    ) -> Result<(), SqlBindError> {
        let (mut acc, (inferred, arity)) = self.bind_query_scoped_with_proj(query, env)?;
        super::select_binder::check_alias_arity(names, arity)?;
        for ((name, _), alias) in acc.output_origins.iter_mut().zip(names) {
            *name = normalize_column_ident(alias, self.dialect);
        }
        self.cte_defs[id] = acc;
        if names.is_empty() {
            self.cte_output_cols[id] = inferred;
        }
        Ok(())
    }

    pub(super) fn bind_query_scoped_with_proj(
        &mut self,
        query: &Query,
        outer_env: ScopeEnv<'a, '_>,
    ) -> Result<ScopedQueryProj, SqlBindError> {
        self.bind_query_with_targets(query, outer_env, None)
    }

    pub(super) fn bind_query_with_targets(
        &mut self,
        query: &Query,
        outer_env: ScopeEnv<'a, '_>,
        insert_targets: Option<&[&ColumnSchema]>,
    ) -> Result<ScopedQueryProj, SqlBindError> {
        let body_ctes = self.bind_ctes(query.with.as_ref(), outer_env)?;
        let body_env = ScopeEnv {
            ctes: &body_ctes,
            outer_scope: outer_env.outer_scope,
        };
        let mut acc = QueryScopeAcc::default();
        let (select_scope, (out_cols, out_arity)) = match (query.body.as_ref(), insert_targets) {
            (SetExpr::Values(values), Some(columns)) => (None, (None, self.bind_values(values, body_env, &mut acc, Some(columns))?)),
            _ => self.bind_set_expr(&query.body, body_env, &mut acc)?,
        };
        if let Some(columns) = insert_targets {
            for (index, (column, (_, output))) in columns.iter().zip(&acc.output_origins).enumerate() {
                // PostgreSQL uses the assignment target for an unadorned string literal
                // in INSERT ... SELECT, before resolving other SELECT outputs to text.
                if !select_scope.as_ref().is_some_and(|scope| scope.pg_assignment_literals.contains(&index)) {
                    super::dml_binder::check_insert_type(self.dialect, column, output.result_type)?;
                }
            }
        }

        if let Some(order_by) = &query.order_by {
            if let Some(sel) = &select_scope {
                let check_cols = self.schemas.is_some();
                let ob_env = ScopeEnv {
                    ctes: &body_ctes,
                    outer_scope: &sel.combined_scope,
                };
                for ob_expr in &order_by.exprs {
                    self.bind_expr(
                        &ob_expr.expr,
                        "ORDER BY",
                        check_cols.then_some((&sel.combined_scope, Some(&sel.select_aliases))),
                        ob_env,
                        &mut acc,
                    )?;
                }
                self.bind_aux(&order_by.interpolate, ob_env, &mut acc)?;
            } else if let (true, Some(cols)) = (self.schemas.is_some(), &out_cols) {
                for ob_expr in &order_by.exprs {
                    self.bind_expr(
                        &ob_expr.expr,
                        "ORDER BY",
                        Some((&[], Some(cols))),
                        body_env,
                        &mut acc,
                    )?;
                }
                self.bind_aux(&order_by.interpolate, body_env, &mut acc)?;
            } else {
                self.bind_aux(order_by, body_env, &mut acc)?;
            }
        }
        self.bind_aux(&query.limit, body_env, &mut acc)?;
        self.bind_aux(&query.limit_by, body_env, &mut acc)?;
        self.bind_aux(&query.offset, body_env, &mut acc)?;
        self.bind_aux(&query.fetch, body_env, &mut acc)?;
        self.bind_aux(&query.locks, body_env, &mut acc)?;
        self.bind_aux(&query.for_clause, body_env, &mut acc)?;
        self.bind_aux(&query.settings, body_env, &mut acc)?;
        self.bind_aux(&query.format_clause, body_env, &mut acc)?;
        acc.output_arity = out_arity;
        Ok((acc, (out_cols, out_arity)))
    }
}

/// Validate the structure of a parsed [`sqlparser::ast::Query`] and bind it under
/// `dialect` and optional `schemas`.
pub fn bind_query_ast(
    query: &Query,
    dialect: SqlDialectKind,
    schemas: Option<&[TableSchema]>,
) -> Result<BoundReadQuery, SqlBindError> {
    super::expr_binder::validate_read_bounds(query)?;
    let mut binder = QueryBinder::new(dialect, schemas);
    let empty_ctes = BTreeMap::new();
    let root_acc = binder.bind_query_scoped(
        query,
        ScopeEnv {
            ctes: &empty_ctes,
            outer_scope: &[],
        },
    )?;
    Ok(binder.finish_transitive(root_acc))
}
