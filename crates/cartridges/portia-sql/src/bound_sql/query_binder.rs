//! Single-pass `sqlparser::ast::Query` CTE lexical binder, `SetExpr` dispatcher, and
//! transitive base-table provenance closure (`bound_sql::query_binder`).

use std::collections::{BTreeMap, BTreeSet};

use crate::schema::TableSchema;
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
}

type InferredProj = (Option<BTreeSet<String>>, Option<usize>);
type ScopedQueryProj = (QueryScopeAcc, InferredProj);

impl<'a> QueryBinder<'a> {
    pub(super) fn new(dialect: SqlDialectKind, schemas: Option<&'a [TableSchema]>) -> Self {
        Self {
            dialect,
            schemas: schemas.filter(|s| !s.is_empty()),
            cte_defs: Vec::new(),
            cte_output_cols: Vec::new(),
        }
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
            SetExpr::Values(values) => {
                let col_chk = self.schemas.is_some().then_some((env.outer_scope, None));
                let first_len = values.rows.first().map(Vec::len);
                for (r_idx, row) in values.rows.iter().enumerate() {
                    if let Some(exp) = first_len {
                        if row.len() != exp {
                            return Err(SqlBindError::Schema(format!(
                                "VALUES row {r_idx} has {} expressions, expected {exp}",
                                row.len()
                            )));
                        }
                    }
                    for expr in row {
                        self.bind_expr(expr, "VALUES", col_chk, env, acc)?;
                    }
                }
                Ok((None, (None, first_len)))
            }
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
                let resolved = TableName::from_object_name_leaf(&obj, self.dialect);
                if tbl.schema_name.is_none() {
                    if let Some(&cte_id) = env.ctes.get(&resolved) {
                        acc.referenced_cte_ids.insert(cte_id);
                        acc.output_origins = self.cte_defs[cte_id].output_origins.clone();
                        return Ok((
                            None,
                            (self.cte_output_cols.get(cte_id).cloned().flatten(), None),
                        ));
                    }
                }
                if is_ignored_sqlite_system_table(resolved.as_str(), self.dialect) {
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
                Ok((None, (out_cols, None)))
            }
            SetExpr::Insert(_) | SetExpr::Update(_) => Err(SqlBindError::Schema(
                "Nested DML inside query expression is not permitted".to_string(),
            )),
        }
    }

    pub(super) fn bind_query_scoped(
        &mut self,
        query: &Query,
        outer_env: ScopeEnv<'a, '_>,
    ) -> Result<QueryScopeAcc, SqlBindError> {
        self.bind_query_scoped_with_proj(query, outer_env)
            .map(|(acc, _)| acc)
    }

    pub(super) fn bind_query_scoped_with_cols(
        &mut self,
        query: &Query,
        outer_env: ScopeEnv<'a, '_>,
    ) -> Result<(QueryScopeAcc, Option<BTreeSet<String>>), SqlBindError> {
        self.bind_query_scoped_with_proj(query, outer_env)
            .map(|(acc, (cols, _))| (acc, cols))
    }

    pub(super) fn bind_ctes(
        &mut self,
        with: Option<&sqlparser::ast::With>,
        outer_env: ScopeEnv<'a, '_>,
    ) -> Result<BTreeMap<TableName, usize>, SqlBindError> {
        let mut body_ctes = outer_env.ctes.clone();
        if let Some(with) = with {
            let base_id = self.cte_defs.len();
            let mut cte_meta = Vec::with_capacity(with.cte_tables.len());
            let mut local_names = BTreeSet::new();
            for (offset, cte) in with.cte_tables.iter().enumerate() {
                let name = TableName::from_ast_ident(&cte.alias.name, self.dialect);
                if !local_names.insert(name.clone()) {
                    return Err(SqlBindError::Schema(format!(
                        "Duplicate CTE name `{name}` in WITH list"
                    )));
                }
                if self.schemas.is_some() {
                    ensure_ident_not_unquoted_reserved(&cte.alias.name, self.dialect, "WITH CTE")?;
                    for col in &cte.alias.columns {
                        ensure_ident_not_unquoted_reserved(
                            col,
                            self.dialect,
                            "WITH CTE column alias",
                        )?;
                    }
                }
                let explicit_cols = (!cte.alias.columns.is_empty()).then(|| {
                    cte.alias
                        .columns
                        .iter()
                        .map(|c| normalize_column_ident(c, self.dialect))
                        .collect::<BTreeSet<String>>()
                });
                cte_meta.push((
                    base_id + offset,
                    name,
                    cte.query.as_ref(),
                    explicit_cols,
                    &cte.alias.columns,
                ));
            }
            self.cte_defs
                .resize_with(base_id + cte_meta.len(), QueryScopeAcc::default);
            self.cte_output_cols
                .resize_with(base_id + cte_meta.len(), || None);
            for (cte_id, _, _, explicit_cols, _) in &cte_meta {
                self.cte_output_cols[*cte_id] = explicit_cols.clone();
            }

            let mut all_scoped = outer_env.ctes.clone();
            for (cte_id, cte_name, _, _, _) in &cte_meta {
                all_scoped.insert(cte_name.clone(), *cte_id);
            }
            let mut prefix_scoped = outer_env.ctes.clone();
            let sibling_end = base_id + cte_meta.len();
            let mut pending = BTreeMap::new();
            for (cte_id, cte_name, cte_query, _, names) in cte_meta {
                let inner_ctes = match self.dialect {
                    SqlDialectKind::Sqlite => {
                        let mut env = all_scoped.clone();
                        if !with.recursive && env.get(&cte_name) == Some(&cte_id) {
                            if let Some(&outer_id) = outer_env.ctes.get(&cte_name) {
                                env.insert(cte_name.clone(), outer_id);
                            } else {
                                env.remove(&cte_name);
                            }
                        }
                        env
                    }
                    SqlDialectKind::Postgres | SqlDialectKind::MySql => {
                        let mut env = prefix_scoped.clone();
                        if with.recursive {
                            env.insert(cte_name.clone(), cte_id);
                        }
                        env
                    }
                };
                let cte_env = ScopeEnv {
                    ctes: &inner_ctes,
                    outer_scope: outer_env.outer_scope,
                };
                let nested_start = self.cte_defs.len();
                self.bind_cte_body(cte_id, cte_query, cte_env, names)?;
                if self.dialect == SqlDialectKind::Sqlite && self.schemas.is_some() {
                    let mut dependencies = BTreeSet::new();
                    let mut stack: Vec<_> = self.cte_defs[cte_id]
                        .referenced_cte_ids
                        .iter()
                        .copied()
                        .collect();
                    let mut visited = BTreeSet::new();
                    while let Some(id) = stack.pop() {
                        if id >= nested_start && visited.insert(id) {
                            stack.extend(&self.cte_defs[id].referenced_cte_ids);
                        } else if (base_id..sibling_end).contains(&id)
                            && (id > cte_id || pending.contains_key(&id))
                        {
                            dependencies.insert(id);
                        }
                    }
                    if !dependencies.is_empty() {
                        pending.insert(cte_id, (dependencies, inner_ctes));
                    }
                }
                prefix_scoped.insert(cte_name, cte_id);
            }
            while !pending.is_empty() {
                let ready = pending.iter().find_map(|(&id, (deps, _))| {
                    deps.iter().all(|dep| !pending.contains_key(dep)).then_some(id)
                });
                let Some((id, (_, scope))) = ready.and_then(|id| pending.remove_entry(&id)) else {
                    return Err(SqlBindError::Schema("Circular sibling CTE references".into()));
                };
                let cte = &with.cte_tables[id - base_id];
                self.bind_cte_body(id, &cte.query, ScopeEnv { ctes: &scope, ..outer_env }, &cte.alias.columns)?;
            }
            body_ctes = all_scoped;
        }

        Ok(body_ctes)
    }

    fn bind_cte_body(
        &mut self,
        id: usize,
        query: &Query,
        env: ScopeEnv<'a, '_>,
        names: &[Ident],
    ) -> Result<(), SqlBindError> {
        let (mut acc, inferred) = self.bind_query_scoped_with_cols(query, env)?;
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
        let body_ctes = self.bind_ctes(query.with.as_ref(), outer_env)?;
        let body_env = ScopeEnv {
            ctes: &body_ctes,
            outer_scope: outer_env.outer_scope,
        };
        let mut acc = QueryScopeAcc::default();
        let (select_scope, (out_cols, out_arity)) =
            self.bind_set_expr(&query.body, body_env, &mut acc)?;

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
        Ok((acc, (out_cols, out_arity)))
    }
}

/// Bind a parsed [`sqlparser::ast::Query`] in a single pass under `dialect` and optional `schemas`.
pub fn bind_query_ast(
    query: &Query,
    dialect: SqlDialectKind,
    schemas: Option<&[TableSchema]>,
) -> Result<BoundReadQuery, SqlBindError> {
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
