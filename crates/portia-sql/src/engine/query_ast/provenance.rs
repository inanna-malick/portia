//! Stack-safe CTE and subquery base-table provenance coalgebra over [`sqlparser::ast::Query`].

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;
use std::rc::Rc;

use portia_core::hylo::{try_expand_and_collapse, PartiallyApplied, RoseFrame};
use sqlparser::ast::{Ident, ObjectName, Query, SetExpr, Visit, Visitor};

use crate::backend::SqlDialectKind;
use crate::grammar_trie::{is_portable_sql_reserved_keyword, is_sqlite_reserved_keyword};
use crate::TableName;

use super::{SqlAstError, SqlObjectNameError};

/// Distinguishes unqualified relation names (eligible for lexical CTE shadowing) from
/// schema-qualified `schema.table` relation references (always resolved against base tables).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum DirectRelationRef {
    Unqualified(TableName),
    SchemaQualified(TableName),
}

fn is_reserved_unquoted_for_dialect(value: &str, dialect: SqlDialectKind) -> bool {
    match dialect {
        SqlDialectKind::Sqlite => is_sqlite_reserved_keyword(value),
        SqlDialectKind::Postgres | SqlDialectKind::MySql => {
            is_portable_sql_reserved_keyword(value)
        }
    }
}

fn resolve_ident_for_provenance(ident: &Ident, dialect: SqlDialectKind) -> TableName {
    match dialect {
        SqlDialectKind::Sqlite => TableName::new(ident.value.to_lowercase()),
        SqlDialectKind::Postgres | SqlDialectKind::MySql => {
            TableName::from_ast_ident(ident, dialect)
        }
    }
}

fn is_ignored_system_table(name: &TableName, dialect: SqlDialectKind) -> bool {
    dialect == SqlDialectKind::Sqlite && name.as_str().to_ascii_lowercase().starts_with("sqlite_")
}

fn validated_table_leaf(name: &ObjectName, dialect: SqlDialectKind) -> Result<TableName, SqlAstError> {
    for ident in &name.0 {
        if ident.quote_style.is_none() && is_reserved_unquoted_for_dialect(&ident.value, dialect) {
            return Err(SqlAstError::InvalidReadSql(
                SqlObjectNameError::UnquotedReservedKeyword(ident.value.clone()).to_string(),
            ));
        }
    }
    Ok(match name.0.last() {
        Some(ident) => resolve_ident_for_provenance(ident, dialect),
        None => TableName::for_dialect(String::new(), dialect),
    })
}

struct AstRelationValidator {
    dialect: SqlDialectKind,
}

impl Visitor for AstRelationValidator {
    type Break = SqlAstError;

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<Self::Break> {
        let mut sink = BTreeSet::new();
        if let Err(e) = collect_set_expr_table_shorthand(&query.body, self.dialect, &mut sink) {
            return ControlFlow::Break(e);
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_relation(&mut self, relation: &ObjectName) -> ControlFlow<Self::Break> {
        match validated_table_leaf(relation, self.dialect) {
            Ok(_) => ControlFlow::Continue(()),
            Err(err) => ControlFlow::Break(err),
        }
    }
}

struct CteDef {
    query: Query,
    lexical_env: Rc<BTreeMap<TableName, usize>>,
}

#[derive(Clone)]
struct QueryScopeSeed {
    dialect: SqlDialectKind,
    query: Query,
    ctes_in_scope: Rc<BTreeMap<TableName, usize>>,
    registry: Rc<RefCell<Vec<CteDef>>>,
    expanded: Rc<RefCell<BTreeSet<usize>>>,
}

struct DirectQueryScopeVisitor {
    dialect: SqlDialectKind,
    nested_query_depth: usize,
    direct_refs: BTreeSet<DirectRelationRef>,
    child_queries: Vec<Query>,
}

impl DirectQueryScopeVisitor {
    fn new(dialect: SqlDialectKind) -> Self {
        Self {
            dialect,
            nested_query_depth: 0,
            direct_refs: BTreeSet::new(),
            child_queries: Vec::new(),
        }
    }
}

impl Visitor for DirectQueryScopeVisitor {
    type Break = SqlAstError;

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<Self::Break> {
        if self.nested_query_depth == 0 {
            self.child_queries.push(query.clone());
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
            match validated_table_leaf(relation, self.dialect) {
                Ok(leaf)
                    if !leaf.as_str().is_empty()
                        && !is_ignored_system_table(&leaf, self.dialect) =>
                {
                    let entry = if relation.0.len() == 1 {
                        DirectRelationRef::Unqualified(leaf)
                    } else {
                        DirectRelationRef::SchemaQualified(leaf)
                    };
                    self.direct_refs.insert(entry);
                }
                Ok(_) => {}
                Err(err) => return ControlFlow::Break(err),
            }
        }
        ControlFlow::Continue(())
    }
}

fn collect_set_expr_table_shorthand(
    set_expr: &SetExpr,
    dialect: SqlDialectKind,
    out: &mut BTreeSet<DirectRelationRef>,
) -> Result<(), SqlAstError> {
    match set_expr {
        SetExpr::Table(tbl) => {
            if let Some(sch) = &tbl.schema_name {
                if is_reserved_unquoted_for_dialect(sch, dialect) {
                    return Err(SqlAstError::InvalidReadSql(
                        SqlObjectNameError::UnquotedReservedKeyword(sch.clone()).to_string(),
                    ));
                }
            }
            if let Some(raw_name) = &tbl.table_name {
                if is_reserved_unquoted_for_dialect(raw_name, dialect) {
                    return Err(SqlAstError::InvalidReadSql(
                        SqlObjectNameError::UnquotedReservedKeyword(raw_name.clone()).to_string(),
                    ));
                }
                let ident = Ident::new(raw_name.clone());
                let resolved = resolve_ident_for_provenance(&ident, dialect);
                if !resolved.as_str().is_empty() && !is_ignored_system_table(&resolved, dialect) {
                    let entry = if tbl.schema_name.is_none() {
                        DirectRelationRef::Unqualified(resolved)
                    } else {
                        DirectRelationRef::SchemaQualified(resolved)
                    };
                    out.insert(entry);
                }
            }
            Ok(())
        }
        SetExpr::SetOperation { left, right, .. } => {
            collect_set_expr_table_shorthand(left, dialect, out)?;
            collect_set_expr_table_shorthand(right, dialect, out)
        }
        SetExpr::Select(_)
        | SetExpr::Query(_)
        | SetExpr::Values(_)
        | SetExpr::Insert(_)
        | SetExpr::Update(_) => Ok(()),
    }
}

fn expand_query_scope(
    seed: QueryScopeSeed,
) -> Result<RoseFrame<BTreeSet<TableName>, QueryScopeSeed>, SqlAstError> {
    let dialect = seed.dialect;
    let Query {
        with,
        body,
        order_by,
        limit,
        limit_by,
        offset,
        fetch,
        locks,
        for_clause,
        settings,
        format_clause,
    } = seed.query;
    let body_env = if let Some(with_clause) = with {
        let base_idx = seed.registry.borrow().len();
        let resolved_ctes: Vec<(usize, TableName, Query)> = with_clause
            .cte_tables
            .into_iter()
            .enumerate()
            .map(|(offset_idx, cte)| {
                (
                    base_idx + offset_idx,
                    resolve_ident_for_provenance(&cte.alias.name, dialect),
                    *cte.query,
                )
            })
            .collect();
        let mut all_scoped: BTreeMap<TableName, usize> = (*seed.ctes_in_scope).clone();
        for (cte_id, cte_name, _) in &resolved_ctes {
            all_scoped.insert(cte_name.clone(), *cte_id);
        }
        let mut prefix_scoped: BTreeMap<TableName, usize> = (*seed.ctes_in_scope).clone();
        let mut reg = seed.registry.borrow_mut();
        for (cte_id, cte_name, cte_query) in resolved_ctes {
            let cte_lexical_env = match dialect {
                // SQLite binds all sibling CTEs in the WITH list, excluding self-reference when `!recursive`:
                SqlDialectKind::Sqlite => {
                    let mut env = all_scoped.clone();
                    if !with_clause.recursive && env.get(&cte_name) == Some(&cte_id) {
                        if let Some(&outer_id) = seed.ctes_in_scope.get(&cte_name) {
                            env.insert(cte_name.clone(), outer_id);
                        } else {
                            env.remove(&cte_name);
                        }
                    }
                    Rc::new(env)
                }
                // PostgreSQL and MySQL bind non-recursive CTEs strictly to earlier sibling CTEs:
                SqlDialectKind::Postgres | SqlDialectKind::MySql => {
                    if with_clause.recursive {
                        let mut rec_env = prefix_scoped.clone();
                        rec_env.insert(cte_name.clone(), cte_id);
                        Rc::new(rec_env)
                    } else {
                        Rc::new(prefix_scoped.clone())
                    }
                }
            };
            reg.push(CteDef {
                query: cte_query,
                lexical_env: cte_lexical_env,
            });
            prefix_scoped.insert(cte_name, cte_id);
        }
        Rc::new(all_scoped)
    } else {
        Rc::clone(&seed.ctes_in_scope)
    };

    let mut visitor = DirectQueryScopeVisitor::new(dialect);
    collect_set_expr_table_shorthand(&body, dialect, &mut visitor.direct_refs)?;
    let visit_flow = (|| -> ControlFlow<SqlAstError> {
        body.visit(&mut visitor)?;
        order_by.visit(&mut visitor)?;
        limit.visit(&mut visitor)?;
        limit_by.visit(&mut visitor)?;
        offset.visit(&mut visitor)?;
        fetch.visit(&mut visitor)?;
        locks.visit(&mut visitor)?;
        for_clause.visit(&mut visitor)?;
        settings.visit(&mut visitor)?;
        format_clause.visit(&mut visitor)
    })();
    if let ControlFlow::Break(err) = visit_flow {
        return Err(err);
    }

    let mut base_tables = BTreeSet::new();
    let mut children: Vec<QueryScopeSeed> = Vec::new();
    for rel_ref in visitor.direct_refs {
        match rel_ref {
            DirectRelationRef::Unqualified(leaf) => {
                if let Some(&cte_id) = body_env.get(&leaf) {
                    if seed.expanded.borrow_mut().insert(cte_id) {
                        let (cte_query, cte_env) = {
                            let reg = seed.registry.borrow();
                            let def = &reg[cte_id];
                            (def.query.clone(), Rc::clone(&def.lexical_env))
                        };
                        children.push(QueryScopeSeed {
                            dialect,
                            query: cte_query,
                            ctes_in_scope: cte_env,
                            registry: Rc::clone(&seed.registry),
                            expanded: Rc::clone(&seed.expanded),
                        });
                    }
                } else {
                    base_tables.insert(leaf);
                }
            }
            DirectRelationRef::SchemaQualified(leaf) => {
                base_tables.insert(leaf);
            }
        }
    }
    for child_query in visitor.child_queries {
        children.push(QueryScopeSeed {
            dialect,
            query: child_query,
            ctes_in_scope: Rc::clone(&body_env),
            registry: Rc::clone(&seed.registry),
            expanded: Rc::clone(&seed.expanded),
        });
    }
    Ok(RoseFrame {
        label: base_tables,
        children,
    })
}

/// Stack-safely extract all referenced base user tables from a parsed [`sqlparser::ast::Query`]
/// under `dialect`, expanding only referenced CTEs in their definition-site lexical scope
/// (`outer_ctes ∪ {cte_0 .. cte_{i-1}}` for non-recursive `WITH`, `outer_ctes ∪ {cte_0 .. cte_i}`
/// for `WITH RECURSIVE`) and preserving exact quoted identifier case on PostgreSQL / MySQL.
pub fn collect_tables_from_sql_query_ast_for_dialect(
    query: &Query,
    dialect: SqlDialectKind,
) -> Result<BTreeSet<String>, SqlAstError> {
    if let ControlFlow::Break(err) = query.visit(&mut AstRelationValidator { dialect }) {
        return Err(err);
    }
    let root = QueryScopeSeed {
        dialect,
        query: query.clone(),
        ctes_in_scope: Rc::new(BTreeMap::new()),
        registry: Rc::new(RefCell::new(Vec::new())),
        expanded: Rc::new(RefCell::new(BTreeSet::new())),
    };
    let table_names = try_expand_and_collapse::<
        RoseFrame<BTreeSet<TableName>, PartiallyApplied>,
        QueryScopeSeed,
        BTreeSet<TableName>,
        SqlAstError,
    >(root, expand_query_scope, |mut frame| {
        for child_tables in frame.children {
            frame.label.extend(child_tables);
        }
        Ok(frame.label)
    })?;
    Ok(table_names.into_iter().map(TableName::into_inner).collect())
}

/// Stack-safely extract all referenced base user tables from a parsed [`sqlparser::ast::Query`]
/// under SQLite identifier folding rules, excluding `sqlite_*`.
pub fn collect_tables_from_sql_query_ast(query: &Query) -> Result<BTreeSet<String>, SqlAstError> {
    collect_tables_from_sql_query_ast_for_dialect(query, SqlDialectKind::Sqlite)
}
