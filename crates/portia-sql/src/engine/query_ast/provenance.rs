//! Stack-safe CTE and subquery base-table provenance coalgebra over [`sqlparser::ast::Query`].

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;
use std::rc::Rc;

use portia_core::hylo::{try_expand_and_collapse, PartiallyApplied, RoseFrame};
use sqlparser::ast::{ObjectName, Query, SetExpr, Visit, Visitor};

use crate::grammar_trie::is_sqlite_reserved_keyword;

use super::{SqlAstError, SqlObjectNameError};

/// Distinguishes unqualified relation names (eligible for lexical CTE shadowing) from
/// schema-qualified `schema.table` relation references (always resolved against base tables).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum DirectRelationRef {
    Unqualified(String),
    SchemaQualified(String),
}

fn validated_table_leaf_lower(name: &ObjectName) -> Result<String, SqlAstError> {
    for ident in &name.0 {
        if ident.quote_style.is_none() && is_sqlite_reserved_keyword(&ident.value) {
            return Err(SqlAstError::InvalidReadSql(
                SqlObjectNameError::UnquotedReservedKeyword(ident.value.clone()).to_string(),
            ));
        }
    }
    Ok(name
        .0
        .last()
        .map(|i| i.value.to_lowercase())
        .unwrap_or_default())
}

struct AstRelationValidator;

impl Visitor for AstRelationValidator {
    type Break = SqlAstError;

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<Self::Break> {
        let mut sink = BTreeSet::new();
        if let Err(e) = collect_set_expr_table_shorthand(&query.body, &mut sink) {
            return ControlFlow::Break(e);
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_relation(&mut self, relation: &ObjectName) -> ControlFlow<Self::Break> {
        match validated_table_leaf_lower(relation) {
            Ok(_) => ControlFlow::Continue(()),
            Err(err) => ControlFlow::Break(err),
        }
    }
}

struct CteDef {
    query: Query,
    lexical_env: Rc<BTreeMap<String, usize>>,
}

#[derive(Clone)]
struct QueryScopeSeed {
    query: Query,
    ctes_in_scope: Rc<BTreeMap<String, usize>>,
    registry: Rc<RefCell<Vec<CteDef>>>,
    expanded: Rc<RefCell<BTreeSet<usize>>>,
}

#[derive(Default)]
struct DirectQueryScopeVisitor {
    nested_query_depth: usize,
    direct_refs: BTreeSet<DirectRelationRef>,
    child_queries: Vec<Query>,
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
            match validated_table_leaf_lower(relation) {
                Ok(leaf) if !leaf.is_empty() && !leaf.starts_with("sqlite_") => {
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
    out: &mut BTreeSet<DirectRelationRef>,
) -> Result<(), SqlAstError> {
    match set_expr {
        SetExpr::Table(tbl) => {
            if let Some(sch) = &tbl.schema_name {
                if is_sqlite_reserved_keyword(sch) {
                    return Err(SqlAstError::InvalidReadSql(
                        SqlObjectNameError::UnquotedReservedKeyword(sch.clone()).to_string(),
                    ));
                }
            }
            if let Some(raw_name) = &tbl.table_name {
                if is_sqlite_reserved_keyword(raw_name) {
                    return Err(SqlAstError::InvalidReadSql(
                        SqlObjectNameError::UnquotedReservedKeyword(raw_name.clone()).to_string(),
                    ));
                }
                let lower = raw_name.to_lowercase();
                if !lower.is_empty() && !lower.starts_with("sqlite_") {
                    let entry = if tbl.schema_name.is_none() {
                        DirectRelationRef::Unqualified(lower)
                    } else {
                        DirectRelationRef::SchemaQualified(lower)
                    };
                    out.insert(entry);
                }
            }
            Ok(())
        }
        SetExpr::SetOperation { left, right, .. } => {
            collect_set_expr_table_shorthand(left, out)?;
            collect_set_expr_table_shorthand(right, out)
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
) -> Result<RoseFrame<BTreeSet<String>, QueryScopeSeed>, SqlAstError> {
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
        let mut scoped: BTreeMap<String, usize> = (*seed.ctes_in_scope).clone();
        let base_idx = seed.registry.borrow().len();
        let mut pending = Vec::with_capacity(with_clause.cte_tables.len());
        for (offset_idx, cte) in with_clause.cte_tables.into_iter().enumerate() {
            let cte_id = base_idx + offset_idx;
            scoped.insert(cte.alias.name.value.to_lowercase(), cte_id);
            pending.push(*cte.query);
        }
        let shared_env = Rc::new(scoped);
        let mut reg = seed.registry.borrow_mut();
        for cte_query in pending {
            reg.push(CteDef {
                query: cte_query,
                lexical_env: Rc::clone(&shared_env),
            });
        }
        shared_env
    } else {
        Rc::clone(&seed.ctes_in_scope)
    };

    let mut visitor = DirectQueryScopeVisitor::default();
    collect_set_expr_table_shorthand(&body, &mut visitor.direct_refs)?;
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

/// Stack-safely extract all referenced base user tables from a parsed [`sqlparser::ast::Query`],
/// expanding only referenced CTEs in their definition-site lexical scope and excluding `sqlite_*`.
pub fn collect_tables_from_sql_query_ast(query: &Query) -> Result<BTreeSet<String>, SqlAstError> {
    if let ControlFlow::Break(err) = query.visit(&mut AstRelationValidator) {
        return Err(err);
    }
    let root = QueryScopeSeed {
        query: query.clone(),
        ctes_in_scope: Rc::new(BTreeMap::new()),
        registry: Rc::new(RefCell::new(Vec::new())),
        expanded: Rc::new(RefCell::new(BTreeSet::new())),
    };
    try_expand_and_collapse::<
        RoseFrame<BTreeSet<String>, PartiallyApplied>,
        QueryScopeSeed,
        BTreeSet<String>,
        SqlAstError,
    >(root, expand_query_scope, |mut frame| {
        for child_tables in frame.children {
            frame.label.extend(child_tables);
        }
        Ok(frame.label)
    })
}
