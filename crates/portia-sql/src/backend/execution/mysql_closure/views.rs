//! Fail-closed MySQL / MariaDB `VIEW_DEFINITION` backing-relation extractor for write-closure
//! expansion when a trigger mutates an updatable view.

use std::collections::BTreeSet;
use std::ops::ControlFlow;

use sqlparser::ast::{
    Cte, Expr, ObjectName, Query, Select, SetExpr, Statement, TableFactor, TableWithJoins, Visit,
    Visitor,
};
use sqlparser::dialect::MySqlDialect;
use sqlparser::parser::Parser;

use super::super::write_error::GuardedWriteError;
use super::resolve_mysql_obj_name;

pub(crate) fn wire_mysql_table_name(active_schema: &str, schema: &str, table: &str) -> String {
    if schema == active_schema || schema.is_empty() {
        table.to_string()
    } else {
        format!("{schema}.{table}")
    }
}

struct ViewRelationExtractor<'a> {
    view_schema: &'a str,
    wire_view: &'a str,
    cte_scopes: Vec<BTreeSet<String>>,
    backing_relations: Vec<(String, String)>,
}

impl ViewRelationExtractor<'_> {
    fn is_cte_in_scope(&self, name: &ObjectName) -> bool {
        if name.0.len() != 1 {
            return false;
        }
        let ident = &name.0[0].value;
        self.cte_scopes
            .iter()
            .rev()
            .any(|scope| scope.contains(&ident.to_ascii_lowercase()))
    }

    fn walk_query(&mut self, query: &Query) -> Result<(), GuardedWriteError> {
        let mut pushed_scope = false;
        if let Some(ref with) = query.with {
            let mut scope = BTreeSet::new();
            for Cte {
                alias,
                query: cte_q,
                ..
            } in &with.cte_tables
            {
                if with.recursive {
                    scope.insert(alias.name.value.to_ascii_lowercase());
                }
                self.cte_scopes.push(scope.clone());
                self.walk_query(cte_q)?;
                self.cte_scopes.pop();
                scope.insert(alias.name.value.to_ascii_lowercase());
            }
            self.cte_scopes.push(scope);
            pushed_scope = true;
        }
        let res = self.walk_set_expr(&query.body);
        if pushed_scope {
            self.cte_scopes.pop();
        }
        res
    }

    fn walk_set_expr(&mut self, body: &SetExpr) -> Result<(), GuardedWriteError> {
        match body {
            SetExpr::Select(sel) => self.walk_select(sel),
            SetExpr::Query(sub) => self.walk_query(sub),
            SetExpr::SetOperation { left, right, .. } => {
                self.walk_set_expr(left)?;
                self.walk_set_expr(right)
            }
            SetExpr::Values(_) => Ok(()),
            SetExpr::Insert(_)
            | SetExpr::Update(_)
            | SetExpr::Table(_) => Err(GuardedWriteError::UnverifiableWriteClosure {
                table: self.wire_view.to_string(),
                detail: format!("unsupported relational operator in VIEW_DEFINITION: {body}"),
            }),
        }
    }

    fn walk_select(&mut self, sel: &Select) -> Result<(), GuardedWriteError> {
        for twj in &sel.from {
            self.walk_twj(twj)?;
        }
        for item in &sel.projection {
            self.walk_ast_subqueries(item)?;
        }
        if let Some(ref pred) = sel.selection {
            self.walk_ast_subqueries(pred)?;
        }
        if let Some(ref having) = sel.having {
            self.walk_ast_subqueries(having)?;
        }
        Ok(())
    }

    fn walk_twj(&mut self, twj: &TableWithJoins) -> Result<(), GuardedWriteError> {
        self.walk_factor(&twj.relation)?;
        for join in &twj.joins {
            self.walk_factor(&join.relation)?;
        }
        Ok(())
    }

    fn walk_factor(&mut self, factor: &TableFactor) -> Result<(), GuardedWriteError> {
        match factor {
            TableFactor::Table { name, .. } => {
                if !self.is_cte_in_scope(name) {
                    let resolved = resolve_mysql_obj_name(self.view_schema, name)?;
                    if !resolved.1.eq_ignore_ascii_case("dual") {
                        self.backing_relations.push(resolved);
                    }
                }
                Ok(())
            }
            TableFactor::Derived { subquery, .. } => self.walk_query(subquery),
            TableFactor::NestedJoin {
                table_with_joins, ..
            } => self.walk_twj(table_with_joins),
            TableFactor::Pivot { table, .. }
            | TableFactor::Unpivot { table, .. }
            | TableFactor::MatchRecognize { table, .. } => self.walk_factor(table),
            TableFactor::TableFunction { .. }
            | TableFactor::Function { .. }
            | TableFactor::UNNEST { .. }
            | TableFactor::JsonTable { .. } => Err(GuardedWriteError::UnverifiableWriteClosure {
                table: self.wire_view.to_string(),
                detail: "view definition references table-valued function; cannot verify InnoDB write closure".to_string(),
            }),
        }
    }

    fn walk_ast_subqueries<V: Visit>(&mut self, node: &V) -> Result<(), GuardedWriteError> {
        struct ExprSubqueryVisitor<'b, 'a> {
            parent: &'b mut ViewRelationExtractor<'a>,
        }
        impl Visitor for ExprSubqueryVisitor<'_, '_> {
            type Break = GuardedWriteError;

            fn pre_visit_expr(&mut self, expr: &Expr) -> ControlFlow<Self::Break> {
                let res = match expr {
                    Expr::Subquery(q)
                    | Expr::InSubquery { subquery: q, .. }
                    | Expr::Exists { subquery: q, .. } => self.parent.walk_query(q),
                    _ => Ok(()),
                };
                match res {
                    Ok(()) => ControlFlow::Continue(()),
                    Err(e) => ControlFlow::Break(e),
                }
            }
        }
        let mut v = ExprSubqueryVisitor { parent: self };
        match node.visit(&mut v) {
            ControlFlow::Continue(()) => Ok(()),
            ControlFlow::Break(err) => Err(err),
        }
    }
}

/// Extract all underlying `(schema, relation)` targets from a MySQL / MariaDB `VIEW_DEFINITION`.
/// Fails closed with [`GuardedWriteError::UnverifiableWriteClosure`] if the view definition is
/// empty/hidden, unparseable, or yields zero physical backing relations.
pub(crate) fn extract_mysql_view_backing_tables(
    active_schema: &str,
    view_schema: &str,
    view_name: &str,
    view_definition: &str,
) -> Result<Vec<(String, String)>, GuardedWriteError> {
    let wire_view = wire_mysql_table_name(active_schema, view_schema, view_name);
    let trimmed = view_definition.trim();
    if trimmed.is_empty() {
        return Err(GuardedWriteError::UnverifiableWriteClosure {
            table: wire_view,
            detail: "information_schema.VIEWS returned empty/NULL VIEW_DEFINITION (missing SHOW VIEW or DEFINER privilege)".to_string(),
        });
    }
    let dialect = MySqlDialect {};
    let stmts = Parser::parse_sql(&dialect, trimmed).map_err(|e| {
        GuardedWriteError::UnverifiableWriteClosure {
            table: wire_view.clone(),
            detail: format!("failed to parse MySQL VIEW_DEFINITION: {e}"),
        }
    })?;
    let mut extractor = ViewRelationExtractor {
        view_schema,
        wire_view: &wire_view,
        cte_scopes: Vec::new(),
        backing_relations: Vec::new(),
    };
    for stmt in &stmts {
        match stmt {
            Statement::Query(q) => extractor.walk_query(q)?,
            Statement::CreateView { query, .. } => extractor.walk_query(query)?,
            other => {
                return Err(GuardedWriteError::UnverifiableWriteClosure {
                    table: wire_view,
                    detail: format!("unexpected statement in VIEW_DEFINITION: {other}"),
                });
            }
        }
    }
    if extractor.backing_relations.is_empty() {
        return Err(GuardedWriteError::UnverifiableWriteClosure {
            table: wire_view,
            detail: "VIEW_DEFINITION resolved to 0 backing tables".to_string(),
        });
    }
    Ok(extractor.backing_relations)
}
