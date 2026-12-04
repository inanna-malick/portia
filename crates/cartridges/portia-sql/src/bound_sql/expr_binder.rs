//! Expression-level single-pass column-scope validator and immediate subquery provenance binder.

use std::{collections::HashMap, ops::ControlFlow, ptr};

use sqlparser::ast::{
    BinaryOperator, Expr, Function, FunctionArguments, ObjectName, Query, SetExpr, Statement,
    UnaryOperator, Value, Visit, Visitor, With,
};

use crate::schema::{normalize_sql_type_name, CanonicalSqlType};
use crate::{SqlDialectKind, TableName};

use super::query_binder::{QueryBinder, QueryScopeAcc};
pub(super) use super::scope_cols::{
    ast_object_name_leaf_ident, ensure_ident_not_unquoted_reserved,
    ensure_object_name_not_unquoted_reserved, find_table_schema, is_ignored_sqlite_system_table,
    is_reserved_unquoted_for_dialect, normalize_column_ident, normalize_schema_column_name,
    schema_has_column_ident, BoundRelationCols, ColScopeCheck, ScopeEnv,
};
use super::{QualifiedTableRef, SqlBindError};

const MAX_ARITH_BIN_OPS: usize = 4;
const MAX_SCALAR_GROUP_DEPTH: usize = 2;
const MAX_CASE_BRANCHES: usize = 4;
const MAX_WRITE_CTES: usize = 1;

#[derive(Default)]
struct ExprShape {
    binary_ops: usize,
    scalar_depth: Option<usize>,
}

#[derive(Default)]
enum StatementBudget {
    #[default]
    Read,
    CompoundRead,
    Write { ctes: usize },
}

#[derive(Default)]
struct ExpressionBudget {
    children: Vec<ExprShape>,
    scalar_depth_exceeded: bool,
    inside_case: bool,
    statement: StatementBudget,
}

impl Visitor for ExpressionBudget {
    type Break = SqlBindError;

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<Self::Break> {
        if let StatementBudget::Write { ctes } = &mut self.statement {
            if let Err(err) = count_write_ctes(ctes, query.with.as_ref()) {
                return ControlFlow::Break(err);
            }
        } else if let SetExpr::SetOperation { left, right, .. } = query.body.as_ref() {
            // The visitor enters each parenthesized query and subquery separately.
            // An unparenthesized chain has a SetOperation directly on one of its arms.
            if matches!(self.statement, StatementBudget::CompoundRead)
                || [left, right]
                    .into_iter()
                    .any(|arm| matches!(arm.as_ref(), SetExpr::SetOperation { .. }))
            {
                return ControlFlow::Break(SqlBindError::Schema(
                    "A read statement permits at most one set operator".into(),
                ));
            }
            self.statement = StatementBudget::CompoundRead;
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &Expr) -> ControlFlow<Self::Break> {
        if let Expr::Case { conditions, .. } = expr {
            if self.inside_case {
                return ControlFlow::Break(SqlBindError::Schema(
                    "Nested CASE expressions are not supported".into(),
                ));
            }
            if conditions.len() > MAX_CASE_BRANCHES {
                return ControlFlow::Break(SqlBindError::Schema(format!(
                    "A CASE expression permits at most {MAX_CASE_BRANCHES} WHEN branches"
                )));
            }
            self.inside_case = true;
        }
        self.children.push(ExprShape::default());
        ControlFlow::Continue(())
    }

    fn post_visit_expr(&mut self, expr: &Expr) -> ControlFlow<Self::Break> {
        if matches!(expr, Expr::Case { .. }) {
            self.inside_case = false;
        }
        // Only arithmetic and transparent wrappers combine the child budgets.
        // Other forms are expression boundaries, including calls and subqueries.
        let children = self.children.pop().expect("every visited expression has a frame");
        let shape = match expr {
            Expr::BinaryOp {
                op: BinaryOperator::Plus
                    | BinaryOperator::Minus
                    | BinaryOperator::Multiply
                    | BinaryOperator::Divide
                    | BinaryOperator::Modulo
                    | BinaryOperator::StringConcat
                    | BinaryOperator::MyIntegerDivide
                    | BinaryOperator::PGExp,
                ..
            } => ExprShape {
                binary_ops: children.binary_ops + 1,
                scalar_depth: Some(children.scalar_depth.unwrap_or(0)),
            },
            Expr::Nested(_) => ExprShape {
                binary_ops: children.binary_ops,
                scalar_depth: children.scalar_depth.map(|depth| depth + 1),
            },
            Expr::UnaryOp { op, .. } => ExprShape {
                binary_ops: children.binary_ops,
                scalar_depth: (*op != UnaryOperator::Not).then_some(children.scalar_depth.unwrap_or(0)),
            },
            _ => ExprShape {
                binary_ops: 0,
                scalar_depth: (!is_syntactic_predicate(expr)).then_some(0),
            },
        };
        if shape.binary_ops > MAX_ARITH_BIN_OPS {
            return ControlFlow::Break(SqlBindError::Schema(format!(
                "A single expression permits at most {MAX_ARITH_BIN_OPS} binary arithmetic or concatenation operators"
            )));
        }
        // Report over-budget arithmetic first even if grouping also exceeds its limit.
        self.scalar_depth_exceeded |= shape
            .scalar_depth
            .is_some_and(|depth| depth > MAX_SCALAR_GROUP_DEPTH);
        if let Some(parent) = self.children.last_mut() {
            parent.binary_ops += shape.binary_ops;
            parent.scalar_depth = parent.scalar_depth.max(shape.scalar_depth);
        }
        ControlFlow::Continue(())
    }
}

fn is_syntactic_predicate(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::BinaryOp {
            op: BinaryOperator::And | BinaryOperator::Or | BinaryOperator::Xor
                | BinaryOperator::Eq | BinaryOperator::NotEq | BinaryOperator::Lt
                | BinaryOperator::LtEq | BinaryOperator::Gt | BinaryOperator::GtEq
                | BinaryOperator::Spaceship,
            ..
        } | Expr::Value(Value::Boolean(_))
            | Expr::IsFalse(_) | Expr::IsNotFalse(_) | Expr::IsTrue(_) | Expr::IsNotTrue(_)
            | Expr::IsNull(_) | Expr::IsNotNull(_) | Expr::IsUnknown(_) | Expr::IsNotUnknown(_)
            | Expr::IsDistinctFrom(..) | Expr::IsNotDistinctFrom(..)
            | Expr::InList { .. } | Expr::InSubquery { .. } | Expr::InUnnest { .. }
            | Expr::Between { .. } | Expr::Like { .. } | Expr::ILike { .. }
            | Expr::SimilarTo { .. } | Expr::RLike { .. } | Expr::AnyOp { .. }
            | Expr::AllOp { .. } | Expr::Exists { .. }
    )
}

fn count_write_ctes(count: &mut usize, with: Option<&With>) -> Result<(), SqlBindError> {
    if let Some(with) = with {
        *count += with.cte_tables.len();
        if *count > MAX_WRITE_CTES {
            return Err(SqlBindError::Schema(format!(
                "A write statement permits at most {MAX_WRITE_CTES} CTE"
            )));
        }
    }
    Ok(())
}

impl ExpressionBudget {
    fn visit(&mut self, ast: &impl Visit) -> Result<(), SqlBindError> {
        match ast.visit(self) {
            ControlFlow::Continue(()) => Ok(()),
            ControlFlow::Break(err) => Err(err),
        }
    }

    fn finish(self) -> Result<(), SqlBindError> {
        if self.scalar_depth_exceeded {
            return Err(SqlBindError::Schema(format!(
                "A scalar expression permits at most {MAX_SCALAR_GROUP_DEPTH} nested grouping parentheses"
            )));
        }
        Ok(())
    }
}

pub(super) fn validate_read_bounds(query: &Query) -> Result<(), SqlBindError> {
    let mut budget = ExpressionBudget::default();
    budget.visit(query)?;
    budget.finish()
}

pub(super) fn validate_write_bounds(with: &Option<With>, stmt: &Statement) -> Result<(), SqlBindError> {
    // The leading WITH is detached by the parser. WITH clauses inside INSERT
    // sources or any other subqueries are counted as their Query nodes are visited.
    let mut ctes = 0;
    count_write_ctes(&mut ctes, with.as_ref())?;
    let mut budget = ExpressionBudget {
        statement: StatementBudget::Write { ctes },
        ..ExpressionBudget::default()
    };
    budget.visit(with)?;
    budget.visit(stmt)?;
    budget.finish()
}

struct SinglePassExprBinder<'a, 'b, 'c> {
    binder: &'c mut QueryBinder<'a>,
    clause_label: &'b str,
    col_check: Option<ColScopeCheck<'a, 'b>>,
    env: ScopeEnv<'a, 'b>,
    acc: &'c mut QueryScopeAcc,
    nested_query_depth: usize,
    scalar_queries: HashMap<*const Query, ExprResultType>,
}

fn diagnostic_excerpt(expr: &Expr) -> String {
    let rendered = expr.to_string();
    if let Some((end, _)) = rendered.char_indices().nth(119) {
        if rendered[end..].chars().nth(1).is_some() {
            return format!("{}…", &rendered[..end]);
        }
    }
    rendered
}

impl SinglePassExprBinder<'_, '_, '_> {
    fn result_type(&self, expr: &Expr) -> ExprResultType {
        let Some((scope, _)) = self.col_check else {
            return ExprResultType::Unknown;
        };
        let dialect = self.binder.dialect;
        infer_result_type(
            expr,
            dialect,
            &|ids| {
                let Some((column, prefix)) = ids.split_last() else {
                    return ExprResultType::Unknown;
                };
                let qualifier = prefix
                    .last()
                    .map(|id| TableName::from_ast_ident(id, dialect));
                self.binder.resolve_column(
                    qualifier.as_ref(),
                    column,
                    scope,
                    self.clause_label,
                )
                .map_or(ExprResultType::Unknown, |output| output.result_type)
            },
            &|query| {
                self.scalar_queries
                    .get(&ptr::from_ref(query))
                    .copied()
                    .unwrap_or(ExprResultType::Unknown)
            },
        )
    }

    fn check_boolean(
        &self,
        expr: &Expr,
        context: &str,
        required: bool,
    ) -> Result<(), SqlBindError> {
        if let ExprResultType::Known(actual) = self.result_type(expr) {
            if (actual == CanonicalSqlType::Boolean) != required {
                return Err(SqlBindError::Schema(format!(
                    "{context} requires a {} operand; `{}` has type {actual}",
                    if required { "BOOLEAN" } else { "non-BOOLEAN" },
                    diagnostic_excerpt(expr)
                )));
            }
        }
        Ok(())
    }

    fn check_compatible_booleans<'e>(
        &self,
        operands: impl IntoIterator<Item = &'e Expr>,
        context: &str,
    ) -> Result<(), SqlBindError> {
        let mut boolean = None;
        for operand in operands {
            if let ExprResultType::Known(actual) = self.result_type(operand) {
                let is_boolean = actual == CanonicalSqlType::Boolean;
                if boolean
                    .replace(is_boolean)
                    .is_some_and(|previous| previous != is_boolean)
                {
                    return Err(SqlBindError::Schema(format!(
                        "{context} mixes BOOLEAN and non-BOOLEAN operands at `{}`",
                        diagnostic_excerpt(operand)
                    )));
                }
            }
        }
        Ok(())
    }

    fn validate_pg_operands(&self, expr: &Expr) -> Result<(), SqlBindError> {
        use sqlparser::ast::{BinaryOperator, UnaryOperator};
        if let Expr::Function(func) = expr {
            if let Some(filter) = &func.filter {
                self.check_boolean(filter, "FILTER", true)?;
            }
            if let Some(name) = builtin_name(func, SqlDialectKind::Postgres) {
                let args = function_operands(func);
                let positions: &[usize] = match name.as_str() {
                    "LAG" | "LEAD" => &[1],
                    "ROUND" | "DATE_TRUNC" => &[0, 1],
                    "SUM"
                    | "AVG"
                    | "MIN"
                    | "MAX"
                    | "ABS"
                    | "SIGN"
                    | "DATE"
                    | "LENGTH"
                    | "JSON_EXTRACT_PATH_TEXT" => &[0],
                    _ => &[],
                };
                for index in positions {
                    if let Some(arg) = args.get(*index) {
                        self.check_boolean(arg, &name, false)?;
                    }
                }
                if matches!(name.as_str(), "COALESCE" | "NULLIF") {
                    self.check_compatible_booleans(args.iter().copied(), &name)?;
                }
                if matches!(name.as_str(), "LAG" | "LEAD") {
                    self.check_compatible_booleans(
                        args.first().into_iter().chain(args.get(2)).copied(),
                        &name,
                    )?;
                }
            }
        }
        if let Expr::Extract { expr, .. } = expr {
            self.check_boolean(expr, "EXTRACT", false)?;
        }
        if let Expr::Case {
            operand,
            conditions,
            results,
            else_result,
        } = expr
        {
            if let Some(base) = operand {
                self.check_compatible_booleans(
                    std::iter::once(base.as_ref()).chain(conditions),
                    "CASE WHEN",
                )?;
            } else {
                for condition in conditions {
                    self.check_boolean(condition, "CASE WHEN", true)?;
                }
            }
            self.check_compatible_booleans(
                results.iter().chain(else_result.as_deref()),
                "CASE result",
            )?;
        }
        if let Expr::IsTrue(operand)
        | Expr::IsNotTrue(operand)
        | Expr::IsFalse(operand)
        | Expr::IsNotFalse(operand)
        | Expr::IsUnknown(operand)
        | Expr::IsNotUnknown(operand) = expr
        {
            self.check_boolean(operand, "Boolean test", true)?;
        }
        if let Expr::UnaryOp { op, expr } = expr {
            if matches!(
                op,
                UnaryOperator::Not | UnaryOperator::Plus | UnaryOperator::Minus
            ) {
                self.check_boolean(expr, &op.to_string(), matches!(op, UnaryOperator::Not))?;
            }
        }
        if let Expr::BinaryOp { left, op, right } = expr {
            let logical = matches!(op, BinaryOperator::And | BinaryOperator::Or);
            if matches!(
                op,
                BinaryOperator::Eq
                    | BinaryOperator::NotEq
                    | BinaryOperator::Lt
                    | BinaryOperator::LtEq
                    | BinaryOperator::Gt
                    | BinaryOperator::GtEq
            ) {
                self.check_compatible_booleans([left.as_ref(), right.as_ref()], &op.to_string())?;
            }
            if logical
                || matches!(
                    op,
                    BinaryOperator::Plus
                        | BinaryOperator::Minus
                        | BinaryOperator::Multiply
                        | BinaryOperator::Divide
                        | BinaryOperator::Modulo
                )
            {
                for operand in [left, right] {
                    self.check_boolean(operand, &op.to_string(), logical)?;
                }
            }
        }
        Ok(())
    }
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
                Ok(sub_acc) => {
                    if let [(_, output)] = sub_acc.output_origins.as_slice() {
                        self.scalar_queries
                            .insert(ptr::from_ref(query), output.result_type);
                    }
                    self.acc.merge(sub_acc);
                }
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
        if let Expr::Function(func) = expr {
            if let Err(error) = validate_function_call(func, self.binder.dialect) {
                return ControlFlow::Break(error);
            }
            if self.clause_label == "HAVING" && func.over.is_some() {
                return ControlFlow::Break(SqlBindError::Schema(format!(
                    "Window function `{}` is not permitted in HAVING",
                    func.name
                )));
            }
            if is_scalar_only_clause(self.clause_label)
                && is_disallowed_aggregate_or_window_in_scalar_clause(func)
            {
                return ControlFlow::Break(SqlBindError::Schema(format!(
                    "Aggregate or window function `{}` is not permitted in {}",
                    func.name, self.clause_label
                )));
            }
        }
        let Some((scope, select_aliases)) = self.col_check else {
            let ids = if let Expr::Identifier(ident) = expr {
                std::slice::from_ref(ident)
            } else if let Expr::CompoundIdentifier(ids) = expr {
                ids.as_slice()
            } else {
                &[]
            };
            if let Err(error) = super::scope_cols::check_identifier_widths(
                ids,
                self.binder.dialect,
                self.clause_label,
            ) {
                return ControlFlow::Break(error);
            }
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
                match self.binder.resolve_column(None, ident, scope, self.clause_label) {
                    Ok(output) => self.acc.column_refs.extend(output.origins),
                    Err(err) => return ControlFlow::Break(err),
                }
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
                    match self.binder.resolve_column(
                        qual.as_ref(),
                        col_ident,
                        scope,
                        self.clause_label,
                    ) {
                        Ok(output) => self.acc.column_refs.extend(output.origins),
                        Err(err) => return ControlFlow::Break(err),
                    }
                }
            }
            _ => {}
        }
        ControlFlow::Continue(())
    }

    fn post_visit_expr(&mut self, expr: &Expr) -> ControlFlow<Self::Break> {
        if self.nested_query_depth == 0
            && self.col_check.is_some()
            && self.binder.dialect == SqlDialectKind::Postgres
        {
            if let Err(error) = self.validate_pg_operands(expr) {
                return ControlFlow::Break(error);
            }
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
                && (self.binder.schemas.is_some() || !is_ignored_sqlite_system_table(leaf.as_str(), self.binder.dialect))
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
    ) -> Result<ExprResultType, SqlBindError> {
        let mut v = SinglePassExprBinder {
            binder: self,
            clause_label,
            col_check,
            env,
            acc,
            nested_query_depth: 0,
            scalar_queries: HashMap::new(),
        };
        if let ControlFlow::Break(err) = expr.visit(&mut v) {
            return Err(err);
        }
        if v.binder.dialect == SqlDialectKind::Postgres
            && matches!(clause_label, "WHERE" | "HAVING" | "JOIN ON")
        {
            v.check_boolean(expr, clause_label, true)?;
        }
        Ok(v.result_type(expr))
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExprResultType {
    NullLiteral,
    Known(CanonicalSqlType),
    Unknown,
}

fn widen_canonical_pair(a: CanonicalSqlType, b: CanonicalSqlType) -> CanonicalSqlType {
    if a == b {
        a
    } else if a.is_numeric() && b.is_numeric() {
        CanonicalSqlType::Real
    } else {
        CanonicalSqlType::Text
    }
}

pub(crate) fn widen_non_null_types(
    types: impl IntoIterator<Item = ExprResultType>,
) -> ExprResultType {
    let mut acc: Option<CanonicalSqlType> = None;
    let mut saw_null = false;
    for ty in types {
        match ty {
            ExprResultType::Known(c) => {
                acc = Some(match acc {
                    Some(prev) => widen_canonical_pair(prev, c),
                    None => c,
                });
            }
            ExprResultType::NullLiteral => saw_null = true,
            ExprResultType::Unknown => {}
        }
    }
    match acc {
        Some(c) => ExprResultType::Known(c),
        None if saw_null => ExprResultType::NullLiteral,
        None => ExprResultType::Unknown,
    }
}

fn builtin_name(func: &Function, dialect: SqlDialectKind) -> Option<String> {
    let (name, prefix) = func.name.0.split_last()?;
    if dialect == SqlDialectKind::Postgres {
        let system_function = prefix.is_empty()
            || matches!(prefix, [schema] if normalize_column_ident(schema, dialect) == "pg_catalog");
        if !system_function
            || (name.quote_style.is_some() && name.value != name.value.to_ascii_lowercase())
        {
            return None;
        }
    }
    Some(name.value.to_ascii_uppercase())
}

fn validate_function_call(func: &Function, dialect: SqlDialectKind) -> Result<(), SqlBindError> {
    use sqlparser::ast::{FunctionArg, FunctionArgExpr, Value};
    super::scope_cols::check_identifier_widths(&func.name.0, dialect, "function name")?;
    let FunctionArguments::List(list) = &func.args else {
        return Ok(());
    };
    if let Some(offset) = list.args.get(1) {
        if matches!(builtin_name(func, dialect).as_deref(), Some("LAG" | "LEAD"))
            && !matches!(offset, FunctionArg::Unnamed(FunctionArgExpr::Expr(Expr::Value(Value::Number(number, false)))) if number.bytes().all(|byte| byte.is_ascii_digit()) && number.parse::<i32>().is_ok())
        {
            return Err(SqlBindError::Schema(format!(
                "{} offset must be a non-negative integer literal in 0..=2147483647",
                func.name
            )));
        }
    }
    Ok(())
}

fn function_operands(func: &Function) -> Vec<&Expr> {
    use sqlparser::ast::{FunctionArg, FunctionArgExpr};
    match &func.args {
        FunctionArguments::List(list) => list
            .args
            .iter()
            .filter_map(|arg| match arg {
                FunctionArg::Unnamed(FunctionArgExpr::Expr(e))
                | FunctionArg::Named {
                    arg: FunctionArgExpr::Expr(e),
                    ..
                } => Some(e),
                FunctionArg::Unnamed(
                    FunctionArgExpr::Wildcard | FunctionArgExpr::QualifiedWildcard(_),
                )
                | FunctionArg::Named {
                    arg: FunctionArgExpr::Wildcard | FunctionArgExpr::QualifiedWildcard(_),
                    ..
                } => None,
            })
            .collect(),
        FunctionArguments::None | FunctionArguments::Subquery(_) => Vec::new(),
    }
}

pub(crate) fn infer_result_type(
    expr: &Expr,
    dialect: SqlDialectKind,
    column_type: &impl Fn(&[sqlparser::ast::Ident]) -> ExprResultType,
    subquery_type: &impl Fn(&Query) -> ExprResultType,
) -> ExprResultType {
    use sqlparser::ast::{BinaryOperator, UnaryOperator, Value};
    let infer = |inner: &Expr| infer_result_type(inner, dialect, column_type, subquery_type);
    match expr {
        Expr::Identifier(ident) => column_type(std::slice::from_ref(ident)),
        Expr::CompoundIdentifier(idents) => column_type(idents),
        Expr::Value(val) => match val {
            Value::Null => ExprResultType::NullLiteral,
            Value::SingleQuotedString(_)
            | Value::EscapedStringLiteral(_)
            | Value::DollarQuotedString(_)
            | Value::Placeholder(_)
                if dialect == SqlDialectKind::Postgres =>
            {
                ExprResultType::Unknown
            }
            Value::Boolean(_) => ExprResultType::Known(CanonicalSqlType::Boolean),
            Value::Number(num_str, _) => {
                if num_str.contains('.') || num_str.contains('e') || num_str.contains('E') {
                    ExprResultType::Known(CanonicalSqlType::Real)
                } else {
                    ExprResultType::Known(CanonicalSqlType::Integer)
                }
            }
            Value::HexStringLiteral(_) => ExprResultType::Known(CanonicalSqlType::Blob),
            Value::SingleQuotedString(_)
            | Value::DoubleQuotedString(_)
            | Value::EscapedStringLiteral(_)
            | Value::UnicodeStringLiteral(_)
            | Value::NationalStringLiteral(_)
            | Value::DollarQuotedString(_)
            | Value::TripleSingleQuotedString(_)
            | Value::TripleDoubleQuotedString(_)
            | Value::SingleQuotedByteStringLiteral(_)
            | Value::DoubleQuotedByteStringLiteral(_)
            | Value::TripleSingleQuotedByteStringLiteral(_)
            | Value::TripleDoubleQuotedByteStringLiteral(_)
            | Value::SingleQuotedRawStringLiteral(_)
            | Value::DoubleQuotedRawStringLiteral(_)
            | Value::TripleSingleQuotedRawStringLiteral(_)
            | Value::TripleDoubleQuotedRawStringLiteral(_)
            | Value::Placeholder(_) => ExprResultType::Known(CanonicalSqlType::Text),
        },
        Expr::Cast { data_type, .. } | Expr::TypedString { data_type, .. } => {
            ExprResultType::Known(normalize_sql_type_name(&data_type.to_string()))
        }
        Expr::Nested(inner) => infer(inner),
        Expr::UnaryOp { op, expr: inner } => match op {
            UnaryOperator::Plus => infer(inner),
            UnaryOperator::Minus => match infer(inner) {
                ExprResultType::Known(CanonicalSqlType::Real) => {
                    ExprResultType::Known(CanonicalSqlType::Real)
                }
                ExprResultType::NullLiteral => ExprResultType::NullLiteral,
                ExprResultType::Known(_) | ExprResultType::Unknown => {
                    ExprResultType::Known(CanonicalSqlType::Integer)
                }
            },
            UnaryOperator::Not => ExprResultType::Known(CanonicalSqlType::Boolean),
            UnaryOperator::PGBitwiseNot => ExprResultType::Known(CanonicalSqlType::Integer),
            UnaryOperator::PGSquareRoot
            | UnaryOperator::PGCubeRoot
            | UnaryOperator::PGPostfixFactorial
            | UnaryOperator::PGPrefixFactorial
            | UnaryOperator::PGAbs => ExprResultType::Unknown,
        },
        Expr::BinaryOp { left, op, right } => match op {
            BinaryOperator::StringConcat => ExprResultType::Known(CanonicalSqlType::Text),
            BinaryOperator::Plus
            | BinaryOperator::Minus
            | BinaryOperator::Multiply
            | BinaryOperator::Divide
            | BinaryOperator::Modulo => {
                let lt = infer(left);
                let rt = infer(right);
                if matches!(lt, ExprResultType::Known(CanonicalSqlType::Real))
                    || matches!(rt, ExprResultType::Known(CanonicalSqlType::Real))
                {
                    ExprResultType::Known(CanonicalSqlType::Real)
                } else {
                    ExprResultType::Known(CanonicalSqlType::Integer)
                }
            }
            BinaryOperator::BitwiseOr
            | BinaryOperator::BitwiseAnd
            | BinaryOperator::BitwiseXor
            | BinaryOperator::PGBitwiseShiftLeft
            | BinaryOperator::PGBitwiseShiftRight => {
                ExprResultType::Known(CanonicalSqlType::Integer)
            }
            BinaryOperator::Eq
            | BinaryOperator::NotEq
            | BinaryOperator::Lt
            | BinaryOperator::LtEq
            | BinaryOperator::Gt
            | BinaryOperator::GtEq
            | BinaryOperator::Spaceship
            | BinaryOperator::And
            | BinaryOperator::Or
            | BinaryOperator::Xor => ExprResultType::Known(CanonicalSqlType::Boolean),
            BinaryOperator::DuckIntegerDivide
            | BinaryOperator::MyIntegerDivide
            | BinaryOperator::Custom(_)
            | BinaryOperator::PGBitwiseXor
            | BinaryOperator::PGExp
            | BinaryOperator::PGOverlap
            | BinaryOperator::PGRegexMatch
            | BinaryOperator::PGRegexIMatch
            | BinaryOperator::PGRegexNotMatch
            | BinaryOperator::PGRegexNotIMatch
            | BinaryOperator::PGLikeMatch
            | BinaryOperator::PGILikeMatch
            | BinaryOperator::PGNotLikeMatch
            | BinaryOperator::PGNotILikeMatch
            | BinaryOperator::PGStartsWith
            | BinaryOperator::Arrow
            | BinaryOperator::LongArrow
            | BinaryOperator::HashArrow
            | BinaryOperator::HashLongArrow
            | BinaryOperator::AtAt
            | BinaryOperator::AtArrow
            | BinaryOperator::ArrowAt
            | BinaryOperator::HashMinus
            | BinaryOperator::AtQuestion
            | BinaryOperator::Question
            | BinaryOperator::QuestionAnd
            | BinaryOperator::QuestionPipe
            | BinaryOperator::PGCustomBinaryOperator(_) => ExprResultType::Unknown,
        },
        Expr::IsNull(_)
        | Expr::IsNotNull(_)
        | Expr::IsTrue(_)
        | Expr::IsNotTrue(_)
        | Expr::IsFalse(_)
        | Expr::IsNotFalse(_)
        | Expr::IsUnknown(_)
        | Expr::IsNotUnknown(_)
        | Expr::IsDistinctFrom(_, _)
        | Expr::IsNotDistinctFrom(_, _)
        | Expr::InList { .. }
        | Expr::InSubquery { .. }
        | Expr::InUnnest { .. }
        | Expr::Between { .. }
        | Expr::Exists { .. }
        | Expr::Like { .. }
        | Expr::ILike { .. }
        | Expr::SimilarTo { .. }
        | Expr::RLike { .. } => ExprResultType::Known(CanonicalSqlType::Boolean),
        Expr::Case {
            results,
            else_result,
            ..
        } => widen_non_null_types(results.iter().chain(else_result.as_deref()).map(infer)),
        Expr::Subquery(query) => subquery_type(query),
        Expr::Trim { .. } | Expr::Substring { .. } | Expr::Overlay { .. } => {
            ExprResultType::Known(CanonicalSqlType::Text)
        }
        Expr::Position { .. } | Expr::Extract { .. } => {
            ExprResultType::Known(CanonicalSqlType::Integer)
        }
        Expr::Ceil { .. } | Expr::Floor { .. } => ExprResultType::Known(CanonicalSqlType::Real),
        Expr::Function(func) => {
            let Some(fn_upper) = builtin_name(func, dialect) else {
                return ExprResultType::Unknown;
            };
            let arg_exprs = function_operands(func);
            match fn_upper.as_str() {
                "COUNT" | "LENGTH" | "OCTET_LENGTH" | "CHAR_LENGTH" | "CHARACTER_LENGTH"
                | "INSTR" | "SIGN" | "UNICODE" | "ROW_NUMBER" | "RANK" | "DENSE_RANK" | "NTILE"
                | "RANDOM" => ExprResultType::Known(CanonicalSqlType::Integer),
                "LAG" | "LEAD" if dialect == SqlDialectKind::Postgres => widen_non_null_types(
                    arg_exprs
                        .first()
                        .into_iter()
                        .chain(arg_exprs.get(2))
                        .map(|expr| infer(expr)),
                ),
                "LAG" | "LEAD" | "FIRST_VALUE" | "LAST_VALUE" | "NTH_VALUE" => arg_exprs
                    .first()
                    .map(|expr| infer(expr))
                    .unwrap_or(ExprResultType::Unknown),
                "BOOL_AND" | "BOOL_OR" | "EVERY" => {
                    ExprResultType::Known(CanonicalSqlType::Boolean)
                }
                "DATE" | "DATE_TRUNC" | "CURRENT_DATE" | "CURRENT_TIME" | "CURRENT_TIMESTAMP"
                    if dialect != SqlDialectKind::Sqlite =>
                {
                    ExprResultType::Known(CanonicalSqlType::Timestamp)
                }
                "DATE"
                | "DATETIME"
                | "STRFTIME"
                | "CURRENT_DATE"
                | "CURRENT_TIME"
                | "CURRENT_TIMESTAMP"
                | "JSON_EXTRACT_PATH_TEXT" => ExprResultType::Known(CanonicalSqlType::Text),
                "AVG" | "TOTAL" | "ROUND" | "JULIANDAY" => {
                    ExprResultType::Known(CanonicalSqlType::Real)
                }
                "SUM" => {
                    let arg_ty = arg_exprs
                        .first()
                        .map(|e| infer(e))
                        .unwrap_or(ExprResultType::Unknown);
                    if matches!(arg_ty, ExprResultType::Known(CanonicalSqlType::Real)) {
                        ExprResultType::Known(CanonicalSqlType::Real)
                    } else {
                        ExprResultType::Known(CanonicalSqlType::Integer)
                    }
                }
                "COALESCE" | "IFNULL" | "NVL" | "NULLIF" | "MIN" | "MAX" | "ABS" => {
                    widen_non_null_types(arg_exprs.iter().map(|e| infer(e)))
                }
                "IIF" => widen_non_null_types(arg_exprs.iter().skip(1).map(|e| infer(e))),
                "LOWER" | "UPPER" | "TRIM" | "LTRIM" | "RTRIM" | "SUBSTR" | "SUBSTRING"
                | "REPLACE" | "PRINTF" | "FORMAT" | "HEX" | "QUOTE" | "CHAR" | "GROUP_CONCAT"
                | "STRING_AGG" | "CONCAT" | "CONCAT_WS" | "TYPEOF" => {
                    ExprResultType::Known(CanonicalSqlType::Text)
                }
                "ZEROBLOB" | "RANDOMBLOB" | "UNHEX" => {
                    ExprResultType::Known(CanonicalSqlType::Blob)
                }
                _ => ExprResultType::Unknown,
            }
        }
        Expr::JsonAccess { .. }
        | Expr::CompositeAccess { .. }
        | Expr::AnyOp { .. }
        | Expr::AllOp { .. }
        | Expr::Convert { .. }
        | Expr::AtTimeZone { .. }
        | Expr::Collate { .. }
        | Expr::IntroducedString { .. }
        | Expr::MapAccess { .. }
        | Expr::GroupingSets(_)
        | Expr::Cube(_)
        | Expr::Rollup(_)
        | Expr::Tuple(_)
        | Expr::Struct { .. }
        | Expr::Named { .. }
        | Expr::Dictionary(_)
        | Expr::Map(_)
        | Expr::Subscript { .. }
        | Expr::Array(_)
        | Expr::Interval(_)
        | Expr::MatchAgainst { .. }
        | Expr::Wildcard
        | Expr::QualifiedWildcard(_)
        | Expr::OuterJoin(_)
        | Expr::Prior(_)
        | Expr::Lambda(_) => ExprResultType::Unknown,
    }
}
