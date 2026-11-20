//! Recursive `sqlparser` (`SQLiteDialect`) column-type inference and relation-dependency
//! extraction for SQLite `CREATE VIEW` projections whose `PRAGMA table_info` `ctype` is empty.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

use portia_core::domain::{normalize_sql_type_name, CanonicalSqlType};
use portia_core::TableSchema;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InferredViewColType {
    NullLiteral,
    Known(CanonicalSqlType),
    Unknown,
}

#[derive(Debug, Clone)]
struct ScopedViewRelation {
    qualifier: Option<String>,
    columns: Vec<(String, InferredViewColType)>,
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

fn widen_non_null_types(
    types: impl IntoIterator<Item = InferredViewColType>,
) -> InferredViewColType {
    let mut acc: Option<CanonicalSqlType> = None;
    let mut saw_null = false;
    for ty in types {
        match ty {
            InferredViewColType::Known(c) => {
                acc = Some(match acc {
                    Some(prev) => widen_canonical_pair(prev, c),
                    None => c,
                });
            }
            InferredViewColType::NullLiteral => saw_null = true,
            InferredViewColType::Unknown => {}
        }
    }
    match acc {
        Some(c) => InferredViewColType::Known(c),
        None if saw_null => InferredViewColType::NullLiteral,
        None => InferredViewColType::Unknown,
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

fn collect_twj_relations(
    twj: &sqlparser::ast::TableWithJoins,
    local_ctes: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    use sqlparser::ast::{JoinConstraint, JoinOperator};
    collect_table_factor_relations(&twj.relation, local_ctes, out);
    for join in &twj.joins {
        collect_table_factor_relations(&join.relation, local_ctes, out);
        let on_expr = match &join.join_operator {
            JoinOperator::Inner(c)
            | JoinOperator::LeftOuter(c)
            | JoinOperator::RightOuter(c)
            | JoinOperator::FullOuter(c)
            | JoinOperator::LeftSemi(c)
            | JoinOperator::RightSemi(c)
            | JoinOperator::LeftAnti(c)
            | JoinOperator::RightAnti(c) => match c {
                JoinConstraint::On(e) => Some(e),
                JoinConstraint::Using(_) | JoinConstraint::Natural | JoinConstraint::None => None,
            },
            JoinOperator::AsOf {
                match_condition,
                constraint,
            } => {
                collect_expr_relations(match_condition, local_ctes, out);
                match constraint {
                    JoinConstraint::On(e) => Some(e),
                    JoinConstraint::Using(_) | JoinConstraint::Natural | JoinConstraint::None => {
                        None
                    }
                }
            }
            JoinOperator::CrossJoin | JoinOperator::CrossApply | JoinOperator::OuterApply => None,
        };
        if let Some(e) = on_expr {
            collect_expr_relations(e, local_ctes, out);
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
    mut cols: Vec<(String, InferredViewColType)>,
    alias: &Option<sqlparser::ast::TableAlias>,
) -> Vec<(String, InferredViewColType)> {
    if let Some(a) = alias {
        for ((col_name, _), alias_ident) in cols.iter_mut().zip(&a.columns) {
            *col_name = alias_ident.value.clone();
        }
    }
    cols
}

fn bind_table_factor_scope(
    tf: &sqlparser::ast::TableFactor,
    local_ctes: &BTreeMap<String, Vec<(String, InferredViewColType)>>,
    outer_scope: &[ScopedViewRelation],
    known_schemas: &BTreeMap<String, TableSchema>,
    out: &mut Vec<ScopedViewRelation>,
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
                        .map(|c| (c.name.clone(), InferredViewColType::Known(c.col_type)))
                        .collect()
                } else {
                    Vec::new()
                }
            } else if let Some(sc) = lookup_sqlite_schema(known_schemas, &leaf.value) {
                sc.columns
                    .iter()
                    .map(|c| (c.name.clone(), InferredViewColType::Known(c.col_type)))
                    .collect()
            } else {
                Vec::new()
            };
            out.push(ScopedViewRelation {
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
            out.push(ScopedViewRelation {
                qualifier,
                columns: apply_table_alias_renames(sub_cols, alias),
            });
        }
        TableFactor::NestedJoin {
            table_with_joins,
            alias,
        } => {
            let mut nested = Vec::new();
            bind_twj_scope(
                table_with_joins,
                local_ctes,
                outer_scope,
                known_schemas,
                &mut nested,
            );
            if let Some(a) = alias {
                let flat: Vec<_> = nested.into_iter().flat_map(|r| r.columns).collect();
                out.push(ScopedViewRelation {
                    qualifier: Some(a.name.value.to_ascii_lowercase()),
                    columns: apply_table_alias_renames(flat, alias),
                });
            } else {
                out.extend(nested);
            }
        }
        _ => out.push(ScopedViewRelation {
            qualifier: None,
            columns: Vec::new(),
        }),
    }
}

fn bind_twj_scope(
    twj: &sqlparser::ast::TableWithJoins,
    local_ctes: &BTreeMap<String, Vec<(String, InferredViewColType)>>,
    outer_scope: &[ScopedViewRelation],
    known_schemas: &BTreeMap<String, TableSchema>,
    out: &mut Vec<ScopedViewRelation>,
) {
    bind_table_factor_scope(&twj.relation, local_ctes, outer_scope, known_schemas, out);
    for join in &twj.joins {
        bind_table_factor_scope(&join.relation, local_ctes, outer_scope, known_schemas, out);
    }
}

fn infer_expr_type(
    expr: &sqlparser::ast::Expr,
    local_ctes: &BTreeMap<String, Vec<(String, InferredViewColType)>>,
    scope: &[ScopedViewRelation],
    known_schemas: &BTreeMap<String, TableSchema>,
) -> InferredViewColType {
    use sqlparser::ast::{
        BinaryOperator, Expr, FunctionArg, FunctionArgExpr, FunctionArguments, UnaryOperator, Value,
    };
    match expr {
        Expr::Identifier(ident) => {
            for rel in scope {
                if let Some((_, ty)) = rel
                    .columns
                    .iter()
                    .find(|(c, _)| c.eq_ignore_ascii_case(&ident.value))
                {
                    return *ty;
                }
            }
            if ident.quote_style.is_none()
                && matches!(
                    ident.value.to_ascii_lowercase().as_str(),
                    "rowid" | "oid" | "_rowid_"
                )
            {
                return InferredViewColType::Known(CanonicalSqlType::Integer);
            }
            InferredViewColType::Unknown
        }
        Expr::CompoundIdentifier(idents) => {
            let Some(col_ident) = idents.last() else {
                return InferredViewColType::Unknown;
            };
            if idents.len() >= 2 {
                let qual = idents[idents.len() - 2].value.to_ascii_lowercase();
                for rel in scope {
                    if rel.qualifier.as_deref() == Some(qual.as_str()) {
                        if let Some((_, ty)) = rel
                            .columns
                            .iter()
                            .find(|(c, _)| c.eq_ignore_ascii_case(&col_ident.value))
                        {
                            return *ty;
                        }
                    }
                }
            }
            InferredViewColType::Unknown
        }
        Expr::Value(val) => match val {
            Value::Null => InferredViewColType::NullLiteral,
            Value::Boolean(_) => InferredViewColType::Known(normalize_sql_type_name("BOOLEAN")),
            Value::Number(num_str, _) => {
                if num_str.contains('.') || num_str.contains('e') || num_str.contains('E') {
                    InferredViewColType::Known(normalize_sql_type_name("REAL"))
                } else {
                    InferredViewColType::Known(normalize_sql_type_name("INTEGER"))
                }
            }
            Value::HexStringLiteral(_) => {
                InferredViewColType::Known(normalize_sql_type_name("BLOB"))
            }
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
            | Value::Placeholder(_) => InferredViewColType::Known(normalize_sql_type_name("TEXT")),
        },
        Expr::Cast { data_type, .. } => {
            InferredViewColType::Known(normalize_sql_type_name(&data_type.to_string()))
        }
        Expr::Nested(inner) => infer_expr_type(inner, local_ctes, scope, known_schemas),
        Expr::UnaryOp { op, expr: inner } => match op {
            UnaryOperator::Plus => infer_expr_type(inner, local_ctes, scope, known_schemas),
            UnaryOperator::Minus => {
                match infer_expr_type(inner, local_ctes, scope, known_schemas) {
                    InferredViewColType::Known(CanonicalSqlType::Real) => {
                        InferredViewColType::Known(CanonicalSqlType::Real)
                    }
                    InferredViewColType::NullLiteral => InferredViewColType::NullLiteral,
                    InferredViewColType::Known(_) | InferredViewColType::Unknown => {
                        InferredViewColType::Known(CanonicalSqlType::Integer)
                    }
                }
            }
            UnaryOperator::Not => InferredViewColType::Known(CanonicalSqlType::Boolean),
            UnaryOperator::PGBitwiseNot => InferredViewColType::Known(CanonicalSqlType::Integer),
            _ => InferredViewColType::Unknown,
        },
        Expr::BinaryOp { left, op, right } => match op {
            BinaryOperator::StringConcat => InferredViewColType::Known(CanonicalSqlType::Text),
            BinaryOperator::Plus
            | BinaryOperator::Minus
            | BinaryOperator::Multiply
            | BinaryOperator::Divide
            | BinaryOperator::Modulo => {
                let lt = infer_expr_type(left, local_ctes, scope, known_schemas);
                let rt = infer_expr_type(right, local_ctes, scope, known_schemas);
                if matches!(lt, InferredViewColType::Known(CanonicalSqlType::Real))
                    || matches!(rt, InferredViewColType::Known(CanonicalSqlType::Real))
                {
                    InferredViewColType::Known(CanonicalSqlType::Real)
                } else {
                    InferredViewColType::Known(CanonicalSqlType::Integer)
                }
            }
            BinaryOperator::BitwiseOr
            | BinaryOperator::BitwiseAnd
            | BinaryOperator::BitwiseXor
            | BinaryOperator::PGBitwiseShiftLeft
            | BinaryOperator::PGBitwiseShiftRight => {
                InferredViewColType::Known(CanonicalSqlType::Integer)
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
            | BinaryOperator::Xor => InferredViewColType::Known(CanonicalSqlType::Boolean),
            _ => InferredViewColType::Unknown,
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
        | Expr::RLike { .. } => InferredViewColType::Known(CanonicalSqlType::Boolean),
        Expr::Case {
            results,
            else_result,
            ..
        } => widen_non_null_types(
            results
                .iter()
                .chain(else_result.as_deref())
                .map(|arm| infer_expr_type(arm, local_ctes, scope, known_schemas)),
        ),
        Expr::Subquery(subquery) => {
            infer_query_projection(subquery, local_ctes, scope, known_schemas)
                .and_then(|cols| cols.first().map(|(_, ty)| *ty))
                .unwrap_or(InferredViewColType::Unknown)
        }
        Expr::Trim { .. } | Expr::Substring { .. } | Expr::Overlay { .. } => {
            InferredViewColType::Known(CanonicalSqlType::Text)
        }
        Expr::Position { .. } | Expr::Extract { .. } => {
            InferredViewColType::Known(CanonicalSqlType::Integer)
        }
        Expr::Ceil { .. } | Expr::Floor { .. } => {
            InferredViewColType::Known(CanonicalSqlType::Real)
        }
        Expr::Function(func) => {
            let Some(fn_ident) = func.name.0.last() else {
                return InferredViewColType::Unknown;
            };
            let fn_upper = fn_ident.value.to_ascii_uppercase();
            let arg_exprs: Vec<&Expr> = match &func.args {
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
            };
            match fn_upper.as_str() {
                "COUNT" | "LENGTH" | "OCTET_LENGTH" | "CHAR_LENGTH" | "CHARACTER_LENGTH"
                | "INSTR" | "SIGN" | "UNICODE" | "ROW_NUMBER" | "RANK" | "DENSE_RANK" | "NTILE"
                | "RANDOM" => InferredViewColType::Known(CanonicalSqlType::Integer),
                "AVG" | "TOTAL" | "ROUND" | "JULIANDAY" => {
                    InferredViewColType::Known(CanonicalSqlType::Real)
                }
                "SUM" => {
                    let arg_ty = arg_exprs
                        .first()
                        .map(|e| infer_expr_type(e, local_ctes, scope, known_schemas))
                        .unwrap_or(InferredViewColType::Unknown);
                    if matches!(arg_ty, InferredViewColType::Known(CanonicalSqlType::Real)) {
                        InferredViewColType::Known(CanonicalSqlType::Real)
                    } else {
                        InferredViewColType::Known(CanonicalSqlType::Integer)
                    }
                }
                "COALESCE" | "IFNULL" | "NVL" | "NULLIF" | "MIN" | "MAX" | "ABS" => {
                    widen_non_null_types(
                        arg_exprs
                            .iter()
                            .map(|e| infer_expr_type(e, local_ctes, scope, known_schemas)),
                    )
                }
                "IIF" => widen_non_null_types(
                    arg_exprs
                        .iter()
                        .skip(1)
                        .map(|e| infer_expr_type(e, local_ctes, scope, known_schemas)),
                ),
                "LOWER" | "UPPER" | "TRIM" | "LTRIM" | "RTRIM" | "SUBSTR" | "SUBSTRING"
                | "REPLACE" | "PRINTF" | "FORMAT" | "HEX" | "QUOTE" | "CHAR" | "GROUP_CONCAT"
                | "CONCAT" | "CONCAT_WS" | "TYPEOF" => {
                    InferredViewColType::Known(CanonicalSqlType::Text)
                }
                "ZEROBLOB" | "RANDOMBLOB" | "UNHEX" => {
                    InferredViewColType::Known(CanonicalSqlType::Blob)
                }
                _ => InferredViewColType::Unknown,
            }
        }
        _ => InferredViewColType::Unknown,
    }
}

fn infer_set_expr_projection(
    set_expr: &sqlparser::ast::SetExpr,
    local_ctes: &BTreeMap<String, Vec<(String, InferredViewColType)>>,
    outer_scope: &[ScopedViewRelation],
    known_schemas: &BTreeMap<String, TableSchema>,
) -> Option<Vec<(String, InferredViewColType)>> {
    use sqlparser::ast::{Expr, SelectItem, SetExpr};
    match set_expr {
        SetExpr::Select(sel) => {
            let mut from_scope = Vec::new();
            for twj in &sel.from {
                bind_twj_scope(twj, local_ctes, outer_scope, known_schemas, &mut from_scope);
            }
            let mut combined_scope = from_scope.clone();
            combined_scope.extend_from_slice(outer_scope);

            let mut projected = Vec::with_capacity(sel.projection.len());
            for item in &sel.projection {
                match item {
                    SelectItem::Wildcard(_) => {
                        if from_scope.is_empty() || from_scope.iter().any(|r| r.columns.is_empty())
                        {
                            return None;
                        }
                        for rel in &from_scope {
                            projected.extend(rel.columns.iter().cloned());
                        }
                    }
                    SelectItem::QualifiedWildcard(obj_name, _) => {
                        let qual = obj_name.0.last()?.value.to_ascii_lowercase();
                        let rel = from_scope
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
            let mut cols: Vec<Vec<InferredViewColType>> = vec![Vec::new(); arity];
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
                    .map(|c| (c.name.clone(), InferredViewColType::Known(c.col_type)))
                    .collect(),
            )
        }
        _ => None,
    }
}

fn infer_query_projection(
    query: &sqlparser::ast::Query,
    outer_ctes: &BTreeMap<String, Vec<(String, InferredViewColType)>>,
    outer_scope: &[ScopedViewRelation],
    known_schemas: &BTreeMap<String, TableSchema>,
) -> Option<Vec<(String, InferredViewColType)>> {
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
                        InferredViewColType::Known(c) => Some(c),
                        InferredViewColType::NullLiteral | InferredViewColType::Unknown => None,
                    })
                    .collect(),
            );
        }
    }
    None
}
