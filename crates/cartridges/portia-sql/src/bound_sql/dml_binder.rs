//! Single-pass `INSERT`, `UPDATE`, and `DELETE` target, [`WriteScopeProbe`], and optional
//! [`TableSchema`] binder (`bound_sql::dml_binder`).

use std::collections::{BTreeMap, BTreeSet};

use crate::schema::{ColumnGenerationPolicy, ColumnSchema, TableSchema};

use portia_sql_types::{SqlScalar, TypedRelation};
use sqlparser::ast::{
    Assignment, AssignmentTarget, BinaryOperator, Delete, Expr, FromTable, Ident, Insert,
    SelectItem, SetExpr, Statement, TableFactor, TableWithJoins, UnaryOperator, Value,
};

use crate::backend::SqlDialectKind;
use crate::TableName;

use super::expr_binder::{
    ast_object_name_leaf_ident, ensure_ident_not_unquoted_reserved,
    ensure_object_name_not_unquoted_reserved, find_table_schema, normalize_column_ident,
    normalize_schema_column_name, schema_has_column_ident, BoundRelationCols, ScopeEnv,
};
use super::query_binder::{QueryBinder, QueryScopeAcc};
use super::scope_cols::ColumnFrame;
use super::{
    insert_has_destructive_conflict_clause, BoundWriteStatement, QualifiedTableRef, SqlBindError,
    SqlWriteOp, WriteScopeProbe,
};

fn extract_dml_target_from_table_factor(
    factor: &TableFactor,
    dialect: SqlDialectKind,
) -> Result<Option<QualifiedTableRef>, SqlBindError> {
    match factor {
        TableFactor::Table { name, .. } => Ok(Some(QualifiedTableRef::from_object_name_checked(
            name, dialect,
        )?)),
        TableFactor::NestedJoin {
            table_with_joins, ..
        } => extract_dml_target_from_table_factor(&table_with_joins.relation, dialect),
        TableFactor::Pivot { table, .. }
        | TableFactor::Unpivot { table, .. }
        | TableFactor::MatchRecognize { table, .. } => {
            extract_dml_target_from_table_factor(table, dialect)
        }
        TableFactor::Derived { .. }
        | TableFactor::TableFunction { .. }
        | TableFactor::Function { .. }
        | TableFactor::UNNEST { .. }
        | TableFactor::JsonTable { .. } => Ok(None),
    }
}

fn find_schema_column<'a>(
    target_sc: &'a TableSchema,
    col_ident: &Ident,
    dialect: SqlDialectKind,
) -> Option<&'a ColumnSchema> {
    let norm = normalize_column_ident(col_ident, dialect);
    target_sc
        .columns
        .iter()
        .find(|c| normalize_schema_column_name(&c.name, dialect) == norm)
}

fn check_dml_column_ident(
    col_ident: &Ident,
    target_sc: &TableSchema,
    dialect: SqlDialectKind,
    seen: &mut BTreeSet<String>,
    clause_label: &str,
) -> Result<(), SqlBindError> {
    if !schema_has_column_ident(target_sc, col_ident, dialect) {
        let valid_cols: BTreeSet<String> = target_sc
            .columns
            .iter()
            .map(|c| normalize_schema_column_name(&c.name, dialect))
            .collect();
        return Err(SqlBindError::Schema(format!(
            "Hallucinated column `{}` in {clause_label} for table `{}` (valid: {:?})",
            col_ident.value, target_sc.table_name, valid_cols
        )));
    }
    if let Some(col_sc) = find_schema_column(target_sc, col_ident, dialect) {
        if clause_label == "SET clause" && !col_sc.generation.allows_update_assignment() {
            return Err(SqlBindError::Schema(format!(
                "Cannot assign to non-updatable generated/identity column `{}` ({:?}) in SET clause on table `{}`",
                col_ident.value, col_sc.generation, target_sc.table_name
            )));
        }
    }
    let norm = normalize_column_ident(col_ident, dialect);
    if !seen.insert(norm) {
        let dup_msg = if clause_label == "SET clause" {
            format!(
                "Duplicate SET assignment to column `{}` on table `{}`",
                col_ident.value, target_sc.table_name
            )
        } else {
            format!(
                "Duplicate column `{}` in {clause_label} for table `{}`",
                col_ident.value, target_sc.table_name
            )
        };
        return Err(SqlBindError::Schema(dup_msg));
    }
    Ok(())
}

fn validate_set_target_qualifier(
    obj_name: &sqlparser::ast::ObjectName,
    target_tbl: &TableName,
    target_alias: Option<&TableName>,
    dialect: SqlDialectKind,
) -> Result<(), SqlBindError> {
    if obj_name.0.len() <= 1 {
        return Ok(());
    }
    if dialect == SqlDialectKind::Sqlite || obj_name.0.len() > 2 {
        return Err(SqlBindError::Schema(format!(
            "Invalid qualified SET target `{obj_name}` on `{target_tbl}` for {dialect}"
        )));
    }
    let qual = TableName::from_ast_ident(&obj_name.0[0], dialect);
    if &qual != target_tbl && target_alias != Some(&qual) {
        return Err(SqlBindError::Schema(format!(
            "SET target qualifier `{qual}` does not match UPDATE target `{target_tbl}`"
        )));
    }
    Ok(())
}

/// RETURNING expressions see the DML target, including its alias. Unqualified
/// wildcards expand the target only, even for UPDATE FROM / DELETE USING.
fn bind_returning<'a>(
    binder: &mut QueryBinder<'a>,
    returning: Option<&[SelectItem]>,
    target: &TableName,
    env: ScopeEnv<'a, '_>,
    acc: &mut QueryScopeAcc,
) -> Result<(), SqlBindError> {
    for item in returning.unwrap_or_default() {
        match item {
            SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => {
                let columns = binder.schemas.is_some().then_some((env.outer_scope, None));
                binder.bind_expr(expr, "RETURNING", columns, env, acc)?;
            }
            SelectItem::Wildcard(_) => {
                acc.column_refs.insert((target.clone(), None));
            }
            SelectItem::QualifiedWildcard(name, _) => {
                let qualifier = TableName::from_object_name_leaf(name, binder.dialect);
                if binder.schemas.is_some() {
                    let (_, rel) = env
                        .outer_scope
                        .iter()
                        .flat_map(|frame| &frame.relations)
                        .find(|(key, _)| key == &qualifier)
                        .ok_or_else(|| {
                            SqlBindError::Schema(format!(
                                "Unknown RETURNING qualifier `{qualifier}`"
                            ))
                        })?;
                    if let Some(schema) = rel.physical_schema() {
                        acc.column_refs.insert((
                            TableName::for_dialect(&schema.table_name, binder.dialect),
                            None,
                        ));
                    } else {
                        for (_, origins) in rel.output_origins(binder.dialect) {
                            acc.column_refs.extend(origins);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

pub(super) fn is_default_value(expr: &Expr) -> bool {
    matches!(expr, Expr::Identifier(id) if id.quote_style.is_none() && id.value.eq_ignore_ascii_case("DEFAULT"))
}

pub(super) fn check_insert_type(
    dialect: SqlDialectKind,
    column: &ColumnSchema,
    source: super::ExprResultType,
) -> Result<(), SqlBindError> {
    use crate::schema::CanonicalSqlType::Text;
    if let (SqlDialectKind::Postgres, super::ExprResultType::Known(actual)) = (dialect, source) {
        let target = column.col_type;
        if target != actual && target != Text && !(target.is_numeric() && actual.is_numeric()) {
            return Err(SqlBindError::Schema(format!("INSERT column `{}` requires {target}, received {actual}", column.name)));
        }
    }
    Ok(())
}

pub(super) fn bind_insert_ast(
    ins: &Insert,
    dialect: SqlDialectKind,
    schemas: Option<&[TableSchema]>,
    with: Option<&sqlparser::ast::With>,
) -> Result<BoundWriteStatement, SqlBindError> {
    let target = QualifiedTableRef::from_object_name_checked(&ins.table_name, dialect)?;
    let target_tbl = TableName::from_object_name_leaf(&ins.table_name, dialect);

    let mut expected_arity = (!ins.columns.is_empty()).then_some(ins.columns.len());
    let mut acc = QueryScopeAcc::default();
    let mut target_schema = None;
    let mut insert_targets = Vec::new();
    if let Some(sc_list) = schemas {
        if let Some(alias_id) = &ins.table_alias {
            ensure_ident_not_unquoted_reserved(alias_id, dialect, "table alias")?;
        }
        if let Some(target_sc) = find_table_schema(sc_list, &target_tbl, dialect) {
            target_schema = Some(target_sc);
            let mut seen_insert_cols = BTreeSet::new();
            for (index, col_ident) in ins.columns.iter().enumerate() {
                ensure_ident_not_unquoted_reserved(col_ident, dialect, "INSERT INTO")?;
                check_dml_column_ident(
                    col_ident,
                    target_sc,
                    dialect,
                    &mut seen_insert_cols,
                    "INSERT INTO column list",
                )?;
                if let Some(column) = find_schema_column(target_sc, col_ident, dialect) {
                    let defaults = dialect != SqlDialectKind::Sqlite
                        && ins.source.as_ref().is_some_and(|source| {
                            matches!(
                                source.body.as_ref(),
                                SetExpr::Values(values)
                                    if values
                                        .rows
                                        .iter()
                                        .all(|row| row.get(index).is_some_and(is_default_value))
                            )
                        });
                    if !column.generation.allows_explicit_insert_value() && !defaults {
                        return Err(SqlBindError::Schema(format!(
                            "Cannot insert explicit value into generated/identity column `{}` on table `{target_tbl}`",
                            column.name
                        )));
                    }
                    insert_targets.push(column);
                }
            }
            if !ins.columns.is_empty() || ins.source.is_none() {
                let missing: Vec<_> = target_sc
                    .columns
                    .iter()
                    .filter(|c| c.requires_explicit_insert_key())
                    .filter(|c| {
                        !seen_insert_cols
                            .contains(&normalize_schema_column_name(&c.name, dialect))
                    })
                    .map(|c| c.name.as_str())
                    .collect();
                if !missing.is_empty() {
                    return Err(SqlBindError::Schema(format!(
                        "INSERT INTO `{target_tbl}` omits required primary-key columns: {}",
                        missing.join(", ")
                    )));
                }
            }
            if ins.columns.is_empty() && !target_sc.columns.is_empty() {
                if let Some(source) = &ins.source {
                    if let Some(blocked) = target_sc.columns.iter().find(|c| {
                        c.generation == ColumnGenerationPolicy::GeneratedAlwaysIdentity
                            || (dialect != SqlDialectKind::Sqlite
                                && c.generation.forbids_positional_insert_values())
                    }) {
                        let uses_default_kw = matches!(
                            source.body.as_ref(),
                            SetExpr::Values(v)
                                if v.rows.iter().all(|row| {
                                    target_sc.columns.iter().zip(row.iter()).all(|(col, expr)| {
                                        !col.generation.forbids_positional_insert_values()
                                            || is_default_value(expr)
                                    })
                                })
                        );
                        if !uses_default_kw {
                            return Err(SqlBindError::Schema(format!(
                                "Un-columned positional INSERT INTO `{}` is forbidden by generated/identity column `{}` ({:?})",
                                target_sc.table_name, blocked.name, blocked.generation
                            )));
                        }
                    }
                    insert_targets = if dialect == SqlDialectKind::Sqlite {
                        target_sc
                            .columns
                            .iter()
                            .filter(|c| c.generation.allows_explicit_insert_value())
                            .collect()
                    } else {
                        target_sc.columns.iter().collect()
                    };
                    expected_arity = Some(insert_targets.len());
                    acc.column_refs.extend(insert_targets.iter().map(|col| {
                        (
                            target_tbl.clone(),
                            Some(normalize_schema_column_name(&col.name, dialect)),
                        )
                    }));
                }
            }
        } else {
            let mut seen_insert_cols = BTreeSet::new();
            for col_ident in &ins.columns {
                ensure_ident_not_unquoted_reserved(col_ident, dialect, "INSERT INTO")?;
                let norm = normalize_column_ident(col_ident, dialect);
                if !seen_insert_cols.insert(norm) {
                    return Err(SqlBindError::Schema(format!(
                        "Duplicate column `{}` in INSERT INTO column list for table `{target_tbl}`",
                        col_ident.value
                    )));
                }
            }
        }
    }

    let explicit_columns: BTreeSet<_> = ins
        .columns
        .iter()
        .map(|col| normalize_column_ident(col, dialect))
        .collect();
    acc.column_refs.extend(
        explicit_columns
            .iter()
            .map(|col| (target_tbl.clone(), Some(col.clone()))),
    );
    acc.direct_tables.insert(target_tbl.clone());
    let mut binder = QueryBinder::new(dialect, schemas);
    let ctes = binder.bind_ctes(
        with,
        ScopeEnv {
            ctes: &BTreeMap::new(),
            outer_scope: &[],
        },
    )?;
    if let Some(source) = &ins.source {
        let (src_acc, (_, src_arity)) = binder.bind_query_with_targets(
            source,
            ScopeEnv {
                ctes: &ctes,
                outer_scope: &[],
            },
            Some(&insert_targets),
        )?;
        if let (Some(exp), Some(actual)) = (expected_arity, src_arity) {
            if exp != actual {
                return Err(SqlBindError::Schema(format!(
                    "INSERT INTO `{target_tbl}` expects {exp} columns, source provides {actual}"
                )));
            }
        }
        acc.merge(src_acc);
    }
    let target_alias = ins.table_alias.as_ref().map_or_else(
        || target_tbl.clone(),
        |id| TableName::from_ast_ident(id, dialect),
    );
    let mut scope = ColumnFrame::default();
    scope.relations.push((
        target_alias,
        if let Some(sc) = target_schema {
            BoundRelationCols::Physical(sc)
        } else if schemas.is_some() {
            BoundRelationCols::UnprobedPhysical(target_tbl.clone())
        } else {
            BoundRelationCols::OpaqueDerived
        },
    ));
    bind_returning(
        &mut binder,
        ins.returning.as_deref(),
        &target_tbl,
        ScopeEnv {
            ctes: &ctes,
            outer_scope: std::slice::from_ref(&scope),
        },
        &mut acc,
    )?;
    let bound = binder.finish_transitive(acc);

    Ok(BoundWriteStatement {
        target,
        op: SqlWriteOp::Insert,
        insert_columns: Some(super::InsertColumnCheck {
            target_table: target_tbl,
            explicit_columns,
            has_destructive_conflict_clause: insert_has_destructive_conflict_clause(ins),
        }),
        column_refs: bound.column_refs,
        scope_probe: WriteScopeProbe::InsertNoPrecheck,
        referenced_tables: bound.referenced_tables,
        referenced_qualified_tables: bound.referenced_qualified_tables,
    })
}

pub(super) fn bind_update_ast(
    table: &TableWithJoins,
    assignments: &[Assignment],
    from: Option<&TableWithJoins>,
    selection: Option<&Expr>,
    returning: Option<&[SelectItem]>,
    mut binder: QueryBinder<'_>,
    with: Option<&sqlparser::ast::With>,
) -> Result<BoundWriteStatement, SqlBindError> {
    let dialect = binder.dialect;
    let target = extract_dml_target_from_table_factor(&table.relation, dialect)?
        .ok_or_else(|| SqlBindError::InvalidDmlTarget("missing UPDATE target table".to_string()))?;

    let scope_probe = if from.is_some() || !table.joins.is_empty() {
        WriteScopeProbe::JoinedOrFromClause
    } else {
        let alias = match &table.relation {
            TableFactor::Table { alias: Some(a), .. } => Some(a.name.value.clone()),
            _ => None,
        };
        WriteScopeProbe::SingleTableWhere {
            alias,
            where_sql: selection.map(ToString::to_string),
        }
    };

    let empty_ctes = binder.bind_ctes(
        with,
        ScopeEnv {
            ctes: &BTreeMap::new(),
            outer_scope: &[],
        },
    )?;
    let empty_env = ScopeEnv {
        ctes: &empty_ctes,
        outer_scope: &[],
    };
    let mut acc = QueryScopeAcc::default();
    let mut in_scope = ColumnFrame::default();

    binder.bind_table_with_joins(table, empty_env, &mut in_scope, &mut acc)?;
    let target_sc = in_scope
        .relations
        .first()
        .and_then(|(_, rel)| rel.physical_schema());
    if let Some(from_twj) = from {
        binder.bind_table_with_joins(from_twj, empty_env, &mut in_scope, &mut acc)?;
    }

    let upd_env = ScopeEnv {
        ctes: &empty_ctes,
        outer_scope: std::slice::from_ref(&in_scope),
    };
    let target_tbl = TableName::for_dialect(&target.table, dialect);
    let target_alias = in_scope.relations.first().map(|(k, _)| k.clone());
    if binder.schemas.is_some() {
        if assignments.is_empty() {
            let label = target_sc.map_or(target_tbl.as_str(), |sc| sc.table_name.as_str());
            return Err(SqlBindError::Schema(format!(
                "Empty SET assignment list in UPDATE for table `{label}`"
            )));
        }
        let mut seen_set_cols = BTreeSet::new();
        let col_chk = Some((std::slice::from_ref(&in_scope), None));
        let mut check_target_obj = |obj_name: &sqlparser::ast::ObjectName| -> Result<(), SqlBindError> {
            ensure_object_name_not_unquoted_reserved(obj_name, dialect, "SET")?;
            validate_set_target_qualifier(
                obj_name,
                &target_tbl,
                target_alias.as_ref(),
                dialect,
            )?;
            if let Some(leaf) = ast_object_name_leaf_ident(obj_name) {
                if let Some(sc) = target_sc {
                    check_dml_column_ident(
                        leaf,
                        sc,
                        dialect,
                        &mut seen_set_cols,
                        "SET clause",
                    )?;
                } else {
                    let norm = normalize_column_ident(leaf, dialect);
                    if !seen_set_cols.insert(norm) {
                        return Err(SqlBindError::Schema(format!(
                            "Duplicate SET assignment to column `{}` on table `{target_tbl}`",
                            leaf.value
                        )));
                    }
                }
            }
            Ok(())
        };
        for assign in assignments {
            match &assign.target {
                AssignmentTarget::ColumnName(obj_name) => check_target_obj(obj_name)?,
                AssignmentTarget::Tuple(objs) => {
                    for o in objs {
                        check_target_obj(o)?;
                    }
                }
            }
            binder.bind_expr(&assign.value, "SET", col_chk, upd_env, &mut acc)?;
        }
        if target_sc.is_some() {
            acc.column_refs.extend(
                seen_set_cols
                    .into_iter()
                    .map(|col| (target_tbl.clone(), Some(col))),
            );
        }
        if let Some(sel) = selection {
            binder.bind_expr(sel, "WHERE", col_chk, upd_env, &mut acc)?;
        }
    } else {
        for assign in assignments {
            if let AssignmentTarget::ColumnName(obj_name) = &assign.target {
                validate_set_target_qualifier(
                    obj_name,
                    &target_tbl,
                    target_alias.as_ref(),
                    dialect,
                )?;
            }
            binder.bind_expr(&assign.value, "SET", None, empty_env, &mut acc)?;
        }
        if let Some(sel) = selection {
            binder.bind_expr(sel, "WHERE", None, empty_env, &mut acc)?;
        }
    }

    bind_returning(&mut binder, returning, &target_tbl, upd_env, &mut acc)?;
    let bound = binder.finish_transitive(acc);
    Ok(BoundWriteStatement {
        target,
        column_refs: bound.column_refs,
        insert_columns: None,
        op: SqlWriteOp::Update,
        scope_probe,
        referenced_tables: bound.referenced_tables,
        referenced_qualified_tables: bound.referenced_qualified_tables,
    })
}

pub(super) fn bind_delete_ast(
    del: &Delete,
    dialect: SqlDialectKind,
    schemas: Option<&[TableSchema]>,
    with: Option<&sqlparser::ast::With>,
) -> Result<BoundWriteStatement, SqlBindError> {
    let mut target_set = BTreeSet::new();
    for obj in &del.tables {
        target_set.insert(QualifiedTableRef::from_object_name_checked(obj, dialect)?);
    }
    let (FromTable::WithFromKeyword(list) | FromTable::WithoutKeyword(list)) = &del.from;
    for twj in list {
        if let Some(tref) = extract_dml_target_from_table_factor(&twj.relation, dialect)? {
            target_set.insert(tref);
        }
    }
    if target_set.len() > 1 {
        return Err(SqlBindError::InvalidDmlTarget(
            "multi-target DELETE is not permitted".to_string(),
        ));
    }
    let target = target_set
        .into_iter()
        .next()
        .ok_or_else(|| SqlBindError::InvalidDmlTarget("missing DELETE target table".to_string()))?;

    let scope_probe = if del.using.is_some()
        || !del.tables.is_empty()
        || list.len() != 1
        || !list[0].joins.is_empty()
    {
        WriteScopeProbe::JoinedOrFromClause
    } else {
        let alias = match &list[0].relation {
            TableFactor::Table { alias: Some(a), .. } => Some(a.name.value.clone()),
            _ => None,
        };
        WriteScopeProbe::SingleTableWhere {
            alias,
            where_sql: del.selection.as_ref().map(ToString::to_string),
        }
    };

    let mut binder = QueryBinder::new(dialect, schemas);
    let empty_ctes = binder.bind_ctes(
        with,
        ScopeEnv {
            ctes: &BTreeMap::new(),
            outer_scope: &[],
        },
    )?;
    let empty_env = ScopeEnv {
        ctes: &empty_ctes,
        outer_scope: &[],
    };
    let mut acc = QueryScopeAcc::default();
    let mut in_scope = ColumnFrame::default();
    for twj in list {
        binder.bind_table_with_joins(twj, empty_env, &mut in_scope, &mut acc)?;
    }
    if let Some(using_list) = &del.using {
        for twj in using_list {
            binder.bind_table_with_joins(twj, empty_env, &mut in_scope, &mut acc)?;
        }
    }
    if let Some(sel) = &del.selection {
        let check_cols = binder
            .schemas
            .is_some()
            .then_some((std::slice::from_ref(&in_scope), None));
        let del_env = ScopeEnv {
            ctes: &empty_ctes,
            outer_scope: std::slice::from_ref(&in_scope),
        };
        binder.bind_expr(sel, "WHERE", check_cols, del_env, &mut acc)?;
    }

    bind_returning(
        &mut binder,
        del.returning.as_deref(),
        &TableName::for_dialect(&target.table, dialect),
        ScopeEnv {
            ctes: &empty_ctes,
            outer_scope: std::slice::from_ref(&in_scope),
        },
        &mut acc,
    )?;
    let bound = binder.finish_transitive(acc);
    Ok(BoundWriteStatement {
        target,
        column_refs: bound.column_refs,
        insert_columns: None,
        op: SqlWriteOp::Delete,
        scope_probe,
        referenced_tables: bound.referenced_tables,
        referenced_qualified_tables: bound.referenced_qualified_tables,
    })
}

fn eval_pure_sql_literal(expr: &Expr) -> Option<SqlScalar> {
    let wire_val = match expr {
        Expr::Nested(inner) => return eval_pure_sql_literal(inner),
        Expr::Value(val) => match val {
            Value::Null => serde_json::Value::Null,
            Value::Boolean(b) => serde_json::Value::Bool(*b),
            Value::SingleQuotedString(s) => serde_json::Value::String(s.clone()),
            Value::HexStringLiteral(hex) => {
                if hex.len() % 2 != 0 {
                    return None;
                }
                let mut bytes = Vec::with_capacity(hex.len() / 2);
                for idx in (0..hex.len()).step_by(2) {
                    bytes.push(u8::from_str_radix(&hex[idx..idx + 2], 16).ok()?);
                }
                serde_json::Value::String(portia_sql_types::format_sql_blob_cell(&bytes))
            }
            Value::Number(raw, _) => {
                if let Ok(i) = raw.parse::<i64>() {
                    serde_json::Value::from(i)
                } else if let Ok(u) = raw.parse::<u64>() {
                    serde_json::Value::from(u)
                } else {
                    let f = raw.parse::<f64>().ok()?;
                    serde_json::Value::Number(serde_json::Number::from_f64(f)?)
                }
            }
            _ => return None,
        },
        Expr::UnaryOp {
            op: op @ (UnaryOperator::Minus | UnaryOperator::Plus),
            expr: inner,
        } => {
            let neg = matches!(op, UnaryOperator::Minus);
            match eval_pure_sql_literal(inner)? {
                SqlScalar::Int(n) => {
                    let signed = if neg { n.checked_neg()? } else { n };
                    serde_json::Value::from(signed)
                }
                SqlScalar::UInt(u) if neg => {
                    let i = i64::try_from(u).ok()?.checked_neg()?;
                    serde_json::Value::from(i)
                }
                SqlScalar::UInt(u) => serde_json::Value::from(u),
                SqlScalar::Real(r) => {
                    let f = if neg { -r.get() } else { r.get() };
                    serde_json::Value::Number(serde_json::Number::from_f64(f)?)
                }
                _ => return None,
            }
        }
        _ => return None,
    };
    let truncated = portia_runtime::truncate_wire_cell_value(&wire_val);
    SqlScalar::try_from(truncated).ok()
}

fn collect_conjunctive_eq_literals(expr: &Expr, dialect: SqlDialectKind, out: &mut Vec<(String, SqlScalar)>) {
    match expr {
        Expr::Nested(inner) => collect_conjunctive_eq_literals(inner, dialect, out),
        Expr::BinaryOp {
            left,
            op: BinaryOperator::And,
            right,
        } => {
            collect_conjunctive_eq_literals(left, dialect, out);
            collect_conjunctive_eq_literals(right, dialect, out);
        }
        Expr::BinaryOp {
            left,
            op: BinaryOperator::Eq,
            right,
        } => {
            let col_and_val = match (left.as_ref(), right.as_ref()) {
                (Expr::Identifier(id), rhs) => {
                    eval_pure_sql_literal(rhs).map(|v| (normalize_column_ident(id, dialect), v))
                }
                (Expr::CompoundIdentifier(ids), rhs) if !ids.is_empty() => eval_pure_sql_literal(rhs)
                    .map(|v| (normalize_column_ident(&ids[ids.len() - 1], dialect), v)),
                (lhs, Expr::Identifier(id)) => {
                    eval_pure_sql_literal(lhs).map(|v| (normalize_column_ident(id, dialect), v))
                }
                (lhs, Expr::CompoundIdentifier(ids)) if !ids.is_empty() => eval_pure_sql_literal(lhs)
                    .map(|v| (normalize_column_ident(&ids[ids.len() - 1], dialect), v)),
                _ => None,
            };
            if let Some((col, val)) = col_and_val {
                if !out.iter().any(|(c, _)| c.eq_ignore_ascii_case(&col)) {
                    out.push((col, val));
                }
            }
        }
        _ => {}
    }
}

/// Extract `TypedRelation` tuples grounded strictly in pure SQL literal values explicitly written
/// by `sql` (`INSERT ... VALUES (...)` or `UPDATE ... SET col = <lit> WHERE pk = <lit>`), plus
/// projections merging explicit literal `SET` assignments onto wire-observed rows in `observed_sources`
/// matching the `WHERE` equality keys (never exposing unseen database, default, or trigger columns).
#[must_use]
pub fn extract_dml_literal_write_relations(
    sql: &str,
    dialect: SqlDialectKind,
    schemas: &[TableSchema],
    observed_sources: &[TypedRelation],
) -> Vec<TypedRelation> {
    let Ok(stmts) = sqlparser::parser::Parser::parse_sql(dialect.sqlparser_dialect(), sql) else {
        return Vec::new();
    };
    let [stmt] = stmts.as_slice() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    match stmt {
        Statement::Insert(ins) => {
            let Some(source) = &ins.source else {
                return out;
            };
            let SetExpr::Values(values) = source.body.as_ref() else {
                return out;
            };
            if values.rows.is_empty() {
                return out;
            }
            let target_tbl = TableName::from_object_name_leaf(&ins.table_name, dialect);
            let col_names: Vec<String> = if !ins.columns.is_empty() {
                ins.columns
                    .iter()
                    .map(|id| normalize_column_ident(id, dialect))
                    .collect()
            } else if let Some(sc) = find_table_schema(schemas, &target_tbl, dialect) {
                sc.columns
                    .iter()
                    .filter(|c| {
                        dialect != SqlDialectKind::Sqlite
                            || c.generation.allows_explicit_insert_value()
                    })
                    .map(|c| normalize_schema_column_name(&c.name, dialect))
                    .collect()
            } else {
                return out;
            };
            let arity = col_names.len();
            if arity == 0 || values.rows.iter().any(|r| r.len() != arity) {
                return out;
            }
            let keep_positions: Vec<usize> = (0..arity)
                .filter(|&pos| {
                    values
                        .rows
                        .iter()
                        .all(|r| eval_pure_sql_literal(&r[pos]).is_some())
                })
                .collect();
            if keep_positions.is_empty() {
                return out;
            }
            let columns: Vec<String> = keep_positions
                .iter()
                .map(|&pos| col_names[pos].clone())
                .collect();
            let rows: Vec<Vec<SqlScalar>> = values
                .rows
                .iter()
                .map(|r| {
                    keep_positions
                        .iter()
                        .map(|&pos| eval_pure_sql_literal(&r[pos]).expect("checked is_some"))
                        .collect()
                })
                .collect();
            out.push(TypedRelation { columns, rows });
        }
        Statement::Update {
            assignments,
            selection,
            ..
        } => {
            let mut set_lits: Vec<(String, SqlScalar)> = Vec::new();
            for assign in assignments {
                if let AssignmentTarget::ColumnName(obj_name) = &assign.target {
                    if let Some(leaf) = ast_object_name_leaf_ident(obj_name) {
                        if let Some(val) = eval_pure_sql_literal(&assign.value) {
                            let col = normalize_column_ident(leaf, dialect);
                            if !set_lits.iter().any(|(c, _)| c.eq_ignore_ascii_case(&col)) {
                                set_lits.push((col, val));
                            }
                        }
                    }
                }
            }
            let mut where_lits: Vec<(String, SqlScalar)> = Vec::new();
            if let Some(sel) = selection {
                collect_conjunctive_eq_literals(sel, dialect, &mut where_lits);
            }
            let mut combined = set_lits.clone();
            for (wcol, wval) in &where_lits {
                if !combined.iter().any(|(c, _)| c.eq_ignore_ascii_case(wcol)) {
                    combined.push((wcol.clone(), wval.clone()));
                }
            }
            if !combined.is_empty() {
                out.push(TypedRelation {
                    columns: combined.iter().map(|(c, _)| c.clone()).collect(),
                    rows: vec![combined.into_iter().map(|(_, v)| v).collect()],
                });
            }
            if !where_lits.is_empty() && !set_lits.is_empty() {
                for src in observed_sources {
                    let Some(where_idxs) = where_lits
                        .iter()
                        .map(|(wcol, wval)| {
                            src.columns
                                .iter()
                                .position(|c| c.eq_ignore_ascii_case(wcol))
                                .map(|idx| (idx, wval))
                        })
                        .collect::<Option<Vec<_>>>()
                    else {
                        continue;
                    };
                    let matching_rows: Vec<&Vec<SqlScalar>> = src
                        .rows
                        .iter()
                        .filter(|row| {
                            where_idxs
                                .iter()
                                .all(|(idx, wval)| row[*idx].approx_eq(wval, 1e-6))
                        })
                        .collect();
                    if matching_rows.is_empty() {
                        continue;
                    }
                    let mut merged_cols = src.columns.clone();
                    let mut extra_set = Vec::new();
                    for (scol, sval) in &set_lits {
                        if !merged_cols.iter().any(|c| c.eq_ignore_ascii_case(scol)) {
                            merged_cols.push(scol.clone());
                            extra_set.push(sval.clone());
                        }
                    }
                    let mut merged_rows = Vec::with_capacity(matching_rows.len());
                    for base_row in matching_rows {
                        let mut updated = base_row.clone();
                        for (idx, col_name) in src.columns.iter().enumerate() {
                            if let Some((_, new_val)) = set_lits
                                .iter()
                                .find(|(scol, _)| scol.eq_ignore_ascii_case(col_name))
                            {
                                updated[idx] = new_val.clone();
                            }
                        }
                        updated.extend(extra_set.iter().cloned());
                        merged_rows.push(updated);
                    }
                    out.push(TypedRelation {
                        columns: merged_cols,
                        rows: merged_rows,
                    });
                }
            }
        }
        _ => {}
    }
    out
}
