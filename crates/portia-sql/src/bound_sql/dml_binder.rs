//! Single-pass `INSERT`, `UPDATE`, and `DELETE` target, [`WriteScopeProbe`], and optional
//! [`TableSchema`] binder (`bound_sql::dml_binder`).

use std::collections::{BTreeMap, BTreeSet};

use portia_core::TableSchema;
use sqlparser::ast::{
    Assignment, AssignmentTarget, Delete, Expr, FromTable, Ident, Insert, SelectItem, TableFactor,
    TableWithJoins,
};

use crate::backend::SqlDialectKind;
use crate::TableName;

use super::expr_binder::{
    ast_object_name_leaf_ident, ensure_ident_not_unquoted_reserved,
    ensure_object_name_not_unquoted_reserved, find_table_schema, normalize_column_ident,
    normalize_schema_column_name, schema_has_column_ident, BoundRelationCols, ScopeEnv,
};
use super::query_binder::{QueryBinder, QueryScopeAcc};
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
    if let Some(sc_list) = schemas {
        let Some(target_sc) = find_table_schema(sc_list, &target_tbl, dialect) else {
            return Err(SqlBindError::Schema(format!(
                "Unknown table `{target_tbl}` in INSERT INTO"
            )));
        };
        target_schema = Some(target_sc);
        let mut seen_insert_cols = BTreeSet::new();
        for col_ident in &ins.columns {
            ensure_ident_not_unquoted_reserved(col_ident, dialect, "INSERT INTO")?;
            check_dml_column_ident(
                col_ident,
                target_sc,
                dialect,
                &mut seen_insert_cols,
                "INSERT INTO column list",
            )?;
        }
        if ins.columns.is_empty() && !target_sc.columns.is_empty() {
            expected_arity = Some(target_sc.columns.len());
            if ins.source.is_some() {
                acc.column_refs.extend(target_sc.columns.iter().map(|col| {
                    (
                        target_tbl.clone(),
                        Some(normalize_schema_column_name(&col.name, dialect)),
                    )
                }));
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
        let (src_acc, (_, src_arity)) = binder.bind_query_scoped_with_proj(
            source,
            ScopeEnv {
                ctes: &ctes,
                outer_scope: &[],
            },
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
    let scope = [(
        target_alias,
        target_schema.map_or(
            BoundRelationCols::OpaqueDerived,
            BoundRelationCols::Physical,
        ),
    )];
    bind_returning(
        &mut binder,
        ins.returning.as_deref(),
        &target_tbl,
        ScopeEnv {
            ctes: &ctes,
            outer_scope: &scope,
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
    let mut in_scope = Vec::new();

    binder.bind_table_with_joins(table, empty_env, &mut in_scope, &mut acc)?;
    let target_sc = in_scope.first().and_then(|(_, rel)| rel.physical_schema());
    if let Some(from_twj) = from {
        binder.bind_table_with_joins(from_twj, empty_env, &mut in_scope, &mut acc)?;
    }

    let upd_env = ScopeEnv {
        ctes: &empty_ctes,
        outer_scope: &in_scope,
    };
    let target_tbl = TableName::for_dialect(&target.table, dialect);
    let target_alias = in_scope.first().map(|(k, _)| k.clone());
    if let Some(sc) = target_sc {
        if assignments.is_empty() {
            return Err(SqlBindError::Schema(format!(
                "Empty SET assignment list in UPDATE for table `{}`",
                sc.table_name
            )));
        }
        let mut seen_set_cols = BTreeSet::new();
        let col_chk = Some((&in_scope[..], None));
        for assign in assignments {
            match &assign.target {
                AssignmentTarget::ColumnName(obj_name) => {
                    ensure_object_name_not_unquoted_reserved(obj_name, dialect, "SET")?;
                    validate_set_target_qualifier(
                        obj_name,
                        &target_tbl,
                        target_alias.as_ref(),
                        dialect,
                    )?;
                    if let Some(leaf) = ast_object_name_leaf_ident(obj_name) {
                        check_dml_column_ident(
                            leaf,
                            sc,
                            dialect,
                            &mut seen_set_cols,
                            "SET clause",
                        )?;
                    }
                }
                AssignmentTarget::Tuple(objs) => {
                    for o in objs {
                        ensure_object_name_not_unquoted_reserved(o, dialect, "SET")?;
                        validate_set_target_qualifier(
                            o,
                            &target_tbl,
                            target_alias.as_ref(),
                            dialect,
                        )?;
                        if let Some(leaf) = ast_object_name_leaf_ident(o) {
                            check_dml_column_ident(
                                leaf,
                                sc,
                                dialect,
                                &mut seen_set_cols,
                                "SET clause",
                            )?;
                        }
                    }
                }
            }
            binder.bind_expr(&assign.value, "SET", col_chk, upd_env, &mut acc)?;
        }
        acc.column_refs.extend(
            seen_set_cols
                .into_iter()
                .map(|col| (target_tbl.clone(), Some(col))),
        );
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
    let mut in_scope = Vec::new();
    for twj in list {
        binder.bind_table_with_joins(twj, empty_env, &mut in_scope, &mut acc)?;
    }
    if let Some(using_list) = &del.using {
        for twj in using_list {
            binder.bind_table_with_joins(twj, empty_env, &mut in_scope, &mut acc)?;
        }
    }
    if let Some(sel) = &del.selection {
        let check_cols = binder.schemas.is_some().then_some((&in_scope[..], None));
        let del_env = ScopeEnv {
            ctes: &empty_ctes,
            outer_scope: &in_scope,
        };
        binder.bind_expr(sel, "WHERE", check_cols, del_env, &mut acc)?;
    }

    bind_returning(
        &mut binder,
        del.returning.as_deref(),
        &TableName::for_dialect(&target.table, dialect),
        ScopeEnv {
            ctes: &empty_ctes,
            outer_scope: &in_scope,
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
    })
}
