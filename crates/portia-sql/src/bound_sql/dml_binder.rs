//! Single-pass `INSERT`, `UPDATE`, and `DELETE` target, [`WriteScopeProbe`], and optional
//! [`TableSchema`] binder (`bound_sql::dml_binder`).

use std::collections::{BTreeMap, BTreeSet};

use portia_core::TableSchema;
use sqlparser::ast::{
    Assignment, AssignmentTarget, Delete, Expr, FromTable, Insert, TableFactor, TableWithJoins,
};

use crate::backend::SqlDialectKind;
use crate::TableName;

use super::expr_binder::{
    ast_object_name_leaf, ensure_ident_not_unquoted_reserved,
    ensure_object_name_not_unquoted_reserved, find_table_schema, ScopeEnv,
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
        TableFactor::Table { name, .. } => {
            Ok(Some(QualifiedTableRef::from_object_name_checked(name, dialect)?))
        }
        TableFactor::NestedJoin { table_with_joins, .. } => {
            extract_dml_target_from_table_factor(&table_with_joins.relation, dialect)
        }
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

pub(super) fn bind_insert_ast(
    ins: &Insert,
    dialect: SqlDialectKind,
    schemas: Option<&[TableSchema]>,
) -> Result<BoundWriteStatement, SqlBindError> {
    if insert_has_destructive_conflict_clause(ins) {
        return Err(SqlBindError::DestructiveUpsert);
    }
    let target = QualifiedTableRef::from_object_name_checked(&ins.table_name, dialect)?;
    let target_tbl = TableName::from_object_name_leaf(&ins.table_name, dialect);

    if let Some(sc_list) = schemas {
        let Some(target_sc) = find_table_schema(sc_list, &target_tbl, dialect) else {
            return Err(SqlBindError::Schema(format!("Unknown table `{target_tbl}` in INSERT INTO")));
        };
        let valid_cols: BTreeSet<String> = target_sc
            .columns
            .iter()
            .map(|c| c.name.to_ascii_lowercase())
            .collect();
        let mut seen_insert_cols = BTreeSet::new();
        for col_ident in &ins.columns {
            ensure_ident_not_unquoted_reserved(col_ident, dialect, "INSERT INTO")?;
            let col_raw = col_ident.value.to_ascii_lowercase();
            if !valid_cols.contains(&col_raw) {
                return Err(SqlBindError::Schema(format!(
                    "Hallucinated column `{col_raw}` in INSERT INTO column list for table `{}` (valid: {:?})",
                    target_sc.table_name, valid_cols
                )));
            }
            if !seen_insert_cols.insert(col_raw.clone()) {
                return Err(SqlBindError::Schema(format!(
                    "Duplicate column `{col_raw}` in INSERT INTO column list for table `{}`",
                    target_sc.table_name
                )));
            }
        }
    }

    let mut referenced_tables = BTreeSet::from([target_tbl]);
    if let Some(source) = &ins.source {
        let mut binder = QueryBinder::new(dialect, schemas);
        let empty_ctes = BTreeMap::new();
        let src_acc = binder.bind_query_scoped(source, ScopeEnv { ctes: &empty_ctes, outer_scope: &[] })?;
        referenced_tables.extend(binder.finish_transitive(src_acc).referenced_tables);
    }

    Ok(BoundWriteStatement {
        target,
        op: SqlWriteOp::Insert,
        scope_probe: WriteScopeProbe::InsertNoPrecheck,
        referenced_tables,
    })
}

pub(super) fn bind_update_ast(
    table: &TableWithJoins,
    assignments: &[Assignment],
    from: Option<&TableWithJoins>,
    selection: Option<&Expr>,
    dialect: SqlDialectKind,
    schemas: Option<&[TableSchema]>,
) -> Result<BoundWriteStatement, SqlBindError> {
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

    let mut binder = QueryBinder::new(dialect, schemas);
    let empty_ctes = BTreeMap::new();
    let empty_env = ScopeEnv { ctes: &empty_ctes, outer_scope: &[] };
    let mut acc = QueryScopeAcc::default();
    let mut in_scope = Vec::new();
    let mut has_untracked = false;

    binder.bind_table_factor(&table.relation, empty_env, &mut in_scope, &mut has_untracked, &mut acc)?;
    let target_sc = in_scope.first().map(|(_, sc)| *sc);
    for join in &table.joins {
        binder.bind_table_factor(&join.relation, empty_env, &mut in_scope, &mut has_untracked, &mut acc)?;
    }
    if let Some(from_twj) = from {
        binder.bind_table_with_joins(from_twj, empty_env, &mut in_scope, &mut has_untracked, &mut acc)?;
    }

    let upd_env = ScopeEnv { ctes: &empty_ctes, outer_scope: &in_scope };
    if let Some(sc) = target_sc {
        if assignments.is_empty() {
            return Err(SqlBindError::Schema(format!(
                "Empty SET assignment list in UPDATE for table `{}`",
                sc.table_name
            )));
        }
        let valid_cols: BTreeSet<String> = sc.columns.iter().map(|c| c.name.to_ascii_lowercase()).collect();
        let mut seen_set_cols = BTreeSet::new();
        let col_chk = (!has_untracked).then_some((&in_scope[..], None));
        for assign in assignments {
            let col_raw = match &assign.target {
                AssignmentTarget::ColumnName(obj_name) => {
                    ensure_object_name_not_unquoted_reserved(obj_name, dialect, "SET")?;
                    ast_object_name_leaf(obj_name).to_ascii_lowercase()
                }
                AssignmentTarget::Tuple(objs) => {
                    for o in objs {
                        ensure_object_name_not_unquoted_reserved(o, dialect, "SET")?;
                    }
                    objs.first().map(|o| ast_object_name_leaf(o).to_ascii_lowercase()).unwrap_or_default()
                }
            };
            if !valid_cols.contains(&col_raw) {
                return Err(SqlBindError::Schema(format!(
                    "Hallucinated column `{col_raw}` in SET clause for table `{}` (valid: {:?})",
                    sc.table_name, valid_cols
                )));
            }
            if !seen_set_cols.insert(col_raw.clone()) {
                return Err(SqlBindError::Schema(format!(
                    "Duplicate SET assignment to column `{col_raw}` in table `{}`",
                    sc.table_name
                )));
            }
            binder.bind_expr(&assign.value, "SET", col_chk, upd_env, &mut acc)?;
        }
        if let Some(sel) = selection {
            binder.bind_expr(sel, "WHERE", col_chk, upd_env, &mut acc)?;
        }
    } else {
        for assign in assignments {
            binder.bind_expr(&assign.value, "SET", None, empty_env, &mut acc)?;
        }
        if let Some(sel) = selection {
            binder.bind_expr(sel, "WHERE", None, empty_env, &mut acc)?;
        }
    }

    Ok(BoundWriteStatement {
        target,
        op: SqlWriteOp::Update,
        scope_probe,
        referenced_tables: binder.finish_transitive(acc).referenced_tables,
    })
}

pub(super) fn bind_delete_ast(
    del: &Delete,
    dialect: SqlDialectKind,
    schemas: Option<&[TableSchema]>,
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
        return Err(SqlBindError::InvalidDmlTarget("multi-target DELETE is not permitted".to_string()));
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
    let empty_ctes = BTreeMap::new();
    let empty_env = ScopeEnv { ctes: &empty_ctes, outer_scope: &[] };
    let mut acc = QueryScopeAcc::default();
    let mut in_scope = Vec::new();
    let mut has_untracked = false;
    for twj in list {
        binder.bind_table_with_joins(twj, empty_env, &mut in_scope, &mut has_untracked, &mut acc)?;
    }
    if let Some(using_list) = &del.using {
        for twj in using_list {
            binder.bind_table_with_joins(twj, empty_env, &mut in_scope, &mut has_untracked, &mut acc)?;
        }
    }
    if let Some(sel) = &del.selection {
        let check_cols = (binder.schemas.is_some() && !has_untracked).then_some((&in_scope[..], None));
        let del_env = ScopeEnv { ctes: &empty_ctes, outer_scope: &in_scope };
        binder.bind_expr(sel, "WHERE", check_cols, del_env, &mut acc)?;
    }

    Ok(BoundWriteStatement {
        target,
        op: SqlWriteOp::Delete,
        scope_probe,
        referenced_tables: binder.finish_transitive(acc).referenced_tables,
    })
}
