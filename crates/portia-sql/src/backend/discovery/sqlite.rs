//! Canonical SQLite catalog discovery (`sqlite_master`, `PRAGMA table_info`,
//! `PRAGMA foreign_key_list`, and `CHECK (...)` DDL extraction).
//!
//! Serves as the single source of truth for SQLite schema introspection across `backend`,
//! `grammar_trie`, `session`, and `relational_ast` (`0` duplicate `PRAGMA` stacks).

use std::collections::BTreeMap;

use anyhow::Result;
use portia_core::domain::{normalize_sql_type_name, ForeignKeyDeleteRule, ForeignKeyEdge};
use portia_core::{ColumnConstraint, ColumnSchema, RelationKind, TableSchema};
use sqlx::{Row, SqlitePool};

use crate::backend::SqlDialectKind;
use crate::engine::EngineError;

use super::type_norm::extract_sqlite_check_exprs_from_ddl;

async fn query_pragma_table_info_columns(
    pool: &SqlitePool,
    table_name: &str,
) -> std::result::Result<(Vec<ColumnSchema>, Option<String>), sqlx::Error> {
    let q = SqlDialectKind::Sqlite.quote_ident(table_name);
    let rows = sqlx::query(&format!("PRAGMA table_info({q})"))
        .fetch_all(pool)
        .await?;
    let mut cols = Vec::with_capacity(rows.len());
    let mut pk_cols: Vec<(i64, String)> = Vec::new();
    for r in rows {
        let cid: i64 = r.try_get(0)?;
        let col_name: String = r.try_get(1)?;
        let ctype: String = r.try_get(2).unwrap_or_default();
        let notnull = r.try_get::<i64, _>(3).unwrap_or(0) != 0;
        let has_default = r
            .try_get::<Option<String>, _>(4)
            .ok()
            .flatten()
            .is_some_and(|s| !s.trim().is_empty());
        let pk_idx = r.try_get::<i64, _>(5).unwrap_or(0);
        if pk_idx > 0 {
            pk_cols.push((pk_idx, col_name.clone()));
        }
        cols.push(
            ColumnSchema::with_cid(
                cid,
                col_name,
                normalize_sql_type_name(&ctype),
                ColumnConstraint::from_pk_and_notnull(pk_idx > 0, notnull),
            )
            .with_has_default(has_default),
        );
    }
    pk_cols.sort_by_key(|(idx, _)| *idx);
    let first_pk = pk_cols.into_iter().next().map(|(_, c)| c);
    Ok((cols, first_pk))
}

async fn resolve_implicit_parent_pk(
    pool: &SqlitePool,
    parent_table: &str,
    pk_cache: Option<&BTreeMap<String, Option<String>>>,
) -> Result<String> {
    if let Some(Some(pk)) = pk_cache.and_then(|m| m.get(&parent_table.to_lowercase())) {
        return Ok(pk.clone());
    }
    let (_, first_pk) = query_pragma_table_info_columns(pool, parent_table).await?;
    Ok(first_pk.unwrap_or_else(|| "rowid".to_string()))
}

async fn query_pragma_foreign_keys(
    pool: &SqlitePool,
    table_name: &str,
    pk_cache: Option<&BTreeMap<String, Option<String>>>,
) -> Result<Vec<ForeignKeyEdge>> {
    let q = SqlDialectKind::Sqlite.quote_ident(table_name);
    let fk_rows = sqlx::query(&format!("PRAGMA foreign_key_list({q})"))
        .fetch_all(pool)
        .await?;
    let mut fks = Vec::with_capacity(fk_rows.len());
    for r in fk_rows {
        let parent_table: String = r.try_get(2)?;
        let child_col: String = r.try_get(3)?;
        let parent_col = match r.try_get::<Option<String>, _>(4)?.filter(|s| !s.is_empty()) {
            Some(col) => col,
            None => resolve_implicit_parent_pk(pool, &parent_table, pk_cache).await?,
        };
        let on_delete_raw: String = r.try_get(6)?;
        let on_delete =
            ForeignKeyDeleteRule::parse_sqlite_spelling(&on_delete_raw).ok_or_else(|| {
                EngineError::SchemaIntrospection {
                    detail: format!(
                        "PRAGMA foreign_key_list({table_name}) reported unparseable ON DELETE action {on_delete_raw:?}"
                    ),
                }
            })?;
        fks.push(ForeignKeyEdge {
            child_table: table_name.to_string(),
            child_fk_column: child_col,
            parent_table,
            parent_pk_column: parent_col,
            on_delete,
        });
    }
    fks.sort();
    fks.dedup();
    Ok(fks)
}

pub(super) async fn discover_sqlite_schemas(
    pool: &SqlitePool,
    include_counts: bool,
    include_views: bool,
) -> Result<Vec<TableSchema>> {
    let master_sql = if include_views {
        "SELECT name, type, sql FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
    } else {
        "SELECT name, type, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    };
    let rels: Vec<(String, String, Option<String>)> =
        sqlx::query_as(master_sql).fetch_all(pool).await?;

    let mut by_name: BTreeMap<String, TableSchema> = BTreeMap::new();
    let mut pk_map: BTreeMap<String, Option<String>> = BTreeMap::new();

    for (name, kind, ddl_opt) in &rels {
        let is_view = kind.eq_ignore_ascii_case("view");
        let (cols, first_pk) = match query_pragma_table_info_columns(pool, name).await {
            Ok((cols, pk)) => {
                if is_view && cols.is_empty() {
                    continue;
                }
                (cols, pk)
            }
            Err(_) if is_view => continue,
            Err(err) => return Err(err.into()),
        };

        let cnt: i64 = if include_counts && !is_view {
            let q = SqlDialectKind::Sqlite.quote_ident(name);
            sqlx::query_scalar(&format!("SELECT COUNT(*) FROM (SELECT 1 FROM {q} LIMIT 100000)"))
                .fetch_one(pool)
                .await
                .unwrap_or(0)
        } else {
            0
        };

        let checks = if is_view {
            Vec::new()
        } else {
            ddl_opt
                .as_deref()
                .map(extract_sqlite_check_exprs_from_ddl)
                .unwrap_or_default()
        };

        pk_map.insert(name.to_lowercase(), first_pk);
        by_name.insert(
            name.clone(),
            TableSchema::new(name.clone(), cols)
                .with_relation_kind(if is_view {RelationKind::View} else {RelationKind::BaseTable})
                .with_row_count(cnt.max(0) as usize)
                .with_check_constraints(checks),
        );
    }

    for (name, kind, _) in &rels {
        if !kind.eq_ignore_ascii_case("table") {
            continue;
        }
        if by_name.contains_key(name) {
            let fks = query_pragma_foreign_keys(pool, name, Some(&pk_map)).await?;
            if let Some(s) = by_name.get_mut(name) {
                s.foreign_keys = fks;
            }
        }
    }

    Ok(by_name.into_values().collect())
}

pub(super) async fn discover_single_sqlite_schema(
    pool: &SqlitePool,
    table_name: &str,
) -> Result<TableSchema> {
    let (cols, _) = query_pragma_table_info_columns(pool, table_name).await?;
    if cols.is_empty() {
        return Ok(TableSchema::new(table_name, Vec::new()));
    }

    let master_entries: Vec<(String, String, Option<String>)> = sqlx::query_as(
        "SELECT name, type, sql FROM sqlite_master WHERE type IN ('table', 'view') AND lower(name) = lower(?1)",
    )
    .bind(table_name)
    .fetch_all(pool)
    .await?;

    let matched = master_entries
        .iter()
        .find(|(n, _, _)| n == table_name)
        .or_else(|| master_entries.first());

    let Some((_, kind, ddl_opt)) = matched else {
        return Ok(TableSchema::new(table_name, cols));
    };

    if kind.eq_ignore_ascii_case("view") {
        return Ok(TableSchema::new(table_name, cols).with_relation_kind(RelationKind::View));
    }

    let checks = ddl_opt
        .as_deref()
        .map(extract_sqlite_check_exprs_from_ddl)
        .unwrap_or_default();
    let fks = query_pragma_foreign_keys(pool, table_name, None).await?;
    Ok(TableSchema::new(table_name, cols)
        .with_foreign_keys(fks)
        .with_check_constraints(checks))
}
