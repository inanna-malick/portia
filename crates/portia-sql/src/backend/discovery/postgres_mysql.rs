//! Canonical PostgreSQL and MySQL schema discovery via `sea-schema` + `information_schema`
//! (populating columns, approximate row counts, foreign keys, `CHECK` constraints, and views).

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use portia_core::domain::ForeignKeyEdge;
use portia_core::{ColumnConstraint, ColumnSchema, TableSchema};
use sea_schema::mysql::def::ColumnKey as MySqlColumnKey;
use sqlx::{MySqlPool, PgPool};

use crate::backend::SqlDialectKind;

use super::type_norm::{
    append_view_schemas, map_mysql_fk_rule, map_pg_fk_rule, normalize_sea_mysql_type,
    normalize_sea_postgres_type,
};

pub(super) async fn discover_postgres_schemas(
    pool: &PgPool,
    include_counts: bool,
    include_views: bool,
) -> Result<Vec<TableSchema>> {
    let pg_schema: String = sqlx::query_scalar("SELECT COALESCE(current_schema(), 'public')")
        .fetch_one(pool)
        .await?;
    let approx_counts: BTreeMap<String, i64> = if include_counts {
        sqlx::query_as(
            "SELECT c.relname, GREATEST(c.reltuples::bigint, 0) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = $1",
        )
        .bind(&pg_schema)
        .fetch_all(pool)
        .await?
        .into_iter()
        .collect()
    } else {
        BTreeMap::new()
    };

    let discovered = sea_schema::postgres::discovery::SchemaDiscovery::new(pool.clone(), &pg_schema)
        .discover()
        .await?;
    let mut out = Vec::with_capacity(discovered.tables.len());
    for tdef in discovered.tables {
        let pk_cols: BTreeSet<&str> = tdef
            .primary_key_constraints
            .iter()
            .flat_map(|pk| pk.columns.iter().map(String::as_str))
            .collect();
        let cols = tdef
            .columns
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let is_pk = pk_cols.contains(c.name.as_str());
                ColumnSchema::with_cid(
                    i as i64,
                    c.name.clone(),
                    normalize_sea_postgres_type(&c.col_type),
                    ColumnConstraint::from_pk_and_notnull(is_pk, c.not_null.is_some()),
                )
                .with_has_default(c.default.is_some())
            })
            .collect();
        let mut fks: Vec<ForeignKeyEdge> = tdef
            .reference_constraints
            .iter()
            .flat_map(|fk| {
                let rule = map_pg_fk_rule(fk.on_delete.as_ref());
                let (ct, pt) = (tdef.info.name.clone(), fk.table.clone());
                fk.columns
                    .iter()
                    .zip(fk.foreign_columns.iter())
                    .map(move |(cc, pc)| ForeignKeyEdge {
                        child_table: ct.clone(),
                        child_fk_column: cc.clone(),
                        parent_table: pt.clone(),
                        parent_pk_column: pc.clone(),
                        on_delete: rule,
                    })
            })
            .collect();
        fks.sort();
        let checks: Vec<String> = tdef
            .check_constraints
            .into_iter()
            .map(|chk| chk.expr)
            .collect();
        let cnt = approx_counts.get(&tdef.info.name).copied().unwrap_or(0);
        out.push(
            TableSchema::new(tdef.info.name, cols)
                .with_row_count(cnt.max(0) as usize)
                .with_foreign_keys(fks)
                .with_check_constraints(checks),
        );
    }

    if include_views {
        let view_cols: Vec<(String, String, String, bool)> = sqlx::query_as(
            "SELECT c.table_name, c.column_name, CASE WHEN c.data_type IN ('USER-DEFINED', 'ARRAY') THEN 'TEXT' ELSE c.data_type END, (c.is_nullable = 'NO') FROM information_schema.tables t JOIN information_schema.columns c ON t.table_schema = c.table_schema AND t.table_name = c.table_name WHERE t.table_schema = $1 AND t.table_type = 'VIEW' ORDER BY c.table_name, c.ordinal_position",
        )
        .bind(&pg_schema)
        .fetch_all(pool)
        .await?;
        append_view_schemas(&mut out, view_cols, SqlDialectKind::Postgres);
    }

    out.sort_by(|a, b| a.table_name.cmp(&b.table_name));
    Ok(out)
}

pub(super) async fn discover_mysql_schemas(
    pool: &MySqlPool,
    include_counts: bool,
    include_views: bool,
) -> Result<Vec<TableSchema>> {
    let db_name: String = sqlx::query_scalar("SELECT COALESCE(DATABASE(), '')")
        .fetch_one(pool)
        .await?;
    let approx_counts: BTreeMap<String, i64> = if include_counts {
        sqlx::query_as(
            "SELECT TABLE_NAME, CAST(COALESCE(TABLE_ROWS, 0) AS SIGNED) FROM information_schema.tables WHERE TABLE_SCHEMA = ? AND TABLE_TYPE = 'BASE TABLE'",
        )
        .bind(&db_name)
        .fetch_all(pool)
        .await?
        .into_iter()
        .collect()
    } else {
        BTreeMap::new()
    };

    let check_rows: Vec<(String, String)> = sqlx::query_as(
        "SELECT tc.TABLE_NAME, cc.CHECK_CLAUSE FROM information_schema.TABLE_CONSTRAINTS tc JOIN information_schema.CHECK_CONSTRAINTS cc ON tc.CONSTRAINT_SCHEMA = cc.CONSTRAINT_SCHEMA AND tc.CONSTRAINT_NAME = cc.CONSTRAINT_NAME WHERE tc.TABLE_SCHEMA = ? AND tc.CONSTRAINT_TYPE = 'CHECK' ORDER BY tc.TABLE_NAME, tc.CONSTRAINT_NAME",
    )
    .bind(&db_name)
    .fetch_all(pool)
    .await
    .unwrap_or_default();
    let mut checks_by_table: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (tbl, expr) in check_rows {
        checks_by_table.entry(tbl).or_default().push(expr);
    }

    let discovered = sea_schema::mysql::discovery::SchemaDiscovery::new(pool.clone(), &db_name)
        .discover()
        .await?;
    let mut out = Vec::with_capacity(discovered.tables.len());
    for tdef in discovered.tables {
        let mut pk_cols: BTreeSet<String> = tdef
            .indexes
            .iter()
            .filter(|idx| idx.name.eq_ignore_ascii_case("PRIMARY"))
            .flat_map(|idx| idx.parts.iter().map(|p| p.column.to_lowercase()))
            .collect();
        for c in &tdef.columns {
            if c.key == MySqlColumnKey::Primary {
                pk_cols.insert(c.name.to_lowercase());
            }
        }
        let cols = tdef
            .columns
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let is_pk = pk_cols.contains(&c.name.to_lowercase());
                ColumnSchema::with_cid(
                    i as i64,
                    c.name.clone(),
                    normalize_sea_mysql_type(&c.col_type),
                    ColumnConstraint::from_pk_and_notnull(is_pk, !c.null),
                )
                .with_has_default(c.default.is_some())
            })
            .collect();
        let mut fks: Vec<ForeignKeyEdge> = tdef
            .foreign_keys
            .iter()
            .flat_map(|fk| {
                let rule = map_mysql_fk_rule(&fk.on_delete);
                let (ct, pt) = (tdef.info.name.clone(), fk.referenced_table.clone());
                fk.columns
                    .iter()
                    .zip(fk.referenced_columns.iter())
                    .map(move |(cc, pc)| ForeignKeyEdge {
                        child_table: ct.clone(),
                        child_fk_column: cc.clone(),
                        parent_table: pt.clone(),
                        parent_pk_column: pc.clone(),
                        on_delete: rule,
                    })
            })
            .collect();
        fks.sort();
        let checks = checks_by_table.remove(&tdef.info.name).unwrap_or_default();
        let cnt = approx_counts.get(&tdef.info.name).copied().unwrap_or(0);
        out.push(
            TableSchema::new(tdef.info.name, cols)
                .with_row_count(cnt.max(0) as usize)
                .with_foreign_keys(fks)
                .with_check_constraints(checks),
        );
    }

    if include_views {
        let view_cols: Vec<(String, String, String, bool)> = sqlx::query_as(
            "SELECT c.TABLE_NAME, c.COLUMN_NAME, c.DATA_TYPE, (c.IS_NULLABLE = 'NO') FROM information_schema.tables t JOIN information_schema.columns c ON t.TABLE_SCHEMA = c.TABLE_SCHEMA AND t.TABLE_NAME = c.TABLE_NAME WHERE t.TABLE_SCHEMA = ? AND t.TABLE_TYPE = 'VIEW' ORDER BY c.TABLE_NAME, c.ORDINAL_POSITION",
        )
        .bind(&db_name)
        .fetch_all(pool)
        .await?;
        append_view_schemas(&mut out, view_cols, SqlDialectKind::MySql);
    }

    out.sort_by(|a, b| a.table_name.cmp(&b.table_name));
    Ok(out)
}
