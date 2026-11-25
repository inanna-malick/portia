//! Canonical PostgreSQL and MySQL schema discovery via `sea-schema` + `information_schema`
//! (populating columns, approximate row counts, outgoing/incoming foreign keys, `CHECK`/`UNIQUE`
//! constraints, triggers, and view definitions).

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use portia_core::domain::ForeignKeyEdge;
use portia_core::{ColumnConstraint, ColumnSchema, RelationKind, TableSchema};
use sea_schema::mysql::def::ColumnKey as MySqlColumnKey;
use sqlx::{MySqlPool, PgPool};

use crate::backend::SqlDialectKind;

use super::type_norm::{
    append_view_schemas, map_mysql_fk_rule, map_pg_fk_rule, normalize_sea_mysql_type,
    normalize_sea_postgres_type,
};

fn compact_ws(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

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

    let pg_index_uniques: Vec<(String, String, Vec<String>)> = sqlx::query_as(
        "SELECT t.relname, i.relname, array_agg(a.attname::text ORDER BY u.ord) \
         FROM pg_index ix \
         JOIN pg_class t ON t.oid = ix.indrelid \
         JOIN pg_class i ON i.oid = ix.indexrelid \
         JOIN pg_namespace n ON n.oid = t.relnamespace \
         JOIN LATERAL unnest(ix.indkey) WITH ORDINALITY AS u(attnum, ord) ON u.ord <= ix.indnkeyatts \
         JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = u.attnum AND a.attnum > 0 \
         WHERE n.nspname = $1 AND ix.indisunique AND NOT ix.indisprimary AND ix.indpred IS NULL AND ix.indexprs IS NULL \
         GROUP BY t.relname, i.relname \
         ORDER BY t.relname, i.relname",
    )
    .bind(&pg_schema)
    .fetch_all(pool)
    .await?;
    let mut uniques_by_table: BTreeMap<String, Vec<Vec<String>>> = BTreeMap::new();
    for (tbl, _idx_name, cols) in pg_index_uniques {
        if !cols.is_empty() {
            uniques_by_table.entry(tbl).or_default().push(cols);
        }
    }

    let pg_triggers: Vec<(String, String, String, String, String)> = sqlx::query_as(
        "SELECT event_object_table, trigger_name, action_timing, event_manipulation, action_statement \
         FROM information_schema.triggers \
         WHERE event_object_schema = $1 \
         ORDER BY event_object_table, trigger_name, event_manipulation",
    )
    .bind(&pg_schema)
    .fetch_all(pool)
    .await?;
    let mut triggers_by_table: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (tbl, name, timing, manip, stmt) in pg_triggers {
        triggers_by_table
            .entry(tbl)
            .or_default()
            .push(compact_ws(&format!("{name}: {timing} {manip} {stmt}")));
    }

    let discovered =
        sea_schema::postgres::discovery::SchemaDiscovery::new(pool.clone(), &pg_schema)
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
                .with_generation(if c.default.is_some() {
                    portia_core::ColumnGenerationPolicy::DefaultExpr
                } else {
                    portia_core::ColumnGenerationPolicy::None
                })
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
        let mut uniques: Vec<Vec<String>> =
            uniques_by_table.remove(&tdef.info.name).unwrap_or_default();
        for uc in tdef.unique_constraints {
            if !uc.columns.is_empty() {
                uniques.push(uc.columns);
            }
        }
        uniques.sort();
        uniques.dedup();
        let mut triggers = triggers_by_table
            .remove(&tdef.info.name)
            .unwrap_or_default();
        triggers.dedup();
        let cnt = approx_counts.get(&tdef.info.name).copied().unwrap_or(0);
        out.push(
            TableSchema::new(tdef.info.name, cols)
                .with_row_count(cnt.max(0) as usize)
                .with_foreign_keys(fks)
                .with_check_constraints(checks)
                .with_unique_constraints(uniques)
                .with_triggers(triggers),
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

        let view_defs: Vec<(String, String)> = sqlx::query_as(
            "SELECT table_name, COALESCE(view_definition, '') FROM information_schema.views WHERE table_schema = $1",
        )
        .bind(&pg_schema)
        .fetch_all(pool)
        .await?;
        let defs_by_name: BTreeMap<String, String> = view_defs
            .into_iter()
            .map(|(n, d)| (n, compact_ws(&d)))
            .filter(|(_, d)| !d.is_empty())
            .collect();
        for s in &mut out {
            if s.relation_kind == RelationKind::View {
                if let Some(def) = defs_by_name.get(&s.table_name) {
                    s.view_definition = Some(def.clone());
                }
                if let Some(mut trigs) = triggers_by_table.remove(&s.table_name) {
                    trigs.dedup();
                    s.triggers = trigs;
                }
            }
        }
    }

    super::populate_incoming_referenced_by(&mut out, SqlDialectKind::Postgres);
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
    .await?;
    let mut checks_by_table: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (tbl, expr) in check_rows {
        checks_by_table.entry(tbl).or_default().push(expr);
    }

    let mysql_triggers: Vec<(String, String, String, String, String)> = sqlx::query_as(
        "SELECT EVENT_OBJECT_TABLE, TRIGGER_NAME, ACTION_TIMING, EVENT_MANIPULATION, ACTION_STATEMENT \
         FROM information_schema.triggers \
         WHERE EVENT_OBJECT_SCHEMA = ? \
         ORDER BY EVENT_OBJECT_TABLE, TRIGGER_NAME",
    )
    .bind(&db_name)
    .fetch_all(pool)
    .await?;
    let mut triggers_by_table: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (tbl, name, timing, manip, stmt) in mysql_triggers {
        triggers_by_table
            .entry(tbl)
            .or_default()
            .push(compact_ws(&format!("{name}: {timing} {manip} {stmt}")));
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
        let mut uniques: Vec<Vec<String>> = tdef
            .indexes
            .iter()
            .filter(|idx| {
                idx.unique && !idx.name.eq_ignore_ascii_case("PRIMARY") && !idx.parts.is_empty()
            })
            .map(|idx| idx.parts.iter().map(|p| p.column.clone()).collect())
            .collect();
        uniques.sort();
        uniques.dedup();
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
                .with_generation(if c.default.is_some() {
                    portia_core::ColumnGenerationPolicy::DefaultExpr
                } else {
                    portia_core::ColumnGenerationPolicy::None
                })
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
        let mut triggers = triggers_by_table
            .remove(&tdef.info.name)
            .unwrap_or_default();
        triggers.dedup();
        let cnt = approx_counts.get(&tdef.info.name).copied().unwrap_or(0);
        out.push(
            TableSchema::new(tdef.info.name, cols)
                .with_row_count(cnt.max(0) as usize)
                .with_foreign_keys(fks)
                .with_check_constraints(checks)
                .with_unique_constraints(uniques)
                .with_triggers(triggers),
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

        let view_defs: Vec<(String, String)> = sqlx::query_as(
            "SELECT TABLE_NAME, COALESCE(VIEW_DEFINITION, '') FROM information_schema.views WHERE TABLE_SCHEMA = ?",
        )
        .bind(&db_name)
        .fetch_all(pool)
        .await?;
        let defs_by_name: BTreeMap<String, String> = view_defs
            .into_iter()
            .map(|(n, d)| (n, compact_ws(&d)))
            .filter(|(_, d)| !d.is_empty())
            .collect();
        for s in &mut out {
            if s.relation_kind == RelationKind::View {
                if let Some(def) = defs_by_name.get(&s.table_name) {
                    s.view_definition = Some(def.clone());
                }
                if let Some(mut trigs) = triggers_by_table.remove(&s.table_name) {
                    trigs.dedup();
                    s.triggers = trigs;
                }
            }
        }
    }

    super::populate_incoming_referenced_by(&mut out, SqlDialectKind::MySql);
    out.sort_by(|a, b| a.table_name.cmp(&b.table_name));
    Ok(out)
}
