//! Canonical SQLite catalog discovery (`sqlite_master`, `PRAGMA table_info`,
//! `PRAGMA foreign_key_list`, `PRAGMA index_list`/`index_info`, trigger & view DDL metadata,
//! `CREATE VIEW` computed column-type inference, and `CHECK (...)` DDL extraction).
//!
//! Serves as the single source of truth for SQLite schema introspection across `backend`,
//! `grammar_trie`, `session`, and `relational_ast` (`0` duplicate `PRAGMA` stacks).

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use crate::schema::{normalize_sql_type_name, ForeignKeyDeleteRule, ForeignKeyEdge};
use crate::schema::{ColumnConstraint, ColumnGenerationPolicy, ColumnSchema, RelationKind, TableRowCount, TableSchema};
use sqlx::{Row, SqlitePool};

use crate::backend::SqlDialectKind;
use crate::engine::EngineError;

use super::type_norm::{
    extract_sqlite_check_exprs_from_ddl, extract_sqlite_view_referenced_relations,
    infer_sqlite_view_column_types_from_ddl,
};

struct RawPragmaColumn {
    cid: i64,
    name: String,
    ctype: String,
    notnull: bool,
    default_expression: Option<String>,
    pk_idx: i64,
    hidden: i64,
}

#[must_use]
pub(crate) fn classify_sqlite_base_column_generation(
    without_rowid: bool,
    pk_col_count: usize,
    is_pk: bool,
    raw_ctype: &str,
    hidden: i64,
    has_default: bool,
) -> ColumnGenerationPolicy {
    match hidden {
        2 => ColumnGenerationPolicy::GeneratedExpression { stored: false },
        3 => ColumnGenerationPolicy::GeneratedExpression { stored: true },
        _ if !without_rowid
            && pk_col_count == 1
            && is_pk
            && raw_ctype.trim().eq_ignore_ascii_case("INTEGER") =>
        {
            ColumnGenerationPolicy::GeneratedByDefaultIdentity
        }
        _ if has_default => ColumnGenerationPolicy::DefaultExpr,
        _ => ColumnGenerationPolicy::None,
    }
}

async fn query_pragma_table_info_raw(
    pool: &SqlitePool,
    table_name: &str,
) -> std::result::Result<(Vec<RawPragmaColumn>, Vec<String>), sqlx::Error> {
    let q = SqlDialectKind::Sqlite.quote_ident(table_name);
    let rows = sqlx::query(&format!("PRAGMA table_xinfo({q})"))
        .fetch_all(pool)
        .await?;
    let mut cols = Vec::with_capacity(rows.len());
    let mut pk_cols: Vec<(i64, String)> = Vec::new();
    for r in rows {
        let hidden = r.try_get::<i64, _>(6).unwrap_or(0);
        // `hidden == 1` marks internal virtual-table shadow columns (e.g. FTS5); keep normal (`0`)
        // and virtual/stored generated (`2` / `3`) columns.
        if hidden == 1 {
            continue;
        }
        let cid: i64 = r.try_get(0)?;
        let col_name: String = r.try_get(1)?;
        let ctype: String = r.try_get(2).unwrap_or_default();
        let notnull = r.try_get::<i64, _>(3).unwrap_or(0) != 0;
        let default_expression: Option<String> = r.try_get(4)?;
        let pk_idx = r.try_get::<i64, _>(5).unwrap_or(0);
        if pk_idx > 0 {
            pk_cols.push((pk_idx, col_name.clone()));
        }
        cols.push(RawPragmaColumn {
            cid,
            name: col_name,
            ctype,
            notnull,
            default_expression,
            pk_idx,
            hidden,
        });
    }
    pk_cols.sort_by_key(|(idx, _)| *idx);
    Ok((cols, pk_cols.into_iter().map(|(_, name)| name).collect()))
}

fn materialize_base_columns(
    raw_cols: Vec<RawPragmaColumn>,
    without_rowid: bool,
) -> Vec<ColumnSchema> {
    let pk_col_count = raw_cols.iter().filter(|c| c.pk_idx > 0).count();
    raw_cols
        .into_iter()
        .map(|col| {
            let is_pk = col.pk_idx > 0;
            let generation = classify_sqlite_base_column_generation(
                without_rowid,
                pk_col_count,
                is_pk,
                &col.ctype,
                col.hidden,
                col.default_expression.is_some(),
            );
            ColumnSchema::with_cid(
                col.cid,
                col.name,
                normalize_sql_type_name(&col.ctype),
                ColumnConstraint::from_pk_and_notnull(is_pk, col.notnull),
            )
            .with_primary_key_ordinal(is_pk.then_some(col.pk_idx as usize))
            .with_generation(generation)
            .with_default_expression(col.default_expression)
        })
        .collect()
}

fn materialize_view_columns(
    raw_cols: Vec<RawPragmaColumn>,
    ddl_opt: Option<&str>,
    known_schemas: &BTreeMap<String, TableSchema>,
) -> Vec<ColumnSchema> {
    let inferred = if raw_cols.iter().any(|c| c.ctype.trim().is_empty()) {
        ddl_opt.and_then(|ddl| infer_sqlite_view_column_types_from_ddl(ddl, known_schemas))
    } else {
        None
    };
    raw_cols
        .into_iter()
        .enumerate()
        .map(|(idx, col)| {
            let col_type = if col.ctype.trim().is_empty() {
                inferred
                    .as_ref()
                    .and_then(|types| types.get(idx).copied().flatten())
                    .unwrap_or_else(|| normalize_sql_type_name(&col.ctype))
            } else {
                normalize_sql_type_name(&col.ctype)
            };
            ColumnSchema::with_cid(
                col.cid,
                col.name,
                col_type,
                ColumnConstraint::from_pk_and_notnull(col.pk_idx > 0, col.notnull),
            )
            .with_generation(if col.default_expression.is_some() {
                crate::schema::ColumnGenerationPolicy::DefaultExpr
            } else {
                crate::schema::ColumnGenerationPolicy::None
            })
            .with_default_expression(col.default_expression)
        })
        .collect()
}

async fn query_pragma_foreign_keys(
    pool: &SqlitePool,
    table_name: &str,
    pk_cache: &BTreeMap<String, Vec<String>>,
) -> Result<Vec<ForeignKeyEdge>> {
    let q = SqlDialectKind::Sqlite.quote_ident(table_name);
    let fk_rows = sqlx::query(&format!("PRAGMA foreign_key_list({q})"))
        .fetch_all(pool)
        .await?;
    let mut fks = Vec::with_capacity(fk_rows.len());
    for r in fk_rows {
        let constraint_id = Some(r.try_get::<i64, _>(0)?.to_string());
        let column_order = usize::try_from(r.try_get::<i64, _>(1)?)?;
        let parent_table: String = r.try_get(2)?;
        let child_col: String = r.try_get(3)?;
        let parent_col = match r.try_get::<Option<String>, _>(4)?.filter(|s| !s.is_empty()) {
            Some(col) => col,
            None => pk_cache.get(&parent_table.to_lowercase())
                .and_then(|keys| keys.get(column_order)).cloned()
                .unwrap_or_else(|| "rowid".to_string()),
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
            constraint_id,
            column_order,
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

async fn query_pragma_unique_constraints(
    pool: &SqlitePool,
    table_name: &str,
) -> Result<Vec<Vec<String>>> {
    let q = SqlDialectKind::Sqlite.quote_ident(table_name);
    let idx_rows = sqlx::query(&format!("PRAGMA index_list({q})"))
        .fetch_all(pool)
        .await?;
    let mut uniques = Vec::new();
    for r in idx_rows {
        let idx_name: String = r.try_get(1)?;
        let is_unique = r.try_get::<i64, _>(2).unwrap_or(0) != 0;
        let origin: String = r.try_get(3).unwrap_or_default();
        let is_partial = r.try_get::<i64, _>(4).unwrap_or(0) != 0;
        if !is_unique || origin.eq_ignore_ascii_case("pk") || is_partial {
            continue;
        }
        let idx_q = SqlDialectKind::Sqlite.quote_ident(&idx_name);
        let info_rows = sqlx::query(&format!("PRAGMA index_info({idx_q})"))
            .fetch_all(pool)
            .await?;
        let mut cols: Vec<(i64, String)> = Vec::with_capacity(info_rows.len());
        let mut has_expr_col = false;
        for ir in info_rows {
            let seqno: i64 = ir.try_get(0).unwrap_or(0);
            match ir
                .try_get::<Option<String>, _>(2)?
                .filter(|s| !s.is_empty())
            {
                Some(col_name) => cols.push((seqno, col_name)),
                None => {
                    has_expr_col = true;
                    break;
                }
            }
        }
        if !has_expr_col && !cols.is_empty() {
            cols.sort_by_key(|(seq, _)| *seq);
            uniques.push(cols.into_iter().map(|(_, c)| c).collect());
        }
    }
    uniques.sort();
    uniques.dedup();
    Ok(uniques)
}

fn compact_sql_ddl(ddl: &str) -> String {
    ddl.split_whitespace().collect::<Vec<_>>().join(" ")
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

    let trigger_rows: Vec<(String, String, Option<String>)> = sqlx::query_as(
        "SELECT tbl_name, name, sql FROM sqlite_master WHERE type = 'trigger' AND name NOT LIKE 'sqlite_%' ORDER BY tbl_name, name",
    )
    .fetch_all(pool)
    .await?;
    let mut triggers_by_lower_tbl: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (tbl_name, trig_name, trig_sql) in trigger_rows {
        let rendered = trig_sql
            .as_deref()
            .map(compact_sql_ddl)
            .filter(|s| !s.is_empty())
            .unwrap_or(trig_name);
        triggers_by_lower_tbl
            .entry(tbl_name.to_ascii_lowercase())
            .or_default()
            .push(rendered);
    }

    let table_list_rows = sqlx::query("PRAGMA table_list").fetch_all(pool).await?;
    let mut without_rowid_lower: BTreeSet<String> = BTreeSet::new();
    for r in table_list_rows {
        let schema: String = r.try_get(0).unwrap_or_default();
        let name: String = r.try_get(1).unwrap_or_default();
        let wr = r.try_get::<i64, _>(4).unwrap_or(0) != 0;
        if schema.eq_ignore_ascii_case("main") && wr {
            without_rowid_lower.insert(name.to_ascii_lowercase());
        }
    }

    let mut by_name: BTreeMap<String, TableSchema> = BTreeMap::new();
    let mut pk_map = BTreeMap::new();

    // Pass 1: Discover all base tables (`type = 'table'`) and their foreign-key edges first so
    // views ordered alphabetically before their base tables always see resolved table columns.
    for (name, kind, ddl_opt) in &rels {
        if !kind.eq_ignore_ascii_case("table") {
            continue;
        }
        let (raw_cols, primary_key) = query_pragma_table_info_raw(pool, name).await?;
        let without_rowid = without_rowid_lower.contains(&name.to_ascii_lowercase());
        let cols = materialize_base_columns(raw_cols, without_rowid);

        let row_count = if include_counts {
            const EXACT_COUNT_LIMIT: u32 = 100_000;
            let q = SqlDialectKind::Sqlite.quote_ident(name);
            let count: u32 = sqlx::query_scalar(&format!("SELECT COUNT(*) FROM (SELECT 1 FROM {q} LIMIT ?)"))
                .bind(EXACT_COUNT_LIMIT + 1)
                .fetch_one(pool)
                .await?;
            if count > EXACT_COUNT_LIMIT {
                TableRowCount::AtLeast(u64::from(EXACT_COUNT_LIMIT))
            } else {
                TableRowCount::Exact(u64::from(count))
            }
        } else {
            TableRowCount::Unknown
        };

        let checks = ddl_opt
            .as_deref()
            .map(extract_sqlite_check_exprs_from_ddl)
            .unwrap_or_default();
        let uniques = query_pragma_unique_constraints(pool, name).await?;
        let triggers = triggers_by_lower_tbl
            .get(&name.to_ascii_lowercase())
            .cloned()
            .unwrap_or_default();

        pk_map.insert(name.to_lowercase(), primary_key);
        by_name.insert(
            name.clone(),
            TableSchema::new(name.clone(), cols)
                .with_relation_kind(RelationKind::BaseTable)
                .with_row_count(row_count)
                .with_check_constraints(checks)
                .with_unique_constraints(uniques)
                .with_triggers(triggers),
        );
    }

    for (name, kind, _) in &rels {
        if !kind.eq_ignore_ascii_case("table") {
            continue;
        }
        if by_name.contains_key(name) {
            let fks = query_pragma_foreign_keys(pool, name, &pk_map).await?;
            if let Some(s) = by_name.get_mut(name) {
                s.foreign_keys = fks;
            }
        }
    }

    // Pass 2: Discover views (`type = 'view'`) in bounded fixed-point dependency order so
    // computed/aggregate projections over base tables or earlier views resolve cleanly.
    if include_views {
        struct PendingView<'a> {
            name: &'a str,
            ddl_opt: Option<&'a str>,
            raw_cols: Vec<RawPragmaColumn>,
            deps: BTreeSet<String>,
        }

        let mut pending = Vec::new();
        for (name, kind, ddl_opt) in &rels {
            if !kind.eq_ignore_ascii_case("view") {
                continue;
            }
            let (raw_cols, _) = match query_pragma_table_info_raw(pool, name).await {
                Ok(info) => info,
                Err(sqlx::Error::Database(db_err)) if db_err.code().as_deref() == Some("1") => {
                    // Tolerate broken legacy SQLite view definitions (`SQLITE_ERROR` code 1,
                    // e.g. referencing a dropped table/column) while propagating pool, I/O,
                    // lock, and cancellation (`SQLITE_INTERRUPT` code 9) errors.
                    continue;
                }
                Err(err) => return Err(err.into()),
            };
            if raw_cols.is_empty() {
                continue;
            }
            let deps = ddl_opt
                .as_deref()
                .map(extract_sqlite_view_referenced_relations)
                .unwrap_or_default();
            pending.push(PendingView {
                name,
                ddl_opt: ddl_opt.as_deref(),
                raw_cols,
                deps,
            });
        }

        let max_rounds = pending.len();
        for _ in 0..max_rounds {
            if pending.is_empty() {
                break;
            }
            let unresolved_names: BTreeSet<String> = pending
                .iter()
                .map(|v| v.name.to_ascii_lowercase())
                .collect();
            let mut still_pending = Vec::with_capacity(pending.len());
            let mut progressed = false;

            for view in pending {
                let lower_self = view.name.to_ascii_lowercase();
                let blocked = view
                    .deps
                    .iter()
                    .any(|dep| dep != &lower_self && unresolved_names.contains(dep));
                if blocked {
                    still_pending.push(view);
                } else {
                    let cols = materialize_view_columns(view.raw_cols, view.ddl_opt, &by_name);
                    let view_def = view.ddl_opt.map(compact_sql_ddl).filter(|s| !s.is_empty());
                    let triggers = triggers_by_lower_tbl
                        .get(&lower_self)
                        .cloned()
                        .unwrap_or_default();
                    by_name.insert(
                        view.name.to_string(),
                        TableSchema::new(view.name, cols)
                            .with_relation_kind(RelationKind::View)
                            .with_triggers(triggers)
                            .with_view_definition(view_def),
                    );
                    progressed = true;
                }
            }
            pending = still_pending;
            if !progressed {
                break;
            }
        }

        for view in pending {
            let cols = materialize_view_columns(view.raw_cols, view.ddl_opt, &by_name);
            let view_def = view.ddl_opt.map(compact_sql_ddl).filter(|s| !s.is_empty());
            let triggers = triggers_by_lower_tbl
                .get(&view.name.to_ascii_lowercase())
                .cloned()
                .unwrap_or_default();
            by_name.insert(
                view.name.to_string(),
                TableSchema::new(view.name, cols)
                    .with_relation_kind(RelationKind::View)
                    .with_triggers(triggers)
                    .with_view_definition(view_def),
            );
        }
    }

    let mut out: Vec<TableSchema> = by_name.into_values().collect();
    super::populate_incoming_referenced_by(&mut out, SqlDialectKind::Sqlite);
    Ok(out)
}

pub(super) async fn discover_single_sqlite_schema(
    pool: &SqlitePool,
    table_name: &str,
) -> Result<TableSchema> {
    let (raw_cols, _) = query_pragma_table_info_raw(pool, table_name).await?;
    if raw_cols.is_empty() {
        return Ok(TableSchema::new(table_name, Vec::new()));
    }
    let schemas = discover_sqlite_schemas(pool, false, true).await?;
    Ok(super::resolve_discovered_table_schema(schemas, table_name))
}
