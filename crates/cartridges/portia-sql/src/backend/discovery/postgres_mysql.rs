//! Canonical PostgreSQL and MySQL schema discovery via `sea-schema` + `information_schema`
//! (populating columns, approximate row counts, outgoing/incoming foreign keys, `CHECK`/`UNIQUE`
//! constraints, triggers, and view definitions).

use std::collections::BTreeMap;

use anyhow::Result;
use crate::schema::ForeignKeyEdge;
use crate::schema::{ColumnConstraint, ColumnGenerationPolicy, ColumnSchema, RelationKind, TableRowCount, TableSchema};
use sea_schema::mysql::def::ColumnKey as MySqlColumnKey;
use sea_schema::mysql::{discovery::SchemaDiscovery, query::SchemaQueryBuilder};
use sea_schema::sea_query::{Alias, IntoIden, MysqlQueryBuilder, QueryBuilder};
use sqlx::{MySqlPool, PgPool};

use crate::backend::SqlDialectKind;

use super::type_norm::{
    append_view_schemas, map_mysql_fk_rule, map_pg_fk_rule, normalize_sea_mysql_type,
    normalize_sea_postgres_type,
};

fn compact_ws(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn postgres_row_estimate(reltuples: Option<f64>) -> TableRowCount {
    reltuples
        .filter(|n| n.is_finite() && *n >= 0.0)
        .map_or(TableRowCount::Unknown, |n| TableRowCount::Estimate(n.round() as u64))
}

#[test]
fn catalog_row_estimate_preserves_missing_statistics_and_estimated_zero() {
    use TableRowCount::{Estimate, Unknown};
    for value in [None, Some(-1.0), Some(-0.4), Some(f64::NAN), Some(f64::INFINITY)] {
        assert_eq!(postgres_row_estimate(value), Unknown);
    }
    assert_eq!(postgres_row_estimate(Some(0.0)), Estimate(0));
    assert_eq!(postgres_row_estimate(Some(4.6)), Estimate(5));
}

#[must_use]
pub(crate) fn classify_postgres_column_generation(
    attidentity: &str,
    attgenerated: &str,
    atthasdef: bool,
    has_sea_default: bool,
) -> ColumnGenerationPolicy {
    match attidentity.trim() {
        "a" => ColumnGenerationPolicy::GeneratedAlwaysIdentity,
        "d" => ColumnGenerationPolicy::GeneratedByDefaultIdentity,
        _ => match attgenerated.trim() {
            "s" => ColumnGenerationPolicy::GeneratedExpression { stored: true },
            "v" => ColumnGenerationPolicy::GeneratedExpression { stored: false },
            _ if atthasdef || has_sea_default => ColumnGenerationPolicy::DefaultExpr,
            _ => ColumnGenerationPolicy::None,
        },
    }
}

#[must_use]
pub(crate) fn classify_mysql_column_generation(
    auto_increment: bool,
    generated: bool,
    has_expression: bool,
    extra_raw: Option<&str>,
    has_default: bool,
    default_generated: bool,
) -> ColumnGenerationPolicy {
    let extra_up = extra_raw.unwrap_or("").to_ascii_uppercase();
    if auto_increment || extra_up.contains("AUTO_INCREMENT") {
        ColumnGenerationPolicy::GeneratedByDefaultIdentity
    } else if generated || has_expression || extra_up.contains("GENERATED") && !extra_up.contains("DEFAULT_GENERATED") {
        let stored = extra_up.contains("STORED");
        ColumnGenerationPolicy::GeneratedExpression { stored }
    } else if has_default || default_generated || extra_up.contains("DEFAULT_GENERATED") {
        ColumnGenerationPolicy::DefaultExpr
    } else {
        ColumnGenerationPolicy::None
    }
}

pub(super) async fn discover_postgres_schemas(
    pool: &PgPool,
    include_counts: bool,
    include_views: bool,
) -> Result<Vec<TableSchema>> {
    let pg_schema: String = sqlx::query_scalar("SELECT COALESCE(current_schema(), 'public')")
        .fetch_one(pool)
        .await?;
    let approx_counts: BTreeMap<String, Option<f64>> = if include_counts {
        sqlx::query_as(
            "SELECT c.relname, c.reltuples::float8 FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = $1",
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

    let pg_attr_rows: Vec<(String, String, String, String, bool)> = sqlx::query_as(
        "SELECT c.relname, a.attname::text, a.attidentity::text, a.attgenerated::text, a.atthasdef \
         FROM pg_catalog.pg_attribute a \
         JOIN pg_catalog.pg_class c ON c.oid = a.attrelid \
         JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace \
         WHERE n.nspname = $1 AND a.attnum > 0 AND NOT a.attisdropped AND c.relkind IN ('r', 'p')",
    )
    .bind(&pg_schema)
    .fetch_all(pool)
    .await?;
    let mut pg_attr_gen: BTreeMap<(String, String), (String, String, bool)> = BTreeMap::new();
    for (rel, att, ident, gen_kind, has_def) in pg_attr_rows {
        pg_attr_gen.insert((rel, att), (ident, gen_kind, has_def));
    }

    let discovered =
        sea_schema::postgres::discovery::SchemaDiscovery::new(pool.clone(), &pg_schema)
            .discover()
            .await?;
    let mut out = Vec::with_capacity(discovered.tables.len());
    for tdef in discovered.tables {
        let pk_cols: Vec<&str> = tdef
            .primary_key_constraints
            .iter()
            .flat_map(|pk| pk.columns.iter().map(String::as_str))
            .collect();
        let cols = tdef
            .columns
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let ordinal = pk_cols.iter().position(|&name| name == c.name).map(|idx| idx + 1);
                let generation = match pg_attr_gen.get(&(tdef.info.name.clone(), c.name.clone())) {
                    Some((ident, gen_kind, has_def)) => classify_postgres_column_generation(
                        ident,
                        gen_kind,
                        *has_def,
                        c.default.is_some(),
                    ),
                    None => classify_postgres_column_generation("", "", false, c.default.is_some()),
                };
                ColumnSchema::with_cid(
                    i as i64,
                    c.name.clone(),
                    normalize_sea_postgres_type(&c.col_type),
                    ColumnConstraint::from_pk_and_notnull(ordinal.is_some(), c.not_null.is_some()),
                )
                .with_primary_key_ordinal(ordinal)
                .with_generation(generation)
                .with_default_expression(c.default.as_ref().map(|default| default.0.clone()))
            })
            .collect();
        let mut fks: Vec<ForeignKeyEdge> = tdef
            .reference_constraints
            .iter()
            .enumerate()
            .flat_map(|(constraint, fk)| {
                let rule = map_pg_fk_rule(fk.on_delete.as_ref());
                let (ct, pt) = (tdef.info.name.clone(), fk.table.clone());
                fk.columns
                    .iter()
                    .zip(fk.foreign_columns.iter())
                    .enumerate()
                    .map(move |(column_order, (cc, pc))| ForeignKeyEdge {
                        constraint_id: Some(constraint.to_string()),
                        column_order,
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
        let row_count = postgres_row_estimate(approx_counts.get(&tdef.info.name).copied().flatten());
        out.push(
            TableSchema::new(tdef.info.name, cols)
                .with_row_count(row_count)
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
    // MariaDB 11 can expose collations absent from COLLATION_CHARACTER_SET_APPLICABILITY.
    // sea-schema's table overview unwraps that nullable join; Portia only needs names and counts.
    let count_expr = if include_counts { "TABLE_ROWS" } else { "NULL" };
    let tables: Vec<(String, Option<u64>)> = sqlx::query_as(&format!(
        "SELECT TABLE_NAME, CAST({count_expr} AS UNSIGNED) FROM information_schema.tables \
         WHERE TABLE_SCHEMA = ? AND TABLE_TYPE IN ('BASE TABLE', 'SYSTEM VERSIONED')"
    ))
    .bind(&db_name)
    .fetch_all(pool)
    .await?;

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

    let col_extra_rows: Vec<(String, String, String, Option<String>)> = sqlx::query_as(
        "SELECT TABLE_NAME, COLUMN_NAME, COALESCE(EXTRA, ''), COLUMN_DEFAULT \
         FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = ?",
    )
    .bind(&db_name)
    .fetch_all(pool)
    .await?;
    let mut mysql_col_extras = BTreeMap::new();
    for (tbl, col, extra, default) in col_extra_rows {
        mysql_col_extras.insert((tbl, col.to_ascii_lowercase()), (extra, default));
    }

    let mut discovery = SchemaDiscovery::new(pool.clone(), &db_name);
    let system = discovery.discover_system().await?;
    let catalog_defaults_are_sql = system.is_maria_db() && system.version >= 100207;
    discovery.query = SchemaQueryBuilder::new(system);
    let definitions = futures::future::try_join_all(tables.into_iter().map(|(name, count)| {
        let discovery = &discovery;
        async move {
            let table = Alias::new(&name).into_iden();
            let schema = &discovery.schema;
            let columns = discovery
                .discover_columns(schema.clone(), table.clone(), &discovery.query.system)
                .await?;
            let indexes = discovery.discover_indexes(schema.clone(), table.clone()).await?;
            let foreign_keys = discovery.discover_foreign_keys(schema.clone(), table).await?;
            Ok::<_, sqlx::Error>((name, count, columns, indexes, foreign_keys))
        }
    })).await?;
    let mut out = Vec::with_capacity(definitions.len());
    for (table_name, count, columns, indexes, foreign_keys) in definitions {
        let mut pk_cols: Vec<String> = indexes
            .iter()
            .filter(|idx| idx.name.eq_ignore_ascii_case("PRIMARY"))
            .flat_map(|idx| idx.parts.iter().map(|p| p.column.to_lowercase()))
            .collect();
        for c in &columns {
            if c.key == MySqlColumnKey::Primary && !pk_cols.contains(&c.name.to_lowercase()) {
                pk_cols.push(c.name.to_lowercase());
            }
        }
        let mut uniques: Vec<Vec<String>> = indexes
            .iter()
            .filter(|idx| {
                idx.unique && !idx.name.eq_ignore_ascii_case("PRIMARY") && !idx.parts.is_empty()
            })
            .map(|idx| idx.parts.iter().map(|p| p.column.clone()).collect())
            .collect();
        uniques.sort();
        uniques.dedup();
        let cols = columns
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let name = c.name.to_lowercase();
                let ordinal = pk_cols.iter().position(|col| col == &name).map(|idx| idx + 1);
                let (extra, raw_default) = mysql_col_extras
                    .remove(&(table_name.clone(), c.name.to_ascii_lowercase())).unwrap_or_default();
                let generation = classify_mysql_column_generation(
                    c.extra.auto_increment,
                    c.extra.generated,
                    c.expression.is_some(),
                    Some(&extra),
                    raw_default.is_some(),
                    c.extra.default_generated,
                );
                // MySQL returns unquoted literal defaults, including numeric-looking strings.
                // MariaDB 10.2.7+ returns the complete SQL expression.
                let col_type = normalize_sea_mysql_type(&c.col_type);
                let default = raw_default.map(|sql| {
                    if catalog_defaults_are_sql || col_type.is_numeric() || c.extra.default_generated
                        || matches!(c.default, Some(sea_schema::mysql::def::ColumnDefault::CurrentTimestamp))
                        || matches!(c.col_type, sea_schema::mysql::def::Type::Bit(_))
                    {
                        sql
                    } else {
                        MysqlQueryBuilder.value_to_string(&sql.into())
                    }
                });
                ColumnSchema::with_cid(
                    i as i64,
                    c.name.clone(),
                    col_type,
                    ColumnConstraint::from_pk_and_notnull(ordinal.is_some(), !c.null),
                )
                .with_primary_key_ordinal(ordinal)
                .with_generation(generation)
                .with_default_expression(default)
            })
            .collect();
        let mut fks: Vec<ForeignKeyEdge> = foreign_keys
            .iter()
            .enumerate()
            .flat_map(|(constraint, fk)| {
                let rule = map_mysql_fk_rule(&fk.on_delete);
                let (ct, pt) = (table_name.clone(), fk.referenced_table.clone());
                fk.columns
                    .iter()
                    .zip(fk.referenced_columns.iter())
                    .enumerate()
                    .map(move |(column_order, (cc, pc))| ForeignKeyEdge {
                        constraint_id: Some(constraint.to_string()),
                        column_order,
                        child_table: ct.clone(),
                        child_fk_column: cc.clone(),
                        parent_table: pt.clone(),
                        parent_pk_column: pc.clone(),
                        on_delete: rule,
                    })
            })
            .collect();
        fks.sort();
        let checks = checks_by_table.remove(&table_name).unwrap_or_default();
        let mut triggers = triggers_by_table
            .remove(&table_name)
            .unwrap_or_default();
        triggers.dedup();
        let row_count = count.map_or(TableRowCount::Unknown, TableRowCount::Estimate);
        out.push(
            TableSchema::new(table_name, cols)
                .with_row_count(row_count)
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
