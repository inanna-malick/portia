//! Multi-dialect schema discovery via `sea-schema 0.16.2` and context-window type normalization
//! across SQLite, PostgreSQL, and MySQL.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{anyhow, Result};
use portia_core::domain::{ForeignKeyDeleteRule, ForeignKeyEdge};
use portia_core::{ColumnSchema, TableSchema};
use sea_schema::mysql::def::{ColumnKey as MySqlColumnKey, ForeignKeyAction as MySqlFkAction, Type as MySqlType};
use sea_schema::postgres::def::{ForeignKeyAction as PgFkAction, Type as PgType};
use sea_schema::sea_query::ColumnType as SeaColumnType;
use serde::{Deserialize, Serialize};
use sqlx::{MySqlPool, PgPool, Row, SqlitePool};

use super::row_decode::LiveSqlxPool;
use super::target::SqlDialectKind;

/// Canonical 7-type context-window column vocabulary shared across SQLite, PostgreSQL, and MySQL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CanonicalSqlType { Integer, Real, Boolean, Json, Timestamp, Blob, Text }

impl CanonicalSqlType {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Integer => "INTEGER", Self::Real => "REAL", Self::Boolean => "BOOLEAN",
            Self::Json => "JSON", Self::Timestamp => "TIMESTAMP", Self::Blob => "BLOB", Self::Text => "TEXT",
        }
    }
}

/// Normalize any raw SQL column type declaration into [`CanonicalSqlType`].
#[must_use]
pub fn normalize_sql_type_name(raw: &str) -> CanonicalSqlType {
    let base = raw.trim().split('(').next().unwrap_or("").trim().trim_end_matches("[]").trim().to_ascii_uppercase();
    let head = base.strip_suffix(" UNSIGNED").or_else(|| base.strip_suffix(" ZEROFILL")).unwrap_or(&base).trim();
    match head {
        "INT" | "INT2" | "INT4" | "INT8" | "INTEGER" | "TINYINT" | "SMALLINT" | "MEDIUMINT"
        | "BIGINT" | "SERIAL" | "SMALLSERIAL" | "BIGSERIAL" | "SERIAL2" | "SERIAL4"
        | "SERIAL8" | "OID" | "YEAR" => CanonicalSqlType::Integer,
        "REAL" | "FLOAT" | "FLOAT4" | "FLOAT8" | "DOUBLE" | "DOUBLE PRECISION" | "NUMERIC"
        | "DECIMAL" | "DEC" | "FIXED" | "MONEY" => CanonicalSqlType::Real,
        "BOOL" | "BOOLEAN" => CanonicalSqlType::Boolean,
        "JSON" | "JSONB" => CanonicalSqlType::Json,
        "DATE" | "TIME" | "TIMETZ" | "DATETIME" | "TIMESTAMP" | "TIMESTAMPTZ"
        | "TIMESTAMP WITH TIME ZONE" | "TIMESTAMP WITHOUT TIME ZONE" | "TIME WITH TIME ZONE"
        | "TIME WITHOUT TIME ZONE" | "INTERVAL" => CanonicalSqlType::Timestamp,
        "BLOB" | "TINYBLOB" | "MEDIUMBLOB" | "LONGBLOB" | "BYTEA" | "BINARY" | "VARBINARY"
        | "BIT VARYING" | "VARBIT" | "BIT" => CanonicalSqlType::Blob,
        _ if head.contains("INT") => CanonicalSqlType::Integer,
        _ if head.contains("BOOL") => CanonicalSqlType::Boolean,
        _ if head.contains("JSON") => CanonicalSqlType::Json,
        _ if head.contains("BLOB") || head.contains("BYTEA") || head.contains("BINARY") => CanonicalSqlType::Blob,
        _ if head.contains("TIME") || head.contains("DATE") => CanonicalSqlType::Timestamp,
        _ if ["FLOAT", "DOUBLE", "REAL", "NUMERIC", "DECIMAL"].iter().any(|k| head.contains(k)) => CanonicalSqlType::Real,
        _ => CanonicalSqlType::Text,
    }
}

#[must_use]
pub fn normalize_sea_sqlite_type(col_type: &SeaColumnType) -> CanonicalSqlType {
    use SeaColumnType as C;
    match col_type {
        C::TinyInteger | C::SmallInteger | C::Integer | C::BigInteger | C::TinyUnsigned
        | C::SmallUnsigned | C::Unsigned | C::BigUnsigned | C::Year => CanonicalSqlType::Integer,
        C::Float | C::Double | C::Decimal(_) | C::Money(_) => CanonicalSqlType::Real,
        C::Boolean => CanonicalSqlType::Boolean,
        C::Json | C::JsonBinary => CanonicalSqlType::Json,
        C::DateTime | C::Timestamp | C::TimestampWithTimeZone | C::Time | C::Date | C::Interval(_, _) => CanonicalSqlType::Timestamp,
        C::Blob | C::Binary(_) | C::VarBinary(_) | C::Bit(_) | C::VarBit(_) => CanonicalSqlType::Blob,
        C::Char(_) | C::String(_) | C::Text | C::Uuid | C::Enum { .. } | C::Array(_)
        | C::Vector(_) | C::Cidr | C::Inet | C::MacAddr | C::LTree => CanonicalSqlType::Text,
        C::Custom(iden) => normalize_sql_type_name(&iden.to_string()),
        other => normalize_sql_type_name(&format!("{other:?}")),
    }
}

#[must_use]
pub fn normalize_sea_postgres_type(col_type: &PgType) -> CanonicalSqlType {
    use PgType as P;
    match col_type {
        P::SmallInt | P::Integer | P::BigInt | P::SmallSerial | P::Serial | P::BigSerial => CanonicalSqlType::Integer,
        P::Decimal(_) | P::Numeric(_) | P::Real | P::DoublePrecision | P::Money => CanonicalSqlType::Real,
        P::Boolean => CanonicalSqlType::Boolean,
        P::Json | P::JsonBinary => CanonicalSqlType::Json,
        P::Timestamp(_) | P::TimestampWithTimeZone(_) | P::Date | P::Time(_)
        | P::TimeWithTimeZone(_) | P::Interval(_) => CanonicalSqlType::Timestamp,
        P::Bytea | P::Bit(_) | P::VarBit(_) => CanonicalSqlType::Blob,
        P::Varchar(_) | P::Char(_) | P::Text | P::Point | P::Line | P::Lseg | P::Box | P::Path
        | P::Polygon | P::Circle | P::Cidr | P::Inet | P::MacAddr | P::MacAddr8 | P::TsVector
        | P::TsQuery | P::Uuid | P::Xml | P::Array(_) | P::Int4Range | P::Int8Range
        | P::NumRange | P::TsRange | P::TsTzRange | P::DateRange | P::PgLsn | P::Enum(_) => CanonicalSqlType::Text,
        P::Unknown(raw) => normalize_sql_type_name(raw),
    }
}

#[must_use]
pub fn normalize_sea_mysql_type(col_type: &MySqlType) -> CanonicalSqlType {
    use MySqlType as M;
    match col_type {
        M::Serial | M::TinyInt(_) | M::SmallInt(_) | M::MediumInt(_) | M::Int(_) | M::BigInt(_) | M::Year => CanonicalSqlType::Integer,
        M::Decimal(_) | M::Float(_) | M::Double(_) => CanonicalSqlType::Real,
        M::Bool => CanonicalSqlType::Boolean,
        M::Json => CanonicalSqlType::Json,
        M::Date | M::Time(_) | M::DateTime(_) | M::Timestamp(_) => CanonicalSqlType::Timestamp,
        M::Bit(_) | M::Binary(_) | M::Varbinary(_) | M::Blob(_) | M::TinyBlob | M::MediumBlob | M::LongBlob => CanonicalSqlType::Blob,
        M::Char(_) | M::NChar(_) | M::Varchar(_) | M::NVarchar(_) | M::Text(_) | M::TinyText(_)
        | M::MediumText(_) | M::LongText(_) | M::Enum(_) | M::Set(_) | M::Geometry(_)
        | M::Point(_) | M::LineString(_) | M::Polygon(_) | M::MultiPoint(_)
        | M::MultiLineString(_) | M::MultiPolygon(_) | M::GeometryCollection(_) => CanonicalSqlType::Text,
        M::Unknown(raw) => normalize_sql_type_name(raw),
    }
}

fn map_pg_fk_rule(action: Option<&PgFkAction>) -> ForeignKeyDeleteRule {
    match action {
        None | Some(PgFkAction::NoAction) => ForeignKeyDeleteRule::NoAction,
        Some(PgFkAction::Cascade) => ForeignKeyDeleteRule::Cascade,
        Some(PgFkAction::Restrict) => ForeignKeyDeleteRule::Restrict,
        Some(PgFkAction::SetNull) => ForeignKeyDeleteRule::SetNull,
        Some(PgFkAction::SetDefault) => ForeignKeyDeleteRule::SetDefault,
    }
}
fn map_mysql_fk_rule(action: &MySqlFkAction) -> ForeignKeyDeleteRule {
    match action {
        MySqlFkAction::NoAction => ForeignKeyDeleteRule::NoAction, MySqlFkAction::Cascade => ForeignKeyDeleteRule::Cascade,
        MySqlFkAction::Restrict => ForeignKeyDeleteRule::Restrict, MySqlFkAction::SetNull => ForeignKeyDeleteRule::SetNull,
        MySqlFkAction::SetDefault => ForeignKeyDeleteRule::SetDefault,
    }
}

pub(crate) async fn discover_all_table_schemas(
    pool: &LiveSqlxPool,
    include_counts: bool,
) -> Result<Vec<TableSchema>> {
    match pool {
        LiveSqlxPool::Sqlite(p) => discover_sqlite_schemas(p, include_counts).await,
        LiveSqlxPool::Postgres(p) => discover_postgres_schemas(p, include_counts).await,
        LiveSqlxPool::MySql(p) => discover_mysql_schemas(p, include_counts).await,
    }
}

async fn discover_sqlite_schemas(pool: &SqlitePool, include_counts: bool) -> Result<Vec<TableSchema>> {
    let rels: Vec<(String, String)> = sqlx::query_as(
        "SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name",
    ).fetch_all(pool).await?;

    let mut sea_cols: BTreeMap<String, Vec<ColumnSchema>> = BTreeMap::new();
    if rels.iter().all(|(n, _)| !n.contains('\'')) {
        if let Ok(sea) = sea_schema::sqlite::discovery::SchemaDiscovery::new(pool.clone()).discover().await {
            for t in sea.tables {
                let cols = t.columns.iter().map(|c| {
                    ColumnSchema::with_sqlite_metadata(i64::from(c.cid), c.name.clone(), normalize_sea_sqlite_type(&c.r#type).as_str(), c.not_null, c.primary_key)
                }).collect();
                sea_cols.insert(t.name, cols);
            }
        }
    }

    let mut by_name: BTreeMap<String, TableSchema> = BTreeMap::new();
    for (name, kind) in &rels {
        let q = SqlDialectKind::Sqlite.quote_ident(name);
        let cols = match sea_cols.remove(name) {
            Some(c) => c,
            None => sqlx::query(&format!("PRAGMA table_info({q})")).fetch_all(pool).await?.into_iter().map(|r| {
                let ctype: String = r.try_get(2).unwrap_or_default();
                ColumnSchema::with_sqlite_metadata(
                    r.try_get(0).unwrap_or(0), r.try_get::<String, _>(1).unwrap_or_default(),
                    normalize_sql_type_name(&ctype).as_str(),
                    r.try_get::<i64, _>(3).unwrap_or(0) != 0, r.try_get::<i64, _>(5).unwrap_or(0) != 0,
                )
            }).collect(),
        };
        let cnt: i64 = if include_counts && kind.eq_ignore_ascii_case("table") {
            sqlx::query_scalar(&format!("SELECT COUNT(*) FROM (SELECT 1 FROM {q} LIMIT 100000)"))
                .fetch_one(pool)
                .await
                .unwrap_or(0)
        } else {
            0
        };
        by_name.insert(name.clone(), TableSchema::new(name.clone(), cols).with_row_count(cnt.max(0) as usize));
    }

    let pk_map: BTreeMap<String, Option<String>> = by_name.iter()
        .map(|(k, v)| (k.to_lowercase(), v.primary_key_column().map(str::to_string))).collect();

    for (name, kind) in &rels {
        if kind != "table" { continue; }
        let q = SqlDialectKind::Sqlite.quote_ident(name);
        let mut fks = Vec::new();
        for r in sqlx::query(&format!("PRAGMA foreign_key_list({q})")).fetch_all(pool).await? {
            let parent_table: String = r.try_get(2)?;
            let child_col: String = r.try_get(3)?;
            let parent_col = match r.try_get::<Option<String>, _>(4)?.filter(|s| !s.is_empty()) {
                Some(col) => col,
                None => pk_map.get(&parent_table.to_lowercase()).and_then(Clone::clone)
                    .ok_or_else(|| anyhow!("ForeignKeyIntrospect: implicit PK missing on `{parent_table}`"))?,
            };
            let on_delete = ForeignKeyDeleteRule::parse_sqlite_spelling(&r.try_get::<String, _>(6)?)
                .unwrap_or(ForeignKeyDeleteRule::NoAction);
            fks.push(ForeignKeyEdge { child_table: name.clone(), child_fk_column: child_col, parent_table, parent_pk_column: parent_col, on_delete });
        }
        fks.sort();
        if let Some(s) = by_name.get_mut(name) { s.foreign_keys = fks; }
    }
    Ok(by_name.into_values().collect())
}

async fn discover_postgres_schemas(pool: &PgPool, include_counts: bool) -> Result<Vec<TableSchema>> {
    let pg_schema: String = sqlx::query_scalar("SELECT COALESCE(current_schema(), 'public')").fetch_one(pool).await?;
    let approx_counts: BTreeMap<String, i64> = if include_counts {
        sqlx::query_as(
            "SELECT c.relname, GREATEST(c.reltuples::bigint, 0) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = $1",
        ).bind(&pg_schema).fetch_all(pool).await.unwrap_or_default().into_iter().collect()
    } else {
        BTreeMap::new()
    };
    let discovered = sea_schema::postgres::discovery::SchemaDiscovery::new(pool.clone(), &pg_schema).discover().await?;
    let mut out = Vec::with_capacity(discovered.tables.len());
    for tdef in discovered.tables {
        let pk_cols: BTreeSet<String> = tdef.primary_key_constraints.iter().flat_map(|pk| pk.columns.iter().map(|c| c.to_lowercase())).collect();
        let cols = tdef.columns.iter().enumerate().map(|(i, c)| {
            let is_pk = pk_cols.contains(&c.name.to_lowercase());
            ColumnSchema::with_sqlite_metadata(i as i64, c.name.clone(), normalize_sea_postgres_type(&c.col_type).as_str(), c.not_null.is_some() || is_pk, is_pk)
        }).collect();
        let mut fks: Vec<ForeignKeyEdge> = tdef.reference_constraints.iter().flat_map(|fk| {
            let rule = map_pg_fk_rule(fk.on_delete.as_ref());
            let (ct, pt) = (tdef.info.name.clone(), fk.table.clone());
            fk.columns.iter().zip(fk.foreign_columns.iter()).map(move |(cc, pc)| ForeignKeyEdge {
                child_table: ct.clone(), child_fk_column: cc.clone(), parent_table: pt.clone(), parent_pk_column: pc.clone(), on_delete: rule,
            })
        }).collect();
        fks.sort();
        let cnt = approx_counts.get(&tdef.info.name).copied().unwrap_or(0);
        out.push(TableSchema::new(tdef.info.name, cols).with_row_count(cnt.max(0) as usize).with_foreign_keys(fks));
    }
    let view_cols: Vec<(String, String, String, bool)> = sqlx::query_as(
        "SELECT c.table_name, c.column_name, CASE WHEN c.data_type IN ('USER-DEFINED', 'ARRAY') THEN 'TEXT' ELSE c.data_type END, (c.is_nullable = 'NO') FROM information_schema.tables t JOIN information_schema.columns c ON t.table_schema = c.table_schema AND t.table_name = c.table_name WHERE t.table_schema = $1 AND t.table_type = 'VIEW' ORDER BY c.table_name, c.ordinal_position",
    ).bind(&pg_schema).fetch_all(pool).await?;
    append_view_schemas(&mut out, view_cols);
    out.sort_by(|a, b| a.table_name.cmp(&b.table_name));
    Ok(out)
}

async fn discover_mysql_schemas(pool: &MySqlPool, include_counts: bool) -> Result<Vec<TableSchema>> {
    let db_name: String = sqlx::query_scalar("SELECT COALESCE(DATABASE(), '')").fetch_one(pool).await?;
    let approx_counts: BTreeMap<String, i64> = if include_counts {
        sqlx::query_as(
            "SELECT TABLE_NAME, CAST(COALESCE(TABLE_ROWS, 0) AS SIGNED) FROM information_schema.tables WHERE TABLE_SCHEMA = ? AND TABLE_TYPE = 'BASE TABLE'",
        ).bind(&db_name).fetch_all(pool).await.unwrap_or_default().into_iter().collect()
    } else {
        BTreeMap::new()
    };
    let discovered = sea_schema::mysql::discovery::SchemaDiscovery::new(pool.clone(), &db_name).discover().await?;
    let mut out = Vec::with_capacity(discovered.tables.len());
    for tdef in discovered.tables {
        let mut pk_cols: BTreeSet<String> = tdef.indexes.iter()
            .filter(|idx| idx.name.eq_ignore_ascii_case("PRIMARY"))
            .flat_map(|idx| idx.parts.iter().map(|p| p.column.to_lowercase())).collect();
        for c in &tdef.columns { if c.key == MySqlColumnKey::Primary { pk_cols.insert(c.name.to_lowercase()); } }
        let cols = tdef.columns.iter().enumerate().map(|(i, c)| {
            let is_pk = pk_cols.contains(&c.name.to_lowercase());
            ColumnSchema::with_sqlite_metadata(i as i64, c.name.clone(), normalize_sea_mysql_type(&c.col_type).as_str(), !c.null || is_pk, is_pk)
        }).collect();
        let mut fks: Vec<ForeignKeyEdge> = tdef.foreign_keys.iter().flat_map(|fk| {
            let rule = map_mysql_fk_rule(&fk.on_delete);
            let (ct, pt) = (tdef.info.name.clone(), fk.referenced_table.clone());
            fk.columns.iter().zip(fk.referenced_columns.iter()).map(move |(cc, pc)| ForeignKeyEdge {
                child_table: ct.clone(), child_fk_column: cc.clone(), parent_table: pt.clone(), parent_pk_column: pc.clone(), on_delete: rule,
            })
        }).collect();
        fks.sort();
        let cnt = approx_counts.get(&tdef.info.name).copied().unwrap_or(0);
        out.push(TableSchema::new(tdef.info.name, cols).with_row_count(cnt.max(0) as usize).with_foreign_keys(fks));
    }
    let view_cols: Vec<(String, String, String, bool)> = sqlx::query_as(
        "SELECT c.TABLE_NAME, c.COLUMN_NAME, c.DATA_TYPE, (c.IS_NULLABLE = 'NO') FROM information_schema.tables t JOIN information_schema.columns c ON t.TABLE_SCHEMA = c.TABLE_SCHEMA AND t.TABLE_NAME = c.TABLE_NAME WHERE t.TABLE_SCHEMA = ? AND t.TABLE_TYPE = 'VIEW' ORDER BY c.TABLE_NAME, c.ORDINAL_POSITION",
    ).bind(&db_name).fetch_all(pool).await?;
    append_view_schemas(&mut out, view_cols);
    out.sort_by(|a, b| a.table_name.cmp(&b.table_name));
    Ok(out)
}

fn append_view_schemas(out: &mut Vec<TableSchema>, view_cols: Vec<(String, String, String, bool)>) {
    let mut grouped: BTreeMap<String, Vec<ColumnSchema>> = BTreeMap::new();
    for (vname, cname, ctype, not_null) in view_cols {
        let slot = grouped.entry(vname).or_default();
        let cid = slot.len() as i64;
        slot.push(ColumnSchema::with_sqlite_metadata(cid, cname, normalize_sql_type_name(&ctype).as_str(), not_null, false));
    }
    for (vname, cols) in grouped {
        if !out.iter().any(|t| t.table_name.eq_ignore_ascii_case(&vname)) {
            out.push(TableSchema::new(vname, cols).with_row_count(0));
        }
    }
}

#[must_use]
pub fn format_show_tables_rows(schemas: &[TableSchema]) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
    let mut names: Vec<String> = schemas.iter().map(|s| s.table_name.clone()).collect();
    names.sort();
    let rows = names.into_iter().map(|n| vec![serde_json::Value::String(n)]).collect();
    (vec!["table_name".to_string()], rows)
}

#[must_use]
pub fn format_describe_table_rows(schema: &TableSchema) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
    let rows = schema.columns.iter().map(|col| vec![
        serde_json::Value::from(col.cid),
        serde_json::Value::String(col.name.clone()),
        serde_json::Value::String(normalize_sql_type_name(&col.col_type).as_str().to_string()),
        serde_json::Value::from(i64::from(col.notnull)),
        serde_json::Value::from(i64::from(col.is_primary_key)),
    ]).collect();
    (vec!["cid".into(), "name".into(), "type".into(), "notnull".into(), "pk".into()], rows)
}
