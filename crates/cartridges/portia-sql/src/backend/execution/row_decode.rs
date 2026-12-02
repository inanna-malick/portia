//! Explicit 3-backend `LiveSqlxPool` (`Sqlite` | `Postgres` | `MySql`) and deterministic
//! cell decoding into `serde_json::Value` (`0` `sqlx::AnyPool`).

use anyhow::Result;
pub use portia_sql_types::format_sql_blob_cell;
use sqlx::mysql::{MySqlPool, MySqlRow};
use sqlx::postgres::{PgPool, PgRow};
use sqlx::sqlite::{SqlitePool, SqliteRow};
use sqlx::{Column, Row, TypeInfo, ValueRef};

use crate::backend::SqlDialectKind;

/// Explicit 3-dialect connection pool (`sqlx::AnyPool` is intentionally prohibited so every
/// dialect's transaction semantics, JSONB, and binary columns remain losslessly typed).
#[derive(Debug, Clone)]
pub enum LiveSqlxPool {
    Sqlite(SqlitePool),
    Postgres(PgPool),
    MySql(MySqlPool),
}

impl LiveSqlxPool {
    #[inline]
    #[must_use]
    pub const fn dialect(&self) -> SqlDialectKind {
        match self {
            Self::Sqlite(_) => SqlDialectKind::Sqlite,
            Self::Postgres(_) => SqlDialectKind::Postgres,
            Self::MySql(_) => SqlDialectKind::MySql,
        }
    }

    pub async fn close(&self) {
        match self {
            Self::Sqlite(pool) => pool.close().await,
            Self::Postgres(pool) => pool.close().await,
            Self::MySql(pool) => pool.close().await,
        }
    }
}

fn json_number_from_f64(val: f64) -> (serde_json::Value, usize) {
    match serde_json::Number::from_f64(val) {
        Some(num) => (serde_json::Value::Number(num), 8),
        None => {
            let s = val.to_string();
            let len = s.len();
            (serde_json::Value::String(s), len)
        }
    }
}

/// Preserve all decimal digits and scale in the flat SQL wire representation.
pub(crate) fn decode_exact_decimal_str(s: String) -> (serde_json::Value, usize) {
    let len = s.len();
    (serde_json::Value::String(s), len)
}

/// SQL JSON is a document. Keep the server's representation in a flat wire
/// string so nested numeric literals never pass through binary floating point.
fn flat_json_cell(document: &sqlx::types::JsonRawValue) -> (serde_json::Value, usize) {
    let text = document.get();
    (serde_json::Value::String(text.to_owned()), text.len())
}

/// Decode a live [`SqliteRow`] into `(values, row_approx_bytes)`.
pub fn decode_sqlite_row_cells(row: &SqliteRow) -> Result<(Vec<serde_json::Value>, usize)> {
    let col_count = row.columns().len();
    let mut vals = Vec::with_capacity(col_count);
    let mut row_bytes: usize = 0;

    for idx in 0..col_count {
        let raw = row.try_get_raw(idx)?;
        if raw.is_null() {
            row_bytes = row_bytes.saturating_add(4);
            vals.push(serde_json::Value::Null);
            continue;
        }
        let runtime_ty = raw.type_info().name().to_ascii_uppercase();
        let decl_ty = row.columns()[idx].type_info().name().to_ascii_uppercase();
        let (cell, bytes) = if runtime_ty == "BLOB" {
            let b: Vec<u8> = row.try_get_unchecked(idx)?;
            let s = format_sql_blob_cell(&b);
            let len = s.len();
            (serde_json::Value::String(s), len)
        } else if runtime_ty == "INTEGER" {
            let n: i64 = row.try_get_unchecked(idx)?;
            match (decl_ty.as_str(), n) {
                ("BOOLEAN", 0) => (serde_json::Value::Bool(false), 5),
                ("BOOLEAN", 1) => (serde_json::Value::Bool(true), 5),
                _ => (serde_json::Value::from(n), 8),
            }
        } else if runtime_ty == "REAL" {
            let f: f64 = row.try_get_unchecked(idx)?;
            json_number_from_f64(f)
        } else {
            let b: Vec<u8> = row.try_get_unchecked(idx)?;
            let s = String::from_utf8_lossy(&b).into_owned();
            let len = s.len();
            (serde_json::Value::String(s), len)
        };
        row_bytes = row_bytes.saturating_add(bytes);
        vals.push(cell);
    }

    Ok((vals, row_bytes))
}

/// Decode a live [`PgRow`] into `(values, row_approx_bytes)`.
pub fn decode_postgres_row_cells(row: &PgRow) -> Result<(Vec<serde_json::Value>, usize)> {
    decode_postgres_prefix(row, row.columns().len())
}

pub(super) fn decode_postgres_prefix(
    row: &PgRow,
    col_count: usize,
) -> Result<(Vec<serde_json::Value>, usize)> {
    let mut vals = Vec::with_capacity(col_count);
    let mut row_bytes: usize = 0;

    for idx in 0..col_count {
        let raw = row.try_get_raw(idx)?;
        if raw.is_null() {
            row_bytes = row_bytes.saturating_add(4);
            vals.push(serde_json::Value::Null);
            continue;
        }
        let ty = raw.type_info().name().to_ascii_uppercase();
        let (cell, bytes) = match ty.as_str() {
            "BOOL" => (serde_json::Value::Bool(row.try_get_unchecked::<bool, _>(idx)?), 5),
            "INT2" => (
                serde_json::Value::from(i64::from(row.try_get_unchecked::<i16, _>(idx)?)),
                8,
            ),
            "INT4" => (
                serde_json::Value::from(i64::from(row.try_get_unchecked::<i32, _>(idx)?)),
                8,
            ),
            "INT8" => (serde_json::Value::from(row.try_get_unchecked::<i64, _>(idx)?), 8),
            "FLOAT4" => json_number_from_f64(f64::from(row.try_get_unchecked::<f32, _>(idx)?)),
            "FLOAT8" => json_number_from_f64(row.try_get_unchecked::<f64, _>(idx)?),
            "JSON" | "JSONB" => flat_json_cell(row.try_get(idx)?),
            "BYTEA" => {
                let b = row.try_get_unchecked::<Vec<u8>, _>(idx)?;
                let s = format_sql_blob_cell(&b);
                let len = s.len();
                (serde_json::Value::String(s), len)
            }
            _ => {
                let text_opt = if raw.format() == sqlx::postgres::PgValueFormat::Text {
                    raw.as_str().ok().map(str::to_owned)
                } else {
                    row.try_get::<String, _>(idx)
                        .ok()
                        .or_else(|| raw.as_str().ok().map(str::to_owned))
                };
                if let Some(s) = text_opt {
                    if matches!(ty.as_str(), "NUMERIC" | "DECIMAL") {
                        decode_exact_decimal_str(s)
                    } else {
                        let len = s.len();
                        (serde_json::Value::String(s), len)
                    }
                } else {
                    let b = raw.as_bytes().map_err(sqlx::Error::Decode)?;
                    let s = format_sql_blob_cell(b);
                    let len = s.len();
                    (serde_json::Value::String(s), len)
                }
            }
        };
        row_bytes = row_bytes.saturating_add(bytes);
        vals.push(cell);
    }

    Ok((vals, row_bytes))
}

/// Decode a live [`MySqlRow`] into `(values, row_approx_bytes)`.
pub fn decode_mysql_row_cells(row: &MySqlRow) -> Result<(Vec<serde_json::Value>, usize)> {
    decode_mysql_prefix(row, row.columns().len())
}

pub(super) fn decode_mysql_prefix(
    row: &MySqlRow,
    col_count: usize,
) -> Result<(Vec<serde_json::Value>, usize)> {
    let mut vals = Vec::with_capacity(col_count);
    let mut row_bytes: usize = 0;

    for idx in 0..col_count {
        let raw = row.try_get_raw(idx)?;
        if raw.is_null() {
            row_bytes = row_bytes.saturating_add(4);
            vals.push(serde_json::Value::Null);
            continue;
        }
        let ty = raw.type_info().name().to_ascii_uppercase();
        let (cell, bytes) = if ty == "BOOLEAN" || ty == "BOOL" || ty == "TINYINT(1)" {
            // SQLx names signed and unsigned TINYINT(1) alike; its type
            // compatibility check also reads the column's unsigned flag.
            let n = if <u8 as sqlx::Type<sqlx::MySql>>::compatible(&raw.type_info()) {
                i64::from(row.try_get::<u8, _>(idx)?)
            } else {
                i64::from(row.try_get::<i8, _>(idx)?)
            };
            match n {
                0 => (serde_json::Value::Bool(false), 5),
                1 => (serde_json::Value::Bool(true), 5),
                other => (serde_json::Value::from(other), 8),
            }
        } else if ty.contains("INT") && ty.contains("UNSIGNED") {
            (serde_json::Value::from(row.try_get_unchecked::<u64, _>(idx)?), 8)
        } else if ty.contains("INT") || ty == "YEAR" {
            (serde_json::Value::from(row.try_get_unchecked::<i64, _>(idx)?), 8)
        } else if ty == "FLOAT" || ty == "DOUBLE" {
            json_number_from_f64(row.try_get_unchecked::<f64, _>(idx)?)
        } else if ty == "JSON" {
            flat_json_cell(row.try_get(idx)?)
        } else if ty.contains("BLOB") || ty.contains("BINARY") {
            let s = format_sql_blob_cell(&row.try_get_unchecked::<Vec<u8>, _>(idx)?);
            let len = s.len();
            (serde_json::Value::String(s), len)
        } else if let Ok(s) = row.try_get_unchecked::<String, _>(idx) {
            if ty.starts_with("DECIMAL") || ty.starts_with("NUMERIC") {
                decode_exact_decimal_str(s)
            } else {
                let len = s.len();
                (serde_json::Value::String(s), len)
            }
        } else {
            let s = format_sql_blob_cell(&row.try_get_unchecked::<Vec<u8>, _>(idx)?);
            let len = s.len();
            (serde_json::Value::String(s), len)
        };
        row_bytes = row_bytes.saturating_add(bytes);
        vals.push(cell);
    }
    Ok((vals, row_bytes))
}
