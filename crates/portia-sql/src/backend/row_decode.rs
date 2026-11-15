//! Explicit 3-backend `LiveSqlxPool` (`Sqlite` | `Postgres` | `MySql`) and deterministic
//! cell decoding into `serde_json::Value` (`0` `sqlx::AnyPool`, `<= 350` LOC).

use anyhow::Result;
use sha2::{Digest, Sha256};
use sqlx::mysql::{MySqlPool, MySqlRow};
use sqlx::postgres::{PgPool, PgRow};
use sqlx::sqlite::{SqlitePool, SqliteRow};
use sqlx::{Column, Row, TypeInfo, ValueRef};

use super::target::SqlDialectKind;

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

/// Deterministic context-window summary for binary `BLOB` / `BYTEA` / `VARBINARY` cells:
/// - `0` bytes -> `"<blob: 0 bytes>"`
/// - `1..=32` bytes -> `"<blob: N bytes, hex=...>"`
/// - `> 32` bytes -> `"<blob: N bytes, sha256_prefix=...>"` (first 8 digest bytes = 16 hex chars)
#[must_use]
pub fn format_sql_blob_cell(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let to_hex = |slice: &[u8]| {
        let mut out = String::with_capacity(slice.len() * 2);
        for &b in slice {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    };
    if bytes.is_empty() {
        "<blob: 0 bytes>".to_string()
    } else if bytes.len() <= 32 {
        format!("<blob: {} bytes, hex={}>", bytes.len(), to_hex(bytes))
    } else {
        let digest = Sha256::digest(bytes);
        format!(
            "<blob: {} bytes, sha256_prefix={}>",
            bytes.len(),
            to_hex(&digest[..8])
        )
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

/// Canonical `(is_negative, significant_digits, base10_exponent)` representation of an exact
/// decimal string, used to verify whether `f64` round-trips without losing a single decimal digit.
fn canonical_decimal_value(raw: &str) -> Option<(bool, String, i64)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (is_neg, unsigned) = if let Some(rest) = trimmed.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = trimmed.strip_prefix('+') {
        (false, rest)
    } else {
        (false, trimmed)
    };
    let (mantissa, explicit_exp) = match unsigned.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i64>().ok()?),
        None => (unsigned, 0_i64),
    };
    let (int_part, frac_part) = match mantissa.split_once('.') {
        Some((i, f)) => (i, f),
        None => (mantissa, ""),
    };
    if (int_part.is_empty() && frac_part.is_empty())
        || !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let mut digits = String::with_capacity(int_part.len() + frac_part.len());
    digits.push_str(int_part);
    digits.push_str(frac_part);
    let mut exp = explicit_exp.checked_sub(i64::try_from(frac_part.len()).ok()?)?;
    let non_zero_start = digits.find(|c| c != '0');
    let Some(first_nz) = non_zero_start else {
        return Some((false, "0".to_string(), 0));
    };
    let sig = &digits[first_nz..];
    let trimmed_sig = sig.trim_end_matches('0');
    let trailing_zeros = i64::try_from(sig.len() - trimmed_sig.len()).ok()?;
    exp = exp.checked_add(trailing_zeros)?;
    Some((is_neg, trimmed_sig.to_string(), exp))
}

/// Decode a `DECIMAL` / `NUMERIC` string losslessly:
/// - Exact integer strings within `i64`/`u64` become integer `serde_json::Number`s (`0` `f64` loss).
/// - Fractional decimals become `f64` `serde_json::Number`s iff `f64::to_string()` preserves the
///   exact base-10 value; otherwise preserved verbatim as `serde_json::Value::String`.
pub(crate) fn decode_exact_decimal_str(s: String) -> (serde_json::Value, usize) {
    let trimmed = s.trim();
    if !trimmed.contains('.') && !trimmed.contains(['e', 'E']) {
        if let Ok(i) = trimmed.parse::<i64>() {
            return (serde_json::Value::from(i), 8);
        }
        if let Ok(u) = trimmed.parse::<u64>() {
            return (serde_json::Value::from(u), 8);
        }
        let len = s.len();
        return (serde_json::Value::String(s), len);
    }
    if let (Some(orig_canon), Ok(f)) = (canonical_decimal_value(trimmed), trimmed.parse::<f64>()) {
        if f.is_finite() && canonical_decimal_value(&f.to_string()).as_ref() == Some(&orig_canon) {
            return json_number_from_f64(f);
        }
    }
    let len = s.len();
    (serde_json::Value::String(s), len)
}

fn approx_json_bytes(val: &serde_json::Value) -> usize {
    match val {
        serde_json::Value::Null => 4,
        serde_json::Value::Bool(_) => 5,
        serde_json::Value::Number(_) => 8,
        serde_json::Value::String(s) => s.len(),
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => {
            serde_json::to_string(val).map_or(16, |s| s.len())
        }
    }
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
        } else if decl_ty == "BOOLEAN" || runtime_ty == "BOOLEAN" {
            if let Ok(n) = row.try_get_unchecked::<i64, _>(idx) {
                match n {
                    0 => (serde_json::Value::Bool(false), 5),
                    1 => (serde_json::Value::Bool(true), 5),
                    other => (serde_json::Value::from(other), 8),
                }
            } else if let Ok(b) = row.try_get::<bool, _>(idx) {
                (serde_json::Value::Bool(b), 5)
            } else {
                let b: Vec<u8> = row.try_get_unchecked(idx)?;
                let s = String::from_utf8_lossy(&b).into_owned();
                let len = s.len();
                (serde_json::Value::String(s), len)
            }
        } else if runtime_ty == "INTEGER" {
            let n: i64 = row.try_get_unchecked(idx)?;
            (serde_json::Value::from(n), 8)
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
            "JSON" | "JSONB" => {
                let sqlx::types::Json(v) =
                    row.try_get_unchecked::<sqlx::types::Json<serde_json::Value>, _>(idx)?;
                let len = approx_json_bytes(&v);
                (v, len)
            }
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
        let ty = raw.type_info().name().to_ascii_uppercase();
        let (cell, bytes) = if ty == "BOOLEAN" || ty == "BOOL" || ty == "TINYINT(1)" {
            // MySQL `TINYINT(1)` holds `-128..=127`: only `0`/`1` map to `Bool`; others stay numeric.
            if ty.contains("UNSIGNED") {
                match row.try_get_unchecked::<u8, _>(idx)? {
                    0 => (serde_json::Value::Bool(false), 5),
                    1 => (serde_json::Value::Bool(true), 5),
                    other => (serde_json::Value::from(u64::from(other)), 8),
                }
            } else {
                match row.try_get_unchecked::<i8, _>(idx)? {
                    0 => (serde_json::Value::Bool(false), 5),
                    1 => (serde_json::Value::Bool(true), 5),
                    other => (serde_json::Value::from(i64::from(other)), 8),
                }
            }
        } else if ty.contains("INT") && ty.contains("UNSIGNED") {
            (serde_json::Value::from(row.try_get_unchecked::<u64, _>(idx)?), 8)
        } else if ty.contains("INT") || ty == "YEAR" {
            (serde_json::Value::from(row.try_get_unchecked::<i64, _>(idx)?), 8)
        } else if ty == "FLOAT" || ty == "DOUBLE" {
            json_number_from_f64(row.try_get_unchecked::<f64, _>(idx)?)
        } else if ty == "JSON" {
            let sqlx::types::Json(v) =
                row.try_get_unchecked::<sqlx::types::Json<serde_json::Value>, _>(idx)?;
            let len = approx_json_bytes(&v);
            (v, len)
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
