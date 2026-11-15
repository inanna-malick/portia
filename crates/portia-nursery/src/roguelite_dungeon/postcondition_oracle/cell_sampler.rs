//! Single-cell SQLite/Postgres/MySQL value sampler for reference SQL synthesis.

use sqlx::{Row, TypeInfo, ValueRef};

use portia_sql::backend::{LiveSqlxPool, SqlQueryBudget, SqlxMultiDbBackend};

#[derive(Debug, Clone)]
pub(super) struct SampledSqlCell {
    pub(super) sql_literal: String,
    pub(super) raw_text: String,
    pub(super) int_val: Option<i64>,
}

pub(super) fn sample_sql_cell(conn: &SqlxMultiDbBackend, query: &str) -> Option<SampledSqlCell> {
    match conn.pool() {
        LiveSqlxPool::Sqlite(pool) => {
            let row = conn
                .block_on(sqlx::query(query).fetch_optional(pool))
                .ok()??;
            let raw = row.try_get_raw(0).ok()?;
            if raw.is_null() {
                return None;
            }
            match raw.type_info().name() {
                "INTEGER" => {
                    let i: i64 = row.try_get_unchecked(0).ok()?;
                    Some(SampledSqlCell {
                        sql_literal: i.to_string(),
                        raw_text: i.to_string(),
                        int_val: Some(i),
                    })
                }
                "REAL" => {
                    let f: f64 = row.try_get_unchecked(0).ok()?;
                    Some(SampledSqlCell {
                        sql_literal: f.to_string(),
                        raw_text: f.to_string(),
                        int_val: Some(f as i64),
                    })
                }
                "BLOB" => None,
                _ => {
                    let bytes: Vec<u8> = row.try_get_unchecked(0).ok()?;
                    let s = String::from_utf8_lossy(&bytes).into_owned();
                    let escaped = s.replace('\'', "''");
                    let int_val = s.trim().parse::<i64>().ok();
                    Some(SampledSqlCell {
                        sql_literal: format!("'{escaped}'"),
                        raw_text: s,
                        int_val,
                    })
                }
            }
        }
        LiveSqlxPool::Postgres(_) | LiveSqlxPool::MySql(_) => {
            let out = conn
                .query_readonly(query, SqlQueryBudget::default(), None)
                .ok()?;
            let cell = out.rows.first()?.first()?;
            match cell {
                serde_json::Value::Number(n) => {
                    if let Some(i) = n.as_i64() {
                        Some(SampledSqlCell {
                            sql_literal: i.to_string(),
                            raw_text: i.to_string(),
                            int_val: Some(i),
                        })
                    } else {
                        let f = n.as_f64()?;
                        Some(SampledSqlCell {
                            sql_literal: f.to_string(),
                            raw_text: f.to_string(),
                            int_val: Some(f as i64),
                        })
                    }
                }
                serde_json::Value::String(s) => {
                    let escaped = s.replace('\'', "''");
                    Some(SampledSqlCell {
                        sql_literal: format!("'{escaped}'"),
                        raw_text: s.clone(),
                        int_val: s.trim().parse::<i64>().ok(),
                    })
                }
                serde_json::Value::Null
                | serde_json::Value::Bool(_)
                | serde_json::Value::Array(_)
                | serde_json::Value::Object(_) => None,
            }
        }
    }
}
