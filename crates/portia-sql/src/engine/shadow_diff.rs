//! Whole-database snapshots, isolated `VACUUM INTO` shadow cloning, and primary-key-aware
//! relational diffing over [`SqlxMultiDbBackend`].

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use portia_sql_types::SqlScalar;
use sqlx::{Column, Row, TypeInfo, ValueRef};

use crate::backend::{LiveSqlxPool, SqlDialectKind, SqlQueryBudget, SqlxMultiDbBackend};

use super::authorizer::list_sqlite_user_tables;
use super::types::{
    scalar_from_wire_json, DatabaseSnapshot, EngineError, KeyedRow, RelationalDiff,
    RowModification, SqlRow, TableDiff,
};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum RowBucketKey {
    PrimaryKey(Vec<SqlScalar>),
    FirstCell(SqlScalar),
    Positional(usize),
}

fn decode_sqlite_row_lossless(row: &sqlx::sqlite::SqliteRow) -> Result<SqlRow, EngineError> {
    let mut map = BTreeMap::new();
    for (idx, col) in row.columns().iter().enumerate() {
        let raw = row.try_get_raw(idx)?;
        let val = if raw.is_null() {
            SqlScalar::Null
        } else {
            match raw.type_info().name() {
                "INTEGER" => SqlScalar::Int(row.try_get_unchecked::<i64, _>(idx)?),
                "REAL" => {
                    let f: f64 = row.try_get_unchecked(idx)?;
                    SqlScalar::Real(f.into())
                }
                "BLOB" => SqlScalar::Blob(row.try_get_unchecked::<Vec<u8>, _>(idx)?),
                _ => {
                    let bytes: Vec<u8> = row.try_get_unchecked(idx)?;
                    SqlScalar::Text(String::from_utf8_lossy(&bytes).into_owned())
                }
            }
        };
        map.insert(col.name().to_string(), val);
    }
    Ok(map)
}

/// Dump all user tables and their deterministically ordered rows from `db`.
pub fn dump_all_tables(db: &SqlxMultiDbBackend) -> Result<DatabaseSnapshot, EngineError> {
    let tables = list_sqlite_user_tables(db)?;
    let mut snapshot = BTreeMap::new();

    match db.pool() {
        LiveSqlxPool::Sqlite(pool) => {
            for table in tables {
                let quoted = SqlDialectKind::Sqlite.quote_ident(&table);
                let sql = format!("SELECT * FROM {quoted}");
                let rows = db.runtime.block_on(sqlx::query(&sql).fetch_all(pool))?;
                let mut rows_out: Vec<SqlRow> = rows
                    .iter()
                    .map(decode_sqlite_row_lossless)
                    .collect::<Result<Vec<_>, _>>()?;
                rows_out.sort();
                snapshot.insert(table, rows_out);
            }
        }
        LiveSqlxPool::Postgres(_) | LiveSqlxPool::MySql(_) => {
            let dialect = db.dialect();
            let budget = SqlQueryBudget {
                max_materialized_rows: usize::MAX,
                max_materialized_bytes: usize::MAX,
                max_elapsed: Duration::from_secs(30),
            };
            for table in tables {
                let out = db.query_readonly(
                    &format!("SELECT * FROM {}", dialect.quote_ident(&table)),
                    budget,
                    None,
                )?;
                if let Some(hit) = out.limit_hit {
                    return Err(EngineError::Backend(format!(
                        "ShadowSnapshotTruncated: table `{table}` hit {}",
                        hit.describe(out.rows.len())
                    )));
                }
                let mut rows_out: Vec<SqlRow> = out
                    .rows
                    .iter()
                    .map(|vals| {
                        out.columns
                            .iter()
                            .zip(vals.iter())
                            .map(|(c, v)| (c.clone(), scalar_from_wire_json(v)))
                            .collect()
                    })
                    .collect();
                rows_out.sort();
                snapshot.insert(table, rows_out);
            }
        }
    }
    Ok(snapshot)
}

/// Clone a SQLite [`SqlxMultiDbBackend`] (including `:memory:` or live WAL) into an isolated
/// `TempDir`-backed [`SqlxMultiDbBackend`] via native `VACUUM INTO`.
pub fn clone_backend_to_temp(src: &SqlxMultiDbBackend) -> Result<SqlxMultiDbBackend, EngineError> {
    Ok(src.clone_sqlite_isolated()?)
}

fn table_pk_lookup_key(dialect: SqlDialectKind, table_name: &str) -> String {
    match dialect {
        SqlDialectKind::Sqlite => table_name.to_ascii_lowercase(),
        SqlDialectKind::Postgres | SqlDialectKind::MySql => table_name.to_string(),
    }
}

fn primary_key_map(db: &SqlxMultiDbBackend) -> Result<BTreeMap<String, Vec<String>>, EngineError> {
    let dialect = db.dialect();
    Ok(db
        .discover_schemas_metadata()?
        .into_iter()
        .map(|schema| {
            let pks = schema
                .columns
                .into_iter()
                .filter(|c| c.is_primary_key())
                .map(|c| c.name)
                .collect();
            (table_pk_lookup_key(dialect, &schema.table_name), pks)
        })
        .collect())
}

/// Compute the algebraic [`RelationalDiff`] between `agent_db` and `ref_db` across all user tables.
pub fn diff_shadow_databases(
    agent_db: &SqlxMultiDbBackend,
    ref_db: &SqlxMultiDbBackend,
) -> Result<RelationalDiff, EngineError> {
    let agent_dump = dump_all_tables(agent_db)?;
    let ref_dump = dump_all_tables(ref_db)?;
    let agent_pks = primary_key_map(agent_db)?;
    let ref_pks = primary_key_map(ref_db)?;

    let all_tables: BTreeSet<String> = agent_dump.keys().chain(ref_dump.keys()).cloned().collect();
    let mut table_diffs = BTreeMap::new();

    for table in all_tables {
        let a_rows = agent_dump.get(&table).cloned().unwrap_or_default();
        let r_rows = ref_dump.get(&table).cloned().unwrap_or_default();
        if a_rows == r_rows {
            continue;
        }
        let agent_key = table_pk_lookup_key(agent_db.dialect(), &table);
        let ref_key = table_pk_lookup_key(ref_db.dialect(), &table);
        let pk_cols = agent_pks
            .get(&agent_key)
            .filter(|v| !v.is_empty())
            .or_else(|| ref_pks.get(&ref_key))
            .cloned()
            .unwrap_or_default();

        let mut a_buckets: BTreeMap<RowBucketKey, Vec<KeyedRow>> = BTreeMap::new();
        for (i, row) in a_rows.into_iter().enumerate() {
            let (bucket_key, primary_key) = extract_row_primary_key(&row, &pk_cols, i);
            a_buckets
                .entry(bucket_key)
                .or_default()
                .push(KeyedRow { primary_key, row });
        }
        let mut r_buckets: BTreeMap<RowBucketKey, Vec<KeyedRow>> = BTreeMap::new();
        for (i, row) in r_rows.into_iter().enumerate() {
            let (bucket_key, primary_key) = extract_row_primary_key(&row, &pk_cols, i);
            r_buckets
                .entry(bucket_key)
                .or_default()
                .push(KeyedRow { primary_key, row });
        }

        let all_keys: BTreeSet<RowBucketKey> =
            a_buckets.keys().chain(r_buckets.keys()).cloned().collect();
        let mut tdiff = TableDiff::default();
        for b_key in all_keys {
            let mut a_list = a_buckets.remove(&b_key).unwrap_or_default();
            let mut r_list = r_buckets.remove(&b_key).unwrap_or_default();

            let mut a_idx = 0;
            while a_idx < a_list.len() {
                if let Some(r_pos) = r_list.iter().position(|r| r.row == a_list[a_idx].row) {
                    a_list.remove(a_idx);
                    r_list.remove(r_pos);
                } else {
                    a_idx += 1;
                }
            }

            let common_len = a_list.len().min(r_list.len());
            for idx in 0..common_len {
                tdiff.modified_rows.push(RowModification {
                    primary_key: a_list[idx].primary_key.clone(),
                    expected_row: r_list[idx].row.clone(),
                    actual_row: a_list[idx].row.clone(),
                });
            }
            for extra_a in a_list.into_iter().skip(common_len) {
                tdiff.inserted_rows.push(extra_a);
            }
            for extra_r in r_list.into_iter().skip(common_len) {
                tdiff.deleted_rows.push(extra_r);
            }
        }
        if !tdiff.is_empty() {
            table_diffs.insert(table, tdiff);
        }
    }

    let session_changeset_bytes = serde_json::to_vec(&table_diffs).unwrap_or_default();
    Ok(RelationalDiff {
        table_diffs,
        session_changeset_bytes,
    })
}

/// Whole-database shadow relational equivalence check across all user tables.
pub fn verify_shadow_equivalence(
    agent_db: &SqlxMultiDbBackend,
    ref_db: &SqlxMultiDbBackend,
) -> Result<bool, EngineError> {
    Ok(diff_shadow_databases(agent_db, ref_db)?.is_equivalent())
}

fn extract_row_primary_key(
    row: &SqlRow,
    pk_cols: &[String],
    fallback_idx: usize,
) -> (RowBucketKey, SqlScalar) {
    if pk_cols.len() == 1 {
        if let Some(val) = row.get(&pk_cols[0]) {
            return (RowBucketKey::PrimaryKey(vec![val.clone()]), val.clone());
        }
    } else if pk_cols.len() > 1 {
        let pk_vals: Vec<SqlScalar> = pk_cols
            .iter()
            .map(|c| row.get(c).cloned().unwrap_or(SqlScalar::Null))
            .collect();
        let pk_display = SqlScalar::Text(
            serde_json::to_string(&pk_vals).unwrap_or_else(|_| format!("idx:{fallback_idx}")),
        );
        return (RowBucketKey::PrimaryKey(pk_vals), pk_display);
    }
    if let Some((_, first_val)) = row.iter().next() {
        return (RowBucketKey::FirstCell(first_val.clone()), first_val.clone());
    }
    (
        RowBucketKey::Positional(fallback_idx),
        SqlScalar::Int(fallback_idx as i64),
    )
}
