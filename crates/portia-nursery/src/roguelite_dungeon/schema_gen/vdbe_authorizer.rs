//! VDBE column-provenance query tracing and Fog-of-War pagination helpers.

use std::collections::{BTreeMap, BTreeSet};

use sqlx::{Column, Row, TypeInfo, ValueRef};

use portia_sql::backend::{LiveSqlxPool, SqlQueryBudget, SqlxMultiDbBackend};
use portia_sql::engine::{
    ColumnRef, EngineError, FogOfWarPageMetadata, PageContinuation, SqlRow, SqlValue,
};
use portia_sql::grammar_trie::inspect_all_table_schemas;

pub(super) fn query_rows_with_authorizer(
    conn: &SqlxMultiDbBackend,
    sql: &str,
) -> Result<(Vec<SqlRow>, BTreeSet<ColumnRef>), EngineError> {
    let schemas = inspect_all_table_schemas(conn)?;
    let schema_by_lower: BTreeMap<String, portia_core::TableSchema> = schemas
        .into_iter()
        .map(|s| (s.table_name.to_lowercase(), s))
        .collect();

    let LiveSqlxPool::Sqlite(pool) = conn.pool() else {
        let out = conn.query_readonly(
            sql,
            SqlQueryBudget {
                max_materialized_rows: usize::MAX,
                max_materialized_bytes: usize::MAX,
                ..SqlQueryBudget::default()
            },
            None,
        )?;
        let rows_out: Vec<SqlRow> = out
            .rows
            .iter()
            .map(|vals| {
                out.columns
                    .iter()
                    .zip(vals.iter())
                    .map(|(c, v)| (c.clone(), SqlValue::from_json_value(v)))
                    .collect()
            })
            .collect();
        return Ok((rows_out, BTreeSet::new()));
    };

    let explain_sql = format!("EXPLAIN {sql}");
    conn.block_on(async {
        let roots: Vec<(i64, String)> = sqlx::query_as(
            "SELECT rootpage, tbl_name FROM sqlite_master WHERE rootpage > 0 AND tbl_name NOT LIKE 'sqlite_%'",
        )
        .fetch_all(pool)
        .await?;
        let root_map: BTreeMap<i64, String> = roots
            .into_iter()
            .map(|(rp, tbl)| (rp, tbl.to_lowercase()))
            .collect();

        let ops = sqlx::query(&explain_sql).fetch_all(pool).await?;
        let mut cursor_to_table: BTreeMap<i64, String> = BTreeMap::new();
        let mut trace_cols = BTreeSet::new();
        for op in ops {
            let opcode: String = op.try_get(1)?;
            let p1: i64 = op.try_get(2)?;
            let p2: i64 = op.try_get(3)?;
            let p3: i64 = op.try_get(4)?;
            match opcode.as_str() {
                "OpenWrite" => {
                    return Err(EngineError::Backend(
                        "SQLReadAuthorizerDenied: VDBE plan attempted OpenWrite".into(),
                    ));
                }
                "OpenRead" if p3 == 0 => {
                    if let Some(tbl) = root_map.get(&p2) {
                        cursor_to_table.insert(p1, tbl.clone());
                    }
                }
                "Rowid" => {
                    if let Some(tbl) = cursor_to_table.get(&p1) {
                        let col_name = schema_by_lower
                            .get(tbl)
                            .and_then(|sc| sc.primary_key_column())
                            .unwrap_or("rowid")
                            .to_lowercase();
                        trace_cols.insert(ColumnRef::new(tbl.clone(), col_name));
                    }
                }
                "Column" => {
                    if let Some(tbl) = cursor_to_table.get(&p1) {
                        if let Some(sc) = schema_by_lower.get(tbl) {
                            if let Some(col_sc) = usize::try_from(p2)
                                .ok()
                                .and_then(|idx| sc.columns.get(idx))
                            {
                                trace_cols
                                    .insert(ColumnRef::new(tbl.clone(), col_sc.name.to_lowercase()));
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let fetched = sqlx::query(sql).fetch_all(pool).await?;
        let mut rows_out = Vec::with_capacity(fetched.len());
        for row in fetched {
            let mut col_names: Vec<String> = Vec::with_capacity(row.columns().len());
            let mut name_counts: BTreeMap<String, usize> = BTreeMap::new();
            for c in row.columns() {
                let col = c.name().to_string();
                let count = name_counts.entry(col.clone()).or_insert(0);
                *count += 1;
                if *count == 1 && !col_names.contains(&col) {
                    col_names.push(col);
                } else {
                    let mut dup_idx = *count;
                    let mut candidate = format!("{col}#{dup_idx}");
                    while col_names.contains(&candidate) {
                        dup_idx += 1;
                        candidate = format!("{col}#{dup_idx}");
                    }
                    col_names.push(candidate);
                }
            }
            let mut map = BTreeMap::new();
            for (idx, col_key) in col_names.into_iter().enumerate() {
                let raw = row.try_get_raw(idx)?;
                let val = if raw.is_null() {
                    SqlValue::Null
                } else {
                    match raw.type_info().name() {
                        "INTEGER" => SqlValue::Integer(row.try_get_unchecked::<i64, _>(idx)?),
                        "REAL" => SqlValue::Real(row.try_get_unchecked::<f64, _>(idx)?),
                        "BLOB" => SqlValue::Blob(row.try_get_unchecked::<Vec<u8>, _>(idx)?),
                        _ => {
                            let bytes: Vec<u8> = row.try_get_unchecked(idx)?;
                            SqlValue::Text(String::from_utf8_lossy(&bytes).into_owned())
                        }
                    }
                };
                map.insert(col_key, val);
            }
            rows_out.push(map);
        }
        Ok((rows_out, trace_cols))
    })
}

pub(super) fn build_fog_page_metadata(
    rows: &mut Vec<SqlRow>,
    max_page_rows: usize,
) -> FogOfWarPageMetadata {
    let total_matching_rows = rows.len();
    let continuation = if total_matching_rows > max_page_rows {
        rows.truncate(max_page_rows);
        PageContinuation::More {
            next_offset: rows.len(),
            hint: format!(
                "Use WHERE predicate or LIMIT {} OFFSET {}",
                max_page_rows,
                rows.len()
            ),
        }
    } else {
        PageContinuation::Complete
    };
    FogOfWarPageMetadata {
        total_matching_rows,
        returned_rows: rows.len(),
        continuation,
    }
}
