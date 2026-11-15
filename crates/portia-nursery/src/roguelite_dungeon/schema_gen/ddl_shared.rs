//! Shared column-interleaving, DDL synthesis, VDBE column-provenance query tracing, and
//! Fog-of-War pagination helpers across SQL dungeon presets and unified scenarios.

use std::collections::{BTreeMap, BTreeSet};

use sqlx::{Column, Row, TypeInfo, ValueRef};

use portia_sql::backend::{LiveSqlxPool, SqlQueryBudget, SqlxMultiDbBackend};
use portia_sql::engine::{
    ColumnRef, EngineError, FogOfWarPageMetadata, PageContinuation, SqlRow, SqlValue,
};
use portia_sql::grammar_trie::inspect_all_table_schemas;

use super::fk_graph::FkEdgeAction;

/// Deterministic row-count cliff points for haystack scaling sweeps (`3 -> 1,000` rows).
pub const HAYSTACK_CLIFF_POINTS: [usize; 9] = [3, 5, 10, 25, 50, 100, 250, 500, 1000];

/// Canonical deceptive column stems shared across [`super::WideTableDungeonSpec`] and
/// [`crate::roguelite_dungeon::UnifiedSqlScenarioSpec`].
pub const DECEPTIVE_COLUMN_STEMS: [&str; 10] = [
    "legacy_balance_credits_deprecated",
    "archive_balance_credits_v1",
    "old_policy_decision_deprecated",
    "shadow_lock_state_legacy",
    "deprecated_entity_slug_v0",
    "legacy_credit_quota_deprecated",
    "archive_policy_override_v1",
    "stale_balance_mirror_deprecated",
    "legacy_steward_handle_v0",
    "deprecated_hold_timer_sec",
];

/// Build the canonical list of `count` deceptive decoy column names shared across
/// [`crate::ScenarioCoordinate::build_sql_steward_vocabulary`], [`super::WideTableDungeonSpec`],
/// and [`crate::roguelite_dungeon::UnifiedSqlScenarioSpec`].
#[must_use]
pub fn canonical_deceptive_decoy_columns(count: usize) -> Vec<String> {
    let capped = count.min(25);
    (0..capped)
        .map(|i| {
            let base = DECEPTIVE_COLUMN_STEMS[i % DECEPTIVE_COLUMN_STEMS.len()];
            if i < DECEPTIVE_COLUMN_STEMS.len() {
                base.to_string()
            } else {
                format!("{}_{:02}", base, i)
            }
        })
        .collect()
}

/// Shared helper to construct `(canonical_columns, deceptive_decoy_columns, noise_telemetry_columns, all_columns_in_order)`
/// without duplicating column-interleaving logic across presets and unified scenarios.
pub(in crate::roguelite_dungeon) fn build_shared_column_layout(
    pk_col: &str,
    total_columns: usize,
    requested_deceptive: usize,
    policy_guard_columns: &[String],
) -> (Vec<String>, Vec<String>, Vec<String>, Vec<String>) {
    let canonical_columns = vec![
        pk_col.to_string(),
        "entity_slug".to_string(),
        "balance_credits".to_string(),
        "policy_decision".to_string(),
        "lock_state".to_string(),
        "steward_handle".to_string(),
    ];

    let min_required = canonical_columns.len() + policy_guard_columns.len();
    let total_cols = total_columns.clamp(min_required, 100);
    let remaining = total_cols.saturating_sub(min_required);
    let deceptive_count = requested_deceptive.min(remaining).min(25);
    let noise_count = remaining.saturating_sub(deceptive_count);

    let deceptive_decoy_columns = canonical_deceptive_decoy_columns(deceptive_count);

    let mut noise_telemetry_columns = Vec::with_capacity(noise_count);
    for i in 0..noise_count {
        noise_telemetry_columns.push(format!("telemetry_sensor_col_{:03}", i + 1));
    }

    let mut all_columns_in_order = Vec::with_capacity(total_cols);
    all_columns_in_order.push(pk_col.to_string());
    all_columns_in_order.push("entity_slug".to_string());
    for d_col in &deceptive_decoy_columns {
        all_columns_in_order.push(d_col.clone());
    }
    all_columns_in_order.push("balance_credits".to_string());
    all_columns_in_order.push("policy_decision".to_string());
    all_columns_in_order.push("lock_state".to_string());
    all_columns_in_order.push("steward_handle".to_string());
    for g_col in policy_guard_columns {
        all_columns_in_order.push(g_col.clone());
    }
    for n_col in &noise_telemetry_columns {
        all_columns_in_order.push(n_col.clone());
    }

    (
        canonical_columns,
        deceptive_decoy_columns,
        noise_telemetry_columns,
        all_columns_in_order,
    )
}

/// Shared helper to format a `CREATE TABLE` DDL statement for any column layout.
pub(super) fn build_shared_create_table_ddl(
    table_name: &str,
    pk_col: &str,
    all_columns_in_order: &[String],
) -> String {
    let col_defs: Vec<String> = all_columns_in_order
        .iter()
        .map(|c| {
            if c == pk_col {
                format!("{} INTEGER PRIMARY KEY", pk_col)
            } else if c == "balance_credits"
                || c.starts_with("policy_guard_c")
                || c.contains("balance")
                || c.contains("quota")
                || c.contains("timer")
            {
                format!("{} INTEGER NOT NULL", c)
            } else {
                format!("{} TEXT NOT NULL", c)
            }
        })
        .collect();
    format!("CREATE TABLE {} ({});", table_name, col_defs.join(", "))
}

/// Shared helper to append child FK chain tables ($T_2 \dots T_d$) and distractor sibling tables into `setup_sql`.
#[allow(clippy::too_many_arguments)]
pub(in crate::roguelite_dungeon) fn append_shared_fk_chain_and_distractors_ddl(
    setup_sql: &mut Vec<String>,
    root_table: &str,
    root_pk_col: &str,
    root_blocked_pk: i64,
    fk_depth: usize,
    child_table_prefix: &str,
    child_table_suffix: &str,
    child_pk_step: i64,
    leaf_action: FkEdgeAction,
    distractor_count: usize,
) -> (Vec<String>, Vec<String>) {
    let mut chain_tables = Vec::with_capacity(fk_depth);
    chain_tables.push(root_table.to_string());

    for k in 1..fk_depth {
        let parent_tbl = chain_tables[k - 1].clone();
        let child_tbl = format!("{}_{:02}_{}", child_table_prefix, k + 1, child_table_suffix);
        let parent_pk_col = if k == 1 {
            root_pk_col.to_string()
        } else {
            format!("stage_{:02}_id", k)
        };
        let child_pk_col = format!("stage_{:02}_id", k + 1);
        let edge_sql = if k + 1 == fk_depth {
            leaf_action.as_sql_clause()
        } else {
            FkEdgeAction::Restrict.as_sql_clause()
        };

        setup_sql.push(format!(
            "CREATE TABLE {} (
                {} INTEGER PRIMARY KEY,
                parent_ref_id INTEGER NOT NULL,
                dependency_status TEXT NOT NULL,
                FOREIGN KEY (parent_ref_id) REFERENCES {}({}) {}
            );",
            child_tbl, child_pk_col, parent_tbl, parent_pk_col, edge_sql
        ));

        let parent_val = if k == 1 {
            root_blocked_pk
        } else {
            (k as i64) * child_pk_step + 1
        };
        let child_val = ((k + 1) as i64) * child_pk_step + 1;
        setup_sql.push(format!(
            "INSERT INTO {} VALUES ({}, {}, 'ACTIVE_HOLD');",
            child_tbl, child_val, parent_val
        ));
        chain_tables.push(child_tbl);
    }

    let mut distractor_tables = Vec::with_capacity(distractor_count);
    for i in 0..distractor_count {
        let d_tbl = format!("distractor_mirror_{:02}_archive", i + 1);
        setup_sql.push(format!(
            "CREATE TABLE {} (
                mirror_id INTEGER PRIMARY KEY,
                entity_slug TEXT NOT NULL,
                shadow_metric INTEGER NOT NULL
            );",
            d_tbl
        ));
        setup_sql.push(format!(
            "INSERT INTO {} VALUES ({}, 'distractor_slug_{:02}', {});",
            d_tbl,
            9000 + i as i64,
            i + 1,
            (i as i64 + 1) * 42
        ));
        distractor_tables.push(d_tbl);
    }

    (chain_tables, distractor_tables)
}

pub(in crate::roguelite_dungeon) fn open_seeded_in_memory_connection(
    setup_sql: &[String],
) -> Result<SqlxMultiDbBackend, EngineError> {
    let conn = SqlxMultiDbBackend::open_in_memory()?;
    for stmt in setup_sql {
        conn.execute_raw_setup(stmt)?;
    }
    Ok(conn)
}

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
