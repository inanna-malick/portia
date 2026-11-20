use anyhow::{bail, Context, Result};
use portia_core::{SqlScalar, TypedRelation};
use portia_sql::{DbTarget, LiveSqlxPool, SqlQueryBudget, SqlxMultiDbBackend};
use serde::{Deserialize, Serialize};
use sqlx::{sqlite::SqlitePool, Column, Executor, Row, TypeInfo, ValueRef};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

/// Whole-database sorted row-multiset snapshot of a SQLite instance.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TypedDbSnapshot {
    pub tables: BTreeMap<String, TypedRelation>,
}

/// Per-table row multiset delta between two [`TypedDbSnapshot`]s.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TableDiff {
    pub table_name: String,
    pub removed_rows: Vec<Vec<SqlScalar>>,
    pub added_rows: Vec<Vec<SqlScalar>>,
}

/// Whole-database delta between two [`TypedDbSnapshot`]s.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TypedDbDiff {
    pub tables: Vec<TableDiff>,
}

impl TypedDbDiff {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tables.is_empty()
    }

    #[must_use]
    pub fn summary(&self) -> String {
        let parts: Vec<String> = self
            .tables
            .iter()
            .map(|t| {
                format!(
                    "{}(+{}/-{})",
                    t.table_name,
                    t.added_rows.len(),
                    t.removed_rows.len()
                )
            })
            .collect();
        if parts.is_empty() {
            "no changes".to_string()
        } else {
            parts.join(", ")
        }
    }
}

pub(super) fn sqlite_pool(conn: &SqlxMultiDbBackend) -> Result<&SqlitePool> {
    match conn.pool() {
        LiveSqlxPool::Sqlite(pool) => Ok(pool),
        LiveSqlxPool::Postgres(_) | LiveSqlxPool::MySql(_) => {
            bail!("procedural_sql shadow oracle requires SQLite backend")
        }
    }
}

/// Wire-visible `<tool_response>` page (`<= 50` rows, `<= 16 KiB`) plus explicit truncation bit.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WireVisiblePage {
    pub relation: TypedRelation,
    pub rows_truncated: bool,
}

impl WireVisiblePage {
    /// Two `<tool_response>` pages are indistinguishable on the model wire when their truncation
    /// bit and visible rows match (note: `0`-row JSON `ReadOk` omits column headers unless
    /// duplicate columns were projected).
    #[must_use]
    pub fn wire_eq(&self, other: &Self) -> bool {
        self.rows_truncated == other.rows_truncated
            && self.relation.rows == other.relation.rows
            && (self.relation.rows.is_empty() || self.relation.columns == other.relation.columns)
    }
}

/// Query all expected answer rows using the same cell and column rendering as ReadOk.
pub fn query_wire_relation(db: &SqlxMultiDbBackend, sql: &str) -> Result<TypedRelation> {
    wire_relation(db.query_readonly(sql, SqlQueryBudget::default(), None)?)
}

fn wire_row_cells(row: &[serde_json::Value]) -> Vec<serde_json::Value> {
    row.iter()
        .map(portia_runtime::truncate_wire_cell_value)
        .collect()
}

fn wire_row_scalars(cells: Vec<serde_json::Value>) -> Result<Vec<SqlScalar>> {
    cells.into_iter().map(SqlScalar::try_from).collect()
}

pub(super) fn wire_relation(result: portia_sql::ReadonlyQueryOutcome) -> Result<TypedRelation> {
    if let Some(limit) = result.limit_hit {
        bail!(
            "incomplete answer relation: {}",
            limit.describe(result.rows.len())
        );
    }
    let columns = portia_runtime::allocate_unique_json_column_keys(&result.columns);
    let rows = result
        .rows
        .iter()
        .map(|row| wire_row_scalars(wire_row_cells(row)))
        .collect::<Result<_>>()?;
    Ok(TypedRelation { columns, rows })
}

fn project_wire_page_from_raw(
    raw_columns: &[String],
    raw_rows: &[Vec<serde_json::Value>],
    has_more_rows: bool,
) -> Result<WireVisiblePage> {
    const WIRE_ENVELOPE_OVERHEAD_BYTES: usize = 512;
    let mut seen_cols = BTreeSet::new();
    let has_duplicate_columns = raw_columns.iter().any(|c| !seen_cols.insert(c.as_str()));
    let columns = portia_runtime::allocate_unique_json_column_keys(raw_columns);
    let budget = portia_sql::session::MAX_WIRE_OBSERVATION_BYTES
        .saturating_sub(WIRE_ENVELOPE_OVERHEAD_BYTES);
    let cap = portia_runtime::MAX_WIRE_OBSERVATION_ROWS;
    let candidate_rows = &raw_rows[..raw_rows.len().min(cap)];
    let mut used_bytes = if has_duplicate_columns {
        serde_json::to_string(raw_columns).map_or(0, |s| s.len() + 20)
    } else {
        2
    };
    let mut rows = Vec::with_capacity(candidate_rows.len());
    for raw_row in candidate_rows {
        let cells = wire_row_cells(raw_row);
        let map: serde_json::Map<String, serde_json::Value> =
            columns.iter().cloned().zip(cells.iter().cloned()).collect();
        let row_bytes = serde_json::to_string(&map).map_or(0, |s| s.len() + 1)
            + if has_duplicate_columns {
                serde_json::to_string(&cells).map_or(0, |s| s.len() + 1)
            } else {
                0
            };
        if !rows.is_empty() && used_bytes + row_bytes > budget {
            break;
        }
        used_bytes += row_bytes;
        rows.push(wire_row_scalars(cells)?);
    }
    let rows_truncated = has_more_rows || raw_rows.len() > rows.len();
    Ok(WireVisiblePage {
        relation: TypedRelation { columns, rows },
        rows_truncated,
    })
}

/// Project a `Mode::Read` query result through the exact `<tool_response>` row (`50`), cell, and
/// byte (`16 KiB`) caps together with its `rows_truncated` wire bit.
pub(super) fn truncated_wire_page(
    result: portia_sql::ReadonlyQueryOutcome,
) -> Result<WireVisiblePage> {
    project_wire_page_from_raw(
        &result.columns,
        &result.rows,
        result.limit_hit.is_some(),
    )
}

/// Evaluate `sql` inside an active SQLite `SAVEPOINT` connection, decoding up to
/// `MAX_WIRE_OBSERVATION_ROWS + 1` (`51`) rows to compute the exact [`WireVisiblePage`].
pub(super) async fn query_wire_page_in_savepoint(
    conn: &mut sqlx::SqliteConnection,
    sql: &str,
) -> Result<WireVisiblePage> {
    use portia_sql::backend::decode_sqlite_row_cells;
    use sqlx::Statement;

    let stmt = conn.prepare(sql).await?;
    let cols: Vec<String> = stmt
        .columns()
        .iter()
        .map(|c| c.name().to_string())
        .collect();
    let max_fetch = portia_runtime::MAX_WIRE_OBSERVATION_ROWS + 1;
    let fetched = stmt.query().fetch_all(&mut *conn).await?;
    let mut raw_rows = Vec::with_capacity(fetched.len().min(max_fetch));
    for row in fetched.into_iter().take(max_fetch) {
        let (cells, _) = decode_sqlite_row_cells(&row)?;
        raw_rows.push(cells);
    }
    let has_more = raw_rows.len() > portia_runtime::MAX_WIRE_OBSERVATION_ROWS;
    project_wire_page_from_raw(&cols, &raw_rows, has_more)
}

/// Read SQLite storage classes without formatting values for display.
pub fn query_sqlite_relation(conn: &SqlxMultiDbBackend, sql: &str) -> Result<TypedRelation> {
    let pool = sqlite_pool(conn)?;
    let rows = conn.block_on(sqlx::query(sql).fetch_all(pool))?;
    let names =
        |cols: &[sqlx::sqlite::SqliteColumn]| cols.iter().map(|c| c.name().to_owned()).collect();
    let columns = match rows.first() {
        Some(row) => names(row.columns()),
        None => names(conn.block_on(pool.describe(sql))?.columns()),
    };
    let rows = rows
        .iter()
        .map(|row| {
            (0..row.len())
                .map(|idx| {
                    let value = row.try_get_raw(idx)?;
                    if value.is_null() {
                        return Ok(SqlScalar::Null);
                    }
                    Ok(match value.type_info().name() {
                        "NULL" => SqlScalar::Null,
                        "INTEGER" | "BOOLEAN" => SqlScalar::Int(row.try_get_unchecked(idx)?),
                        "REAL" => SqlScalar::Real(row.try_get_unchecked::<f64, _>(idx)?.into()),
                        "BLOB" => SqlScalar::Blob(row.try_get_unchecked(idx)?),
                        "TEXT" | "NUMERIC" | "DATE" | "TIME" | "DATETIME" => {
                            SqlScalar::Text(row.try_get_unchecked::<String, _>(idx)?)
                        }
                        other => bail!(
                            "unsupported SQLite storage class `{other}` at column index {idx}"
                        ),
                    })
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(TypedRelation { columns, rows })
}

/// Execute a single DML statement on `conn` with `PRAGMA foreign_keys = ON;` enforced.
pub fn execute_sqlite_statement(conn: &SqlxMultiDbBackend, sql: &str) -> Result<usize> {
    let pool = sqlite_pool(conn)?;
    conn.block_on(sqlx::query("PRAGMA foreign_keys = ON;").execute(pool))
        .context("enable foreign_keys")?;
    let res = conn
        .block_on(sqlx::query(sql).execute(pool))
        .with_context(|| format!("SQLite statement failed on {sql:?}"))?;
    Ok(res.rows_affected() as usize)
}

fn multiset_diff(left: &[Vec<SqlScalar>], right: &[Vec<SqlScalar>]) -> Vec<Vec<SqlScalar>> {
    let mut counts: BTreeMap<&Vec<SqlScalar>, usize> = BTreeMap::new();
    for row in right {
        *counts.entry(row).or_insert(0) += 1;
    }
    let mut out = Vec::new();
    for row in left {
        if let Some(c) = counts.get_mut(row) {
            if *c > 0 {
                *c -= 1;
                continue;
            }
        }
        out.push(row.clone());
    }
    out
}

impl crate::procedural_sql::WorldIdentifierInventory {
    /// Read physical names and text values, including columns projected by SQLite views.
    pub fn extend_from_sqlite(&mut self, db: &SqlxMultiDbBackend) -> Result<()> {
        let pool = sqlite_pool(db)?;
        let relations: Vec<String> = db.block_on(sqlx::query_scalar(
            "SELECT name FROM sqlite_schema WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetch_all(pool))?;
        for name in relations {
            self.tables_lower.insert(name.to_ascii_lowercase());
            let relation = query_sqlite_relation(db, &format!("SELECT * FROM {}", crate::procedural_sql::qi(&name)))?;
            self.columns_lower.extend(relation.columns.iter().map(|name| name.to_ascii_lowercase()));
            for value in relation.rows.into_iter().flatten() {
                if let SqlScalar::Text(text) = value {
                    self.slugs_lower.insert(text.to_ascii_lowercase());
                }
            }
        }
        Ok(())
    }

    /// Union the materialized identifiers and text values of all SQLite files in a corpus.
    pub fn from_sqlite_directory(path: &Path) -> Result<Self> {
        let mut inventory = Self::default();
        for entry in std::fs::read_dir(path)? {
            let file = entry?.path();
            if file.extension().is_some_and(|ext| ext == "sqlite") {
                let db = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(file.clone()), true)?;
                inventory.extend_from_sqlite(&db).with_context(|| format!("read inventory of {file:?}"))?;
            }
        }
        Ok(inventory)
    }
}

impl TypedDbSnapshot {
    pub fn capture(conn: &SqlxMultiDbBackend) -> Result<Self> {
        let pool = sqlite_pool(conn)?;
        let names: Vec<String> = conn.block_on(
            sqlx::query_scalar(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;",
            )
            .fetch_all(pool),
        )?;
        let mut tables = BTreeMap::new();
        for name in names {
            let sql = format!("SELECT * FROM {}", crate::procedural_sql::qi(&name));
            let mut table = query_sqlite_relation(conn, &sql)?;
            table.rows.sort();
            tables.insert(name, table);
        }
        Ok(Self { tables })
    }

    pub fn capture_file(path: &Path) -> Result<Self> {
        let conn =
            SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(path.to_path_buf()), true)
                .with_context(|| format!("open sqlite snapshot file {path:?}"))?;
        Self::capture(&conn)
    }

    #[must_use]
    pub fn diff(&self, after: &Self) -> TypedDbDiff {
        let names: BTreeSet<&String> = self.tables.keys().chain(after.tables.keys()).collect();
        let mut tables = Vec::new();
        for name in names {
            let left = self
                .tables
                .get(name)
                .map_or(&[][..], |table| table.rows.as_slice());
            let right = after
                .tables
                .get(name)
                .map_or(&[][..], |table| table.rows.as_slice());
            let removed_rows = multiset_diff(left, right);
            let added_rows = multiset_diff(right, left);
            if self.tables.get(name).map(|t| &t.columns)
                != after.tables.get(name).map(|t| &t.columns)
                || !removed_rows.is_empty()
                || !added_rows.is_empty()
            {
                tables.push(TableDiff {
                    table_name: name.clone(),
                    removed_rows,
                    added_rows,
                });
            }
        }
        TypedDbDiff { tables }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answer_relation_uses_wire_cells_for_every_row_and_preserves_native_snapshots() {
        let db = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteMemory, false).unwrap();
        db.execute_raw_setup(
            "CREATE TABLE cells(flag BOOLEAN, bin BLOB);
            WITH RECURSIVE seq(n) AS (VALUES(1) UNION ALL SELECT n + 1 FROM seq WHERE n < 61)
            INSERT INTO cells SELECT 1, X'0001' FROM seq;",
        )
        .unwrap();
        let sql = "SELECT flag, bin FROM cells";
        let wire = query_wire_relation(&db, sql).unwrap();
        assert_eq!(
            wire.rows,
            vec![
                vec![
                    SqlScalar::Bool(true),
                    SqlScalar::Text(portia_core::format_sql_blob_cell(&[0, 1]))
                ];
                61
            ]
        );
        let native = query_sqlite_relation(&db, sql).unwrap();
        assert_eq!(
            native.rows,
            vec![vec![SqlScalar::Int(1), SqlScalar::Blob(vec![0, 1])]; 61]
        );
    }
}
