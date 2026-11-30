use anyhow::{bail, Context, Result};
use portia_sql::{SqlScalar, TypedRelation};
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
    /// Compare a replay at the recorded visibility boundary, not at a fresh execution budget.
    pub(super) fn within_observation(mut self, observed: &Self) -> Self {
        if observed.rows_truncated && self.relation.rows.len() > observed.relation.rows.len() {
            self.relation.rows.truncate(observed.relation.rows.len());
            self.rows_truncated = true;
        }
        self
    }

    /// Two `<tool_response>` pages are indistinguishable on the model wire when their truncation
    /// bit and visible rows match (note: `0`-row JSON `ReadOk` omits column headers unless
    /// duplicate columns were projected).
    #[must_use]
    pub fn wire_eq(&self, other: &Self) -> bool {
        self.rows_truncated == other.rows_truncated
            && self.relation.rows == other.relation.rows
            && (self.relation.columns == other.relation.columns
                || (self.relation.rows.is_empty()
                    && (self.relation.columns.is_empty() || other.relation.columns.is_empty())))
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
    Ok(cells
        .into_iter()
        .map(SqlScalar::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()?)
}

pub(super) fn wire_relation(result: portia_sql::ReadonlyQueryOutcome) -> Result<TypedRelation> {
    if let Some(limit) = result.limit_hit {
        bail!(
            "incomplete answer relation: {}",
            limit.describe(result.rows.len())
        );
    }
    let columns = result.columns;
    let rows = result
        .rows
        .iter()
        .map(|row| wire_row_scalars(wire_row_cells(row)))
        .collect::<Result<_>>()?;
    Ok(TypedRelation { columns, rows })
}

pub(super) fn project_wire_page_from_raw(
    raw_columns: &[String],
    raw_rows: &[Vec<serde_json::Value>],
    has_more_rows: bool,
) -> Result<Option<WireVisiblePage>> {
    let Ok(kept_cells) = portia_sql::session::project_wire_read_cells(
        raw_columns,
        raw_rows,
        portia_runtime::MAX_WIRE_OBSERVATION_ROWS,
        raw_rows.len(), has_more_rows,
    ) else { return Ok(None); };
    let rows = kept_cells
        .into_iter()
        .map(wire_row_scalars)
        .collect::<Result<Vec<_>>>()?;
    let rows_truncated = has_more_rows || raw_rows.len() > rows.len();
    Ok(Some(WireVisiblePage {
        relation: TypedRelation { columns: raw_columns.to_owned(), rows },
        rows_truncated,
    }))
}

/// Project a `Mode::Read` query result through the exact `<tool_response>` row (`50`), cell, and
/// byte (`16 KiB`) caps together with its `rows_truncated` wire bit.
pub(super) fn truncated_wire_page(
    result: &portia_sql::ReadonlyQueryOutcome,
) -> Result<Option<WireVisiblePage>> {
    if result.completeness().is_aborted_before_first_row() { return Ok(None); }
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
    use futures::StreamExt;
    use portia_sql::backend::decode_sqlite_row_cells;
    use sqlx::Statement;

    let stmt = conn.prepare(sql).await?;
    let cols: Vec<String> = stmt
        .columns()
        .iter()
        .map(|c| c.name().to_string())
        .collect();
    let max_fetch = portia_runtime::MAX_WIRE_OBSERVATION_ROWS + 1;
    let mut raw_rows = Vec::new();
    {
        let mut stream = stmt.query().fetch(&mut *conn).take(max_fetch);
        while let Some(row) = stream.next().await {
            let (cells, _) = decode_sqlite_row_cells(&row?)?;
            raw_rows.push(cells);
        }
    }
    let has_more = raw_rows.len() > portia_runtime::MAX_WIRE_OBSERVATION_ROWS;
    project_wire_page_from_raw(&cols, &raw_rows, has_more)?.ok_or_else(|| anyhow::anyhow!("read aborted before its first wire-visible row"))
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

/// Check the declared reason against the real pre-state. A prohibited write is tried only
/// inside a rollback-only transaction. Syntax failures and zero-row updates prove no blocker.
pub(super) fn hold_evidence(db: &SqlxMultiDbBackend, sql: &str, basis: &crate::procedural_sql::HoldBasis) -> Result<TypedRelation> {
    let relation = query_sqlite_relation(db, sql)?;
    anyhow::ensure!(!relation.rows.is_empty(), "hold has no physical evidence");
    use crate::procedural_sql::HoldBasis;
    let (write, storage_constraint) = match basis {
        HoldBasis::PendingCoverage => return Ok(relation),
        HoldBasis::StorageConstraint { prohibited_sql } => (prohibited_sql, true),
        HoldBasis::OperatorCondition { withheld_sql } => (withheld_sql, false),
    };
    {
        let schemas = db.discover_schemas_metadata()?;
        anyhow::ensure!(matches!(portia_sql::bind_sql_for_dialect(write, db.dialect(), Some(&schemas))?,
            portia_sql::BoundSqlStatement::Write(_)), "a mutation hold must name a write");
        // The colleague screen opens its authoritative pre-turn snapshot read-only. A
        // read-only error cannot establish a trigger/constraint violation. Clone that
        // exact snapshot (including its committed WAL), preserving inherited changes.
        let isolated;
        let probe = if db.is_read_only() {
            isolated = db.clone_sqlite_isolated()?;
            &isolated
        } else {
            db
        };
        let pool = sqlite_pool(probe)?;
        let outcome = probe.block_on(async {
            let mut tx = pool.begin().await?;
            let outcome = sqlx::query(write).execute(&mut *tx).await;
            tx.rollback().await?;
            Ok::<_, sqlx::Error>(outcome)
        })?;
        match outcome {
            Ok(result) if !storage_constraint && result.rows_affected() > 0 => {}
            Ok(_) if !storage_constraint => bail!("the conditional write has no physical target"),
            Err(e) if !storage_constraint => return Err(anyhow::Error::from(e).context("an operator condition must withhold a physically executable write")),
            Err(sqlx::Error::Database(e)) if e.code().and_then(|s| s.parse::<u32>().ok())
                .is_some_and(|c| c & 255 == 19) => {}
            Err(e) => return Err(anyhow::Error::from(e).context("prohibited write failed without a SQLite constraint violation")),
            Ok(result) => bail!("prohibited write did not violate a SQLite constraint ({} rows affected)", result.rows_affected()),
        }
    }
    Ok(relation)
}

/// Execute a single DML statement on `conn` (SQLite pool connections already enforce `foreign_keys = ON`).
pub fn execute_sqlite_statement(conn: &SqlxMultiDbBackend, sql: &str) -> Result<usize> {
    let pool = sqlite_pool(conn)?;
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
    /// Read names and text values from SQLite tables and views. Return the exact number
    /// of base-table rows scanned, excluding projections of rows by views.
    pub fn extend_from_sqlite(&mut self, db: &SqlxMultiDbBackend) -> Result<usize> {
        let pool = sqlite_pool(db)?;
        let relations: Vec<(String, String)> = db.block_on(sqlx::query_as(
            "SELECT name, type FROM sqlite_schema WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetch_all(pool))?;
        let mut base_rows = 0;
        for (name, kind) in relations {
            self.tables_lower.insert(name.to_ascii_lowercase());
            let relation = query_sqlite_relation(db, &format!("SELECT * FROM {}", crate::procedural_sql::qi(&name)))?;
            if kind == "table" {
                base_rows += relation.rows.len();
            }
            self.columns_lower.extend(relation.columns.iter().map(|name| name.to_ascii_lowercase()));
            let temporal_columns: Vec<String> = db.block_on(sqlx::query_scalar(
                "SELECT name FROM pragma_table_xinfo(?) WHERE upper(trim(type)) IN ('DATE','DATETIME','TIME','TIMESTAMP')"
            ).bind(&name).fetch_all(pool))?;
            // SQLite permits arbitrary text even in DATE columns. Validate with its clock
            // functions so labels and invalid dates still participate in vocabulary isolation.
            let mut clocks = BTreeMap::new();
            for column in temporal_columns {
                let ident = crate::procedural_sql::qi(&column);
                let table = crate::procedural_sql::qi(&name);
                let sql = format!("SELECT DISTINCT {ident} FROM {table} WHERE typeof({ident})='text' AND datetime({ident}) IS NOT NULL");
                let values: Vec<String> = db.block_on(sqlx::query_scalar(&sql).fetch_all(pool))?;
                clocks.insert(column, values.into_iter().collect::<BTreeSet<_>>());
            }
            for row in relation.rows {
                for (column, value) in relation.columns.iter().zip(row) {
                    if let SqlScalar::Text(text) = value {
                        if clocks.get(column).is_some_and(|values| values.contains(&text)) {
                            self.temporal_values_lower.insert(text.to_ascii_lowercase());
                        } else {
                            self.slugs_lower.insert(text.to_ascii_lowercase());
                        }
                    }
                }
            }
        }
        Ok(base_rows)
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
                    SqlScalar::Text(portia_sql::format_sql_blob_cell(&[0, 1]))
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
