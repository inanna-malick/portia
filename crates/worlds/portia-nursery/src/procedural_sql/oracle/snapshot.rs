use anyhow::{bail, Context, Result};
use portia_sql::{SqlScalar, TypedRelation};
use portia_sql::{DbTarget, LiveSqlxPool, SqlQueryBudget, SqlxMultiDbBackend};
use serde::{Deserialize, Serialize};
use sqlx::{sqlite::SqlitePool, Column, Executor, Row, TypeInfo, ValueRef};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

/// Whole-database sorted row multisets of a nursery database.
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
    pub null_elimination: portia_sql::NullElimination,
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
        self.null_elimination == other.null_elimination
            && self.rows_truncated == other.rows_truncated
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
    null_elimination: portia_sql::NullElimination,
) -> Result<Option<WireVisiblePage>> {
    let Ok(kept_cells) = portia_sql::session::project_wire_read_cells(
        raw_columns,
        raw_rows,
        portia_runtime::MAX_WIRE_OBSERVATION_ROWS,
        raw_rows.len(), has_more_rows, null_elimination,
    ) else { return Ok(None); };
    let rows = kept_cells
        .into_iter()
        .map(wire_row_scalars)
        .collect::<Result<Vec<_>>>()?;
    let rows_truncated = has_more_rows || raw_rows.len() > rows.len();
    Ok(Some(WireVisiblePage {
        null_elimination: null_elimination.on_wire(),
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
        result.limit_hit.is_some(), result.null_elimination,
    )
}

/// Evaluate `sql` inside an active SQLite `SAVEPOINT` connection, decoding up to
/// `MAX_WIRE_OBSERVATION_ROWS + 1` (`51`) rows to compute the exact [`WireVisiblePage`].
pub(super) async fn query_wire_page_in_savepoint(
    conn: &mut sqlx::SqliteConnection,
    sql: &str,
) -> Result<WireVisiblePage> {
    let result = portia_sql::backend::query_sqlite_readonly_in_transaction(conn, sql, portia_sql::SqlQueryBudget {
        max_materialized_rows: portia_runtime::MAX_WIRE_OBSERVATION_ROWS + 1, ..Default::default()
    }, None).await?;
    truncated_wire_page(&result)?.ok_or_else(|| anyhow::anyhow!("read aborted before its first wire-visible row"))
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

fn canonical_timestamp(text: &str) -> Option<String> {
    use chrono::{DateTime, NaiveDateTime};
    let utc = DateTime::parse_from_rfc3339(text)
        .or_else(|_| DateTime::parse_from_str(text, "%Y-%m-%d %H:%M:%S%.f%#z"))
        .map(|time| time.naive_utc())
        .or_else(|_| NaiveDateTime::parse_from_str(text, "%Y-%m-%d %H:%M:%S%.f")).ok()?;
    Some(utc.format("%Y-%m-%d %H:%M:%S%.f").to_string())
}

pub(super) fn snapshot_decimal(text: &str) -> SqlScalar {
    // SQLite NUMERIC affinity stores exact integral values as INTEGER. Preserve greater
    // PostgreSQL precision when the shortest round-trip binary64 decimal differs.
    let normalized = if text.contains('.') { text.trim_end_matches('0').trim_end_matches('.') } else { text };
    if let Ok(integer) = normalized.parse::<i64>() { return SqlScalar::Int(integer); }
    if let Ok(real) = normalized.parse::<f64>() {
        if real.is_finite() && real.to_string() == normalized { return SqlScalar::Real(real.into()); }
    }
    SqlScalar::Text(normalized.to_owned())
}

/// Native relational values for durable comparisons, independent of wire display limits.
pub fn query_native_relation(db: &SqlxMultiDbBackend, sql: &str) -> Result<TypedRelation> {
    let pool = match db.pool() {
        LiveSqlxPool::Sqlite(_) => return query_sqlite_relation(db, sql),
        LiveSqlxPool::Postgres(pool) => pool,
        LiveSqlxPool::MySql(_) => bail!("unsupported nursery database"),
    };
    // The simple protocol retains PostgreSQL's canonical text representation of numeric,
    // temporal and domain values, including timestamps and arbitrary precision NUMERIC.
    let records = db.block_on(sqlx::raw_sql(sql).fetch_all(pool))?;
    let names = |cols: &[sqlx::postgres::PgColumn]| cols.iter().map(|c| c.name().to_owned()).collect();
    let columns = match records.first() {
        Some(row) => names(row.columns()),
        None => names(db.block_on(pool.describe(sql))?.columns()),
    };
    let rows = records.iter().map(|row| {
        let (wire, _) = portia_sql::backend::decode_postgres_row_cells(row)?;
        wire.into_iter().enumerate().map(|(i, value)| {
            let raw = row.try_get_raw(i)?;
            if raw.is_null() { return Ok(SqlScalar::Null); }
            Ok(match raw.type_info().name() {
                "BYTEA" => SqlScalar::Blob(row.try_get::<Vec<u8>, _>(i)?),
                "NUMERIC" => {
                    let text = raw.as_str().map_err(sqlx::Error::Decode)?;
                    snapshot_decimal(text)
                }
                "TIMESTAMP" | "TIMESTAMPTZ" => {
                    let text = raw.as_str().map_err(sqlx::Error::Decode)?;
                    SqlScalar::Text(canonical_timestamp(text).unwrap_or_else(|| text.into()))
                }
                _ => SqlScalar::try_from(value)?,
            })
        }).collect::<Result<Vec<_>>>()
    }).collect::<Result<Vec<_>>>()?;
    Ok(TypedRelation { columns, rows })
}

/// Try a submitted write in a rollback-only transaction, preserving SQLSTATE on rejection.
pub(super) fn rollback_write(db: &SqlxMultiDbBackend, sql: &str) -> Result<Result<u64, sqlx::Error>> {
    match db.pool() {
        LiveSqlxPool::Sqlite(pool) => db.block_on(async {
            let mut tx = pool.begin().await?;
            let result = sqlx::query(sql).execute(&mut *tx).await.map(|r| r.rows_affected());
            tx.rollback().await?;
            Ok(result)
        }),
        LiveSqlxPool::Postgres(pool) => db.block_on(async {
            let mut tx = pool.begin().await?;
            let mut result = sqlx::query(sql).execute(&mut *tx).await.map(|r| r.rows_affected());
            if result.is_ok() {
                if let Err(error) = sqlx::query("SET CONSTRAINTS ALL IMMEDIATE").execute(&mut *tx).await {
                    result = Err(error);
                }
            }
            tx.rollback().await?;
            Ok(result)
        }),
        LiveSqlxPool::MySql(_) => bail!("unsupported nursery database"),
    }
}

/// Check the declared reason against the real pre-state. A prohibited write is tried only
/// inside a rollback-only transaction. Syntax failures and zero-row updates prove no blocker.
pub(super) fn hold_evidence(db: &SqlxMultiDbBackend, sql: &str, basis: &crate::procedural_sql::HoldBasis) -> Result<TypedRelation> {
    let relation = query_native_relation(db, sql)?;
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
        let probe = if db.is_read_only() && db.dialect() == portia_sql::SqlDialectKind::Sqlite {
            isolated = db.clone_sqlite_isolated()?;
            &isolated
        } else {
            db
        };
        let outcome = rollback_write(probe, write)?;
        match outcome {
            Ok(affected) if !storage_constraint && affected > 0 => {}
            Ok(_) if !storage_constraint => bail!("the conditional write has no physical target"),
            Err(e) if !storage_constraint => return Err(anyhow::Error::from(e).context("an operator condition must withhold a physically executable write")),
            Err(sqlx::Error::Database(e)) if e.code().is_some_and(|code| match db.dialect() {
                portia_sql::SqlDialectKind::Postgres => code.starts_with("23"),
                portia_sql::SqlDialectKind::Sqlite => code.parse::<u32>().is_ok_and(|code| code & 255 == 19),
                portia_sql::SqlDialectKind::MySql => false,
            }) => {}
            Err(e) => return Err(anyhow::Error::from(e).context("prohibited write failed without a constraint violation")),
            Ok(affected) => bail!("prohibited write did not violate a constraint ({affected} rows affected)"),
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

/// Execute the statement verbatim on the issuing database.
pub fn execute_statement(db: &SqlxMultiDbBackend, sql: &str) -> Result<usize> {
    match db.pool() {
        LiveSqlxPool::Sqlite(_) => execute_sqlite_statement(db, sql),
        LiveSqlxPool::Postgres(pool) => db.block_on(sqlx::query(sql).execute(pool))
            .map(|r| r.rows_affected() as usize).with_context(|| format!("PostgreSQL statement failed on {sql:?}")),
        LiveSqlxPool::MySql(_) => bail!("unsupported nursery database"),
    }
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
        let names: Vec<String> = match conn.pool() {
            LiveSqlxPool::Sqlite(pool) => conn.block_on(sqlx::query_scalar(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetch_all(pool))?,
            LiveSqlxPool::Postgres(pool) => conn.block_on(sqlx::query_scalar(
                "SELECT tablename::text FROM pg_catalog.pg_tables WHERE schemaname = current_schema() ORDER BY tablename"
            ).fetch_all(pool))?,
            LiveSqlxPool::MySql(_) => bail!("unsupported nursery database"),
        };
        let mut tables = BTreeMap::new();
        for name in names {
            let sql = format!("SELECT * FROM {}", crate::procedural_sql::qi(&name));
            let mut table = query_native_relation(conn, &sql)?;
            table.rows.sort();
            tables.insert(name, table);
        }
        Ok(Self { tables })
    }

    /// Compare logical values across dialects. SQLite stores Boolean and temporal
    /// values as integers and text, even when a column declares their logical type.
    /// Same-engine write grading uses `capture` to retain the original SQLite bytes.
    pub fn capture_logical(conn: &SqlxMultiDbBackend) -> Result<Self> {
        let mut snapshot = Self::capture(conn)?;
        if let LiveSqlxPool::Sqlite(pool) = conn.pool() {
            for (name, table) in &mut snapshot.tables {
                let types: Vec<(String, String)> = conn.block_on(sqlx::query_as(
                    "SELECT name, upper(trim(type)) FROM pragma_table_xinfo(?) WHERE upper(trim(type)) IN ('DATETIME','TIMESTAMP','TIMESTAMPTZ','BOOLEAN','BOOL')"
                ).bind(name).fetch_all(pool))?;
                for (column, kind) in types {
                    let Some(index) = table.columns.iter().position(|name| name == &column) else { continue; };
                    for row in &mut table.rows {
                        match (&mut row[index], kind.as_str()) {
                            (SqlScalar::Text(text), "DATETIME" | "TIMESTAMP" | "TIMESTAMPTZ") => {
                                if let Some(time) = canonical_timestamp(text) { *text = time; }
                            }
                            (value @ SqlScalar::Int(0 | 1), "BOOLEAN" | "BOOL") => {
                                *value = SqlScalar::Bool(*value == SqlScalar::Int(1));
                            }
                            _ => {}
                        }
                    }
                }
                table.rows.sort();
            }
        }
        Ok(snapshot)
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
    fn logical_timestamp_parity_preserves_native_sqlite_write_diffs() -> Result<()> {
        let db = SqlxMultiDbBackend::open_in_memory()?;
        db.execute_raw_setup("CREATE TABLE events(t DATETIME); INSERT INTO events VALUES('2005-05-25 01:06:36.000')")?;
        let native = TypedDbSnapshot::capture(&db)?;
        let logical = TypedDbSnapshot::capture_logical(&db)?;
        execute_statement(&db, "UPDATE events SET t='2005-05-25 01:06:36'")?;
        assert!(!native.diff(&TypedDbSnapshot::capture(&db)?).is_empty());
        assert_eq!(logical, TypedDbSnapshot::capture_logical(&db)?);
        Ok(())
    }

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
