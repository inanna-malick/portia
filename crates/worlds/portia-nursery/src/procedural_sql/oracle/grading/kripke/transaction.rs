//! Rollback-only physical worlds for relation and post-write proofs.
use super::super::super::snapshot::{query_wire_page_in_savepoint, snapshot_decimal, truncated_wire_page};
use super::WireVisiblePage;
use anyhow::{bail, ensure, Result};
use futures::{Stream, StreamExt};
use portia_sql::backend::{decode_postgres_row_cells, decode_sqlite_row_cells};
use portia_sql::{LiveSqlxPool, SqlDialectKind, SqlQueryBudget, SqlScalar, SqlxMultiDbBackend, TypedRelation};
use sqlx::{Column, Connection, Executor, Statement, TypeInfo};

/// The wire retains exact PostgreSQL decimals as strings. Only the server's NUMERIC
/// column type allows those cells to serve as quantities in a mathematical witness.
pub(super) struct FiberRelation {
    pub(super) wire: TypedRelation,
    decimal_columns: Vec<usize>,
}

impl FiberRelation {
    /// PostgreSQL sends NUMERIC in decimal notation, even when the physical
    /// result has more significant digits than a binary64 can retain.
    pub(super) fn number(&self, column: usize, cell: &SqlScalar) -> Option<num_rational::BigRational> {
        use num_rational::BigRational;
        if let SqlScalar::Text(text) = cell {
            if !self.decimal_columns.contains(&column) { return None; }
            let (integer, fraction) = text.split_once('.').unwrap_or((text, ""));
            let numerator = format!("{integer}{fraction}").parse().ok()?;
            let scale = i32::try_from(fraction.len()).ok()?;
            return Some(BigRational::from_integer(numerator) / BigRational::from_integer(10.into()).pow(scale));
        }
        super::fiber::number(cell)
    }

    pub(super) fn into_quantities(mut self) -> TypedRelation {
        for row in &mut self.wire.rows {
            for &i in &self.decimal_columns {
                if let SqlScalar::Text(value) = &row[i] {
                    row[i] = snapshot_decimal(value);
                }
            }
        }
        self.wire
    }
}

pub(in crate::procedural_sql::oracle::grading) enum FiberTransaction<'a> {
    Sqlite(sqlx::Transaction<'a, sqlx::Sqlite>),
    Postgres(sqlx::Transaction<'a, sqlx::Postgres>),
}

impl FiberTransaction<'static> {
    pub(in crate::procedural_sql::oracle::grading) async fn open(db: &SqlxMultiDbBackend) -> Result<Self> {
        Ok(match db.pool() {
            LiveSqlxPool::Sqlite(pool) => Self::Sqlite(pool.begin().await?),
            LiveSqlxPool::Postgres(pool) => Self::Postgres(pool.begin().await?),
            LiveSqlxPool::MySql(_) => bail!("unsupported calibration and evaluation backend MySQL"),
        })
    }
}

impl FiberTransaction<'_> {
    pub(in crate::procedural_sql::oracle::grading) fn dialect(&self) -> SqlDialectKind {
        match self {
            Self::Sqlite(_) => SqlDialectKind::Sqlite,
            Self::Postgres(_) => SqlDialectKind::Postgres,
        }
    }

    pub(in crate::procedural_sql::oracle::grading) async fn begin(&mut self) -> Result<FiberTransaction<'_>> {
        Ok(match self {
            Self::Sqlite(tx) => FiberTransaction::Sqlite(tx.begin().await?),
            Self::Postgres(tx) => FiberTransaction::Postgres(tx.begin().await?),
        })
    }

    pub(in crate::procedural_sql::oracle::grading) async fn execute(&mut self, sql: &str) -> Result<()> {
        match self {
            Self::Sqlite(tx) => { sqlx::raw_sql(sql).execute(&mut **tx).await?; }
            Self::Postgres(tx) => { sqlx::raw_sql(sql).execute(&mut **tx).await?; }
        }
        Ok(())
    }

    pub(in crate::procedural_sql::oracle::grading) async fn rollback(self) -> Result<()> {
        match self {
            Self::Sqlite(tx) => tx.rollback().await?,
            Self::Postgres(tx) => tx.rollback().await?,
        }
        Ok(())
    }

    /// A cell-level intervention must not fan out through the original trigger or FK actions.
    pub(super) async fn isolate_write_effects(&mut self) -> Result<()> {
        match self {
            Self::Sqlite(tx) => {
                sqlx::query("PRAGMA defer_foreign_keys = ON").execute(&mut **tx).await?;
                let names: Vec<String> = sqlx::query_scalar(
                    "SELECT name FROM sqlite_schema WHERE type = 'trigger' AND name NOT LIKE 'sqlite_%'",
                ).fetch_all(&mut **tx).await?;
                for name in names {
                    let name = crate::procedural_sql::qi(&name);
                    sqlx::query(&format!("DROP TRIGGER main.{name}")).execute(&mut **tx).await?;
                }
            }
            Self::Postgres(tx) => {
                sqlx::query("SET LOCAL session_replication_role = replica").execute(&mut **tx).await?;
            }
        }
        Ok(())
    }

    pub(super) async fn wire_page(&mut self, sql: &str) -> Result<WireVisiblePage> {
        match self {
            Self::Sqlite(tx) => query_wire_page_in_savepoint(tx, sql).await,
            Self::Postgres(tx) => {
                let budget = SqlQueryBudget { max_materialized_rows: portia_runtime::MAX_WIRE_OBSERVATION_ROWS + 1,
                    ..Default::default() };
                let result = portia_sql::backend::query_postgres_readonly_in_transaction(tx, sql, budget, None).await?;
                truncated_wire_page(&result)?.ok_or_else(|| anyhow::anyhow!("read aborted before its first wire-visible row"))
            }
        }
    }

    pub(super) async fn relation(&mut self, sql: &str) -> Result<TypedRelation> {
        Ok(self.measure(sql).await?.wire)
    }

    pub(super) async fn quantities(&mut self, sql: &str) -> Result<TypedRelation> {
        Ok(self.measure(sql).await?.into_quantities())
    }

    pub(super) async fn measure(&mut self, sql: &str) -> Result<FiberRelation> {
        match self {
            Self::Sqlite(tx) => {
                let stmt = tx.prepare(sql).await?;
                let columns = stmt.columns().iter().map(|c| c.name().to_owned()).collect();
                let wire = bounded_relation(columns, stmt.query().fetch(&mut **tx), decode_sqlite_row_cells).await?;
                Ok(FiberRelation { wire, decimal_columns: Vec::new() })
            }
            Self::Postgres(tx) => {
                // Failed speculative projections must not poison subsequent proofs in the same world.
                let mut read = tx.begin().await?;
                let result = async {
                    let stmt = read.prepare(sql).await?;
                    let columns = stmt.columns().iter().map(|c| c.name().to_owned()).collect();
                    let decimal_columns = stmt.columns().iter().enumerate()
                        .filter(|(_, c)| c.type_info().name() == "NUMERIC")
                        .map(|(i, _)| i).collect();
                    // Match live reads' text protocol for NUMERIC, temporal and domain cells.
                    let wire = bounded_relation(columns, sqlx::raw_sql(sql).fetch(&mut *read), decode_postgres_row_cells).await?;
                    Ok(FiberRelation { wire, decimal_columns })
                }.await;
                read.rollback().await?;
                result
            }
        }
    }
}

async fn bounded_relation<R>(
    columns: Vec<String>,
    mut stream: impl Stream<Item = sqlx::Result<R>> + Unpin,
    decode: impl Fn(&R) -> Result<(Vec<serde_json::Value>, usize)>,
) -> Result<TypedRelation> {
    let budget = SqlQueryBudget::default();
    let deadline = std::time::Instant::now() + budget.max_elapsed;
    let mut materialized = 0;
    let mut rows = Vec::new();
    while let Some(row) = stream.next().await {
        let (cells, bytes) = decode(&row?)?;
        materialized += bytes;
        ensure!(rows.len() < budget.max_materialized_rows && materialized <= budget.max_materialized_bytes
            && std::time::Instant::now() <= deadline, "incomplete query in causal oracle");
        rows.push(cells.into_iter().map(SqlScalar::try_from).collect::<Result<_, _>>()?);
    }
    Ok(TypedRelation { columns, rows })
}
