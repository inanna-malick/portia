//! Transaction-level read-only streaming, server-side deadline/cancellation enforcement,
//! canonical schema discovery delegation, and bounded transactional write execution (`SqlxMultiDbBackend`).

use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use portia_core::WriteConfirmState;
use crate::schema::TableSchema;
use sqlx::mysql::MySqlPoolOptions;
use sqlx::postgres::PgPoolOptions;
use sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions};
use sqlx::{Column, Connection as _, Executor, Statement as SqlxStatement};

use crate::backend::connection::redaction::RedactedDbDisplay;
use crate::backend::connection::sandbox::DbAccessMode;
use crate::backend::connection::target::{
    validate_readonly_sql, validate_write_sql_qualified, DbTarget, SqlDialectKind,
};
use crate::backend::discovery::{discover_all_table_schemas, discover_single_table_schema};
use crate::backend::{
    collect_bounded_stream, GuardedWriteError, GuardedWriteOutcome, ReadonlyQueryError,
    ReadonlyQueryOutcome, SqlCancellation, SqlQueryBudget, SqlStreamLimitHit,
};
use crate::engine::{QualifiedTableRef, SqlWriteOp, DEFAULT_SQLITE_BUSY_TIMEOUT_MS};

use super::aggregate_inputs::server::ServerAggregate;
use super::row_decode::LiveSqlxPool;
use super::write_tx::{run_mysql_write, run_postgres_write, run_sqlite_write, WriteTxArgs};

fn is_pg_statement_timeout(err: &sqlx::Error) -> bool {
    matches!(err, sqlx::Error::Database(db) if db.code().as_deref() == Some("57014"))
}

fn is_mysql_statement_timeout(err: &sqlx::Error) -> bool {
    matches!(
        err,
        sqlx::Error::Database(db)
            if matches!(db.code().as_deref(), Some("3024" | "70100"))
                || db.message().contains("maximum statement execution time exceeded")
                || db.message().contains("Query execution was interrupted")
    )
}

pub struct SqlxMultiDbBackend {
    pub(in crate::backend) target: DbTarget,
    pub(in crate::backend) pool: LiveSqlxPool,
    pub(crate) runtime: tokio::runtime::Runtime,
    pub(in crate::backend) source_display: RedactedDbDisplay,
    pub(in crate::backend) working_display: RedactedDbDisplay,
    pub(in crate::backend) access_mode: DbAccessMode,
    pub(in crate::backend) initial_access_mode: DbAccessMode,
    pub(in crate::backend) isolated_sandbox: Option<Arc<tempfile::TempDir>>,
    pub(in crate::backend) catalog_discovery_calls: AtomicU64,
    #[cfg(test)]
    pub(crate) fail_data_version_probe: bool,
}

impl SqlxMultiDbBackend {
    pub fn open_target_with_access(target: DbTarget, access: DbAccessMode) -> Result<Self> {
        let read_only = access.is_read_only();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("failed to build worker-local tokio runtime")?;
        let busy = Duration::from_millis(DEFAULT_SQLITE_BUSY_TIMEOUT_MS);
        let pool = runtime.block_on(async {
            match &target {
                DbTarget::SqliteMemory => {
                    let opts = SqliteConnectOptions::new()
                        .filename(":memory:")
                        .foreign_keys(true)
                        .pragma("trusted_schema", "OFF")
                        .busy_timeout(busy);
                    let p = SqlitePoolOptions::new()
                        .max_connections(1)
                        .min_connections(1)
                        .idle_timeout(None)
                        .max_lifetime(None)
                        .connect_with(opts)
                        .await?;
                    Ok::<_, anyhow::Error>(LiveSqlxPool::Sqlite(p))
                }
                DbTarget::SqliteFile(path) => {
                    if read_only && !path.exists() {
                        bail!("SQLite database file not found: `{}`", path.display());
                    }
                    let opts = SqliteConnectOptions::new()
                        .filename(path)
                        .create_if_missing(!read_only)
                        .read_only(read_only)
                        .foreign_keys(true)
                        .pragma("trusted_schema", "OFF")
                        .busy_timeout(busy);
                    Ok(LiveSqlxPool::Sqlite(
                        SqlitePoolOptions::new()
                            .max_connections(1)
                            .min_connections(1)
                            .idle_timeout(None)
                            .max_lifetime(None)
                            .connect_with(opts)
                            .await?,
                    ))
                }
                DbTarget::SqliteUrl(url) => {
                    let mut opts = SqliteConnectOptions::from_str(url)?
                        .foreign_keys(true)
                        .pragma("trusted_schema", "OFF")
                        .busy_timeout(busy);
                    if read_only {
                        opts = opts.read_only(true).create_if_missing(false);
                    }
                    Ok(LiveSqlxPool::Sqlite(
                        SqlitePoolOptions::new()
                            .max_connections(1)
                            .min_connections(1)
                            .idle_timeout(None)
                            .max_lifetime(None)
                            .connect_with(opts)
                            .await?,
                    ))
                }
                DbTarget::PostgresUrl(url) => Ok(LiveSqlxPool::Postgres(
                    PgPoolOptions::new()
                        .max_connections(4)
                        .acquire_timeout(Duration::from_secs(10))
                        .connect(url)
                        .await?,
                )),
                DbTarget::MySqlUrl(url) => Ok(LiveSqlxPool::MySql(
                    MySqlPoolOptions::new()
                        .max_connections(4)
                        .acquire_timeout(Duration::from_secs(10))
                        .after_connect(|conn, _meta| {
                            Box::pin(async move {
                                sqlx::Executor::execute(
                                    conn,
                                    "SET SESSION sql_mode = CONCAT_WS(',', @@sql_mode, 'ANSI_QUOTES', 'PIPES_AS_CONCAT', 'NO_BACKSLASH_ESCAPES')",
                                )
                                .await
                                .map(|_| ())
                            })
                        })
                        .connect(url)
                        .await?,
                )),
            }
        })?;
        let source_display = target.redacted_display();
        let working_display = source_display.clone();
        Ok(Self {
            target,
            pool,
            runtime,
            source_display,
            working_display,
            access_mode: access,
            initial_access_mode: access,
            isolated_sandbox: None,
            catalog_discovery_calls: AtomicU64::new(0),
            #[cfg(test)]
            fail_data_version_probe: false,
        })
    }

    #[must_use]
    pub const fn target(&self) -> &DbTarget {
        &self.target
    }
    #[must_use]
    pub const fn dialect(&self) -> SqlDialectKind {
        self.pool.dialect()
    }
    #[must_use]
    pub const fn pool(&self) -> &LiveSqlxPool {
        &self.pool
    }

    pub fn block_on<F: std::future::Future>(&self, fut: F) -> F::Output {
        self.runtime.block_on(fut)
    }

    /// Namespace whose tables are returned by catalog discovery on this connection.
    pub(crate) fn active_schema_name(&self) -> Result<String> {
        match &self.pool {
            LiveSqlxPool::Sqlite(_) => Ok("main".into()),
            LiveSqlxPool::Postgres(pool) => Ok(self.block_on(sqlx::query_scalar("SELECT COALESCE(current_schema(), 'public')").fetch_one(pool))?),
            LiveSqlxPool::MySql(pool) => Ok(self.block_on(sqlx::query_scalar("SELECT COALESCE(DATABASE(), '')").fetch_one(pool))?),
        }
    }

    pub fn execute_raw_setup(&self, sql: &str) -> Result<()> {
        if self.is_read_only() {
            bail!("ReadOnlyBackend: execute_raw_setup refused on read-only connection");
        }
        self.runtime.block_on(async {
            match &self.pool {
                LiveSqlxPool::Sqlite(p) => {
                    sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = OFF;")
                        .execute(p)
                        .await?;
                    sqlx::raw_sql(sql).execute(p).await?;
                }
                LiveSqlxPool::Postgres(p) => {
                    sqlx::raw_sql(sql).execute(p).await?;
                }
                LiveSqlxPool::MySql(p) => {
                    sqlx::raw_sql(sql).execute(p).await?;
                }
            }
            Ok(())
        })
    }

    /// Discover all non-system tables and valid user views along with bounded/catalog row counts,
    /// foreign keys, and `CHECK` constraints.
    pub fn discover_schemas(&self) -> Result<Vec<TableSchema>> {
        self.runtime
            .block_on(discover_all_table_schemas(&self.pool, true, true))
    }

    /// Discover all non-system tables and valid user views with foreign keys and `CHECK`
    /// constraints. This metadata-only path leaves row counts unknown.
    pub fn discover_schemas_metadata(&self) -> Result<Vec<TableSchema>> {
        self.catalog_discovery_calls.fetch_add(1, Ordering::Relaxed);
        self.runtime
            .block_on(discover_all_table_schemas(&self.pool, false, true))
    }

    /// Return the total number of live `discover_schemas_metadata` catalog queries executed on this handle.
    #[must_use]
    pub fn catalog_discovery_calls(&self) -> u64 {
        self.catalog_discovery_calls.load(Ordering::Relaxed)
    }

    /// Discover base table metadata with foreign keys, `CHECK` constraints and unknown row counts.
    pub fn discover_base_table_schemas(&self) -> Result<Vec<TableSchema>> {
        self.runtime
            .block_on(discover_all_table_schemas(&self.pool, false, false))
    }

    /// Discover a single table or view's [`TableSchema`] (`columns`, `foreign_keys`, `check_constraints`).
    pub fn discover_table_schema(&self, table_name: &str) -> Result<TableSchema> {
        self.runtime
            .block_on(discover_single_table_schema(&self.pool, table_name))
    }

    pub fn query_readonly(
        &self,
        sql: &str,
        budget: SqlQueryBudget,
        cancel_flag: Option<&dyn SqlCancellation>,
    ) -> std::result::Result<ReadonlyQueryOutcome, ReadonlyQueryError> {
        if cancel_flag.is_some_and(SqlCancellation::is_cancelled) {
            return Err(ReadonlyQueryError::QueryCancelled);
        }
        let referenced_tables = validate_readonly_sql(self.dialect(), sql)?;
        self.runtime.block_on(async {
            let mut null_elimination = crate::NullElimination::Unobserved;
            let (columns, rows, limit_hit) = match &self.pool {
                LiveSqlxPool::Sqlite(pool) => {
                    let mut conn = pool.acquire().await?;
                    sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = ON;")
                        .execute(&mut *conn)
                        .await?;
                    let res = {
                        let mut tx = conn.begin().await?;
                        let step = super::sqlite_read::query_sqlite_readonly_in_transaction(&mut tx, sql, budget, cancel_flag).await;
                        tx.rollback().await?;
                        step
                    };
                    if !self.is_read_only() {
                        let _ = sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = OFF;")
                            .execute(&mut *conn)
                            .await;
                    }
                    return res;
                }
                LiveSqlxPool::Postgres(pool) => {
                    let mut tx = pool.begin_with("BEGIN TRANSACTION READ ONLY").await?;
                    let backend_pid: i32 = sqlx::query_scalar("SELECT pg_backend_pid()")
                        .fetch_one(&mut *tx)
                        .await?;
                    let timeout_ms = budget.max_elapsed.as_millis().clamp(1, 3_600_000) as u64;
                    sqlx::raw_sql(&format!("SET LOCAL statement_timeout = '{timeout_ms}ms'"))
                        .execute(&mut *tx)
                        .await?;
                    let started = Instant::now();
                    let step = match tx.prepare(sql).await {
                        Ok(stmt) => 'execute: {
                            let cols: Vec<String> =
                                stmt.columns().iter().map(|c| c.name().to_string()).collect();
                            let ty = match stmt.columns() {
                                [column] => Some(column.type_info().clone()),
                                _ => None,
                            };
                            drop(stmt);
                            let gauge = match ty {
                                Some(ty) => match tokio::time::timeout(
                                    budget.max_elapsed.saturating_sub(started.elapsed()),
                                    ServerAggregate::postgres(&mut tx, sql, &ty),
                                ).await {
                                    Ok(gauge) => gauge,
                                    Err(_) => break 'execute Ok((cols, Vec::new(), Some(
                                        SqlStreamLimitHit::MaxElapsed {
                                            limit_ms: timeout_ms,
                                            elapsed_ms: started.elapsed().as_millis() as u64,
                                        },
                                    ))),
                                },
                                None => None,
                            };
                            let result = collect_bounded_stream(
                                cols,
                                sqlx::raw_sql(ServerAggregate::sql(gauge.as_ref(), sql)).fetch(&mut *tx),
                                (budget, started),
                                cancel_flag,
                                None,
                                is_pg_statement_timeout,
                                |r| ServerAggregate::postgres_row(gauge.as_ref(), r),
                            )
                            .await;
                            null_elimination = ServerAggregate::finish(
                                gauge.as_ref(), matches!(&result, Ok((_, _, None))),
                            );
                            result
                        }
                        Err(_) if cancel_flag.is_some_and(SqlCancellation::is_cancelled) => {
                            Err(ReadonlyQueryError::QueryCancelled)
                        }
                        Err(e) if is_pg_statement_timeout(&e) => Ok((
                            Vec::new(),
                            Vec::new(),
                            Some(SqlStreamLimitHit::MaxElapsed {
                                limit_ms: timeout_ms,
                                elapsed_ms: started.elapsed().as_millis() as u64,
                            }),
                        )),
                        Err(e) => Err(ReadonlyQueryError::Database(e)),
                    };
                    if !matches!(&step, Ok((_, _, None))) {
                        let _ = tokio::time::timeout(
                            Duration::from_millis(25),
                            sqlx::query("SELECT pg_cancel_backend($1)")
                                .bind(backend_pid)
                                .execute(pool),
                        )
                        .await;
                        let _ = tokio::time::timeout(Duration::from_millis(25), tx.rollback()).await;
                    } else {
                        let _ = tx.rollback().await;
                    }
                    step?
                }
                LiveSqlxPool::MySql(pool) => {
                    let mut conn = pool.acquire().await?;
                    sqlx::raw_sql("START TRANSACTION READ ONLY")
                        .execute(&mut *conn)
                        .await?;
                    let started = Instant::now();
                    let gauge = match tokio::time::timeout(
                        budget.max_elapsed, ServerAggregate::mysql_inputs(&mut conn, sql),
                    ).await {
                        Ok(gauge) => gauge,
                        Err(_) => {
                            // Close this socket, including the read-only transaction, if a
                            // concurrent DDL operation held a metadata lock past the budget.
                            drop(conn.detach());
                            if cancel_flag.is_some_and(SqlCancellation::is_cancelled) {
                                return Err(ReadonlyQueryError::QueryCancelled);
                            }
                            return Ok(ReadonlyQueryOutcome {
                                columns: Vec::new(), rows: Vec::new(), referenced_tables,
                                null_elimination: crate::NullElimination::Unobserved,
                                limit_hit: Some(SqlStreamLimitHit::MaxElapsed {
                                    limit_ms: budget.max_elapsed.as_millis() as u64,
                                    elapsed_ms: started.elapsed().as_millis() as u64,
                                }),
                            });
                        }
                    };
                    let conn_id: u64 =
                        sqlx::query_scalar("SELECT CAST(CONNECTION_ID() AS UNSIGNED)")
                            .fetch_one(&mut *conn)
                            .await
                            .unwrap_or(0);
                    let timeout_ms = budget.max_elapsed.as_millis().clamp(1, 3_600_000) as u64;
                    let max_exec_supported =
                        sqlx::raw_sql(&format!("SET SESSION max_execution_time = {timeout_ms}"))
                            .execute(&mut *conn)
                            .await
                            .is_ok();
                    let step = match conn.prepare(sql).await {
                        Ok(stmt) => {
                            let cols: Vec<String> =
                                stmt.columns().iter().map(|c| c.name().to_string()).collect();
                            let ty = match stmt.columns() {
                                [column] => Some(column.type_info().clone()),
                                _ => None,
                            };
                            drop(stmt);
                            let gauge = match (gauge, ty) {
                                (Some(gauge), Some(ty)) => gauge.mysql_result(&mut conn, &ty).await,
                                _ => None,
                            };
                            let result = collect_bounded_stream(
                                cols,
                                sqlx::raw_sql(ServerAggregate::sql(gauge.as_ref(), sql)).fetch(&mut *conn),
                                (budget, started),
                                cancel_flag,
                                None,
                                is_mysql_statement_timeout,
                                |r| ServerAggregate::mysql_row(gauge.as_ref(), r),
                            )
                            .await;
                            null_elimination = ServerAggregate::finish(
                                gauge.as_ref(), matches!(&result, Ok((_, _, None))),
                            );
                            result
                        }
                        Err(_) if cancel_flag.is_some_and(SqlCancellation::is_cancelled) => {
                            Err(ReadonlyQueryError::QueryCancelled)
                        }
                        Err(e) if is_mysql_statement_timeout(&e) => Ok((
                            Vec::new(),
                            Vec::new(),
                            Some(SqlStreamLimitHit::MaxElapsed {
                                limit_ms: timeout_ms,
                                elapsed_ms: started.elapsed().as_millis() as u64,
                            }),
                        )),
                        Err(e) => Err(ReadonlyQueryError::Database(e)),
                    };
                    if !matches!(&step, Ok((_, _, None))) && conn_id > 0 {
                        let _ = tokio::time::timeout(
                            Duration::from_millis(25),
                            sqlx::raw_sql(&format!("KILL QUERY {conn_id}")).execute(pool),
                        )
                        .await;
                    }
                    let rb_ok = tokio::time::timeout(
                        Duration::from_millis(50),
                        sqlx::raw_sql("ROLLBACK").execute(&mut *conn),
                    )
                    .await
                    .is_ok_and(|r| r.is_ok());
                    let rst_ok = if max_exec_supported {
                        tokio::time::timeout(
                            Duration::from_millis(50),
                            sqlx::raw_sql("SET SESSION max_execution_time = 0").execute(&mut *conn),
                        )
                        .await
                        .is_ok_and(|r| r.is_ok())
                    } else {
                        true
                    };
                    if !(rb_ok && rst_ok) {
                        let _ = conn.detach();
                    }
                    step?
                }
            };
            Ok(ReadonlyQueryOutcome {
                null_elimination,
                columns,
                rows,
                referenced_tables,
                limit_hit,
            })
        })
    }

    pub fn execute_guarded_write(
        &self,
        sql: &str,
        target_table: &str,
        write_op: SqlWriteOp,
        write_confirm: WriteConfirmState,
        cancel_flag: Option<&dyn SqlCancellation>,
    ) -> std::result::Result<GuardedWriteOutcome, GuardedWriteError> {
        let expected_ref = QualifiedTableRef::parse_expected(target_table, self.dialect())?;
        self.execute_guarded_write_qualified(
            sql,
            &expected_ref,
            write_op,
            write_confirm,
            cancel_flag,
        )
    }

    pub fn execute_guarded_write_qualified(
        &self,
        sql: &str,
        expected_ref: &QualifiedTableRef,
        write_op: SqlWriteOp,
        write_confirm: WriteConfirmState,
        cancel_flag: Option<&dyn SqlCancellation>,
    ) -> std::result::Result<GuardedWriteOutcome, GuardedWriteError> {
        if self.is_read_only() {
            return Err(GuardedWriteError::ReadOnlyBackend);
        }
        if write_confirm.is_vetoed() {
            return Err(GuardedWriteError::OperatorVetoed);
        }
        if cancel_flag.is_some_and(SqlCancellation::is_cancelled) {
            return Err(GuardedWriteError::QueryCancelled);
        }
        let (stmt_ref, parsed_op, _scope_probe) =
            validate_write_sql_qualified(self.dialect(), sql, write_op)?;
        let args = WriteTxArgs {
            sql,
            stmt_ref: &stmt_ref,
            expected_ref,
        };
        self.runtime.block_on(async {
            let target_wire = stmt_ref.to_wire_target();
            let (rows_affected, mutated_tables, sqlite_epoch_delta) = match &self.pool {
                LiveSqlxPool::Sqlite(p) => {
                    // Reserve the writer before catalog reads. A deferred read snapshot
                    // cannot be promoted after a competing WAL writer commits.
                    let mut tx = p.begin_with("BEGIN IMMEDIATE").await?;
                    sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = OFF;")
                        .execute(&mut *tx)
                        .await?;
                    match ensure_write_can_commit(run_sqlite_write(&mut tx, &args).await, cancel_flag) {
                        Ok((n, mutated, epoch_delta)) => {
                            tx.commit().await?;
                            (n, mutated, Some(epoch_delta))
                        }
                        Err(e) => {
                            let _ = tx.rollback().await;
                            return Err(e);
                        }
                    }
                }
                LiveSqlxPool::Postgres(p) => {
                    let mut tx = p.begin().await?;
                    match ensure_write_can_commit(run_postgres_write(&mut tx, &args).await, cancel_flag) {
                        Ok((n, mutated)) => {
                            tx.commit().await?;
                            (n, mutated, None)
                        }
                        Err(e) => {
                            let _ = tx.rollback().await;
                            return Err(e);
                        }
                    }
                }
                LiveSqlxPool::MySql(p) => {
                    let mut tx = p.begin().await?;
                    match ensure_write_can_commit(run_mysql_write(&mut tx, &args).await, cancel_flag) {
                        Ok((n, mutated)) => {
                            tx.commit().await?;
                            (n, mutated, None)
                        }
                        Err(e) => {
                            let _ = tx.rollback().await;
                            return Err(e);
                        }
                    }
                }
            };
            Ok(GuardedWriteOutcome {
                target_table: target_wire,
                write_op: parsed_op,
                rows_affected,
                mutated_tables,
                effect_coverage: match self.dialect() {
                    SqlDialectKind::MySql => crate::backend::WriteEffectCoverage::OtherTablesUnknown,
                    SqlDialectKind::Sqlite | SqlDialectKind::Postgres => crate::backend::WriteEffectCoverage::ObservedTransaction,
                },
                sqlite_epoch_delta,
            })
        })
    }
}

/// Sample cancellation after DML and receipt collection, while rollback is still possible.
fn ensure_write_can_commit<T>(
    outcome: Result<T, GuardedWriteError>,
    cancel_flag: Option<&dyn SqlCancellation>,
) -> Result<T, GuardedWriteError> {
    let value = outcome?;
    if cancel_flag.is_some_and(SqlCancellation::is_cancelled) {
        Err(GuardedWriteError::QueryCancelled)
    } else {
        Ok(value)
    }
}
