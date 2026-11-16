//! Transaction-level read-only streaming, server-side deadline/cancellation enforcement,
//! canonical schema discovery delegation, and bounded transactional write execution (`SqlxMultiDbBackend`).

use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use portia_core::{TableSchema, WriteConfirmState};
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
    ReadonlyQueryOutcome, SqlQueryBudget, SqlStreamLimitHit,
};
use crate::engine::{QualifiedTableRef, SqlWriteOp, DEFAULT_SQLITE_BUSY_TIMEOUT_MS};

use super::row_decode::{
    decode_mysql_row_cells, decode_postgres_row_cells, decode_sqlite_row_cells, LiveSqlxPool,
};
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

    pub fn sqlite_data_version(&self) -> Option<i64> {
        let LiveSqlxPool::Sqlite(pool) = &self.pool else {
            return None;
        };
        self.runtime
            .block_on(sqlx::query_scalar("PRAGMA data_version").fetch_one(pool))
            .ok()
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

    /// Discover all non-system tables and valid user views with `row_count = 0` (`0` count queries),
    /// foreign keys, and `CHECK` constraints.
    pub fn discover_schemas_metadata(&self) -> Result<Vec<TableSchema>> {
        self.runtime
            .block_on(discover_all_table_schemas(&self.pool, false, true))
    }

    /// Discover strictly base tables (excluding views) with `row_count = 0`, foreign keys,
    /// and `CHECK` constraints.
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
        cancel_flag: Option<&AtomicBool>,
    ) -> std::result::Result<ReadonlyQueryOutcome, ReadonlyQueryError> {
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Err(ReadonlyQueryError::QueryCancelled);
        }
        let referenced_tables = validate_readonly_sql(self.dialect(), sql)?;
        self.runtime.block_on(async {
            let (columns, rows, limit_hit) = match &self.pool {
                LiveSqlxPool::Sqlite(pool) => {
                    let mut conn = pool.acquire().await?;
                    sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = ON;")
                        .execute(&mut *conn)
                        .await?;
                    let started = Instant::now();
                    let cancel_vm =
                        Arc::new(AtomicBool::new(cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed))));
                    let deadline_vm = Arc::new(AtomicBool::new(false));
                    if let Ok(mut h) = conn.lock_handle().await {
                        let (c_vm, d_vm, max_el) = (
                            Arc::clone(&cancel_vm),
                            Arc::clone(&deadline_vm),
                            budget.max_elapsed,
                        );
                        h.set_progress_handler(1024, move || {
                            if c_vm.load(Ordering::Relaxed) {
                                return false;
                            }
                            if started.elapsed() > max_el {
                                d_vm.store(true, Ordering::SeqCst);
                                return false;
                            }
                            true
                        });
                    }
                    let res: std::result::Result<_, ReadonlyQueryError> = async {
                        let mut tx = conn.begin().await?;
                        let step = match tx.prepare(sql).await {
                            Ok(stmt) => {
                                let cols: Vec<String> =
                                    stmt.columns().iter().map(|c| c.name().to_string()).collect();
                                let d_vm_timeout = Arc::clone(&deadline_vm);
                                match collect_bounded_stream(
                                    cols,
                                    stmt.query().fetch(&mut *tx),
                                    budget,
                                    cancel_flag,
                                    Some(&cancel_vm),
                                    move |_| d_vm_timeout.load(Ordering::SeqCst),
                                    |r| decode_sqlite_row_cells(&r),
                                )
                                .await
                                {
                                    Err(_)
                                        if cancel_vm.load(Ordering::Relaxed)
                                            || cancel_flag
                                                .is_some_and(|f| f.load(Ordering::Relaxed)) =>
                                    {
                                        Err(ReadonlyQueryError::QueryCancelled)
                                    }
                                    other => other,
                                }
                            }
                            Err(_)
                                if cancel_vm.load(Ordering::Relaxed)
                                    || cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) =>
                            {
                                Err(ReadonlyQueryError::QueryCancelled)
                            }
                            Err(_) if deadline_vm.load(Ordering::SeqCst) => Ok((
                                Vec::new(),
                                Vec::new(),
                                Some(SqlStreamLimitHit::MaxElapsed {
                                    limit_ms: budget.max_elapsed.as_millis().clamp(1, 3_600_000)
                                        as u64,
                                    elapsed_ms: started.elapsed().as_millis() as u64,
                                }),
                            )),
                            Err(e) => Err(ReadonlyQueryError::Database(e)),
                        };
                        let _ = tx.rollback().await;
                        step
                    }
                    .await;
                    if let Ok(mut h) = conn.lock_handle().await {
                        h.remove_progress_handler();
                    }
                    if !self.is_read_only() {
                        let _ = sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = OFF;")
                            .execute(&mut *conn)
                            .await;
                    }
                    res?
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
                        Ok(stmt) => {
                            let cols: Vec<String> =
                                stmt.columns().iter().map(|c| c.name().to_string()).collect();
                            drop(stmt);
                            collect_bounded_stream(
                                cols,
                                sqlx::raw_sql(sql).fetch(&mut *tx),
                                budget,
                                cancel_flag,
                                None,
                                is_pg_statement_timeout,
                                |r| decode_postgres_row_cells(&r),
                            )
                            .await
                        }
                        Err(_) if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) => {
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
                    let started = Instant::now();
                    let step = match conn.prepare(sql).await {
                        Ok(stmt) => {
                            let cols: Vec<String> =
                                stmt.columns().iter().map(|c| c.name().to_string()).collect();
                            drop(stmt);
                            collect_bounded_stream(
                                cols,
                                sqlx::raw_sql(sql).fetch(&mut *conn),
                                budget,
                                cancel_flag,
                                None,
                                is_mysql_statement_timeout,
                                |r| decode_mysql_row_cells(&r),
                            )
                            .await
                        }
                        Err(_) if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) => {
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
        max_write_rows: usize,
        write_confirm: WriteConfirmState,
        cancel_flag: Option<&AtomicBool>,
    ) -> std::result::Result<GuardedWriteOutcome, GuardedWriteError> {
        let expected_ref = QualifiedTableRef::parse_expected(target_table, self.dialect())?;
        self.execute_guarded_write_qualified(
            sql,
            &expected_ref,
            write_op,
            max_write_rows,
            write_confirm,
            cancel_flag,
        )
    }

    pub fn execute_guarded_write_qualified(
        &self,
        sql: &str,
        expected_ref: &QualifiedTableRef,
        write_op: SqlWriteOp,
        max_write_rows: usize,
        write_confirm: WriteConfirmState,
        cancel_flag: Option<&AtomicBool>,
    ) -> std::result::Result<GuardedWriteOutcome, GuardedWriteError> {
        if self.is_read_only() {
            return Err(GuardedWriteError::ReadOnlyBackend);
        }
        let max_write_rows = max_write_rows.min(self.access_mode.max_write_rows());
        if write_confirm.is_vetoed() {
            return Err(GuardedWriteError::OperatorVetoed);
        }
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Err(GuardedWriteError::QueryCancelled);
        }
        let (stmt_ref, parsed_op, _scope_probe) =
            validate_write_sql_qualified(self.dialect(), sql, write_op)?;
        let args = WriteTxArgs {
            sql,
            stmt_ref: &stmt_ref,
            expected_ref,
            max_write_rows,
            cancel_flag,
        };
        self.runtime.block_on(async {
            let target_wire = stmt_ref.to_wire_target();
            let (rows_affected, mutated_tables) = match &self.pool {
                LiveSqlxPool::Sqlite(p) => {
                    let mut tx = p.begin().await?;
                    sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = OFF;")
                        .execute(&mut *tx)
                        .await?;
                    let n = match run_sqlite_write(&mut tx, &args).await {
                        Ok(n) => {
                            tx.commit().await?;
                            n
                        }
                        Err(e) => {
                            let _ = tx.rollback().await;
                            return Err(e);
                        }
                    };
                    let qref = QualifiedTableRef {
                        schema: stmt_ref
                            .schema
                            .as_deref()
                            .filter(|s| !s.eq_ignore_ascii_case("main"))
                            .map(str::to_owned),
                        table: stmt_ref.table.clone(),
                    };
                    (n, (n > 0).then_some(qref).into_iter().collect())
                }
                LiveSqlxPool::Postgres(p) => {
                    let mut tx = p.begin().await?;
                    match run_postgres_write(&mut tx, &args).await {
                        Ok(res) => {
                            tx.commit().await?;
                            res
                        }
                        Err(e) => {
                            let _ = tx.rollback().await;
                            return Err(e);
                        }
                    }
                }
                LiveSqlxPool::MySql(p) => {
                    let mut tx = p.begin().await?;
                    match run_mysql_write(&mut tx, &args).await {
                        Ok(res) => {
                            tx.commit().await?;
                            res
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
            })
        })
    }
}
