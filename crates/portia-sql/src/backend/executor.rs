//! Transaction-level read-only streaming, deadline/cancellation enforcement, and SQL-only
//! Steward write governance (`SqlxMultiDbBackend`).

use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use portia_core::{StewardAuthState, TableSchema};
use sqlx::mysql::MySqlPoolOptions;
use sqlx::postgres::PgPoolOptions;
use sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions};
use sqlx::{Column, Connection as _, Executor, Statement as SqlxStatement};

use crate::engine::{SqlWriteOp, DEFAULT_SQLITE_BUSY_TIMEOUT_MS};

use super::discovery::discover_all_table_schemas;
use super::row_decode::{
    decode_mysql_row_cells, decode_postgres_row_cells, decode_sqlite_row_cells, LiveSqlxPool,
};
use super::target::{validate_readonly_sql, validate_write_sql, DbTarget, SqlDialectKind};
use super::{
    build_steward_tier_count_sql, collect_bounded_stream, enforce_steward_tier_counts,
    GuardedWriteOutcome, ReadonlyQueryOutcome, SqlQueryBudget, SqlStreamLimitHit, WriteScopeProbe,
};

pub struct SqlxMultiDbBackend {
    target: DbTarget,
    pool: LiveSqlxPool,
    runtime: tokio::runtime::Runtime,
    read_only: bool,
    opened_read_only: bool,
}

impl SqlxMultiDbBackend {
    pub fn open(target: DbTarget) -> Result<Self> {
        Self::open_with_mode(target, false)
    }

    pub fn parse_and_open(raw: &str, read_only: bool) -> Result<Self> {
        Self::open_with_mode(DbTarget::parse(raw)?, read_only)
    }

    pub fn open_with_mode(target: DbTarget, read_only: bool) -> Result<Self> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("failed to build worker-local tokio runtime")?;
        let busy = Duration::from_millis(DEFAULT_SQLITE_BUSY_TIMEOUT_MS);
        let pool = runtime.block_on(async {
            match &target {
                DbTarget::SqliteMemory => {
                    let opts = SqliteConnectOptions::from_str("sqlite::memory:")?.foreign_keys(true).pragma("trusted_schema", "OFF").busy_timeout(busy);
                    let p = SqlitePoolOptions::new().max_connections(1).min_connections(1).idle_timeout(None).max_lifetime(None).connect_with(opts).await?;
                    Ok::<_, anyhow::Error>(LiveSqlxPool::Sqlite(p))
                }
                DbTarget::SqliteFile(path) => {
                    if read_only && !path.exists() {
                        bail!("SQLite database file not found: `{}`", path.display());
                    }
                    let opts = SqliteConnectOptions::new().filename(path).create_if_missing(!read_only).read_only(read_only).foreign_keys(true).pragma("trusted_schema", "OFF").busy_timeout(busy);
                    Ok(LiveSqlxPool::Sqlite(SqlitePoolOptions::new().max_connections(1).min_connections(1).idle_timeout(None).max_lifetime(None).connect_with(opts).await?))
                }
                DbTarget::SqliteUrl(url) => {
                    let mut opts = SqliteConnectOptions::from_str(url)?.foreign_keys(true).pragma("trusted_schema", "OFF").busy_timeout(busy);
                    if read_only { opts = opts.read_only(true).create_if_missing(false); }
                    Ok(LiveSqlxPool::Sqlite(SqlitePoolOptions::new().max_connections(1).min_connections(1).idle_timeout(None).max_lifetime(None).connect_with(opts).await?))
                }
                DbTarget::PostgresUrl(url) => Ok(LiveSqlxPool::Postgres(
                    PgPoolOptions::new().max_connections(4).acquire_timeout(Duration::from_secs(10)).connect(url).await?,
                )),
                DbTarget::MySqlUrl(url) => Ok(LiveSqlxPool::MySql(
                    MySqlPoolOptions::new().max_connections(4).acquire_timeout(Duration::from_secs(10)).connect(url).await?,
                )),
            }
        })?;
        Ok(Self { target, pool, runtime, read_only, opened_read_only: read_only })
    }

    #[must_use]
    pub const fn target(&self) -> &DbTarget { &self.target }
    #[must_use]
    pub const fn dialect(&self) -> SqlDialectKind { self.pool.dialect() }
    #[must_use]
    pub const fn is_read_only(&self) -> bool { self.read_only }
    #[must_use]
    pub const fn pool(&self) -> &LiveSqlxPool { &self.pool }

    pub fn set_read_only(&mut self, read_only: bool) -> Result<()> {
        if !read_only && self.opened_read_only {
            bail!("ReadOnlyBackend: cannot clear read_only on a handle opened read-only");
        }
        self.read_only = read_only;
        Ok(())
    }

    pub fn sqlite_data_version(&self) -> Option<i64> {
        let LiveSqlxPool::Sqlite(pool) = &self.pool else { return None };
        self.runtime.block_on(sqlx::query_scalar("PRAGMA data_version").fetch_one(pool)).ok()
    }

    pub fn execute_raw_setup(&self, sql: &str) -> Result<()> {
        if self.read_only {
            bail!("ReadOnlyBackend: execute_raw_setup refused on read-only connection");
        }
        self.runtime.block_on(async {
            match &self.pool {
                LiveSqlxPool::Sqlite(p) => { sqlx::raw_sql(sql).execute(p).await?; }
                LiveSqlxPool::Postgres(p) => { sqlx::raw_sql(sql).execute(p).await?; }
                LiveSqlxPool::MySql(p) => { sqlx::raw_sql(sql).execute(p).await?; }
            }
            Ok(())
        })
    }

    pub fn discover_schemas(&self) -> Result<Vec<TableSchema>> {
        self.runtime.block_on(discover_all_table_schemas(&self.pool, true))
    }

    pub fn discover_schemas_metadata(&self) -> Result<Vec<TableSchema>> {
        self.runtime.block_on(discover_all_table_schemas(&self.pool, false))
    }

    pub fn query_readonly(
        &self,
        sql: &str,
        budget: SqlQueryBudget,
        cancel_flag: Option<&AtomicBool>,
    ) -> Result<ReadonlyQueryOutcome> {
        let referenced_tables = validate_readonly_sql(self.dialect(), sql)?;
        self.runtime.block_on(async {
            let (columns, rows, limit_hit) = match &self.pool {
                LiveSqlxPool::Sqlite(pool) => {
                    let mut conn = pool.acquire().await?;
                    sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = ON;").execute(&mut *conn).await?;
                    let started = Instant::now();
                    let cancel_vm = Arc::new(AtomicBool::new(cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed))));
                    let deadline_vm = Arc::new(AtomicBool::new(false));
                    if let Ok(mut h) = conn.lock_handle().await {
                        let (c_vm, d_vm, max_el) = (Arc::clone(&cancel_vm), Arc::clone(&deadline_vm), budget.max_elapsed);
                        h.set_progress_handler(1024, move || {
                            if c_vm.load(Ordering::Relaxed) { return false; }
                            if started.elapsed() > max_el { d_vm.store(true, Ordering::SeqCst); return false; }
                            true
                        });
                    }
                    let res = async {
                        let mut tx = conn.begin().await?;
                        let step = match tx.prepare(sql).await {
                            Ok(stmt) => {
                                let cols: Vec<String> = stmt.columns().iter().map(|c| c.name().to_string()).collect();
                                match collect_bounded_stream(cols.clone(), stmt.query().fetch(&mut *tx), budget, cancel_flag, Some(&cancel_vm), |r| decode_sqlite_row_cells(&r)).await {
                                    Err(e) if deadline_vm.load(Ordering::SeqCst) && !cancel_vm.load(Ordering::SeqCst) => {
                                        let _ = e;
                                        Ok((cols, Vec::new(), Some(SqlStreamLimitHit::MaxElapsed { limit_ms: budget.max_elapsed.as_millis() as u64, elapsed_ms: started.elapsed().as_millis() as u64 })))
                                    }
                                    other => other,
                                }
                            }
                            Err(e) => Err(e.into()),
                        };
                        let _ = tx.rollback().await;
                        step
                    }.await;
                    if let Ok(mut h) = conn.lock_handle().await { h.remove_progress_handler(); }
                    if !self.read_only {
                        let _ = sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = OFF;").execute(&mut *conn).await;
                    }
                    res?
                }
                LiveSqlxPool::Postgres(pool) => {
                    let mut tx = pool.begin_with("BEGIN TRANSACTION READ ONLY").await?;
                    let step = match tx.prepare(sql).await {
                        Ok(stmt) => {
                            let cols = stmt.columns().iter().map(|c| c.name().to_string()).collect();
                            collect_bounded_stream(cols, sqlx::raw_sql(sql).fetch(&mut *tx), budget, cancel_flag, None, |r| decode_postgres_row_cells(&r)).await
                        }
                        Err(e) => Err(e.into()),
                    };
                    let _ = tx.rollback().await;
                    step?
                }
                LiveSqlxPool::MySql(pool) => {
                    let mut tx = pool.begin_with("START TRANSACTION READ ONLY").await?;
                    let step = match tx.prepare(sql).await {
                        Ok(stmt) => {
                            let cols = stmt.columns().iter().map(|c| c.name().to_string()).collect();
                            collect_bounded_stream(cols, sqlx::raw_sql(sql).fetch(&mut *tx), budget, cancel_flag, None, |r| decode_mysql_row_cells(&r)).await
                        }
                        Err(e) => Err(e.into()),
                    };
                    let _ = tx.rollback().await;
                    step?
                }
            };
            Ok(ReadonlyQueryOutcome { columns, rows, referenced_tables, limit_hit })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_guarded_write(
        &self,
        sql: &str,
        target_table: &str,
        write_op: SqlWriteOp,
        max_write_rows: usize,
        steward_policy_cols: &[String],
        steward_auth: StewardAuthState,
        cancel_flag: Option<&AtomicBool>,
    ) -> Result<GuardedWriteOutcome> {
        if self.read_only { bail!("ReadOnlyBackend: write refused on read-only database"); }
        if steward_auth == StewardAuthState::Denied { bail!("StewardDenied: write refused after Steward DENY"); }
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            bail!("SQLQueryCancelled: interrupted by cancel_flag before write");
        }
        let (parsed_target, parsed_op, scope_probe) = validate_write_sql(self.dialect(), sql, target_table, write_op)?;
        if !steward_policy_cols.is_empty() && matches!(scope_probe, WriteScopeProbe::JoinedOrFromClause) {
            bail!("StewardUnsupportedMultiTableWrite: multi-table UPDATE/DELETE is not permitted on Steward-governed table `{target_table}`");
        }

        self.runtime.block_on(async {
            let rows_affected = match &self.pool {
                LiveSqlxPool::Sqlite(p) => {
                    let mut tx = p.begin().await?;
                    sqlx::raw_sql("PRAGMA foreign_keys = ON;").execute(&mut *tx).await?;
                    let tc_before: i64 = sqlx::query_scalar("SELECT total_changes()").fetch_one(&mut *tx).await.unwrap_or(0);
                    run_tx_write!(tx, SqlDialectKind::Sqlite, sql, target_table, max_write_rows, steward_policy_cols, steward_auth, &scope_probe, cancel_flag, Some(tc_before))
                }
                LiveSqlxPool::Postgres(p) => {
                    let mut tx = p.begin().await?;
                    run_tx_write!(tx, SqlDialectKind::Postgres, sql, target_table, max_write_rows, steward_policy_cols, steward_auth, &scope_probe, cancel_flag, None::<i64>)
                }
                LiveSqlxPool::MySql(p) => {
                    let mut tx = p.begin().await?;
                    run_tx_write!(tx, SqlDialectKind::MySql, sql, target_table, max_write_rows, steward_policy_cols, steward_auth, &scope_probe, cancel_flag, None::<i64>)
                }
            }?;
            Ok(GuardedWriteOutcome { target_table: parsed_target, write_op: parsed_op, rows_affected })
        })
    }
}

macro_rules! run_tx_write {
    ($tx:ident, $dialect:expr, $sql:expr, $tbl:expr, $cap:expr, $pcols:expr, $auth:expr, $probe:expr, $cancel:expr, $tc_before:expr) => {{
        let before = if !$pcols.is_empty() {
            let scoped_pre = match $probe {
                WriteScopeProbe::InsertNoPrecheck => (0i64, 0i64),
                WriteScopeProbe::SingleTableWhere { alias, where_sql } => {
                    let pre_sql = build_steward_tier_count_sql($dialect, $tbl, $pcols, alias.as_deref(), where_sql.as_deref());
                    match sqlx::query_as(&pre_sql).fetch_one(&mut *$tx).await {
                        Ok(pair) => pair,
                        Err(e) => { let _ = $tx.rollback().await; return Err(e.into()); }
                    }
                }
                WriteScopeProbe::JoinedOrFromClause => {
                    let _ = $tx.rollback().await;
                    bail!("StewardUnsupportedMultiTableWrite: multi-table write refused on `{}`", $tbl);
                }
            };
            let total_sql = build_steward_tier_count_sql($dialect, $tbl, $pcols, None, None);
            let counts: (i64, i64) = match sqlx::query_as(&total_sql).fetch_one(&mut *$tx).await {
                Ok(pair) => pair,
                Err(e) => { let _ = $tx.rollback().await; return Err(e.into()); }
            };
            Some((scoped_pre, total_sql, counts))
        } else {
            None
        };
        let done = match sqlx::query($sql).execute(&mut *$tx).await {
            Ok(d) => d,
            Err(e) => { let _ = $tx.rollback().await; return Err(e.into()); }
        };
        let mut affected = usize::try_from(done.rows_affected()).unwrap_or(usize::MAX);
        if let Some(t0) = $tc_before {
            let t1: i64 = sqlx::query_scalar("SELECT total_changes()").fetch_one(&mut *$tx).await.unwrap_or(t0);
            affected = affected.max(t1.saturating_sub(t0) as usize);
        }
        if affected > $cap {
            let _ = $tx.rollback().await;
            bail!("WriteRowCapExceeded: affected {affected} rows exceeds max_write_rows={}", $cap);
        }
        if let Some(((pre_deny, pre_ask), total_sql, (b_deny, b_ask))) = before {
            if let Err(e) = enforce_steward_tier_counts(pre_deny, pre_ask, $tbl, $auth) {
                let _ = $tx.rollback().await;
                return Err(e);
            }
            let (a_deny, a_ask): (i64, i64) = match sqlx::query_as(&total_sql).fetch_one(&mut *$tx).await {
                Ok(pair) => pair,
                Err(e) => { let _ = $tx.rollback().await; return Err(e.into()); }
            };
            if a_deny != b_deny {
                let _ = $tx.rollback().await;
                bail!("StewardRowDenied: write touched or inserted DENY-governed row in `{}`", $tbl);
            }
            if a_ask != b_ask && !$auth.is_granted() {
                let _ = $tx.rollback().await;
                bail!("StewardApprovalRequired: write touched or inserted ASK-governed row in `{}` without grant", $tbl);
            }
        }
        if $cancel.is_some_and(|f| f.load(Ordering::Relaxed)) {
            let _ = $tx.rollback().await;
            bail!("SQLQueryCancelled: interrupted by cancel_flag before commit");
        }
        $tx.commit().await?;
        Ok::<usize, anyhow::Error>(affected)
    }};
}
use run_tx_write;
