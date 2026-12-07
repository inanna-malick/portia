//! Bounded SQLite statement execution shared by live reads and rolled-back row witnesses.
use super::row_decode::decode_sqlite_row_cells;
use crate::backend::{
    collect_bounded_stream, ReadonlyQueryError, SqlCancellation, SqlQueryBudget, SqlStreamLimitHit,
};
use sqlx::{Column, Executor, SqliteConnection, Statement};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

struct ProgressHandlerGuard<'a> {
    conn: Option<&'a mut SqliteConnection>,
    cancel_vm: Arc<AtomicBool>,
    disarmed: Arc<AtomicBool>,
}

impl<'a> ProgressHandlerGuard<'a> {
    async fn install(
        conn: &'a mut SqliteConnection,
        cancel_vm: &Arc<AtomicBool>,
        deadline_vm: &Arc<AtomicBool>,
        started: Instant,
        max_elapsed: Duration,
    ) -> Result<Self, ReadonlyQueryError> {
        let disarmed = Arc::new(AtomicBool::new(false));
        let mut handle = conn.lock_handle().await?;
        let (c_vm, d_vm, off) = (
            Arc::clone(cancel_vm),
            Arc::clone(deadline_vm),
            Arc::clone(&disarmed),
        );
        handle.set_progress_handler(1024, move || {
            if off.load(Ordering::Acquire) {
                return true;
            }
            if c_vm.load(Ordering::Relaxed) {
                return false;
            }
            if started.elapsed() > max_elapsed {
                d_vm.store(true, Ordering::SeqCst);
                return false;
            }
            true
        });
        drop(handle);
        Ok(Self {
            conn: Some(conn),
            cancel_vm: Arc::clone(cancel_vm),
            disarmed,
        })
    }

    fn conn(&mut self) -> &mut SqliteConnection {
        self.conn.as_deref_mut().expect("progress guard active")
    }

    async fn clear(mut self) -> &'a mut SqliteConnection {
        let conn = self.conn.take().expect("progress guard active");
        self.disarmed.store(true, Ordering::Release);
        if let Ok(mut h) = conn.lock_handle().await {
            h.remove_progress_handler();
        }
        conn
    }
}

impl Drop for ProgressHandlerGuard<'_> {
    fn drop(&mut self) {
        if let Some(conn) = self.conn.take() {
            self.cancel_vm.store(true, Ordering::SeqCst);
            if let Ok(mut h) = futures::executor::block_on(conn.lock_handle()) {
                h.remove_progress_handler();
            }
            self.disarmed.store(true, Ordering::Release);
        }
    }
}

/// Execute a validated SQLite read on the supplied transaction, including the aggregate
/// argument witness. Used identically by the live driver and disposable oracle savepoints.
pub async fn query_sqlite_readonly_in_transaction(
    conn: &mut SqliteConnection,
    sql: &str,
    budget: SqlQueryBudget,
    cancel_flag: Option<&dyn SqlCancellation>,
) -> Result<crate::ReadonlyQueryOutcome, ReadonlyQueryError> {
    let started = Instant::now();
    let referenced_tables = crate::backend::connection::target::validate_readonly_sql(
        crate::SqlDialectKind::Sqlite,
        sql,
    )?;
    if cancel_flag.is_some_and(SqlCancellation::is_cancelled) {
        return Err(ReadonlyQueryError::QueryCancelled);
    }
    let cancel_vm = Arc::new(AtomicBool::new(false));
    let deadline_vm = Arc::new(AtomicBool::new(false));
    let mut guard = ProgressHandlerGuard::install(
        conn,
        &cancel_vm,
        &deadline_vm,
        started,
        budget.max_elapsed,
    )
    .await?;

    let witness = match super::aggregate_inputs::InputWitness::prepare(guard.conn(), sql).await {
        Ok(witness) => witness,
        Err(_)
            if cancel_vm.load(Ordering::Relaxed)
                || cancel_flag.is_some_and(SqlCancellation::is_cancelled) =>
        {
            let _ = guard.clear().await;
            return Err(ReadonlyQueryError::QueryCancelled);
        }
        Err(_) if deadline_vm.load(Ordering::SeqCst) => {
            let _ = guard.clear().await;
            return Ok(crate::ReadonlyQueryOutcome {
                columns: Vec::new(),
                rows: Vec::new(),
                limit_hit: Some(SqlStreamLimitHit::elapsed(budget, started)),
                referenced_tables,
                null_elimination: crate::NullElimination::Unobserved,
            });
        }
        Err(err) => {
            let _ = guard.clear().await;
            return Err(err);
        }
    };

    let query = witness.as_ref().map_or(sql, |w| w.sql.as_str());
    let result = bounded_rows(
        guard.conn(),
        query,
        budget,
        cancel_flag,
        &cancel_vm,
        &deadline_vm,
        started,
    )
    .await;
    let conn = guard.clear().await;

    let (cols, rows, limit_hit) = match result {
        Ok(ok) => ok,
        Err(err) => {
            if let Some(witness) = witness {
                let _ = witness.finish(conn).await;
            }
            return Err(err);
        }
    };

    let (columns, null_elimination) = match witness {
        Some(mut witness) => {
            let names = std::mem::take(&mut witness.original_columns);
            let evidence =
                resolve_witness_evidence(witness.finish(conn).await, limit_hit.as_ref())?;
            (names, evidence)
        }
        None => (cols, crate::NullElimination::Unobserved),
    };

    Ok(crate::ReadonlyQueryOutcome {
        columns,
        rows,
        limit_hit,
        referenced_tables,
        null_elimination,
    })
}

fn resolve_witness_evidence(
    finish_result: Result<crate::NullElimination, ReadonlyQueryError>,
    limit_hit: Option<&SqlStreamLimitHit>,
) -> Result<crate::NullElimination, ReadonlyQueryError> {
    match finish_result {
        Ok(ev) => Ok(ev),
        Err(_) if matches!(limit_hit, Some(SqlStreamLimitHit::MaxElapsed { .. })) => {
            Ok(crate::NullElimination::Unobserved)
        }
        Err(err) => Err(err),
    }
}

async fn bounded_rows(
    conn: &mut SqliteConnection,
    sql: &str,
    budget: SqlQueryBudget,
    cancel_flag: Option<&dyn SqlCancellation>,
    cancel_vm: &Arc<AtomicBool>,
    deadline_vm: &Arc<AtomicBool>,
    started: Instant,
) -> Result<
    (
        Vec<String>,
        Vec<Vec<serde_json::Value>>,
        Option<SqlStreamLimitHit>,
    ),
    ReadonlyQueryError,
> {
    match conn.prepare(sql).await {
        Ok(stmt) => {
            let cols: Vec<String> = stmt
                .columns()
                .iter()
                .map(|c| c.name().to_string())
                .collect();
            let d_vm_timeout = Arc::clone(deadline_vm);
            match collect_bounded_stream(
                cols,
                stmt.query().fetch(&mut *conn),
                (budget, started),
                cancel_flag,
                Some(cancel_vm),
                move |_| d_vm_timeout.load(Ordering::SeqCst),
                |r| decode_sqlite_row_cells(&r),
            )
            .await
            {
                Err(_)
                    if cancel_vm.load(Ordering::Relaxed)
                        || cancel_flag.is_some_and(SqlCancellation::is_cancelled) =>
                {
                    Err(ReadonlyQueryError::QueryCancelled)
                }
                other => other,
            }
        }
        Err(_)
            if cancel_vm.load(Ordering::Relaxed)
                || cancel_flag.is_some_and(SqlCancellation::is_cancelled) =>
        {
            Err(ReadonlyQueryError::QueryCancelled)
        }
        Err(_) if deadline_vm.load(Ordering::SeqCst) => Ok((
            Vec::new(),
            Vec::new(),
            Some(SqlStreamLimitHit::elapsed(budget, started)),
        )),
        Err(e) => Err(ReadonlyQueryError::Database(e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::execution::row_decode::LiveSqlxPool;
    use crate::backend::SqlxMultiDbBackend;
    use sqlx::Connection as _;

    #[test]
    fn dropping_sqlite_read_future_mid_query_clears_progress_handler_for_pooled_reuse() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        let LiveSqlxPool::Sqlite(pool) = db.pool() else {
            unreachable!()
        };
        db.block_on(async {
            let mut conn = pool.acquire().await.unwrap();
            let mut tx = conn.begin().await.unwrap();
            let dropped = tokio::time::timeout(
                Duration::from_millis(8),
                query_sqlite_readonly_in_transaction(
                    &mut tx,
                    "WITH RECURSIVE r(x) AS (VALUES(1) UNION ALL SELECT x + 1 FROM r WHERE x < 50000000) SELECT SUM(x) FROM r",
                    SqlQueryBudget {
                        max_materialized_rows: 100,
                        max_materialized_bytes: 1_000_000,
                        max_elapsed: Duration::from_millis(20),
                    },
                    None,
                ),
            )
            .await;
            assert!(dropped.is_err(), "outer timeout must drop sqlite_read mid-flight");
            tx.rollback().await.unwrap();
        });

        // Sleep past the dropped read's 20ms deadline before reusing the pooled connection.
        std::thread::sleep(Duration::from_millis(30));

        let follow_up = db
            .query_readonly(
                "WITH RECURSIVE s(x) AS (VALUES(1) UNION ALL SELECT x + 1 FROM s WHERE x < 10000) SELECT COUNT(*) FROM s",
                SqlQueryBudget::default(),
                None,
            )
            .expect("pooled connection must not retain an expired progress handler");
        assert_eq!(follow_up.rows, vec![vec![serde_json::json!(10000)]]);
    }

    #[test]
    fn aggregate_witness_preserves_truncated_rows_and_query_cancelled_on_budget_exit() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE grp_items (grp INTEGER PRIMARY KEY, v INTEGER);
             INSERT INTO grp_items VALUES (1, 10), (2, 20);",
        )
        .unwrap();
        let sql = "SELECT grp, SUM(v) + CASE WHEN grp = 2 THEN (WITH RECURSIVE r(x) AS (VALUES(1) UNION ALL SELECT x + 1 FROM r WHERE x < 50000000) SELECT COUNT(*) FROM r) ELSE 0 END AS total FROM grp_items GROUP BY grp ORDER BY grp";

        let truncated = db
            .query_readonly(
                sql,
                SqlQueryBudget {
                    max_materialized_rows: 100,
                    max_materialized_bytes: 1_000_000,
                    max_elapsed: Duration::from_millis(20),
                },
                None,
            )
            .expect("MaxElapsed after first group must return truncated rows, not DB error");
        assert_eq!(truncated.columns, vec!["grp", "total"]);
        assert_eq!(truncated.rows, vec![vec![serde_json::json!(1), serde_json::json!(10)]]);
        assert!(matches!(
            truncated.limit_hit,
            Some(SqlStreamLimitHit::MaxElapsed { limit_ms: 20, .. })
        ));

        let zero_budget = db
            .query_readonly(
                "SELECT SUM(v) AS total FROM grp_items",
                SqlQueryBudget {
                    max_materialized_rows: 100,
                    max_materialized_bytes: 1_000_000,
                    max_elapsed: Duration::ZERO,
                },
                None,
            )
            .unwrap();
        assert!(matches!(
            zero_budget.limit_hit,
            Some(SqlStreamLimitHit::MaxElapsed { limit_ms: 0, .. })
        ));

        struct CancelOnThirdPoll(std::sync::atomic::AtomicUsize);
        impl SqlCancellation for CancelOnThirdPoll {
            fn is_cancelled(&self) -> bool {
                self.0.fetch_add(1, Ordering::SeqCst) >= 2
            }
        }
        let cancel = CancelOnThirdPoll(std::sync::atomic::AtomicUsize::new(0));
        let cancelled = db.query_readonly(
            sql,
            SqlQueryBudget {
                max_materialized_rows: 100,
                max_materialized_bytes: 1_000_000,
                max_elapsed: Duration::from_secs(5),
            },
            Some(&cancel),
        );
        assert!(
            matches!(cancelled, Err(ReadonlyQueryError::QueryCancelled)),
            "expected QueryCancelled, got {cancelled:?}"
        );

        let max_elapsed_hit = SqlStreamLimitHit::MaxElapsed {
            limit_ms: 20,
            elapsed_ms: 21,
        };
        assert_eq!(
            resolve_witness_evidence(
                Err(ReadonlyQueryError::Internal("busy".into())),
                Some(&max_elapsed_hit),
            )
            .unwrap(),
            crate::NullElimination::Unobserved
        );
        assert!(resolve_witness_evidence(
            Err(ReadonlyQueryError::Internal("busy".into())),
            None,
        )
        .is_err());
    }
}
