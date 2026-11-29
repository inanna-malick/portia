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
    time::Instant,
};

pub(crate) async fn read_in_transaction(
    conn: &mut SqliteConnection,
    sql: &str,
    budget: SqlQueryBudget,
    cancel_flag: Option<&dyn SqlCancellation>,
) -> Result<
    (
        Vec<String>,
        Vec<Vec<serde_json::Value>>,
        Option<SqlStreamLimitHit>,
    ),
    ReadonlyQueryError,
> {
    let started = Instant::now();
    let cancel_vm = Arc::new(AtomicBool::new(
        cancel_flag.is_some_and(SqlCancellation::is_cancelled),
    ));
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
    let res = match conn.prepare(sql).await {
        Ok(stmt) => {
            let cols: Vec<String> = stmt
                .columns()
                .iter()
                .map(|c| c.name().to_string())
                .collect();
            let d_vm_timeout = Arc::clone(&deadline_vm);
            match collect_bounded_stream(
                cols,
                stmt.query().fetch(&mut *conn),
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
            Some(SqlStreamLimitHit::MaxElapsed {
                limit_ms: budget.max_elapsed.as_millis().clamp(1, 3_600_000) as u64,
                elapsed_ms: started.elapsed().as_millis() as u64,
            }),
        )),
        Err(e) => Err(ReadonlyQueryError::Database(e)),
    };
    if let Ok(mut h) = conn.lock_handle().await {
        h.remove_progress_handler();
    }
    res
}
