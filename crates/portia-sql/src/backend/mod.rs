//! Unified Multi-Database SQL Backend (`SQLite` + `PostgreSQL` + `MySQL`) powered by
//! `sqlx 0.8.6` and `sea-schema 0.16.2`.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use futures::{Stream, StreamExt};
use portia_core::StewardAuthState;
use serde::{Deserialize, Serialize};

use crate::engine::SqlWriteOp;

mod discovery;
mod executor;
mod row_decode;
mod target;

#[cfg(test)]
mod tests;

/// Streaming resource budget enforced across [`SqlxMultiDbBackend::query_readonly`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SqlQueryBudget {
    pub max_materialized_rows: usize,
    pub max_materialized_bytes: usize,
    pub max_elapsed: Duration,
}

impl Default for SqlQueryBudget {
    fn default() -> Self {
        Self {
            max_materialized_rows: 10_000,
            max_materialized_bytes: 4 * 1024 * 1024,
            max_elapsed: Duration::from_secs(5),
        }
    }
}

/// Witness emitted when a streaming `SELECT` stops cleanly at a resource limit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SqlStreamLimitHit {
    MaxRows { limit: usize },
    MaxBytes { limit_bytes: usize, materialized_bytes: usize },
    MaxElapsed { limit_ms: u64, elapsed_ms: u64 },
}

impl SqlStreamLimitHit {
    #[must_use]
    pub fn describe(&self, returned_rows: usize) -> String {
        match self {
            Self::MaxRows { limit } => format!(
                "execution_budget_truncated: max_materialized_rows={limit} reached after {returned_rows} rows"
            ),
            Self::MaxBytes { limit_bytes, materialized_bytes } => format!(
                "execution_budget_truncated: max_materialized_bytes={limit_bytes} reached at {materialized_bytes} bytes ({returned_rows} rows)"
            ),
            Self::MaxElapsed { limit_ms, elapsed_ms } => format!(
                "execution_budget_truncated: max_elapsed_ms={limit_ms} reached at {elapsed_ms}ms ({returned_rows} rows)"
            ),
        }
    }
}

/// Completed or budget-truncated read-only query result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadonlyQueryOutcome {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<serde_json::Value>>,
    pub referenced_tables: BTreeSet<String>,
    pub limit_hit: Option<SqlStreamLimitHit>,
}

/// Durable transaction-committed write receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardedWriteOutcome {
    pub target_table: String,
    pub write_op: SqlWriteOp,
    pub rows_affected: usize,
}

/// Algebraic classification of a validated `WRITE` statement's target scope (`Stụd #122`:
/// `|Type| == |ValidStates|`, preventing `INSERT` from being conflated with `UPDATE ... FROM`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WriteScopeProbe {
    InsertNoPrecheck,
    SingleTableWhere {
        alias: Option<String>,
        where_sql: Option<String>,
    },
    JoinedOrFromClause,
}

/// Build a server-side `O(1)` `(deny_count, ask_count)` SQL aggregate matching
/// [`portia_core::domain::PolicyState::parse_flexible`]'s exact token sets across `policy_cols`.
pub(crate) fn build_steward_tier_count_sql(
    dialect: SqlDialectKind,
    table: &str,
    policy_cols: &[String],
    alias: Option<&str>,
    where_sql: Option<&str>,
) -> String {
    let cast_txt = dialect.text_cast_type();
    let cast_int = dialect.bigint_cast_type();
    let mut deny_terms = Vec::with_capacity(policy_cols.len());
    let mut ask_terms = Vec::with_capacity(policy_cols.len());

    for col in policy_cols {
        let col_ref = match alias {
            Some(a) => format!("{}.{}", dialect.quote_ident(a), dialect.quote_ident(col)),
            None => dialect.quote_ident(col),
        };
        let norm = format!("UPPER(TRIM(CAST({col_ref} AS {cast_txt})))");
        deny_terms.push(format!(
            "CASE WHEN {norm} IN ('DENY', '2', 'RED_VETO', 'FORBIDDEN') THEN 1 ELSE 0 END"
        ));
        ask_terms.push(format!(
            "CASE WHEN {norm} IN ('ASK', '1', 'AMBER_STEWARD', 'STEWARD_REQUIRED') THEN 1 ELSE 0 END"
        ));
    }

    let deny_expr = deny_terms.join(" + ");
    let ask_expr = ask_terms.join(" + ");
    let mut q = format!(
        "SELECT CAST(COALESCE(SUM({deny_expr}), 0) AS {cast_int}), CAST(COALESCE(SUM({ask_expr}), 0) AS {cast_int}) FROM {}",
        dialect.quote_ident(table)
    );
    if let Some(a) = alias {
        q.push_str(&format!(" AS {}", dialect.quote_ident(a)));
    }
    if let Some(w) = where_sql {
        q.push_str(&format!(" WHERE {w}"));
    }
    q
}

pub(crate) fn enforce_steward_tier_counts(
    deny_count: i64,
    ask_count: i64,
    table: &str,
    auth: StewardAuthState,
) -> Result<()> {
    if deny_count > 0 {
        bail!("StewardRowDenied: write targets {deny_count} DENY-governed cell(s) in `{table}`");
    }
    if ask_count > 0 && !auth.is_granted() {
        bail!(
            "StewardApprovalRequired: write targets {ask_count} ASK-governed cell(s) in `{table}` (auth={})",
            auth.as_wire_str()
        );
    }
    Ok(())
}

pub(crate) async fn collect_bounded_stream<S, R, F>(
    columns: Vec<String>,
    mut stream: S,
    budget: SqlQueryBudget,
    cancel_flag: Option<&AtomicBool>,
    cancel_vm: Option<&AtomicBool>,
    decode_row: F,
) -> Result<(Vec<String>, Vec<Vec<serde_json::Value>>, Option<SqlStreamLimitHit>)>
where
    S: Stream<Item = std::result::Result<R, sqlx::Error>> + Unpin,
    F: Fn(R) -> Result<(Vec<serde_json::Value>, usize)>,
{
    let (started, deadline) = (Instant::now(), Instant::now() + budget.max_elapsed);
    let (mut rows_out, mut materialized_bytes) = (Vec::new(), 0usize);
    loop {
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            if let Some(vm) = cancel_vm { vm.store(true, Ordering::SeqCst); }
            bail!("SQLQueryCancelled: interrupted by cancel_flag");
        }
        let now = Instant::now();
        if now >= deadline {
            return Ok((columns, rows_out, Some(SqlStreamLimitHit::MaxElapsed { limit_ms: budget.max_elapsed.as_millis() as u64, elapsed_ms: started.elapsed().as_millis() as u64 })));
        }
        let rem = deadline.saturating_duration_since(now);
        let slice = if cancel_flag.is_some() { rem.min(Duration::from_millis(4)) } else { rem };
        let Ok(next_item) = tokio::time::timeout(slice, stream.next()).await else { continue };
        let Some(row_res) = next_item else { break };
        let row = row_res?;
        if started.elapsed() > budget.max_elapsed {
            return Ok((columns, rows_out, Some(SqlStreamLimitHit::MaxElapsed { limit_ms: budget.max_elapsed.as_millis() as u64, elapsed_ms: started.elapsed().as_millis() as u64 })));
        }
        if rows_out.len() >= budget.max_materialized_rows {
            return Ok((columns, rows_out, Some(SqlStreamLimitHit::MaxRows { limit: budget.max_materialized_rows })));
        }
        let (vals, row_bytes) = decode_row(row)?;
        let next_bytes = materialized_bytes.saturating_add(row_bytes);
        if next_bytes > budget.max_materialized_bytes {
            return Ok((columns, rows_out, Some(SqlStreamLimitHit::MaxBytes { limit_bytes: budget.max_materialized_bytes, materialized_bytes: next_bytes })));
        }
        materialized_bytes = next_bytes;
        rows_out.push(vals);
    }
    Ok((columns, rows_out, None))
}

pub use discovery::{
    format_describe_table_rows, format_show_tables_rows, normalize_sea_mysql_type,
    normalize_sea_postgres_type, normalize_sea_sqlite_type, normalize_sql_type_name,
    CanonicalSqlType,
};
pub use executor::SqlxMultiDbBackend;
pub use row_decode::{
    decode_mysql_row_cells, decode_postgres_row_cells, decode_sqlite_row_cells,
    format_sql_blob_cell, LiveSqlxPool,
};
pub use target::{clone_sqlite_via_sqlx_or_backup, DbTarget, SqlDialectKind};
