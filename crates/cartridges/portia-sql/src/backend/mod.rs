//! Unified Multi-Database SQL Backend (`SQLite` + `PostgreSQL` + `MySQL`) powered by
//! `sqlx 0.8.6` and `sea-schema 0.16.2`.
//!
//! Organized into three conceptual rooms:
//! - [`connection`]: `DbTarget`, `SqlDialectKind`, `RedactedDbDisplay`, `DbAccessMode`, & `VACUUM INTO` sandboxing
//! - [`discovery`]: Single canonical 3-dialect `TableSchema` discovery (`columns` + `foreign_keys` + `check_constraints`)
//! - [`execution`]: `SqlxMultiDbBackend` streaming read budgets, lossless cell decoding, & guarded write transactions

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use futures::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use sqlparser::ast::ObjectName;
use sqlparser::parser::Parser as SqlParser;
use sqlparser::tokenizer::Token;

use crate::engine::SqlWriteOp;

pub use execution::executor::query_postgres_readonly_in_transaction;
pub use execution::sqlite_read::query_sqlite_readonly_in_transaction;

pub(crate) mod connection;
pub(crate) mod discovery;
pub(crate) mod execution;

#[cfg(test)]
mod tests;

/// Polled during bounded reads and immediately before committing a guarded write.
pub trait SqlCancellation: Sync {
    fn is_cancelled(&self) -> bool;
}

impl SqlCancellation for AtomicBool {
    fn is_cancelled(&self) -> bool {
        self.load(Ordering::Acquire)
    }
}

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
    MaxRows {
        limit: usize,
    },
    MaxBytes {
        limit_bytes: usize,
        materialized_bytes: usize,
    },
    MaxElapsed {
        limit_ms: u64,
        elapsed_ms: u64,
    },
}

impl SqlStreamLimitHit {
    #[must_use]
    pub(crate) fn elapsed(budget: SqlQueryBudget, started: Instant) -> Self {
        Self::MaxElapsed {
            limit_ms: u64::try_from(budget.max_elapsed.as_millis()).unwrap_or(u64::MAX),
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        }
    }

    #[must_use]
    pub fn describe(&self, returned_rows: usize) -> String {
        let limit = match self {
            Self::MaxRows { limit } => format!("max_materialized_rows={limit} reached"),
            Self::MaxBytes {
                limit_bytes,
                materialized_bytes,
            } => format!(
                "max_materialized_bytes={limit_bytes} reached at {materialized_bytes} bytes"
            ),
            Self::MaxElapsed {
                limit_ms,
                elapsed_ms,
            } => format!(
                "max_elapsed_ms={limit_ms} reached at {elapsed_ms}ms"
            ),
        };
        if returned_rows == 0 {
            format!("execution_budget_truncated: {limit} before the first row")
        } else {
            format!("execution_budget_truncated: {limit} after {returned_rows} rows")
        }
    }
}

/// Aggregate argument evidence available from this execution. A silent backend or
/// an unsupported statement cannot attest that all aggregate inputs were non-NULL.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NullElimination {
    #[default]
    Unobserved,
    NoNullSeen,
    Eliminated,
}

impl NullElimination {
    pub const WARNING: &str = "-- sqlstate 01003: null value(s) eliminated in set function";

    /// A missing SQLSTATE line leaves the consumer without a positive observation.
    pub fn on_wire(self) -> Self {
        if self == Self::Eliminated { self } else { Self::Unobserved }
    }

    pub(crate) fn wire_line(self) -> Option<&'static str> {
        (self == Self::Eliminated).then_some(Self::WARNING)
    }
}

/// Completed or budget-truncated read-only query result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadonlyQueryOutcome {
    pub null_elimination: NullElimination,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<serde_json::Value>>,
    pub referenced_tables: BTreeSet<String>,
    pub limit_hit: Option<SqlStreamLimitHit>,
}

impl ReadonlyQueryOutcome {
    /// Classify read completion into the total 4-state [`portia_core::ReadCompleteness`] witness so
    /// a `0`-row deadline or row-byte-budget abort can never masquerade as a verified empty table.
    #[must_use]
    pub fn completeness(&self) -> portia_core::ReadCompleteness {
        Self::classify_completion(self.rows.len(), self.limit_hit.as_ref())
    }

    pub(crate) fn classify_completion(count: usize, hit: Option<&SqlStreamLimitHit>) -> portia_core::ReadCompleteness {
        use portia_core::{FirstRowAbortReason, ReadCompleteness, ReadTruncationReason};
        match (std::num::NonZeroUsize::new(count), hit) {
            (None, None) => ReadCompleteness::CompleteEmpty,
            (Some(count), None) => ReadCompleteness::CompleteRows { count },
            (None, Some(hit)) => {
                let reason = match *hit {
                    SqlStreamLimitHit::MaxElapsed {
                        limit_ms,
                        elapsed_ms,
                    } => FirstRowAbortReason::Deadline {
                        limit_ms,
                        elapsed_ms,
                    },
                    SqlStreamLimitHit::MaxBytes {
                        limit_bytes,
                        materialized_bytes,
                    } => FirstRowAbortReason::RowByteBudget {
                        limit_bytes,
                        first_row_bytes: materialized_bytes,
                    },
                    SqlStreamLimitHit::MaxRows { .. } => FirstRowAbortReason::MaxRowsZero,
                };
                ReadCompleteness::AbortedBeforeFirstRow { reason }
            }
            (Some(returned), Some(hit)) => {
                let reason = match *hit {
                    SqlStreamLimitHit::MaxRows { limit } => {
                        ReadTruncationReason::MaxRows { limit_rows: limit }
                    }
                    SqlStreamLimitHit::MaxBytes {
                        limit_bytes,
                        materialized_bytes,
                    } => ReadTruncationReason::MaxBytes {
                        limit_bytes,
                        materialized_bytes,
                    },
                    SqlStreamLimitHit::MaxElapsed {
                        limit_ms,
                        elapsed_ms,
                    } => ReadTruncationReason::MaxElapsed {
                        limit_ms,
                        elapsed_ms,
                    },
                };
                ReadCompleteness::TruncatedAfterRows { returned, reason }
            }
        }
    }
}

/// In-transaction SQLite table-content and `sqlite_sequence` delta.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SqliteWriteEpochDelta {
    pub net_changed_tables: BTreeSet<QualifiedTableRef>,
    pub sequence_changed: bool,
}

/// Scope of the relation identities observed by a guarded transaction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WriteEffectCoverage {
    /// The transaction backend identified the affected relations in the active schema.
    ObservedTransaction,
    /// Other tables may have been affected. Only explicitly witnessed targets are known.
    #[default]
    OtherTablesUnknown,
}

/// Durable transaction-committed write receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardedWriteOutcome {
    pub target_table: String,
    pub write_op: SqlWriteOp,
    /// SQLite includes trigger effects; PostgreSQL includes observed transaction counter deltas.
    /// MySQL reports direct statement rows and the direct target only.
    pub rows_affected: usize,
    pub mutated_tables: BTreeSet<QualifiedTableRef>,
    pub effect_coverage: WriteEffectCoverage,
    pub(crate) sqlite_epoch_delta: Option<SqliteWriteEpochDelta>,
}

pub use crate::bound_sql::WriteScopeProbe;

impl QualifiedTableRef {
    #[must_use]
    pub(crate) fn relative_to(&self, active_schema: &str) -> Self {
        Self {
            schema: self
                .schema
                .as_deref()
                .filter(|s| !s.is_empty() && *s != active_schema)
                .map(str::to_owned),
            table: self.table.clone(),
        }
    }

    pub fn parse_expected(
        expected_table: &str,
        dialect: SqlDialectKind,
    ) -> std::result::Result<Self, GuardedWriteError> {
        let trimmed = expected_table.trim();
        if trimmed.is_empty() {
            return Err(GuardedWriteError::InvalidWriteSql(
                "expected_table must not be empty".to_string(),
            ));
        }
        let is_bare = |s: &str| {
            !s.is_empty()
                && s.bytes().enumerate().all(|(i, b)| {
                    b == b'_' || b.is_ascii_alphabetic() || (i > 0 && b.is_ascii_digit())
                })
        };
        let fold = |s: &str| match dialect {
            SqlDialectKind::Sqlite | SqlDialectKind::Postgres => s.to_ascii_lowercase(),
            SqlDialectKind::MySql => s.to_string(),
        };
        if is_bare(trimmed) {
            return Ok(Self {
                schema: None,
                table: fold(trimmed),
            });
        }
        if let Ok(mut p) = SqlParser::new(dialect.sqlparser_dialect()).try_with_sql(trimmed) {
            if let Ok(idents) = p.parse_multipart_identifier() {
                if p.peek_token().token == Token::EOF {
                    let obj = ObjectName(idents);
                    let mut qref = Self::from_object_name(&obj)?;
                    if matches!(dialect, SqlDialectKind::Sqlite | SqlDialectKind::Postgres) {
                        if let Some(s) = &mut qref.schema {
                            if obj.0[0].quote_style.is_none() {
                                *s = s.to_ascii_lowercase();
                            }
                        }
                        if obj.0[obj.0.len() - 1].quote_style.is_none() {
                            qref.table = qref.table.to_ascii_lowercase();
                        }
                    }
                    return Ok(qref);
                }
            }
        }
        if let Some((sch, tbl)) = trimmed.split_once('.') {
            if is_bare(sch) && is_bare(tbl) {
                return Ok(Self {
                    schema: Some(fold(sch)),
                    table: fold(tbl),
                });
            }
        }
        Err(GuardedWriteError::InvalidWriteSql(format!(
            "malformed expected_table `{expected_table}`"
        )))
    }

    #[must_use]
    pub fn quoted(&self, dialect: SqlDialectKind) -> String {
        match &self.schema {
            Some(s) if !s.is_empty() => {
                format!(
                    "{}.{}",
                    dialect.quote_ident(s),
                    dialect.quote_ident(&self.table)
                )
            }
            Some(_) | None => dialect.quote_ident(&self.table),
        }
    }
}

pub(crate) async fn collect_bounded_stream<S, R, F, T>(
    columns: Vec<String>,
    mut stream: S,
    (budget, started): (SqlQueryBudget, Instant),
    cancel_flag: Option<&dyn SqlCancellation>,
    cancel_vm: Option<&AtomicBool>,
    is_server_timeout: T,
    decode_row: F,
) -> std::result::Result<
    (Vec<String>, Vec<Vec<serde_json::Value>>, Option<SqlStreamLimitHit>),
    ReadonlyQueryError,
>
where
    S: Stream<Item = std::result::Result<R, sqlx::Error>> + Unpin,
    F: Fn(R) -> Result<(Vec<serde_json::Value>, usize)>,
    T: Fn(&sqlx::Error) -> bool,
{
    let deadline = started + budget.max_elapsed;
    let (mut rows_out, mut materialized_bytes) = (Vec::new(), 0usize);
    let check_cancelled = || {
        if cancel_flag.is_some_and(SqlCancellation::is_cancelled) {
            if let Some(vm) = cancel_vm {
                vm.store(true, Ordering::SeqCst);
            }
            return Err(ReadonlyQueryError::QueryCancelled);
        }
        Ok(())
    };
    let elapsed_hit = || SqlStreamLimitHit::elapsed(budget, started);
    let limit_hit = loop {
        check_cancelled()?;
        let now = Instant::now();
        if now >= deadline {
            break Some(elapsed_hit());
        }
        let rem = deadline.saturating_duration_since(now);
        let slice = if cancel_flag.is_some() {
            rem.min(Duration::from_millis(4))
        } else {
            rem
        };
        let Ok(next_item) = tokio::time::timeout(slice, stream.next()).await else {
            continue;
        };
        let Some(row_res) = next_item else { break None };
        let row = match row_res {
            Ok(r) => r,
            Err(e) => {
                check_cancelled()?;
                if is_server_timeout(&e) {
                    break Some(elapsed_hit());
                }
                return Err(ReadonlyQueryError::Database(e));
            }
        };
        if started.elapsed() > budget.max_elapsed {
            break Some(elapsed_hit());
        }
        if rows_out.len() >= budget.max_materialized_rows {
            break Some(SqlStreamLimitHit::MaxRows {
                limit: budget.max_materialized_rows,
            });
        }
        let (vals, row_bytes) =
            decode_row(row).map_err(|e| ReadonlyQueryError::Internal(format!("{e:#}")))?;
        let next_bytes = materialized_bytes.saturating_add(row_bytes);
        if next_bytes > budget.max_materialized_bytes {
            break Some(SqlStreamLimitHit::MaxBytes {
                limit_bytes: budget.max_materialized_bytes,
                materialized_bytes: next_bytes,
            });
        }
        materialized_bytes = next_bytes;
        rows_out.push(vals);
    };
    check_cancelled()?;
    Ok((columns, rows_out, limit_hit))
}

pub use crate::engine::QualifiedTableRef;
pub use connection::sqlite_epoch::SqliteEpochProbe;
pub use connection::{
    clone_sqlite_via_sqlx_or_backup, redact_db_url_credentials, scrub_db_url_error, DbAccessMode,
    DbTarget, RedactedDbDisplay, SqlDialectKind,
};
pub use discovery::{
    format_describe_table_rows, format_show_tables_rows, normalize_sea_mysql_type,
    normalize_sea_postgres_type, normalize_sea_sqlite_type, normalize_sql_type_name,
    CanonicalSqlType,
};
pub use execution::{
    decode_mysql_row_cells, decode_postgres_row_cells, decode_sqlite_row_cells,
    format_sql_blob_cell, GuardedWriteError, LiveSqlxPool, ReadonlyQueryError, SqlxMultiDbBackend,
};
