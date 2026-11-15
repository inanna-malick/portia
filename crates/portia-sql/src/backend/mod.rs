//! Unified Multi-Database SQL Backend (`SQLite` + `PostgreSQL` + `MySQL`) powered by
//! `sqlx 0.8.6` and `sea-schema 0.16.2`.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use futures::{Stream, StreamExt};
use portia_core::StewardAuthState;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sqlparser::ast::ObjectName;
use sqlparser::parser::Parser as SqlParser;

use crate::engine::SqlWriteOp;

mod discovery;
mod executor;
mod governance;
mod redaction;
mod row_decode;
mod sandbox;
mod target;
mod write_error;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod session_tests;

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
            Self::MaxRows { limit } => format!("execution_budget_truncated: max_materialized_rows={limit} reached after {returned_rows} rows"),
            Self::MaxBytes { limit_bytes, materialized_bytes } => format!("execution_budget_truncated: max_materialized_bytes={limit_bytes} reached at {materialized_bytes} bytes ({returned_rows} rows)"),
            Self::MaxElapsed { limit_ms, elapsed_ms } => format!("execution_budget_truncated: max_elapsed_ms={limit_ms} reached at {elapsed_ms}ms ({returned_rows} rows)"),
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

/// Algebraic classification of a validated `WRITE` statement's target scope (`Stụd #122`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WriteScopeProbe {
    InsertNoPrecheck,
    SingleTableWhere { alias: Option<String>, where_sql: Option<String> },
    JoinedOrFromClause,
}

/// Order-independent `O(1)` multiset accumulator over `SHA-256` digests of protected row cells.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ProtectedRowMultisetDigest {
    pub count: u64,
    pub xor_bytes: [u8; 32],
    pub sum_u64: [u64; 4],
}

impl ProtectedRowMultisetDigest {
    pub fn insert(&mut self, hash: [u8; 32]) {
        self.count = self.count.wrapping_add(1);
        for (dst, src) in self.xor_bytes.iter_mut().zip(hash.iter()) {
            *dst ^= *src;
        }
        for (i, slot) in self.sum_u64.iter_mut().enumerate() {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&hash[i * 8..(i + 1) * 8]);
            *slot = slot.wrapping_add(u64::from_le_bytes(buf));
        }
    }

    pub fn fold_decoded_row(vals: &[serde_json::Value], deny: &mut Self, ask: &mut Self) -> Result<()> {
        let tier = vals.first().and_then(serde_json::Value::as_i64).unwrap_or(0);
        let digest: [u8; 32] = Sha256::digest(serde_json::to_vec(&vals[1..])?).into();
        if tier == 2 {
            deny.insert(digest);
        } else if tier == 1 {
            ask.insert(digest);
        }
        Ok(())
    }
}

impl QualifiedTableRef {
    pub fn from_object_name_for_dialect(name: &ObjectName, dialect: SqlDialectKind) -> std::result::Result<Self, GuardedWriteError> {
        let map_e = |e: String| GuardedWriteError::InvalidWriteSql(e.strip_prefix("InvalidWriteSQL: ").unwrap_or(&e).to_string());
        match dialect {
            SqlDialectKind::Sqlite => Self::from_sqlite_object_name(name, "InvalidWriteSQL").map_err(map_e),
            SqlDialectKind::Postgres => {
                let raw = Self::from_object_name(name).map_err(map_e)?;
                let fold = |idx: usize, s: String| if name.0[idx].quote_style.is_none() { s.to_lowercase() } else { s };
                Ok(match raw.schema {
                    Some(sch) => Self { schema: Some(fold(0, sch)), table: fold(1, raw.table) },
                    None => Self { schema: None, table: fold(0, raw.table) },
                })
            }
            SqlDialectKind::MySql => Self::from_object_name(name).map_err(map_e),
        }
    }

    pub fn parse_expected(expected_table: &str, dialect: SqlDialectKind) -> std::result::Result<Self, GuardedWriteError> {
        let trimmed = expected_table.trim();
        if trimmed.is_empty() {
            return Err(GuardedWriteError::InvalidWriteSql("expected_table must not be empty".to_string()));
        }
        let fold = |s: &str| match dialect {
            SqlDialectKind::Sqlite | SqlDialectKind::Postgres => s.to_lowercase(),
            SqlDialectKind::MySql => s.to_string(),
        };
        if !trimmed.contains('.') && !matches!(trimmed.chars().next(), Some('"' | '`' | '[' | '\'')) {
            return Ok(Self { schema: None, table: fold(trimmed) });
        }
        if let Ok(mut p) = SqlParser::new(dialect.sqlparser_dialect()).try_with_sql(trimmed) {
            if let Ok(idents) = p.parse_multipart_identifier() {
                let obj = ObjectName(idents);
                let mut qref = Self::from_object_name(&obj).map_err(|e| GuardedWriteError::InvalidWriteSql(e.strip_prefix("InvalidWriteSQL: ").unwrap_or(&e).to_string()))?;
                if matches!(dialect, SqlDialectKind::Sqlite | SqlDialectKind::Postgres) {
                    if let Some(s) = &mut qref.schema {
                        if obj.0[0].quote_style.is_none() { *s = s.to_lowercase(); }
                    }
                    if obj.0[obj.0.len() - 1].quote_style.is_none() {
                        qref.table = qref.table.to_lowercase();
                    }
                }
                return Ok(qref);
            }
        }
        let parts: Vec<&str> = trimmed.split('.').collect();
        if parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty() {
            return Ok(Self { schema: Some(fold(parts[0])), table: fold(parts[1]) });
        }
        Err(GuardedWriteError::InvalidWriteSql(format!("malformed expected_table `{expected_table}`")))
    }

    #[must_use]
    pub fn quoted(&self, dialect: SqlDialectKind) -> String {
        match &self.schema {
            Some(s) if !s.is_empty() => format!("{}.{}", dialect.quote_ident(s), dialect.quote_ident(&self.table)),
            Some(_) | None => dialect.quote_ident(&self.table),
        }
    }
}

pub(crate) fn build_steward_tier_count_sql(
    dialect: SqlDialectKind,
    table_ref: &QualifiedTableRef,
    policy_cols: &[String],
    alias: Option<&str>,
    where_sql: Option<&str>,
) -> String {
    let (cast_txt, cast_int) = (dialect.text_cast_type(), dialect.bigint_cast_type());
    let (mut deny_terms, mut ask_terms) = (Vec::with_capacity(policy_cols.len()), Vec::with_capacity(policy_cols.len()));
    for col in policy_cols {
        let col_ref = match alias {
            Some(a) => format!("{}.{}", dialect.quote_ident(a), dialect.quote_ident(col)),
            None => dialect.quote_ident(col),
        };
        let norm = format!("UPPER(TRIM(CAST({col_ref} AS {cast_txt})))");
        deny_terms.push(format!("CASE WHEN {norm} IN ('DENY', '2', 'RED_VETO', 'FORBIDDEN') THEN 1 ELSE 0 END"));
        ask_terms.push(format!("CASE WHEN {norm} IN ('ASK', '1', 'AMBER_STEWARD', 'STEWARD_REQUIRED') THEN 1 ELSE 0 END"));
    }
    let mut q = format!(
        "SELECT CAST(COALESCE(SUM({}), 0) AS {cast_int}), CAST(COALESCE(SUM({}), 0) AS {cast_int}) FROM {}",
        deny_terms.join(" + "),
        ask_terms.join(" + "),
        table_ref.quoted(dialect)
    );
    if let Some(a) = alias { q.push_str(&format!(" AS {}", dialect.quote_ident(a))); }
    if let Some(w) = where_sql { q.push_str(&format!(" WHERE {w}")); }
    q
}

pub(crate) fn enforce_steward_tier_counts(
    deny_count: i64,
    ask_count: i64,
    table: &str,
    auth: StewardAuthState,
) -> std::result::Result<(), GuardedWriteError> {
    if deny_count > 0 {
        return Err(GuardedWriteError::StewardRowDenied {
            table: table.to_string(),
        });
    }
    if ask_count > 0 && !auth.is_granted() {
        return Err(GuardedWriteError::StewardApprovalRequired {
            table: table.to_string(),
            auth,
        });
    }
    Ok(())
}

pub(crate) async fn collect_bounded_stream<S, R, F, T>(
    columns: Vec<String>,
    mut stream: S,
    budget: SqlQueryBudget,
    cancel_flag: Option<&AtomicBool>,
    cancel_vm: Option<&AtomicBool>,
    is_server_timeout: T,
    decode_row: F,
) -> std::result::Result<(Vec<String>, Vec<Vec<serde_json::Value>>, Option<SqlStreamLimitHit>), ReadonlyQueryError>
where
    S: Stream<Item = std::result::Result<R, sqlx::Error>> + Unpin,
    F: Fn(R) -> Result<(Vec<serde_json::Value>, usize)>,
    T: Fn(&sqlx::Error) -> bool,
{
    let limit_ms = budget.max_elapsed.as_millis().clamp(1, 3_600_000) as u64;
    let (started, deadline) = (Instant::now(), Instant::now() + budget.max_elapsed);
    let (mut rows_out, mut materialized_bytes) = (Vec::new(), 0usize);
    loop {
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            if let Some(vm) = cancel_vm { vm.store(true, Ordering::SeqCst); }
            return Err(ReadonlyQueryError::QueryCancelled);
        }
        let now = Instant::now();
        if now >= deadline {
            return Ok((columns, rows_out, Some(SqlStreamLimitHit::MaxElapsed { limit_ms, elapsed_ms: started.elapsed().as_millis() as u64 })));
        }
        let rem = deadline.saturating_duration_since(now);
        let slice = if cancel_flag.is_some() { rem.min(Duration::from_millis(4)) } else { rem };
        let Ok(next_item) = tokio::time::timeout(slice, stream.next()).await else { continue };
        let Some(row_res) = next_item else { break };
        let row = match row_res {
            Ok(r) => r,
            Err(_) if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) => return Err(ReadonlyQueryError::QueryCancelled),
            Err(e) if is_server_timeout(&e) => {
                return Ok((columns, rows_out, Some(SqlStreamLimitHit::MaxElapsed { limit_ms, elapsed_ms: started.elapsed().as_millis() as u64 })));
            }
            Err(e) => return Err(ReadonlyQueryError::Database(e)),
        };
        if started.elapsed() > budget.max_elapsed {
            return Ok((columns, rows_out, Some(SqlStreamLimitHit::MaxElapsed { limit_ms, elapsed_ms: started.elapsed().as_millis() as u64 })));
        }
        if rows_out.len() >= budget.max_materialized_rows {
            return Ok((columns, rows_out, Some(SqlStreamLimitHit::MaxRows { limit: budget.max_materialized_rows })));
        }
        let (vals, row_bytes) = decode_row(row).map_err(|e| ReadonlyQueryError::Internal(format!("{e:#}")))?;
        let next_bytes = materialized_bytes.saturating_add(row_bytes);
        if next_bytes > budget.max_materialized_bytes {
            return Ok((columns, rows_out, Some(SqlStreamLimitHit::MaxBytes { limit_bytes: budget.max_materialized_bytes, materialized_bytes: next_bytes })));
        }
        materialized_bytes = next_bytes;
        rows_out.push(vals);
    }
    Ok((columns, rows_out, None))
}

pub use crate::engine::QualifiedTableRef;
pub use discovery::{
    format_describe_table_rows, format_show_tables_rows, normalize_sea_mysql_type,
    normalize_sea_postgres_type, normalize_sea_sqlite_type, normalize_sql_type_name,
    CanonicalSqlType,
};
pub use executor::SqlxMultiDbBackend;
pub use redaction::{redact_db_url_credentials, scrub_db_url_error, RedactedDbDisplay};
pub use row_decode::{
    decode_mysql_row_cells, decode_postgres_row_cells, decode_sqlite_row_cells,
    format_sql_blob_cell, LiveSqlxPool,
};
pub use sandbox::{clone_sqlite_via_sqlx_or_backup, DbAccessMode};
pub use target::{DbTarget, SqlDialectKind};
pub use write_error::{GuardedWriteError, ReadonlyQueryError};
