//! Closed algebraic error domains (`ReadonlyQueryError`, `GuardedWriteError`) for
//! [`super::SqlxMultiDbBackend`].

use crate::engine::{SqlAstError, SqlObjectNameError};

/// Closed error algebra for read-only query validation, streaming budgets, and cancellation.
#[derive(Debug, thiserror::Error)]
pub enum ReadonlyQueryError {
    #[error("InvalidReadSQL: {0}")]
    InvalidReadSql(String),
    #[error("InvalidProbeSQL: {0}")]
    InvalidProbeSql(String),
    #[error("SQLReadAuthorizerDenied: {0}")]
    AuthorizerDenied(String),
    #[error("SQLQueryCancelled: interrupted by cancel_flag")]
    QueryCancelled,
    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),
    #[error("{0}")]
    Internal(String),
}

/// Closed error algebra for transaction-level write execution and `max_write_rows` enforcement.
#[derive(Debug, thiserror::Error)]
pub enum GuardedWriteError {
    #[error("ReadOnlyBackend: write refused on read-only database")]
    ReadOnlyBackend,
    #[error("OperatorVetoed: write refused after operator Veto")]
    OperatorVetoed,
    #[error("InvalidWriteSQL: {0}")]
    InvalidWriteSql(String),
    #[error(
        "NonTransactionalEngine: table `{table}` uses storage engine `{engine}` (transactional `InnoDB` required)"
    )]
    NonTransactionalEngine { table: String, engine: String },
    #[error("UnverifiableWriteClosure: table `{table}`: {detail}")]
    UnverifiableWriteClosure { table: String, detail: String },
    #[error(
        "WriteRowCapExceeded: affected {affected} rows exceeds max_write_rows={max_write_rows}"
    )]
    WriteRowCapExceeded {
        affected: usize,
        max_write_rows: usize,
    },
    #[error("SQLQueryCancelled: interrupted by cancel_flag")]
    QueryCancelled,
    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),
    #[error("internal write execution error: {0}")]
    Internal(String),
}

impl From<SqlAstError> for ReadonlyQueryError {
    fn from(err: SqlAstError) -> Self {
        match err {
            SqlAstError::InvalidReadSql(m) | SqlAstError::InvalidWriteSql(m) => {
                Self::InvalidReadSql(m)
            }
            SqlAstError::InvalidProbeSql(m) => Self::InvalidProbeSql(m),
            SqlAstError::AuthorizerDenied(m) => Self::AuthorizerDenied(m),
        }
    }
}

impl From<SqlObjectNameError> for GuardedWriteError {
    fn from(err: SqlObjectNameError) -> Self {
        Self::InvalidWriteSql(err.to_string())
    }
}

impl From<SqlAstError> for GuardedWriteError {
    fn from(err: SqlAstError) -> Self {
        Self::InvalidWriteSql(err.detail().to_string())
    }
}
