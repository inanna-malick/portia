//! Closed algebraic error domains (`ReadonlyQueryError`, `GuardedWriteError`) for
//! [`super::SqlxMultiDbBackend`].

use portia_core::StewardAuthState;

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

/// Closed error algebra for transaction-level Steward write governance and row-cap enforcement.
#[derive(Debug, thiserror::Error)]
pub enum GuardedWriteError {
    #[error("ReadOnlyBackend: write refused on read-only database")]
    ReadOnlyBackend,
    #[error("StewardDenied: write refused after Steward DENY")]
    StewardDenied,
    #[error("InvalidWriteSQL: {0}")]
    InvalidWriteSql(String),
    #[error(
        "WriteRowCapExceeded: affected {affected} rows exceeds max_write_rows={max_write_rows}"
    )]
    WriteRowCapExceeded {
        affected: usize,
        max_write_rows: usize,
    },
    #[error("StewardRowDenied: write touches DENY-governed row in `{table}`")]
    StewardRowDenied { table: String },
    #[error(
        "StewardApprovalRequired: write touches ASK-governed row in `{table}` (auth={})",
        auth.as_wire_str()
    )]
    StewardApprovalRequired {
        table: String,
        auth: StewardAuthState,
    },
    #[error(
        "StewardUnsupportedMultiTableWrite: multi-table UPDATE/DELETE is not permitted on Steward-governed table `{table}`"
    )]
    StewardUnsupportedMultiTableWrite { table: String },
    #[error("SQLQueryCancelled: interrupted by cancel_flag")]
    QueryCancelled,
    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),
    #[error("internal write governance error: {0}")]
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
