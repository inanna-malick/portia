//! Closed algebraic error domain (`GuardedWriteError`) for [`super::SqlxMultiDbBackend::execute_guarded_write`].

use portia_core::StewardAuthState;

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
