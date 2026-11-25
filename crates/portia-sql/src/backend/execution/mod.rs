//! Multi-dialect `sqlx` connection pool (`LiveSqlxPool`), bounded streaming read execution,
//! lossless cell decoding, and transaction-guarded write enforcement (`SqlxMultiDbBackend`).

pub(crate) mod executor;
pub(crate) mod mysql_closure;
pub(crate) mod row_decode;
pub(crate) mod sqlite_read;
pub(crate) mod sqlite_write_delta;
pub(crate) mod write_error;
pub(crate) mod write_tx;

pub use executor::SqlxMultiDbBackend;
pub use row_decode::{
    decode_mysql_row_cells, decode_postgres_row_cells, decode_sqlite_row_cells,
    format_sql_blob_cell, LiveSqlxPool,
};
pub use write_error::{GuardedWriteError, ReadonlyQueryError};
