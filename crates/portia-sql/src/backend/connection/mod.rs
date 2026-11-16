//! Multi-database connection targets (`DbTarget`, `SqlDialectKind`), credential-redacted
//! display witnesses (`RedactedDbDisplay`), isolated SQLite `VACUUM INTO` sandboxing (`DbAccessMode`),
//! and SQLite epoch/VDBE introspection helpers.

pub(crate) mod redaction;
pub(crate) mod sandbox;
pub(crate) mod sqlite_epoch;
pub(crate) mod target;

pub use redaction::{redact_db_url_credentials, scrub_db_url_error, RedactedDbDisplay};
pub use sandbox::{clone_sqlite_via_sqlx_or_backup, DbAccessMode};
pub use sqlite_epoch::SqliteEpochSnapshot;
pub use target::{DbTarget, SqlDialectKind};
