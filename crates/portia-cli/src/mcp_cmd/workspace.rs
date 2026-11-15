//! Multi-database session opening & URL credential redaction bridge onto [`portia_sql`].
//!
//! `DbWorkspace` was annealed away (`ΔConcepts = -1`): [`portia_sql::SqlxMultiDbBackend`] owns
//! the live dialect, optional `VACUUM INTO` isolated SQLite `TempDir` sandbox, and sealed
//! [`portia_sql::RedactedDbDisplay`] source/working display strings in one place.

use crate::driver::LiveSqlSessionDriver;
use anyhow::Result;
use portia_sql::DbAccessMode;

/// Redact `user:password@` authority credentials and `%XX`-encoded query secrets via [`portia_sql`].
#[must_use]
pub fn redact_db_url_credentials(raw_url: &str) -> String {
    portia_sql::redact_db_url_credentials(raw_url).as_str().to_string()
}

/// Scrub both raw and percent-decoded URL secrets from `err` via [`portia_sql`].
#[must_use]
pub(crate) fn scrub_secret_from_error(err: anyhow::Error, raw_input: &str) -> anyhow::Error {
    portia_sql::scrub_db_url_error(err, raw_input)
}

/// Open a [`LiveSqlSessionDriver`] directly via [`LiveSqlSessionDriver::open_session`].
pub fn open_mcp_session_driver(
    raw_db: &str,
    isolate_copy: bool,
    access: DbAccessMode,
) -> Result<LiveSqlSessionDriver> {
    LiveSqlSessionDriver::open_session(raw_db, isolate_copy, access)
}

#[cfg(test)]
#[path = "workspace_tests.rs"]
mod tests;
