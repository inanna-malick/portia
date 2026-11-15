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

/// Open a [`LiveSqlSessionDriver`] directly via [`LiveSqlSessionDriver::open_session`], verifying
/// that direct local SQLite file paths already exist on disk (matching `LiveSqlSessionDriver::open_target`
/// so mistyped paths fail closed instead of silently creating empty 0-table SQLite files).
pub fn open_mcp_session_driver(
    raw_db: &str,
    isolate_copy: bool,
    access: DbAccessMode,
) -> Result<LiveSqlSessionDriver> {
    let target = portia_sql::DbTarget::parse(raw_db)
        .map_err(|e| scrub_secret_from_error(e, raw_db))?;
    if !isolate_copy {
        if let Some(sqlite_path) = target.sqlite_file_path() {
            let explicit_rwc = matches!(
                &target,
                portia_sql::DbTarget::SqliteUrl(u) if u.to_ascii_lowercase().contains("mode=rwc")
            );
            if !explicit_rwc {
                if !sqlite_path.exists() {
                    return Err(scrub_secret_from_error(
                        anyhow::anyhow!("SQLite database file not found: {:?}", sqlite_path),
                        raw_db,
                    ));
                }
                if !sqlite_path.is_file() {
                    return Err(scrub_secret_from_error(
                        anyhow::anyhow!(
                            "SQLite database path is not a regular file: {:?}",
                            sqlite_path
                        ),
                        raw_db,
                    ));
                }
            }
        }
    }
    LiveSqlSessionDriver::open_session(raw_db, isolate_copy, access)
        .map_err(|e| scrub_secret_from_error(e, raw_db))
}

#[cfg(test)]
#[path = "workspace_tests.rs"]
mod tests;
