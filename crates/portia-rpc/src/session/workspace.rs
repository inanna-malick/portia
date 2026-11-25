//! Multi-database session opening & URL credential redaction bridge onto [`portia_sql`].
//!
//! [`portia_sql::SqlxMultiDbBackend`] owns the live dialect, optional `VACUUM INTO` isolated
//! SQLite `TempDir` sandbox, and sealed [`portia_sql::RedactedDbDisplay`] source/working display
//! strings in one place.

use anyhow::Result;
use portia_core::SessionWritePolicy;
use portia_sql::{DbAccessMode, LiveSqlSessionDriver};

/// Redact `user:password@` authority credentials and `%XX`-encoded query secrets via [`portia_sql`].
#[must_use]
pub fn redact_db_url_credentials(raw_url: &str) -> String {
    portia_sql::redact_db_url_credentials(raw_url)
        .as_str()
        .to_string()
}

/// Scrub both raw and percent-decoded URL secrets from `err` via [`portia_sql`].
#[must_use]
pub fn scrub_secret_from_error(err: anyhow::Error, raw_input: &str) -> anyhow::Error {
    portia_sql::scrub_db_url_error(err, raw_input)
}

/// Normalize `sqlite:<non-slash>` inputs safely before delegating to `portia_sql` so multibyte
/// UTF-8 characters spanning byte index `9` (`"sqlite:🦀"`) never trigger byte-slice panics.
fn normalize_sqlite_uri_for_driver(raw_db: &str) -> String {
    let trimmed = raw_db.trim();
    if trimmed.len() >= 7
        && trimmed.is_char_boundary(7)
        && trimmed[..7].eq_ignore_ascii_case("sqlite:")
        && !trimmed[7..].starts_with("//")
        && !trimmed[7..].eq_ignore_ascii_case(":memory:")
        && !trimmed.is_char_boundary(9)
    {
        return trimmed[7..].to_string();
    }
    trimmed.to_string()
}

/// Open a [`LiveSqlSessionDriver`] directly under a validated [`SessionWritePolicy`], verifying
/// that direct local SQLite file paths already exist on disk (matching `LiveSqlSessionDriver::open_target`
/// so mistyped paths fail closed instead of silently creating empty 0-table SQLite files).
pub fn open_rpc_session_driver_with_policy(
    raw_db: &str,
    isolate_copy: bool,
    policy: SessionWritePolicy,
) -> Result<LiveSqlSessionDriver> {
    let safe_db = normalize_sqlite_uri_for_driver(raw_db);
    let target =
        portia_sql::DbTarget::parse(&safe_db).map_err(|e| scrub_secret_from_error(e, raw_db))?;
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
    LiveSqlSessionDriver::open_session_with_policy(&safe_db, isolate_copy, policy)
        .map_err(|e| scrub_secret_from_error(e, raw_db))
}

pub fn open_rpc_session_driver(
    raw_db: &str,
    isolate_copy: bool,
    access: DbAccessMode,
) -> Result<LiveSqlSessionDriver> {
    let policy = match access {
        DbAccessMode::ReadOnly => SessionWritePolicy::ReadOnly,
        DbAccessMode::ReadWrite { max_write_rows } => {
            SessionWritePolicy::try_from_dto_flags(false, false, Some(max_write_rows))?
        }
    };
    open_rpc_session_driver_with_policy(raw_db, isolate_copy, policy)
}

#[cfg(test)]
#[path = "workspace_tests.rs"]
mod tests;
