//! Multi-database session opening & URL credential redaction bridge onto [`portia_sql`].
//!
//! [`portia_sql::SqlxMultiDbBackend`] owns the live dialect, optional `VACUUM INTO` isolated
//! SQLite `TempDir` sandbox, and sealed [`portia_sql::RedactedDbDisplay`] source/working display
//! strings in one place.

use anyhow::Result;
use portia_core::{CanonicalClientPath, SessionWritePolicy};
use portia_sql::{DbAccessMode, DbTarget, LiveSqlSessionDriver};
use std::path::{Path, PathBuf};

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

/// Anchor any client-supplied SQLite file or `sqlite:` file URL against `base_dir` (`client cwd`),
/// preserving `:memory:`, `sqlite::memory:`, `postgres://...`, and `mysql://...` targets verbatim.
pub fn canonicalize_client_db_target_with_base(raw_db: &str, base_dir: &Path) -> Result<String> {
    let safe_db = normalize_sqlite_uri_for_driver(raw_db);
    let target = DbTarget::parse(&safe_db).map_err(|e| scrub_secret_from_error(e, raw_db))?;
    match target {
        DbTarget::SqliteMemory | DbTarget::PostgresUrl(_) | DbTarget::MySqlUrl(_) => Ok(safe_db),
        DbTarget::SqliteFile(p) => {
            let canon = CanonicalClientPath::from_client_path_with_base(&p, base_dir)
                .map_err(|e| scrub_secret_from_error(anyhow::Error::new(e), raw_db))?;
            Ok(canon.as_path().display().to_string())
        }
        DbTarget::SqliteUrl(ref u) => {
            let query = u.split_once('?').map(|(_, q)| q);
            let raw_path = if let Some(p) = target.sqlite_file_path() {
                p
            } else if let Some(after_slashes) = u
                .get(..9)
                .filter(|p| p.eq_ignore_ascii_case("sqlite://"))
                .map(|_| &u[9..])
            {
                let without_q = after_slashes.split('?').next().unwrap_or(after_slashes);
                PathBuf::from(without_q)
            } else {
                return Err(scrub_secret_from_error(
                    anyhow::anyhow!("invalid SQLite URL path in {u:?}"),
                    raw_db,
                ));
            };
            let canon = CanonicalClientPath::from_client_path_with_base(&raw_path, base_dir)
                .map_err(|e| scrub_secret_from_error(anyhow::Error::new(e), raw_db))?;
            Ok(match query {
                Some(q) if !q.is_empty() => format!("sqlite://{}?{q}", canon.as_path().display()),
                _ => format!("sqlite://{}", canon.as_path().display()),
            })
        }
    }
}

/// Validate that an RPC wire `db` target has no un-anchored relative or un-normalized SQLite file
/// components (`CanonicalClientPath::try_new`), preserving `:memory:` and `postgres://`/`mysql://`.
pub fn require_wire_canonical_db_target(raw_db: &str) -> Result<String> {
    let safe_db = normalize_sqlite_uri_for_driver(raw_db);
    let target = DbTarget::parse(&safe_db).map_err(|e| scrub_secret_from_error(e, raw_db))?;
    match target {
        DbTarget::SqliteMemory | DbTarget::PostgresUrl(_) | DbTarget::MySqlUrl(_) => Ok(safe_db),
        DbTarget::SqliteFile(p) => {
            CanonicalClientPath::try_new(p)
                .map_err(|e| scrub_secret_from_error(anyhow::Error::new(e), raw_db))?;
            Ok(safe_db)
        }
        DbTarget::SqliteUrl(_) => {
            let Some(p) = target.sqlite_file_path() else {
                return Err(scrub_secret_from_error(
                    anyhow::anyhow!(
                        "NonCanonicalClientPath: relative or non-canonical SQLite URL is forbidden on the RPC wire (use sqlite:///abs/path or anchor against client cwd)"
                    ),
                    raw_db,
                ));
            };
            CanonicalClientPath::try_new(p)
                .map_err(|e| scrub_secret_from_error(anyhow::Error::new(e), raw_db))?;
            Ok(safe_db)
        }
    }
}

/// Open a [`LiveSqlSessionDriver`] from a local CLI invocation (`run`, `repl`, `tui`, `batch`)
/// after anchoring any relative SQLite path against `base_dir` (`client cwd`).
pub fn open_local_session_driver_with_policy(
    raw_db: &str,
    base_dir: &Path,
    isolate_copy: bool,
    policy: SessionWritePolicy,
) -> Result<LiveSqlSessionDriver> {
    let canonical_db = canonicalize_client_db_target_with_base(raw_db, base_dir)?;
    open_rpc_session_driver_with_policy(&canonical_db, isolate_copy, policy)
}

/// Open a [`LiveSqlSessionDriver`] directly under a validated [`SessionWritePolicy`] and canonical
/// RPC wire database target, verifying that direct local SQLite file paths already exist on disk
/// (matching `LiveSqlSessionDriver::open` so mistyped paths fail closed instead of silently
/// creating empty 0-table SQLite files).
pub fn open_rpc_session_driver_with_policy(
    raw_db: &str,
    isolate_copy: bool,
    policy: SessionWritePolicy,
) -> Result<LiveSqlSessionDriver> {
    let safe_db = require_wire_canonical_db_target(raw_db)?;
    let target = DbTarget::parse(&safe_db).map_err(|e| scrub_secret_from_error(e, raw_db))?;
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
    let mut driver = LiveSqlSessionDriver::open_connection(&safe_db, isolate_copy, policy)
        .map_err(|e| scrub_secret_from_error(e, raw_db))?;
    driver.set_current_date(portia_sql_types::IsoDate::today_utc());
    Ok(driver)
}

pub fn open_rpc_session_driver(
    raw_db: &str,
    isolate_copy: bool,
    access: DbAccessMode,
) -> Result<LiveSqlSessionDriver> {
    let policy = match access {
        DbAccessMode::ReadOnly => SessionWritePolicy::ReadOnly,
        DbAccessMode::ReadWrite => SessionWritePolicy::ConfirmWrites,
    };
    open_rpc_session_driver_with_policy(raw_db, isolate_copy, policy)
}

#[cfg(test)]
#[path = "workspace_tests.rs"]
mod tests;
