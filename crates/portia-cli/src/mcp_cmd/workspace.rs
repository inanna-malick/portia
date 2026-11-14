//! Multi-database [`DbWorkspace`] target parsing (`portia_sql::DbTarget`), URL credential
//! redaction, WAL-safe `rusqlite::backup::Backup` sandbox cloning, and scrubbed driver opening.

use crate::driver::LiveSqliteDailyDriver;
use anyhow::{anyhow, bail, Context, Result};
use portia_sql::backend::clone_sqlite_via_sqlx_or_backup;
use portia_sql::DbTarget;
use std::path::{Path, PathBuf};

/// Backing database workspace (`Direct` SQLite file, `IsolatedCopy` SQLite sandbox, or redacted
/// `RemoteUrl` target) for a [`super::subagent::ManagedSqlSubagent`].
#[derive(Debug)]
pub enum DbWorkspace {
    /// Operates directly against the caller's live `.sqlite` path or `:memory:`.
    Direct { db_path: PathBuf },
    /// Operates against an isolated temporary clone removed when the subagent is killed.
    IsolatedCopy {
        source_db_path: PathBuf,
        working_db_path: PathBuf,
        _sandbox_dir: tempfile::TempDir,
    },
    /// Operates against a URL target (`sqlite://`, `postgres://`, `mysql://`) with credentials
    /// scrubbed from `redacted_url` so secrets never enter MCP receipts or error logs.
    RemoteUrl {
        dialect: String,
        redacted_url: String,
        raw_url: String,
    },
}

const SENSITIVE_QUERY_KEYS: &[&str] = &[
    "password", "pass", "pwd", "passwd", "sslpassword",
    "secret", "token", "access_token", "api_key", "apikey",
];

/// Decode RFC-3986 `%XX` hex escapes into UTF-8 lossily (`%70assword` -> `password`).
#[must_use]
pub(crate) fn percent_decode_lossy(s: &str) -> String {
    let (bytes, mut out, mut i) = (s.as_bytes(), Vec::with_capacity(s.len()), 0);
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = ((bytes[i + 1] as char).to_digit(16), (bytes[i + 2] as char).to_digit(16)) {
                out.push(((hi << 4) | lo) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn is_sensitive_query_key(raw_key: &str) -> bool {
    let decoded = percent_decode_lossy(raw_key);
    SENSITIVE_QUERY_KEYS.contains(&decoded.trim().to_ascii_lowercase().as_str())
}

fn push_secret_forms(secrets: &mut Vec<String>, raw_secret: &str) {
    if !raw_secret.is_empty() {
        secrets.push(raw_secret.to_string());
        let decoded = percent_decode_lossy(raw_secret);
        if !decoded.is_empty() && decoded != raw_secret {
            secrets.push(decoded);
        }
    }
}

/// Redact `user:password@` authority credentials and sensitive query values (including `%XX`-encoded keys) from database URLs.
#[must_use]
pub fn redact_db_url_credentials(raw_url: &str) -> String {
    let trimmed = raw_url.trim();
    let Some((scheme, after_scheme)) = trimmed.split_once("://") else {
        return trimmed.to_string();
    };
    let auth_end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let (authority, tail) = after_scheme.split_at(auth_end);
    let scrubbed_auth = match authority.rsplit_once('@') {
        Some((userinfo, hostport)) => match userinfo.split_once(':') {
            Some((user, _secret)) if !user.is_empty() => format!("{user}:***@{hostport}"),
            Some(_) | None => format!("***@{hostport}"),
        },
        None => authority.to_string(),
    };
    let scrubbed_tail = match tail.split_once('?') {
        Some((path_part, query_and_frag)) => {
            let (query, frag) = match query_and_frag.split_once('#') {
                Some((q, f)) => (q, format!("#{f}")),
                None => (query_and_frag, String::new()),
            };
            let pairs: Vec<String> = query
                .split('&')
                .map(|kv| match kv.split_once('=') {
                    Some((k, _)) if is_sensitive_query_key(k) => format!("{k}=***"),
                    Some(_) | None => kv.to_string(),
                })
                .collect();
            format!("{path_part}?{}{frag}", pairs.join("&"))
        }
        None => tail.to_string(),
    };
    format!("{scheme}://{scrubbed_auth}{scrubbed_tail}")
}

fn extract_url_secrets(raw_url: &str) -> Vec<String> {
    let mut secrets = Vec::new();
    let Some((_, after_scheme)) = raw_url.trim().split_once("://") else {
        return secrets;
    };
    let auth_end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let (authority, tail) = after_scheme.split_at(auth_end);
    if let Some((userinfo, _)) = authority.rsplit_once('@') {
        if let Some((_, pw)) = userinfo.split_once(':') {
            push_secret_forms(&mut secrets, pw);
        }
    }
    if let Some((_, query_and_frag)) = tail.split_once('?') {
        let query = query_and_frag
            .split_once('#')
            .map_or(query_and_frag, |(q, _)| q);
        for kv in query.split('&') {
            if let Some((k, v)) = kv.split_once('=') {
                if is_sensitive_query_key(k) {
                    push_secret_forms(&mut secrets, v);
                }
            }
        }
    }
    secrets
}

pub(crate) fn scrub_secret_from_error(err: anyhow::Error, raw_input: &str) -> anyhow::Error {
    let redacted = redact_db_url_credentials(raw_input);
    let trimmed = raw_input.trim();
    let mut full = format!("{err:#}");
    if !trimmed.is_empty() && redacted != trimmed {
        full = full.replace(trimmed, &redacted);
    }
    for secret in extract_url_secrets(trimmed) {
        full = full.replace(&secret, "***");
    }
    anyhow!(full)
}

impl DbWorkspace {
    #[must_use]
    pub fn source_db_display(&self) -> String {
        match self {
            Self::Direct { db_path } => db_path.display().to_string(),
            Self::IsolatedCopy { source_db_path, .. } => source_db_path.display().to_string(),
            Self::RemoteUrl { redacted_url, .. } => redacted_url.clone(),
        }
    }

    #[must_use]
    pub fn working_db_display(&self) -> String {
        match self {
            Self::Direct { db_path } => db_path.display().to_string(),
            Self::IsolatedCopy {
                working_db_path, ..
            } => working_db_path.display().to_string(),
            Self::RemoteUrl { redacted_url, .. } => redacted_url.clone(),
        }
    }

    #[must_use]
    pub const fn is_isolated_copy(&self) -> bool {
        match self {
            Self::Direct { .. } | Self::RemoteUrl { .. } => false,
            Self::IsolatedCopy { .. } => true,
        }
    }

    #[must_use]
    pub fn dialect_str(&self) -> &str {
        match self {
            Self::Direct { .. } | Self::IsolatedCopy { .. } => "sqlite",
            Self::RemoteUrl { dialect, .. } => dialect.as_str(),
        }
    }
}

/// Clone `source_db` into an isolated temporary SQLite database via SQLite's online page-backup
/// API (`portia_sql::backend::clone_sqlite_via_sqlx_or_backup`), preserving uncheckpointed `-wal` frames.
fn clone_sqlite_to_isolated_sandbox(source_db: &Path) -> Result<DbWorkspace> {
    if !source_db.exists() {
        bail!("SQLite database file not found: {:?}", source_db);
    }
    if !source_db.is_file() {
        bail!("SQLite database path is not a regular file: {:?}", source_db);
    }
    let sandbox_dir = tempfile::Builder::new()
        .prefix("portia_mcp_db_")
        .tempdir()
        .context("failed to create isolated SQLite sandbox directory")?;
    let file_name = source_db
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("working.sqlite");
    let working_db_path = sandbox_dir.path().join(file_name);
    clone_sqlite_via_sqlx_or_backup(source_db, &working_db_path).with_context(|| {
        format!(
            "SQLite online backup failed copying {:?} to {:?}",
            source_db, working_db_path
        )
    })?;
    Ok(DbWorkspace::IsolatedCopy {
        source_db_path: source_db.to_path_buf(),
        working_db_path,
        _sandbox_dir: sandbox_dir,
    })
}

fn local_path_from_sqlite_url(target: &DbTarget) -> Option<PathBuf> {
    let raw_url = match target {
        DbTarget::SqliteUrl(url) => url.as_str(),
        DbTarget::SqliteFile(_)
        | DbTarget::SqliteMemory
        | DbTarget::PostgresUrl(_)
        | DbTarget::MySqlUrl(_) => return None,
    };
    if let Some(p) = target.sqlite_file_path() {
        if !p.as_os_str().to_string_lossy().contains('@') {
            return Some(p);
        }
    }
    let (_, after_scheme) = raw_url.trim().split_once("://")?;
    let without_query = after_scheme.split(['?', '#']).next().unwrap_or(after_scheme);
    let path_str = match without_query.rsplit_once('@') {
        Some((_, after_at)) => after_at,
        None => without_query,
    };
    (!path_str.is_empty() && !path_str.eq_ignore_ascii_case(":memory:"))
        .then(|| PathBuf::from(path_str))
}

/// Parse `raw_db` via [`DbTarget::parse`], build a [`DbWorkspace`], and open [`LiveSqliteDailyDriver`]
/// while redacting any URL credentials from error paths.
pub fn resolve_workspace_and_open_driver(
    raw_db: &str,
    isolate_copy: bool,
    max_write_rows: usize,
    read_only: bool,
) -> Result<(DbWorkspace, LiveSqliteDailyDriver)> {
    let target = DbTarget::parse(raw_db).map_err(|e| scrub_secret_from_error(e, raw_db))?;
    let workspace = match &target {
        DbTarget::SqliteFile(path) if isolate_copy => clone_sqlite_to_isolated_sandbox(path)?,
        DbTarget::SqliteFile(path) => DbWorkspace::Direct { db_path: path.clone() },
        DbTarget::SqliteMemory if isolate_copy => {
            bail!("isolate_db_copy is only supported for local SQLite file paths");
        }
        DbTarget::SqliteMemory => DbWorkspace::Direct { db_path: PathBuf::from(":memory:") },
        DbTarget::SqliteUrl(raw_url) if isolate_copy => match local_path_from_sqlite_url(&target) {
            Some(file_path) => clone_sqlite_to_isolated_sandbox(&file_path)
                .map_err(|e| scrub_secret_from_error(e, raw_url))?,
            None => bail!("isolate_db_copy is only supported for local SQLite file paths"),
        },
        DbTarget::SqliteUrl(raw_url) => DbWorkspace::RemoteUrl {
            dialect: "sqlite".to_string(),
            redacted_url: redact_db_url_credentials(raw_url),
            raw_url: raw_url.clone(),
        },
        DbTarget::PostgresUrl(raw_url) => {
            if isolate_copy {
                bail!("isolate_db_copy is only supported for local SQLite file paths");
            }
            DbWorkspace::RemoteUrl {
                dialect: "postgres".to_string(),
                redacted_url: redact_db_url_credentials(raw_url),
                raw_url: raw_url.clone(),
            }
        }
        DbTarget::MySqlUrl(raw_url) => {
            if isolate_copy {
                bail!("isolate_db_copy is only supported for local SQLite file paths");
            }
            DbWorkspace::RemoteUrl {
                dialect: "mysql".to_string(),
                redacted_url: redact_db_url_credentials(raw_url),
                raw_url: raw_url.clone(),
            }
        }
    };

    let driver = match &workspace {
        DbWorkspace::Direct { db_path } => {
            let open_tgt = if db_path == Path::new(":memory:") {
                DbTarget::SqliteMemory
            } else {
                DbTarget::SqliteFile(db_path.clone())
            };
            LiveSqliteDailyDriver::open_target(open_tgt, max_write_rows, read_only)?
        }
        DbWorkspace::IsolatedCopy {
            working_db_path, ..
        } => LiveSqliteDailyDriver::open_target(
            DbTarget::SqliteFile(working_db_path.clone()),
            max_write_rows,
            read_only,
        )?,
        DbWorkspace::RemoteUrl { raw_url, .. } => {
            match LiveSqliteDailyDriver::open_target(target.clone(), max_write_rows, read_only) {
                Ok(drv) => drv,
                Err(first_err) => match &target {
                    DbTarget::SqliteUrl(_) => match local_path_from_sqlite_url(&target) {
                        Some(local_sqlite_path) => LiveSqliteDailyDriver::open_target(
                            DbTarget::SqliteFile(local_sqlite_path),
                            max_write_rows,
                            read_only,
                        )
                        .map_err(|e| scrub_secret_from_error(e, raw_url))?,
                        None => return Err(scrub_secret_from_error(first_err, raw_url)),
                    },
                    DbTarget::PostgresUrl(_)
                    | DbTarget::MySqlUrl(_)
                    | DbTarget::SqliteFile(_)
                    | DbTarget::SqliteMemory => {
                        return Err(scrub_secret_from_error(first_err, raw_url));
                    }
                },
            }
        }
    };

    Ok((workspace, driver))
}

#[cfg(test)]
#[path = "workspace_tests.rs"]
mod tests;
