//! [`DbAccessMode`] capability sum type, native SQLite `VACUUM INTO` cloning, and isolated
//! session lifecycle (`SqlxMultiDbBackend::open_session`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sqlx::{Connection as _, Row};

use crate::backend::SqlxMultiDbBackend;
use super::redaction::{scrub_db_url_error, RedactedDbDisplay};
use crate::backend::LiveSqlxPool;
use super::target::DbTarget;

/// Session mutability and per-statement write-row ceiling (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DbAccessMode {
    ReadOnly,
    ReadWrite { max_write_rows: usize },
}

impl DbAccessMode {
    #[inline]
    #[must_use]
    pub const fn is_read_only(self) -> bool { matches!(self, Self::ReadOnly) }

    #[inline]
    #[must_use]
    pub const fn max_write_rows(self) -> usize {
        match self { Self::ReadOnly => 0, Self::ReadWrite { max_write_rows } => max_write_rows }
    }
}

fn prepare_vacuum_into_sql(dst: &Path) -> Result<String> {
    if let Some(parent) = dst.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    if dst.exists() {
        std::fs::remove_file(dst)?;
        let _ = std::fs::remove_file(format!("{}-wal", dst.display()));
        let _ = std::fs::remove_file(format!("{}-shm", dst.display()));
    }
    let escaped = dst.to_string_lossy().replace('\'', "''");
    Ok(format!("VACUUM INTO '{escaped}'"))
}

/// Clone a local SQLite database (preserving committed `-wal` frames) into `dst` via `VACUUM INTO`.
pub fn clone_sqlite_via_sqlx_or_backup(source: &Path, dst: &Path) -> Result<()> {
    if !source.exists() {
        bail!("SQLiteBackupMissingSource: `{}` does not exist", source.display());
    }
    let src_db = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(source.to_path_buf()), true)?;
    src_db.clone_sqlite_to_path(dst)
}

pub(super) fn parse_local_sqlite_url_path(raw_url: &str) -> Option<PathBuf> {
    let trimmed = raw_url.trim();
    let normalized = if trimmed
        .get(..9)
        .is_some_and(|p| p.eq_ignore_ascii_case("sqlite://"))
    {
        let rest = &trimmed[9..];
        if let Some(slash) = rest.find('/').filter(|&s| rest[..s].ends_with('@')) {
            format!("{}localhost{}", &trimmed[..9 + slash], &rest[slash..])
        } else {
            trimmed.to_string()
        }
    } else {
        trimmed.to_string()
    };
    let parsed = url::Url::parse(&normalized).ok()?;
    if !parsed.scheme().eq_ignore_ascii_case("sqlite") {
        return None;
    }
    match parsed.host_str() {
        None | Some("") | Some("localhost") => {}
        Some(_) => return None,
    }
    let raw_path = parsed.path();
    let stripped = if !trimmed.contains("://") {
        raw_path.strip_prefix("file:").or_else(|| raw_path.strip_prefix("FILE:")).unwrap_or(raw_path)
    } else {
        raw_path
    };
    if stripped.is_empty() || stripped.eq_ignore_ascii_case(":memory:") { return None; }
    let decoded = percent_encoding::percent_decode_str(stripped).decode_utf8_lossy();
    (!decoded.is_empty() && !decoded.eq_ignore_ascii_case(":memory:")).then(|| PathBuf::from(decoded.as_ref()))
}

fn local_sqlite_url_file_path(target: &DbTarget) -> Option<PathBuf> {
    match target {
        DbTarget::SqliteUrl(url) => parse_local_sqlite_url_path(url),
        DbTarget::SqliteFile(_)
        | DbTarget::SqliteMemory
        | DbTarget::PostgresUrl(_)
        | DbTarget::MySqlUrl(_) => None,
    }
}

fn clone_file_into_sandbox_dir(source_db: &Path) -> Result<(tempfile::TempDir, PathBuf)> {
    if !source_db.exists() {
        bail!("SQLite database file not found: {:?}", source_db);
    }
    if !source_db.is_file() {
        bail!("SQLite database path is not a regular file: {:?}", source_db);
    }
    let sandbox_dir = tempfile::Builder::new()
        .prefix("portia_sql_sandbox_")
        .tempdir()
        .context("failed to create isolated SQLite sandbox directory")?;
    let file_name = source_db.file_name().and_then(|n| n.to_str()).unwrap_or("working.sqlite");
    let working_path = sandbox_dir.path().join(file_name);
    clone_sqlite_via_sqlx_or_backup(source_db, &working_path).with_context(|| {
        format!("SQLite VACUUM INTO clone failed copying {source_db:?} to {working_path:?}")
    })?;
    Ok((sandbox_dir, working_path))
}

impl SqlxMultiDbBackend {
    pub fn open_in_memory() -> Result<Self> { Self::open(DbTarget::SqliteMemory) }
    pub fn open(target: DbTarget) -> Result<Self> { Self::open_with_mode(target, false) }

    pub fn open_with_mode(target: DbTarget, read_only: bool) -> Result<Self> {
        let access = if read_only { DbAccessMode::ReadOnly } else { DbAccessMode::ReadWrite { max_write_rows: usize::MAX } };
        Self::open_target_with_access(target, access)
    }

    pub fn parse_and_open(raw: &str, read_only: bool) -> Result<Self> {
        let access = if read_only { DbAccessMode::ReadOnly } else { DbAccessMode::ReadWrite { max_write_rows: usize::MAX } };
        Self::open_session(raw, false, access)
    }

    #[must_use]
    pub const fn is_read_only(&self) -> bool { self.access_mode.is_read_only() }
    #[must_use]
    pub const fn opened_read_only(&self) -> bool { self.initial_access_mode.is_read_only() }
    #[must_use]
    pub const fn access_mode(&self) -> DbAccessMode { self.access_mode }
    #[must_use]
    pub const fn configured_max_write_rows(&self) -> usize { self.initial_access_mode.max_write_rows() }
    #[must_use]
    pub const fn source_db_display(&self) -> &RedactedDbDisplay { &self.source_display }
    #[must_use]
    pub const fn working_db_display(&self) -> &RedactedDbDisplay { &self.working_display }
    #[must_use]
    pub fn is_isolated_copy(&self) -> bool { self.isolated_sandbox.is_some() }

    pub fn set_max_write_rows(&mut self, max_write_rows: usize) -> Result<()> {
        if self.initial_access_mode.is_read_only() {
            bail!("ReadOnlyBackend: cannot set max_write_rows on a handle opened read-only");
        }
        self.initial_access_mode = DbAccessMode::ReadWrite { max_write_rows };
        if !self.access_mode.is_read_only() {
            self.access_mode = DbAccessMode::ReadWrite { max_write_rows };
        }
        Ok(())
    }

    pub fn set_read_only(&mut self, read_only: bool) -> Result<()> {
        match (read_only, self.initial_access_mode) {
            (false, DbAccessMode::ReadOnly) => {
                bail!("ReadOnlyBackend: cannot clear read_only on a handle opened read-only");
            }
            (true, _) => {
                self.access_mode = DbAccessMode::ReadOnly;
            }
            (false, DbAccessMode::ReadWrite { max_write_rows }) => {
                self.access_mode = DbAccessMode::ReadWrite { max_write_rows };
            }
        }
        if !read_only {
            if let LiveSqlxPool::Sqlite(pool) = &self.pool {
                self.runtime.block_on(async {
                    if let Ok(mut conn) = pool.acquire().await {
                        let _ = sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = OFF;")
                            .execute(&mut *conn)
                            .await;
                    }
                });
            }
        }
        Ok(())
    }

    /// Open a scrubbed, optionally sandboxed session directly into [`SqlxMultiDbBackend`].
    pub fn open_session(raw_db: &str, isolate_sqlite_copy: bool, access: DbAccessMode) -> Result<Self> {
        let target = DbTarget::parse(raw_db).map_err(|e| scrub_db_url_error(e, raw_db))?;
        let source_display = target.redacted_display();

        if isolate_sqlite_copy {
            let local_src = match &target {
                DbTarget::SqliteFile(path) => path.clone(),
                DbTarget::SqliteUrl(raw_url) => local_sqlite_url_file_path(&target).ok_or_else(|| {
                    scrub_db_url_error(anyhow!("isolate_db_copy is only supported for local SQLite file paths"), raw_url)
                })?,
                DbTarget::SqliteMemory | DbTarget::PostgresUrl(_) | DbTarget::MySqlUrl(_) => {
                    return Err(scrub_db_url_error(anyhow!("isolate_db_copy is only supported for local SQLite file paths"), raw_db));
                }
            };
            let (sandbox_dir, working_path) =
                clone_file_into_sandbox_dir(&local_src).map_err(|e| scrub_db_url_error(e, raw_db))?;
            let working_display = RedactedDbDisplay::from_safe_string(working_path.display().to_string());
            let mut db = Self::open_target_with_access(DbTarget::SqliteFile(working_path), access)
                .map_err(|e| scrub_db_url_error(e, raw_db))?;
            db.source_display = source_display;
            db.working_display = working_display;
            db.isolated_sandbox = Some(Arc::new(sandbox_dir));
            return Ok(db);
        }

        match &target {
            DbTarget::SqliteFile(_) | DbTarget::SqliteMemory | DbTarget::PostgresUrl(_) | DbTarget::MySqlUrl(_) => {
                Self::open_target_with_access(target, access).map_err(|e| scrub_db_url_error(e, raw_db))
            }
            DbTarget::SqliteUrl(_) => match Self::open_target_with_access(target.clone(), access) {
                Ok(db) => Ok(db),
                Err(first_err) => match local_sqlite_url_file_path(&target) {
                    Some(local_path) => {
                        let mut db = Self::open_target_with_access(DbTarget::SqliteFile(local_path), access)
                            .map_err(|e| scrub_db_url_error(e, raw_db))?;
                        db.source_display = source_display.clone();
                        db.working_display = source_display;
                        Ok(db)
                    }
                    None => Err(scrub_db_url_error(first_err, raw_db)),
                },
            },
        }
    }

    /// Snapshot this SQLite backend (including `:memory:` or live WAL files) to `dst` via `VACUUM INTO`.
    pub fn clone_sqlite_to_path(&self, dst: &Path) -> Result<()> {
        let LiveSqlxPool::Sqlite(pool) = &self.pool else {
            bail!("SQLiteCloneUnsupported: clone_sqlite_to_path is only supported on SQLite backends");
        };
        let vacuum_sql = prepare_vacuum_into_sql(dst)?;
        self.runtime.block_on(async {
            let mut conn = pool.acquire().await?;
            // SQLite aborts `VACUUM INTO` under `PRAGMA query_only = ON` (`SQLITE_READONLY`),
            // even though OS-level `mode=ro` permits `VACUUM INTO` once `query_only = OFF`.
            // Clear `query_only` on the acquired connection and unconditionally restore it
            // when `self.is_read_only()`.
            sqlx::raw_sql("PRAGMA query_only = OFF;")
                .execute(&mut *conn)
                .await?;
            let res = sqlx::raw_sql(&vacuum_sql)
                .execute(&mut *conn)
                .await
                .map(|_| ())
                .map_err(anyhow::Error::from);
            if self.is_read_only() {
                let restore = sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = ON;")
                    .execute(&mut *conn)
                    .await;
                if res.is_ok() {
                    restore?;
                }
            }
            res
        })
    }

    /// Clone this SQLite backend (including `:memory:`) into a fresh isolated `TempDir`-backed handle.
    pub fn clone_sqlite_isolated(&self) -> Result<Self> {
        let sandbox_dir = tempfile::Builder::new()
            .prefix("portia_sql_clone_")
            .tempdir()
            .context("failed to create temporary directory for SQLite clone")?;
        let working_path = sandbox_dir.path().join("cloned.sqlite");
        self.clone_sqlite_to_path(&working_path)?;
        let rw = DbAccessMode::ReadWrite { max_write_rows: usize::MAX };
        let mut cloned = Self::open_target_with_access(DbTarget::SqliteFile(working_path.clone()), rw)?;
        cloned.source_display = self.source_display.clone();
        cloned.working_display = RedactedDbDisplay::from_safe_string(working_path.display().to_string());
        cloned.isolated_sandbox = Some(Arc::new(sandbox_dir));
        Ok(cloned)
    }

    pub(crate) fn sqlite_vdbe_read_tables(&self, sql: &str) -> Result< std::collections::BTreeSet<String>> {
        let LiveSqlxPool::Sqlite(pool) = &self.pool else {
            bail!("SQLiteAuthorizerUnsupported: VDBE EXPLAIN requires a SQLite backend");
        };
        let explain_sql = format!("EXPLAIN {sql}");
        self.runtime.block_on(async {
            let mut conn = pool.acquire().await?;
            sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = ON;")
                .execute(&mut *conn)
                .await?;
            let res = async {
                let mut tx = conn.begin().await?;
                let roots: Vec<(i64, String)> = sqlx::query_as(
                    "SELECT rootpage, tbl_name FROM sqlite_master WHERE rootpage > 0 AND tbl_name NOT LIKE 'sqlite_%'",
                )
                .fetch_all(&mut *tx)
                .await?;
                let root_map: std::collections::BTreeMap<i64, String> = roots
                    .into_iter()
                    .map(|(rp, tbl)| (rp, tbl.to_lowercase()))
                    .collect();
                let ops = sqlx::query(&explain_sql).fetch_all(&mut *tx).await;
                let _ = tx.rollback().await;
                let mut tables = std::collections::BTreeSet::new();
                for row in ops? {
                    let opcode: String = row.try_get(1)?;
                    if opcode == "OpenWrite" {
                        bail!("SQLReadAuthorizerDenied: VDBE plan attempted OpenWrite");
                    }
                    if opcode == "OpenRead" {
                        let (rootpage, db_idx): (i64, i64) = (row.try_get(3)?, row.try_get(4)?);
                        if db_idx == 0 {
                            if let Some(tbl) = root_map.get(&rootpage) {
                                tables.insert(tbl.clone());
                            }
                        }
                    }
                }
                Ok(tables)
            }
            .await;
            if !self.is_read_only() {
                let _ = sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = OFF;")
                    .execute(&mut *conn)
                    .await;
            }
            res
        })
    }

    pub(crate) fn sqlite_table_ddl_entries(&self) -> Result<Vec<(String, String)>> {
        let LiveSqlxPool::Sqlite(pool) = &self.pool else {
            bail!("SQLiteDdlIntrospectUnsupported: sqlite_master DDL requires a SQLite backend");
        };
        self.runtime.block_on(async {
            let rows: Vec<(String, String)> = sqlx::query_as(
                "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY name ASC",
            )
            .fetch_all(pool)
            .await?;
            Ok(rows)
        })
    }

    pub fn sqlite_foreign_key_violations(&self) -> Result<usize> {
        let LiveSqlxPool::Sqlite(pool) = &self.pool else {
            bail!("SQLiteFkCheckUnsupported: PRAGMA foreign_key_check requires a SQLite backend");
        };
        self.runtime.block_on(async {
            let rows = sqlx::query("PRAGMA foreign_key_check").fetch_all(pool).await?;
            Ok(rows.len())
        })
    }
}
