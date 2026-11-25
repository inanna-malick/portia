//! Lightweight SQLite schema/file-change epoch queries and convenience setup/backup helpers
//! over [`SqlxMultiDbBackend`] (`0` full-table scans; per-statement row deltas run inside
//! `execution::sqlite_write_delta` bounded strictly to `<= max_write_rows`).

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::Result;

use super::target::DbTarget;
use crate::backend::{LiveSqlxPool, SqlxMultiDbBackend};

impl SqlxMultiDbBackend {
    /// Return SQLite `PRAGMA main.schema_version` on SQLite handles (`None` on Postgres/MySQL).
    #[must_use]
    pub fn sqlite_schema_version(&self) -> Option<i64> {
        let LiveSqlxPool::Sqlite(pool) = &self.pool else {
            return None;
        };
        self.runtime
            .block_on(sqlx::query_scalar("PRAGMA main.schema_version").fetch_one(pool))
            .ok()
    }

    /// Read the 32-bit big-endian SQLite file change counter at header bytes `24..28` when backed
    /// by a regular on-disk file (`None` on `:memory:` or non-SQLite backends).
    #[must_use]
    pub fn sqlite_file_change_counter(&self) -> Option<u32> {
        let DbTarget::SqliteFile(path) = &self.target else {
            return None;
        };
        let mut file = std::fs::File::open(path).ok()?;
        file.seek(SeekFrom::Start(24)).ok()?;
        let mut buf = [0u8; 4];
        file.read_exact(&mut buf).ok()?;
        Some(u32::from_be_bytes(buf))
    }

    /// Snapshot this SQLite backend to `dst` via `VACUUM INTO` (convenience alias for [`Self::clone_sqlite_to_path`]).
    pub fn vacuum_into(&self, dst: &Path) -> Result<()> {
        self.clone_sqlite_to_path(dst)
    }

    /// Execute a multi-statement SQL batch on a writable handle (convenience alias for [`Self::execute_raw_setup`]).
    pub fn execute_batch(&self, sql: &str) -> Result<()> {
        self.execute_raw_setup(sql)
    }

    /// Return SQLite `SELECT total_changes()` cumulative row-touch count on this handle.
    pub fn sqlite_total_changes(&self) -> Result<u64> {
        let LiveSqlxPool::Sqlite(pool) = &self.pool else {
            anyhow::bail!(
                "SQLiteTotalChangesUnsupported: sqlite_total_changes requires a SQLite backend"
            );
        };
        let count: i64 = self
            .runtime
            .block_on(sqlx::query_scalar("SELECT total_changes()").fetch_one(pool))?;
        Ok(count.max(0) as u64)
    }
}
