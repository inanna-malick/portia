//! Lightweight SQLite schema/file-change epoch queries and convenience setup/backup helpers
//! over [`SqlxMultiDbBackend`]. Per-statement deltas live in `execution::sqlite_write_delta`.

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::Result;
use sqlx::Row;

use super::target::DbTarget;
use crate::backend::{LiveSqlxPool, SqlxMultiDbBackend};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SqliteEpochProbe {
    Unsupported,
    Valid(u64),
    ProbeError,
}

pub(crate) struct SqliteCatalogVersions {
    pub(crate) data: SqliteEpochProbe,
    pub(crate) schema: SqliteEpochProbe,
}

impl SqliteEpochProbe {
    fn schema_cookie(value: Option<i64>) -> Self {
        value
            .and_then(|v| u64::try_from(v).ok().or_else(|| i32::try_from(v).ok().map(|c| u64::from(c.cast_unsigned()))))
            .map_or(Self::ProbeError, Self::Valid)
    }
}

impl SqlxMultiDbBackend {
    fn probe_sqlite_epoch(&self, pragma: &'static str) -> SqliteEpochProbe {
        let LiveSqlxPool::Sqlite(pool) = &self.pool else {
            return SqliteEpochProbe::Unsupported;
        };
        self.runtime
            .block_on(sqlx::query_scalar::<_, i64>(pragma).fetch_one(pool))
            .ok()
            .and_then(|version| u64::try_from(version).ok())
            .map_or(SqliteEpochProbe::ProbeError, SqliteEpochProbe::Valid)
    }

    #[must_use]
    pub fn sqlite_schema_version(&self) -> SqliteEpochProbe {
        let LiveSqlxPool::Sqlite(pool) = &self.pool else {
            return SqliteEpochProbe::Unsupported;
        };
        SqliteEpochProbe::schema_cookie(
            self.runtime
                .block_on(sqlx::query_scalar::<_, i64>("PRAGMA main.schema_version").fetch_one(pool))
                .ok(),
        )
    }

    #[must_use]
    pub fn sqlite_data_version(&self) -> SqliteEpochProbe {
        #[cfg(test)]
        if self.fail_data_version_probe {
            return SqliteEpochProbe::ProbeError;
        }
        self.probe_sqlite_epoch("PRAGMA data_version")
    }

    /// Read both catalog cookies on a single SQLite connection. Direct PRAGMAs
    /// cannot be shadowed by ordinary tables called pragma_data_version.
    pub(crate) fn sqlite_catalog_versions(&self) -> SqliteCatalogVersions {
        use SqliteEpochProbe::{ProbeError, Unsupported, Valid};
        let LiveSqlxPool::Sqlite(pool) = &self.pool else {
            return SqliteCatalogVersions { data: Unsupported, schema: Unsupported };
        };
        let versions = self.runtime.block_on(
            sqlx::raw_sql("PRAGMA main.data_version; PRAGMA main.schema_version;").fetch_all(pool),
        );
        let Ok(rows) = versions else {
            return SqliteCatalogVersions { data: ProbeError, schema: ProbeError };
        };
        let [data, schema] = rows.as_slice() else {
            return SqliteCatalogVersions { data: ProbeError, schema: ProbeError };
        };
        let data = data.try_get::<i64, _>("data_version").ok()
            .and_then(|v| u64::try_from(v).ok()).map_or(ProbeError, Valid);
        #[cfg(test)]
        let data = if self.fail_data_version_probe { ProbeError } else { data };
        SqliteCatalogVersions { data, schema: SqliteEpochProbe::schema_cookie(schema.try_get("schema_version").ok()) }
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
