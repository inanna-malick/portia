//! Internal SQLite table-content & `sqlite_sequence` epoch fingerprinting over [`SqlxMultiDbBackend`].

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Result;
use sha2::{Digest, Sha256};
use sqlx::{Connection as _, Row};

use super::executor::SqlxMultiDbBackend;
use super::row_decode::{decode_sqlite_row_cells, LiveSqlxPool};
use super::target::SqlDialectKind;

const EPOCH_FINGERPRINT_MAX_ROWS: usize = 10_000;

/// Per-table SHA-256 content digests and `sqlite_sequence` values sampled atomically on SQLite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqliteEpochSnapshot {
    pub table_digests: BTreeMap<String, [u8; 32]>,
    pub sequences: BTreeMap<String, i64>,
}

impl SqlxMultiDbBackend {
    /// Compute per-table SHA-256 row digests (including `"rowid"` on rowid tables) and
    /// `sqlite_sequence` values directly on the internal SQLite pool under `PRAGMA query_only = ON`.
    #[must_use]
    pub fn sqlite_epoch_digests_and_sequences(&self) -> Option<SqliteEpochSnapshot> {
        let LiveSqlxPool::Sqlite(pool) = &self.pool else {
            return None;
        };
        self.runtime.block_on(async {
            let mut conn = pool.acquire().await.ok()?;
            sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = ON;")
                .execute(&mut *conn)
                .await
                .ok()?;
            let out = async {
                let mut tx = conn.begin().await.ok()?;
                let list_rows = sqlx::query("PRAGMA table_list")
                    .fetch_all(&mut *tx)
                    .await
                    .ok()?;
                let mut digests = BTreeMap::new();
                let mut has_sqlite_seq = false;
                for row in list_rows {
                    let schema: String = row.try_get(0).unwrap_or_default();
                    let name: String = row.try_get(1).unwrap_or_default();
                    let kind: String = row.try_get(2).unwrap_or_default();
                    let without_rowid = row.try_get::<i64, _>(4).unwrap_or(0) != 0;
                    if !schema.eq_ignore_ascii_case("main") {
                        continue;
                    }
                    if name.eq_ignore_ascii_case("sqlite_sequence") {
                        has_sqlite_seq = true;
                        continue;
                    }
                    if !kind.eq_ignore_ascii_case("table") || name.starts_with("sqlite_") {
                        continue;
                    }
                    let row_cap_probe = EPOCH_FINGERPRINT_MAX_ROWS + 1;
                    let q_tbl = SqlDialectKind::Sqlite.quote_ident(&name);
                    let q = if without_rowid {
                        format!("SELECT * FROM {q_tbl} LIMIT {row_cap_probe}")
                    } else {
                        format!("SELECT \"rowid\", * FROM {q_tbl} LIMIT {row_cap_probe}")
                    };
                    let rows = sqlx::query(&q).fetch_all(&mut *tx).await.ok()?;
                    if rows.len() > EPOCH_FINGERPRINT_MAX_ROWS {
                        let _ = tx.rollback().await;
                        return None;
                    }
                    let mut hasher = Sha256::new();
                    for r in &rows {
                        let (vals, _) = decode_sqlite_row_cells(r).ok()?;
                        let bytes = serde_json::to_vec(&vals).ok()?;
                        hasher.update((bytes.len() as u64).to_le_bytes());
                        hasher.update(&bytes);
                    }
                    digests.insert(name, hasher.finalize().into());
                }
                let mut sequences = BTreeMap::new();
                if has_sqlite_seq {
                    if let Ok(seq_rows) =
                        sqlx::query("SELECT name, seq FROM sqlite_sequence ORDER BY name")
                            .fetch_all(&mut *tx)
                            .await
                    {
                        for r in seq_rows {
                            if let (Ok(n), Ok(seq)) =
                                (r.try_get::<String, _>(0), r.try_get::<i64, _>(1))
                            {
                                sequences.insert(n, seq);
                            }
                        }
                    }
                }
                let _ = tx.rollback().await;
                Some(SqliteEpochSnapshot {
                    table_digests: digests,
                    sequences,
                })
            }
            .await;
            if !self.is_read_only() {
                let _ = sqlx::raw_sql("PRAGMA foreign_keys = ON; PRAGMA query_only = OFF;")
                    .execute(&mut *conn)
                    .await;
            }
            out
        })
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
            anyhow::bail!("SQLiteTotalChangesUnsupported: sqlite_total_changes requires a SQLite backend");
        };
        let count: i64 = self
            .runtime
            .block_on(sqlx::query_scalar("SELECT total_changes()").fetch_one(pool))?;
        Ok(count.max(0) as u64)
    }
}
