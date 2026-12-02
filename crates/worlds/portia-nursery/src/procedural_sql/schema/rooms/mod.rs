//! A sweep owns its seed templates. A mutable room becomes a forkable prestate or poststate
//! once its drivers have disconnected. Snapshot handles keep the database and cluster alive.
use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    str::FromStr,
    sync::{Arc, Mutex},
};

use anyhow::{ensure, Context, Result};
use portia_sql::{DbTarget, SqlDialectKind, SqlxMultiDbBackend};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

use super::ProceduralSqlWorld;

mod postgres;
use postgres::{PostgresCluster, PostgresDatabase};

/// Supported nursery materializers. Old recordings ran on SQLite.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum NurseryDialect {
    #[default]
    Sqlite,
    Postgres,
}

impl NurseryDialect {
    pub const fn sql_dialect(self) -> SqlDialectKind {
        match self {
            Self::Sqlite => SqlDialectKind::Sqlite,
            Self::Postgres => SqlDialectKind::Postgres,
        }
    }
}

impl fmt::Display for NurseryDialect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.sql_dialect(), f)
    }
}

/// UTC Unix second at which a room's transactional trigger clock begins.
/// A saved origin plus the ordered top-level DML is sufficient to replay its timestamps.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RoomClock(i64);

impl RoomClock {
    const SEED: Self = Self(1_767_225_600); // 2026-01-01 00:00:00 UTC
    pub const ALGORITHM: &'static str = "utc-2026-node-day-transactional-dml-seconds-v1";

    pub fn for_turn(node_id: usize) -> Result<Self> {
        let days = i64::try_from(node_id)?
            .checked_add(1)
            .context("room day overflow")?;
        let seconds = days.checked_mul(86_400).context("room clock overflow")?;
        Ok(Self(
            Self::SEED
                .0
                .checked_add(seconds)
                .context("room origin overflow")?,
        ))
    }

    /// Change the shared clock origin before entering a new room on a resident driver.
    /// Its action counter stays in the database and rolls back with failed transactions.
    pub fn apply(self, db: &SqlxMultiDbBackend) -> Result<()> {
        if let portia_sql::LiveSqlxPool::Postgres(pool) = db.pool() {
            db.block_on(async {
                let has_clock: bool = sqlx::query_scalar(
                    "SELECT to_regclass('portia_nursery.clock_origin') IS NOT NULL",
                )
                .fetch_one(pool)
                .await?;
                if has_clock {
                    sqlx::query(
                        "UPDATE portia_nursery.clock_origin SET utc_second=$1 WHERE utc_second<>$1",
                    )
                    .bind(self.0)
                    .execute(pool)
                    .await?;
                }
                Ok::<(), sqlx::Error>(())
            })?;
        }
        Ok(())
    }
}

impl FromStr for NurseryDialect {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "sqlite" => Ok(Self::Sqlite),
            "postgres" => Ok(Self::Postgres),
            _ => Err(format!(
                "unsupported SQL nursery dialect {value:?}; expected sqlite or postgres"
            )),
        }
    }
}

#[derive(Debug)]
enum SweepStorage {
    Sqlite,
    Postgres(Arc<PostgresCluster>),
}

/// Shared by all workers of one sweep, including offline regrading.
#[derive(Debug, Clone)]
pub struct NurseryDatabaseSweep {
    storage: Arc<SweepStorage>,
    templates: Arc<Mutex<BTreeMap<[u8; 32], FrozenRoom>>>,
}

impl NurseryDatabaseSweep {
    pub fn start(dialect: NurseryDialect) -> Result<Self> {
        let storage = match dialect {
            NurseryDialect::Sqlite => SweepStorage::Sqlite,
            NurseryDialect::Postgres => SweepStorage::Postgres(Arc::new(PostgresCluster::start()?)),
        };
        Ok(Self {
            storage: Arc::new(storage),
            templates: Default::default(),
        })
    }

    pub fn dialect(&self) -> NurseryDialect {
        match self.storage.as_ref() {
            SweepStorage::Sqlite => NurseryDialect::Sqlite,
            SweepStorage::Postgres(_) => NurseryDialect::Postgres,
        }
    }

    /// Cache by physical inputs so all six cases of the same external fixture share a template.
    pub fn world(&self, world: &ProceduralSqlWorld) -> Result<FrozenRoom> {
        let mut hash = Sha256::new();
        for bytes in [world.ddl_sql(), world.seed_sql()] {
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes.as_bytes());
        }
        let key: [u8; 32] = hash.finalize().into();
        let mut templates = self
            .templates
            .lock()
            .map_err(|_| anyhow::anyhow!("poisoned nursery template cache"))?;
        if let Some(template) = templates.get(&key) {
            return Ok(template.clone());
        }
        let storage = match self.storage.as_ref() {
            SweepStorage::Sqlite => {
                let tmp = tempfile::tempdir()?;
                let path = tmp.path().join("seed.sqlite");
                world.write_sqlite_file(&path)?;
                RoomStorage::Sqlite {
                    path,
                    directory: Some(tmp),
                }
            }
            SweepStorage::Postgres(cluster) => {
                let room = cluster.create("template0")?;
                let db = SqlxMultiDbBackend::open(room.target())?;
                world.materialize_postgres(&db)?;
                drop(db);
                room.seal()?;
                RoomStorage::Postgres {
                    room,
                    has_clock: world.operational().transfer_dataset()
                        == Some(super::ExternalTransferFixture::Sakila),
                }
            }
        };
        let template = FrozenRoom {
            storage: Arc::new(storage),
            seed: None,
            clock: RoomClock::SEED,
        };
        templates.insert(key, template.clone());
        Ok(template)
    }
}

#[derive(Debug)]
enum RoomStorage {
    Sqlite {
        path: PathBuf,
        directory: Option<TempDir>,
    },
    Postgres {
        room: PostgresDatabase,
        has_clock: bool,
    },
}

impl RoomStorage {
    fn target(&self) -> DbTarget {
        match self {
            Self::Sqlite { path, .. } => DbTarget::SqliteFile(path.clone()),
            Self::Postgres { room, .. } => room.target(),
        }
    }

    fn fork(&self, clock: RoomClock) -> Result<Self> {
        match self {
            Self::Sqlite { path, directory } => {
                let dir = tempfile::tempdir()?;
                let copy = dir.path().join("room.sqlite");
                let mut wal = path.as_os_str().to_owned();
                wal.push("-wal");
                if directory.is_some() && !Path::new(&wal).try_exists()? {
                    // Owned frozen databases have quiesced. Preserve their exact pages,
                    // including implicit rowids and the SQLite header change counter.
                    std::fs::copy(path, &copy)
                        .with_context(|| format!("copy frozen SQLite room {path:?}"))?;
                } else {
                    portia_sql::clone_sqlite_via_sqlx_or_backup(path, &copy)
                        .with_context(|| format!("fork SQLite room {path:?}"))?;
                }
                Ok(Self::Sqlite {
                    path: copy,
                    directory: Some(dir),
                })
            }
            Self::Postgres {
                room: parent,
                has_clock,
            } => {
                let room = parent.fork()?;
                if *has_clock {
                    clock.apply(&SqlxMultiDbBackend::open(room.target())?)?;
                }
                Ok(Self::Postgres {
                    room,
                    has_clock: *has_clock,
                })
            }
        }
    }
}

/// An immutable database snapshot. Every mutable branch starts with a physical fork.
#[derive(Debug, Clone)]
pub struct FrozenRoom {
    storage: Arc<RoomStorage>,
    seed: Option<Arc<FrozenRoom>>,
    clock: RoomClock,
}

impl PartialEq for FrozenRoom {
    fn eq(&self, other: &Self) -> bool {
        self.clock == other.clock
            && (Arc::ptr_eq(&self.storage, &other.storage)
                || self.storage.target() == other.storage.target())
    }
}
impl Eq for FrozenRoom {}

impl FrozenRoom {
    /// Borrow an existing SQLite snapshot without taking ownership of its file.
    pub fn sqlite_path(path: &Path) -> Self {
        Self {
            storage: Arc::new(RoomStorage::Sqlite {
                path: path.to_owned(),
                directory: None,
            }),
            seed: None,
            clock: RoomClock::SEED,
        }
    }

    pub fn seed(&self) -> &Self {
        self.seed.as_deref().unwrap_or(self)
    }

    pub fn clock(&self) -> RoomClock {
        self.clock
    }

    /// Preserve the seed epoch even when annotating the initial snapshot for its first room.
    pub fn at_clock(&self, clock: RoomClock) -> Self {
        let mut issued = self.clone();
        if issued.seed.is_none() && self.clock != clock {
            issued.seed = Some(Arc::new(self.clone()));
        }
        issued.clock = clock;
        issued
    }

    pub fn at_turn(&self, node_id: usize) -> Result<Self> {
        Ok(self.at_clock(RoomClock::for_turn(node_id)?))
    }

    pub fn dialect(&self) -> NurseryDialect {
        match self.storage.as_ref() {
            RoomStorage::Sqlite { .. } => NurseryDialect::Sqlite,
            RoomStorage::Postgres { .. } => NurseryDialect::Postgres,
        }
    }

    pub fn fork(&self) -> Result<RoomDatabase> {
        Ok(RoomDatabase {
            storage: Arc::new(self.storage.fork(self.clock)?),
            seed: Arc::new(self.seed().clone()),
            clock: self.clock,
        })
    }

    /// Read without reserving a PostgreSQL connection on a template being forked by sibling workers.
    pub fn open(&self) -> Result<SqlxMultiDbBackend> {
        let owner = match self.storage.as_ref() {
            RoomStorage::Sqlite { .. } => self.storage.clone(),
            RoomStorage::Postgres { .. } => Arc::new(self.storage.fork(self.clock)?),
        };
        Ok(SqlxMultiDbBackend::open_with_mode(owner.target(), true)?.with_database_owner(owner))
    }
}

/// A writable branch of a frozen database, owned by one room, grader or predicate mutant.
#[derive(Debug)]
pub struct RoomDatabase {
    storage: Arc<RoomStorage>,
    seed: Arc<FrozenRoom>,
    clock: RoomClock,
}

impl RoomDatabase {
    pub fn target(&self) -> DbTarget {
        self.storage.target()
    }

    pub fn open(&self) -> Result<SqlxMultiDbBackend> {
        Ok(SqlxMultiDbBackend::open(self.target())?.with_database_owner(self.storage.clone()))
    }

    /// Publish this room only after the last active connection has gone away.
    pub fn freeze(self) -> Result<FrozenRoom> {
        ensure!(
            Arc::strong_count(&self.storage) == 1,
            "close the active room backend before freezing"
        );
        if let RoomStorage::Postgres { room, .. } = self.storage.as_ref() {
            room.seal()?;
        }
        Ok(FrozenRoom {
            storage: self.storage,
            seed: Some(self.seed),
            clock: self.clock,
        })
    }
}
