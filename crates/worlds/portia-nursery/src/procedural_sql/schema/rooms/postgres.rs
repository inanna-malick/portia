use std::{
    fs::{self, DirBuilder, OpenOptions},
    os::unix::{
        fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt},
        process::CommandExt,
    },
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Context, Result};
use nix::{
    sys::signal::{kill, Signal},
    unistd::{chown, Pid, Uid, User},
};
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use tempfile::TempDir;

/// Own the child directly so startup errors and panics after spawn follow the same cleanup path.
#[derive(Debug)]
struct Postmaster {
    child: Child,
    directory: TempDir,
    run_as: Option<User>,
    pg_ctl: PathBuf,
}

struct Binaries {
    initdb: PathBuf,
    postgres: PathBuf,
    pg_ctl: PathBuf,
}

impl Binaries {
    fn find() -> Result<Self> {
        let path = std::env::var_os("PATH").unwrap_or_default();
        let mut candidates: Vec<_> = std::env::split_paths(&path).collect();
        // Debian/Ubuntu expose version-specific server binaries outside PATH.
        if let Ok(entries) = fs::read_dir("/usr/lib/postgresql") {
            let mut installed: Vec<_> = entries
                .flatten()
                .filter_map(|entry| {
                    let major: u32 = entry.file_name().to_str()?.parse().ok()?;
                    Some((major, entry.path().join("bin")))
                })
                .collect();
            installed.sort_unstable_by_key(|(major, _)| std::cmp::Reverse(*major));
            candidates.extend(installed.into_iter().map(|(_, dir)| dir));
        }
        for dir in candidates {
            let Ok(dir) = dir.canonicalize() else {
                continue;
            };
            let tools = Self {
                initdb: dir.join("initdb"),
                postgres: dir.join("postgres"),
                pg_ctl: dir.join("pg_ctl"),
            };
            let Some(major) = Self::major(&tools.initdb) else {
                continue;
            };
            if Self::major(&tools.postgres) == Some(major)
                && Self::major(&tools.pg_ctl) == Some(major)
            {
                return Ok(tools);
            }
        }
        bail!("could not find a matching PostgreSQL initdb/postgres/pg_ctl installation in PATH or /usr/lib/postgresql/<major>/bin")
    }

    fn major(path: &Path) -> Option<u32> {
        if !path.is_file() {
            return None;
        }
        let output = Command::new(path)
            .arg("--version")
            .env("LC_ALL", "C")
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        std::str::from_utf8(&output.stdout)
            .ok()?
            .split_whitespace()
            .find_map(|token| token.split('.').next()?.parse().ok())
    }
}

fn command(binary: &Path, account: Option<&User>) -> Command {
    let mut cmd = Command::new(binary);
    cmd.env_remove("PGPORT")
        .env_remove("PGDATA")
        .env("LC_ALL", "C");
    if let Some(account) = account {
        cmd.gid(account.gid.as_raw()).uid(account.uid.as_raw());
    }
    cmd
}

impl Drop for Postmaster {
    fn drop(&mut self) {
        if self.child.try_wait().is_ok_and(|status| status.is_some()) {
            return;
        }
        let _ = kill(Pid::from_raw(self.child.id() as i32), Signal::SIGQUIT);
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if self.child.try_wait().is_ok_and(|status| status.is_some()) {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
        let _ = command(&self.pg_ctl, self.run_as.as_ref())
            .current_dir(self.directory.path())
            .arg("-D")
            .arg(self.directory.path().join("data"))
            .args(["-m", "immediate", "-w", "-t", "3", "stop"])
            .output();
        if self.child.try_wait().is_ok_and(|status| status.is_none()) {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
    }
}

#[derive(Debug)]
pub(super) struct PostgresCluster {
    process: Postmaster,
    port: u16,
    next: AtomicU64,
}

impl PostgresCluster {
    pub(super) fn start() -> Result<Self> {
        let binaries = Binaries::find()?;
        // sockaddr_un.sun_path has a short, platform-specific limit. TMPDIR can be a deep
        // Nix build path. A private short directory also isolates simultaneous standard ports.
        let directory = tempfile::Builder::new()
            .prefix("portia-pg-")
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir_in("/tmp")?;
        let root = directory.path();
        let data = root.join("data");
        let socket = root.join("socket");
        DirBuilder::new().mode(0o700).create(&data)?;
        DirBuilder::new().mode(0o700).create(&socket)?;
        // Open the log inside the caller's private directory before changing any
        // ownership. The postmaster only receives its file descriptors.
        let log_path = root.join("server.log");
        let log = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&log_path)?;
        let run_as = if Uid::effective().is_root() {
            fs::set_permissions(root, fs::Permissions::from_mode(0o711))?;
            let mut account = None;
            for name in ["postgres", "ubuntu", "nobody"] {
                let Some(user) = User::from_name(name)? else {
                    continue;
                };
                if user.uid.is_root() || user.gid.as_raw() == 0 {
                    continue;
                }
                // A root user namespace may map only a subset of the passwd inventory.
                if chown(&data, Some(user.uid), Some(user.gid)).is_err()
                    || chown(&socket, Some(user.uid), Some(user.gid)).is_err()
                {
                    continue;
                }
                if command(&binaries.postgres, Some(&user))
                    .current_dir(root)
                    .arg("--version")
                    .output()
                    .is_ok_and(|out| out.status.success())
                {
                    account = Some(user);
                    break;
                }
            }
            Some(account.context("root needs a usable unprivileged postgres, ubuntu or nobody account for the private postmaster")?)
        } else {
            None
        };
        let init = command(&binaries.initdb, run_as.as_ref())
            .current_dir(root)
            .arg("-D")
            .arg(&data)
            .args([
                "--no-sync",
                "-A",
                "trust",
                "-U",
                "postgres",
                "-E",
                "UTF8",
                "--locale=C",
            ])
            .output()
            .context("run PostgreSQL initdb from the Nix shell")?;
        ensure!(
            init.status.success(),
            "initdb failed: {}",
            String::from_utf8_lossy(&init.stderr)
        );

        let child = command(&binaries.postgres, run_as.as_ref())
            .current_dir(root)
            .arg("-D")
            .arg(&data)
            .arg("-k")
            .arg(&socket)
            .args([
                "-c",
                "listen_addresses=",
                "-c",
                "fsync=off",
                "-c",
                "synchronous_commit=off",
                "-c",
                "full_page_writes=off",
                "-c",
                "timezone=UTC",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::from(log.try_clone()?))
            .stderr(Stdio::from(log))
            .spawn()
            .context("launch private PostgreSQL postmaster")?;
        let mut process = Postmaster {
            child,
            directory,
            run_as,
            pg_ctl: binaries.pg_ctl,
        };
        let deadline = Instant::now() + Duration::from_secs(15);
        let pid_file = data.join("postmaster.pid");
        let port = loop {
            if let Some(status) = process.child.try_wait()? {
                bail!(
                    "postmaster exited {status}: {}",
                    fs::read_to_string(&log_path).unwrap_or_default()
                );
            }
            if let Ok(record) = fs::read_to_string(&pid_file) {
                let lines: Vec<_> = record.lines().collect();
                if lines.get(7).is_some_and(|state| state.trim() == "ready") {
                    break lines
                        .get(3)
                        .context("postmaster port missing")?
                        .parse::<u16>()?;
                }
            }
            ensure!(
                Instant::now() < deadline,
                "postmaster startup timed out: {}",
                fs::read_to_string(&log_path).unwrap_or_default()
            );
            thread::sleep(Duration::from_millis(10));
        };
        Ok(Self {
            process,
            port,
            next: AtomicU64::new(0),
        })
    }

    fn target(&self, database: &str) -> DbTarget {
        // Both the socket path and database identifiers are generated here, in a fixed ASCII
        // alphabet. The host query selects PgConnectOptions::socket; TCP listening is disabled.
        // sqlx appends URL startup options after inherited PGOPTIONS. Pin all settings that
        // govern the public catalog, write access and canonical wire representation.
        let options = "-csearch_path=public -cdefault_transaction_read_only=off -cTimeZone=UTC \
            -cDateStyle=ISO,YMD -cIntervalStyle=postgres -cstandard_conforming_strings=on \
            -cbytea_output=hex -cstatement_timeout=0 -clock_timeout=0";
        DbTarget::PostgresUrl(format!(
            "postgres://postgres@localhost:{}/{database}?host={}&sslmode=disable&options={}",
            self.port,
            self.process.directory.path().join("socket").display(),
            options.replace(' ', "%20")
        ))
    }

    fn maintenance<T: Send>(
        &self,
        f: impl FnOnce(&SqlxMultiDbBackend) -> Result<T> + Send,
    ) -> Result<T> {
        // A caller can release its final snapshot inside a Tokio task. Finish this synchronous
        // sqlx runtime, including its destructor, off that task when necessary.
        super::super::with_sqlite(|| {
            let db = SqlxMultiDbBackend::open(self.target("postgres"))?;
            f(&db)
        })
    }

    pub(super) fn create(self: &Arc<Self>, template: &str) -> Result<PostgresDatabase> {
        let name = format!("room_{}", self.next.fetch_add(1, Ordering::Relaxed));
        self.maintenance(|db| {
            db.execute_raw_setup(&format!("CREATE DATABASE {name} TEMPLATE {template}"))
        })
        .with_context(|| format!("fork PostgreSQL template {template} as {name}"))?;
        Ok(PostgresDatabase {
            cluster: self.clone(),
            name,
        })
    }
}

#[derive(Debug)]
pub(super) struct PostgresDatabase {
    cluster: Arc<PostgresCluster>,
    name: String,
}

impl PostgresDatabase {
    pub(super) fn target(&self) -> DbTarget {
        self.cluster.target(&self.name)
    }

    pub(super) fn fork(&self) -> Result<Self> {
        self.cluster.create(&self.name)
    }

    pub(super) fn seal(&self) -> Result<()> {
        self.cluster.maintenance(|db| {
            db.execute_raw_setup(&format!("ALTER DATABASE {} WITH ALLOW_CONNECTIONS false", self.name))?;
            let portia_sql::LiveSqlxPool::Postgres(pool) = db.pool() else { unreachable!() };
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                let clients: i64 = db.block_on(sqlx::query_scalar(
                    "SELECT COUNT(*) FROM pg_stat_activity WHERE datname=$1 AND backend_type='client backend'"
                ).bind(&self.name).fetch_one(pool))?;
                if clients == 0 { return Ok(()); }
                ensure!(Instant::now() < deadline, "PostgreSQL room {} still has {clients} open connections", self.name);
                thread::sleep(Duration::from_millis(10));
            }
        })
    }
}

impl Drop for PostgresDatabase {
    fn drop(&mut self) {
        // All names are private to this sweep. A panicking client can leave a connection
        // pending close; FORCE releases it, and the cluster guard also reclaims the directory.
        let _ = self.cluster.maintenance(|db| {
            db.execute_raw_setup(&format!(
                "DROP DATABASE IF EXISTS {} WITH (FORCE)",
                self.name
            ))
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_postmaster_exits_on_unwind() {
        use std::os::unix::fs::MetadataExt;
        let cluster = PostgresCluster::start().unwrap();
        let dir = cluster.process.directory.path().to_owned();
        let pid = Pid::from_raw(cluster.process.child.id() as i32);
        let parent = fs::metadata(&dir).unwrap();
        let data = fs::metadata(dir.join("data")).unwrap();
        let socket_dir = dir.join("socket");
        let socket = fs::metadata(&socket_dir).unwrap();
        let log = fs::metadata(dir.join("server.log")).unwrap();
        assert_eq!(parent.uid(), Uid::effective().as_raw());
        assert_eq!(log.uid(), parent.uid());
        assert_eq!(log.mode() & 0o777, 0o600);
        assert_eq!(data.mode() & 0o777, 0o700);
        assert_eq!(socket.mode() & 0o777, 0o700);
        assert_eq!((data.uid(), data.gid()), (socket.uid(), socket.gid()));
        assert_ne!(data.uid(), 0);
        if Uid::effective().is_root() {
            assert_eq!(parent.mode() & 0o777, 0o711);
            assert_ne!(data.gid(), 0);
            assert_eq!(
                cluster.process.run_as.as_ref().unwrap().uid.as_raw(),
                data.uid()
            );
        } else {
            assert_eq!(parent.mode() & 0o777, 0o700);
            assert_eq!(data.uid(), parent.uid());
        }
        let (listeners, actual_socket): (String, String) = cluster
            .maintenance(|db| {
                let portia_sql::LiveSqlxPool::Postgres(pool) = db.pool() else {
                    unreachable!()
                };
                Ok(db.block_on(sqlx::query_as(
                    "SELECT current_setting('listen_addresses'), current_setting('unix_socket_directories')"
                ).fetch_one(pool))?)
            })
            .unwrap();
        assert!(listeners.is_empty());
        assert_eq!(Path::new(&actual_socket), socket_dir);
        let result = std::panic::catch_unwind(move || {
            let _running = cluster;
            panic!("interrupt sweep");
        });
        assert!(result.is_err());
        assert!(!dir.exists());
        assert_eq!(kill(pid, None), Err(nix::errno::Errno::ESRCH));
    }

    #[test]
    fn sealed_templates_fork_independent_rooms_and_release_owned_databases() -> Result<()> {
        let cluster = Arc::new(PostgresCluster::start()?);
        let seed = cluster.create("template0")?;
        SqlxMultiDbBackend::open(seed.target())?.execute_raw_setup(
            "CREATE TABLE stock(id INTEGER PRIMARY KEY, units INTEGER); INSERT INTO stock VALUES (1, 10)"
        )?;
        seed.seal()?;
        let active = seed.fork()?;
        SqlxMultiDbBackend::open(active.target())?
            .execute_raw_setup("UPDATE stock SET units=12")?;
        active.seal()?;
        for (parent, units) in [(&seed, 10), (&active, 12)] {
            let branch = parent.fork()?;
            let db = SqlxMultiDbBackend::open(branch.target())?;
            let portia_sql::LiveSqlxPool::Postgres(pool) = db.pool() else {
                unreachable!()
            };
            let actual: i32 =
                db.block_on(sqlx::query_scalar("SELECT units FROM stock").fetch_one(pool))?;
            assert_eq!(actual, units);
        }
        drop(active);
        drop(seed);
        let remaining: i64 = cluster.maintenance(|db| {
            let portia_sql::LiveSqlxPool::Postgres(pool) = db.pool() else {
                unreachable!()
            };
            Ok(db.block_on(
                sqlx::query_scalar(
                    "SELECT COUNT(*) FROM pg_database WHERE starts_with(datname, 'room_')",
                )
                .fetch_one(pool),
            )?)
        })?;
        assert_eq!(remaining, 0);
        Ok(())
    }
}
